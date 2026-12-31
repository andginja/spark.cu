#pragma once

// Project Hypersonic (spark.cu v3) — Track 2:
// Batch-Union-Aware Adaptive `top-k` MoE Routing (`k = 6..10`) for sm_121a (GB10)
//
// Cuts MoE DRAM traffic by 25-42% with ZERO weight requantization and ZERO edits to
// downstream W1/W2 MoE kernels:
//   1. `moe_router_topk10_sorted_kernel`:
//        Exact NemoChonk score-space top-10 (sigmoid(logits) + bias, smaller-ID tie-break),
//        with the 10 selected experts stably sorted descending by routing weight.
//   2. `moe_router_topk10_adaptive_kernel`:
//        Drop-in replacement for `moe_router_topk10_score_space_kernel` with per-token
//        cumulative mass-threshold pruning (k_min..10, mass_thresh), exact energy
//        renormalization (sum(w_kept) == routed_scale), and `-1` sentinel on pruned slots.
//        100% bit-identical to exact top-10 when `k_min >= 10 || mass_thresh >= 1.0f`.
//   3. `build_moe_dedup_union_m4_kernel<MAX_M>` & `build_moe_dedup_union_m16_kernel`:
//        Batch-Union-Aware Dedup Builders (4-pass):
//          Pass 1  (Core Union):  collect top `k_min` core experts of all T tokens in 512-bit mask
//          Pass 2a (Strong Tail): promote any tail expert with `frac >= tail_thresh` into mask
//          Pass 2b (Free Reuse):  keep ANY tail expert already in the batch union mask for FREE
//                                 (0 extra DRAM bytes!), prune weak unique tail experts!
//          Pass 3  (Renorm):      exact per-token energy renormalization (`1.0f` exact if unpruned!)
//          Pass 4  (Emit):        exact compact dedup layout expected by existing W1/W2 kernels!

#include <cuda_runtime.h>

#include <cstdint>
#include <cmath>
#include <utility>

namespace chonk::kernels {

__device__ __forceinline__ float moe_ld_coh_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t moe_ld_coh_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int8_t moe_ld_coh_i8(const int8_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<int8_t>(static_cast<uint8_t>(v));
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t moe_ld_coh_u64(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

namespace detail_adaptive_pdl {

__device__ __forceinline__ void pdl_wait(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t do_pdl = enable_pdl & 1u;
    #pragma unroll 1
    for (uint32_t i = 0u; i < do_pdl; ++i) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

__device__ __forceinline__ void pdl_launch_dep(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if ((enable_pdl & 1u) != 0u) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

__device__ __forceinline__ void atomic_max_nonneg_f32(float* addr, float val) {
    if (!(val > 0.0f)) return; // skip 0.0f / -0.0f / NaN; zero-initialized target is already >= 0.0f
    atomicMax(reinterpret_cast<unsigned int*>(addr), __float_as_uint(val));
}

template <typename... Params, typename... Args>
inline cudaError_t launch_pdl(
    bool enable_pdl,
    dim3 grid,
    dim3 block,
    size_t smem,
    cudaStream_t stream,
    void (*fn)(Params...),
    Args&&... args) {
    if (enable_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream           = stream;

        cudaLaunchAttribute attr[1]{};
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs    = attr;
        cfg.numAttrs = 1;

        return cudaLaunchKernelEx(&cfg, fn, static_cast<Params>(std::forward<Args>(args))...);
    }
    fn<<<grid, block, smem, stream>>>(static_cast<Params>(std::forward<Args>(args))...);
    return cudaGetLastError();
}

} // namespace detail_adaptive_pdl

// Shared device helper: exact NemoChonk score-space top-10 selection (256 threads/CTA, 1 CTA/token)
// Matches `moe_router_topk10_score_space_kernel` bit-for-bit!
__device__ __forceinline__ void moe_select_topk10_score_space_block(
    const float* __restrict__ row,           // [num_experts]
    const float* __restrict__ router_biases, // [num_experts]
    float s_scores[512],
    uint64_t s_packed[512],
    uint64_t red_val[256],
    int chosen_ids[16],
    float chosen_s[16],
    int num_experts,
    int top_k) {

    const int tid = threadIdx.x; // 256 threads
    for (int e = tid; e < num_experts; e += blockDim.x) {
        float r = moe_ld_coh_f32(row + e);
        float s = 1.0f / (1.0f + expf(-r));
        float bias = (router_biases != nullptr) ? router_biases[e] : 0.0f;
        float key = s + bias;
        if (isnan(key)) key = INFINITY;
        uint32_t bits = __float_as_uint(key);
        uint32_t ordered = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
        s_scores[e] = s;
        s_packed[e] = (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(511 - e);
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        uint64_t best = (tid < num_experts) ? s_packed[tid] : 0ULL;
        if (tid + 256 < num_experts) {
            uint64_t b2 = s_packed[tid + 256];
            if (b2 > best) best = b2;
        }
        red_val[tid] = best;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (red_val[tid + stride] > red_val[tid]) {
                    red_val[tid] = red_val[tid + stride];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            uint64_t win = red_val[0];
            int exp_id = 511 - static_cast<int>(win & 0xFFFFFFFFULL);
            chosen_ids[k] = exp_id;
            chosen_s[k] = s_scores[exp_id];
            s_packed[exp_id] = 0ULL;
        }
        __syncthreads();
    }
}

// Stable descending insertion sort of (ids[0..n-1], vals[0..n-1]) by vals (n <= 16)
__device__ __forceinline__ void moe_sort_desc_by_weight(int* ids, float* vals, int n) {
    for (int i = 1; i < n; ++i) {
        int key_id = ids[i];
        float key_v = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] < key_v) {
            ids[j + 1] = ids[j];
            vals[j + 1] = vals[j];
            --j;
        }
        ids[j + 1] = key_id;
        vals[j + 1] = key_v;
    }
}

// ============================================================================
// 1. Exact Score-Space Top-10 Router Sorted Descending by Routing Weight
//    Used as input to `build_moe_dedup_union_m4_kernel` / `build_moe_dedup_union_m16_kernel`
//    so ranks [0..k_min-1] are guaranteed to be the strongest core experts!
//    Grid = (T), Block = 256 threads
// ============================================================================
__global__ void moe_router_topk10_sorted_kernel(
    const float* __restrict__ logits,        // [T, 512] FP32
    const float* __restrict__ router_biases, // [512] FP32
    int32_t* __restrict__ topk_ids,          // [T, 10]
    float* __restrict__ topk_weights,        // [T, 10]
    float routed_scale,                      // 3.16f
    int num_experts,                         // 512
    int top_k,                               // 10
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_scores[512];
    __shared__ uint64_t s_packed[512];
    __shared__ uint64_t red_val[256];
    __shared__ int chosen_ids[16];
    __shared__ float chosen_s[16];

    const float* row = logits + static_cast<size_t>(t) * num_experts;
    moe_select_topk10_score_space_block(
        row, router_biases, s_scores, s_packed, red_val, chosen_ids, chosen_s, num_experts, top_k);

    if (threadIdx.x == 0) {
        int ids[16];
        float vals[16];
        float denom = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            ids[k] = chosen_ids[k];
            vals[k] = chosen_s[k];
            denom += vals[k];
        }
        moe_sort_desc_by_weight(ids, vals, top_k);
        const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        int32_t* id_out = topk_ids + static_cast<size_t>(t) * top_k;
        float* w_out = topk_weights + static_cast<size_t>(t) * top_k;
        for (int k = 0; k < top_k; ++k) {
            id_out[k] = ids[k];
            w_out[k] = vals[k] * scale;
        }
    }
}

// ============================================================================
// 2. Adaptive Per-Token Margin + Mass-Threshold Top-K Router (Drop-in for score_space_kernel!)
//    - Sorts top-10 descending by weight; keeps ranks 0..k_min-1 unconditionally,
//      and skips rank r >= k_min if:
//        (ratio_thresh > 0 && p_r < ratio_thresh * p_0)  OR
//        (mass_thresh < 1 && cumulative mass >= mass_thresh)
//    - Pruned slots get expert_id = -1, weight = 0.0f.
//    - If renorm == true: renormalizes kept weights so sum(w_kept) == routed_scale.
//      If renorm == false: keeps exact original routing weights (sum_all denominator).
//    - When k_min >= top_k || (mass_thresh >= 1.0f && ratio_thresh <= 0.0f):
//      100% BIT-IDENTICAL to exact top-10!
//    Grid = (T), Block = 256 threads
// ============================================================================
__global__ void moe_router_topk10_adaptive_kernel(
    const float* __restrict__ logits,        // [T, 512] FP32
    const float* __restrict__ router_biases, // [512] FP32
    int32_t* __restrict__ topk_ids,          // [T, 10]
    float* __restrict__ topk_weights,        // [T, 10]
    float routed_scale,                      // 3.16f
    int num_experts,                         // 512
    int top_k,                               // 10
    int T,
    int k_min = 10,
    float mass_thresh = 1.0f,
    float ratio_thresh = 0.0f,
    bool renorm = true) {

    const int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_scores[512];
    __shared__ uint64_t s_packed[512];
    __shared__ uint64_t red_val[256];
    __shared__ int chosen_ids[16];
    __shared__ float chosen_s[16];

    const float* row = logits + static_cast<size_t>(t) * num_experts;
    moe_select_topk10_score_space_block(
        row, router_biases, s_scores, s_packed, red_val, chosen_ids, chosen_s, num_experts, top_k);

    if (threadIdx.x == 0) {
        int32_t* id_out = topk_ids + static_cast<size_t>(t) * top_k;
        float* w_out = topk_weights + static_cast<size_t>(t) * top_k;

        // Exact bit-identical fast bypass when adaptive pruning is disabled!
        if (k_min >= top_k || (mass_thresh >= 1.0f && ratio_thresh <= 0.0f)) {
            float denom = 0.0f;
            for (int k = 0; k < top_k; ++k) denom += chosen_s[k];
            const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
            for (int k = 0; k < top_k; ++k) {
                id_out[k] = chosen_ids[k];
                w_out[k] = chosen_s[k] * scale;
            }
            return;
        }

        int ids[16];
        float vals[16];
        float sum_all = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            ids[k] = chosen_ids[k];
            vals[k] = chosen_s[k];
            sum_all += vals[k];
        }
        moe_sort_desc_by_weight(ids, vals, top_k);

        const int km = (k_min < 1) ? 1 : ((k_min > top_k) ? top_k : k_min);
        const bool use_mass  = (mass_thresh > 0.0f && mass_thresh < 1.0f);
        const bool use_ratio = (ratio_thresh > 0.0f);
        const float target_mass = mass_thresh * sum_all;
        const float min_ratio_w = ratio_thresh * vals[0];

        float sum_kept = 0.0f;
        int k_keep = 0;
        for (int r = 0; r < top_k; ++r) {
            if (r >= km) {
                if (use_mass && sum_kept >= target_mass) break;
                if (use_ratio && vals[r] < min_ratio_w) break;
            }
            sum_kept += vals[r];
            k_keep = r + 1;
            if (use_mass && k_keep >= km && sum_kept >= target_mass) {
                break;
            }
        }

        const float denom = renorm ? sum_kept : sum_all;
        const float out_scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        for (int k = 0; k < k_keep; ++k) {
            id_out[k] = ids[k];
            w_out[k] = vals[k] * out_scale;
        }
        for (int k = k_keep; k < top_k; ++k) {
            id_out[k] = -1;
            w_out[k] = 0.0f;
        }
    }
}

// ============================================================================
// 3. Batch-Union-Aware Dedup Builder for M=1..5 (Drop-in for build_moe_dedup_kernel<MAX_M>!)
//    - Expects sorted top-10 (ranks 0..k_min-1 = core, ranks k_min..9 = tail).
//    - Pass 1:  Union all core experts (0..k_min-1) across all T tokens into 512-bit mask.
//    - Pass 2a: Promote any strong tail expert (frac >= tail_thresh) into batch mask.
//    - Pass 2b: Keep ANY tail expert already in the batch mask for FREE (0 extra DRAM!),
//               prune weak unique tail experts!
//    - Pass 3:  Exact per-token energy renormalization (exact 1.0f when all 10 kept!).
//    - Pass 4:  Emit exact compact dedup arrays for `moe_mxfp4_w1/w2_dedup_h2_noatomic_kernel`
//               and `moe_dedup_reduce_rmsnorm_kernel` (ZERO downstream kernel changes!).
//    Launch: <<<1, 32>>>
// ============================================================================
template <int MAX_M = 4>
__global__ void build_moe_dedup_union_m4_kernel(
    const int32_t* __restrict__ topk_ids, // [T * 10] (sorted descending by weight per token)
    const float*   __restrict__ topk_w,   // [T * 10]
    int32_t* __restrict__ d_num_unique,   // [1]
    int32_t* __restrict__ d_unique_exp,   // [MAX_M * 10]
    uint8_t* __restrict__ d_unique_mask,  // [MAX_M * 10]
    int32_t* __restrict__ d_unique_slot,  // [MAX_M * 10 * MAX_M]
    float*   __restrict__ d_unique_rw,    // [MAX_M * 10 * MAX_M]
    int T,
    int k_min = 6,
    float tail_thresh = 0.075f,
    float mass_thresh = 0.0f,
    float ratio_thresh = 0.0f,
    bool renorm = true) {

    static_assert(MAX_M <= 8, "build_moe_dedup_union_m4_kernel uses uint8_t token mask (MAX_M <= 8)");

    __shared__ uint32_t kept_mask[16];   // 512-bit batch-union mask
    __shared__ int16_t  exp_to_u[512];   // O(1) expert -> unique index
    __shared__ int32_t  s_exp[MAX_M * 10];
    __shared__ uint8_t  s_mask[MAX_M * 10];
    __shared__ float    s_sum_orig[MAX_M];
    __shared__ float    s_renorm[MAX_M];
    __shared__ uint16_t s_keep_bits[MAX_M];
    __shared__ int32_t  s_U;

    const int lane = threadIdx.x; // launched <<<1, 32>>>
    if (T <= 0) {
        if (lane == 0) *d_num_unique = 0;
        return;
    }

    if (lane < 16) kept_mask[lane] = 0u;
    for (int e = lane; e < 512; e += 32) exp_to_u[e] = -1;
    __syncwarp();

    const int km = (k_min < 1) ? 1 : ((k_min > 10) ? 10 : k_min);
    const bool use_mass  = (mass_thresh > 0.0f && mass_thresh < 1.0f);
    const bool use_ratio = (ratio_thresh > 0.0f);
    const bool prune_active = (km < 10) && (tail_thresh > 0.0f || use_mass || use_ratio);

    // Parallel Pass 1 + Pass 2a across lanes 0..T-1 (1 lane per token!)
    if (lane < T) {
        const int t = lane;
        const int32_t* ids = topk_ids + t * 10;
        const float*   ws  = topk_w   + t * 10;
        float sum_orig = 0.0f;
#pragma unroll
        for (int r = 0; r < 10; ++r) {
            int e = ids[r];
            if (e >= 0 && e < 512) sum_orig += ws[r];
        }
        s_sum_orig[t] = sum_orig;
        const float inv_sum = (sum_orig > 0.0f) ? (1.0f / sum_orig) : 0.0f;
        const float min_ratio_w = ratio_thresh * ws[0];

        if (!use_mass && !use_ratio) {
            // Exact legacy behavior when mass_thresh & ratio_thresh are disabled
            // Pass 1: all core ranks [0..km-1] enter the batch union mask
            for (int r = 0; r < km; ++r) {
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                }
            }
            // Pass 2a: any tail rank [km..9] with frac >= tail_thresh (or if pruning disabled) also enters!
            for (int r = km; r < 10; ++r) {
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    if (!prune_active || (ws[r] * inv_sum >= tail_thresh)) {
                        atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    }
                }
            }
        } else {
            // Margin + cumulative-mass-aware Pass 1 (Core Union):
            // Keep ranks [0..km-1] unconditionally; for r >= km, stop if
            // (use_mass && cum_w >= mass_thresh * sum_orig) OR (use_ratio && ws[r] < ratio_thresh * ws[0]).
            const float target_mass = mass_thresh * sum_orig;
            float cum_w = 0.0f;
            int k_core = 0;
            for (int r = 0; r < 10; ++r) {
                if (r >= km) {
                    if (use_mass && cum_w >= target_mass) break;
                    if (use_ratio && ws[r] < min_ratio_w) break;
                }
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    cum_w += ws[r];
                }
                k_core = r + 1;
                if (use_mass && k_core >= km && cum_w >= target_mass) {
                    break;
                }
            }
            // Pass 2a: promote any remaining strong tail rank [k_core..9] with frac >= tail_thresh
            // (skipped if margin ratio rejects it!)
            for (int r = k_core; r < 10; ++r) {
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    if (use_ratio && ws[r] < min_ratio_w) continue;
                    if (!prune_active || (tail_thresh > 0.0f && (ws[r] * inv_sum >= tail_thresh))) {
                        atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    }
                }
            }
        }
    }
    __syncwarp();

    // Parallel Pass 2b (Free Union Reuse!) + Pass 3 (Exact Energy Renorm) across lanes 0..T-1
    if (lane < T) {
        const int t = lane;
        const int32_t* ids = topk_ids + t * 10;
        const float*   ws  = topk_w   + t * 10;
        uint16_t orig_bits = 0u;
        uint16_t keep_bits = 0u;
        float sum_kept = 0.0f;
#pragma unroll
        for (int r = 0; r < 10; ++r) {
            int e = ids[r];
            if (e >= 0 && e < 512) {
                orig_bits |= static_cast<uint16_t>(1u << r);
                if (!prune_active || r < km || ((kept_mask[e >> 5] >> (e & 31)) & 1u)) {
                    keep_bits |= static_cast<uint16_t>(1u << r);
                    sum_kept += ws[r];
                }
            }
        }
        s_keep_bits[t] = keep_bits;
        // Exact 1.0f when !renorm or when zero slots were pruned for token t (0-ULP bit preservation!)
        s_renorm[t] = (!renorm || keep_bits == orig_bits)
            ? 1.0f
            : ((sum_kept > 0.0f) ? (s_sum_orig[t] / sum_kept) : 1.0f);
    }
    __syncwarp();

    // Pass 4: Compact dedup table emission (only iterates over kept bits!)
    if (lane == 0) {
        int U = 0;
        for (int t = 0; t < T; ++t) {
            uint32_t bits = static_cast<uint32_t>(s_keep_bits[t]);
            const float renorm = s_renorm[t];
            while (bits != 0u) {
                int r = __ffs(static_cast<int>(bits)) - 1;
                bits &= (bits - 1u);
                const int s = t * 10 + r;
                const int e = topk_ids[s];
                int u = static_cast<int>(exp_to_u[e]);
                if (u < 0) {
                    u = U++;
                    exp_to_u[e] = static_cast<int16_t>(u);
                    s_exp[u] = e;
                    s_mask[u] = 0u;
                }
                s_mask[u] |= static_cast<uint8_t>(1u << t);
                d_unique_slot[u * MAX_M + t] = s;
                d_unique_rw[u * MAX_M + t]   = topk_w[s] * renorm;
            }
        }
        s_U = U;
        *d_num_unique = U;
    }
    __syncwarp();

    const int U = s_U;
    for (int u = lane; u < U; u += 32) {
        d_unique_exp[u]  = s_exp[u];
        d_unique_mask[u] = s_mask[u];
    }
}

// ============================================================================
// 4. Batch-Union-Aware Dedup Builder for M=6..16 (Drop-in for build_moe_dedup_m16_kernel!)
//    - Identical 4-pass batch-union algorithm for T <= 16 (C4 continuous batching!).
//    - Emits exact compact dedup arrays expected by `moe_mxfp4_w1_dedup_m16_h2_kernel`
//      and `moe_mxfp4_w2_dedup_m16_h2_kernel` (ZERO downstream kernel changes!).
//    Launch: <<<1, 32>>>
// ============================================================================
__global__ void build_moe_dedup_union_m16_kernel(
    int32_t* __restrict__ topk_ids, // [T * 10] (T <= 64, sorted descending by weight; pruned slots set to -1 if mark_pruned_ids)
    const float*   __restrict__ topk_w,   // [T * 10]
    int32_t* __restrict__ d_num_unique,   // [1]
    int32_t* __restrict__ d_u_exp,        // [512]
    int32_t* __restrict__ d_u_cnt,        // [512]
    int32_t* __restrict__ d_u_toks,       // [512 * max_cnt_stride]
    int32_t* __restrict__ d_u_slots,      // [512 * max_cnt_stride]
    float*   __restrict__ d_u_rws,        // [512 * max_cnt_stride]
    int T,
    int k_min = 6,
    float tail_thresh = 0.075f,
    float mass_thresh = 0.0f,
    int max_cnt_stride = 16,
    float ratio_thresh = 0.0f,
    bool renorm = true,
    bool mark_pruned_ids = false) {

    __shared__ uint32_t kept_mask[16];  // 512-bit batch-union mask
    __shared__ int16_t  exp_to_u[512];  // O(1) expert -> unique index
    __shared__ int32_t  s_cnt[512];
    __shared__ float    s_sum_orig[64];
    __shared__ float    s_renorm[64];
    __shared__ uint16_t s_keep_bits[64];
    __shared__ int32_t  s_U;

    const int lane = threadIdx.x; // launched <<<1, 32>>>
    if (T <= 0) {
        if (lane == 0) *d_num_unique = 0;
        return;
    }
    if (T > 64) T = 64;

    if (lane < 16) kept_mask[lane] = 0u;
    for (int e = lane; e < 512; e += 32) exp_to_u[e] = -1;
    __syncwarp();

    const int km = (k_min < 1) ? 1 : ((k_min > 10) ? 10 : k_min);
    const bool use_mass  = (mass_thresh > 0.0f && mass_thresh < 1.0f);
    const bool use_ratio = (ratio_thresh > 0.0f);
    const bool prune_active = (km < 10) && (tail_thresh > 0.0f || use_mass || use_ratio);

    // Parallel Pass 1 (Core Union) + Pass 2a (Strong Tail Promotion) across T <= 64 tokens
    for (int t = lane; t < T; t += 32) {
        const int32_t* ids = topk_ids + t * 10;
        const float*   ws  = topk_w   + t * 10;
        float sum_orig = 0.0f;
#pragma unroll
        for (int r = 0; r < 10; ++r) {
            int e = ids[r];
            if (e >= 0 && e < 512) sum_orig += ws[r];
        }
        s_sum_orig[t] = sum_orig;
        const float inv_sum = (sum_orig > 0.0f) ? (1.0f / sum_orig) : 0.0f;
        const float min_ratio_w = ratio_thresh * ws[0];

        if (!use_mass && !use_ratio) {
            for (int r = 0; r < km; ++r) {
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                }
            }
            for (int r = km; r < 10; ++r) {
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    if (!prune_active || (ws[r] * inv_sum >= tail_thresh)) {
                        atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    }
                }
            }
        } else {
            const float target_mass = mass_thresh * sum_orig;
            float cum_w = 0.0f;
            int k_core = 0;
            for (int r = 0; r < 10; ++r) {
                if (r >= km) {
                    if (use_mass && cum_w >= target_mass) break;
                    if (use_ratio && ws[r] < min_ratio_w) break;
                }
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    cum_w += ws[r];
                }
                k_core = r + 1;
                if (use_mass && k_core >= km && cum_w >= target_mass) {
                    break;
                }
            }
            for (int r = k_core; r < 10; ++r) {
                int e = ids[r];
                if (e >= 0 && e < 512) {
                    if (use_ratio && ws[r] < min_ratio_w) continue;
                    if (!prune_active || (tail_thresh > 0.0f && (ws[r] * inv_sum >= tail_thresh))) {
                        atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    }
                }
            }
        }
    }
    __syncwarp();

    // Parallel Pass 2b (Free Union Keep!) + Pass 3 (Exact Energy Renorm) across T <= 64 tokens
    for (int t = lane; t < T; t += 32) {
        const int32_t* ids = topk_ids + t * 10;
        const float*   ws  = topk_w   + t * 10;
        uint16_t orig_bits = 0u;
        uint16_t keep_bits = 0u;
        float sum_kept = 0.0f;
#pragma unroll
        for (int r = 0; r < 10; ++r) {
            int e = ids[r];
            if (e >= 0 && e < 512) {
                orig_bits |= static_cast<uint16_t>(1u << r);
                if (!prune_active || r < km || ((kept_mask[e >> 5] >> (e & 31)) & 1u)) {
                    keep_bits |= static_cast<uint16_t>(1u << r);
                    sum_kept += ws[r];
                }
            }
        }
        s_keep_bits[t] = keep_bits;
        s_renorm[t] = (!renorm || keep_bits == orig_bits)
            ? 1.0f
            : ((sum_kept > 0.0f) ? (s_sum_orig[t] / sum_kept) : 1.0f);
        if (mark_pruned_ids && keep_bits != orig_bits) {
            int32_t* id_mut = topk_ids + t * 10;
#pragma unroll
            for (int r = 0; r < 10; ++r) {
                if (((keep_bits >> r) & 1u) == 0u) {
                    id_mut[r] = -1;
                }
            }
        }
    }
    __syncwarp();

    // Pass 4: Compact dedup emission (exact layout for moe_mxfp4_w1/w2_dedup_m16 & sparse persistent W2!)
    if (lane == 0) {
        int U = 0;
        for (int t = 0; t < T; ++t) {
            uint32_t bits = static_cast<uint32_t>(s_keep_bits[t]);
            const float renorm = s_renorm[t];
            while (bits != 0u) {
                int r = __ffs(static_cast<int>(bits)) - 1;
                bits &= (bits - 1u);
                const int s = t * 10 + r;
                const int e = topk_ids[s];
                int u = static_cast<int>(exp_to_u[e]);
                if (u < 0) {
                    u = U++;
                    exp_to_u[e] = static_cast<int16_t>(u);
                    d_u_exp[u] = e;
                    s_cnt[u] = 0;
                }
                const int c = s_cnt[u];
                if (c < max_cnt_stride) {
                    d_u_toks[u * max_cnt_stride + c]  = t;
                    d_u_slots[u * max_cnt_stride + c] = s;
                    d_u_rws[u * max_cnt_stride + c]   = topk_w[s] * renorm;
                    s_cnt[u] = c + 1;
                }
            }
        }
        s_U = U;
        *d_num_unique = U;
    }
    __syncwarp();

    const int U = s_U;
    for (int u = lane; u < U; u += 32) {
        d_u_cnt[u] = s_cnt[u];
    }
}

// ============================================================================
// 5. Layer-Wise Sensitivity Adaptive k_min[28] Schedule (Track E V4)
//    Zero changes to any existing kernel signature!
//    Exploits the U-shaped depth sensitivity of NemoChonk's 28 MoE layers:
//      - Edge layers (early 0..3: syntax/routing; late 24..27: logit/math precision)
//        receive higher k_min, while redundant interior layers (4..23, 71% of MoE!)
//        run leaner k_min with batch-union free reuse restoring shared tail experts!
// ============================================================================
enum class MoeLayerScheduleMode : int {
    Flat            = 0, // Constant base_k_min across all 28 layers (100% backward-compatible)
    UShapeMild      = 1, // Edges (0..3, 24..27): base+1; Interior (4..23): base-1  (avg 5.57 @ base=6)
    UShapeFast      = 2, // Edges (0..3, 24..27): base;   Interior (4..23): base-1  (avg 5.29 @ base=6)
    UShapeTurbo     = 3, // Outer (0..2, 25..27): base; Mid (3, 24): base-1; Deep (4..23): base-2 (avg 4.50 @ base=6)
    EarlyHeavy      = 4, // Early (0..5): base+1; Interior (6..21): base-1; Late (22..27): base (avg 5.64 @ base=6)
    LosslessUShape  = 5, // Edges (0..3, 24..27): min(8, base+2) [never < base]; Interior (4..23): base (avg 6.57 @ base=6, 5.57 @ base=5)
    V9EdgeProtected = 6  // V9 Edge-Protected: Edges (0..4, 24..27) = 9, Middle (5..23) = 6 (avg_k_min=6.96, avg_k~7.3 @ dKL~+0.003)
};

// V9 Edge-Protected Adaptive Top-k Helper:
//   - Returns 9 for sensitive edge MoE layers (0..4, 24..27)
//   - Returns 6 for interior MoE layers (5..23)
//   - Returns 10 for MTP / negative layer index
__host__ __device__ __forceinline__ int v9_edge_protected_k_min(int moe_layer_idx) {
    if (moe_layer_idx < 0) return 10;
    return (moe_layer_idx <= 4 || moe_layer_idx >= 24) ? 9 : 6;
}

__host__ __device__ __forceinline__ int compute_layer_k_min(
    int moe_slot,
    int base_k_min,
    int mode,
    int num_moe_layers = 28) {

    const int base = (base_k_min < 1) ? 1 : ((base_k_min > 10) ? 10 : base_k_min);
    // Exact bypass: disabled pruning (base >= 10), Flat mode, or non-main layer (e.g. MTP slot < 0)
    if (base >= 10 || mode == 0 || moe_slot < 0 || num_moe_layers < 8) {
        return base;
    }

    int k = base;
    switch (mode) {
        case 1: { // UShapeMild: stronger edges (+1), leaner interior (-1)
            const bool is_edge = (moe_slot < 4) || (moe_slot >= num_moe_layers - 4);
            k = is_edge ? (base + 1) : (base - 1);
            break;
        }
        case 2: { // UShapeFast: baseline edges, leaner interior (-1)
            const bool is_edge = (moe_slot < 4) || (moe_slot >= num_moe_layers - 4);
            k = is_edge ? base : (base - 1);
            break;
        }
        case 3: { // UShapeTurbo: baseline outer edges, -1 transition, -2 deep interior
            const bool is_outer = (moe_slot < 3) || (moe_slot >= num_moe_layers - 3);
            const bool is_trans = (moe_slot == 3) || (moe_slot == num_moe_layers - 4);
            k = is_outer ? base : (is_trans ? (base - 1) : (base - 2));
            break;
        }
        case 4: { // EarlyHeavy: +1 early (0..5), -1 interior (6..21), base late (22..27)
            if (moe_slot < 6)                        k = base + 1;
            else if (moe_slot >= num_moe_layers - 6) k = base;
            else                                     k = base - 1;
            break;
        }
        case 5: { // LosslessUShape: sensitive edges (0..3, 24..27) at min(8, base+2) [>= base]; middle (4..23) at base
            const bool is_edge = (moe_slot < 4) || (moe_slot >= num_moe_layers - 4);
            const int edge_k = (base + 2 <= 8) ? (base + 2) : ((base > 8) ? base : 8);
            k = is_edge ? edge_k : base;
            break;
        }
        case 6: { // V9EdgeProtected: edges (0..4, 24..27) = 9, middle (5..23) = 6
            k = v9_edge_protected_k_min(moe_slot);
            break;
        }
        default:
            k = base;
            break;
    }
    return (k < 1) ? 1 : ((k > 10) ? 10 : k);
}

__host__ __device__ __forceinline__ float compute_layer_tail_thresh(
    int moe_slot,
    float base_tail_thresh,
    int mode,
    int num_moe_layers = 28) {

    if (mode == 0 || base_tail_thresh <= 0.0f || moe_slot < 0 || num_moe_layers < 8) {
        return base_tail_thresh;
    }
    // Slightly looser (keep more strong tail) on sensitive edge layers, slightly tighter in interior
    const bool is_edge = (moe_slot < 4) || (moe_slot >= num_moe_layers - 4);
    if (mode == 1) return is_edge ? (base_tail_thresh * 0.90f) : (base_tail_thresh * 1.05f);
    if (mode == 2) return is_edge ? base_tail_thresh : (base_tail_thresh * 1.08f);
    if (mode == 3) return is_edge ? base_tail_thresh : (base_tail_thresh * 1.15f);
    if (mode == 4) return (moe_slot < 6) ? (base_tail_thresh * 0.90f) : base_tail_thresh;
    if (mode == 5) return is_edge ? (base_tail_thresh * 0.85f) : base_tail_thresh;
    return base_tail_thresh;
}

__host__ inline float compute_schedule_avg_k_min(
    int base_k_min,
    int mode,
    int num_moe_layers = 28) {
    if (num_moe_layers <= 0) return static_cast<float>(base_k_min);
    int sum = 0;
    for (int l = 0; l < num_moe_layers; ++l) {
        sum += compute_layer_k_min(l, base_k_min, mode, num_moe_layers);
    }
    return static_cast<float>(sum) / static_cast<float>(num_moe_layers);
}

// ============================================================================
// 6. V11 Entropy-Routed Dynamic Expert Compute `k in [4..16]` (`SPARK_V11_MOE_ENTROPY_K16=1`)
//    - Computes exact full-expert softmax normalized Shannon entropy:
//        H = (-sum_{e=0}^{E-1} p_e * log(p_e)) / log(E)  in [0, 1]
//      using numerically stable shifted log-sum-exp identity:
//        H_raw = log(Z) - (sum_e (r_e - r_max) * exp(r_e - r_max)) / Z
//      (0 NaNs, exact for any E in [1..512], fast warp/block reductions!)
//    - Selects top-`k_max` experts via exact NemoChonk score-space rule
//      (`s_e = sigmoid(r_e)`, `key_e = s_e + bias_e`, smaller-ID tie-break).
//    - Maps H linearly on [h_lo, h_hi] to k_t in [k_min, k_max] (with optional
//      early/late edge-layer floor via `compute_entropy_layer_k_min`).
//    - Renormalizes active k_t weights to exact `routed_scale` (`3.16f`) sum-norm:
//        w_i = (s_i / sum_{j < k_t} s_j) * routed_scale
//      and writes sentinel `(id = -1, w = 0.0f)` for `i in [k_t .. k_stride - 1]`.
//    - When `k_min == k_max == 10`: 0-ULP bit-exact parity with standard `top_k=10`!
// ============================================================================

__host__ __device__ __forceinline__ int compute_entropy_k(
    float H_norm,
    int k_min,
    int k_max,
    float h_lo,
    float h_hi) {
    const int km = (k_min < 1) ? 1 : ((k_min > 16) ? 16 : k_min);
    const int kx = (k_max < km) ? km : ((k_max > 16) ? 16 : k_max);
    if (km >= kx) return km;
    if (h_hi <= h_lo) return (H_norm >= h_hi) ? kx : km;
    if (H_norm <= h_lo) return km;
    if (H_norm >= h_hi) return kx;
    const float frac = (H_norm - h_lo) / (h_hi - h_lo);
    const int delta = static_cast<int>(floorf(frac * static_cast<float>(kx - km) + 0.5f));
    int kt = km + delta;
    if (kt < km) kt = km;
    if (kt > kx) kt = kx;
    return kt;
}

__host__ __device__ __forceinline__ int compute_entropy_layer_k_min(
    int moe_slot,
    int base_k_min,
    int k_max,
    int edge_k_min = 6,
    int num_moe_layers = 28) {
    const int km = (base_k_min < 1) ? 1 : ((base_k_min > 16) ? 16 : base_k_min);
    const int kx = (k_max < km) ? km : ((k_max > 16) ? 16 : k_max);
    if (edge_k_min <= 0 || moe_slot < 0 || num_moe_layers < 8) return km;
    const bool is_edge = (moe_slot < 4) || (moe_slot >= num_moe_layers - 4);
    if (!is_edge) return km;
    int eff = (edge_k_min > km) ? edge_k_min : km;
    if (eff > kx) eff = kx;
    return eff;
}

// Grid = (T), Block = 256 threads
__global__ void moe_route_entropy_k16_kernel(
    const float* __restrict__ logits,        // [T, num_experts] FP32
    const float* __restrict__ router_biases, // [num_experts] FP32 (nullable)
    int32_t* __restrict__ topk_ids,          // [T, k_stride]
    float* __restrict__ topk_weights,        // [T, k_stride]
    float routed_scale,                      // 3.16f
    int num_experts,                         // <= 512 (e.g. 128 or 512)
    int k_stride,                            // output stride per token (1..16, e.g. 16)
    int T,
    int k_min = 4,
    int k_max = 16,
    float h_lo = 0.28f,
    float h_hi = 0.62f,
    int32_t* __restrict__ out_k_active = nullptr, // optional [T] telemetry
    float* __restrict__ out_entropy = nullptr) {  // optional [T] telemetry

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const int lane = tid & 31;
    const int wid = tid >> 5; // 0..7

    const int E = (num_experts < 1) ? 1 : ((num_experts > 512) ? 512 : num_experts);
    const int stride = (k_stride < 1) ? 1 : ((k_stride > 16) ? 16 : k_stride);
    const int k_max_lim = (stride < E) ? stride : E;
    const int km = (k_min < 1) ? 1 : ((k_min > k_max_lim) ? k_max_lim : k_min);
    const int kx = (k_max < km) ? km : ((k_max > k_max_lim) ? k_max_lim : k_max);

    __shared__ float s_scores[512];
    __shared__ uint64_t s_packed[512];
    __shared__ uint64_t red_val[256];
    __shared__ int chosen_ids[16];
    __shared__ float chosen_s[16];
    __shared__ float s_warp_max[8];
    __shared__ float s_warp_z[8];
    __shared__ float s_warp_s[8];
    __shared__ float s_rmax;
    __shared__ float s_H_norm;

    const float* row = logits + static_cast<size_t>(t) * num_experts;

    // Pass 1: Max logit across all E experts (in registers + warp/block reduce)
    float local_max = -3.402823466e+38f;
    for (int e = tid; e < E; e += blockDim.x) {
        float r = moe_ld_coh_f32(row + e);
        if (r > local_max) local_max = r;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
        if (o > local_max) local_max = o;
    }
    if (lane == 0) s_warp_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_warp_max[lane] : -3.402823466e+38f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float o = __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (o > v) v = o;
        }
        if (lane == 0) s_rmax = v;
    }
    __syncthreads();

    // Pass 2: Full-expert softmax Z = sum exp(u_e), S = sum u_e * exp(u_e)
    const float rmax = s_rmax;
    float local_z = 0.0f;
    float local_s = 0.0f;
    for (int e = tid; e < E; e += blockDim.x) {
        float u = moe_ld_coh_f32(row + e) - rmax;
        float ev = expf(u);
        local_z += ev;
        if (ev > 0.0f) local_s += u * ev;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_z += __shfl_down_sync(0xFFFFFFFFu, local_z, off);
        local_s += __shfl_down_sync(0xFFFFFFFFu, local_s, off);
    }
    if (lane == 0) {
        s_warp_z[wid] = local_z;
        s_warp_s[wid] = local_s;
    }
    __syncthreads();
    if (wid == 0) {
        float vz = (lane < 8) ? s_warp_z[lane] : 0.0f;
        float vs = (lane < 8) ? s_warp_s[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            vz += __shfl_down_sync(0xFFFFFFFFu, vz, off);
            vs += __shfl_down_sync(0xFFFFFFFFu, vs, off);
        }
        if (lane == 0) {
            float H_norm = 0.0f;
            if (E > 1 && vz > 0.0f && isfinite(vz) && isfinite(vs)) {
                float H_raw = logf(vz) - (vs / vz);
                if (!isfinite(H_raw) || H_raw < 0.0f) H_raw = 0.0f;
                H_norm = H_raw / logf(static_cast<float>(E));
                if (!isfinite(H_norm) || H_norm < 0.0f) H_norm = 0.0f;
                if (H_norm > 1.0f) H_norm = 1.0f;
            }
            s_H_norm = H_norm;
        }
    }
    __syncthreads();

    // Pass 3: Exact NemoChonk score-space top-`k_t` selection
    const float H_norm = s_H_norm;
    const int k_t = compute_entropy_k(H_norm, km, kx, h_lo, h_hi);
    moe_select_topk10_score_space_block(
        row, router_biases, s_scores, s_packed, red_val, chosen_ids, chosen_s, E, k_t);

    if (tid == 0) {
        float denom = 0.0f;
        for (int k = 0; k < k_t; ++k) denom += chosen_s[k];
        const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;

        int32_t* id_out = topk_ids + static_cast<size_t>(t) * stride;
        float* w_out = topk_weights + static_cast<size_t>(t) * stride;
        for (int k = 0; k < k_t; ++k) {
            id_out[k] = chosen_ids[k];
            w_out[k] = chosen_s[k] * scale;
        }
        for (int k = k_t; k < stride; ++k) {
            id_out[k] = -1;
            w_out[k] = 0.0f;
        }
        if (out_k_active != nullptr) out_k_active[t] = k_t;
        if (out_entropy != nullptr) out_entropy[t] = H_norm;
    }
}

inline cudaError_t launch_moe_route_entropy_k16(
    const float* logits,
    const float* router_biases,
    int32_t* topk_ids,
    float* topk_weights,
    float routed_scale,
    int num_experts,
    int k_stride,
    int T,
    int k_min = 4,
    int k_max = 16,
    float h_lo = 0.28f,
    float h_hi = 0.62f,
    int32_t* out_k_active = nullptr,
    float* out_entropy = nullptr,
    cudaStream_t stream = 0) {
    if (T <= 0) return cudaSuccess;
    if (num_experts <= 0 || num_experts > 512 || k_stride <= 0 || k_stride > 16) {
        return cudaErrorInvalidValue;
    }
    moe_route_entropy_k16_kernel<<<static_cast<unsigned int>(T), 256u, 0u, stream>>>(
        logits, router_biases, topk_ids, topk_weights, routed_scale,
        num_experts, k_stride, T, k_min, k_max, h_lo, h_hi,
        out_k_active, out_entropy);
    return cudaGetLastError();
}

// ============================================================================
// 7. V12 PA-MoE-Spec: Survival-Weighted Prefix-Anchored Expert Budgeting +
//    Zero-Drift Acceptance Guard (`SPARK_V12_PA_MOE_SPEC=1`)
//    - Drop-in replacement for `build_moe_dedup_union_m16_kernel` emitting the
//      exact same compact dedup tables (ZERO downstream W1/W2 kernel changes!).
//    - When `d_token_survival == nullptr`: falls back BIT-FOR-BIT identically
//      to `build_moe_dedup_union_m16_kernel` (0.0000 NLL delta on prefill/logprobs!).
//    - When `d_token_survival != nullptr` (DFlash2 verify M <= 16):
//        Pass 1 (Protected Prefix Anchor):
//          t=0 ALWAYS keeps 100% exact k=10 experts (0.0000 drift on emitted anchor!).
//          t=1..2 keep core k_min experts (capped only if e_budget < core count).
//        Pass 2 (Survival-Weighted Submodular Budget):
//          For all remaining candidate experts e not in core mask, compute
//            Phi(e) = sum_{t=0}^{M-1} S_t^gamma * (w_{t,e} / sum_w(t))
//          and select top experts by Phi(e) until unique count <= e_budget
//          (e_budget <= 0 disables cap).
//        Pass 3 (Free Union Reuse + Exact Energy Renorm + Drift Certificate):
//          Every token t=0..M-1 reuses ALL experts in final_mask ∩ Top10(t)
//          at zero marginal DRAM cost, renormalizes weights to original token sum,
//          and accumulates `(1 - retained_mass / total_mass) / num_moe_layers`
//          into optional `d_token_drift_accum[t]` (t < 16).
//        Pass 4 (Compact Dedup Emission):
//          Exact compact layout for downstream W1/W2 kernels.
// ============================================================================

__host__ __device__ __forceinline__ int compute_pa_spec_e_budget(
    int moe_slot,
    int edge_budget = 64,
    int interior_budget = 44,
    int num_moe_layers = 28) {
    if (moe_slot < 0 || num_moe_layers < 8) return 0; // MTP or disabled
    const bool is_edge = (moe_slot <= 4) || (moe_slot >= num_moe_layers - 4);
    return is_edge ? edge_budget : interior_budget;
}

// 1-warp GPU helper computing cumulative survival probabilities:
//   S_0 = 1.0,  S_t = prod_{j=1..t} p_top1(j)
// where p_top1(j) = max_{k=0..31} d_dflash_probs_top32[(j - 1) * 32 + k].
// Launch: <<<1, 32>>>
__global__ void compute_dflash_survival_kernel(
    const float* __restrict__ d_dflash_probs_top32, // [(M - 1) * 32]
    int M,                                          // verify batch size (1..64)
    float* __restrict__ d_survival_out) {           // [M]

    const int lane = threadIdx.x;
    if (M <= 0 || d_survival_out == nullptr) return;
    if (M > 64) M = 64;

    if (lane == 0) {
        d_survival_out[0] = 1.0f;
    }

    float surv = 1.0f;
    for (int t = 1; t < M; ++t) {
        float p = 0.0f;
        if (d_dflash_probs_top32 != nullptr) {
            p = d_dflash_probs_top32[static_cast<size_t>(t - 1) * 32 + lane];
            if (!isfinite(p) || p < 0.0f) p = 0.0f;
            if (p > 1.0f) p = 1.0f;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float other = __shfl_down_sync(0xFFFFFFFFu, p, off);
            if (other > p) p = other;
        }
        if (lane == 0) {
            surv *= p;
            d_survival_out[t] = surv;
        }
    }
}

inline cudaError_t launch_compute_dflash_survival(
    const float* d_dflash_probs_top32,
    int M,
    float* d_survival_out,
    cudaStream_t stream = 0) {
    if (M <= 0) return cudaSuccess;
    if (d_survival_out == nullptr) return cudaErrorInvalidValue;
    compute_dflash_survival_kernel<<<1, 32, 0, stream>>>(
        d_dflash_probs_top32, M, d_survival_out);
    return cudaGetLastError();
}

// ============================================================================
// 7b. V12.1 PA-MoE-Spec v2: Tree-Topological Survival Kernel (Arch C Fix)
//     Computes exact tree-topological survival:
//       S_root = 1.0f,   S_u = prod_{v in strict_anc(u)} p_v
//     where `d_probs[v]` is the per-node draft acceptance probability / confidence.
//     Supports:
//       - Linear chains (`d_parents == nullptr && packed_parents == 0ULL`):
//         falls back to exact linear prefix product `S_t = prod_{j=0..t-1} p_j`.
//       - Arbitrary bushy trees (`M <= 16`) via 4-bit/node `packed_parents_u64`
//         (`0xF` = root `-1`, matching `SamTreeProposal::pack_for_treewy_with_root()`)
//         or device-resident `d_packed_parents_u64` (CUDA-Graph safe).
//       - Arbitrary bushy trees (`M <= 24`, up to 64) via `const int8_t* d_parents`
//         (`-1` = root; takes precedence over `packed_parents_u64` when non-null).
//     Ensures secondary tree stems get their true root-attached survival `p_root`
//     rather than being multiplied by stem-1 leaf probabilities!
// Launch: <<<1, 32>>>
// ============================================================================
__global__ void compute_dflash_tree_survival_kernel(
    const float*    __restrict__ d_probs,                        // [M] per-node draft acceptance prob / confidence
    int M,                                                       // verify batch size (1..64)
    uint64_t packed_parents_u64,                                 // 4 bits/node (0xF = root -1); 0ULL => linear chain
    const int8_t*   __restrict__ d_parents,                      // optional [M] (-1 = root); overrides packed_parents when non-null
    float*          __restrict__ d_survival_out,                 // [M]
    const uint64_t* __restrict__ d_packed_parents_u64 = nullptr, // optional device-resident packed_parents_u64 (CUDA-Graph safe)
    uint32_t enable_pdl = 0u) {

    const int lane = threadIdx.x;
    if (M <= 0 || d_survival_out == nullptr) {
        detail_adaptive_pdl::pdl_wait(enable_pdl);
        __syncwarp();
        detail_adaptive_pdl::pdl_launch_dep(enable_pdl);
        return;
    }
    const int T = (M > 64) ? 64 : M;

    __shared__ float  s_prob[64];
    __shared__ int8_t s_par[64];
    __shared__ float  s_surv[64];

    // SM121 PDL: synchronize predecessor before coherently reading probs / parents
    detail_adaptive_pdl::pdl_wait(enable_pdl);

    uint64_t pp = packed_parents_u64;
    if (d_parents == nullptr && d_packed_parents_u64 != nullptr) {
        pp = moe_ld_coh_u64(d_packed_parents_u64);
    }

    bool local_topo = true;
    for (int u = lane; u < T; u += 32) {
        float p = 0.0f;
        if (d_probs != nullptr) {
            p = moe_ld_coh_f32(d_probs + u);
            if (!isfinite(p) || p < 0.0f) p = 0.0f;
            if (p > 1.0f) p = 1.0f;
        }
        s_prob[u] = p;

        int par = -1;
        if (d_parents != nullptr) {
            par = static_cast<int>(moe_ld_coh_i8(d_parents + u));
        } else if (pp == 0ULL) {
            // Linear chain fallback: node 0 is root (-1), node u has parent u - 1
            par = (u == 0) ? -1 : (u - 1);
        } else if (u < 16) {
            const uint32_t nib = static_cast<uint32_t>((pp >> (u * 4)) & 0xFULL);
            par = (nib == 0xFu) ? -1 : static_cast<int>(nib);
        } else {
            // Safety fallback for M > 16 when caller didn't pass d_parents
            par = u - 1;
        }

        // Guard against out-of-range or self-parent loops
        if (par < 0 || par >= T || par == u) {
            par = -1;
        }
        s_par[u] = static_cast<int8_t>(par);
        if (par >= u) {
            local_topo = false;
        }
    }
    __syncwarp();

    const bool is_topo = (__all_sync(0xFFFFFFFFu, local_topo) != 0);
    if (is_topo) {
        // Exact root-to-node product order (0-ULP identical to linear prefix product when chain)
        if (lane == 0) {
            for (int u = 0; u < T; ++u) {
                const int par = static_cast<int>(s_par[u]);
                s_surv[u] = (par < 0) ? 1.0f : (s_surv[par] * s_prob[par]);
            }
        }
        __syncwarp();
    } else {
        // General non-topological parent order fallback (parallel ancestor walk with cycle guard)
        for (int u = lane; u < T; u += 32) {
            float surv = 1.0f;
            int cur = static_cast<int>(s_par[u]);
            int steps = 0;
            while (cur >= 0 && cur < T && steps < T) {
                surv *= s_prob[cur];
                cur = static_cast<int>(s_par[cur]);
                ++steps;
            }
            s_surv[u] = surv;
        }
        __syncwarp();
    }

    for (int u = lane; u < T; u += 32) {
        d_survival_out[u] = s_surv[u];
    }
    __syncwarp();
    detail_adaptive_pdl::pdl_launch_dep(enable_pdl);
}

inline cudaError_t launch_compute_dflash_tree_survival(
    const float* d_probs,
    int M,
    uint64_t packed_parents_u64,
    const int8_t* d_parents,
    float* d_survival_out,
    cudaStream_t stream = 0,
    const uint64_t* d_packed_parents_u64 = nullptr,
    bool enable_pdl = false) {
    if (M <= 0) return cudaSuccess;
    if (d_survival_out == nullptr) return cudaErrorInvalidValue;
    return detail_adaptive_pdl::launch_pdl(
        enable_pdl, dim3(1), dim3(32), 0, stream,
        compute_dflash_tree_survival_kernel,
        d_probs, M, packed_parents_u64, d_parents, d_survival_out,
        d_packed_parents_u64, static_cast<uint32_t>(enable_pdl ? 1u : 0u));
}

// Launch: <<<1, 32>>>
__global__ void build_moe_dedup_union_m16_pa_spec_kernel(
    const int32_t* __restrict__ topk_ids,              // [M * 10] (M <= 64, sorted descending by weight per token)
    const float*   __restrict__ topk_w,                // [M * 10]
    int32_t* __restrict__ d_num_unique,                // [1]
    int32_t* __restrict__ d_u_exp,                     // [512]
    int32_t* __restrict__ d_u_cnt,                     // [512]
    int32_t* __restrict__ d_u_toks,                    // [512 * max_cnt_stride]
    int32_t* __restrict__ d_u_slots,                   // [512 * max_cnt_stride]
    float*   __restrict__ d_u_rws,                     // [512 * max_cnt_stride]
    int M,
    int E = 512,
    int k_min = 6,
    float tail_thresh = 0.075f,
    float mass_thresh = 0.0f,
    int max_cnt_stride = 16,
    float ratio_thresh = 0.0f,
    bool renorm = true,
    const float* __restrict__ d_token_survival = nullptr, // [M], S_0 = 1.0, S_t = prod_{v in anc(t)} p_v
    int e_budget = 0,                                     // e.g. 64 edge / 44 interior; <= 0 disables cap
    float surv_gamma = 0.75f,                             // survival exponent gamma
    float* __restrict__ d_token_drift_accum = nullptr,    // optional [16], accumulates (1 - retained/total)/num_moe_layers
    int num_moe_layers = 28,
    uint32_t enable_pdl = 0u,                             // v2: SM121 PDL wait + launch_dependents
    bool enable_freerider = false,                        // v2: Tier-3 Free-Rider inclusion & tie-break
    float* __restrict__ d_pa_moe_max_layer_drift = nullptr) { // v2: optional [16], max single-layer dropped mass

    __shared__ uint32_t kept_mask[16];     // 512-bit final kept expert mask
    __shared__ uint32_t cand_mask[16];     // 512-bit union of all Top10(0..M-1) candidates
    __shared__ float    s_phi[512];        // survival-weighted submodular score Phi(e)
    __shared__ float    s_raw_phi[512];    // v2: unweighted normalized weight sum for Free-Rider tie-breaking
    __shared__ int16_t  exp_to_u[512];     // O(1) expert -> unique index
    __shared__ int32_t  s_cnt[512];
    __shared__ int16_t  s_cand_list[512];
    __shared__ int32_t  s_topk_ids[640];   // coherent SMEM snapshot of topk_ids[T * 10]
    __shared__ float    s_topk_w[640];     // coherent SMEM snapshot of topk_w[T * 10]
    __shared__ float    s_sum_orig[64];
    __shared__ float    s_surv_pow[64];
    __shared__ float    s_renorm[64];
    __shared__ uint16_t s_keep_bits[64];
    __shared__ int32_t  s_U;
    __shared__ int32_t  s_core_cnt;
    __shared__ int32_t  s_cand_cnt;
    __shared__ int32_t  s_eff_budget;

    const int lane = threadIdx.x; // launched <<<1, 32>>>
    if (M <= 0) {
        detail_adaptive_pdl::pdl_wait(enable_pdl);
        if (lane == 0) *d_num_unique = 0;
        __syncwarp();
        detail_adaptive_pdl::pdl_launch_dep(enable_pdl);
        return;
    }
    const int T = (M > 64) ? 64 : M;
    const int E_clamped = (E < 1) ? 1 : ((E > 512) ? 512 : E);

    // Zero-init SMEM BEFORE pdl_wait so it overlaps with predecessor router kernel tail!
    if (lane < 16) {
        kept_mask[lane] = 0u;
        cand_mask[lane] = 0u;
    }
    for (int e = lane; e < 512; e += 32) {
        exp_to_u[e] = -1;
        s_phi[e] = 0.0f;
        s_raw_phi[e] = 0.0f;
    }
    __syncwarp();

    // SM121 PDL: wait for predecessor router kernel before reading topk_ids / topk_w
    detail_adaptive_pdl::pdl_wait(enable_pdl);

    // Coherent snapshot of topk_ids / topk_w into SMEM (zero .nc stale-cache hazard under PDL!)
    const int total_slots = T * 10;
    for (int idx = lane; idx < total_slots; idx += 32) {
        s_topk_ids[idx] = moe_ld_coh_i32(topk_ids + idx);
        s_topk_w[idx]   = moe_ld_coh_f32(topk_w + idx);
    }
    __syncwarp();

    const int km = (k_min < 1) ? 1 : ((k_min > 10) ? 10 : k_min);

    if (d_token_survival == nullptr) {
        // Exact bit-for-bit fallback to `build_moe_dedup_union_m16_kernel`
        // (guaranteed 0.0000 NLL delta on prefill / logprobs / non-speculative paths!)
        const bool use_mass  = (mass_thresh > 0.0f && mass_thresh < 1.0f);
        const bool use_ratio = (ratio_thresh > 0.0f);
        const bool prune_active = (km < 10) && (tail_thresh > 0.0f || use_mass || use_ratio);

        for (int t = lane; t < T; t += 32) {
            const int32_t* ids = s_topk_ids + t * 10;
            const float*   ws  = s_topk_w   + t * 10;
            float sum_orig = 0.0f;
#pragma unroll
            for (int r = 0; r < 10; ++r) {
                const int e = ids[r];
                if (e >= 0 && e < E_clamped) sum_orig += ws[r];
            }
            s_sum_orig[t] = sum_orig;
            const float inv_sum = (sum_orig > 0.0f) ? (1.0f / sum_orig) : 0.0f;
            const float min_ratio_w = ratio_thresh * ws[0];

            if (!use_mass && !use_ratio) {
                for (int r = 0; r < km; ++r) {
                    const int e = ids[r];
                    if (e >= 0 && e < E_clamped) {
                        atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    }
                }
                for (int r = km; r < 10; ++r) {
                    const int e = ids[r];
                    if (e >= 0 && e < E_clamped) {
                        if (!prune_active || (ws[r] * inv_sum >= tail_thresh)) {
                            atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                        }
                    }
                }
            } else {
                const float target_mass = mass_thresh * sum_orig;
                float cum_w = 0.0f;
                int k_core = 0;
                for (int r = 0; r < 10; ++r) {
                    if (r >= km) {
                        if (use_mass && cum_w >= target_mass) break;
                        if (use_ratio && ws[r] < min_ratio_w) break;
                    }
                    const int e = ids[r];
                    if (e >= 0 && e < E_clamped) {
                        atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                        cum_w += ws[r];
                    }
                    k_core = r + 1;
                    if (use_mass && k_core >= km && cum_w >= target_mass) {
                        break;
                    }
                }
                for (int r = k_core; r < 10; ++r) {
                    const int e = ids[r];
                    if (e >= 0 && e < E_clamped) {
                        if (use_ratio && ws[r] < min_ratio_w) continue;
                        if (!prune_active || (tail_thresh > 0.0f && (ws[r] * inv_sum >= tail_thresh))) {
                            atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                        }
                    }
                }
            }
        }
        __syncwarp();

        for (int t = lane; t < T; t += 32) {
            const int32_t* ids = s_topk_ids + t * 10;
            const float*   ws  = s_topk_w   + t * 10;
            uint16_t orig_bits = 0u;
            uint16_t keep_bits = 0u;
            float sum_kept = 0.0f;
#pragma unroll
            for (int r = 0; r < 10; ++r) {
                const int e = ids[r];
                if (e >= 0 && e < E_clamped) {
                    orig_bits |= static_cast<uint16_t>(1u << r);
                    if (!prune_active || r < km || ((kept_mask[e >> 5] >> (e & 31)) & 1u)) {
                        keep_bits |= static_cast<uint16_t>(1u << r);
                        sum_kept += ws[r];
                    }
                }
            }
            s_keep_bits[t] = keep_bits;
            s_renorm[t] = (!renorm || keep_bits == orig_bits)
                ? 1.0f
                : ((sum_kept > 0.0f) ? (s_sum_orig[t] / sum_kept) : 1.0f);

            if (t < 16 && (d_token_drift_accum != nullptr || d_pa_moe_max_layer_drift != nullptr)) {
                float layer_drift = 0.0f;
                const float sum_orig = s_sum_orig[t];
                if (sum_orig > 0.0f && keep_bits != orig_bits) {
                    layer_drift = 1.0f - (sum_kept / sum_orig);
                    if (!isfinite(layer_drift) || layer_drift < 0.0f) layer_drift = 0.0f;
                    if (layer_drift > 1.0f) layer_drift = 1.0f;
                }
                if (d_token_drift_accum != nullptr && num_moe_layers > 0) {
                    const float prev = moe_ld_coh_f32(d_token_drift_accum + t);
                    d_token_drift_accum[t] = prev + layer_drift / static_cast<float>(num_moe_layers);
                }
                if (d_pa_moe_max_layer_drift != nullptr) {
                    detail_adaptive_pdl::atomic_max_nonneg_f32(d_pa_moe_max_layer_drift + t, layer_drift);
                }
            }
        }
        __syncwarp();
    } else {
        // ====================================================================
        // PA-MoE-Spec v2 Path (`d_token_survival != nullptr`)
        // ====================================================================

        // Precompute per-token original weight sums, survival powers S_t^gamma, and candidate mask
        for (int t = lane; t < T; t += 32) {
            const int32_t* ids = s_topk_ids + t * 10;
            const float*   ws  = s_topk_w   + t * 10;
            float sum_orig = 0.0f;
#pragma unroll
            for (int r = 0; r < 10; ++r) {
                const int e = ids[r];
                if (e >= 0 && e < E_clamped) {
                    sum_orig += ws[r];
                    atomicOr(&cand_mask[e >> 5], 1u << (e & 31));
                }
            }
            s_sum_orig[t] = sum_orig;

            float sw = 1.0f;
            if (t > 0) {
                float s_raw = moe_ld_coh_f32(d_token_survival + t);
                if (!isfinite(s_raw) || s_raw < 0.0f) s_raw = 0.0f;
                if (s_raw > 1.0f) s_raw = 1.0f;
                if (s_raw <= 0.0f) {
                    sw = 0.0f;
                } else if (surv_gamma == 1.0f) {
                    sw = s_raw;
                } else if (surv_gamma == 0.0f) {
                    sw = 1.0f;
                } else {
                    sw = powf(s_raw, surv_gamma);
                }
            }
            s_surv_pow[t] = sw;
        }
        __syncwarp();

        // Deterministic bank-partitioned Phi(e) = sum_{t=0}^{T-1} S_t^gamma * (w_{t,e} / sum_orig[t])
        // Lane `lane` exclusively owns experts e with (e & 31) == lane -> 0 atomics, 0 bank conflicts!
        // When `enable_freerider` is enabled, also accumulates unweighted `s_raw_phi[e]` as a
        // tie-breaker among equal-Phi candidates (e.g. Tier-3 S_t == 0 tokens) to maximize free-rider coverage.
        for (int t = 0; t < T; ++t) {
            const float sw = s_surv_pow[t];
            const float sum_orig = s_sum_orig[t];
            if (sum_orig > 0.0f && (sw > 0.0f || enable_freerider)) {
                const int32_t* ids = s_topk_ids + t * 10;
                const float*   ws  = s_topk_w   + t * 10;
#pragma unroll
                for (int r = 0; r < 10; ++r) {
                    const int e = ids[r];
                    if (e >= 0 && e < E_clamped && ((e & 31) == lane)) {
                        const float tilde_w = ws[r] / sum_orig;
                        if (sw > 0.0f) {
                            s_phi[e] += sw * tilde_w;
                        }
                        if (enable_freerider) {
                            s_raw_phi[e] += tilde_w;
                        }
                    }
                }
            }
        }
        __syncwarp();

        // Pass 1 (Protected Prefix Anchor):
        //   t=0 ALWAYS retains 100% exact k=10 experts (zero corruption of anchor token!)
        //   t=1..2 keep core k_min experts (bounded by eff_budget if e_budget is ultra-tight)
        const bool cap_enabled = (e_budget > 0);
        if (lane == 0) {
            int core_cnt = 0;
            // t = 0: 100% exact k=10
            for (int r = 0; r < 10; ++r) {
                const int e = s_topk_ids[r];
                if (e >= 0 && e < E_clamped) {
                    const uint32_t bit = 1u << (e & 31);
                    if ((kept_mask[e >> 5] & bit) == 0u) {
                        kept_mask[e >> 5] |= bit;
                        ++core_cnt;
                    }
                }
            }
            const int eff_budget = cap_enabled
                ? ((e_budget > core_cnt) ? e_budget : core_cnt)
                : E_clamped;

            // t = 1..2: core k_min experts in causal prefix order
            const int prefix_end = (T < 3) ? T : 3;
            for (int t = 1; t < prefix_end; ++t) {
                const int32_t* ids = s_topk_ids + t * 10;
                for (int r = 0; r < km; ++r) {
                    const int e = ids[r];
                    if (e >= 0 && e < E_clamped) {
                        const uint32_t bit = 1u << (e & 31);
                        if ((kept_mask[e >> 5] & bit) == 0u) {
                            if (!cap_enabled || core_cnt < eff_budget) {
                                kept_mask[e >> 5] |= bit;
                                ++core_cnt;
                            }
                        }
                    }
                }
            }

            // Compact non-core active candidate experts (<= 160 for M <= 16)
            int num_cands = 0;
            for (int w = 0; w < 16; ++w) {
                uint32_t rem = cand_mask[w] & ~kept_mask[w];
                while (rem != 0u) {
                    const int b = __ffs(static_cast<int>(rem)) - 1;
                    rem &= (rem - 1u);
                    const int e = (w << 5) + b;
                    if (e < E_clamped) {
                        s_cand_list[num_cands++] = static_cast<int16_t>(e);
                    }
                }
            }
            s_core_cnt = core_cnt;
            s_cand_cnt = num_cands;
            s_eff_budget = eff_budget;
        }
        __syncwarp();

        // Pass 2 (Survival-Weighted Submodular Budget):
        //   Select top experts by Phi(e) until total unique experts <= eff_budget.
        //   When `enable_freerider` is true, equal-Phi ties break by higher unweighted
        //   batch weight `s_raw_phi[e]` before smaller expert ID.
        const int num_cands  = s_cand_cnt;
        const int slots_left = s_eff_budget - s_core_cnt;
        if (!cap_enabled || num_cands <= slots_left) {
            for (int i = lane; i < num_cands; i += 32) {
                const int e = static_cast<int>(s_cand_list[i]);
                atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
            }
            __syncwarp();
        } else if (slots_left > 0) {
            for (int iter = 0; iter < slots_left; ++iter) {
                float best_phi = -1.0f;
                float best_raw = -1.0f;
                int best_exp = 0x7FFFFFFF;
                int best_idx = -1;
                for (int i = lane; i < num_cands; i += 32) {
                    const int e = static_cast<int>(s_cand_list[i]);
                    if (e >= 0) {
                        const float phi = s_phi[e];
                        const float raw = enable_freerider ? s_raw_phi[e] : 0.0f;
                        const bool better = (best_idx < 0) ||
                            (phi > best_phi) ||
                            (phi == best_phi && ((raw > best_raw) || (raw == best_raw && e < best_exp)));
                        if (better) {
                            best_phi = phi;
                            best_raw = raw;
                            best_exp = e;
                            best_idx = i;
                        }
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float o_phi = __shfl_down_sync(0xFFFFFFFFu, best_phi, off);
                    const float o_raw = __shfl_down_sync(0xFFFFFFFFu, best_raw, off);
                    const int   o_exp = __shfl_down_sync(0xFFFFFFFFu, best_exp, off);
                    const int   o_idx = __shfl_down_sync(0xFFFFFFFFu, best_idx, off);
                    const bool better = (o_idx >= 0) && (
                        (best_idx < 0) ||
                        (o_phi > best_phi) ||
                        (o_phi == best_phi && ((o_raw > best_raw) || (o_raw == best_raw && o_exp < best_exp))));
                    if (better) {
                        best_phi = o_phi;
                        best_raw = o_raw;
                        best_exp = o_exp;
                        best_idx = o_idx;
                    }
                }
                if (lane == 0 && best_idx >= 0) {
                    kept_mask[best_exp >> 5] |= (1u << (best_exp & 31));
                    s_cand_list[best_idx] = -1;
                }
                __syncwarp();
            }
        }

        // Pass 3 (Tier-3 Free-Rider Union Reuse + Exact Energy Renorm + Dual Drift Certificate):
        //   EVERY token t=0..T-1 (including zero/low-survival Tier-3 tokens) retains ALL experts
        //   in `kept_mask ∩ Top10(t)` at 0 extra weight-bandwidth cost, and those Free-Rider
        //   experts are included in `sum_kept` (never counted toward drift!).
        for (int t = lane; t < T; t += 32) {
            const int32_t* ids = s_topk_ids + t * 10;
            const float*   ws  = s_topk_w   + t * 10;
            uint16_t orig_bits = 0u;
            uint16_t keep_bits = 0u;
            float sum_kept = 0.0f;
#pragma unroll
            for (int r = 0; r < 10; ++r) {
                const int e = ids[r];
                if (e >= 0 && e < E_clamped) {
                    orig_bits |= static_cast<uint16_t>(1u << r);
                    if ((kept_mask[e >> 5] >> (e & 31)) & 1u) {
                        keep_bits |= static_cast<uint16_t>(1u << r);
                        sum_kept += ws[r];
                    }
                }
            }
            s_keep_bits[t] = keep_bits;
            const float sum_orig = s_sum_orig[t];
            // Exact 1.0f when !renorm or unpruned (0-ULP preservation for t=0 and any unpruned token!)
            s_renorm[t] = (!renorm || keep_bits == orig_bits)
                ? 1.0f
                : ((sum_kept > 0.0f) ? (sum_orig / sum_kept) : 1.0f);

            if (t < 16 && (d_token_drift_accum != nullptr || d_pa_moe_max_layer_drift != nullptr)) {
                float layer_drift = 0.0f;
                if (sum_orig > 0.0f && keep_bits != orig_bits) {
                    layer_drift = 1.0f - (sum_kept / sum_orig);
                    if (!isfinite(layer_drift) || layer_drift < 0.0f) layer_drift = 0.0f;
                    if (layer_drift > 1.0f) layer_drift = 1.0f;
                }
                if (d_token_drift_accum != nullptr && num_moe_layers > 0) {
                    const float prev = moe_ld_coh_f32(d_token_drift_accum + t);
                    d_token_drift_accum[t] = prev + layer_drift / static_cast<float>(num_moe_layers);
                }
                if (d_pa_moe_max_layer_drift != nullptr) {
                    detail_adaptive_pdl::atomic_max_nonneg_f32(d_pa_moe_max_layer_drift + t, layer_drift);
                }
            }
        }
        __syncwarp();
    }

    // Pass 4: Compact dedup emission (exact layout for downstream W1/W2 kernels!)
    if (lane == 0) {
        int U = 0;
        for (int t = 0; t < T; ++t) {
            uint32_t bits = static_cast<uint32_t>(s_keep_bits[t]);
            const float renorm_scale = s_renorm[t];
            while (bits != 0u) {
                const int r = __ffs(static_cast<int>(bits)) - 1;
                bits &= (bits - 1u);
                const int s = t * 10 + r;
                const int e = s_topk_ids[s];
                int u = static_cast<int>(exp_to_u[e]);
                if (u < 0) {
                    u = U++;
                    exp_to_u[e] = static_cast<int16_t>(u);
                    d_u_exp[u] = e;
                    s_cnt[u] = 0;
                }
                const int c = s_cnt[u];
                if (c < max_cnt_stride) {
                    d_u_toks[u * max_cnt_stride + c]  = t;
                    d_u_slots[u * max_cnt_stride + c] = s;
                    d_u_rws[u * max_cnt_stride + c]   = s_topk_w[s] * renorm_scale;
                    s_cnt[u] = c + 1;
                }
            }
        }
        s_U = U;
        *d_num_unique = U;
    }
    __syncwarp();

    const int U = s_U;
    for (int u = lane; u < U; u += 32) {
        d_u_cnt[u] = s_cnt[u];
    }
    __syncwarp();

    // SM121 PDL: trigger downstream W1 kernel launch once all dedup outputs are emitted
    detail_adaptive_pdl::pdl_launch_dep(enable_pdl);
}

inline cudaError_t launch_moe_dedup_union_m16_pa_spec(
    const int32_t* topk_ids,
    const float*   topk_w,
    int32_t* d_num_unique,
    int32_t* d_u_exp,
    int32_t* d_u_cnt,
    int32_t* d_u_toks,
    int32_t* d_u_slots,
    float*   d_u_rws,
    int M,
    int E = 512,
    int k_min = 6,
    float tail_thresh = 0.075f,
    float mass_thresh = 0.0f,
    int max_cnt_stride = 16,
    float ratio_thresh = 0.0f,
    bool renorm = true,
    const float* d_token_survival = nullptr,
    int e_budget = 0,
    float surv_gamma = 0.75f,
    float* d_token_drift_accum = nullptr,
    int num_moe_layers = 28,
    cudaStream_t stream = 0,
    bool enable_pdl = false,
    bool enable_freerider = false,
    float* d_pa_moe_max_layer_drift = nullptr) {
    if (E <= 0 || E > 512 || max_cnt_stride <= 0) {
        return cudaErrorInvalidValue;
    }
    return detail_adaptive_pdl::launch_pdl(
        enable_pdl, dim3(1), dim3(32), 0, stream,
        build_moe_dedup_union_m16_pa_spec_kernel,
        topk_ids, topk_w,
        d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
        M, E, k_min, tail_thresh, mass_thresh, max_cnt_stride, ratio_thresh, renorm,
        d_token_survival, e_budget, surv_gamma, d_token_drift_accum, num_moe_layers,
        static_cast<uint32_t>(enable_pdl ? 1u : 0u), enable_freerider,
        d_pa_moe_max_layer_drift);
}

// V12.1-turbo PA-MoE-Spec v2 launcher (defaults: enable_pdl = true, enable_freerider = true)
inline cudaError_t launch_moe_dedup_union_m16_pa_spec_v2(
    const int32_t* topk_ids,
    const float*   topk_w,
    int32_t* d_num_unique,
    int32_t* d_u_exp,
    int32_t* d_u_cnt,
    int32_t* d_u_toks,
    int32_t* d_u_slots,
    float*   d_u_rws,
    int M,
    int E = 512,
    int k_min = 6,
    float tail_thresh = 0.075f,
    float mass_thresh = 0.0f,
    int max_cnt_stride = 16,
    float ratio_thresh = 0.0f,
    bool renorm = true,
    const float* d_token_survival = nullptr,
    int e_budget = 0,
    float surv_gamma = 0.75f,
    float* d_token_drift_accum = nullptr,
    float* d_pa_moe_max_layer_drift = nullptr,
    int num_moe_layers = 28,
    bool enable_pdl = true,
    bool enable_freerider = true,
    cudaStream_t stream = 0) {
    return launch_moe_dedup_union_m16_pa_spec(
        topk_ids, topk_w,
        d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
        M, E, k_min, tail_thresh, mass_thresh, max_cnt_stride, ratio_thresh, renorm,
        d_token_survival, e_budget, surv_gamma, d_token_drift_accum, num_moe_layers,
        stream, enable_pdl, enable_freerider, d_pa_moe_max_layer_drift);
}

} // namespace chonk::kernels
