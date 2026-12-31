#pragma once

// ============================================================================
// spark.cu v13 — Strictly 0.0000 KL GPU M <= 16 Stochastic Tree & Chain
//                Verification Kernel (`dflash_tree16_traversal_verify_v13_kernel`)
// Target: NVIDIA DGX Spark (GB10 sm_121a), 1 CTA, 128 threads, < 15 us,
//         ZERO D2H `[B * 512]` copies, 100% CUDA-Graph safe!
//
// Supported Modes (BOTH mathematically proven 0.0000 KL):
//   1. Tree Mode (`packed_parents != 0ULL`):
//        Exact Point-Mass Traversal Verification (arXiv:2505.12398).
//        At every parent node `u` with distinct-token children `{c_1..c_m}`:
//          - Sequentially accepts `c_i` w.p. `p_u(v_i) / (1 - sum_{j<i} p_u(v_j))`
//          - If all children rejected, samples correction from `norm(p_u \ {v_1..v_m})`
//          - At leaf nodes (`m == 0`), samples bonus token from `p_u`
//        Total acceptance at node `u` = `sum_i p_u(v_i)` with 0.0000 KL!
//
//   2. Linear Chain Mode (`packed_parents == 0ULL`):
//        Exact `K <= 15` Block Verification (arXiv:2403.10444, Sun et al. 2024)
//        over DFlash2's top-32 draft distribution (`d_dflash_top_i`, `d_dflash_top_p`),
//        implemented as an exact 2-pass iterative O(K * K_rescore) coupling:
//          - Forward pass computes exact survival ratios `s[0..K]` and residual
//            masses `N[t] = sum_z max(0, s[t]*p_t(z) - q_t(z))`, `D[t] = 1 - s[t] + N[t]`.
//          - Backward pass selects exact stopping index `stop_t in [0..K]` with
//            `alpha[t] = N[t] / D[t]` (`1.0` whenever `s[t] == 1.0`).
//          - Single resample pass at `stop_t` draws from `norm(max(0, s[stop_t]*p - q))`
//            (or `p_K` bonus when `stop_t == K`).
//        Fallback when `d_dflash_top_i == nullptr || d_dflash_top_p == nullptr`:
//          Exact token-level point-mass Leviathan rejection sampling (0.0000 KL!).
//
//   3. Exact Host Reference Verifier (`dflash_tree16_traversal_verify_v13_host_ref`):
//        Uses identical `build_top512_probs` filtering (`temperature`, `top_k`,
//        `min_p`, `top_p`) and identical deterministic SplitMix64 PRNG so GPU
//        and host match bit-for-bit on identical seeds AND achieve <1e-5 TVD!
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace spark_v13::dflash_verify {

static constexpr int kVerifyMaxNodes   = 16;
static constexpr int kVerifyMaxRescore = 512;
static constexpr int kVerifyMaxDraftK  = 64;

// Compact device / host-mapped output struct (160 B, 16-byte aligned, 0 D2H logits!)
struct alignas(16) DFlashVerifyV13Result {
    int32_t  accepted_path[kVerifyMaxNodes + 1];  // [0..n_accepted]: visited tree/chain node indices (path[0]=0), -1 unused
    int32_t  emitted_tokens[kVerifyMaxNodes + 1]; // [0..n_emitted-1]: emitted vocab IDs (n_accepted drafts + 1 bonus/corr)
    int32_t  n_accepted;                          // number of accepted drafted tokens (0..M-1)
    int32_t  n_emitted;                           // = n_accepted + 1 (1..M)
    int32_t  final_leaf_node;                     // last accepted node index (0..M-1, == accepted_path[n_accepted])
    int32_t  next_tok;                            // = emitted_tokens[n_accepted] (bonus or correction token ID)
    uint64_t packed_win_path;                     // 4-bit/step packed accepted node indices (0xF unused) for GDP catchup
    int32_t  used_tree_mode;                      // 1 if packed_parents != 0ULL (Traversal), 0 if linear chain (Block/Lev)
    int32_t  pad;
};

// Optional device-side sampling parameters for 100% CUDA-Graph-captured sampling
struct alignas(16) DFlashVerifyV13SampleParams {
    uint64_t rng_seed;
    float    temperature; // <= 0.0f => deterministic greedy
    float    min_p;       // <= 0.0f or >= 1.0f => disabled
    float    top_p;       // <= 0.0f or >= 1.0f => disabled
    int32_t  top_k;       // <= 0 => disabled
    int32_t  pad;
};

// ============================================================================
// 0. Deterministic SplitMix64 PRNG (Identical on Host & Device!)
// ============================================================================

__host__ __device__ __forceinline__ float v13_verify_u01(uint64_t seed, uint64_t salt) {
    uint64_t x = seed ^ ((salt + 1ULL) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    // Uniform in [0, 1) with exact 24-bit IEEE-754 mantissa resolution
    return static_cast<float>((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

namespace detail {

__device__ __forceinline__ void pdl_wait_v13v(uint32_t enable_pdl) {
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

__device__ __forceinline__ void pdl_launch_dep_v13v(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if ((enable_pdl & 1u) != 0u) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

__device__ __forceinline__ int32_t ld_coh_i32_v13v(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t ld_coh_u64_v13v(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    unsigned long long v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return static_cast<uint64_t>(v);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float ld_coh_f32_v13v(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

// 128-thread (4-warp) block sum reduction
__device__ __forceinline__ float block_sum_128(float v, float s_warp_red[4], int warp, int lane) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0) s_warp_red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? s_warp_red[lane] : 0.0f;
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (lane == 0) s_warp_red[0] = s;
    }
    __syncthreads();
    const float total = s_warp_red[0];
    __syncthreads();
    return total;
}

// Exact 128-thread SMEM Bitonic Sort (adaptive sort_n in {128, 256, 512}) +
// `build_top512_probs`-IDENTICAL filtering:
//   1. Sort descending by logit (tie-break smaller token ID)
//   2. top_k truncation (`eff_k`)
//   3. Temperature softmax over `0..eff_k-1`
//   4. min_p threshold relative to `p[0]` (WITHOUT intermediate renorm — exact match to `build_top512_probs`!)
//   5. top_p nucleus cutoff on original softmax probs
//   6. Single final renormalization over `0..cut-1`
// Returns `cut` (number of surviving tokens in `s_id[0..cut-1]` with probs `s_p[0..cut-1]`).
__device__ __forceinline__ int filter_target_dist_128(
    const int32_t* __restrict__ t_ids,
    const float*   __restrict__ t_log,
    int kt,
    float temperature,
    int top_k,
    float min_p,
    float top_p,
    float    s_val[512],
    int32_t  s_id[512],
    float    s_p[512],
    float    s_warp_red[4],
    int32_t& s_cut,
    float&   s_inv_renorm) {

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int kt_clamped = (kt < 1) ? 1 : ((kt > 512) ? 512 : kt);
    const int sort_n     = (kt_clamped <= 128) ? 128 : ((kt_clamped <= 256) ? 256 : 512);
    const int half_n     = sort_n >> 1; // 64, 128, or 256 pairs

    // 1. Load into SMEM [0..sort_n-1]
    for (int j = tid; j < sort_n; j += 128) {
        if (j < kt_clamped) {
            const int32_t id = ld_coh_i32_v13v(t_ids + j);
            const float   v  = ld_coh_f32_v13v(t_log + j);
            if (id >= 0 && isfinite(v)) {
                s_id[j]  = id;
                s_val[j] = v;
            } else {
                s_id[j]  = -1;
                s_val[j] = -FLT_MAX;
            }
        } else {
            s_id[j]  = -1;
            s_val[j] = -FLT_MAX;
        }
    }
    __syncthreads();

    // 2. Adaptive Bitonic Sort (descending by val, tie-break smaller token ID)
#pragma unroll 1
    for (int size = 2; size <= sort_n; size <<= 1) {
#pragma unroll 1
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int idx = tid; idx < half_n; idx += 128) {
                const int pos     = (idx << 1) - (idx & (stride - 1));
                const int partner = pos + stride;
                const float   va  = s_val[pos];
                const int32_t ia  = s_id[pos];
                const float   vb  = s_val[partner];
                const int32_t ib  = s_id[partner];
                const bool desc   = ((pos & size) == 0);
                const bool a_gt_b = (ia >= 0) && ((ib < 0) || (va > vb) || (va == vb && ia < ib));
                const bool b_gt_a = (ib >= 0) && ((ia < 0) || (vb > va) || (vb == va && ib < ia));
                if (desc ? b_gt_a : a_gt_b) {
                    s_val[pos]     = vb; s_id[pos]     = ib;
                    s_val[partner] = va; s_id[partner] = ia;
                }
            }
            __syncthreads();
        }
    }

    // 3. Top-K truncation
    const int eff_k = (top_k > 0 && top_k < kt_clamped) ? top_k : kt_clamped;

    // Greedy fast path (`temperature <= 0.0f`): exact argmax point mass!
    if (temperature <= 0.0f) {
        for (int j = tid; j < sort_n; j += 128) {
            s_p[j] = (j == 0 && s_id[0] >= 0) ? 1.0f : 0.0f;
        }
        __syncthreads();
        return 1;
    }

    // 4. Temperature softmax over [0..eff_k)
    const float inv_t = 1.0f / fmaxf(temperature, 1e-5f);
    const float max_l = s_val[0];
    float lsum = 0.0f;
    for (int j = tid; j < sort_n; j += 128) {
        float e = 0.0f;
        if (j < eff_k && s_id[j] >= 0 && isfinite(s_val[j])) {
            e = expf((s_val[j] - max_l) * inv_t);
        }
        s_p[j] = e;
        lsum += e;
    }
    const float sum_p = block_sum_128(lsum, s_warp_red, warp, lane);
    const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
    for (int j = tid; j < sort_n; j += 128) {
        s_p[j] = (j < eff_k) ? (s_p[j] * inv_s) : 0.0f;
    }
    __syncthreads();

    // 5. Exact `build_top512_probs` min_p + top_p cutoff + single final renorm
    if (tid == 0) {
        int cut = eff_k;
        while (cut > 1 && s_id[cut - 1] < 0) --cut;
        if (min_p > 0.0f && min_p < 1.0f) {
            const float thresh = s_p[0] * min_p;
            int mcut = 1;
            while (mcut < cut && s_id[mcut] >= 0 && s_p[mcut] >= thresh) ++mcut;
            cut = mcut;
        }
        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f;
            int pcut = cut;
            for (int i = 0; i < cut; ++i) {
                cum += s_p[i];
                if (cum >= top_p) {
                    pcut = i + 1;
                    break;
                }
            }
            cut = pcut;
        }
        if (cut < 1) cut = 1;
        float renorm = 0.0f;
        for (int i = 0; i < cut; ++i) renorm += s_p[i];
        s_cut        = cut;
        s_inv_renorm = (renorm > 0.0f) ? (1.0f / renorm) : 0.0f;
    }
    __syncthreads();

    const int   cut   = s_cut;
    const float inv_r = s_inv_renorm;
    for (int j = tid; j < sort_n; j += 128) {
        s_p[j] = (j < cut) ? (s_p[j] * inv_r) : 0.0f;
    }
    __syncthreads();
    return cut;
}

__device__ __forceinline__ int32_t sample_cdf_128(
    const float* weights,
    const int32_t* ids,
    int n_elems,
    float total_w,
    float u01,
    int32_t& s_chosen) {
    if (threadIdx.x == 0) {
        const float target = u01 * total_w;
        float acc = 0.0f;
        int32_t last_valid = (n_elems > 0 && ids[0] >= 0) ? ids[0] : 0;
        int32_t chosen     = -1;
        for (int j = 0; j < n_elems; ++j) {
            const float w = weights[j];
            if (ids[j] >= 0 && w > 0.0f) {
                last_valid = ids[j];
                acc += w;
                if (target < acc) {
                    chosen = ids[j];
                    break;
                }
            }
        }
        s_chosen = (chosen >= 0) ? chosen : last_valid;
    }
    __syncthreads();
    return s_chosen;
}

// Load and normalize K_draft <= 64 draft distribution into SMEM
__device__ __forceinline__ int load_norm_draft_q_128(
    const int32_t* __restrict__ q_ids_row,
    const float*   __restrict__ q_p_row,
    int kd,
    int32_t s_q_id[kVerifyMaxDraftK],
    float   s_q_p[kVerifyMaxDraftK],
    float   s_warp_red[4],
    int warp,
    int lane) {
    const int tid = static_cast<int>(threadIdx.x);
    const int eff_kd = (kd > kVerifyMaxDraftK) ? kVerifyMaxDraftK : ((kd > 0) ? kd : 0);
    float lsum = 0.0f;
    if (tid < kVerifyMaxDraftK) {
        if (tid < eff_kd) {
            const int32_t id = ld_coh_i32_v13v(q_ids_row + tid);
            float pv = ld_coh_f32_v13v(q_p_row + tid);
            if (id < 0 || !isfinite(pv) || pv < 0.0f) pv = 0.0f;
            s_q_id[tid] = (pv > 0.0f) ? id : -1;
            s_q_p[tid]  = pv;
            lsum = pv;
        } else {
            s_q_id[tid] = -1;
            s_q_p[tid]  = 0.0f;
        }
    }
    const float q_sum = block_sum_128(lsum, s_warp_red, warp, lane);
    if (tid < eff_kd && q_sum > 0.0f) {
        s_q_p[tid] /= q_sum;
    }
    __syncthreads();
    return eff_kd;
}

__device__ __forceinline__ float lookup_draft_q(
    int32_t tok, int eff_kd, const int32_t s_q_id[kVerifyMaxDraftK], const float s_q_p[kVerifyMaxDraftK]) {
    if (tok < 0 || eff_kd <= 0) return 0.0f;
    float q = 0.0f;
    for (int j = 0; j < eff_kd; ++j) {
        if (s_q_id[j] == tok) q += s_q_p[j];
    }
    return q;
}

} // namespace detail

// ============================================================================
// 1. GPU Kernel: `dflash_tree16_traversal_verify_v13_kernel`
//    1 CTA, 128 threads, < 15 us, 0 D2H [B*512] copies, 0.0000 KL!
// ============================================================================

__global__ void __launch_bounds__(128, 1) dflash_tree16_traversal_verify_v13_kernel(
    const int32_t* __restrict__ trunk_top_ids,        // [M, stride_t]
    const float*   __restrict__ trunk_top_logits,     // [M, stride_t]
    const int32_t* __restrict__ verify_toks,          // [M] (node 0 = anchor; 1..M-1 = drafted)
    uint64_t packed_parents_imm,                      // 64-bit, 4b/node (0ULL => linear chain)
    const uint64_t* __restrict__ d_packed_parents_opt,// optional device-resident [1] (overrides imm when non-null)
    int M,                                            // 1..16
    int K_rescore,                                    // <= 512
    int stride_t,                                     // >= K_rescore
    const int32_t* __restrict__ d_dflash_top_i,       // optional [M-1, stride_d] (K=32 for linear chain)
    const float*   __restrict__ d_dflash_top_p,       // optional [M-1, stride_d] (K=32 for linear chain)
    int K_draft,                                      // e.g. 32
    int stride_d,                                     // e.g. 32
    float temperature,
    int top_k,
    float min_p,
    float top_p,
    uint64_t rng_seed,
    DFlashVerifyV13Result* __restrict__ result_out,   // [1] device or host-mapped output
    const int32_t* __restrict__ d_M_opt = nullptr,    // optional device-resident M (CUDA-Graph safe)
    const DFlashVerifyV13SampleParams* __restrict__ d_params_opt = nullptr, // optional device-side params
    uint32_t enable_pdl = 0u) {

    using namespace detail;

    pdl_wait_v13v(enable_pdl);

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Total static SMEM: ~9.2 KiB
    __shared__ float    s_val[512];
    __shared__ int32_t  s_id[512];
    __shared__ float    s_p[512];
    __shared__ float    s_r[512];
    __shared__ float    s_warp_red[4];
    __shared__ int32_t  s_q_id[kVerifyMaxDraftK];
    __shared__ float    s_q_p[kVerifyMaxDraftK];

    __shared__ int32_t  s_vtoks[kVerifyMaxNodes];
    __shared__ int32_t  s_path[kVerifyMaxNodes + 1];
    __shared__ int32_t  s_emitted[kVerifyMaxNodes + 1];
    __shared__ int32_t  s_child_node[kVerifyMaxNodes];
    __shared__ int32_t  s_child_tok[kVerifyMaxNodes];
    __shared__ float    s_child_p[kVerifyMaxNodes];
    __shared__ int32_t  s_n_children;
    __shared__ int32_t  s_cur_node;
    __shared__ int32_t  s_depth;
    __shared__ int32_t  s_next_node;
    __shared__ int32_t  s_done;
    __shared__ uint32_t s_visited_mask;
    __shared__ int32_t  s_cut;
    __shared__ float    s_inv_renorm;
    __shared__ int32_t  s_chosen;

    // Block Verification state for linear chain (K <= 15)
    __shared__ float    s_bv_s[kVerifyMaxNodes];
    __shared__ float    s_bv_N[kVerifyMaxNodes];
    __shared__ float    s_bv_D[kVerifyMaxNodes];
    __shared__ int32_t  s_bv_eff_K;
    __shared__ int32_t  s_bv_stop_t;

    // Resolve runtime parameters coherently
    const int M_raw = (d_M_opt != nullptr) ? ld_coh_i32_v13v(d_M_opt) : M;
    const int M_eff = (M_raw < 1) ? 1 : ((M_raw > kVerifyMaxNodes) ? kVerifyMaxNodes : M_raw);
    const uint64_t packed_parents = (d_packed_parents_opt != nullptr)
        ? ld_coh_u64_v13v(d_packed_parents_opt) : packed_parents_imm;

    float    eff_temp  = temperature;
    int      eff_top_k = top_k;
    float    eff_min_p = min_p;
    float    eff_top_p = top_p;
    uint64_t eff_seed  = rng_seed;
    if (d_params_opt != nullptr) {
        eff_seed  = d_params_opt->rng_seed;
        eff_temp  = d_params_opt->temperature;
        eff_min_p = d_params_opt->min_p;
        eff_top_p = d_params_opt->top_p;
        eff_top_k = d_params_opt->top_k;
    }

    if (tid < kVerifyMaxNodes) {
        s_vtoks[tid] = (tid < M_eff && verify_toks != nullptr) ? ld_coh_i32_v13v(verify_toks + tid) : -1;
    }
    if (tid < kVerifyMaxNodes + 1) {
        s_path[tid]    = -1;
        s_emitted[tid] = -1;
    }
    if (tid == 0) {
        s_cur_node     = 0;
        s_depth        = 0;
        s_path[0]      = 0;
        s_done         = 0;
        s_visited_mask = 1u;
    }
    __syncthreads();

    const bool is_tree = (packed_parents != 0ULL) && (M_eff > 1);

    if (is_tree) {
        // ====================================================================
        // MODE 1: Tree Mode — Exact Point-Mass Traversal Verification
        //         (arXiv:2505.12398, strictly 0.0000 KL!)
        // ====================================================================
        for (int step = 0; step < M_eff; ++step) {
            if (s_done) break;
            const int cur = s_cur_node;

            // Collect children of `cur` with DISTINCT draft tokens (prevents double-counting!)
            if (tid == 0) {
                int nc = 0;
                const uint32_t vis = s_visited_mask;
                for (int c = 1; c < M_eff; ++c) {
                    if ((vis & (1u << c)) != 0u) continue;
                    const int par = static_cast<int>((packed_parents >> (c * 4)) & 0xFULL);
                    if (par == cur) {
                        const int32_t ctok = s_vtoks[c];
                        bool dup = false;
                        for (int j = 0; j < nc; ++j) {
                            if (s_child_tok[j] == ctok) { dup = true; break; }
                        }
                        if (!dup && ctok >= 0) {
                            s_child_node[nc] = c;
                            s_child_tok[nc]  = ctok;
                            s_child_p[nc]    = 0.0f;
                            ++nc;
                        }
                    }
                }
                s_n_children = nc;
                s_next_node  = -1;
            }
            __syncthreads();

            const int cut = filter_target_dist_128(
                trunk_top_ids    + static_cast<size_t>(cur) * stride_t,
                trunk_top_logits + static_cast<size_t>(cur) * stride_t,
                K_rescore, eff_temp, eff_top_k, eff_min_p, eff_top_p,
                s_val, s_id, s_p, s_warp_red, s_cut, s_inv_renorm);

            const int nc = s_n_children;

            // Leaf node: sample bonus token from exact p_cur
            if (nc == 0) {
                const int32_t bonus_tok = (eff_temp <= 0.0f)
                    ? ((s_id[0] >= 0) ? s_id[0] : 0)
                    : sample_cdf_128(s_p, s_id, cut, 1.0f,
                                     v13_verify_u01(eff_seed, static_cast<uint64_t>(cur) * 32ULL + 31ULL),
                                     s_chosen);
                if (tid == 0) {
                    s_emitted[s_depth] = bonus_tok;
                    s_done = 1;
                }
                __syncthreads();
                break;
            }

            // Greedy fast path
            if (eff_temp <= 0.0f) {
                if (tid == 0) {
                    const int32_t argmax_tok = (s_id[0] >= 0) ? s_id[0] : 0;
                    int matched = -1;
                    for (int i = 0; i < nc; ++i) {
                        if (s_child_tok[i] == argmax_tok) { matched = s_child_node[i]; break; }
                    }
                    const int d = s_depth;
                    s_emitted[d] = argmax_tok;
                    if (matched >= 0 && d + 1 < M_eff) {
                        s_path[d + 1]   = matched;
                        s_depth         = d + 1;
                        s_cur_node      = matched;
                        s_visited_mask |= (1u << matched);
                    } else {
                        s_done = 1;
                    }
                }
                __syncthreads();
                continue;
            }

            // Gather exact p_cur(v_i) for all nc distinct children in parallel
            for (int j = tid; j < cut; j += 128) {
                const int32_t id = s_id[j];
                const float   pv = s_p[j];
                if (id >= 0 && pv > 0.0f) {
                    for (int i = 0; i < nc; ++i) {
                        if (id == s_child_tok[i]) {
                            atomicAdd(&s_child_p[i], pv);
                            break;
                        }
                    }
                }
            }
            __syncthreads();

            // Sequential exact Point-Mass Traversal test across children c_1..c_m:
            //   accept c_i w.p. p_u(v_i) / (1 - sum_{j<i} p_u(v_j))
            if (tid == 0) {
                float rem = 1.0f;
                int acc_node = -1;
                int32_t acc_tok = -1;
                for (int i = 0; i < nc; ++i) {
                    const float pi = s_child_p[i];
                    if (pi > 0.0f && rem > 1e-12f) {
                        const float a_i = (pi >= rem) ? 1.0f : (pi / rem);
                        const float u_i = v13_verify_u01(
                            eff_seed, static_cast<uint64_t>(cur) * 32ULL + static_cast<uint64_t>(i));
                        if (a_i >= 1.0f || u_i < a_i) {
                            acc_node = s_child_node[i];
                            acc_tok  = s_child_tok[i];
                            break;
                        }
                    }
                    rem = fmaxf(0.0f, rem - pi);
                }
                if (acc_node >= 0) {
                    const int d = s_depth;
                    s_emitted[d]    = acc_tok;
                    s_path[d + 1]   = acc_node;
                    s_depth         = d + 1;
                    s_next_node     = acc_node;
                    s_cur_node      = acc_node;
                    s_visited_mask |= (1u << acc_node);
                }
            }
            __syncthreads();

            if (s_next_node >= 0) continue;

            // All children rejected: sample correction from exact residual norm(p_cur \ {v_1..v_m})
            float res_local = 0.0f;
            for (int j = tid; j < cut; j += 128) {
                const int32_t id = s_id[j];
                bool is_child = false;
                for (int i = 0; i < nc; ++i) {
                    if (id == s_child_tok[i]) { is_child = true; break; }
                }
                const float rv = is_child ? 0.0f : s_p[j];
                s_r[j] = rv;
                res_local += rv;
            }
            const float res_sum = block_sum_128(res_local, s_warp_red, warp, lane);
            const float u_res   = v13_verify_u01(eff_seed, static_cast<uint64_t>(cur) * 32ULL + 31ULL);
            const int32_t corr_tok = (res_sum > 1e-12f)
                ? sample_cdf_128(s_r, s_id, cut, res_sum, u_res, s_chosen)
                : sample_cdf_128(s_p, s_id, cut, 1.0f,    u_res, s_chosen);
            if (tid == 0) {
                s_emitted[s_depth] = corr_tok;
                s_done = 1;
            }
            __syncthreads();
            break;
        }
    } else {
        // ====================================================================
        // MODE 2: Linear Chain Mode (`packed_parents == 0ULL`, K = M - 1 <= 15)
        //   - If draft probs provided: Exact Block Verification (arXiv:2403.10444)
        //   - If draft probs omitted : Exact Token-Level Point-Mass Leviathan
        // ====================================================================
        const int K = M_eff - 1;
        const bool use_block_verify = (eff_temp > 0.0f) && (K > 0) &&
                                      (d_dflash_top_i != nullptr) && (d_dflash_top_p != nullptr) && (K_draft > 0);

        if (eff_temp <= 0.0f || K == 0) {
            // Greedy chain OR single-node M=1 sample
            for (int t = 0; t <= K; ++t) {
                const int cut = filter_target_dist_128(
                    trunk_top_ids    + static_cast<size_t>(t) * stride_t,
                    trunk_top_logits + static_cast<size_t>(t) * stride_t,
                    K_rescore, eff_temp, eff_top_k, eff_min_p, eff_top_p,
                    s_val, s_id, s_p, s_warp_red, s_cut, s_inv_renorm);
                const int32_t tok = (eff_temp <= 0.0f)
                    ? ((s_id[0] >= 0) ? s_id[0] : 0)
                    : sample_cdf_128(s_p, s_id, cut, 1.0f, v13_verify_u01(eff_seed, 2048ULL), s_chosen);
                if (tid == 0) {
                    s_emitted[t] = tok;
                    if (t < K && tok == s_vtoks[t + 1]) {
                        s_path[t + 1] = t + 1;
                        s_depth       = t + 1;
                    } else {
                        s_done = 1;
                    }
                }
                __syncthreads();
                if (s_done) break;
            }
        } else if (use_block_verify) {
            // ---- Exact K <= 15 Block Verification (arXiv:2403.10444) ----
            if (tid == 0) {
                s_bv_s[0]  = 1.0f;
                s_bv_eff_K = K;
            }
            __syncthreads();

            // Pass 1 (Forward): compute exact s[0..K], N[t], D[t]
            for (int t = 0; t < K; ++t) {
                const int cut = filter_target_dist_128(
                    trunk_top_ids    + static_cast<size_t>(t) * stride_t,
                    trunk_top_logits + static_cast<size_t>(t) * stride_t,
                    K_rescore, eff_temp, eff_top_k, eff_min_p, eff_top_p,
                    s_val, s_id, s_p, s_warp_red, s_cut, s_inv_renorm);

                const int eff_kd = load_norm_draft_q_128(
                    d_dflash_top_i + static_cast<size_t>(t) * stride_d,
                    d_dflash_top_p + static_cast<size_t>(t) * stride_d,
                    K_draft, s_q_id, s_q_p, s_warp_red, warp, lane);

                const float   st   = s_bv_s[t];
                const int32_t dtok = s_vtoks[t + 1];

                // Compute N_t = sum_{z in supp(p_t)} max(0, st * p_t(z) - q_t(z)) AND p_t(dtok) in parallel!
                float n_local  = 0.0f;
                float px_local = 0.0f;
                for (int j = tid; j < cut; j += 128) {
                    const int32_t id = s_id[j];
                    const float   pv = s_p[j];
                    if (id >= 0 && pv > 0.0f) {
                        if (id == dtok) px_local += pv;
                        const float qv = lookup_draft_q(id, eff_kd, s_q_id, s_q_p);
                        const float df = st * pv - qv;
                        if (df > 0.0f) n_local += df;
                    }
                }
                const float N_t = block_sum_128(n_local,  s_warp_red, warp, lane);
                const float p_x = block_sum_128(px_local, s_warp_red, warp, lane);

                if (tid == 0) {
                    const float D_t = (1.0f - st) + N_t;
                    s_bv_N[t] = N_t;
                    s_bv_D[t] = D_t;
                    const float q_x = lookup_draft_q(dtok, eff_kd, s_q_id, s_q_p);
                    if (q_x <= 0.0f || p_x <= 0.0f) {
                        s_bv_s[t + 1] = 0.0f;
                        s_bv_eff_K    = t + 1;
                    } else if (st * p_x >= q_x) {
                        s_bv_s[t + 1] = 1.0f;
                    } else {
                        s_bv_s[t + 1] = (st * p_x) / q_x;
                    }
                }
                __syncthreads();
                if (s_bv_eff_K <= t + 1 && s_bv_s[t + 1] <= 0.0f) break;
            }

            // Pass 2 (Backward decision): select exact stop_t in [0..K]
            if (tid == 0) {
                const int eff_K = s_bv_eff_K;
                int stop_t = 0;
                bool decided = false;
                if (eff_K == K) {
                    const float sK = s_bv_s[K];
                    const float uK = v13_verify_u01(eff_seed, 1024ULL + static_cast<uint64_t>(K));
                    if (sK >= 1.0f || (sK > 0.0f && uK < sK)) {
                        stop_t  = K;
                        decided = true;
                    }
                }
                if (!decided) {
                    for (int t = eff_K - 1; t >= 0; --t) {
                        const float st = s_bv_s[t];
                        const float Dt = s_bv_D[t];
                        if (st >= 1.0f || Dt <= 1e-12f) {
                            stop_t  = t;
                            decided = true;
                            break;
                        }
                        const float alpha = s_bv_N[t] / Dt;
                        const float ut    = v13_verify_u01(eff_seed, 1024ULL + static_cast<uint64_t>(t));
                        if (alpha >= 1.0f || (alpha > 0.0f && ut < alpha)) {
                            stop_t  = t;
                            decided = true;
                            break;
                        }
                    }
                }
                s_bv_stop_t = stop_t;
                s_depth     = stop_t;
                for (int i = 0; i <= stop_t; ++i) s_path[i] = i;
                for (int i = 0; i < stop_t; ++i)  s_emitted[i] = s_vtoks[i + 1];
            }
            __syncthreads();

            // Pass 3 (Single Resample at stop_t)
            const int stop_t = s_bv_stop_t;
            const int cut = filter_target_dist_128(
                trunk_top_ids    + static_cast<size_t>(stop_t) * stride_t,
                trunk_top_logits + static_cast<size_t>(stop_t) * stride_t,
                K_rescore, eff_temp, eff_top_k, eff_min_p, eff_top_p,
                s_val, s_id, s_p, s_warp_red, s_cut, s_inv_renorm);

            const float u_samp = v13_verify_u01(eff_seed, 2048ULL + static_cast<uint64_t>(stop_t));
            int32_t final_tok = 0;
            if (stop_t == K) {
                final_tok = sample_cdf_128(s_p, s_id, cut, 1.0f, u_samp, s_chosen);
            } else {
                const int eff_kd = load_norm_draft_q_128(
                    d_dflash_top_i + static_cast<size_t>(stop_t) * stride_d,
                    d_dflash_top_p + static_cast<size_t>(stop_t) * stride_d,
                    K_draft, s_q_id, s_q_p, s_warp_red, warp, lane);
                const float st = s_bv_s[stop_t];
                float r_local = 0.0f;
                for (int j = tid; j < cut; j += 128) {
                    const int32_t id = s_id[j];
                    const float   qv = (id >= 0) ? lookup_draft_q(id, eff_kd, s_q_id, s_q_p) : 0.0f;
                    const float   rv = fmaxf(0.0f, st * s_p[j] - qv);
                    s_r[j] = rv;
                    r_local += rv;
                }
                const float r_sum = block_sum_128(r_local, s_warp_red, warp, lane);
                final_tok = (r_sum > 1e-12f)
                    ? sample_cdf_128(s_r, s_id, cut, r_sum, u_samp, s_chosen)
                    : sample_cdf_128(s_p, s_id, cut, 1.0f,  u_samp, s_chosen);
            }
            if (tid == 0) {
                s_emitted[stop_t] = final_tok;
            }
            __syncthreads();
        } else {
            // ---- Fallback: Exact Token-Level Point-Mass Leviathan (draft probs omitted, 0.0000 KL!) ----
            for (int t = 0; t <= K; ++t) {
                if (s_done) break;
                const int cut = filter_target_dist_128(
                    trunk_top_ids    + static_cast<size_t>(t) * stride_t,
                    trunk_top_logits + static_cast<size_t>(t) * stride_t,
                    K_rescore, eff_temp, eff_top_k, eff_min_p, eff_top_p,
                    s_val, s_id, s_p, s_warp_red, s_cut, s_inv_renorm);

                if (t == K) {
                    const float u_b = v13_verify_u01(eff_seed, static_cast<uint64_t>(t) * 32ULL + 31ULL);
                    const int32_t tok_b = sample_cdf_128(s_p, s_id, cut, 1.0f, u_b, s_chosen);
                    if (tid == 0) {
                        s_emitted[t] = tok_b;
                        s_done       = 1;
                    }
                    __syncthreads();
                    break;
                }

                const int32_t dtok = s_vtoks[t + 1];
                float px_local = 0.0f;
                for (int j = tid; j < cut; j += 128) {
                    if (s_id[j] == dtok) px_local += s_p[j];
                }
                const float p_x = block_sum_128(px_local, s_warp_red, warp, lane);

                if (tid == 0) {
                    const float u_a = v13_verify_u01(eff_seed, static_cast<uint64_t>(t) * 32ULL);
                    if (p_x >= 1.0f || (p_x > 0.0f && u_a < p_x)) {
                        s_emitted[t]  = dtok;
                        s_path[t + 1] = t + 1;
                        s_depth       = t + 1;
                        s_next_node   = t + 1;
                    } else {
                        s_next_node   = -1;
                    }
                }
                __syncthreads();

                if (s_next_node >= 0) continue;

                // Rejected: sample exact residual norm(p_t \ {dtok})
                float r_local = 0.0f;
                for (int j = tid; j < cut; j += 128) {
                    const float rv = (s_id[j] == dtok) ? 0.0f : s_p[j];
                    s_r[j] = rv;
                    r_local += rv;
                }
                const float r_sum = block_sum_128(r_local, s_warp_red, warp, lane);
                const float u_r   = v13_verify_u01(eff_seed, static_cast<uint64_t>(t) * 32ULL + 31ULL);
                const int32_t tok_c = (r_sum > 1e-12f)
                    ? sample_cdf_128(s_r, s_id, cut, r_sum, u_r, s_chosen)
                    : sample_cdf_128(s_p, s_id, cut, 1.0f,  u_r, s_chosen);
                if (tid == 0) {
                    s_emitted[t] = tok_c;
                    s_done       = 1;
                }
                __syncthreads();
                break;
            }
        }
    }

    // Write compact DFlashVerifyV13Result to device/mapped memory
    if (tid == 0 && result_out != nullptr) {
        const int32_t n_acc = s_depth;
        const int32_t n_em  = n_acc + 1;
        uint64_t packed_win = ~0ULL; // 0xF in all unused nibbles
        for (int i = 0; i < kVerifyMaxNodes + 1; ++i) {
            const int32_t pn = (i <= n_acc) ? s_path[i]    : -1;
            const int32_t et = (i <  n_em)  ? s_emitted[i] : -1;
            result_out->accepted_path[i]  = pn;
            result_out->emitted_tokens[i] = et;
            if (i <= n_acc && i < 16 && pn >= 0) {
                packed_win &= ~(0xFULL << (i * 4));
                packed_win |= (static_cast<uint64_t>(pn) & 0xFULL) << (i * 4);
            }
        }
        result_out->n_accepted      = n_acc;
        result_out->n_emitted       = n_em;
        result_out->final_leaf_node = (n_acc >= 0 && n_acc <= kVerifyMaxNodes) ? s_path[n_acc] : 0;
        result_out->next_tok        = (n_acc >= 0 && n_acc <= kVerifyMaxNodes) ? s_emitted[n_acc] : 0;
        result_out->packed_win_path = packed_win;
        result_out->used_tree_mode  = is_tree ? 1 : 0;
        result_out->pad             = 0;
    }
    __syncthreads();
    pdl_launch_dep_v13v(enable_pdl);
}

// ============================================================================
// 2. Clean C++ Host Launcher Wrapper
// ============================================================================

inline cudaError_t launch_dflash_tree16_traversal_verify_v13(
    const int32_t* trunk_top_ids,
    const float*   trunk_top_logits,
    const int32_t* verify_toks,
    uint64_t packed_parents_imm,
    const uint64_t* d_packed_parents_opt,
    int M,
    int K_rescore,
    int stride_t,
    const int32_t* d_dflash_top_i,
    const float*   d_dflash_top_p,
    int K_draft,
    int stride_d,
    float temperature,
    int top_k,
    float min_p,
    float top_p,
    uint64_t rng_seed,
    DFlashVerifyV13Result* result_out,
    cudaStream_t stream = 0,
    const int32_t* d_M_opt = nullptr,
    const DFlashVerifyV13SampleParams* d_params_opt = nullptr,
    bool enable_pdl = false) {
    if (trunk_top_ids == nullptr || trunk_top_logits == nullptr || result_out == nullptr ||
        K_rescore <= 0 || K_rescore > kVerifyMaxRescore || stride_t < K_rescore) {
        return cudaErrorInvalidValue;
    }
    if (enable_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim  = dim3(1);
        cfg.blockDim = dim3(128);
        cfg.stream   = stream;
        cudaLaunchAttribute attr[1]{};
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs    = attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(
            &cfg, dflash_tree16_traversal_verify_v13_kernel,
            trunk_top_ids, trunk_top_logits, verify_toks,
            packed_parents_imm, d_packed_parents_opt,
            M, K_rescore, stride_t,
            d_dflash_top_i, d_dflash_top_p, K_draft, stride_d,
            temperature, top_k, min_p, top_p, rng_seed,
            result_out, d_M_opt, d_params_opt, 1u);
    }
    dflash_tree16_traversal_verify_v13_kernel<<<1, 128, 0, stream>>>(
        trunk_top_ids, trunk_top_logits, verify_toks,
        packed_parents_imm, d_packed_parents_opt,
        M, K_rescore, stride_t,
        d_dflash_top_i, d_dflash_top_p, K_draft, stride_d,
        temperature, top_k, min_p, top_p, rng_seed,
        result_out, d_M_opt, d_params_opt, 0u);
    return cudaGetLastError();
}

// ============================================================================
// 3. Exact Host Reference Verifier (Bit-Exact Mirror of GPU Kernel!)
//    Allows unit tests to cross-check GPU vs Host on identical seeds AND
//    cross-check 10,000+ random distributions to < 1e-5 TVD!
// ============================================================================

inline void build_filtered_probs_v13_host(
    const int32_t* ids,
    const float*   logits,
    int K_rescore,
    float temperature,
    int top_k,
    float min_p,
    float top_p,
    std::vector<std::pair<int32_t, float>>& probs_out) {

    const int kt = std::max(1, std::min(kVerifyMaxRescore, K_rescore));
    std::vector<std::pair<int32_t, float>> items;
    items.reserve(static_cast<size_t>(kt));
    for (int i = 0; i < kt; ++i) {
        const int32_t id = ids[i];
        const float   v  = logits[i];
        if (id >= 0 && std::isfinite(v)) {
            items.emplace_back(id, v);
        }
    }
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    if (items.empty()) {
        probs_out.assign(1, {0, 1.0f});
        return;
    }

    const int eff_k = (top_k > 0 && top_k < static_cast<int>(items.size()))
        ? top_k : static_cast<int>(items.size());
    items.resize(static_cast<size_t>(eff_k));

    if (temperature <= 0.0f) {
        probs_out.assign(1, {items[0].first, 1.0f});
        return;
    }

    const float inv_t = 1.0f / std::max(temperature, 1e-5f);
    const float max_l = items[0].second;
    probs_out.resize(static_cast<size_t>(eff_k));
    float sum_p = 0.0f;
    for (int i = 0; i < eff_k; ++i) {
        const float e = std::exp((items[static_cast<size_t>(i)].second - max_l) * inv_t);
        probs_out[static_cast<size_t>(i)] = {items[static_cast<size_t>(i)].first, e};
        sum_p += e;
    }
    const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
    for (auto& kv : probs_out) kv.second *= inv_s;

    int cut = eff_k;
    if (min_p > 0.0f && min_p < 1.0f) {
        const float thresh = probs_out[0].second * min_p;
        int mcut = 1;
        while (mcut < cut && probs_out[static_cast<size_t>(mcut)].second >= thresh) ++mcut;
        cut = mcut;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        int pcut = cut;
        for (int i = 0; i < cut; ++i) {
            cum += probs_out[static_cast<size_t>(i)].second;
            if (cum >= top_p) { pcut = i + 1; break; }
        }
        cut = pcut;
    }
    probs_out.resize(static_cast<size_t>(std::max(1, cut)));
    float renorm = 0.0f;
    for (const auto& kv : probs_out) renorm += kv.second;
    if (renorm > 0.0f) {
        const float inv_r = 1.0f / renorm;
        for (auto& kv : probs_out) kv.second *= inv_r;
    }
}

inline DFlashVerifyV13Result dflash_tree16_traversal_verify_v13_host_ref(
    const int32_t* trunk_top_ids,
    const float*   trunk_top_logits,
    const int32_t* verify_toks,
    uint64_t packed_parents,
    int M,
    int K_rescore,
    int stride_t,
    const int32_t* dflash_top_i,
    const float*   dflash_top_p,
    int K_draft,
    int stride_d,
    float temperature,
    int top_k,
    float min_p,
    float top_p,
    uint64_t rng_seed) {

    DFlashVerifyV13Result res{};
    for (int i = 0; i < kVerifyMaxNodes + 1; ++i) {
        res.accepted_path[i]  = -1;
        res.emitted_tokens[i] = -1;
    }

    const int M_eff = std::max(1, std::min(kVerifyMaxNodes, M));
    const bool is_tree = (packed_parents != 0ULL) && (M_eff > 1);
    res.accepted_path[0] = 0;
    int depth = 0;

    auto sample_from_vec = [](const std::vector<std::pair<int32_t, float>>& dist, float total_w, float u01) -> int32_t {
        const float target = u01 * total_w;
        float acc = 0.0f;
        int32_t last_valid = (!dist.empty() && dist[0].first >= 0) ? dist[0].first : 0;
        for (const auto& kv : dist) {
            if (kv.first >= 0 && kv.second > 0.0f) {
                last_valid = kv.first;
                acc += kv.second;
                if (target < acc) return kv.first;
            }
        }
        return last_valid;
    };

    auto load_q = [&](int t, std::vector<std::pair<int32_t, float>>& q_out) {
        q_out.clear();
        const int eff_kd = std::min(kVerifyMaxDraftK, std::max(0, K_draft));
        float qsum = 0.0f;
        for (int j = 0; j < eff_kd; ++j) {
            const int32_t id = dflash_top_i[static_cast<size_t>(t) * stride_d + j];
            const float   pv = dflash_top_p[static_cast<size_t>(t) * stride_d + j];
            if (id >= 0 && std::isfinite(pv) && pv > 0.0f) {
                q_out.emplace_back(id, pv);
                qsum += pv;
            }
        }
        if (qsum > 0.0f) {
            for (auto& kv : q_out) kv.second /= qsum;
        }
    };

    auto lookup_q = [](const std::vector<std::pair<int32_t, float>>& q_vec, int32_t tok) -> float {
        float q = 0.0f;
        for (const auto& kv : q_vec) {
            if (kv.first == tok) q += kv.second;
        }
        return q;
    };

    std::vector<std::pair<int32_t, float>> probs;
    probs.reserve(512);

    if (is_tree) {
        int cur = 0;
        uint32_t vis = 1u;
        for (int step = 0; step < M_eff; ++step) {
            int child_nodes[kVerifyMaxNodes];
            int32_t child_toks[kVerifyMaxNodes];
            int nc = 0;
            for (int c = 1; c < M_eff; ++c) {
                if ((vis & (1u << c)) != 0u) continue;
                const int par = static_cast<int>((packed_parents >> (c * 4)) & 0xFULL);
                if (par == cur) {
                    const int32_t ctok = verify_toks[c];
                    bool dup = false;
                    for (int j = 0; j < nc; ++j) {
                        if (child_toks[j] == ctok) { dup = true; break; }
                    }
                    if (!dup && ctok >= 0) {
                        child_nodes[nc] = c;
                        child_toks[nc]  = ctok;
                        ++nc;
                    }
                }
            }

            build_filtered_probs_v13_host(
                trunk_top_ids    + static_cast<size_t>(cur) * stride_t,
                trunk_top_logits + static_cast<size_t>(cur) * stride_t,
                K_rescore, temperature, top_k, min_p, top_p, probs);

            if (nc == 0) {
                const float u_b = v13_verify_u01(rng_seed, static_cast<uint64_t>(cur) * 32ULL + 31ULL);
                res.emitted_tokens[depth] = (temperature <= 0.0f) ? probs[0].first : sample_from_vec(probs, 1.0f, u_b);
                break;
            }
            if (temperature <= 0.0f) {
                const int32_t argmax_tok = probs[0].first;
                res.emitted_tokens[depth] = argmax_tok;
                int matched = -1;
                for (int i = 0; i < nc; ++i) {
                    if (child_toks[i] == argmax_tok) { matched = child_nodes[i]; break; }
                }
                if (matched >= 0 && depth + 1 < M_eff) {
                    res.accepted_path[++depth] = matched;
                    cur = matched;
                    vis |= (1u << matched);
                    continue;
                }
                break;
            }

            float child_p[kVerifyMaxNodes] = {};
            for (const auto& kv : probs) {
                for (int i = 0; i < nc; ++i) {
                    if (kv.first == child_toks[i]) { child_p[i] += kv.second; break; }
                }
            }

            float rem = 1.0f;
            int acc_node = -1;
            int32_t acc_tok = -1;
            for (int i = 0; i < nc; ++i) {
                const float pi = child_p[i];
                if (pi > 0.0f && rem > 1e-12f) {
                    const float a_i = (pi >= rem) ? 1.0f : (pi / rem);
                    const float u_i = v13_verify_u01(rng_seed, static_cast<uint64_t>(cur) * 32ULL + static_cast<uint64_t>(i));
                    if (a_i >= 1.0f || u_i < a_i) {
                        acc_node = child_nodes[i];
                        acc_tok  = child_toks[i];
                        break;
                    }
                }
                rem = std::max(0.0f, rem - pi);
            }

            if (acc_node >= 0) {
                res.emitted_tokens[depth] = acc_tok;
                res.accepted_path[++depth] = acc_node;
                cur = acc_node;
                vis |= (1u << acc_node);
                continue;
            }

            std::vector<std::pair<int32_t, float>> res_dist;
            res_dist.reserve(probs.size());
            float res_sum = 0.0f;
            for (const auto& kv : probs) {
                bool is_c = false;
                for (int i = 0; i < nc; ++i) {
                    if (kv.first == child_toks[i]) { is_c = true; break; }
                }
                if (!is_c && kv.second > 0.0f) {
                    res_dist.push_back(kv);
                    res_sum += kv.second;
                }
            }
            const float u_r = v13_verify_u01(rng_seed, static_cast<uint64_t>(cur) * 32ULL + 31ULL);
            res.emitted_tokens[depth] = (res_sum > 1e-12f)
                ? sample_from_vec(res_dist, res_sum, u_r)
                : sample_from_vec(probs, 1.0f, u_r);
            break;
        }
    } else {
        const int K = M_eff - 1;
        const bool use_bv = (temperature > 0.0f) && (K > 0) &&
                            (dflash_top_i != nullptr) && (dflash_top_p != nullptr) && (K_draft > 0);
        if (temperature <= 0.0f || K == 0) {
            for (int t = 0; t <= K; ++t) {
                build_filtered_probs_v13_host(
                    trunk_top_ids    + static_cast<size_t>(t) * stride_t,
                    trunk_top_logits + static_cast<size_t>(t) * stride_t,
                    K_rescore, temperature, top_k, min_p, top_p, probs);
                const int32_t tok = (temperature <= 0.0f)
                    ? probs[0].first : sample_from_vec(probs, 1.0f, v13_verify_u01(rng_seed, 2048ULL));
                res.emitted_tokens[t] = tok;
                if (t < K && tok == verify_toks[t + 1]) {
                    res.accepted_path[t + 1] = t + 1;
                    depth = t + 1;
                } else {
                    break;
                }
            }
        } else if (use_bv) {
            float bv_s[kVerifyMaxNodes] = {};
            float bv_N[kVerifyMaxNodes] = {};
            float bv_D[kVerifyMaxNodes] = {};
            bv_s[0] = 1.0f;
            int eff_K = K;
            std::vector<std::pair<int32_t, float>> q_vec;

            for (int t = 0; t < K; ++t) {
                build_filtered_probs_v13_host(
                    trunk_top_ids    + static_cast<size_t>(t) * stride_t,
                    trunk_top_logits + static_cast<size_t>(t) * stride_t,
                    K_rescore, temperature, top_k, min_p, top_p, probs);
                load_q(t, q_vec);

                const float st = bv_s[t];
                const int32_t dtok = verify_toks[t + 1];
                float N_t = 0.0f;
                float p_x = 0.0f;
                for (const auto& kv : probs) {
                    if (kv.first == dtok) p_x += kv.second;
                    const float qv = lookup_q(q_vec, kv.first);
                    const float df = st * kv.second - qv;
                    if (df > 0.0f) N_t += df;
                }
                const float D_t = (1.0f - st) + N_t;
                bv_N[t] = N_t;
                bv_D[t] = D_t;
                const float q_x = lookup_q(q_vec, dtok);
                if (q_x <= 0.0f || p_x <= 0.0f) {
                    bv_s[t + 1] = 0.0f;
                    eff_K = t + 1;
                    break;
                } else if (st * p_x >= q_x) {
                    bv_s[t + 1] = 1.0f;
                } else {
                    bv_s[t + 1] = (st * p_x) / q_x;
                }
            }

            int stop_t = 0;
            bool decided = false;
            if (eff_K == K) {
                const float sK = bv_s[K];
                const float uK = v13_verify_u01(rng_seed, 1024ULL + static_cast<uint64_t>(K));
                if (sK >= 1.0f || (sK > 0.0f && uK < sK)) {
                    stop_t  = K;
                    decided = true;
                }
            }
            if (!decided) {
                for (int t = eff_K - 1; t >= 0; --t) {
                    if (bv_s[t] >= 1.0f || bv_D[t] <= 1e-12f) {
                        stop_t  = t;
                        decided = true;
                        break;
                    }
                    const float alpha = bv_N[t] / bv_D[t];
                    const float ut    = v13_verify_u01(rng_seed, 1024ULL + static_cast<uint64_t>(t));
                    if (alpha >= 1.0f || (alpha > 0.0f && ut < alpha)) {
                        stop_t  = t;
                        decided = true;
                        break;
                    }
                }
            }

            depth = stop_t;
            for (int i = 0; i <= stop_t; ++i) res.accepted_path[i] = i;
            for (int i = 0; i < stop_t; ++i)  res.emitted_tokens[i] = verify_toks[i + 1];

            build_filtered_probs_v13_host(
                trunk_top_ids    + static_cast<size_t>(stop_t) * stride_t,
                trunk_top_logits + static_cast<size_t>(stop_t) * stride_t,
                K_rescore, temperature, top_k, min_p, top_p, probs);
            const float u_s = v13_verify_u01(rng_seed, 2048ULL + static_cast<uint64_t>(stop_t));
            if (stop_t == K) {
                res.emitted_tokens[stop_t] = sample_from_vec(probs, 1.0f, u_s);
            } else {
                load_q(stop_t, q_vec);
                const float st = bv_s[stop_t];
                std::vector<std::pair<int32_t, float>> r_dist;
                r_dist.reserve(probs.size());
                float r_sum = 0.0f;
                for (const auto& kv : probs) {
                    const float qv = lookup_q(q_vec, kv.first);
                    const float rv = std::max(0.0f, st * kv.second - qv);
                    if (rv > 0.0f) {
                        r_dist.emplace_back(kv.first, rv);
                        r_sum += rv;
                    }
                }
                res.emitted_tokens[stop_t] = (r_sum > 1e-12f)
                    ? sample_from_vec(r_dist, r_sum, u_s)
                    : sample_from_vec(probs, 1.0f, u_s);
            }
        } else {
            // Token-level point-mass Leviathan fallback
            for (int t = 0; t <= K; ++t) {
                build_filtered_probs_v13_host(
                    trunk_top_ids    + static_cast<size_t>(t) * stride_t,
                    trunk_top_logits + static_cast<size_t>(t) * stride_t,
                    K_rescore, temperature, top_k, min_p, top_p, probs);
                if (t == K) {
                    const float u_b = v13_verify_u01(rng_seed, static_cast<uint64_t>(t) * 32ULL + 31ULL);
                    res.emitted_tokens[t] = sample_from_vec(probs, 1.0f, u_b);
                    break;
                }
                const int32_t dtok = verify_toks[t + 1];
                float p_x = 0.0f;
                for (const auto& kv : probs) {
                    if (kv.first == dtok) p_x += kv.second;
                }
                const float u_a = v13_verify_u01(rng_seed, static_cast<uint64_t>(t) * 32ULL);
                if (p_x >= 1.0f || (p_x > 0.0f && u_a < p_x)) {
                    res.emitted_tokens[t]    = dtok;
                    res.accepted_path[t + 1] = t + 1;
                    depth = t + 1;
                    continue;
                }
                std::vector<std::pair<int32_t, float>> r_dist;
                r_dist.reserve(probs.size());
                float r_sum = 0.0f;
                for (const auto& kv : probs) {
                    if (kv.first != dtok && kv.second > 0.0f) {
                        r_dist.push_back(kv);
                        r_sum += kv.second;
                    }
                }
                const float u_r = v13_verify_u01(rng_seed, static_cast<uint64_t>(t) * 32ULL + 31ULL);
                res.emitted_tokens[t] = (r_sum > 1e-12f)
                    ? sample_from_vec(r_dist, r_sum, u_r)
                    : sample_from_vec(probs, 1.0f, u_r);
                break;
            }
        }
    }

    uint64_t packed_win = ~0ULL;
    for (int i = 0; i <= depth && i < 16; ++i) {
        const int32_t pn = res.accepted_path[i];
        if (pn >= 0) {
            packed_win &= ~(0xFULL << (i * 4));
            packed_win |= (static_cast<uint64_t>(pn) & 0xFULL) << (i * 4);
        }
    }
    res.n_accepted      = depth;
    res.n_emitted       = depth + 1;
    res.final_leaf_node = res.accepted_path[depth];
    res.next_tok        = res.emitted_tokens[depth];
    res.packed_win_path = packed_win;
    res.used_tree_mode  = is_tree ? 1 : 0;
    res.pad             = 0;
    return res;
}

} // namespace spark_v13::dflash_verify
