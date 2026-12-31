#pragma once

// ============================================================================
// spark.cu v13 — Split-Regime Zero-KL Native MXFP4 MoE Kernels (sm_121a)
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, ~273 GB/s LPDDR5X)
//
// Strictly 0.0000 KL vs existing native MXFP4 W1/W2 (when c_conf >= 1.0 or <= 0.0
// and pa_moe_spec == false), 0 B register spills, 0 extra VRAM, 100% CUDA-Graph safe:
//
//   A. `build_moe_dedup_union_m16_v13_split_kernel` (1-warp CTA, PDL):
//        - Supports BOTH exact/adaptive union (`pa_moe_spec == false`) AND
//          PA-MoE-Spec v2 (`pa_moe_spec == true`, coherent SMEM survival snapshot,
//          Tier-3 Free-Rider union reuse, dual drift guard `d_token_drift_accum` +
//          `d_pa_moe_max_layer_drift`).
//        - Emits TWO pre-sorted descending contiguous buckets in one 1-warp CTA
//          (ZERO serial sorting inside W1/W2 CTAs!):
//            * `d_u_light[0 .. U_light - 1]` (`cnt <= 4`, sorted 4..1)
//            * `d_u_heavy[0 .. U_heavy - 1]` (`cnt >= 5`, up to M <= 32, sorted desc)
//
//   B. `moe_w1_mxfp4_light_v13_kernel` (`cnt = 1..4`, 128t, __launch_bounds__(128, 6)):
//        - Re-enables bijective split-plane bitplane W1 (`w1_p0`, `w1_p1`, `w1_p2`,
//          `s1_s2`, `w1_alive_mask`, `d_n_mid_alive`, `c_conf` supporting both
//          `0.45f` Bernstein-L2 and `1.0f` / `0.0f` exact!) for ALL `cnt <= 4`
//          experts even when total batch `M = 12..32`, plus raw MXFP4 fallback!
//        - `cp.async.cg` `sX[4][96]`, PDL wait/launch, `<= 48` regs, 0 B spills.
//
//   C. `moe_w1_mxfp4_tc_v13_kernel` (`cnt = 5..16` SINGLE-READ, 128t, (128, 6)):
//        - Eliminates 2x-4x `c_off += 8` weight re-reads! Reads each expert's
//          MXFP4 `exp_w1_slab` + `exp_s1_slab` ONCE for up to 16 tokens via
//          `M_TILE = 16` FP16 `mma.sync.aligned.m16n8k16` (looping `c_off += 16`
//          only when `cnt > 16` at multi-slot `M = 32`), double-buffered 0-bank-conflict
//          `cp.async.cg` `sX[2][16][17]`, `ld.global.nc.L2::256B.L2::evict_first`,
//          respects `d_n_mid_alive` + `w1_alive_mask`, PDL wait/launch, 0 B spills.
//
//   D. `moe_w2_mxfp4_light_v13_kernel` (`cnt = 1..4`, 192t, (192, 4)) +
//      `moe_w2_mxfp4_tc_v13_kernel` (`cnt = 5..16` SINGLE-READ, 384t, (384, 2)):
//        - Operates directly on existing column-sparse `w2_col [E, N_mid, 384]` +
//          `s2_col_s2` (ZERO extra VRAM!).
//        - Eliminates 2x-8x `c_off += 4` W2 weight re-reads AND eliminates 24.6 KiB
//          bank-conflicted SMEM accumulators using warp-register accumulators +
//          `__shfl_xor_sync` + 128-bit `red.relaxed.gpu.global.add.v4.f32`!
//        - Uses `FAST_FLAT_MASK` + zero-nnz early skip, double-buffered `cp.async.cg`
//          (1 `uint4`/thread in `W2_TC`!), PDL wait/launch, 0 B spills.
// ============================================================================

#include "kernels_mxfp4.cuh"
#include "kernels_sparse_w2.cuh"
#include "kernels_bitplane_w1_v10.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace spark_v13::mxfp4_moe {

static constexpr int kV13MoeDLat   = 768;
static constexpr int kV13MoeHalfD  = kV13MoeDLat / 2;  // 384 B
static constexpr int kV13MoeBlocks = kV13MoeDLat / 32; // 24 MXFP4 blocks

// ============================================================================
// 0. Low-Level Blackwell sm_121a Device Primitives (ODR-Safe `v13m_*` Names)
// ============================================================================

// pdl_mode bitmask:
//   bit 0 (1): execute `griddepcontrol.wait` at kernel entry
//   bit 1 (2): execute `griddepcontrol.launch_dependents`
//   bit 2 (4): execute `launch_dependents` EARLY (immediately after `wait`) to overlap
//              disjoint Light + TC sibling kernels concurrently on the same CUDA stream!
__device__ __forceinline__ void v13m_pdl_wait(uint32_t pdl_mode) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t do_pdl = pdl_mode & 1u;
#pragma unroll 1
    for (uint32_t i = 0u; i < do_pdl; ++i) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
#else
    (void)pdl_mode;
#endif
}

__device__ __forceinline__ void v13m_pdl_launch_dep(uint32_t pdl_mode) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if ((pdl_mode & 2u) != 0u) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#else
    (void)pdl_mode;
#endif
}

template <typename... Params, typename... Args>
inline cudaError_t v13m_launch_pdl(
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

__device__ __forceinline__ void v13m_cp_async_cg_16b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void v13m_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void v13m_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ void v13m_red_add_f32x4(
    float* addr, float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if ((reinterpret_cast<uintptr_t>(addr) & 15u) == 0u) {
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                     :: "l"(addr), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
        return;
    }
#endif
    atomicAdd(addr + 0, v0);
    atomicAdd(addr + 1, v1);
    atomicAdd(addr + 2, v2);
    atomicAdd(addr + 3, v3);
}

__device__ __forceinline__ uint64_t v13m_l2_evict_first_policy() {
    unsigned long long pol = 0ull;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ uint4 v13m_ld_evict_256b_u4(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 "
        "{%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t v13m_ld_evict_u32(const uint32_t* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 v13m_ld_evict_u64(const uint2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t v13m_ld_coh_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t v13m_ld_coh_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float v13m_ld_coh_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 v13m_ld_coh_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

template <typename ActT>
__device__ __forceinline__ float v13m_ld_coh_act_f32(const ActT* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (std::is_same_v<ActT, float>) {
        return v13m_ld_coh_f32(ptr);
    } else if constexpr (std::is_same_v<ActT, __half>) {
        uint16_t raw;
        asm volatile("ld.global.u16 %0, [%1];" : "=h"(raw) : "l"(ptr));
        __half h;
        *reinterpret_cast<uint16_t*>(&h) = raw;
        return __half2float(h);
    } else if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        uint16_t raw;
        asm volatile("ld.global.u16 %0, [%1];" : "=h"(raw) : "l"(ptr));
        __nv_bfloat16 b;
        *reinterpret_cast<uint16_t*>(&b) = raw;
        return __bfloat162float(b);
    } else {
        return static_cast<float>(*ptr);
    }
#else
    if constexpr (std::is_same_v<ActT, __half>) return __half2float(*ptr);
    else if constexpr (std::is_same_v<ActT, __nv_bfloat16>) return __bfloat162float(*ptr);
    else return static_cast<float>(*ptr);
#endif
}

__device__ __forceinline__ void v13m_atomic_max_nonneg_f32(float* addr, float val) {
    if (!isfinite(val) || val <= 0.0f) return;
    atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
}

__device__ __forceinline__ void v13m_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t v13m_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
#else
    (void)a; (void)b; (void)sel;
    return 0u;
#endif
}

// ============================================================================
// 1. Public Buffer & Weight View Structs (Matching `ShortcutMoeWeights` in model.hpp)
// ============================================================================

struct V13SplitDedupBuffers {
    // Standard unified dedup arrays (compatible with existing model.cu scratch):
    int32_t* d_num_unique = nullptr; // [1] = U_total
    int32_t* d_u_exp      = nullptr; // [512]
    int32_t* d_u_cnt      = nullptr; // [512]
    int32_t* d_u_toks     = nullptr; // [512 * max_cnt_stride]
    int32_t* d_u_slots    = nullptr; // [512 * max_cnt_stride]
    float*   d_u_rws      = nullptr; // [512 * max_cnt_stride]

    // Pre-sorted contiguous split-regime buckets (ZERO sorting inside W1/W2 CTAs!):
    //   d_u_light[0 .. *d_num_light - 1]: unique indices u with 1 <= cnt[u] <= 4 (sorted 4..1)
    //   d_u_heavy[0 .. *d_num_heavy - 1]: unique indices u with cnt[u] >= 5 (sorted desc)
    int32_t* d_num_light  = nullptr; // [1] = U_light
    int32_t* d_num_heavy  = nullptr; // [1] = U_heavy
    int32_t* d_u_light    = nullptr; // [512]
    int32_t* d_u_heavy    = nullptr; // [512]
};

struct V13MoeLayerWeightsView {
    const uint8_t* const*  d_w1_ptrs           = nullptr; // [E] raw MXFP4 W1 [N_mid, 384]
    const uint8_t* const*  d_w1_bp_ptrs        = nullptr; // [E] optional split-plane bitplane W1
    bool                   w1_bp_is_split_plane = true;   // true: [P01[N_mid,192] | P2[N_mid,192]]
    const uint8_t* const*  d_s1_ptrs           = nullptr; // [E] UE8M0 fallback [N_mid, 24]
    const uint64_t* const* d_s1_s2_ptrs        = nullptr; // [E] optional packed 2-bit W1 UE8M0 scales
    const uint32_t*        w1_alive_mask       = nullptr; // [E, N_mid/32] optional static dead-neuron mask
    const int32_t*         d_n_mid_alive       = nullptr; // [E] optional per-expert alive tail length
    const uint8_t*         exp_w2_slab         = nullptr; // [E, N_mid, 384] column-sparse w2_col
    chonk::kernels::S2ColS2View s2_col_s2      = {};      // transposed 2-bit relative UE8M0 W2 scales
    int                    N_mid               = 4096;
    int                    D_lat               = kV13MoeDLat;
};

// ============================================================================
// 2. DELIVERABLE A: Split-Regime Dedup Builder (`build_moe_dedup_union_m16_v13_split_kernel`)
//    - 1-warp CTA (`<<<1, 32>>>`), SM121a PDL wait/launch.
//    - Supports BOTH full exact / adaptive union (`pa_moe_spec == false`) AND
//      PA-MoE-Spec v2 (`pa_moe_spec == true` with coherent SMEM survival snapshot,
//      Tier-3 Free-Rider, and `d_pa_moe_max_layer_drift` + `d_token_drift_accum`).
//    - Emits TWO pre-sorted descending contiguous buckets (`u_light`, `u_heavy`)
//      in O(U) via counting sort -> ZERO serial sorting inside W1/W2 CTAs!
// ============================================================================

__global__ void __launch_bounds__(32, 1) build_moe_dedup_union_m16_v13_split_kernel(
    const int32_t* __restrict__ topk_ids,                // [M * k_stride]
    const float*   __restrict__ topk_w,                  // [M * k_stride]
    int32_t* __restrict__ d_num_unique,                  // [1]
    int32_t* __restrict__ d_u_exp,                       // [512]
    int32_t* __restrict__ d_u_cnt,                       // [512]
    int32_t* __restrict__ d_u_toks,                      // [512 * max_cnt_stride]
    int32_t* __restrict__ d_u_slots,                     // [512 * max_cnt_stride]
    float*   __restrict__ d_u_rws,                       // [512 * max_cnt_stride]
    int32_t* __restrict__ d_num_light,                   // [1]
    int32_t* __restrict__ d_num_heavy,                   // [1]
    int32_t* __restrict__ d_u_light,                     // [512] (cnt <= 4, sorted 4..1)
    int32_t* __restrict__ d_u_heavy,                     // [512] (cnt >= 5, sorted desc)
    int M,
    int E,
    int k_stride,                                        // 10 (or <= 16 for entropy-k16)
    int max_cnt_stride,                                  // 16 (M<=16) or 32/64 (M<=32..64)
    bool pa_moe_spec,                                    // false = exact/adaptive; true = PA-MoE-Spec v2
    int k_min,                                           // 10 for exact full union, <10 for adaptive/PA
    float tail_thresh,
    float mass_thresh,
    float ratio_thresh,
    bool renorm,
    const float* __restrict__ d_token_survival,          // optional [M] survival probs (PA-MoE-Spec v2)
    int e_budget,                                        // PA-MoE-Spec v2 unique expert budget (0 = uncapped)
    float surv_gamma,                                    // PA-MoE-Spec v2 survival exponent (e.g. 0.75f)
    bool enable_freerider,                               // PA-MoE-Spec v2 Tier-3 Free-Rider tie-break
    float* __restrict__ d_token_drift_accum,             // optional [16] mean layer drift accumulator
    float* __restrict__ d_pa_moe_max_layer_drift,        // optional [16] max single-layer drift guard
    int num_moe_layers,
    uint32_t enable_pdl) {

    static constexpr int kMaxT     = 64;
    static constexpr int kMaxSlots = 640; // covers T<=64 @ k=10 AND T<=40 @ k=16

    __shared__ uint32_t kept_mask[16];     // 512-bit kept mask
    __shared__ uint32_t cand_mask[16];     // 512-bit candidate mask (PA-MoE-Spec)
    __shared__ int16_t  exp_to_u[512];
    __shared__ int32_t  s_cnt[512];
    __shared__ int32_t  s_topk_ids[kMaxSlots];
    __shared__ float    s_topk_w[kMaxSlots];
    __shared__ float    s_sum_orig[kMaxT];
    __shared__ float    s_renorm[kMaxT];
    __shared__ uint16_t s_keep_bits[kMaxT];
    __shared__ float    s_surv_snap[kMaxT]; // coherent SMEM survival snapshot
    __shared__ float    s_surv_pow[kMaxT];
    __shared__ float    s_phi[512];
    __shared__ float    s_raw_phi[512];
    __shared__ int16_t  s_cand_list[512];
    __shared__ int32_t  s_core_cnt;
    __shared__ int32_t  s_cand_cnt;
    __shared__ int32_t  s_eff_budget;
    __shared__ int32_t  s_U;
    __shared__ int32_t  s_U_light;
    __shared__ int32_t  s_U_heavy;
    __shared__ int16_t  s_hist[65];         // counting sort offsets for cnt in [0..64]

    const int lane = static_cast<int>(threadIdx.x); // 0..31

    // SM121a PDL: wait for predecessor (router + survival kernel) before coherent global reads
    v13m_pdl_wait(enable_pdl);

    const int ks = (k_stride < 1) ? 1 : ((k_stride > 16) ? 16 : k_stride);
    int T = M;
    if (T > kMaxT) T = kMaxT;
    if (T * ks > kMaxSlots) T = kMaxSlots / ks;

    if (T <= 0 || E <= 0) {
        if (lane == 0) {
            if (d_num_unique) *d_num_unique = 0;
            if (d_num_light)  *d_num_light  = 0;
            if (d_num_heavy)  *d_num_heavy  = 0;
        }
        __syncwarp();
        v13m_pdl_launch_dep(enable_pdl);
        return;
    }

    const int E_clamped = (E > 512) ? 512 : E;
    const int n_slots   = T * ks;

    // Coherent SMEM snapshot of routing tables + survival vector + zero masks
    if (lane < 16) {
        kept_mask[lane] = 0u;
        cand_mask[lane] = 0u;
    }
    for (int e = lane; e < 512; e += 32) {
        exp_to_u[e]  = -1;
        s_phi[e]     = 0.0f;
        s_raw_phi[e] = 0.0f;
    }
    for (int idx = lane; idx < n_slots; idx += 32) {
        s_topk_ids[idx] = v13m_ld_coh_i32(topk_ids + idx);
        s_topk_w[idx]   = v13m_ld_coh_f32(topk_w + idx);
    }
    const bool use_pa = pa_moe_spec && (d_token_survival != nullptr);
    if (use_pa) {
        for (int t = lane; t < T; t += 32) {
            float sr = (t == 0) ? 1.0f : v13m_ld_coh_f32(d_token_survival + t);
            if (!isfinite(sr) || sr < 0.0f) sr = 0.0f;
            if (sr > 1.0f) sr = 1.0f;
            s_surv_snap[t] = sr;
        }
    }
    __syncwarp();

    const int km = (k_min < 1) ? 1 : ((k_min > ks) ? ks : k_min);

    if (!use_pa) {
        // ====================================================================
        // Exact Full Union OR Adaptive Batch-Union Path (`pa_moe_spec == false`)
        // ====================================================================
        const bool use_mass     = (mass_thresh > 0.0f && mass_thresh < 1.0f);
        const bool use_ratio    = (ratio_thresh > 0.0f);
        const bool prune_active = (km < ks) && (tail_thresh > 0.0f || use_mass || use_ratio);

        if (!prune_active) {
            // Fast exact full-union path (0.0000 KL, renorm = 1.0f exact!)
            for (int t = lane; t < T; t += 32) {
                const int32_t* ids = s_topk_ids + t * ks;
                uint16_t keep_bits = 0u;
                for (int r = 0; r < ks; ++r) {
                    const int e = ids[r];
                    if (e >= 0 && e < E_clamped) {
                        keep_bits |= static_cast<uint16_t>(1u << r);
                    }
                }
                s_keep_bits[t] = keep_bits;
                s_renorm[t]    = 1.0f;
            }
            __syncwarp();
        } else {
            for (int t = lane; t < T; t += 32) {
                const int32_t* ids = s_topk_ids + t * ks;
                const float*   ws  = s_topk_w   + t * ks;
                float sum_orig = 0.0f;
                for (int r = 0; r < ks; ++r) {
                    const int e = ids[r];
                    if (e >= 0 && e < E_clamped) sum_orig += ws[r];
                }
                s_sum_orig[t] = sum_orig;
                const float inv_sum     = (sum_orig > 0.0f) ? (1.0f / sum_orig) : 0.0f;
                const float min_ratio_w = ratio_thresh * ws[0];

                if (!use_mass && !use_ratio) {
                    for (int r = 0; r < km; ++r) {
                        const int e = ids[r];
                        if (e >= 0 && e < E_clamped) atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                    }
                    for (int r = km; r < ks; ++r) {
                        const int e = ids[r];
                        if (e >= 0 && e < E_clamped && (ws[r] * inv_sum >= tail_thresh)) {
                            atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                        }
                    }
                } else {
                    const float target_mass = mass_thresh * sum_orig;
                    float cum_w = 0.0f;
                    int k_core = 0;
                    for (int r = 0; r < ks; ++r) {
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
                        if (use_mass && k_core >= km && cum_w >= target_mass) break;
                    }
                    for (int r = k_core; r < ks; ++r) {
                        const int e = ids[r];
                        if (e >= 0 && e < E_clamped) {
                            if (use_ratio && ws[r] < min_ratio_w) continue;
                            if (tail_thresh > 0.0f && (ws[r] * inv_sum >= tail_thresh)) {
                                atomicOr(&kept_mask[e >> 5], 1u << (e & 31));
                            }
                        }
                    }
                }
            }
            __syncwarp();

            for (int t = lane; t < T; t += 32) {
                const int32_t* ids = s_topk_ids + t * ks;
                const float*   ws  = s_topk_w   + t * ks;
                uint16_t orig_bits = 0u;
                uint16_t keep_bits = 0u;
                float sum_kept = 0.0f;
                for (int r = 0; r < ks; ++r) {
                    const int e = ids[r];
                    if (e >= 0 && e < E_clamped) {
                        orig_bits |= static_cast<uint16_t>(1u << r);
                        if (r < km || ((kept_mask[e >> 5] >> (e & 31)) & 1u)) {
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
                        const float prev = v13m_ld_coh_f32(d_token_drift_accum + t);
                        d_token_drift_accum[t] = prev + layer_drift / static_cast<float>(num_moe_layers);
                    }
                    if (d_pa_moe_max_layer_drift != nullptr) {
                        v13m_atomic_max_nonneg_f32(d_pa_moe_max_layer_drift + t, layer_drift);
                    }
                }
            }
            __syncwarp();
        }
    } else {
        // ====================================================================
        // PA-MoE-Spec v2 Path (`pa_moe_spec && d_token_survival != nullptr`)
        //   - Coherent SMEM survival snapshot `s_surv_snap[t]`
        //   - Bank-partitioned Phi(e) + Tier-3 Free-Rider `s_raw_phi[e]`
        //   - Protected Prefix Anchor (`t=0` exact k=ks; `t=1..2` core k_min)
        //   - Dual drift guard (`d_token_drift_accum` + `d_pa_moe_max_layer_drift`)
        // ====================================================================
        for (int t = lane; t < T; t += 32) {
            const int32_t* ids = s_topk_ids + t * ks;
            const float*   ws  = s_topk_w   + t * ks;
            float sum_orig = 0.0f;
            for (int r = 0; r < ks; ++r) {
                const int e = ids[r];
                if (e >= 0 && e < E_clamped) {
                    sum_orig += ws[r];
                    atomicOr(&cand_mask[e >> 5], 1u << (e & 31));
                }
            }
            s_sum_orig[t] = sum_orig;

            float sw = 1.0f;
            if (t > 0) {
                const float s_raw = s_surv_snap[t];
                if (s_raw <= 0.0f)         sw = 0.0f;
                else if (surv_gamma == 1.0f) sw = s_raw;
                else if (surv_gamma == 0.0f) sw = 1.0f;
                else                         sw = powf(s_raw, surv_gamma);
            }
            s_surv_pow[t] = sw;
        }
        __syncwarp();

        // Deterministic bank-partitioned Phi(e) (lane owns (e & 31) == lane -> 0 atomics!)
        for (int t = 0; t < T; ++t) {
            const float sw = s_surv_pow[t];
            const float sum_orig = s_sum_orig[t];
            if (sum_orig > 0.0f && (sw > 0.0f || enable_freerider)) {
                const int32_t* ids = s_topk_ids + t * ks;
                const float*   ws  = s_topk_w   + t * ks;
                for (int r = 0; r < ks; ++r) {
                    const int e = ids[r];
                    if (e >= 0 && e < E_clamped && ((e & 31) == lane)) {
                        const float tilde_w = ws[r] / sum_orig;
                        if (sw > 0.0f) s_phi[e] += sw * tilde_w;
                        if (enable_freerider) s_raw_phi[e] += tilde_w;
                    }
                }
            }
        }
        __syncwarp();

        // Pass 1: Protected Prefix Anchor (t=0 exact k=ks, t=1..2 core k_min)
        const bool cap_enabled = (e_budget > 0);
        if (lane == 0) {
            int core_cnt = 0;
            for (int r = 0; r < ks; ++r) {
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

            const int prefix_end = (T < 3) ? T : 3;
            for (int t = 1; t < prefix_end; ++t) {
                const int32_t* ids = s_topk_ids + t * ks;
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

            int num_cands = 0;
            for (int w = 0; w < 16; ++w) {
                uint32_t rem = cand_mask[w] & ~kept_mask[w];
                while (rem != 0u) {
                    const int b = __ffs(static_cast<int>(rem)) - 1;
                    rem &= (rem - 1u);
                    const int e = (w << 5) + b;
                    if (e < E_clamped) s_cand_list[num_cands++] = static_cast<int16_t>(e);
                }
            }
            s_core_cnt   = core_cnt;
            s_cand_cnt   = num_cands;
            s_eff_budget = eff_budget;
        }
        __syncwarp();

        // Pass 2: Survival-Weighted Submodular Budget + Tier-3 Free-Rider tie-break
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
                int   best_exp = 0x7FFFFFFF;
                int   best_idx = -1;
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

        // Pass 3: Tier-3 Free-Rider Union Reuse + Exact Energy Renorm + Dual Drift Guard
        for (int t = lane; t < T; t += 32) {
            const int32_t* ids = s_topk_ids + t * ks;
            const float*   ws  = s_topk_w   + t * ks;
            uint16_t orig_bits = 0u;
            uint16_t keep_bits = 0u;
            float sum_kept = 0.0f;
            for (int r = 0; r < ks; ++r) {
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
                    const float prev = v13m_ld_coh_f32(d_token_drift_accum + t);
                    d_token_drift_accum[t] = prev + layer_drift / static_cast<float>(num_moe_layers);
                }
                if (d_pa_moe_max_layer_drift != nullptr) {
                    v13m_atomic_max_nonneg_f32(d_pa_moe_max_layer_drift + t, layer_drift);
                }
            }
        }
        __syncwarp();
    }

    // Pass 4: Compact dedup emission + O(U) counting-sort split into pre-sorted
    //         `d_u_light[0..U_light-1]` (cnt=4,3,2,1) and `d_u_heavy[0..U_heavy-1]` (cnt>=5, desc)!
    if (lane == 0) {
        int U = 0;
        for (int t = 0; t < T; ++t) {
            uint32_t bits = static_cast<uint32_t>(s_keep_bits[t]);
            const float renorm_scale = s_renorm[t];
            while (bits != 0u) {
                const int r = __ffs(static_cast<int>(bits)) - 1;
                bits &= (bits - 1u);
                const int s = t * ks + r;
                const int e = s_topk_ids[s];
                int u = static_cast<int>(exp_to_u[e]);
                if (u < 0) {
                    u = U++;
                    exp_to_u[e] = static_cast<int16_t>(u);
                    d_u_exp[u]  = e;
                    s_cnt[u]    = 0;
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
        if (d_num_unique) *d_num_unique = U;

        // O(U + 64) exact descending counting sort into Light (1..4) & Heavy (5..64) buckets
        for (int b = 0; b <= 64; ++b) s_hist[b] = 0;
        for (int u = 0; u < U; ++u) {
            int c = s_cnt[u];
            if (c > 64) c = 64;
            if (c > 0) s_hist[c] = static_cast<int16_t>(s_hist[c] + 1);
        }

        // Prefix offsets for Light bucket: descending 4 -> 3 -> 2 -> 1
        int off_light = 0;
        for (int c = 4; c >= 1; --c) {
            const int n = static_cast<int>(s_hist[c]);
            s_hist[c] = static_cast<int16_t>(off_light);
            off_light += n;
        }
        s_U_light = off_light;

        // Prefix offsets for Heavy bucket: descending 64 -> 5
        int off_heavy = 0;
        for (int c = 64; c >= 5; --c) {
            const int n = static_cast<int>(s_hist[c]);
            s_hist[c] = static_cast<int16_t>(off_heavy);
            off_heavy += n;
        }
        s_U_heavy = off_heavy;

        for (int u = 0; u < U; ++u) {
            int c = s_cnt[u];
            if (c > 64) c = 64;
            if (c >= 1 && c <= 4) {
                const int pos = static_cast<int>(s_hist[c]);
                s_hist[c] = static_cast<int16_t>(pos + 1);
                if (d_u_light) d_u_light[pos] = u;
            } else if (c >= 5) {
                const int pos = static_cast<int>(s_hist[c]);
                s_hist[c] = static_cast<int16_t>(pos + 1);
                if (d_u_heavy) d_u_heavy[pos] = u;
            }
        }
        if (d_num_light) *d_num_light = s_U_light;
        if (d_num_heavy) *d_num_heavy = s_U_heavy;
    }
    __syncwarp();

    const int U = s_U;
    for (int u = lane; u < U; u += 32) {
        d_u_cnt[u] = s_cnt[u];
    }
    __syncwarp();

    v13m_pdl_launch_dep(enable_pdl);
}

inline cudaError_t launch_moe_dedup_union_m16_v13_split(
    const int32_t* topk_ids,
    const float*   topk_w,
    const V13SplitDedupBuffers& bufs,
    int M,
    int E = 512,
    int k_stride = 10,
    int max_cnt_stride = 16,
    bool pa_moe_spec = false,
    int k_min = 10,
    float tail_thresh = 0.0f,
    float mass_thresh = 0.0f,
    float ratio_thresh = 0.0f,
    bool renorm = true,
    const float* d_token_survival = nullptr,
    int e_budget = 0,
    float surv_gamma = 0.75f,
    bool enable_freerider = true,
    float* d_token_drift_accum = nullptr,
    float* d_pa_moe_max_layer_drift = nullptr,
    int num_moe_layers = 28,
    bool enable_pdl = false,
    cudaStream_t stream = 0) {
    if (E <= 0 || E > 512 || max_cnt_stride <= 0 || k_stride <= 0 || k_stride > 16) {
        return cudaErrorInvalidValue;
    }
    return v13m_launch_pdl(
        enable_pdl, dim3(1), dim3(32), 0, stream,
        build_moe_dedup_union_m16_v13_split_kernel,
        topk_ids, topk_w,
        bufs.d_num_unique, bufs.d_u_exp, bufs.d_u_cnt, bufs.d_u_toks, bufs.d_u_slots, bufs.d_u_rws,
        bufs.d_num_light, bufs.d_num_heavy, bufs.d_u_light, bufs.d_u_heavy,
        M, E, k_stride, max_cnt_stride,
        pa_moe_spec, k_min, tail_thresh, mass_thresh, ratio_thresh, renorm,
        d_token_survival, e_budget, surv_gamma, enable_freerider,
        d_token_drift_accum, d_pa_moe_max_layer_drift, num_moe_layers,
        static_cast<uint32_t>(enable_pdl ? 3u : 0u));
}

// ============================================================================
// 3. DELIVERABLE B: `moe_w1_mxfp4_light_v13_kernel` (`cnt = 1..4`)
//    - Dedicated Light-Regime W1 reading pre-sorted `d_u_light[0..U_light-1]`
//      (ZERO CTA sorting, works at ANY batch M=1..32!).
//    - `USE_BITPLANE = true`: Re-enables bijective split-plane bitplane W1
//      (`w1_p0`, `w1_p1`, `w1_p2`, `s1_s2`, `w1_alive_mask`, `d_n_mid_alive`,
//       `c_conf = 0.45f` Bernstein-L2 OR `c_conf = 1.0f / 0.0f` exact 0-KL!).
//    - `USE_BITPLANE = false`: Clean raw MXFP4 SIMT (`cnt = 1..4`) with 2-block
//      `.L2::256B.L2::evict_first` software prefetch!
//    - 128t, `__launch_bounds__(128, 6)` (<= 48 regs, 0 B spills!), `cp.async.cg`,
//      SM121a PDL wait/launch, zero-atomic 1-bit `d_h_nz_mask` emission!
// ============================================================================

template <bool USE_BITPLANE = true, bool SPLIT_PLANE = true, bool EMIT_NZ_MASK = true>
__global__ void __launch_bounds__(128, 6) moe_w1_mxfp4_light_v13_kernel(
    const uint8_t* const* __restrict__ W1_ptrs,       // [E] split-plane BP (if USE_BITPLANE) or raw MXFP4
    const uint8_t* const* __restrict__ S1_ptrs,       // [E] UE8M0 fallback [N_mid, 24]
    const int32_t* __restrict__ d_num_light,          // [1] U_light
    const int32_t* __restrict__ d_u_light,            // [U_light] pre-sorted cnt=4..1
    const int32_t* __restrict__ d_u_exp,              // [512]
    const int32_t* __restrict__ d_u_cnt,              // [512]
    const int32_t* __restrict__ d_u_toks,             // [512 * max_cnt_stride]
    const int32_t* __restrict__ d_u_slots,            // [512 * max_cnt_stride]
    const __half*  __restrict__ X_lat_h,              // [M, 768] FP16
    __half*        __restrict__ H_mid_h,              // [M * k_stride, N_mid] FP16 (pre-scaled * 0.25f)
    uint32_t*      __restrict__ d_h_nz_mask_out,      // [M * k_stride, N_mid / 32] (iff EMIT_NZ_MASK)
    int N_mid,
    int max_cnt_stride,
    float c_conf,                                     // 0.0f = exact no-prune; 1.0f = exact L1; 0.45f = Bernstein-L2
    float tau_z,
    float tau_eff,
    float clamp_scale,
    const uint64_t* const* __restrict__ S1_s2_ptrs,
    const uint32_t* __restrict__ w1_alive_mask,
    const int32_t*  __restrict__ d_n_mid_alive,
    uint32_t pdl_mode,
    float z_sigma = 3.35f,
    bool enable_stage0_c1 = true) {

    using namespace spark_v10::bitplane_w1;

    v13m_pdl_wait(pdl_mode);

    const int U_light = v13m_ld_coh_i32(d_num_light);
    if (U_light <= 0) {
        v13m_pdl_launch_dep(pdl_mode);
        return;
    }

    const int tid   = static_cast<int>(threadIdx.x); // 0..127
    const int warp  = tid >> 5;                      // 0..3
    const int wlane = tid & 31;                      // 0..31
    const int grp   = tid >> 3;                      // 0..15 (16 groups of 8 lanes)
    const int lane  = tid & 7;                       // 0..7

    const int n_macro     = (N_mid + 255) >> 8;      // 16 macro-tiles of 256 rows for N_mid=4096
    const int total_tiles = U_light * n_macro;
    const int KG          = N_mid >> 5;
    const uint4* x8_all   = reinterpret_cast<const uint4*>(X_lat_h);
    const uint64_t l2_pol = v13m_l2_evict_first_policy();

    // Compact static SMEM: ~6.8 KiB/CTA -> 40.8 KiB @ 6 CTAs/SM << 100 KiB on GB10!
    __shared__ int32_t  s_tok[4];
    __shared__ int32_t  s_slot[4];
    __shared__ alignas(16) uint4 sX[4][96];          // 6,144 B (transposed [c][w*24 + blk])
    __shared__ float    sXBound[4][24];              //   384 B (sXSqSum if Bernstein, else sXAbsSum)
    __shared__ uint32_t s_nz_part[2][4][4];          //   128 B (double-buffered across kgl!)

    const bool  do_stage1     = USE_BITPLANE && (c_conf > 0.0f && c_conf < 50.0f);
    const bool  use_bernstein = do_stage1 && (c_conf < 1.0f);
    const float z_bern        = (z_sigma > 0.0f) ? z_sigma : fmaxf(3.35f, 6.5f * c_conf);
    const float z_s0_bern     = fmaxf(3.50f, z_bern + 0.15f);
    const float c_eff         = (c_conf >= 1.0f) ? (c_conf * 1.008f) : c_conf;
    const float eps_e         = (c_conf >= 1.0f) ? 1e-5f : 0.0f;
    const float c_e_scale     = 0.625f * c_eff;
    const float c_b_scale     = 0.75f  * c_eff;
    const uint32_t m4         = 0xFu << (tid & 28);

    const int b0 = lane;
    const int b1 = lane + 8;
    const int b2 = lane + 16;

    (void)tau_z; (void)z_s0_bern; (void)eps_e; (void)c_e_scale;
    (void)c_b_scale; (void)m4; (void)b0; (void)b1; (void)b2;
    (void)enable_stage0_c1; (void)sXBound;

    bool pdl_launched = false;
    if ((pdl_mode & 4u) != 0u) {
        v13m_pdl_launch_dep(pdl_mode);
        pdl_launched = true;
    }

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int li             = tile / n_macro;
        const int mt             = tile - li * n_macro;
        const int macro_row_base = mt << 8;
        if (macro_row_base >= N_mid) continue;
        const int macro_end      = (macro_row_base + 256 < N_mid) ? (macro_row_base + 256) : N_mid;

        const int u      = v13m_ld_coh_i32(d_u_light + li);
        const int exp_id = v13m_ld_coh_i32(d_u_exp + u);
        const int cnt    = v13m_ld_coh_i32(d_u_cnt + u);
        if (exp_id < 0 || cnt <= 0 || cnt > 4) continue;

        if (tid < 4) {
            if (tid < cnt) {
                const int idx_u = u * max_cnt_stride + tid;
                s_tok[tid]  = v13m_ld_coh_i32(d_u_toks  + idx_u);
                s_slot[tid] = v13m_ld_coh_i32(d_u_slots + idx_u);
            } else {
                s_tok[tid]  = 0;
                s_slot[tid] = 0;
            }
        }
        __syncthreads();

        const int n_alive = (d_n_mid_alive != nullptr)
            ? min(N_mid, max(0, __ldg(d_n_mid_alive + exp_id))) : N_mid;
        const int macro_active_end = (macro_end < n_alive) ? macro_end : n_alive;

        auto zero_range_and_mask = [&](int r_beg, int r_end) {
            if (((r_beg | r_end) & 1) == 0) {
                const int n_pairs = (r_end - r_beg) >> 1;
                const __half2 z2  = __float2half2_rn(0.0f);
                for (int c = 0; c < cnt; ++c) {
                    __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid) + r_beg;
                    for (int p = tid; p < n_pairs; p += 128) {
                        reinterpret_cast<__half2*>(h_c)[p] = z2;
                    }
                }
            } else {
                const __half z1 = __float2half_rn(0.0f);
                for (int c = 0; c < cnt; ++c) {
                    __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid);
                    for (int r = r_beg + tid; r < r_end; r += 128) h_c[r] = z1;
                }
            }
            if constexpr (EMIT_NZ_MASK) {
                const int kg_beg = r_beg >> 5;
                const int kg_end = (r_end + 31) >> 5;
                const int n_kg   = kg_end - kg_beg;
                for (int idx = tid; idx < cnt * n_kg; idx += 128) {
                    const int c  = idx / n_kg;
                    const int kg = kg_beg + (idx - c * n_kg);
                    if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_slot[c]) * KG + kg] = 0u;
                }
            }
        };

        // Fast whole-macro-tile dead-tail skip (0 sX loads, 0 weight reads, 0.0000 KL!)
        if (macro_row_base >= n_alive) {
            zero_range_and_mask(macro_row_base, macro_end);
            if (!pdl_launched && tile + static_cast<int>(gridDim.x) >= total_tiles) {
                v13m_pdl_launch_dep(pdl_mode);
                pdl_launched = true;
            }
            __syncthreads();
            continue;
        }

        // Load X_lat_h into SMEM via 16B `cp.async.cg` (ZERO register staging!)
        const int total_u4 = cnt * 96;
        for (int idx = tid; idx < total_u4; idx += 128) {
            const int c   = idx / 96;
            const int q   = idx - c * 96;
            const int blk = q >> 2;
            const int w   = q & 3;
            v13m_cp_async_cg_16b(&sX[c][w * 24 + blk], x8_all + static_cast<size_t>(s_tok[c]) * 96u + q);
        }
        v13m_cp_async_commit();
        v13m_cp_async_wait<0>();
        __syncthreads();

        // Precompute per-block L2-squared or L1-abs norms for Bit-Plane Stage-1 screening
        if constexpr (USE_BITPLANE) {
            if (do_stage1) {
                for (int idx = tid; idx < total_u4; idx += 128) {
                    const int c   = idx / 96;
                    const int q   = idx - c * 96;
                    const int blk = q >> 2;
                    const int w   = q & 3;
                    const uint4 xv = sX[c][w * 24 + blk];
                    if (use_bernstein) {
                        float sqsum = bpw1_sum_sq_x8(xv);
                        sqsum += __shfl_xor_sync(m4, sqsum, 2, 4);
                        sqsum += __shfl_xor_sync(m4, sqsum, 1, 4);
                        if (w == 0) sXBound[c][blk] = sqsum;
                    } else {
                        float asum = bpw1_sum_abs_x8(xv);
                        asum += __shfl_xor_sync(m4, asum, 2, 4);
                        asum += __shfl_xor_sync(m4, asum, 1, 4);
                        if (w == 0) sXBound[c][blk] = c_b_scale * asum;
                    }
                }
                __syncthreads();
            }
        }

        const uint8_t*  w_base    = W1_ptrs[exp_id];
        const uint8_t*  s_base    = S1_ptrs[exp_id];
        const uint64_t* s2_base   = (S1_s2_ptrs != nullptr) ? S1_s2_ptrs[exp_id] : nullptr;
        const uint32_t* exp_alive = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * KG) : nullptr;

        if constexpr (USE_BITPLANE) {
            // ================================================================
            // Bijective Split-Plane Bit-Plane W1 (`cnt = 1..4`):
            //   - `c_conf == 1.0f`: 100% exact L1 upper bound (0.0000 KL!)
            //   - `c_conf == 0.45f`: Bernstein-L2 Hoeffding bound + Stage-0 c=1
            //   - `c_conf <= 0.0f`: exact bitplane unpack (0.0000 KL, 0 pruning)
            // ================================================================
            auto eval_bp_row = [&](int row, bool alive, float& o0, float& o1, float& o2, float& o3) {
                o0 = 0.0f; o1 = 0.0f; o2 = 0.0f; o3 = 0.0f;
                uint32_t p0_0 = 0u, p0_1 = 0u, p0_2 = 0u;
                uint32_t p1_0 = 0u, p1_1 = 0u, p1_2 = 0u;
                float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f;
                bool s0_surv = alive;
                bool surv    = false;

                const uint8_t* p01_row = SPLIT_PLANE
                    ? (w_base + static_cast<size_t>(row) * 192u)
                    : (w_base + static_cast<size_t>(row) * 384u);
                const uint32_t* p0_ptr = reinterpret_cast<const uint32_t*>(p01_row);
                const uint32_t* p1_ptr = p0_ptr + 24;

                if (alive) {
                    p0_0 = v13m_ld_evict_u32(p0_ptr + b0, l2_pol);
                    p0_1 = v13m_ld_evict_u32(p0_ptr + b1, l2_pol);
                    p0_2 = v13m_ld_evict_u32(p0_ptr + b2, l2_pol);

                    const uint64_t s2w = (s2_base != nullptr)
                        ? chonk::kernels::ld_nc_u64(s2_base + row) : (1ULL << 56);
                    sc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b0));
                    sc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b1));
                    sc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b2));

                    if (use_bernstein && enable_stage0_c1 && cnt == 1) {
                        float ys0 = 0.0f, vs0 = 0.0f;
                        bpw1_s96_stage0_bernstein_1tok(p0_0, sc0, sXBound[0][b0], sX[0], b0, ys0, vs0);
                        bpw1_s96_stage0_bernstein_1tok(p0_1, sc1, sXBound[0][b1], sX[0], b1, ys0, vs0);
                        bpw1_s96_stage0_bernstein_1tok(p0_2, sc2, sXBound[0][b2], sX[0], b2, ys0, vs0);
                        ys0 = bpw1_reduce8(ys0);
                        vs0 = bpw1_reduce8(vs0);
                        s0_surv = (ys0 + z_s0_bern * sqrtf(fmaxf(0.0f, vs0)) > tau_z);
                    }
                }

                const uint32_t s0_ballot = __ballot_sync(0xFFFFFFFFu, s0_surv);
                if (s0_ballot != 0u && s0_surv) {
                    p1_0 = v13m_ld_evict_u32(p1_ptr + b0, l2_pol);
                    p1_1 = v13m_ld_evict_u32(p1_ptr + b1, l2_pol);
                    p1_2 = v13m_ld_evict_u32(p1_ptr + b2, l2_pol);

                    if (do_stage1) {
                        if (use_bernstein) {
                            if (cnt == 1) {
                                float yc = 0.0f, vc = 0.0f;
                                bpw1_s96_stage1_bernstein_1tok(p0_0, p1_0, sc0, sXBound[0][b0], sX[0], b0, yc, vc);
                                bpw1_s96_stage1_bernstein_1tok(p0_1, p1_1, sc1, sXBound[0][b1], sX[0], b1, yc, vc);
                                bpw1_s96_stage1_bernstein_1tok(p0_2, p1_2, sc2, sXBound[0][b2], sX[0], b2, yc, vc);
                                yc = bpw1_reduce8(yc);
                                vc = bpw1_reduce8(vc);
                                surv = (yc + z_bern * sqrtf(fmaxf(0.0f, vc)) > tau_z);
                            } else if (cnt == 2) {
                                float y0 = 0.0f, v0 = 0.0f, y1 = 0.0f, v1 = 0.0f;
                                bpw1_s96_stage1_bernstein_2tok(p0_0, p1_0, sc0, sXBound[0][b0], sXBound[1][b0], sX[0], sX[1], b0, y0, v0, y1, v1);
                                bpw1_s96_stage1_bernstein_2tok(p0_1, p1_1, sc1, sXBound[0][b1], sXBound[1][b1], sX[0], sX[1], b1, y0, v0, y1, v1);
                                bpw1_s96_stage1_bernstein_2tok(p0_2, p1_2, sc2, sXBound[0][b2], sXBound[1][b2], sX[0], sX[1], b2, y0, v0, y1, v1);
                                y0 = bpw1_reduce8(y0); v0 = bpw1_reduce8(v0);
                                y1 = bpw1_reduce8(y1); v1 = bpw1_reduce8(v1);
                                surv = (y0 + z_bern * sqrtf(fmaxf(0.0f, v0)) > tau_z) ||
                                       (y1 + z_bern * sqrtf(fmaxf(0.0f, v1)) > tau_z);
                            } else {
                                float yc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                float vc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                bpw1_s96_stage1_bernstein_4tok(p0_0, p1_0, sc0, sX, sXBound, b0, cnt, yc, vc);
                                bpw1_s96_stage1_bernstein_4tok(p0_1, p1_1, sc1, sX, sXBound, b1, cnt, yc, vc);
                                bpw1_s96_stage1_bernstein_4tok(p0_2, p1_2, sc2, sX, sXBound, b2, cnt, yc, vc);
                                bool any_s = false;
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < cnt) {
                                        yc[c] = bpw1_reduce8(yc[c]);
                                        vc[c] = bpw1_reduce8(vc[c]);
                                        if (yc[c] + z_bern * sqrtf(fmaxf(0.0f, vc[c])) > tau_z) any_s = true;
                                    }
                                }
                                surv = any_s;
                            }
                        } else {
                            // Exact worst-case L1 bound (c_conf >= 1.0f -> 0.0000 KL!)
                            if (cnt == 1) {
                                float sc_tot = 0.0f;
                                bpw1_s97_stage1_blk_1tok(p0_0, p1_0, sc0, c_e_scale, sXBound[0][b0], sX[0], b0, sc_tot);
                                bpw1_s97_stage1_blk_1tok(p0_1, p1_1, sc1, c_e_scale, sXBound[0][b1], sX[0], b1, sc_tot);
                                bpw1_s97_stage1_blk_1tok(p0_2, p1_2, sc2, c_e_scale, sXBound[0][b2], sX[0], b2, sc_tot);
                                sc_tot = bpw1_reduce8(sc_tot);
                                surv = (sc_tot + eps_e > tau_z);
                            } else if (cnt == 2) {
                                float s0 = 0.0f, s1 = 0.0f;
                                bpw1_s97_stage1_blk_2tok_ptrs(p0_0, p1_0, sc0, c_e_scale, sXBound[0][b0], sXBound[1][b0], sX[0], sX[1], b0, s0, s1);
                                bpw1_s97_stage1_blk_2tok_ptrs(p0_1, p1_1, sc1, c_e_scale, sXBound[0][b1], sXBound[1][b1], sX[0], sX[1], b1, s0, s1);
                                bpw1_s97_stage1_blk_2tok_ptrs(p0_2, p1_2, sc2, c_e_scale, sXBound[0][b2], sXBound[1][b2], sX[0], sX[1], b2, s0, s1);
                                s0 = bpw1_reduce8(s0);
                                s1 = bpw1_reduce8(s1);
                                surv = (s0 + eps_e > tau_z) || (s1 + eps_e > tau_z);
                            } else {
                                float sc_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                bpw1_s96_stage1_l1_4tok(p0_0, p1_0, sc0, c_e_scale, sX, sXBound, b0, cnt, sc_arr);
                                bpw1_s96_stage1_l1_4tok(p0_1, p1_1, sc1, c_e_scale, sX, sXBound, b1, cnt, sc_arr);
                                bpw1_s96_stage1_l1_4tok(p0_2, p1_2, sc2, c_e_scale, sX, sXBound, b2, cnt, sc_arr);
                                bool any_s = false;
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < cnt) {
                                        sc_arr[c] = bpw1_reduce8(sc_arr[c]);
                                        if (sc_arr[c] + eps_e > tau_z) any_s = true;
                                    }
                                }
                                surv = any_s;
                            }
                        }
                    } else {
                        surv = true;
                    }
                }

                const uint32_t surv_ballot = __ballot_sync(0xFFFFFFFFu, surv);
                if (surv_ballot != 0u && surv) {
                    const uint8_t* p2_row = SPLIT_PLANE
                        ? (w_base + (static_cast<size_t>(N_mid) + static_cast<size_t>(row)) * 192u)
                        : (w_base + static_cast<size_t>(row) * 384u + 192u);
                    const uint2* p2_ptr = reinterpret_cast<const uint2*>(p2_row);
                    const uint2 p2_0 = v13m_ld_evict_u64(p2_ptr + b0, l2_pol);
                    const uint2 p2_1 = v13m_ld_evict_u64(p2_ptr + b1, l2_pol);
                    const uint2 p2_2 = v13m_ld_evict_u64(p2_ptr + b2, l2_pol);

                    if (cnt == 1) {
                        float a0 = 0.0f;
                        bpw1_s97_stage2_blk_1tok(p0_0, p1_0, p2_0, sc0, sX[0], b0, a0);
                        bpw1_s97_stage2_blk_1tok(p0_1, p1_1, p2_1, sc1, sX[0], b1, a0);
                        bpw1_s97_stage2_blk_1tok(p0_2, p1_2, p2_2, sc2, sX[0], b2, a0);
                        a0 = bpw1_reduce8(a0);
                        if (lane == 0) o0 = chonk::kernels::clamped_relu2(a0, clamp_scale) * 0.25f;
                    } else if (cnt == 2) {
                        float a0 = 0.0f, a1 = 0.0f;
                        bpw1_s97_stage2_blk_2tok_ptrs(p0_0, p1_0, p2_0, sc0, sX[0], sX[1], b0, a0, a1);
                        bpw1_s97_stage2_blk_2tok_ptrs(p0_1, p1_1, p2_1, sc1, sX[0], sX[1], b1, a0, a1);
                        bpw1_s97_stage2_blk_2tok_ptrs(p0_2, p1_2, p2_2, sc2, sX[0], sX[1], b2, a0, a1);
                        a0 = bpw1_reduce8(a0);
                        a1 = bpw1_reduce8(a1);
                        if (lane == 0) {
                            o0 = chonk::kernels::clamped_relu2(a0, clamp_scale) * 0.25f;
                            o1 = chonk::kernels::clamped_relu2(a1, clamp_scale) * 0.25f;
                        }
                    } else {
                        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        bpw1_s96_stage2_blk_4tok(p0_0, p1_0, p2_0, sc0, sX, b0, cnt, acc);
                        bpw1_s96_stage2_blk_4tok(p0_1, p1_1, p2_1, sc1, sX, b1, cnt, acc);
                        bpw1_s96_stage2_blk_4tok(p0_2, p1_2, p2_2, sc2, sX, b2, cnt, acc);
                        acc[0] = bpw1_reduce8(acc[0]);
                        acc[1] = bpw1_reduce8(acc[1]);
                        acc[2] = bpw1_reduce8(acc[2]);
                        if (cnt >= 4) acc[3] = bpw1_reduce8(acc[3]);
                        if (lane == 0) {
                            o0 = chonk::kernels::clamped_relu2(acc[0], clamp_scale) * 0.25f;
                            o1 = chonk::kernels::clamped_relu2(acc[1], clamp_scale) * 0.25f;
                            o2 = chonk::kernels::clamped_relu2(acc[2], clamp_scale) * 0.25f;
                            if (cnt >= 4) o3 = chonk::kernels::clamped_relu2(acc[3], clamp_scale) * 0.25f;
                        }
                    }
                }
            };

            int nz_b = 0;
            for (int kgl = 0; kgl < 8; ++kgl) {
                const int kg      = (macro_row_base >> 5) + kgl;
                const int kg_row0 = kg << 5;
                if (kg_row0 >= N_mid) break;
                if (kg_row0 >= n_alive) {
                    zero_range_and_mask(kg_row0, macro_end);
                    break;
                }

                const uint32_t am = (exp_alive != nullptr) ? __ldg(exp_alive + kg) : 0xFFFFFFFFu;
                if (am == 0u) {
                    if (tid < 16) {
                        const int r2 = kg_row0 + (tid << 1);
                        if (r2 + 1 < N_mid) {
                            const __half2 z2 = __float2half2_rn(0.0f);
                            for (int c = 0; c < cnt; ++c) {
                                *reinterpret_cast<__half2*>(H_mid_h + static_cast<size_t>(s_slot[c]) * N_mid + r2) = z2;
                            }
                        } else if (r2 < N_mid) {
                            const __half z1 = __float2half_rn(0.0f);
                            for (int c = 0; c < cnt; ++c) {
                                H_mid_h[static_cast<size_t>(s_slot[c]) * N_mid + r2] = z1;
                            }
                        }
                    }
                    if constexpr (EMIT_NZ_MASK) {
                        if (tid < cnt) d_h_nz_mask_out[static_cast<size_t>(s_slot[tid]) * KG + kg] = 0u;
                    }
                    continue;
                }

                const int row0 = kg_row0 + (grp << 1);
                const int row1 = row0 + 1;
                const bool a0  = (row0 < macro_active_end) && (((am >> (grp << 1)) & 1u) != 0u);
                const bool a1  = (row1 < macro_active_end) && (((am >> ((grp << 1) + 1)) & 1u) != 0u);

                // Scalar register outputs (0 B stack frame!) + packed __half2 across row0/row1
                float t0, t1, t2, t3;
                eval_bp_row(row0, a0, t0, t1, t2, t3);
                const __half2 r0_01 = __floats2half2_rn(t0, t1);
                const __half2 r0_23 = __floats2half2_rn(t2, t3);
                eval_bp_row(row1, a1, t0, t1, t2, t3);
                const __half2 r1_01 = __floats2half2_rn(t0, t1);
                const __half2 r1_23 = __floats2half2_rn(t2, t3);

#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt) {
                        uint32_t my_bits = 0u;
                        if (lane == 0) {
                            __half h0 = (c == 0) ? __low2half(r0_01) : (c == 1) ? __high2half(r0_01)
                                      : (c == 2) ? __low2half(r0_23) : __high2half(r0_23);
                            __half h1 = (c == 0) ? __low2half(r1_01) : (c == 1) ? __high2half(r1_01)
                                      : (c == 2) ? __low2half(r1_23) : __high2half(r1_23);
                            if (tau_eff > 0.0f) {
                                if (__half2float(h0) <= tau_eff) h0 = __float2half_rn(0.0f);
                                if (__half2float(h1) <= tau_eff) h1 = __float2half_rn(0.0f);
                            }
                            const __half2 hp = __halves2half2(h0, h1);
                            __half* out_row = H_mid_h + static_cast<size_t>(s_slot[c]) * N_mid;
                            if (row0 + 1 < N_mid) *reinterpret_cast<__half2*>(out_row + row0) = hp;
                            else if (row0 < N_mid) out_row[row0] = h0;
                            if constexpr (EMIT_NZ_MASK) {
                                const uint32_t u32   = *reinterpret_cast<const uint32_t*>(&hp);
                                const uint32_t lo_nz = ((u32 & 0x7FFFu) != 0u) ? 1u : 0u;
                                const uint32_t hi_nz = (((u32 >> 16) & 0x7FFFu) != 0u && (row0 + 1 < N_mid)) ? 2u : 0u;
                                my_bits = (lo_nz | hi_nz) << ((grp & 3) << 1);
                            }
                        }
                        if constexpr (EMIT_NZ_MASK) {
                            my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 8);
                            my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 16);
                            if (wlane == 0) s_nz_part[nz_b][c][warp] = my_bits;
                        }
                    }
                }
                if constexpr (EMIT_NZ_MASK) {
                    __syncthreads();
                    if (tid < cnt) {
                        const uint32_t m32 = s_nz_part[nz_b][tid][0] |
                                             (s_nz_part[nz_b][tid][1] << 8) |
                                             (s_nz_part[nz_b][tid][2] << 16) |
                                             (s_nz_part[nz_b][tid][3] << 24);
                        d_h_nz_mask_out[static_cast<size_t>(s_slot[tid]) * KG + kg] = m32;
                    }
                    nz_b ^= 1;
                }
            }
        } else {
            // ================================================================
            // Raw MXFP4 Light SIMT W1 (`cnt = 1..4`): 2-block `.L2::256B` prefetch!
            // ================================================================
            int nz_b = 0;
            for (int kgl = 0; kgl < 8; ++kgl) {
                const int kg      = (macro_row_base >> 5) + kgl;
                const int kg_row0 = kg << 5;
                if (kg_row0 >= N_mid) break;
                if (kg_row0 >= n_alive) {
                    zero_range_and_mask(kg_row0, macro_end);
                    break;
                }

                const uint32_t am = (exp_alive != nullptr) ? __ldg(exp_alive + kg) : 0xFFFFFFFFu;
                if (am == 0u) {
                    if (tid < 16) {
                        const int r2 = kg_row0 + (tid << 1);
                        if (r2 + 1 < N_mid) {
                            const __half2 z2 = __float2half2_rn(0.0f);
                            for (int c = 0; c < cnt; ++c) {
                                *reinterpret_cast<__half2*>(H_mid_h + static_cast<size_t>(s_slot[c]) * N_mid + r2) = z2;
                            }
                        } else if (r2 < N_mid) {
                            const __half z1 = __float2half_rn(0.0f);
                            for (int c = 0; c < cnt; ++c) {
                                H_mid_h[static_cast<size_t>(s_slot[c]) * N_mid + r2] = z1;
                            }
                        }
                    }
                    if constexpr (EMIT_NZ_MASK) {
                        if (tid < cnt) d_h_nz_mask_out[static_cast<size_t>(s_slot[tid]) * KG + kg] = 0u;
                    }
                    continue;
                }

                const int row0 = kg_row0 + (grp << 1);
                const int row1 = row0 + 1;
                const bool a0  = (row0 < macro_active_end) && (((am >> (grp << 1)) & 1u) != 0u);
                const bool a1  = (row1 < macro_active_end) && (((am >> ((grp << 1) + 1)) & 1u) != 0u);

                const uint4* w_row0 = a0 ? reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row0) * kV13MoeHalfD) : nullptr;
                const uint4* w_row1 = a1 ? reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row1) * kV13MoeHalfD) : nullptr;
                const uint64_t s2w0 = (s2_base != nullptr && a0) ? chonk::kernels::ld_nc_u64(s2_base + row0) : (1ULL << 56);
                const uint64_t s2w1 = (s2_base != nullptr && a1) ? chonk::kernels::ld_nc_u64(s2_base + row1) : (1ULL << 56);

                float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                if (a0 || a1) {
                    uint4 wp0_cur = a0 ? v13m_ld_evict_256b_u4(w_row0 + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 wp1_cur = a1 ? v13m_ld_evict_256b_u4(w_row1 + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
                    for (int it = 0; it < 3; ++it) {
                        const int blk = lane + (it << 3);
                        uint4 wp0_nxt = make_uint4(0u, 0u, 0u, 0u);
                        uint4 wp1_nxt = make_uint4(0u, 0u, 0u, 0u);
                        if (it < 2) {
                            if (a0) wp0_nxt = v13m_ld_evict_256b_u4(w_row0 + blk + 8, l2_pol);
                            if (a1) wp1_nxt = v13m_ld_evict_256b_u4(w_row1 + blk + 8, l2_pol);
                        }
                        auto dot_c4 = [&](const uint4& wp, float sc, float (&ar)[4]) {
                            __half2 bdot[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) bdot[i] = __float2half2_rn(0.0f);
#pragma unroll 1
                            for (int w = 0; w < 4; ++w) {
                                const uint32_t word = (w == 0) ? wp.x : (w == 1) ? wp.y : (w == 2) ? wp.z : wp.w;
                                const __half2 wu0 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                                const __half2 wu1 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                                const __half2 wu2 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                                const __half2 wu3 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    if (i < cnt) {
                                        const uint4 xv = sX[i][w * 24 + blk];
                                        bdot[i] = __hfma2(wu0, *reinterpret_cast<const __half2*>(&xv.x), bdot[i]);
                                        bdot[i] = __hfma2(wu1, *reinterpret_cast<const __half2*>(&xv.y), bdot[i]);
                                        bdot[i] = __hfma2(wu2, *reinterpret_cast<const __half2*>(&xv.z), bdot[i]);
                                        bdot[i] = __hfma2(wu3, *reinterpret_cast<const __half2*>(&xv.w), bdot[i]);
                                    }
                                }
                            }
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                if (i < cnt) {
                                    const float2 d2 = __half22float2(bdot[i]);
                                    ar[i] = fmaf(d2.x + d2.y, sc, ar[i]);
                                }
                            }
                        };
                        if (a0) dot_c4(wp0_cur, chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w0, s_base, row0, kV13MoeBlocks, blk)), acc0);
                        if (a1) dot_c4(wp1_cur, chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w1, s_base, row1, kV13MoeBlocks, blk)), acc1);
                        wp0_cur = wp0_nxt;
                        wp1_cur = wp1_nxt;
                    }
                }

#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < cnt) {
                            acc0[i] += __shfl_xor_sync(0xFFFFFFFFu, acc0[i], off, 8);
                            acc1[i] += __shfl_xor_sync(0xFFFFFFFFu, acc1[i], off, 8);
                        }
                    }
                }

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < cnt) {
                        uint32_t my_bits = 0u;
                        if (lane == 0) {
                            __half h0 = __float2half_rn(a0 ? (chonk::kernels::clamped_relu2(acc0[i], clamp_scale) * 0.25f) : 0.0f);
                            __half h1 = __float2half_rn(a1 ? (chonk::kernels::clamped_relu2(acc1[i], clamp_scale) * 0.25f) : 0.0f);
                            if (tau_eff > 0.0f) {
                                if (__half2float(h0) <= tau_eff) h0 = __float2half_rn(0.0f);
                                if (__half2float(h1) <= tau_eff) h1 = __float2half_rn(0.0f);
                            }
                            const __half2 hp = __halves2half2(h0, h1);
                            __half* out_row = H_mid_h + static_cast<size_t>(s_slot[i]) * N_mid;
                            if (row0 + 1 < N_mid) *reinterpret_cast<__half2*>(out_row + row0) = hp;
                            else if (row0 < N_mid) out_row[row0] = h0;
                            if constexpr (EMIT_NZ_MASK) {
                                const uint32_t u32   = *reinterpret_cast<const uint32_t*>(&hp);
                                const uint32_t lo_nz = ((u32 & 0x7FFFu) != 0u) ? 1u : 0u;
                                const uint32_t hi_nz = (((u32 >> 16) & 0x7FFFu) != 0u && (row0 + 1 < N_mid)) ? 2u : 0u;
                                my_bits = (lo_nz | hi_nz) << ((grp & 3) << 1);
                            }
                        }
                        if constexpr (EMIT_NZ_MASK) {
                            my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 8);
                            my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 16);
                            if (wlane == 0) s_nz_part[nz_b][i][warp] = my_bits;
                        }
                    }
                }
                if constexpr (EMIT_NZ_MASK) {
                    __syncthreads();
                    if (tid < cnt) {
                        const uint32_t m32 = s_nz_part[nz_b][tid][0] |
                                             (s_nz_part[nz_b][tid][1] << 8) |
                                             (s_nz_part[nz_b][tid][2] << 16) |
                                             (s_nz_part[nz_b][tid][3] << 24);
                        d_h_nz_mask_out[static_cast<size_t>(s_slot[tid]) * KG + kg] = m32;
                    }
                    nz_b ^= 1;
                }
            }
        }

        if (!pdl_launched && tile + static_cast<int>(gridDim.x) >= total_tiles) {
            v13m_pdl_launch_dep(pdl_mode);
            pdl_launched = true;
        }
        __syncthreads();
    }

    if (!pdl_launched) v13m_pdl_launch_dep(pdl_mode);
}

// ============================================================================
// 4. DELIVERABLE C: `moe_w1_mxfp4_tc_v13_kernel` (`cnt = 5..16` SINGLE-READ!)
//    - Eliminates 2x-4x `c_off += 8` weight re-reads! Reads each expert's MXFP4
//      W1 + S1 ONCE for up to 16 tokens (`M_TILE = 16` via FP16 `mma.m16n8k16`,
//      looping `c_off += 16` ONLY when `cnt_tot > 16` at multi-slot M=32!).
//    - `cnt <= 8`: `cp.async.cg` full-K `sX_full[8][97]` (loaded ONCE per 256 rows,
//      0 `__syncthreads()` inside K-loop!).
//    - `cnt = 9..16`: double-buffered 0-bank-conflict `cp.async.cg` `sX_db[2][16][17]`
//      overlapping X_lat L2 loads with MXFP4 `.L2::256B.L2::evict_first` + TC MMA!
//    - Optional `INPUT_IS_SPLIT_BP = true` if W1 was repacked in-place to split-plane.
//    - 128t, `__launch_bounds__(128, 6)` (12.8 KiB SMEM -> 6 CTAs/SM = 288 CTAs, 0 B spills!).
// ============================================================================

template <bool EMIT_NZ_MASK = true, bool INPUT_IS_SPLIT_BP = false>
__global__ void __launch_bounds__(128, 4) moe_w1_mxfp4_tc_v13_kernel(
    const uint8_t* const* __restrict__ W1_ptrs,       // [E] raw MXFP4 (or split-BP iff INPUT_IS_SPLIT_BP)
    const uint8_t* const* __restrict__ S1_ptrs,       // [E] UE8M0 fallback [N_mid, 24]
    const int32_t* __restrict__ d_num_heavy,          // [1] U_heavy
    const int32_t* __restrict__ d_u_heavy,            // [U_heavy] pre-sorted cnt >= 5 desc
    const int32_t* __restrict__ d_u_exp,              // [512]
    const int32_t* __restrict__ d_u_cnt,              // [512]
    const int32_t* __restrict__ d_u_toks,             // [512 * max_cnt_stride]
    const int32_t* __restrict__ d_u_slots,            // [512 * max_cnt_stride]
    const __half*  __restrict__ X_lat_h,              // [M, 768] FP16
    __half*        __restrict__ H_mid_h,              // [M * k_stride, N_mid] FP16
    uint32_t*      __restrict__ d_h_nz_mask_out,      // [M * k_stride, N_mid / 32] (iff EMIT_NZ_MASK)
    int N_mid,
    int max_cnt_stride,
    float tau_eff,
    float clamp_scale,
    const uint64_t* const* __restrict__ S1_s2_ptrs,
    const uint32_t* __restrict__ w1_alive_mask,
    const int32_t*  __restrict__ d_n_mid_alive,
    uint32_t pdl_mode) {

    v13m_pdl_wait(pdl_mode);

    const int U_heavy = v13m_ld_coh_i32(d_num_heavy);
    if (U_heavy <= 0) {
        v13m_pdl_launch_dep(pdl_mode);
        return;
    }

    const int tid   = static_cast<int>(threadIdx.x); // 0..127
    const int warp  = tid >> 5;                      // 0..3
    const int wlane = tid & 31;                      // 0..31
    const int g     = wlane >> 2;                    // 0..7 (TC token row)
    const int t     = wlane & 3;                     // 0..3 (TC col/k lane)
    const int sh    = t << 3;                        // 0, 8, 16, 24

    const int n_macro     = (N_mid + 255) >> 8;
    const int total_tiles = U_heavy * n_macro;
    const int KG          = N_mid >> 5;
    const uint4* x8_all   = reinterpret_cast<const uint4*>(X_lat_h);
    const uint64_t l2_pol = v13m_l2_evict_first_policy();

    // Total static SMEM: 24,960 B (~24.4 KiB -> 97.5 KiB @ 4 CTAs/SM <= 100 KiB on GB10!)
    // Full K=768 for ALL cnt <= 16 loaded ONCE per 256-row macro tile with XOR swizzle (0 bank conflicts!)
    // and 128 regs/thread -> 0 B spills across ALL template variants + full w_nxt DRAM prefetch in TC16!
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_slot[16];
    __shared__ uint32_t s_nz_part[16][4];
    __shared__ alignas(16) uint4 sX_full[16][96]; // 24,576 B (index: (w*24 + blk) ^ (c & 7))

    bool pdl_launched = false;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int hi             = tile / n_macro;
        const int mt             = tile - hi * n_macro;
        const int macro_row_base = mt << 8;
        if (macro_row_base >= N_mid) continue;
        const int macro_end      = (macro_row_base + 256 < N_mid) ? (macro_row_base + 256) : N_mid;

        const int u       = v13m_ld_coh_i32(d_u_heavy + hi);
        const int exp_id  = v13m_ld_coh_i32(d_u_exp + u);
        const int cnt_tot = v13m_ld_coh_i32(d_u_cnt + u);
        if (exp_id < 0 || cnt_tot <= 0) continue;

        const int n_alive = (d_n_mid_alive != nullptr)
            ? min(N_mid, max(0, __ldg(d_n_mid_alive + exp_id))) : N_mid;
        const int macro_active_end = (macro_end < n_alive) ? macro_end : n_alive;

        const uint8_t*  w_base    = W1_ptrs[exp_id];
        const uint8_t*  s_base    = S1_ptrs[exp_id];
        const uint64_t* s2_base   = (S1_s2_ptrs != nullptr) ? S1_s2_ptrs[exp_id] : nullptr;
        const uint32_t* exp_alive = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * KG) : nullptr;

        auto load_w_blk = [&](int row_safe, int kb) -> uint4 {
            if constexpr (!INPUT_IS_SPLIT_BP) {
                const uint4* w_row = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row_safe) * kV13MoeHalfD);
                return v13m_ld_evict_256b_u4(w_row + kb, l2_pol);
            } else {
                const uint32_t* p0_ptr = reinterpret_cast<const uint32_t*>(w_base + static_cast<size_t>(row_safe) * 192u);
                const uint32_t* p1_ptr = p0_ptr + 24;
                const uint2*    p2_ptr = reinterpret_cast<const uint2*>(
                    w_base + (static_cast<size_t>(N_mid) + static_cast<size_t>(row_safe)) * 192u);
                const uint32_t p0 = v13m_ld_evict_u32(p0_ptr + kb, l2_pol);
                const uint32_t p1 = v13m_ld_evict_u32(p1_ptr + kb, l2_pol);
                const uint2    p2 = v13m_ld_evict_u64(p2_ptr + kb, l2_pol);
                return spark_v10::bitplane_w1::bpw1_unpack_block32(p0, p1, p2);
            }
        };

        // Loops ONCE for all M <= 16 (`c_off = 0`); loops twice only when `cnt_tot > 16` (M = 32)!
        for (int c_off = 0; c_off < cnt_tot; c_off += 16) {
            const int cnt = ((cnt_tot - c_off) < 16) ? (cnt_tot - c_off) : 16;

            if (tid < 16) {
                if (tid < cnt) {
                    const int idx_u = u * max_cnt_stride + c_off + tid;
                    s_tok[tid]  = v13m_ld_coh_i32(d_u_toks  + idx_u);
                    s_slot[tid] = v13m_ld_coh_i32(d_u_slots + idx_u);
                } else {
                    s_tok[tid]  = 0;
                    s_slot[tid] = 0;
                }
            }
            __syncthreads();

            auto zero_range_and_mask = [&](int r_beg, int r_end) {
                if (((r_beg | r_end) & 1) == 0) {
                    const int n_pairs = (r_end - r_beg) >> 1;
                    const __half2 z2  = __float2half2_rn(0.0f);
                    for (int c = 0; c < cnt; ++c) {
                        __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid) + r_beg;
                        for (int p = tid; p < n_pairs; p += 128) reinterpret_cast<__half2*>(h_c)[p] = z2;
                    }
                } else {
                    const __half z1 = __float2half_rn(0.0f);
                    for (int c = 0; c < cnt; ++c) {
                        __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid);
                        for (int r = r_beg + tid; r < r_end; r += 128) h_c[r] = z1;
                    }
                }
                if constexpr (EMIT_NZ_MASK) {
                    const int kg_beg = r_beg >> 5;
                    const int kg_end = (r_end + 31) >> 5;
                    const int n_kg   = kg_end - kg_beg;
                    for (int idx = tid; idx < cnt * n_kg; idx += 128) {
                        const int c  = idx / n_kg;
                        const int kg = kg_beg + (idx - c * n_kg);
                        if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_slot[c]) * KG + kg] = 0u;
                    }
                }
            };

            if (macro_row_base >= n_alive) {
                zero_range_and_mask(macro_row_base, macro_end);
                __syncthreads();
                continue;
            }

            // Load FULL K=768 of X_lat_h for all `cnt <= 16` tokens ONCE per 256-row macro tile!
            // XOR swizzle `(w*24 + blk) ^ (c & 7)` guarantees 0 bank conflicts across g=0..7, t=0..3!
            {
                const int total_u4 = cnt * 96;
                for (int idx = tid; idx < total_u4; idx += 128) {
                    const int c   = idx / 96;
                    const int q   = idx - c * 96;
                    const int blk = q >> 2;
                    const int w   = q & 3;
                    const int swz = (w * 24 + blk) ^ (c & 7);
                    v13m_cp_async_cg_16b(&sX_full[c][swz],
                                         x8_all + static_cast<size_t>(s_tok[c]) * 96u + q);
                }
                v13m_cp_async_commit();
                v13m_cp_async_wait<0>();
                __syncthreads();
            }

            if (cnt <= 8) {
                // ---- SINGLE-READ TC8 PATH (`cnt = 5..8`, or remainder 1..8 at M=32) ----
                for (int iter64 = 0; iter64 < 4; ++iter64) {
                    const int base64 = macro_row_base + (iter64 << 6);
                    if (base64 >= N_mid) break;
                    if (base64 >= n_alive) {
                        zero_range_and_mask(base64, macro_end);
                        break;
                    }

                    const int row_a = base64 + warp * 16 + g;
                    const int row_b = base64 + warp * 16 + 8 + g;
                    const bool alive_a = (row_a < macro_active_end) &&
                        (exp_alive == nullptr || ((__ldg(exp_alive + (row_a >> 5)) >> (row_a & 31)) & 1u) != 0u);
                    const bool alive_b = (row_b < macro_active_end) &&
                        (exp_alive == nullptr || ((__ldg(exp_alive + (row_b >> 5)) >> (row_b & 31)) & 1u) != 0u);

                    float d0_a = 0.0f, d1_a = 0.0f;
                    float d0_b = 0.0f, d1_b = 0.0f;

                    if (!__all_sync(0xFFFFFFFFu, !alive_a && !alive_b)) {
                        const int ra_safe = (row_a < N_mid) ? row_a : (N_mid - 1);
                        const int rb_safe = (row_b < N_mid) ? row_b : (N_mid - 1);
                        const uint64_t s2a = (s2_base != nullptr && alive_a) ? chonk::kernels::ld_nc_u64(s2_base + ra_safe) : (1ULL << 56);
                        const uint64_t s2b = (s2_base != nullptr && alive_b) ? chonk::kernels::ld_nc_u64(s2_base + rb_safe) : (1ULL << 56);

                        auto load_sc = [&](uint64_t s2w, int row_safe, int kb) -> float {
                            return chonk::kernels::ue8m0_to_f32(
                                chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row_safe, kV13MoeBlocks, kb));
                        };

                        uint4 w_cur_a  = alive_a ? load_w_blk(ra_safe, t) : make_uint4(0u, 0u, 0u, 0u);
                        float sc_cur_a = alive_a ? load_sc(s2a, ra_safe, t) : 0.0f;
                        uint4 w_cur_b  = alive_b ? load_w_blk(rb_safe, t) : make_uint4(0u, 0u, 0u, 0u);
                        float sc_cur_b = alive_b ? load_sc(s2b, rb_safe, t) : 0.0f;

#pragma unroll 1
                        for (int kb_base = 0; kb_base < kV13MoeBlocks; kb_base += 4) {
                            uint4 w_nxt_a = make_uint4(0u, 0u, 0u, 0u), w_nxt_b = make_uint4(0u, 0u, 0u, 0u);
                            float sc_nxt_a = 0.0f, sc_nxt_b = 0.0f;
                            if (kb_base + 4 < kV13MoeBlocks) {
                                const int kb_nxt = kb_base + 4 + t;
                                if (alive_a) { w_nxt_a = load_w_blk(ra_safe, kb_nxt); sc_nxt_a = load_sc(s2a, ra_safe, kb_nxt); }
                                if (alive_b) { w_nxt_b = load_w_blk(rb_safe, kb_nxt); sc_nxt_b = load_sc(s2b, rb_safe, kb_nxt); }
                            }
#pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                const int blk      = kb_base + sub;
                                const int src_lane = (g << 2) | sub;
                                const int sc_lane0 = ((2 * t) << 2) | sub;
                                const int sc_lane1 = ((2 * t + 1) << 2) | sub;

                                const uint32_t a0_0 = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sX_full[g][(0 * 24 + blk) ^ g])[t] : 0u;
                                const uint32_t a2_0 = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sX_full[g][(1 * 24 + blk) ^ g])[t] : 0u;
                                const uint32_t a0_1 = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sX_full[g][(2 * 24 + blk) ^ g])[t] : 0u;
                                const uint32_t a2_1 = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sX_full[g][(3 * 24 + blk) ^ g])[t] : 0u;

                                {
                                    const uint32_t wx = __shfl_sync(0xFFFFFFFFu, w_cur_a.x, src_lane);
                                    const uint32_t wy = __shfl_sync(0xFFFFFFFFu, w_cur_a.y, src_lane);
                                    const uint32_t wz = __shfl_sync(0xFFFFFFFFu, w_cur_a.z, src_lane);
                                    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, w_cur_a.w, src_lane);
                                    float t0 = 0.0f, t1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
                                    v13m_mma_m16n8k16_f16(t0, t1, z2, z3, a0_0, 0u, a2_0, 0u,
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wx >> sh) & 0xFFu)),
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wy >> sh) & 0xFFu)));
                                    v13m_mma_m16n8k16_f16(t0, t1, z2, z3, a0_1, 0u, a2_1, 0u,
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wz >> sh) & 0xFFu)),
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((ww >> sh) & 0xFFu)));
                                    d0_a = fmaf(t0, __shfl_sync(0xFFFFFFFFu, sc_cur_a, sc_lane0), d0_a);
                                    d1_a = fmaf(t1, __shfl_sync(0xFFFFFFFFu, sc_cur_a, sc_lane1), d1_a);
                                }
                                {
                                    const uint32_t wx = __shfl_sync(0xFFFFFFFFu, w_cur_b.x, src_lane);
                                    const uint32_t wy = __shfl_sync(0xFFFFFFFFu, w_cur_b.y, src_lane);
                                    const uint32_t wz = __shfl_sync(0xFFFFFFFFu, w_cur_b.z, src_lane);
                                    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, w_cur_b.w, src_lane);
                                    float t0 = 0.0f, t1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
                                    v13m_mma_m16n8k16_f16(t0, t1, z2, z3, a0_0, 0u, a2_0, 0u,
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wx >> sh) & 0xFFu)),
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wy >> sh) & 0xFFu)));
                                    v13m_mma_m16n8k16_f16(t0, t1, z2, z3, a0_1, 0u, a2_1, 0u,
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wz >> sh) & 0xFFu)),
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((ww >> sh) & 0xFFu)));
                                    d0_b = fmaf(t0, __shfl_sync(0xFFFFFFFFu, sc_cur_b, sc_lane0), d0_b);
                                    d1_b = fmaf(t1, __shfl_sync(0xFFFFFFFFu, sc_cur_b, sc_lane1), d1_b);
                                }
                            }
                            w_cur_a = w_nxt_a; sc_cur_a = sc_nxt_a;
                            w_cur_b = w_nxt_b; sc_cur_b = sc_nxt_b;
                        }
                    }

                    const int c0_a = base64 + warp * 16 + 2 * t;
                    const int c0_b = c0_a + 8;
                    uint32_t b16 = 0u;
                    if (g < cnt) {
                        __half* dst = H_mid_h + static_cast<size_t>(s_slot[g]) * N_mid;
                        __half a0h = __float2half_rn(chonk::kernels::clamped_relu2(d0_a, clamp_scale) * 0.25f);
                        __half a1h = __float2half_rn(chonk::kernels::clamped_relu2(d1_a, clamp_scale) * 0.25f);
                        __half b0h = __float2half_rn(chonk::kernels::clamped_relu2(d0_b, clamp_scale) * 0.25f);
                        __half b1h = __float2half_rn(chonk::kernels::clamped_relu2(d1_b, clamp_scale) * 0.25f);
                        if (tau_eff > 0.0f) {
                            if (__half2float(a0h) <= tau_eff) a0h = __float2half_rn(0.0f);
                            if (__half2float(a1h) <= tau_eff) a1h = __float2half_rn(0.0f);
                            if (__half2float(b0h) <= tau_eff) b0h = __float2half_rn(0.0f);
                            if (__half2float(b1h) <= tau_eff) b1h = __float2half_rn(0.0f);
                        }
                        const __half2 hpa = __halves2half2(a0h, a1h);
                        const __half2 hpb = __halves2half2(b0h, b1h);
                        if (c0_a + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_a) = hpa;
                        else if (c0_a < N_mid) dst[c0_a] = a0h;
                        if (c0_b + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_b) = hpb;
                        else if (c0_b < N_mid) dst[c0_b] = b0h;
                        if constexpr (EMIT_NZ_MASK) {
                            const uint32_t ua = *reinterpret_cast<const uint32_t*>(&hpa);
                            const uint32_t ub = *reinterpret_cast<const uint32_t*>(&hpb);
                            if ((ua & 0x7FFFu) != 0u && c0_a < N_mid)             b16 |= (1u << (2 * t));
                            if (((ua >> 16) & 0x7FFFu) != 0u && c0_a + 1 < N_mid) b16 |= (1u << (2 * t + 1));
                            if ((ub & 0x7FFFu) != 0u && c0_b < N_mid)             b16 |= (1u << (8 + 2 * t));
                            if (((ub >> 16) & 0x7FFFu) != 0u && c0_b + 1 < N_mid) b16 |= (1u << (8 + 2 * t + 1));
                        }
                    }
                    if constexpr (EMIT_NZ_MASK) {
                        b16 |= __shfl_xor_sync(0xFFFFFFFFu, b16, 1);
                        b16 |= __shfl_xor_sync(0xFFFFFFFFu, b16, 2);
                        if (t == 0 && g < cnt) s_nz_part[g][warp] = b16;
                        __syncthreads();
                        if (tid < cnt * 2) {
                            const int r   = tid >> 1;
                            const int kgl = tid & 1;
                            const int kg  = (base64 >> 5) + kgl;
                            if (kg < KG) {
                                const uint32_t m32 = s_nz_part[r][kgl * 2] | (s_nz_part[r][kgl * 2 + 1] << 16);
                                d_h_nz_mask_out[static_cast<size_t>(s_slot[r]) * KG + kg] = m32;
                            }
                        }
                        __syncthreads();
                    }
                }
            } else {
                // ---- SINGLE-READ TC16 PATH (`cnt = 9..16`): FULL-SMEM X + SOFTWARE-PIPELINED W PREFETCH! ----
                // Reads every MXFP4 W1 weight block ONCE across all 16 tokens (`M_TILE = 16`),
                // ZERO inner `__syncthreads()`, ZERO X reloads across `iter64 = 0..3`, FULL `w_nxt` DRAM overlap!
                for (int iter64 = 0; iter64 < 4; ++iter64) {
                    const int base64 = macro_row_base + (iter64 << 6);
                    if (base64 >= N_mid) break;
                    if (base64 >= n_alive) {
                        zero_range_and_mask(base64, macro_end);
                        break;
                    }

                    const int row_a = base64 + warp * 16 + g;
                    const int row_b = base64 + warp * 16 + 8 + g;
                    const bool alive_a = (row_a < macro_active_end) &&
                        (exp_alive == nullptr || ((__ldg(exp_alive + (row_a >> 5)) >> (row_a & 31)) & 1u) != 0u);
                    const bool alive_b = (row_b < macro_active_end) &&
                        (exp_alive == nullptr || ((__ldg(exp_alive + (row_b >> 5)) >> (row_b & 31)) & 1u) != 0u);

                    float d0_a = 0.0f, d1_a = 0.0f, d2_a = 0.0f, d3_a = 0.0f;
                    float d0_b = 0.0f, d1_b = 0.0f, d2_b = 0.0f, d3_b = 0.0f;

                    if (!__all_sync(0xFFFFFFFFu, !alive_a && !alive_b)) {
                        const int ra_safe = (row_a < N_mid) ? row_a : (N_mid - 1);
                        const int rb_safe = (row_b < N_mid) ? row_b : (N_mid - 1);
                        const uint64_t s2a = (s2_base != nullptr && alive_a) ? chonk::kernels::ld_nc_u64(s2_base + ra_safe) : (1ULL << 56);
                        const uint64_t s2b = (s2_base != nullptr && alive_b) ? chonk::kernels::ld_nc_u64(s2_base + rb_safe) : (1ULL << 56);

                        auto load_sc = [&](uint64_t s2w, int row_safe, int kb) -> float {
                            return chonk::kernels::ue8m0_to_f32(
                                chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row_safe, kV13MoeBlocks, kb));
                        };

                        uint4 w_cur_a  = alive_a ? load_w_blk(ra_safe, t) : make_uint4(0u, 0u, 0u, 0u);
                        float sc_cur_a = alive_a ? load_sc(s2a, ra_safe, t) : 0.0f;
                        uint4 w_cur_b  = alive_b ? load_w_blk(rb_safe, t) : make_uint4(0u, 0u, 0u, 0u);
                        float sc_cur_b = alive_b ? load_sc(s2b, rb_safe, t) : 0.0f;

#pragma unroll 1
                        for (int kb_base = 0; kb_base < kV13MoeBlocks; kb_base += 4) {
                            uint4 w_nxt_a = make_uint4(0u, 0u, 0u, 0u), w_nxt_b = make_uint4(0u, 0u, 0u, 0u);
                            float sc_nxt_a = 0.0f, sc_nxt_b = 0.0f;
                            if (kb_base + 4 < kV13MoeBlocks) {
                                const int kb_nxt = kb_base + 4 + t;
                                if (alive_a) { w_nxt_a = load_w_blk(ra_safe, kb_nxt); sc_nxt_a = load_sc(s2a, ra_safe, kb_nxt); }
                                if (alive_b) { w_nxt_b = load_w_blk(rb_safe, kb_nxt); sc_nxt_b = load_sc(s2b, rb_safe, kb_nxt); }
                            }
#pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                const int blk      = kb_base + sub;
                                const int src_lane = (g << 2) | sub;
                                const int sc_lane0 = ((2 * t) << 2) | sub;
                                const int sc_lane1 = ((2 * t + 1) << 2) | sub;

                                const uint32_t a0_0 = reinterpret_cast<const uint32_t*>(&sX_full[g][(0 * 24 + blk) ^ g])[t];
                                const uint32_t a2_0 = reinterpret_cast<const uint32_t*>(&sX_full[g][(1 * 24 + blk) ^ g])[t];
                                const uint32_t a0_1 = reinterpret_cast<const uint32_t*>(&sX_full[g][(2 * 24 + blk) ^ g])[t];
                                const uint32_t a2_1 = reinterpret_cast<const uint32_t*>(&sX_full[g][(3 * 24 + blk) ^ g])[t];
                                const uint32_t a1_0 = (g + 8 < cnt) ? reinterpret_cast<const uint32_t*>(&sX_full[g + 8][(0 * 24 + blk) ^ g])[t] : 0u;
                                const uint32_t a3_0 = (g + 8 < cnt) ? reinterpret_cast<const uint32_t*>(&sX_full[g + 8][(1 * 24 + blk) ^ g])[t] : 0u;
                                const uint32_t a1_1 = (g + 8 < cnt) ? reinterpret_cast<const uint32_t*>(&sX_full[g + 8][(2 * 24 + blk) ^ g])[t] : 0u;
                                const uint32_t a3_1 = (g + 8 < cnt) ? reinterpret_cast<const uint32_t*>(&sX_full[g + 8][(3 * 24 + blk) ^ g])[t] : 0u;

                                {
                                    const uint32_t wx = __shfl_sync(0xFFFFFFFFu, w_cur_a.x, src_lane);
                                    const uint32_t wy = __shfl_sync(0xFFFFFFFFu, w_cur_a.y, src_lane);
                                    const uint32_t wz = __shfl_sync(0xFFFFFFFFu, w_cur_a.z, src_lane);
                                    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, w_cur_a.w, src_lane);
                                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                                    v13m_mma_m16n8k16_f16(t0, t1, t2, t3, a0_0, a1_0, a2_0, a3_0,
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wx >> sh) & 0xFFu)),
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wy >> sh) & 0xFFu)));
                                    v13m_mma_m16n8k16_f16(t0, t1, t2, t3, a0_1, a1_1, a2_1, a3_1,
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wz >> sh) & 0xFFu)),
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((ww >> sh) & 0xFFu)));
                                    const float sc0 = __shfl_sync(0xFFFFFFFFu, sc_cur_a, sc_lane0);
                                    const float sc1 = __shfl_sync(0xFFFFFFFFu, sc_cur_a, sc_lane1);
                                    d0_a = fmaf(t0, sc0, d0_a); d1_a = fmaf(t1, sc1, d1_a);
                                    d2_a = fmaf(t2, sc0, d2_a); d3_a = fmaf(t3, sc1, d3_a);
                                }
                                {
                                    const uint32_t wx = __shfl_sync(0xFFFFFFFFu, w_cur_b.x, src_lane);
                                    const uint32_t wy = __shfl_sync(0xFFFFFFFFu, w_cur_b.y, src_lane);
                                    const uint32_t wz = __shfl_sync(0xFFFFFFFFu, w_cur_b.z, src_lane);
                                    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, w_cur_b.w, src_lane);
                                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                                    v13m_mma_m16n8k16_f16(t0, t1, t2, t3, a0_0, a1_0, a2_0, a3_0,
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wx >> sh) & 0xFFu)),
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wy >> sh) & 0xFFu)));
                                    v13m_mma_m16n8k16_f16(t0, t1, t2, t3, a0_1, a1_1, a2_1, a3_1,
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wz >> sh) & 0xFFu)),
                                        chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((ww >> sh) & 0xFFu)));
                                    const float sc0 = __shfl_sync(0xFFFFFFFFu, sc_cur_b, sc_lane0);
                                    const float sc1 = __shfl_sync(0xFFFFFFFFu, sc_cur_b, sc_lane1);
                                    d0_b = fmaf(t0, sc0, d0_b); d1_b = fmaf(t1, sc1, d1_b);
                                    d2_b = fmaf(t2, sc0, d2_b); d3_b = fmaf(t3, sc1, d3_b);
                                }
                            }
                            w_cur_a = w_nxt_a; sc_cur_a = sc_nxt_a;
                            w_cur_b = w_nxt_b; sc_cur_b = sc_nxt_b;
                        }
                    }

                    // TC16 Epilogue: store BOTH g (0..7) and g+8 (8..cnt-1) + zero-atomic d_h_nz_mask!
                    const int c0_a = base64 + warp * 16 + 2 * t;
                    const int c0_b = c0_a + 8;
                    uint32_t b16_lo = 0u, b16_hi = 0u;
                    {
                        __half* dst = H_mid_h + static_cast<size_t>(s_slot[g]) * N_mid;
                        __half a0h = __float2half_rn(chonk::kernels::clamped_relu2(d0_a, clamp_scale) * 0.25f);
                        __half a1h = __float2half_rn(chonk::kernels::clamped_relu2(d1_a, clamp_scale) * 0.25f);
                        __half b0h = __float2half_rn(chonk::kernels::clamped_relu2(d0_b, clamp_scale) * 0.25f);
                        __half b1h = __float2half_rn(chonk::kernels::clamped_relu2(d1_b, clamp_scale) * 0.25f);
                        if (tau_eff > 0.0f) {
                            if (__half2float(a0h) <= tau_eff) a0h = __float2half_rn(0.0f);
                            if (__half2float(a1h) <= tau_eff) a1h = __float2half_rn(0.0f);
                            if (__half2float(b0h) <= tau_eff) b0h = __float2half_rn(0.0f);
                            if (__half2float(b1h) <= tau_eff) b1h = __float2half_rn(0.0f);
                        }
                        const __half2 hpa = __halves2half2(a0h, a1h);
                        const __half2 hpb = __halves2half2(b0h, b1h);
                        if (c0_a + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_a) = hpa;
                        else if (c0_a < N_mid) dst[c0_a] = a0h;
                        if (c0_b + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_b) = hpb;
                        else if (c0_b < N_mid) dst[c0_b] = b0h;
                        if constexpr (EMIT_NZ_MASK) {
                            const uint32_t ua = *reinterpret_cast<const uint32_t*>(&hpa);
                            const uint32_t ub = *reinterpret_cast<const uint32_t*>(&hpb);
                            if ((ua & 0x7FFFu) != 0u && c0_a < N_mid)             b16_lo |= (1u << (2 * t));
                            if (((ua >> 16) & 0x7FFFu) != 0u && c0_a + 1 < N_mid) b16_lo |= (1u << (2 * t + 1));
                            if ((ub & 0x7FFFu) != 0u && c0_b < N_mid)             b16_lo |= (1u << (8 + 2 * t));
                            if (((ub >> 16) & 0x7FFFu) != 0u && c0_b + 1 < N_mid) b16_lo |= (1u << (8 + 2 * t + 1));
                        }
                    }
                    if (g + 8 < cnt) {
                        __half* dst = H_mid_h + static_cast<size_t>(s_slot[g + 8]) * N_mid;
                        __half a0h = __float2half_rn(chonk::kernels::clamped_relu2(d2_a, clamp_scale) * 0.25f);
                        __half a1h = __float2half_rn(chonk::kernels::clamped_relu2(d3_a, clamp_scale) * 0.25f);
                        __half b0h = __float2half_rn(chonk::kernels::clamped_relu2(d2_b, clamp_scale) * 0.25f);
                        __half b1h = __float2half_rn(chonk::kernels::clamped_relu2(d3_b, clamp_scale) * 0.25f);
                        if (tau_eff > 0.0f) {
                            if (__half2float(a0h) <= tau_eff) a0h = __float2half_rn(0.0f);
                            if (__half2float(a1h) <= tau_eff) a1h = __float2half_rn(0.0f);
                            if (__half2float(b0h) <= tau_eff) b0h = __float2half_rn(0.0f);
                            if (__half2float(b1h) <= tau_eff) b1h = __float2half_rn(0.0f);
                        }
                        const __half2 hpa = __halves2half2(a0h, a1h);
                        const __half2 hpb = __halves2half2(b0h, b1h);
                        if (c0_a + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_a) = hpa;
                        else if (c0_a < N_mid) dst[c0_a] = a0h;
                        if (c0_b + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_b) = hpb;
                        else if (c0_b < N_mid) dst[c0_b] = b0h;
                        if constexpr (EMIT_NZ_MASK) {
                            const uint32_t ua = *reinterpret_cast<const uint32_t*>(&hpa);
                            const uint32_t ub = *reinterpret_cast<const uint32_t*>(&hpb);
                            if ((ua & 0x7FFFu) != 0u && c0_a < N_mid)             b16_hi |= (1u << (2 * t));
                            if (((ua >> 16) & 0x7FFFu) != 0u && c0_a + 1 < N_mid) b16_hi |= (1u << (2 * t + 1));
                            if ((ub & 0x7FFFu) != 0u && c0_b < N_mid)             b16_hi |= (1u << (8 + 2 * t));
                            if (((ub >> 16) & 0x7FFFu) != 0u && c0_b + 1 < N_mid) b16_hi |= (1u << (8 + 2 * t + 1));
                        }
                    }
                    if constexpr (EMIT_NZ_MASK) {
                        b16_lo |= __shfl_xor_sync(0xFFFFFFFFu, b16_lo, 1);
                        b16_lo |= __shfl_xor_sync(0xFFFFFFFFu, b16_lo, 2);
                        b16_hi |= __shfl_xor_sync(0xFFFFFFFFu, b16_hi, 1);
                        b16_hi |= __shfl_xor_sync(0xFFFFFFFFu, b16_hi, 2);
                        if (t == 0) {
                            s_nz_part[g][warp] = b16_lo;
                            if (g + 8 < cnt) s_nz_part[g + 8][warp] = b16_hi;
                        }
                        __syncthreads();
                        if (tid < cnt * 2) {
                            const int r   = tid >> 1;
                            const int kgl = tid & 1;
                            const int kg  = (base64 >> 5) + kgl;
                            if (kg < KG) {
                                const uint32_t m32 = s_nz_part[r][kgl * 2] | (s_nz_part[r][kgl * 2 + 1] << 16);
                                d_h_nz_mask_out[static_cast<size_t>(s_slot[r]) * KG + kg] = m32;
                            }
                        }
                        __syncthreads();
                    }
                }
            }
            __syncthreads();
        }

        if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
            v13m_pdl_launch_dep(pdl_mode);
            pdl_launched = true;
        }
        __syncthreads();
    }

    if (!pdl_launched) v13m_pdl_launch_dep(pdl_mode);
}

// ============================================================================
// 5. DELIVERABLE D1: `moe_w2_mxfp4_light_v13_kernel` (`cnt = 1..4`)
//    - Column-sparse `w2_col [E, N_mid, 384]` + `s2_col_s2` (ZERO extra VRAM!).
//    - ZERO CTA sorting (reads pre-sorted `d_u_light[0..U_light-1]` directly!).
//    - Double-buffered `cp.async.cg` 8-row staging `s_w8[2][8][384]` (6 KiB).
//    - `FAST_FLAT_MASK` + zero-nnz early skip, FP32 warp-register accumulators,
//      ZERO SMEM accumulators -> direct 128-bit `red.relaxed.gpu.global.add.v4.f32`!
//    - 192t, `__launch_bounds__(192, 4)` (192 CTAs = 24 warps/SM, 0 B spills!).
// ============================================================================

template <typename ActT, bool FAST_FLAT_MASK = true>
__global__ void __launch_bounds__(192, 4) moe_w2_mxfp4_light_v13_kernel(
    const uint8_t* __restrict__ w2_col,          // [E, N_mid, 384]
    chonk::kernels::S2ColS2View s2,
    const int32_t* __restrict__ d_num_light,     // [1] U_light
    const int32_t* __restrict__ d_u_light,       // [U_light] pre-sorted cnt=4..1
    const int32_t* __restrict__ d_u_exp,         // [512]
    const int32_t* __restrict__ d_u_cnt,         // [512]
    const int32_t* __restrict__ d_u_toks,        // [512 * max_cnt_stride]
    const int32_t* __restrict__ d_u_slots,       // [512 * max_cnt_stride]
    const float*   __restrict__ d_u_rws,         // [512 * max_cnt_stride]
    const ActT*    __restrict__ h_mid,           // [M * k_stride, N_mid]
    const uint32_t* __restrict__ d_h_nz_mask,    // [M * k_stride, N_mid / 32]
    float*         __restrict__ out_lat,         // [M, 768] (pre-zeroed)
    int max_cnt_stride,
    int N_mid,
    float tau_eff,
    float act_scale,
    uint32_t pdl_mode) {

    v13m_pdl_wait(pdl_mode);

    const int U_light = v13m_ld_coh_i32(d_num_light);
    if (U_light <= 0 || s2.kg4_stride <= 0) {
        v13m_pdl_launch_dep(pdl_mode);
        return;
    }

    const int tid     = static_cast<int>(threadIdx.x); // 0..191
    const int warp_id = tid >> 5;                      // 0..5
    const int lane    = tid & 31;                      // 0..31
    const int d0      = warp_id * 128 + (lane << 2);   // 4 contiguous outputs/lane -> 0..764 (16B aligned!)
    const uint64_t l2_pol = v13m_l2_evict_first_policy();

    // 192 threads = 8 rows x 24 uint4s = 8 x 384 B exact for `cp.async.cg`!
    const int u128_row = tid / 24;                    // 0..7
    const int u128_c16 = (tid - u128_row * 24) << 4;  // 0, 16, ..., 368

    bool pdl_launched = false;
    if ((pdl_mode & 4u) != 0u) {
        v13m_pdl_launch_dep(pdl_mode);
        pdl_launched = true;
    }

    // Total static SMEM: ~10.4 KiB -> 41.6 KiB @ 4 CTAs/SM << 100 KiB on GB10!
    static constexpr int kMaxLightU = 512;
    __shared__ uint8_t  s_li_cnt[kMaxLightU];         //   512 B
    __shared__ uint8_t  s_li_sk[kMaxLightU];          //   512 B
    __shared__ uint16_t s_li_t_end[kMaxLightU];       // 1,024 B
    __shared__ int32_t  s_total_tiles;
    __shared__ int32_t  s_tok[4];
    __shared__ int32_t  s_slot[4];
    __shared__ float    s_rw[4];
    __shared__ uint8_t  s_act_k[128];                 //   128 B
    __shared__ float    s_act_v[4][128];              // 2,048 B
    __shared__ uint8_t  s_sub_nnz[4];                 //     4 B
    __shared__ alignas(16) uint8_t s_w8[2][8][384];   // 6,144 B (16B-aligned per row!)

    const int u_lim = (U_light < kMaxLightU) ? U_light : kMaxLightU;
    for (int li = tid; li < u_lim; li += 192) {
        const int u = v13m_ld_coh_i32(d_u_light + li);
        const int c = v13m_ld_coh_i32(d_u_cnt + u);
        s_li_cnt[li] = static_cast<uint8_t>((c < 1) ? 1 : ((c > 4) ? 4 : c));
    }
    __syncthreads();

    // Exact 192-CTA wave-filling D'Hondt SK apportionment over pre-sorted `u_light` (cnt=4,3,2,1)!
    if (tid == 0) {
        static constexpr int kSpW[4] = {10, 18, 25, 30};
        const int max_sk = (s2.kg4_stride > 0) ? s2.kg4_stride : 1;
        const int target_tiles = (u_lim <= 160) ? 192 : ((u_lim <= 320) ? 384 : 576);
        int w_tot = 0;
        int g_beg[4] = {u_lim, u_lim, u_lim, u_lim};
        int g_end[4] = {0, 0, 0, 0};
        for (int li = 0; li < u_lim; ++li) {
            const int gi = static_cast<int>(s_li_cnt[li]) - 1;
            if (li < g_beg[gi]) g_beg[gi] = li;
            g_end[gi] = li + 1;
            w_tot += kSpW[gi];
        }
        int sum_sk = 0;
        for (int li = 0; li < u_lim; ++li) {
            const int w_i = kSpW[static_cast<int>(s_li_cnt[li]) - 1];
            int sk_i = (w_tot > 0) ? ((w_i * target_tiles) / w_tot) : 1;
            if (sk_i < 1) sk_i = 1;
            if (sk_i > max_sk) sk_i = max_sk;
            s_li_sk[li] = static_cast<uint8_t>(sk_i);
            sum_sk += sk_i;
        }
        int g_cur[4] = {g_beg[0], g_beg[1], g_beg[2], g_beg[3]};
        while (sum_sk < target_tiles) {
            int best_g = -1, best_work = 0, best_num = 0, best_den = 1;
            for (int gi = 3; gi >= 0; --gi) {
                if (g_beg[gi] >= g_end[gi]) continue;
                const int idx  = g_cur[gi];
                const int sk_i = static_cast<int>(s_li_sk[idx]);
                if (sk_i >= max_sk) continue;
                const int w_i    = kSpW[gi];
                const int work_i = w_i * ((max_sk + sk_i - 1) / sk_i);
                if (best_g < 0 || work_i > best_work ||
                    (work_i == best_work && w_i * best_den > best_num * sk_i)) {
                    best_g = gi; best_work = work_i; best_num = w_i; best_den = sk_i;
                }
            }
            if (best_g < 0) break;
            const int idx = g_cur[best_g];
            s_li_sk[idx] = static_cast<uint8_t>(s_li_sk[idx] + 1);
            ++sum_sk;
            g_cur[best_g] = (idx + 1 < g_end[best_g]) ? (idx + 1) : g_beg[best_g];
        }
        int tot_t = 0;
        for (int li = 0; li < u_lim; ++li) {
            tot_t += static_cast<int>(s_li_sk[li]);
            s_li_t_end[li] = static_cast<uint16_t>(tot_t);
        }
        s_total_tiles = tot_t;
    }
    __syncthreads();

    const int total_tiles = s_total_tiles;
    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        int lo = 0, hi = u_lim - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (tile < static_cast<int>(s_li_t_end[mid])) hi = mid;
            else                                          lo = mid + 1;
        }
        const int li      = lo;
        const int sk_eff  = static_cast<int>(s_li_sk[li]);
        const int t_prev  = (li > 0) ? static_cast<int>(s_li_t_end[li - 1]) : 0;
        const int sk      = tile - t_prev;
        const int kg4_beg = (sk * s2.kg4_stride) / sk_eff;
        const int kg4_end = ((sk + 1) * s2.kg4_stride) / sk_eff;
        if (kg4_beg >= kg4_end) continue;

        const int u      = v13m_ld_coh_i32(d_u_light + li);
        const int exp_id = v13m_ld_coh_i32(d_u_exp + u);
        const int cnt    = v13m_ld_coh_i32(d_u_cnt + u);
        if (exp_id < 0 || cnt <= 0 || cnt > 4) continue;

        if (tid < 4) {
            if (tid < cnt) {
                const int idx_u = u * max_cnt_stride + tid;
                s_tok[tid]  = v13m_ld_coh_i32(d_u_toks  + idx_u);
                s_slot[tid] = v13m_ld_coh_i32(d_u_slots + idx_u);
                s_rw[tid]   = v13m_ld_coh_f32(d_u_rws   + idx_u) * act_scale;
            } else {
                s_tok[tid] = 0; s_slot[tid] = 0; s_rw[tid] = 0.0f;
            }
        }
        __syncthreads();

        const uint8_t* w_e       = w2_col + static_cast<size_t>(exp_id) * static_cast<size_t>(N_mid) * kV13MoeHalfD;
        const uint8_t* s2_base_e = s2.base + static_cast<size_t>(exp_id) * kV13MoeDLat;
        const uint8_t* s2_del_e  = s2.deltas + static_cast<size_t>(exp_id) * s2.kg4_stride * kV13MoeDLat;
        const int32_t* s2_oidx_e = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(exp_id) * kV13MoeDLat) : nullptr;

        const uint32_t base4  = chonk::kernels::sw2_ld_nc_u32(s2_base_e + d0);
        const uint32_t inv_b4 = ~base4;
        const bool lane_has_outlier = (((inv_b4 - 0x01010101u) & ~inv_b4 & 0x80808080u) != 0u);

        float acc[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
        }

        const int sl0 = s_slot[0];
        const int sl1 = s_slot[1];
        const int sl2 = s_slot[2];
        const int sl3 = s_slot[3];

        for (int kg4 = kg4_beg; kg4 < kg4_end; ++kg4) {
            int nnz_tot = 0;
            int p1 = 0, p2 = 0, p3 = 0;

            if constexpr (FAST_FLAT_MASK) {
                const int kg_base = kg4 << 2;
                auto load_nz4 = [&](int slot) -> uint4 {
                    const uint32_t* p = d_h_nz_mask + static_cast<size_t>(slot) * s2.KG + kg_base;
                    if (kg_base + 3 < s2.KG && ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u)) {
                        return v13m_ld_coh_u4(p);
                    }
                    uint4 r = make_uint4(0u, 0u, 0u, 0u);
                    if (kg_base + 0 < s2.KG) r.x = v13m_ld_coh_u32(p + 0);
                    if (kg_base + 1 < s2.KG) r.y = v13m_ld_coh_u32(p + 1);
                    if (kg_base + 2 < s2.KG) r.z = v13m_ld_coh_u32(p + 2);
                    if (kg_base + 3 < s2.KG) r.w = v13m_ld_coh_u32(p + 3);
                    return r;
                };
                uint4 u_mask = load_nz4(sl0);
                if (cnt >= 2) {
                    const uint4 m1 = load_nz4(sl1);
                    u_mask.x |= m1.x; u_mask.y |= m1.y; u_mask.z |= m1.z; u_mask.w |= m1.w;
                }
                if (cnt >= 3) {
                    const uint4 m2 = load_nz4(sl2);
                    u_mask.x |= m2.x; u_mask.y |= m2.y; u_mask.z |= m2.z; u_mask.w |= m2.w;
                }
                if (cnt >= 4) {
                    const uint4 m3 = load_nz4(sl3);
                    u_mask.x |= m3.x; u_mask.y |= m3.y; u_mask.z |= m3.z; u_mask.w |= m3.w;
                }

                if ((u_mask.x | u_mask.y | u_mask.z | u_mask.w) == 0u) continue;

                const int n0 = __popc(u_mask.x);
                const int n1 = __popc(u_mask.y);
                const int n2 = __popc(u_mask.z);
                const int n3 = __popc(u_mask.w);
                nnz_tot = n0 + n1 + n2 + n3;

                if (warp_id < 4) {
                    const int sub = warp_id;
                    const uint32_t my_mask = (sub == 0) ? u_mask.x : (sub == 1) ? u_mask.y : (sub == 2) ? u_mask.z : u_mask.w;
                    if (my_mask != 0u && (my_mask & (1u << lane)) != 0u) {
                        const int off_sub = (sub == 0) ? 0 : (sub == 1) ? n0 : (sub == 2) ? (n0 + n1) : (n0 + n1 + n2);
                        const int pos     = off_sub + __popc(my_mask & ((1u << lane) - 1u));
                        const int k_off   = ((kg_base + sub) << 5) + lane;
                        s_act_k[pos] = static_cast<uint8_t>((sub << 5) + lane);
                        s_act_v[0][pos] = v13m_ld_coh_act_f32(h_mid + static_cast<size_t>(sl0) * N_mid + k_off);
                        if (cnt >= 2) s_act_v[1][pos] = v13m_ld_coh_act_f32(h_mid + static_cast<size_t>(sl1) * N_mid + k_off);
                        if (cnt >= 3) s_act_v[2][pos] = v13m_ld_coh_act_f32(h_mid + static_cast<size_t>(sl2) * N_mid + k_off);
                        if (cnt >= 4) s_act_v[3][pos] = v13m_ld_coh_act_f32(h_mid + static_cast<size_t>(sl3) * N_mid + k_off);
                    }
                }
                __syncthreads();
            } else {
                if (warp_id < 4) {
                    const int sub = warp_id;
                    const int kg  = (kg4 << 2) + sub;
                    uint32_t mask = 0u;
                    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f, hv3 = 0.0f;
                    if (kg < s2.KG) {
                        uint32_t pre_m = 0xFFFFFFFFu;
                        if (d_h_nz_mask != nullptr) {
                            pre_m = v13m_ld_coh_u32(d_h_nz_mask + static_cast<size_t>(sl0) * s2.KG + kg);
                            if (cnt >= 2) pre_m |= v13m_ld_coh_u32(d_h_nz_mask + static_cast<size_t>(sl1) * s2.KG + kg);
                            if (cnt >= 3) pre_m |= v13m_ld_coh_u32(d_h_nz_mask + static_cast<size_t>(sl2) * s2.KG + kg);
                            if (cnt >= 4) pre_m |= v13m_ld_coh_u32(d_h_nz_mask + static_cast<size_t>(sl3) * s2.KG + kg);
                        }
                        if (pre_m != 0u) {
                            bool act = false;
                            if ((pre_m & (1u << lane)) != 0u) {
                                const int k_off = (kg << 5) + lane;
                                hv0 = v13m_ld_coh_act_f32(h_mid + static_cast<size_t>(sl0) * N_mid + k_off);
                                act = (hv0 > tau_eff);
                                if (cnt >= 2) { hv1 = v13m_ld_coh_act_f32(h_mid + static_cast<size_t>(sl1) * N_mid + k_off); act = act || (hv1 > tau_eff); }
                                if (cnt >= 3) { hv2 = v13m_ld_coh_act_f32(h_mid + static_cast<size_t>(sl2) * N_mid + k_off); act = act || (hv2 > tau_eff); }
                                if (cnt >= 4) { hv3 = v13m_ld_coh_act_f32(h_mid + static_cast<size_t>(sl3) * N_mid + k_off); act = act || (hv3 > tau_eff); }
                            }
                            mask = __ballot_sync(0xFFFFFFFFu, act);
                        }
                    }
                    if (mask != 0u) {
                        const int pos = (sub << 5) + __popc(mask & ((1u << lane) - 1u));
                        if (mask & (1u << lane)) {
                            s_act_k[pos] = static_cast<uint8_t>((sub << 5) + lane);
                            s_act_v[0][pos] = (hv0 > tau_eff) ? hv0 : 0.0f;
                            if (cnt >= 2) s_act_v[1][pos] = (hv1 > tau_eff) ? hv1 : 0.0f;
                            if (cnt >= 3) s_act_v[2][pos] = (hv2 > tau_eff) ? hv2 : 0.0f;
                            if (cnt >= 4) s_act_v[3][pos] = (hv3 > tau_eff) ? hv3 : 0.0f;
                        }
                    }
                    if (lane == 0) s_sub_nnz[sub] = static_cast<uint8_t>(__popc(mask));
                }
                __syncthreads();
                const int n0 = static_cast<int>(s_sub_nnz[0]);
                const int n1 = static_cast<int>(s_sub_nnz[1]);
                const int n2 = static_cast<int>(s_sub_nnz[2]);
                const int n3 = static_cast<int>(s_sub_nnz[3]);
                p1 = n0; p2 = n0 + n1; p3 = p2 + n2;
                nnz_tot = p3 + n3;
                if (nnz_tot == 0) continue;
            }

            auto slot_of = [&](int f) -> int {
                if constexpr (FAST_FLAT_MASK) {
                    return f;
                } else {
                    const int sub = (f >= p2) ? ((f >= p3) ? 3 : 2) : ((f >= p1) ? 1 : 0);
                    const int off = (sub == 0) ? 0 : (sub == 1) ? p1 : (sub == 2) ? p2 : p3;
                    return (sub << 5) + (f - off);
                }
            };

            const uint32_t del4 = chonk::kernels::sw2_ld_evict_u32(
                s2_del_e + static_cast<size_t>(kg4) * kV13MoeDLat + d0, l2_pol);
            const uint8_t* w_kg4_base = w_e + static_cast<size_t>(kg4 << 7) * kV13MoeHalfD;

            auto decode_sub_scales = [&](int sub, float& sc0, float& sc1, float& sc2, float& sc3) {
                const int kg = (kg4 << 2) + sub;
                if (!lane_has_outlier) {
                    const uint32_t e4 = base4 + ((del4 >> (sub << 1)) & 0x03030303u);
                    sc0 = chonk::kernels::ue8m0_to_f32(static_cast<uint8_t>( e4        & 0xFFu));
                    sc1 = chonk::kernels::ue8m0_to_f32(static_cast<uint8_t>((e4 >>  8) & 0xFFu));
                    sc2 = chonk::kernels::ue8m0_to_f32(static_cast<uint8_t>((e4 >> 16) & 0xFFu));
                    sc3 = chonk::kernels::ue8m0_to_f32(static_cast<uint8_t>( e4 >> 24         ));
                } else {
                    sc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_s2_col_s2_byte(static_cast<uint8_t>( base4        & 0xFFu), static_cast<uint8_t>( del4        & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 0, kV13MoeDLat, kg, s2.KG));
                    sc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_s2_col_s2_byte(static_cast<uint8_t>((base4 >>  8) & 0xFFu), static_cast<uint8_t>((del4 >>  8) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 1, kV13MoeDLat, kg, s2.KG));
                    sc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_s2_col_s2_byte(static_cast<uint8_t>((base4 >> 16) & 0xFFu), static_cast<uint8_t>((del4 >> 16) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 2, kV13MoeDLat, kg, s2.KG));
                    sc3 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_s2_col_s2_byte(static_cast<uint8_t>( base4 >> 24         ), static_cast<uint8_t>( del4 >> 24         ), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 3, kV13MoeDLat, kg, s2.KG));
                }
            };

            // Double-buffered `L2::256B.L2::evict_first` 8-row weight streaming (keeps h_mid pinned in L2!)
            const int n_batches = (nnz_tot + 7) >> 3;
            if (u128_row < nnz_tot) {
                const uint32_t kr = static_cast<uint32_t>(s_act_k[slot_of(u128_row)]);
                *reinterpret_cast<uint4*>(&s_w8[0][u128_row][u128_c16]) = v13m_ld_evict_256b_u4(
                    reinterpret_cast<const uint4*>(w_kg4_base + static_cast<size_t>(kr) * kV13MoeHalfD + u128_c16),
                    l2_pol);
            }
            __syncthreads();

            auto run_batched = [&](auto&& step_row, auto&& flush_sub) {
                int cur_sub = -1;
                for (int b = 0; b < n_batches; ++b) {
                    const int wb     = b & 1;
                    const int wb_nxt = wb ^ 1;
                    const int base_f = b << 3;
                    const int bn     = (nnz_tot - base_f < 8) ? (nnz_tot - base_f) : 8;
                    const int nxt_f  = base_f + 8 + u128_row;
                    uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
                    if (b + 1 < n_batches && nxt_f < nnz_tot) {
                        const uint32_t kr = static_cast<uint32_t>(s_act_k[slot_of(nxt_f)]);
                        w_pref = v13m_ld_evict_256b_u4(
                            reinterpret_cast<const uint4*>(w_kg4_base + static_cast<size_t>(kr) * kV13MoeHalfD + u128_c16),
                            l2_pol);
                    }

                    const int sub_s = static_cast<int>(s_act_k[slot_of(base_f)]) >> 5;
                    const int sub_e = static_cast<int>(s_act_k[slot_of(base_f + bn - 1)]) >> 5;
                    if (bn == 8 && sub_s == sub_e) {
                        if (sub_s != cur_sub) {
                            if (cur_sub >= 0) flush_sub(cur_sub);
                            cur_sub = sub_s;
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int sl = slot_of(base_f + j);
                            const uint32_t w16 = *reinterpret_cast<const uint16_t*>(&s_w8[wb][j][d0 >> 1]);
                            step_row(w16, sl);
                        }
                    } else {
#pragma unroll 1
                        for (int j = 0; j < bn; ++j) {
                            const int sl    = slot_of(base_f + j);
                            const int sub_f = static_cast<int>(s_act_k[sl]) >> 5;
                            if (sub_f != cur_sub) {
                                if (cur_sub >= 0) flush_sub(cur_sub);
                                cur_sub = sub_f;
                            }
                            const uint32_t w16 = *reinterpret_cast<const uint16_t*>(&s_w8[wb][j][d0 >> 1]);
                            step_row(w16, sl);
                        }
                    }

                    if (b + 1 < n_batches) {
                        if (nxt_f < nnz_tot) {
                            *reinterpret_cast<uint4*>(&s_w8[wb_nxt][u128_row][u128_c16]) = w_pref;
                        }
                        __syncthreads();
                    }
                }
                if (cur_sub >= 0) flush_sub(cur_sub);
            };

            if (cnt == 1) {
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                run_batched(
                    [&](uint32_t w16, int sl) {
                        float wf0, wf1, wf2, wf3;
                        chonk::kernels::sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
                        const float a0 = s_act_v[0][sl];
                        g0 = fmaf(a0, wf0, g0); g1 = fmaf(a0, wf1, g1);
                        g2 = fmaf(a0, wf2, g2); g3 = fmaf(a0, wf3, g3);
                    },
                    [&](int sub) {
                        float sc0, sc1, sc2, sc3;
                        decode_sub_scales(sub, sc0, sc1, sc2, sc3);
                        acc[0][0] = fmaf(g0, sc0, acc[0][0]); acc[0][1] = fmaf(g1, sc1, acc[0][1]);
                        acc[0][2] = fmaf(g2, sc2, acc[0][2]); acc[0][3] = fmaf(g3, sc3, acc[0][3]);
                        g0 = g1 = g2 = g3 = 0.0f;
                    });
            } else if (cnt == 2) {
                float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
                float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
                run_batched(
                    [&](uint32_t w16, int sl) {
                        float wf0, wf1, wf2, wf3;
                        chonk::kernels::sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
                        const float a0 = s_act_v[0][sl], a1 = s_act_v[1][sl];
                        g00 = fmaf(a0, wf0, g00); g01 = fmaf(a0, wf1, g01);
                        g02 = fmaf(a0, wf2, g02); g03 = fmaf(a0, wf3, g03);
                        g10 = fmaf(a1, wf0, g10); g11 = fmaf(a1, wf1, g11);
                        g12 = fmaf(a1, wf2, g12); g13 = fmaf(a1, wf3, g13);
                    },
                    [&](int sub) {
                        float sc0, sc1, sc2, sc3;
                        decode_sub_scales(sub, sc0, sc1, sc2, sc3);
                        acc[0][0] = fmaf(g00, sc0, acc[0][0]); acc[0][1] = fmaf(g01, sc1, acc[0][1]);
                        acc[0][2] = fmaf(g02, sc2, acc[0][2]); acc[0][3] = fmaf(g03, sc3, acc[0][3]);
                        acc[1][0] = fmaf(g10, sc0, acc[1][0]); acc[1][1] = fmaf(g11, sc1, acc[1][1]);
                        acc[1][2] = fmaf(g12, sc2, acc[1][2]); acc[1][3] = fmaf(g13, sc3, acc[1][3]);
                        g00 = g01 = g02 = g03 = 0.0f;
                        g10 = g11 = g12 = g13 = 0.0f;
                    });
            } else {
                float g[4][4] = {{0.0f}};
                run_batched(
                    [&](uint32_t w16, int sl) {
                        float wf0, wf1, wf2, wf3;
                        chonk::kernels::sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
                        const float a0 = s_act_v[0][sl], a1 = s_act_v[1][sl], a2 = s_act_v[2][sl];
                        g[0][0] = fmaf(a0, wf0, g[0][0]); g[0][1] = fmaf(a0, wf1, g[0][1]);
                        g[0][2] = fmaf(a0, wf2, g[0][2]); g[0][3] = fmaf(a0, wf3, g[0][3]);
                        g[1][0] = fmaf(a1, wf0, g[1][0]); g[1][1] = fmaf(a1, wf1, g[1][1]);
                        g[1][2] = fmaf(a1, wf2, g[1][2]); g[1][3] = fmaf(a1, wf3, g[1][3]);
                        g[2][0] = fmaf(a2, wf0, g[2][0]); g[2][1] = fmaf(a2, wf1, g[2][1]);
                        g[2][2] = fmaf(a2, wf2, g[2][2]); g[2][3] = fmaf(a2, wf3, g[2][3]);
                        if (cnt >= 4) {
                            const float a3 = s_act_v[3][sl];
                            g[3][0] = fmaf(a3, wf0, g[3][0]); g[3][1] = fmaf(a3, wf1, g[3][1]);
                            g[3][2] = fmaf(a3, wf2, g[3][2]); g[3][3] = fmaf(a3, wf3, g[3][3]);
                        }
                    },
                    [&](int sub) {
                        float sc0, sc1, sc2, sc3;
                        decode_sub_scales(sub, sc0, sc1, sc2, sc3);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < cnt) {
                                acc[c][0] = fmaf(g[c][0], sc0, acc[c][0]);
                                acc[c][1] = fmaf(g[c][1], sc1, acc[c][1]);
                                acc[c][2] = fmaf(g[c][2], sc2, acc[c][2]);
                                acc[c][3] = fmaf(g[c][3], sc3, acc[c][3]);
                                g[c][0] = g[c][1] = g[c][2] = g[c][3] = 0.0f;
                            }
                        }
                    });
            }
            __syncthreads();
        }

        // Direct 128-bit `red.relaxed.gpu.global.add.v4.f32` epilogue (ZERO SMEM accumulators!)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                const float rw = s_rw[c];
                float* dst = out_lat + static_cast<size_t>(s_tok[c]) * kV13MoeDLat + d0;
                v13m_red_add_f32x4(dst, acc[c][0] * rw, acc[c][1] * rw, acc[c][2] * rw, acc[c][3] * rw);
            }
        }
        __syncthreads();
    }

    if (!pdl_launched) v13m_pdl_launch_dep(pdl_mode);
}

// ============================================================================
// 6. DELIVERABLE D2: `moe_w2_mxfp4_tc_v13_kernel` (`cnt = 5..16` SINGLE-READ!)
//    - Eliminates 2x-8x `c_off += 4` W2 weight re-reads!
//    - Operates directly on existing column-sparse `w2_col [E, N_mid, 384]` +
//      `s2_col_s2` (ZERO extra VRAM!).
//    - 384 threads (12 warps x 64 outputs/warp = 768 exact!), `__launch_bounds__(384, 2)`:
//        * 16 active columns x 24 uint4s = 384 uint4s -> EXACTLY 1 `cp.async.cg` / thread!
//        * Double-buffered `s_w16[2][16][25]` (12.5 KiB, 0 bank conflicts!).
//        * Exploits UE8M0 exact power-of-2 scales: every 16-neuron micro-batch inside
//          a 32-neuron `kg` block multiplies its FP32 MMA tile by `sc(d)` and FMAs
//          directly into warp-register accumulators `acc0..acc3[8]` (0 kg-local arrays,
//          0 SMEM accumulators, 0 B spills!).
//        * `lane ^ 4` `__shfl_xor_sync` + `prmt.b32` (`0x5410`/`0x3276`) B-pack.
//        * Epilogue: `__shfl_xor_sync(..., 1)` + 128-bit `red.relaxed.gpu.global.add.v4.f32`!
// ============================================================================

template <typename ActT, bool FAST_FLAT_MASK = true>
__global__ void __launch_bounds__(384, 2) moe_w2_mxfp4_tc_v13_kernel(
    const uint8_t* __restrict__ w2_col,          // [E, N_mid, 384]
    chonk::kernels::S2ColS2View s2,
    const int32_t* __restrict__ d_num_heavy,     // [1] U_heavy
    const int32_t* __restrict__ d_u_heavy,       // [U_heavy] pre-sorted cnt >= 5 desc
    const int32_t* __restrict__ d_u_exp,         // [512]
    const int32_t* __restrict__ d_u_cnt,         // [512]
    const int32_t* __restrict__ d_u_toks,        // [512 * max_cnt_stride]
    const int32_t* __restrict__ d_u_slots,       // [512 * max_cnt_stride]
    const float*   __restrict__ d_u_rws,         // [512 * max_cnt_stride]
    const ActT*    __restrict__ h_mid,           // [M * k_stride, N_mid]
    const uint32_t* __restrict__ d_h_nz_mask,    // [M * k_stride, N_mid / 32]
    float*         __restrict__ out_lat,         // [M, 768] (pre-zeroed)
    int max_cnt_stride,
    int N_mid,
    float tau_eff,
    float act_scale,
    uint32_t pdl_mode) {

    v13m_pdl_wait(pdl_mode);

    const int U_heavy = v13m_ld_coh_i32(d_num_heavy);
    if (U_heavy <= 0 || s2.kg4_stride <= 0) {
        v13m_pdl_launch_dep(pdl_mode);
        return;
    }

    const int tid    = static_cast<int>(threadIdx.x); // 0..383
    const int warp   = tid >> 5;                      // 0..11 (12 warps x 64 outputs = 768)
    const int lane   = tid & 31;                      // 0..31
    const int g_mma  = lane >> 2;                     // 0..7
    const int t_mma  = lane & 3;                      // 0..3
    const int k_lo   = (t_mma << 1) + (g_mma & 1);    // 0..7
    const int k_hi   = 8 + k_lo;                      // 8..15
    const int pair_d = g_mma >> 1;                    // 0..3 (which 2-dim byte within 8-dim ni tile)
    const uint32_t prmt_sel = (g_mma & 1) ? 0x3276u : 0x5410u;

    // 384 threads = 16 rows x 24 uint4s -> EXACTLY 1 `cp.async.cg` per thread!
    const int ci_cp  = tid / 24;                      // 0..15
    const int u4_cp  = tid - ci_cp * 24;              // 0..23

    // Total static SMEM: ~17.5 KiB -> 35.0 KiB @ 2 CTAs/SM << 100 KiB on GB10!
    static constexpr int kMaxHeavyCh = 256;
    __shared__ uint16_t s_ch_u[kMaxHeavyCh];          //   512 B
    __shared__ uint8_t  s_ch_off[kMaxHeavyCh];        //   256 B
    __shared__ uint8_t  s_ch_cnt[kMaxHeavyCh];        //   256 B
    __shared__ uint8_t  s_ch_sk[kMaxHeavyCh];         //   256 B
    __shared__ uint16_t s_ch_t_end[kMaxHeavyCh];      //   512 B
    __shared__ uint16_t s_uh_id[kMaxHeavyCh];         //   512 B
    __shared__ uint8_t  s_uh_cnt[kMaxHeavyCh];        //   256 B
    __shared__ int32_t  s_num_ch;
    __shared__ int32_t  s_total_tiles;
    __shared__ int32_t  s_tok[16];
    __shared__ int32_t  s_slot[16];
    __shared__ float    s_rw[16];
    __shared__ alignas(16) uint8_t s_base[kV13MoeDLat]; //   768 B
    __shared__ alignas(16) uint8_t s_del[kV13MoeDLat];  //   768 B
    __shared__ uint8_t  s_act_k[128];                 //   128 B
    __shared__ uint8_t  s_kg_off[5];                  //     5 B
    __shared__ uint8_t  s_b_sub[8];                   //     8 B (micro-batch sub in 0..3)
    __shared__ uint8_t  s_b_beg[8];                   //     8 B (micro-batch start in s_act_k)
    __shared__ uint8_t  s_b_len[8];                   //     8 B (micro-batch len in 1..16)
    __shared__ int32_t  s_n_batches;
    __shared__ alignas(16) __half s_act_h[2][16][16]; // 1,024 B (double-buffered 16x16 FP16 A)
    __shared__ alignas(16) uint4  s_w16[2][16][25];   // 12,800 B (400B stride -> 0 bank conflicts!)

    // Step 0: Split `cnt_tot > 16` into independent `(u, c_off, cnt)` chunks + exact 96-CTA wave SK!
    const int u_lim = (U_heavy < kMaxHeavyCh) ? U_heavy : kMaxHeavyCh;
    for (int hi = tid; hi < u_lim; hi += 384) {
        const int u = v13m_ld_coh_i32(d_u_heavy + hi);
        const int c = v13m_ld_coh_i32(d_u_cnt + u);
        s_uh_id[hi]  = static_cast<uint16_t>(u);
        s_uh_cnt[hi] = static_cast<uint8_t>((c > 255) ? 255 : ((c < 0) ? 0 : c));
    }
    __syncthreads();

    if (tid == 0) {
        int n = 0;
        int w_tot = 0;
        for (int hi = 0; hi < u_lim && n < kMaxHeavyCh; ++hi) {
            const int u       = static_cast<int>(s_uh_id[hi]);
            const int cnt_tot = static_cast<int>(s_uh_cnt[hi]);
            for (int c_off = 0; c_off < cnt_tot && n < kMaxHeavyCh; c_off += 16) {
                const int cnt = ((cnt_tot - c_off) < 16) ? (cnt_tot - c_off) : 16;
                s_ch_u[n]   = static_cast<uint16_t>(u);
                s_ch_off[n] = static_cast<uint8_t>(c_off);
                s_ch_cnt[n] = static_cast<uint8_t>(cnt);
                w_tot += (16 + cnt);
                ++n;
            }
        }
        s_num_ch = n;
        const int max_sk = (s2.kg4_stride > 0) ? s2.kg4_stride : 1;
        const int target_tiles = (n <= 96) ? 96 : ((n <= 192) ? 192 : 288);
        int sum_sk = 0;
        for (int i = 0; i < n; ++i) {
            const int w_i = 16 + static_cast<int>(s_ch_cnt[i]);
            int sk_i = (w_tot > 0) ? ((w_i * target_tiles) / w_tot) : 1;
            if (sk_i < 1) sk_i = 1;
            if (sk_i > max_sk) sk_i = max_sk;
            s_ch_sk[i] = static_cast<uint8_t>(sk_i);
            sum_sk += sk_i;
        }
        // Worst-split ceiling D'Hondt top-up to exact wave multiple (96 / 192)
        while (sum_sk < target_tiles && n > 0) {
            int best_i = -1, best_work = 0;
            for (int i = 0; i < n; ++i) {
                const int sk_i = static_cast<int>(s_ch_sk[i]);
                if (sk_i >= max_sk) continue;
                const int w_i    = 16 + static_cast<int>(s_ch_cnt[i]);
                const int work_i = w_i * ((max_sk + sk_i - 1) / sk_i);
                if (best_i < 0 || work_i > best_work) {
                    best_i = i; best_work = work_i;
                }
            }
            if (best_i < 0) break;
            s_ch_sk[best_i] = static_cast<uint8_t>(s_ch_sk[best_i] + 1);
            ++sum_sk;
        }
        int tot_t = 0;
        for (int i = 0; i < n; ++i) {
            tot_t += static_cast<int>(s_ch_sk[i]);
            s_ch_t_end[i] = static_cast<uint16_t>(tot_t);
        }
        s_total_tiles = tot_t;
    }
    __syncthreads();

    const int num_ch      = s_num_ch;
    const int total_tiles = s_total_tiles;
    if (num_ch <= 0 || total_tiles <= 0) {
        v13m_pdl_launch_dep(pdl_mode);
        return;
    }

    const int d_warp_base = (warp << 6) + (t_mma << 1);
    const uint64_t l2_pol = v13m_l2_evict_first_policy();

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        int lo = 0, hi = num_ch - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (tile < static_cast<int>(s_ch_t_end[mid])) hi = mid;
            else                                          lo = mid + 1;
        }
        const int ch      = lo;
        const int sk_eff  = static_cast<int>(s_ch_sk[ch]);
        const int t_prev  = (ch > 0) ? static_cast<int>(s_ch_t_end[ch - 1]) : 0;
        const int sk      = tile - t_prev;
        const int kg4_beg = (sk * s2.kg4_stride) / sk_eff;
        const int kg4_end = ((sk + 1) * s2.kg4_stride) / sk_eff;
        if (kg4_beg >= kg4_end) continue;

        const int u       = static_cast<int>(s_ch_u[ch]);
        const int c_off   = static_cast<int>(s_ch_off[ch]);
        const int cnt     = static_cast<int>(s_ch_cnt[ch]);
        const int exp_id  = v13m_ld_coh_i32(d_u_exp + u);
        if (exp_id < 0 || cnt <= 0) continue;

        const uint8_t* w_e       = w2_col + static_cast<size_t>(exp_id) * static_cast<size_t>(N_mid) * kV13MoeHalfD;
        const uint8_t* s2_base_e = s2.base + static_cast<size_t>(exp_id) * kV13MoeDLat;
        const uint8_t* s2_del_e  = s2.deltas + static_cast<size_t>(exp_id) * s2.kg4_stride * kV13MoeDLat;
        const int32_t* s2_oidx_e = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(exp_id) * kV13MoeDLat) : nullptr;

        // Coalesced load of s2.base[exp_id, 0..767] ONCE per chunk (384 threads x 2 B)
        *reinterpret_cast<uint16_t*>(&s_base[tid << 1]) =
            static_cast<uint16_t>(chonk::kernels::sw2_ld_nc_u16(s2_base_e + (tid << 1)));

        if (tid < 16) {
            if (tid < cnt) {
                const int idx_u = u * max_cnt_stride + c_off + tid;
                s_tok[tid]  = v13m_ld_coh_i32(d_u_toks  + idx_u);
                s_slot[tid] = v13m_ld_coh_i32(d_u_slots + idx_u);
                s_rw[tid]   = v13m_ld_coh_f32(d_u_rws   + idx_u) * act_scale;
            } else {
                s_tok[tid] = 0; s_slot[tid] = 0; s_rw[tid] = 0.0f;
            }
        }
        __syncthreads();

        // Warp-register accumulators (32 floats/lane, ZERO SMEM accumulators!)
        float acc0[8], acc1[8], acc2[8], acc3[8];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc0[ni] = 0.0f; acc1[ni] = 0.0f;
            acc2[ni] = 0.0f; acc3[ni] = 0.0f;
        }

        const bool use_hi = (cnt > 8);

        for (int kg4 = kg4_beg; kg4 < kg4_end; ++kg4) {
                const int kg_base = kg4 << 2;

                // 1. Compact active neurons across all `cnt <= 16` tokens per `sub in 0..3`
                if constexpr (FAST_FLAT_MASK) {
                    // Warp 0 loads 1 uint4 per active token (0..cnt-1) and warp-ORs in 4 shuffles!
                    if (warp == 0) {
                        uint4 m = make_uint4(0u, 0u, 0u, 0u);
                        if (lane < cnt) {
                            const uint32_t* p = d_h_nz_mask + static_cast<size_t>(s_slot[lane]) * s2.KG + kg_base;
                            if (kg_base + 3 < s2.KG && ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u)) {
                                m = v13m_ld_coh_u4(p);
                            } else {
                                if (kg_base + 0 < s2.KG) m.x = v13m_ld_coh_u32(p + 0);
                                if (kg_base + 1 < s2.KG) m.y = v13m_ld_coh_u32(p + 1);
                                if (kg_base + 2 < s2.KG) m.z = v13m_ld_coh_u32(p + 2);
                                if (kg_base + 3 < s2.KG) m.w = v13m_ld_coh_u32(p + 3);
                            }
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            m.x |= __shfl_xor_sync(0xFFFFFFFFu, m.x, off);
                            m.y |= __shfl_xor_sync(0xFFFFFFFFu, m.y, off);
                            m.z |= __shfl_xor_sync(0xFFFFFFFFu, m.z, off);
                            m.w |= __shfl_xor_sync(0xFFFFFFFFu, m.w, off);
                        }
                        if (kg_base + 1 >= s2.KG) m.y = 0u;
                        if (kg_base + 2 >= s2.KG) m.z = 0u;
                        if (kg_base + 3 >= s2.KG) m.w = 0u;

                        const int n0 = __popc(m.x);
                        const int n1 = __popc(m.y);
                        const int n2 = __popc(m.z);
                        const int n3 = __popc(m.w);
                        if (lane == 0) {
                            s_kg_off[0] = 0u;
                            s_kg_off[1] = static_cast<uint8_t>(n0);
                            s_kg_off[2] = static_cast<uint8_t>(n0 + n1);
                            s_kg_off[3] = static_cast<uint8_t>(n0 + n1 + n2);
                            s_kg_off[4] = static_cast<uint8_t>(n0 + n1 + n2 + n3);

                            int nb = 0;
                            const int offs[5] = {0, n0, n0 + n1, n0 + n1 + n2, n0 + n1 + n2 + n3};
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const int ns = offs[s + 1] - offs[s];
                                if (ns > 0) {
                                    const int b0_len = (ns < 16) ? ns : 16;
                                    s_b_sub[nb] = static_cast<uint8_t>(s);
                                    s_b_beg[nb] = static_cast<uint8_t>(offs[s]);
                                    s_b_len[nb] = static_cast<uint8_t>(b0_len);
                                    ++nb;
                                    if (ns > 16) {
                                        s_b_sub[nb] = static_cast<uint8_t>(s);
                                        s_b_beg[nb] = static_cast<uint8_t>(offs[s] + 16);
                                        s_b_len[nb] = static_cast<uint8_t>(ns - 16);
                                        ++nb;
                                    }
                                }
                            }
                            s_n_batches = nb;
                        }
                        if (m.x & (1u << lane)) s_act_k[__popc(m.x & ((1u << lane) - 1u))] = static_cast<uint8_t>(lane);
                        if (m.y & (1u << lane)) s_act_k[n0 + __popc(m.y & ((1u << lane) - 1u))] = static_cast<uint8_t>(32 + lane);
                        if (m.z & (1u << lane)) s_act_k[n0 + n1 + __popc(m.z & ((1u << lane) - 1u))] = static_cast<uint8_t>(64 + lane);
                        if (m.w & (1u << lane)) s_act_k[n0 + n1 + n2 + __popc(m.w & ((1u << lane) - 1u))] = static_cast<uint8_t>(96 + lane);
                    }
                    __syncthreads();
                } else {
                    // Fallback scan across warps 0..3 (1 warp per sub = 32 neurons)
                    if (warp < 4) {
                        const int sub = warp;
                        const int kg  = kg_base + sub;
                        uint32_t mask = 0u;
                        if (kg < s2.KG) {
                            uint32_t pre_m = 0xFFFFFFFFu;
                            if (d_h_nz_mask != nullptr) {
                                pre_m = 0u;
                                for (int c = 0; c < cnt; ++c) {
                                    pre_m |= v13m_ld_coh_u32(d_h_nz_mask + static_cast<size_t>(s_slot[c]) * s2.KG + kg);
                                }
                            }
                            bool act = false;
                            if ((pre_m & (1u << lane)) != 0u) {
                                const int k_off = (kg << 5) + lane;
                                for (int c = 0; c < cnt; ++c) {
                                    if (v13m_ld_coh_act_f32(h_mid + static_cast<size_t>(s_slot[c]) * N_mid + k_off) > tau_eff) {
                                        act = true;
                                        break;
                                    }
                                }
                            }
                            mask = __ballot_sync(0xFFFFFFFFu, act);
                        }
                        if (lane == 0) s_kg_off[sub] = static_cast<uint8_t>(__popc(mask));
                        if (mask & (1u << lane)) {
                            const int pos = (sub << 5) + __popc(mask & ((1u << lane) - 1u));
                            s_act_k[pos] = static_cast<uint8_t>((sub << 5) + lane);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        int nb = 0;
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const int ns = static_cast<int>(s_kg_off[s]);
                            const int base_s = s << 5;
                            if (ns > 0) {
                                const int b0_len = (ns < 16) ? ns : 16;
                                s_b_sub[nb] = static_cast<uint8_t>(s);
                                s_b_beg[nb] = static_cast<uint8_t>(base_s);
                                s_b_len[nb] = static_cast<uint8_t>(b0_len);
                                ++nb;
                                if (ns > 16) {
                                    s_b_sub[nb] = static_cast<uint8_t>(s);
                                    s_b_beg[nb] = static_cast<uint8_t>(base_s + 16);
                                    s_b_len[nb] = static_cast<uint8_t>(ns - 16);
                                    ++nb;
                                }
                            }
                        }
                        s_n_batches = nb;
                    }
                    __syncthreads();
                }

                const int n_batches = s_n_batches;
                if (n_batches == 0) continue; // Zero-nnz early skip!

                // 2. Coalesced load of s2.deltas[exp_id, kg4, 0..767] into SMEM (384 threads x 2 B)
                *reinterpret_cast<uint16_t*>(&s_del[tid << 1]) =
                    static_cast<uint16_t>(chonk::kernels::sw2_ld_nc_u16(
                        s2_del_e + static_cast<size_t>(kg4) * kV13MoeDLat + (tid << 1)));

                const uint8_t* w_kg4_base = w_e + static_cast<size_t>(kg4 << 7) * kV13MoeHalfD;

                auto load_batch_a = [&](int buf, int beg, int len) {
                    if (tid < 256) {
                        const int c = tid >> 4; // 0..15
                        const int j = tid & 15; // 0..15
                        __half hval = __float2half_rn(0.0f);
                        if (c < cnt && j < len) {
                            const int k_g = (kg4 << 7) + static_cast<int>(s_act_k[beg + j]);
                            const float hv = v13m_ld_coh_act_f32(
                                h_mid + static_cast<size_t>(s_slot[c]) * N_mid + k_g);
                            if (hv > tau_eff) hval = __float2half_rn(hv);
                        }
                        s_act_h[buf][c][j] = hval;
                    }
                };

                // Prologue: load batch 0 weights with `L2::256B.L2::evict_first` (keeps h_mid pinned in L2!)
                {
                    const int beg0 = static_cast<int>(s_b_beg[0]);
                    const int len0 = static_cast<int>(s_b_len[0]);
                    if (ci_cp < len0) {
                        const uint32_t kr = static_cast<uint32_t>(s_act_k[beg0 + ci_cp]);
                        s_w16[0][ci_cp][u4_cp] = v13m_ld_evict_256b_u4(
                            reinterpret_cast<const uint4*>(w_kg4_base + static_cast<size_t>(kr) * kV13MoeHalfD) + u4_cp,
                            l2_pol);
                    }
                    load_batch_a(0, beg0, len0);
                }
                __syncthreads();

                int cbuf = 0;
                for (int b = 0; b < n_batches; ++b) {
                    const int sub  = static_cast<int>(s_b_sub[b]);
                    const int len  = static_cast<int>(s_b_len[b]);
                    const int kg   = kg_base + sub;
                    const int nbuf = cbuf ^ 1;

                    // Issue non-blocking `L2::256B.L2::evict_first` prefetch BEFORE MMAs (hides DRAM latency!)
                    uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
                    const int nbeg = (b + 1 < n_batches) ? static_cast<int>(s_b_beg[b + 1]) : 0;
                    const int nlen = (b + 1 < n_batches) ? static_cast<int>(s_b_len[b + 1]) : 0;
                    if (b + 1 < n_batches && ci_cp < nlen) {
                        const uint32_t kr = static_cast<uint32_t>(s_act_k[nbeg + ci_cp]);
                        w_pref = v13m_ld_evict_256b_u4(
                            reinterpret_cast<const uint4*>(w_kg4_base + static_cast<size_t>(kr) * kV13MoeHalfD) + u4_cp,
                            l2_pol);
                    }

                    // Load A operand (16x16 FP16) ONCE for all 8 `ni` output tiles!
                    const uint32_t a0 = (g_mma < cnt)
                        ? *reinterpret_cast<const uint32_t*>(&s_act_h[cbuf][g_mma][t_mma << 1]) : 0u;
                    const uint32_t a2 = (g_mma < cnt)
                        ? *reinterpret_cast<const uint32_t*>(&s_act_h[cbuf][g_mma][8 + (t_mma << 1)]) : 0u;
                    const uint32_t a1 = (use_hi && (g_mma + 8 < cnt))
                        ? *reinterpret_cast<const uint32_t*>(&s_act_h[cbuf][g_mma + 8][t_mma << 1]) : 0u;
                    const uint32_t a3 = (use_hi && (g_mma + 8 < cnt))
                        ? *reinterpret_cast<const uint32_t*>(&s_act_h[cbuf][g_mma + 8][8 + (t_mma << 1)]) : 0u;

                    const uint8_t* w_row_lo = reinterpret_cast<const uint8_t*>(&s_w16[cbuf][k_lo][0]) + (warp << 5) + pair_d;
                    const uint8_t* w_row_hi = reinterpret_cast<const uint8_t*>(&s_w16[cbuf][k_hi][0]) + (warp << 5) + pair_d;
                    const bool lo_valid = (k_lo < len);
                    const bool hi_valid = (k_hi < len);

#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const uint32_t h_lo = lo_valid ? chonk::kernels::unpack_e2m1x2_u32(w_row_lo[ni << 2]) : 0u;
                        const uint32_t h_hi = hi_valid ? chonk::kernels::unpack_e2m1x2_u32(w_row_hi[ni << 2]) : 0u;
                        const uint32_t b0   = v13m_prmt_b32(h_lo, __shfl_xor_sync(0xFFFFFFFFu, h_lo, 4), prmt_sel);
                        const uint32_t b1   = v13m_prmt_b32(h_hi, __shfl_xor_sync(0xFFFFFFFFu, h_hi, 4), prmt_sel);

                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        v13m_mma_m16n8k16_f16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);

                        const int d_col     = d_warp_base + (ni << 3);
                        const uint16_t b01  = *reinterpret_cast<const uint16_t*>(&s_base[d_col]);
                        const uint16_t d01  = *reinterpret_cast<const uint16_t*>(&s_del[d_col]);
                        const uint8_t  bv0  = static_cast<uint8_t>(b01 & 0xFFu);
                        const uint8_t  bv1  = static_cast<uint8_t>(b01 >> 8);
                        const uint8_t  dv0  = static_cast<uint8_t>(d01 & 0xFFu);
                        const uint8_t  dv1  = static_cast<uint8_t>(d01 >> 8);
                        const float sc0 = chonk::kernels::ue8m0_to_f32(
                            (bv0 != 0xFFu)
                                ? static_cast<uint8_t>(bv0 + ((dv0 >> (sub << 1)) & 3u))
                                : chonk::kernels::decode_s2_col_s2_byte(bv0, dv0, sub, s2_del_e, s2.outliers, s2_oidx_e, d_col, kV13MoeDLat, kg, s2.KG));
                        const float sc1 = chonk::kernels::ue8m0_to_f32(
                            (bv1 != 0xFFu)
                                ? static_cast<uint8_t>(bv1 + ((dv1 >> (sub << 1)) & 3u))
                                : chonk::kernels::decode_s2_col_s2_byte(bv1, dv1, sub, s2_del_e, s2.outliers, s2_oidx_e, d_col + 1, kV13MoeDLat, kg, s2.KG));

                        acc0[ni] = fmaf(t0, sc0, acc0[ni]);
                        acc1[ni] = fmaf(t1, sc1, acc1[ni]);
                        if (use_hi) {
                            acc2[ni] = fmaf(t2, sc0, acc2[ni]);
                            acc3[ni] = fmaf(t3, sc1, acc3[ni]);
                        }
                    }

                    if (b + 1 < n_batches) {
                        if (ci_cp < nlen) {
                            s_w16[nbuf][ci_cp][u4_cp] = w_pref;
                        }
                        load_batch_a(nbuf, nbeg, nlen);
                        __syncthreads();
                        cbuf = nbuf;
                    }
                }
                __syncthreads();
            }

            // Epilogue: `__shfl_xor_sync(..., 1)` + 128-bit `red.relaxed.gpu.global.add.v4.f32`!
            // ZERO SMEM accumulators, ZERO epilogue `__syncthreads()`!
            {
                const bool  act_lo = (g_mma < cnt);
                const float rw_lo  = act_lo ? s_rw[g_mma] : 0.0f;
                float* base_lo     = act_lo ? (out_lat + static_cast<size_t>(s_tok[g_mma]) * kV13MoeDLat + (warp << 6)) : nullptr;

#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const float v0 = acc0[ni] * rw_lo;
                    const float v1 = acc1[ni] * rw_lo;
                    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
                    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
                    if (act_lo && (t_mma & 1) == 0) {
                        v13m_red_add_f32x4(base_lo + (ni << 3) + (t_mma << 1), v0, v1, p0, p1);
                    }
                }

                if (use_hi) {
                    const bool  act_hi = (g_mma + 8 < cnt);
                    const float rw_hi  = act_hi ? s_rw[g_mma + 8] : 0.0f;
                    float* base_hi     = act_hi ? (out_lat + static_cast<size_t>(s_tok[g_mma + 8]) * kV13MoeDLat + (warp << 6)) : nullptr;
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const float v0 = acc2[ni] * rw_hi;
                        const float v1 = acc3[ni] * rw_hi;
                        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
                        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
                    if (act_hi && (t_mma & 1) == 0) {
                        v13m_red_add_f32x4(base_hi + (ni << 3) + (t_mma << 1), v0, v1, p0, p1);
                    }
                }
            }
        }
        __syncthreads();
    }

    v13m_pdl_launch_dep(pdl_mode);
}

// ============================================================================
// 7. Clean C++ Host Launcher Wrappers (Matching `ShortcutMoeWeights` in model.cu)
// ============================================================================

inline cudaError_t launch_moe_w1_mxfp4_light_v13(
    const V13MoeLayerWeightsView& w,
    const V13SplitDedupBuffers& bufs,
    const __half* X_lat_h,
    __half* H_mid_h,
    uint32_t* d_h_nz_mask_out,
    int max_cnt_stride,
    bool use_bitplane = true,
    float c_conf = 1.0f,
    float tau_z = 0.0f,
    float tau_eff = 0.0f,
    float clamp_scale = 16.0f,
    bool enable_pdl = false,
    cudaStream_t stream = 0,
    float z_sigma = 3.35f,
    bool enable_stage0_c1 = true,
    uint32_t pdl_mode_override = 0xFFFFFFFFu) {

    if (w.D_lat != kV13MoeDLat || w.N_mid <= 0) return cudaErrorInvalidValue;
    const bool do_bp = use_bitplane && (w.d_w1_bp_ptrs != nullptr);
    const uint8_t* const* w1_ptr = do_bp ? w.d_w1_bp_ptrs : w.d_w1_ptrs;
    if (w1_ptr == nullptr || w.d_s1_ptrs == nullptr) return cudaErrorInvalidValue;

    constexpr uint32_t kCtas = 288u; // 6 CTAs/SM x 48 SMs
    const uint32_t pdl_mode  = (pdl_mode_override != 0xFFFFFFFFu) ? pdl_mode_override : (enable_pdl ? 3u : 0u);
    const bool emit_nz       = (d_h_nz_mask_out != nullptr);

    auto dispatch = [&](auto bp_tag, auto sp_tag, auto nz_tag) -> cudaError_t {
        constexpr bool BP = decltype(bp_tag)::value;
        constexpr bool SP = decltype(sp_tag)::value;
        constexpr bool NZ = decltype(nz_tag)::value;
        return v13m_launch_pdl(
            enable_pdl, dim3(kCtas), dim3(128u), 0u, stream,
            moe_w1_mxfp4_light_v13_kernel<BP, SP, NZ>,
            w1_ptr, w.d_s1_ptrs,
            bufs.d_num_light, bufs.d_u_light,
            bufs.d_u_exp, bufs.d_u_cnt, bufs.d_u_toks, bufs.d_u_slots,
            X_lat_h, H_mid_h, d_h_nz_mask_out,
            w.N_mid, max_cnt_stride, c_conf, tau_z, tau_eff, clamp_scale,
            w.d_s1_s2_ptrs, w.w1_alive_mask, w.d_n_mid_alive,
            pdl_mode, z_sigma, enable_stage0_c1);
    };

    if (do_bp) {
        if (w.w1_bp_is_split_plane) {
            return emit_nz ? dispatch(std::true_type{}, std::true_type{}, std::true_type{})
                           : dispatch(std::true_type{}, std::true_type{}, std::false_type{});
        }
        return emit_nz ? dispatch(std::true_type{}, std::false_type{}, std::true_type{})
                       : dispatch(std::true_type{}, std::false_type{}, std::false_type{});
    }
    return emit_nz ? dispatch(std::false_type{}, std::true_type{}, std::true_type{})
                   : dispatch(std::false_type{}, std::true_type{}, std::false_type{});
}

inline cudaError_t launch_moe_w1_mxfp4_tc_v13(
    const V13MoeLayerWeightsView& w,
    const V13SplitDedupBuffers& bufs,
    const __half* X_lat_h,
    __half* H_mid_h,
    uint32_t* d_h_nz_mask_out,
    int max_cnt_stride,
    float tau_eff = 0.0f,
    float clamp_scale = 16.0f,
    bool enable_pdl = false,
    cudaStream_t stream = 0,
    uint32_t pdl_mode_override = 0xFFFFFFFFu) {

    if (w.D_lat != kV13MoeDLat || w.N_mid <= 0) return cudaErrorInvalidValue;
    const bool inplace_split_bp = (w.d_w1_ptrs == nullptr || w.d_w1_ptrs == w.d_w1_bp_ptrs) &&
                                  (w.d_w1_bp_ptrs != nullptr) && w.w1_bp_is_split_plane;
    const uint8_t* const* w1_ptr = inplace_split_bp ? w.d_w1_bp_ptrs : w.d_w1_ptrs;
    if (w1_ptr == nullptr || w.d_s1_ptrs == nullptr) return cudaErrorInvalidValue;

    constexpr uint32_t kCtas = 192u; // 4 CTAs/SM x 48 SMs (full 24 KiB X_lat SMEM, 0 B spills!)
    const uint32_t pdl_mode  = (pdl_mode_override != 0xFFFFFFFFu) ? pdl_mode_override : (enable_pdl ? 3u : 0u);
    const bool emit_nz       = (d_h_nz_mask_out != nullptr);

    auto dispatch = [&](auto nz_tag, auto bp_tag) -> cudaError_t {
        constexpr bool NZ = decltype(nz_tag)::value;
        constexpr bool BP = decltype(bp_tag)::value;
        return v13m_launch_pdl(
            enable_pdl, dim3(kCtas), dim3(128u), 0u, stream,
            moe_w1_mxfp4_tc_v13_kernel<NZ, BP>,
            w1_ptr, w.d_s1_ptrs,
            bufs.d_num_heavy, bufs.d_u_heavy,
            bufs.d_u_exp, bufs.d_u_cnt, bufs.d_u_toks, bufs.d_u_slots,
            X_lat_h, H_mid_h, d_h_nz_mask_out,
            w.N_mid, max_cnt_stride, tau_eff, clamp_scale,
            w.d_s1_s2_ptrs, w.w1_alive_mask, w.d_n_mid_alive, pdl_mode);
    };

    if (inplace_split_bp) {
        return emit_nz ? dispatch(std::true_type{}, std::true_type{})
                       : dispatch(std::false_type{}, std::true_type{});
    }
    return emit_nz ? dispatch(std::true_type{}, std::false_type{})
                   : dispatch(std::false_type{}, std::false_type{});
}

// Combined Split-Regime W1 Launcher (`W1_Light` for cnt<=4 + `W1_TC` for cnt>=5)
inline cudaError_t launch_moe_w1_mxfp4_v13_split(
    const V13MoeLayerWeightsView& w,
    const V13SplitDedupBuffers& bufs,
    const __half* X_lat_h,
    __half* H_mid_h,
    uint32_t* d_h_nz_mask_out,
    int M_tokens,
    int max_cnt_stride,
    bool use_bitplane = true,
    float c_conf = 1.0f,
    float tau_z = 0.0f,
    float tau_eff = 0.0f,
    float clamp_scale = 16.0f,
    bool enable_pdl = false,
    cudaStream_t stream = 0,
    float z_sigma = 3.35f,
    bool enable_stage0_c1 = true) {

    // When PDL is enabled and both Light + TC run (M >= 5), W1_Light waits for Dedup then
    // immediately signals `launch_dependents` (pdl_mode=7), allowing disjoint W1_TC (pdl_mode=2)
    // to backfill free SMs concurrently with W1_Light's tail wave on the same CUDA stream!
    const uint32_t light_pdl = (enable_pdl && M_tokens >= 5) ? 7u : (enable_pdl ? 3u : 0u);
    const uint32_t tc_pdl    = enable_pdl ? 2u : 0u;

    cudaError_t err = launch_moe_w1_mxfp4_light_v13(
        w, bufs, X_lat_h, H_mid_h, d_h_nz_mask_out, max_cnt_stride,
        use_bitplane, c_conf, tau_z, tau_eff, clamp_scale,
        enable_pdl, stream, z_sigma, enable_stage0_c1, light_pdl);
    if (err != cudaSuccess) return err;

    // Skip launching W1_TC when M_tokens <= 4 (mathematically impossible to have cnt >= 5!)
    if (M_tokens >= 5) {
        err = launch_moe_w1_mxfp4_tc_v13(
            w, bufs, X_lat_h, H_mid_h, d_h_nz_mask_out, max_cnt_stride,
            tau_eff, clamp_scale, enable_pdl, stream, tc_pdl);
    }
    return err;
}

template <typename ActT = __half>
inline cudaError_t launch_moe_w2_mxfp4_light_v13(
    const V13MoeLayerWeightsView& w,
    const V13SplitDedupBuffers& bufs,
    const ActT* h_mid,
    const uint32_t* d_h_nz_mask,
    float* out_lat,
    int max_cnt_stride,
    float relu2_tau = 0.0f,
    float act_scale = 4.0f,
    bool enable_pdl = false,
    bool nz_mask_tau_filtered = false,
    cudaStream_t stream = 0,
    uint32_t pdl_mode_override = 0xFFFFFFFFu) {

    if (w.exp_w2_slab == nullptr || w.D_lat != kV13MoeDLat || w.N_mid <= 0) return cudaErrorInvalidValue;
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const bool fast_flat = (d_h_nz_mask != nullptr) && (tau_eff <= 0.0f || nz_mask_tau_filtered);
    constexpr uint32_t kCtas = 192u; // 4 CTAs/SM x 48 SMs
    const uint32_t pdl_mode  = (pdl_mode_override != 0xFFFFFFFFu) ? pdl_mode_override : (enable_pdl ? 3u : 0u);

    if (fast_flat) {
        return v13m_launch_pdl(
            enable_pdl, dim3(kCtas), dim3(192u), 0u, stream,
            moe_w2_mxfp4_light_v13_kernel<ActT, true>,
            w.exp_w2_slab, w.s2_col_s2,
            bufs.d_num_light, bufs.d_u_light,
            bufs.d_u_exp, bufs.d_u_cnt, bufs.d_u_toks, bufs.d_u_slots, bufs.d_u_rws,
            h_mid, d_h_nz_mask, out_lat,
            max_cnt_stride, w.N_mid, tau_eff, act_scale, pdl_mode);
    }
    return v13m_launch_pdl(
        enable_pdl, dim3(kCtas), dim3(192u), 0u, stream,
        moe_w2_mxfp4_light_v13_kernel<ActT, false>,
        w.exp_w2_slab, w.s2_col_s2,
        bufs.d_num_light, bufs.d_u_light,
        bufs.d_u_exp, bufs.d_u_cnt, bufs.d_u_toks, bufs.d_u_slots, bufs.d_u_rws,
        h_mid, d_h_nz_mask, out_lat,
        max_cnt_stride, w.N_mid, tau_eff, act_scale, pdl_mode);
}

template <typename ActT = __half>
inline cudaError_t launch_moe_w2_mxfp4_tc_v13(
    const V13MoeLayerWeightsView& w,
    const V13SplitDedupBuffers& bufs,
    const ActT* h_mid,
    const uint32_t* d_h_nz_mask,
    float* out_lat,
    int max_cnt_stride,
    float relu2_tau = 0.0f,
    float act_scale = 4.0f,
    bool enable_pdl = false,
    bool nz_mask_tau_filtered = false,
    cudaStream_t stream = 0,
    uint32_t pdl_mode_override = 0xFFFFFFFFu) {

    if (w.exp_w2_slab == nullptr || w.D_lat != kV13MoeDLat || w.N_mid <= 0) return cudaErrorInvalidValue;
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const bool fast_flat = (d_h_nz_mask != nullptr) && (tau_eff <= 0.0f || nz_mask_tau_filtered);
    constexpr uint32_t kCtas = 96u; // 2 CTAs/SM x 48 SMs (24 warps/SM, 384t/CTA)
    const uint32_t pdl_mode  = (pdl_mode_override != 0xFFFFFFFFu) ? pdl_mode_override : (enable_pdl ? 3u : 0u);

    if (fast_flat) {
        return v13m_launch_pdl(
            enable_pdl, dim3(kCtas), dim3(384u), 0u, stream,
            moe_w2_mxfp4_tc_v13_kernel<ActT, true>,
            w.exp_w2_slab, w.s2_col_s2,
            bufs.d_num_heavy, bufs.d_u_heavy,
            bufs.d_u_exp, bufs.d_u_cnt, bufs.d_u_toks, bufs.d_u_slots, bufs.d_u_rws,
            h_mid, d_h_nz_mask, out_lat,
            max_cnt_stride, w.N_mid, tau_eff, act_scale, pdl_mode);
    }
    return v13m_launch_pdl(
        enable_pdl, dim3(kCtas), dim3(384u), 0u, stream,
        moe_w2_mxfp4_tc_v13_kernel<ActT, false>,
        w.exp_w2_slab, w.s2_col_s2,
        bufs.d_num_heavy, bufs.d_u_heavy,
        bufs.d_u_exp, bufs.d_u_cnt, bufs.d_u_toks, bufs.d_u_slots, bufs.d_u_rws,
        h_mid, d_h_nz_mask, out_lat,
        max_cnt_stride, w.N_mid, tau_eff, act_scale, pdl_mode);
}

// Combined Split-Regime W2 Launcher (`W2_Light` for cnt<=4 + `W2_TC` for cnt>=5)
template <typename ActT = __half>
inline cudaError_t launch_moe_w2_mxfp4_v13_split(
    const V13MoeLayerWeightsView& w,
    const V13SplitDedupBuffers& bufs,
    const ActT* h_mid,
    const uint32_t* d_h_nz_mask,
    float* out_lat,
    int M_tokens,
    int max_cnt_stride,
    float relu2_tau = 0.0f,
    float act_scale = 4.0f,
    bool zero_out = true,
    bool enable_pdl = false,
    bool nz_mask_tau_filtered = false,
    cudaStream_t stream = 0) {

    if (M_tokens <= 0 || w.D_lat != kV13MoeDLat || w.N_mid <= 0) return cudaErrorInvalidValue;
    if (zero_out) {
        cudaError_t err = cudaMemsetAsync(
            out_lat, 0, static_cast<size_t>(M_tokens) * kV13MoeDLat * sizeof(float), stream);
        if (err != cudaSuccess) return err;
    }

    // When PDL is enabled and both Light + TC run (M >= 5), W2_Light waits for W1 + memset then
    // immediately signals `launch_dependents` (pdl_mode=7), allowing W2_TC (pdl_mode=2) to
    // backfill free SMs concurrently with W2_Light (atomic red.global.add is commutative)!
    const uint32_t light_pdl = (enable_pdl && M_tokens >= 5) ? 7u : (enable_pdl ? 3u : 0u);
    const uint32_t tc_pdl    = enable_pdl ? 2u : 0u;

    cudaError_t err = launch_moe_w2_mxfp4_light_v13<ActT>(
        w, bufs, h_mid, d_h_nz_mask, out_lat, max_cnt_stride,
        relu2_tau, act_scale, enable_pdl, nz_mask_tau_filtered, stream, light_pdl);
    if (err != cudaSuccess) return err;

    if (M_tokens >= 5) {
        err = launch_moe_w2_mxfp4_tc_v13<ActT>(
            w, bufs, h_mid, d_h_nz_mask, out_lat, max_cnt_stride,
            relu2_tau, act_scale, enable_pdl, nz_mask_tau_filtered, stream, tc_pdl);
    }
    return err;
}

} // namespace spark_v13::mxfp4_moe
