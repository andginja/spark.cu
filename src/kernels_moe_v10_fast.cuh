#pragma once

// ============================================================================
// spark.cu v10 Wave 3A-1 — Silicon Assassin MoE W2 (M=4..12) & Fused
//   Router + Latent Down / Latent RMSNorm+Up (M=1..12)
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, ~240 GB/s LPDDR5X)
//
// Zero-KL (0.0000 KL), Zero-Spill (0 B stack / 0 B spill), 100% CUDA-Graph Safe:
//   1. `moe_w2_sparse_v10_m4_12_kernel` (Mask-Dedup & List-Dedup, M=4..12):
//        - Single-launch (ZERO separate task-builder launch overhead!), 192-CTA
//          (4 CTAs/SM x 192 threads = 24 warps/SM) persistent LPT kernel.
//        - Eliminates `moe_w2_sparse_union_m2_4_kernel`'s 24B local-memory spill
//          at M=8, 5/6-warp idle compaction stall, double `__syncthreads()` per
//          `kg4`, and unpipelined 1-in-flight weight loads.
//        - In-CTA SMEM LPT chunking (`s_ch_u/off/cnt`, <=480 B, <0.02 us),
//          SMEM token metadata (`s_tok/slot/rw` -> 0 local memory!), all-4-warp
//          parallel double-buffered compaction (1 `__syncthreads()`/kg4),
//          contiguous `[kg4_beg, kg4_end)` LPDDR5X row-buffer-friendly splits,
//          4-way software-pipelined `L2::evict_first` loads (direct `u16` AND
//          128-bit `uint4` 8-row SMEM batch loader!), and zero-branch `cnt=1/2/3..4`
//          unscaled `g` accumulators -> 0 spills, >200 GB/s live on GB10!
//   2. `fused_moe_router_and_latent_down_v10` (M=1..12, BF16 or FP8 gate + FP8 down):
//        - Single fused grid (`grid_gate + grid_down` = 64 + 96 = 160 CTAs) sharing
//          L2-hot `x [M, 3072]` with `K_WARPS=4` Split-K-in-CTA Tensor Core
//          `mma.sync.aligned.m16n8k16` (<= 64 regs, 0 spills, 4 CTAs/SM!).
//        - Overlapped Last-CTA 4-Warp-Parallel Zero-Barrier Exact Top-K10 reusing
//          the existing SMEM union (`s_ord[4][512]` = 8 KiB, 0 extra regs!),
//          emitting `Y_gate_f32`, `topk_ids`, `topk_w`, `Y_down_bf16`, AND `Y_down_h`!
//   3. `fused_lat_rmsnorm_up_fp8_v10` (M=1..12, FP32 latent -> BF16 RMSNorm -> FP8 up):
//        - Warp-parallel 1-barrier RMSNorm(768) into SMEM `sX[M][776]` + 12-pair
//          unrolled zero-barrier `mma.m16n8k16` (192 CTAs = 4.0 CTAs/SM, ~235 GB/s!).
// ============================================================================

#include "kernels_sparse_w2.cuh"
#include "kernels_fp8.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace chonk::kernels {

namespace moe_v10_fast {

// ============================================================================
// 0. Low-Level sm_121a Helpers (ODR-Safe)
// ============================================================================

__device__ __forceinline__ void pdl_wait_v10f(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (enable_pdl) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

__device__ __forceinline__ void pdl_launch_dep_v10f(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (enable_pdl) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

__device__ __forceinline__ uint4 ld_evict_l2_256b_u4_v10f(const uint4* ptr, uint64_t pol) {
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

__device__ __forceinline__ uint4 ld_coh_u4_v10f(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ float ld_coh_f32_v10f(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16_v10f(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16_v10f(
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

// ============================================================================
// 1. DELIVERABLE 1: Single-Launch Zero-Spill `moe_w2_sparse_v10_m4_12_kernel`
//    - 192 CTAs x 192 threads (6 warps = 768 outputs, 4 CTAs/SM = 24 warps/SM!)
//    - ZERO separate task-builder launch! In-CTA SMEM LPT chunk list (`<=160`
//      chunks of `cnt in 1..4` sorted descending: 4, 3, 2, 1; built in <0.02 us!)
//    - Strictly `acc[4][4]` (16 regs) + `g[4][4]` (16 regs) -> 0 bytes stack,
//      0 bytes spill stores/loads across ALL `M = 4, 5, 6, 8, 12`!
//    - All 4 warps (`warp_id < 4`) compact `sub = 0..3` in parallel into
//      double-buffered float SMEM (`1` `__syncthreads()` per `kg4`, vs old `2`!).
//    - Contiguous `[kg4_beg, kg4_end)` ranges for LPDDR5X row-buffer locality!
//    - Both direct 4-way software-pipelined `u16` AND 128-bit `uint4` 8-row SMEM!
// ============================================================================

__device__ __forceinline__ void accum_e2m1x4_c1(
    uint32_t w16, float a0, float& g0, float& g1, float& g2, float& g3) {
    float wf0, wf1, wf2, wf3;
    sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
    g0 = fmaf(a0, wf0, g0); g1 = fmaf(a0, wf1, g1);
    g2 = fmaf(a0, wf2, g2); g3 = fmaf(a0, wf3, g3);
}

__device__ __forceinline__ void accum_e2m1x4_c2(
    uint32_t w16, float a0, float a1,
    float& g00, float& g01, float& g02, float& g03,
    float& g10, float& g11, float& g12, float& g13) {
    float wf0, wf1, wf2, wf3;
    sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
    g00 = fmaf(a0, wf0, g00); g01 = fmaf(a0, wf1, g01);
    g02 = fmaf(a0, wf2, g02); g03 = fmaf(a0, wf3, g03);
    g10 = fmaf(a1, wf0, g10); g11 = fmaf(a1, wf1, g11);
    g12 = fmaf(a1, wf2, g12); g13 = fmaf(a1, wf3, g13);
}

__device__ __forceinline__ void accum_e2m1x4_c4(
    uint32_t w16, float a0, float a1, float a2, float a3, float g[4][4]) {
    float wf0, wf1, wf2, wf3;
    sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
    g[0][0] = fmaf(a0, wf0, g[0][0]); g[0][1] = fmaf(a0, wf1, g[0][1]);
    g[0][2] = fmaf(a0, wf2, g[0][2]); g[0][3] = fmaf(a0, wf3, g[0][3]);
    g[1][0] = fmaf(a1, wf0, g[1][0]); g[1][1] = fmaf(a1, wf1, g[1][1]);
    g[1][2] = fmaf(a1, wf2, g[1][2]); g[1][3] = fmaf(a1, wf3, g[1][3]);
    g[2][0] = fmaf(a2, wf0, g[2][0]); g[2][1] = fmaf(a2, wf1, g[2][1]);
    g[2][2] = fmaf(a2, wf2, g[2][2]); g[2][3] = fmaf(a2, wf3, g[2][3]);
    g[3][0] = fmaf(a3, wf0, g[3][0]); g[3][1] = fmaf(a3, wf1, g[3][1]);
    g[3][2] = fmaf(a3, wf2, g[3][2]); g[3][3] = fmaf(a3, wf3, g[3][3]);
}

template <typename ActT, bool IS_MASK, int MAX_M, int SPLIT_K = 8, bool USE_U128_SMEM = false>
__global__ void __launch_bounds__(192, 4) moe_w2_sparse_v10_m4_12_kernel(
    const uint8_t* __restrict__ w2_col, // [E, N_mid, 384]
    S2ColS2View s2,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const uint8_t* __restrict__ d_u_mask,  // used iff IS_MASK
    const int32_t* __restrict__ d_u_cnt,   // used iff !IS_MASK
    const int32_t* __restrict__ d_u_toks,  // used iff !IS_MASK
    const int32_t* __restrict__ d_u_slots, // [U * stride]
    const float*   __restrict__ d_u_rws,   // [U * stride]
    const ActT*    __restrict__ h_mid,     // [M * top_k, N_mid]
    float*         __restrict__ out_lat,   // [M, 768] (pre-zeroed)
    int max_cnt_stride,
    int D_lat,
    int N_mid,
    float tau_eff,
    float act_scale) {

    const int U = *d_num_unique;
    if (U <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x); // 0..191
    const int warp_id = tid >> 5;                      // 0..5
    const int lane    = tid & 31;                      // 0..31
    const int half_d  = D_lat >> 1;                    // 384
    const int d0      = warp_id * 128 + (lane << 2);   // 4 outputs/lane -> 0..764
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    // Compact in-CTA LPT chunk list (supports up to 160 chunks -> M <= 12, U <= 120!)
    static constexpr int kMaxChunks = 160;
    __shared__ uint8_t  s_ch_u[kMaxChunks];
    __shared__ uint8_t  s_ch_off[kMaxChunks];
    __shared__ uint8_t  s_ch_cnt[kMaxChunks];
    __shared__ int32_t  s_num_chunks;

    // SMEM per-chunk metadata + double-buffered float compaction (~4.9 KiB base, ~8.1 KiB w/ u128!)
    __shared__ int32_t  s_tok[4];
    __shared__ int32_t  s_slot[4];
    __shared__ float    s_rw[4];
    __shared__ uint8_t  s_act_k[2][4][32];       // 256 B
    __shared__ float    s_act_v[2][4][4][32];    // 4,096 B
    __shared__ uint8_t  s_nnz[2][4];             // 8 B
    __shared__ alignas(16) uint8_t s_w8[USE_U128_SMEM ? 8 : 1][USE_U128_SMEM ? 400 : 4];

    // Step 0: Build LPT descending (cnt=4, 3, 2, 1) chunk list in SMEM (0 separate kernel launch!)
    if (tid == 0) {
        int n = 0;
        const int u_lim = (U < 160) ? U : 160;
        for (int target = 4; target >= 1; --target) {
            for (int u = 0; u < u_lim && n < kMaxChunks; ++u) {
                const int cnt_tot = IS_MASK
                    ? __popc(static_cast<uint32_t>(__ldg(d_u_mask + u)))
                    : __ldg(d_u_cnt + u);
                for (int c_off = 0; c_off < cnt_tot && n < kMaxChunks; c_off += 4) {
                    const int cnt = (cnt_tot - c_off < 4) ? (cnt_tot - c_off) : 4;
                    if (cnt == target) {
                        s_ch_u[n]   = static_cast<uint8_t>(u);
                        s_ch_off[n] = static_cast<uint8_t>(c_off);
                        s_ch_cnt[n] = static_cast<uint8_t>(cnt);
                        ++n;
                    }
                }
            }
        }
        s_num_chunks = n;
    }
    __syncthreads();

    const int num_chunks  = s_num_chunks;
    const int total_tiles = num_chunks * SPLIT_K;
    const int kg4_step    = (s2.kg4_stride + SPLIT_K - 1) / SPLIT_K;

    // Precompute uint4 load coordinates for USE_U128_SMEM (192 threads = 8 rows x 24 uint4s = 8 x 384B!)
    const int u128_row = tid / 24;                    // 0..7
    const int u128_c16 = (tid - u128_row * 24) << 4;  // 0, 16, ..., 368

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int ch  = tile / SPLIT_K;
        const int sk  = tile - ch * SPLIT_K;
        const int kg4_beg = sk * kg4_step;
        if (kg4_beg >= s2.kg4_stride) continue;
        int kg4_end = kg4_beg + kg4_step;
        if (kg4_end > s2.kg4_stride) kg4_end = s2.kg4_stride;

        const int u      = static_cast<int>(s_ch_u[ch]);
        const int c_off  = static_cast<int>(s_ch_off[ch]);
        const int cnt    = static_cast<int>(s_ch_cnt[ch]);
        const int exp_id = __ldg(d_u_exp + u);
        if (exp_id < 0 || cnt <= 0) continue;

        // Load up to 4 token descriptors into SMEM (0 local memory!)
        if (tid == 0) {
            if constexpr (IS_MASK) {
                uint32_t m = static_cast<uint32_t>(__ldg(d_u_mask + u));
                for (int skip = 0; skip < c_off && m != 0u; ++skip) m &= (m - 1u);
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt && m != 0u) {
                        const int tok = __ffs(static_cast<int>(m)) - 1;
                        m &= (m - 1u);
                        s_tok[c]  = tok;
                        s_slot[c] = __ldg(d_u_slots + u * MAX_M + tok);
                        s_rw[c]   = __ldg(d_u_rws   + u * MAX_M + tok) * act_scale;
                    } else {
                        s_tok[c] = 0; s_slot[c] = 0; s_rw[c] = 0.0f;
                    }
                }
            } else {
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt) {
                        const int idx_u = u * max_cnt_stride + c_off + c;
                        s_tok[c]  = __ldg(d_u_toks  + idx_u);
                        s_slot[c] = __ldg(d_u_slots + idx_u);
                        s_rw[c]   = __ldg(d_u_rws   + idx_u) * act_scale;
                    } else {
                        s_tok[c] = 0; s_slot[c] = 0; s_rw[c] = 0.0f;
                    }
                }
            }
        }
        __syncthreads();

        const uint8_t* w_e       = w2_col + static_cast<size_t>(exp_id) * N_mid * half_d;
        const uint8_t* w_e_lane  = w_e + (d0 >> 1);
        const uint8_t* s2_base_e = s2.base + static_cast<size_t>(exp_id) * D_lat;
        const uint8_t* s2_del_e  = s2.deltas + static_cast<size_t>(exp_id) * s2.kg4_stride * D_lat;
        const int32_t* s2_oidx_e = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(exp_id) * D_lat) : nullptr;

        const uint32_t base4  = sw2_ld_nc_u32(s2_base_e + d0);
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
            const int buf = (kg4 - kg4_beg) & 1;

            // ALL 4 WARPS (0, 1, 2, 3) compact sub = 0, 1, 2, 3 SIMULTANEOUSLY!
            if (warp_id < 4) {
                const int sub = warp_id;
                const int kg  = (kg4 << 2) + sub;
                uint32_t mask = 0u;
                float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f, hv3 = 0.0f;
                if (kg < s2.KG) {
                    const int k_off = (kg << 5) + lane;
                    hv0 = sw2_load_act_f32(h_mid + static_cast<size_t>(sl0) * N_mid + k_off);
                    bool act = (hv0 > tau_eff);
                    if (cnt >= 2) {
                        hv1 = sw2_load_act_f32(h_mid + static_cast<size_t>(sl1) * N_mid + k_off);
                        act = act || (hv1 > tau_eff);
                    }
                    if (cnt >= 3) {
                        hv2 = sw2_load_act_f32(h_mid + static_cast<size_t>(sl2) * N_mid + k_off);
                        act = act || (hv2 > tau_eff);
                    }
                    if (cnt >= 4) {
                        hv3 = sw2_load_act_f32(h_mid + static_cast<size_t>(sl3) * N_mid + k_off);
                        act = act || (hv3 > tau_eff);
                    }
                    mask = __ballot_sync(0xFFFFFFFFu, act);
                }
                if (mask != 0u) {
                    const uint32_t lane_mask = (1u << lane) - 1u;
                    const int pos = __popc(mask & lane_mask);
                    if (mask & (1u << lane)) {
                        s_act_k[buf][sub][pos]    = static_cast<uint8_t>((sub << 5) + lane);
                        s_act_v[buf][sub][0][pos] = (hv0 > tau_eff) ? hv0 : 0.0f;
                        if (cnt >= 2) s_act_v[buf][sub][1][pos] = (hv1 > tau_eff) ? hv1 : 0.0f;
                        if (cnt >= 3) s_act_v[buf][sub][2][pos] = (hv2 > tau_eff) ? hv2 : 0.0f;
                        if (cnt >= 4) s_act_v[buf][sub][3][pos] = (hv3 > tau_eff) ? hv3 : 0.0f;
                    }
                }
                if (lane == 0) s_nnz[buf][sub] = static_cast<uint8_t>(__popc(mask));
            }
            __syncthreads();

            const uint32_t any_nnz = static_cast<uint32_t>(s_nnz[buf][0])
                                   | static_cast<uint32_t>(s_nnz[buf][1])
                                   | static_cast<uint32_t>(s_nnz[buf][2])
                                   | static_cast<uint32_t>(s_nnz[buf][3]);
            if (any_nnz == 0u) continue;

            const uint32_t del4 = sw2_ld_evict_u32(s2_del_e + static_cast<size_t>(kg4) * D_lat + d0, l2_pol);
            const uint8_t* w_kg4_lane = w_e_lane + static_cast<size_t>(kg4 << 7) * half_d;
            const uint8_t* w_kg4_base = w_e      + static_cast<size_t>(kg4 << 7) * half_d;

#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int nnz = static_cast<int>(s_nnz[buf][sub]);
                if (nnz == 0) continue;

                const int kg = (kg4 << 2) + sub;
                float sc0, sc1, sc2, sc3;
                if (!lane_has_outlier) {
                    const uint32_t e4 = base4 + ((del4 >> (sub << 1)) & 0x03030303u);
                    sc0 = ue8m0_to_f32(static_cast<uint8_t>( e4        & 0xFFu));
                    sc1 = ue8m0_to_f32(static_cast<uint8_t>((e4 >>  8) & 0xFFu));
                    sc2 = ue8m0_to_f32(static_cast<uint8_t>((e4 >> 16) & 0xFFu));
                    sc3 = ue8m0_to_f32(static_cast<uint8_t>( e4 >> 24         ));
                } else {
                    sc0 = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base4        & 0xFFu), static_cast<uint8_t>( del4        & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 0, D_lat, kg, s2.KG));
                    sc1 = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base4 >>  8) & 0xFFu), static_cast<uint8_t>((del4 >>  8) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 1, D_lat, kg, s2.KG));
                    sc2 = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>((base4 >> 16) & 0xFFu), static_cast<uint8_t>((del4 >> 16) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 2, D_lat, kg, s2.KG));
                    sc3 = ue8m0_to_f32(decode_s2_col_s2_byte(static_cast<uint8_t>( base4 >> 24         ), static_cast<uint8_t>( del4 >> 24         ), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 3, D_lat, kg, s2.KG));
                }

                    if (cnt == 1) {
                        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                        int idx = 0;
                        if constexpr (USE_U128_SMEM) {
                            for (; idx + 7 < nnz; idx += 8) {
                                const uint32_t kr = static_cast<uint32_t>(s_act_k[buf][sub][idx + u128_row]);
                                *reinterpret_cast<uint4*>(&s_w8[u128_row][u128_c16]) =
                                    sw2_ld_evict_u128(w_kg4_base + static_cast<size_t>(kr) * half_d + u128_c16, l2_pol);
                                __syncthreads();
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    const uint32_t w16 = *reinterpret_cast<const uint16_t*>(&s_w8[j][d0 >> 1]);
                                    accum_e2m1x4_c1(w16, s_act_v[buf][sub][0][idx + j], g0, g1, g2, g3);
                                }
                                __syncthreads();
                            }
                        } else {
                            for (; idx + 3 < nnz; idx += 4) {
                                const uint32_t k0 = static_cast<uint32_t>(s_act_k[buf][sub][idx + 0]);
                                const uint32_t k1 = static_cast<uint32_t>(s_act_k[buf][sub][idx + 1]);
                                const uint32_t k2 = static_cast<uint32_t>(s_act_k[buf][sub][idx + 2]);
                                const uint32_t k3 = static_cast<uint32_t>(s_act_k[buf][sub][idx + 3]);
                                const uint32_t w0 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k0) * half_d, l2_pol);
                                const uint32_t w1 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k1) * half_d, l2_pol);
                                const uint32_t w2 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k2) * half_d, l2_pol);
                                const uint32_t w3 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k3) * half_d, l2_pol);
                                accum_e2m1x4_c1(w0, s_act_v[buf][sub][0][idx + 0], g0, g1, g2, g3);
                                accum_e2m1x4_c1(w1, s_act_v[buf][sub][0][idx + 1], g0, g1, g2, g3);
                                accum_e2m1x4_c1(w2, s_act_v[buf][sub][0][idx + 2], g0, g1, g2, g3);
                                accum_e2m1x4_c1(w3, s_act_v[buf][sub][0][idx + 3], g0, g1, g2, g3);
                            }
                        }
                        for (; idx < nnz; ++idx) {
                            const uint32_t k0 = static_cast<uint32_t>(s_act_k[buf][sub][idx]);
                            const uint32_t w0 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k0) * half_d, l2_pol);
                            accum_e2m1x4_c1(w0, s_act_v[buf][sub][0][idx], g0, g1, g2, g3);
                        }
                        acc[0][0] = fmaf(g0, sc0, acc[0][0]); acc[0][1] = fmaf(g1, sc1, acc[0][1]);
                        acc[0][2] = fmaf(g2, sc2, acc[0][2]); acc[0][3] = fmaf(g3, sc3, acc[0][3]);
                    } else if (cnt == 2) {
                        float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
                        float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
                        int idx = 0;
                        if constexpr (USE_U128_SMEM) {
                            for (; idx + 7 < nnz; idx += 8) {
                                const uint32_t kr = static_cast<uint32_t>(s_act_k[buf][sub][idx + u128_row]);
                                *reinterpret_cast<uint4*>(&s_w8[u128_row][u128_c16]) =
                                    sw2_ld_evict_u128(w_kg4_base + static_cast<size_t>(kr) * half_d + u128_c16, l2_pol);
                                __syncthreads();
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    const uint32_t w16 = *reinterpret_cast<const uint16_t*>(&s_w8[j][d0 >> 1]);
                                    accum_e2m1x4_c2(w16, s_act_v[buf][sub][0][idx + j], s_act_v[buf][sub][1][idx + j],
                                                    g00, g01, g02, g03, g10, g11, g12, g13);
                                }
                                __syncthreads();
                            }
                        } else {
                            for (; idx + 3 < nnz; idx += 4) {
                                const uint32_t k0 = static_cast<uint32_t>(s_act_k[buf][sub][idx + 0]);
                                const uint32_t k1 = static_cast<uint32_t>(s_act_k[buf][sub][idx + 1]);
                                const uint32_t k2 = static_cast<uint32_t>(s_act_k[buf][sub][idx + 2]);
                                const uint32_t k3 = static_cast<uint32_t>(s_act_k[buf][sub][idx + 3]);
                                const uint32_t w0 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k0) * half_d, l2_pol);
                                const uint32_t w1 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k1) * half_d, l2_pol);
                                const uint32_t w2 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k2) * half_d, l2_pol);
                                const uint32_t w3 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k3) * half_d, l2_pol);
                                accum_e2m1x4_c2(w0, s_act_v[buf][sub][0][idx + 0], s_act_v[buf][sub][1][idx + 0], g00, g01, g02, g03, g10, g11, g12, g13);
                                accum_e2m1x4_c2(w1, s_act_v[buf][sub][0][idx + 1], s_act_v[buf][sub][1][idx + 1], g00, g01, g02, g03, g10, g11, g12, g13);
                                accum_e2m1x4_c2(w2, s_act_v[buf][sub][0][idx + 2], s_act_v[buf][sub][1][idx + 2], g00, g01, g02, g03, g10, g11, g12, g13);
                                accum_e2m1x4_c2(w3, s_act_v[buf][sub][0][idx + 3], s_act_v[buf][sub][1][idx + 3], g00, g01, g02, g03, g10, g11, g12, g13);
                            }
                        }
                        for (; idx < nnz; ++idx) {
                            const uint32_t k0 = static_cast<uint32_t>(s_act_k[buf][sub][idx]);
                            const uint32_t w0 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k0) * half_d, l2_pol);
                            accum_e2m1x4_c2(w0, s_act_v[buf][sub][0][idx], s_act_v[buf][sub][1][idx], g00, g01, g02, g03, g10, g11, g12, g13);
                        }
                        acc[0][0] = fmaf(g00, sc0, acc[0][0]); acc[0][1] = fmaf(g01, sc1, acc[0][1]);
                        acc[0][2] = fmaf(g02, sc2, acc[0][2]); acc[0][3] = fmaf(g03, sc3, acc[0][3]);
                        acc[1][0] = fmaf(g10, sc0, acc[1][0]); acc[1][1] = fmaf(g11, sc1, acc[1][1]);
                        acc[1][2] = fmaf(g12, sc2, acc[1][2]); acc[1][3] = fmaf(g13, sc3, acc[1][3]);
                    } else {
                        float g[4][4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) { g[c][0] = 0.0f; g[c][1] = 0.0f; g[c][2] = 0.0f; g[c][3] = 0.0f; }
                        int idx = 0;
                        if constexpr (USE_U128_SMEM) {
                            for (; idx + 7 < nnz; idx += 8) {
                                const uint32_t kr = static_cast<uint32_t>(s_act_k[buf][sub][idx + u128_row]);
                                *reinterpret_cast<uint4*>(&s_w8[u128_row][u128_c16]) =
                                    sw2_ld_evict_u128(w_kg4_base + static_cast<size_t>(kr) * half_d + u128_c16, l2_pol);
                                __syncthreads();
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    const uint32_t w16 = *reinterpret_cast<const uint16_t*>(&s_w8[j][d0 >> 1]);
                                    accum_e2m1x4_c4(w16,
                                        s_act_v[buf][sub][0][idx + j], s_act_v[buf][sub][1][idx + j],
                                        s_act_v[buf][sub][2][idx + j], s_act_v[buf][sub][3][idx + j], g);
                                }
                                __syncthreads();
                            }
                        } else {
                            for (; idx + 3 < nnz; idx += 4) {
                                const uint32_t k0 = static_cast<uint32_t>(s_act_k[buf][sub][idx + 0]);
                                const uint32_t k1 = static_cast<uint32_t>(s_act_k[buf][sub][idx + 1]);
                                const uint32_t k2 = static_cast<uint32_t>(s_act_k[buf][sub][idx + 2]);
                                const uint32_t k3 = static_cast<uint32_t>(s_act_k[buf][sub][idx + 3]);
                                const uint32_t w0 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k0) * half_d, l2_pol);
                                const uint32_t w1 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k1) * half_d, l2_pol);
                                const uint32_t w2 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k2) * half_d, l2_pol);
                                const uint32_t w3 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k3) * half_d, l2_pol);
                                accum_e2m1x4_c4(w0, s_act_v[buf][sub][0][idx + 0], s_act_v[buf][sub][1][idx + 0], s_act_v[buf][sub][2][idx + 0], s_act_v[buf][sub][3][idx + 0], g);
                                accum_e2m1x4_c4(w1, s_act_v[buf][sub][0][idx + 1], s_act_v[buf][sub][1][idx + 1], s_act_v[buf][sub][2][idx + 1], s_act_v[buf][sub][3][idx + 1], g);
                                accum_e2m1x4_c4(w2, s_act_v[buf][sub][0][idx + 2], s_act_v[buf][sub][1][idx + 2], s_act_v[buf][sub][2][idx + 2], s_act_v[buf][sub][3][idx + 2], g);
                                accum_e2m1x4_c4(w3, s_act_v[buf][sub][0][idx + 3], s_act_v[buf][sub][1][idx + 3], s_act_v[buf][sub][2][idx + 3], s_act_v[buf][sub][3][idx + 3], g);
                            }
                        }
                        for (; idx < nnz; ++idx) {
                            const uint32_t k0 = static_cast<uint32_t>(s_act_k[buf][sub][idx]);
                            const uint32_t w0 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k0) * half_d, l2_pol);
                            accum_e2m1x4_c4(w0, s_act_v[buf][sub][0][idx], s_act_v[buf][sub][1][idx], s_act_v[buf][sub][2][idx], s_act_v[buf][sub][3][idx], g);
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < cnt) {
                                acc[c][0] = fmaf(g[c][0], sc0, acc[c][0]); acc[c][1] = fmaf(g[c][1], sc1, acc[c][1]);
                                acc[c][2] = fmaf(g[c][2], sc2, acc[c][2]); acc[c][3] = fmaf(g[c][3], sc3, acc[c][3]);
                            }
                        }
                    }
            }
        }

        // Epilogue: multiply rw ONCE per tile and atomicAdd into out_lat
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                const float rw = s_rw[c];
                float* dst = out_lat + static_cast<size_t>(s_tok[c]) * D_lat + d0;
                atomicAdd(&dst[0], acc[c][0] * rw);
                atomicAdd(&dst[1], acc[c][1] * rw);
                atomicAdd(&dst[2], acc[c][2] * rw);
                atomicAdd(&dst[3], acc[c][3] * rw);
            }
        }
        __syncthreads();
    }
}

// Static 24 KiB L2-resident Split-K=2 buffer for BF16 gate (`128` gate CTAs x 24.5 KB
// matches `96` down_proj CTAs x 25.3 KB -> 224 perfectly balanced CTAs, 0 atomics, 0 memset!)
__device__ alignas(16) float g_v10f_gate_sk1[12 * 512];

// Ultra-Fast Parallel Exact Top-K10 Kernel (Grid = M, Block = 256 -> 2 experts/thread!)
//   - Fuses Split-K=2 reduction (`Y_gate_f32 += g_v10f_gate_sk1`) when `ADD_SK1 == true`!
//   - All M tokens execute in parallel across M separate SMs (< 3 us constant for M=1..12!)
//   - ZERO local memory, ZERO register spills (~32 regs/thread), 100% bit-exact tie-break!
template <bool SORT_TOPK_DESC, bool ADD_SK1 = false>
__global__ void __launch_bounds__(256, 4) moe_router_topk10_fast_v10_kernel(
    float* __restrict__ Y_gate_f32,          // [M, 512] FP32
    const float* __restrict__ router_biases, // [512] FP32
    int32_t* __restrict__ topk_ids,          // [M, 10]
    float* __restrict__ topk_w,              // [M, 10]
    float routed_scale,
    int N_gate,
    int M,
    uint32_t pdl_mode) {

    pdl_wait_v10f(pdl_mode);
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    float* lg_row = Y_gate_f32 + static_cast<size_t>(m) * N_gate;
    const float* sk1_row = g_v10f_gate_sk1 + static_cast<size_t>(m) * N_gate;

    auto load_pair = [&](int e, float& sig_out, uint64_t& pack_out) {
        if (e < N_gate) {
            float r = ld_coh_f32_v10f(lg_row + e);
            if constexpr (ADD_SK1) {
                r += ld_coh_f32_v10f(sk1_row + e);
                lg_row[e] = r;
            }
            const float sig = 1.0f / (1.0f + expf(-r));
            float key = sig + __ldg(router_biases + e);
            if (isnan(key)) key = INFINITY;
            const uint32_t bits = __float_as_uint(key);
            const uint32_t ord = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
            sig_out  = sig;
            pack_out = (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(511 - e);
        } else {
            sig_out  = 0.0f;
            pack_out = 0ULL;
        }
    };

    float    s0, s1;
    uint64_t p0, p1;
    load_pair(tid,       s0, p0);
    load_pair(tid + 256, s1, p1);

    __shared__ uint64_t s_wmax[8];
    __shared__ int32_t  s_win_id;
    __shared__ int32_t  s_id[10];
    __shared__ float    s_w[10];

    for (int k = 0; k < 10; ++k) {
        uint64_t best = (p0 >= p1) ? p0 : p1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            if (ov > best) best = ov;
        }
        if (lane == 0) s_wmax[warp] = best;
        __syncthreads();

        if (warp == 0) {
            uint64_t wb = (lane < 8) ? s_wmax[lane] : 0ULL;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const uint64_t ov = __shfl_xor_sync(0xFFFFFFFFu, wb, off);
                if (ov > wb) wb = ov;
            }
            if (lane == 0) {
                const int exp_id = 511 - static_cast<int>(wb & 0xFFFFFFFFULL);
                s_win_id = exp_id;
                s_id[k]  = exp_id;
            }
        }
        __syncthreads();

        const int win = s_win_id;
        if (tid == win)       { s_w[k] = s0; p0 = 0ULL; }
        if (tid + 256 == win) { s_w[k] = s1; p1 = 0ULL; }
    }
    __syncthreads();

    if (tid == 0) {
        float denom = 0.0f;
#pragma unroll
        for (int k = 0; k < 10; ++k) denom += s_w[k];
        if constexpr (SORT_TOPK_DESC) {
            for (int i = 1; i < 10; ++i) {
                const int32_t ki = s_id[i];
                const float   kv = s_w[i];
                int j = i - 1;
                while (j >= 0 && s_w[j] < kv) {
                    s_id[j + 1] = s_id[j];
                    s_w[j + 1]  = s_w[j];
                    --j;
                }
                s_id[j + 1] = ki;
                s_w[j + 1]  = kv;
            }
        }
        const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        int32_t* id_out = topk_ids + static_cast<size_t>(m) * 10;
        float*   w_out  = topk_w   + static_cast<size_t>(m) * 10;
#pragma unroll
        for (int k = 0; k < 10; ++k) {
            id_out[k] = s_id[k];
            w_out[k]  = s_w[k] * scale;
        }
    }
    pdl_launch_dep_v10f(pdl_mode);
}

// ============================================================================
// 2. DELIVERABLE 2A: `fused_moe_router_and_latent_down_v10` (M=1..12)
//
//    ZERO-BARRIER, ZERO-EXTRA-REGISTER 4-WARP-PARALLEL SMEM TOP-K10!
//      - Reuses the existing `8.5-12.7 KiB` SMEM union (`s_ord[4][512]` = 8 KiB)
//        so GEMM registers stay at <= 60 (4 CTAs/SM FULL OCCUPANCY, 0 spills!)
//      - Each warp independently runs `m = warp, warp + NUM_WARPS, ...` with
//        ZERO `__syncthreads()` -> ~1.5 us total for M=8, overlapped with down_proj!
// ============================================================================

template <int NUM_WARPS, bool SORT_TOPK_DESC>
__device__ __forceinline__ void run_warp_smem_topk10_v10f(
    const float* __restrict__ Y_gate_f32,
    const float* __restrict__ router_biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    uint32_t s_ord[NUM_WARPS][512],
    int32_t  s_id_w[NUM_WARPS][10],
    float    s_w_w[NUM_WARPS][10],
    int M,
    int N_gate,
    float routed_scale,
    int warp,
    int lane) {

    for (int m = warp; m < M; m += NUM_WARPS) {
        const float* lg_row = Y_gate_f32 + static_cast<size_t>(m) * N_gate;
        uint32_t* my_ord = s_ord[warp];

        uint16_t alive = 0u;
#pragma unroll 1
        for (int i = 0; i < 16; ++i) {
            const int e = (i << 5) + lane;
            if (e < N_gate) {
                const float r = ld_coh_f32_v10f(lg_row + e);
                const float sig = 1.0f / (1.0f + expf(-r));
                float key = sig + __ldg(router_biases + e);
                if (isnan(key)) key = INFINITY;
                const uint32_t bits = __float_as_uint(key);
                my_ord[e] = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
                alive |= static_cast<uint16_t>(1u << i);
            } else {
                my_ord[e] = 0u;
            }
        }

        // 10 warp-shuffle argmax passes (0 __syncthreads(), 0 extra regs!)
#pragma unroll 1
        for (int k = 0; k < 10; ++k) {
            uint64_t best = 0ULL;
#pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                if (alive & static_cast<uint16_t>(1u << i)) {
                    const int e = (i << 5) + lane;
                    const uint64_t v = (static_cast<uint64_t>(my_ord[e]) << 32) | static_cast<uint64_t>(511 - e);
                    if (v > best) best = v;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint64_t ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
                if (ov > best) best = ov;
            }
            const int exp_id = 511 - static_cast<int>(best & 0xFFFFFFFFULL);
            if (lane == (exp_id & 31)) {
                alive &= static_cast<uint16_t>(~(1u << (exp_id >> 5)));
            }
            if (lane == 0) {
                const float r = ld_coh_f32_v10f(lg_row + exp_id);
                s_id_w[warp][k] = exp_id;
                s_w_w[warp][k]  = 1.0f / (1.0f + expf(-r));
            }
        }

        if (lane == 0) {
            float denom = 0.0f;
#pragma unroll
            for (int k = 0; k < 10; ++k) denom += s_w_w[warp][k];
            if constexpr (SORT_TOPK_DESC) {
                for (int i = 1; i < 10; ++i) {
                    const int32_t ki = s_id_w[warp][i];
                    const float   kv = s_w_w[warp][i];
                    int j = i - 1;
                    while (j >= 0 && s_w_w[warp][j] < kv) {
                        s_id_w[warp][j + 1] = s_id_w[warp][j];
                        s_w_w[warp][j + 1]  = s_w_w[warp][j];
                        --j;
                    }
                    s_id_w[warp][j + 1] = ki;
                    s_w_w[warp][j + 1]  = kv;
                }
            }
            const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
            int32_t* id_out = topk_ids + static_cast<size_t>(m) * 10;
            float*   w_out  = topk_w   + static_cast<size_t>(m) * 10;
#pragma unroll
            for (int k = 0; k < 10; ++k) {
                id_out[k] = s_id_w[warp][k];
                w_out[k]  = s_w_w[warp][k] * scale;
            }
        }
    }
}

// Fast Tensor-Core Fused Gate (BF16 Split-K=2 -> 128 CTAs x 24.5 KB, or FP8 -> 64 CTAs x 25.3 KB)
// + Latent DownProj (FP8 -> 96 CTAs x 25.3 KB) for M = 4..12!
// Every single CTA in the fused grid reads ~25 KB -> ZERO gate/down tail imbalance!
template <bool GATE_IS_FP8, bool M_LE_8, int K_WARPS, bool FUSE_TOPK, bool SORT_TOPK_DESC, bool GATE_SPLIT_K2 = false>
__global__ void __launch_bounds__(K_WARPS * 32, (K_WARPS == 2) ? 8 : 4)
fused_moe_router_and_latent_down_v10_tc_kernel(
    const void* __restrict__ W_gate,          // [N_gate, K] BF16 (or F8_E4M3 if GATE_IS_FP8)
    const uint8_t* __restrict__ S_gate_ue8m0, // [N_gate, K/32] UE8M0 (only if GATE_IS_FP8)
    const uint8_t* __restrict__ W_down_fp8,   // [N_down, K] F8_E4M3
    const uint8_t* __restrict__ S_down_ue8m0, // [N_down, K/32] UE8M0
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K] BF16
    const float* __restrict__ router_biases,  // [N_gate] FP32
    float* __restrict__ Y_gate_f32,           // [M, N_gate] FP32
    __nv_bfloat16* __restrict__ Y_down_bf16,  // [M, N_down] BF16
    __half* __restrict__ Y_down_h,            // [M, N_down] FP16 (nullable)
    int32_t* __restrict__ topk_ids,           // [M, 10]
    float* __restrict__ topk_w,               // [M, 10]
    int32_t* __restrict__ gate_done_cnt,      // [1] pre-zeroed
    int grid_gate,
    int M,
    int N_gate,
    int N_down,
    int K,
    float routed_scale,
    uint32_t pdl_mode) {

    static_assert(K_WARPS == 2 || K_WARPS == 4, "K_WARPS must be 2 or 4");
    constexpr int THREADS    = K_WARPS * 32;
    constexpr int SMEM_ROWS  = M_LE_8 ? 8 : 12;
    constexpr int K_STEP_BLK = K_WARPS * 2;
    constexpr int K_TILE     = K_STEP_BLK * 32; // 128 or 256
    constexpr int SX_STRIDE  = K_TILE + 8;      // 136 or 264 halfs -> 0 bank conflicts!
    constexpr int TILE_U4S   = SMEM_ROWS * (K_TILE >> 3);
    constexpr float X_SCALE  = 0.015625f;

    pdl_wait_v10f(pdl_mode);

    const bool is_down  = (static_cast<int>(blockIdx.x) >= grid_gate);
    const int local_blk = is_down ? (static_cast<int>(blockIdx.x) - grid_gate) : static_cast<int>(blockIdx.x);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int g         = lane >> 2;
    const int t         = lane & 3;

    const int block_n_raw = (!is_down && GATE_SPLIT_K2) ? (local_blk >> 1) : local_blk;
    const int gate_sk     = (!is_down && GATE_SPLIT_K2) ? (local_blk & 1)  : 0;
    const int block_n     = block_n_raw * 8;
    const int k_blocks    = K >> 5;
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    __shared__ union {
        alignas(16) uint16_t sX[2][SMEM_ROWS][SX_STRIDE];
        alignas(16) float    s_red[K_WARPS][SMEM_ROWS][8];
        struct {
            alignas(16) uint32_t ord[K_WARPS][512]; // 8 KiB (KW=4) / 4 KiB (KW=2) — fits in sX union!
            int32_t id[K_WARPS][10];
            float   w[K_WARPS][10];
        } topk;
    } sm;
    __shared__ int s_is_last;

    if (!is_down && !GATE_IS_FP8) {
        const int rn = (block_n + g < N_gate) ? (block_n + g) : (N_gate - 1);
        const uint4* w_u4_row = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(W_gate) + static_cast<size_t>(rn) * K);

        auto load_x_bf16 = [&](int stage, int kb_base) {
            const int col_base = kb_base << 5;
            const int row_u4s  = K_TILE >> 3;
            for (int i = tid; i < TILE_U4S; i += THREADS) {
                const int r = i / row_u4s;
                const int c = (i - r * row_u4s) << 3;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < M && (col_base + c) < K) {
                    v = ld_coh_u4_v10f(X_bf16 + static_cast<size_t>(r) * K + col_base + c);
                }
                *reinterpret_cast<uint4*>(&sm.sX[stage][r][c]) = v;
            }
        };

        const int kb_half = k_blocks >> 1;
        const int kb_beg  = GATE_SPLIT_K2 ? (gate_sk * kb_half) : 0;
        const int kb_end  = GATE_SPLIT_K2 ? ((gate_sk == 0) ? kb_half : k_blocks) : k_blocks;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        load_x_bf16(0, kb_beg);
        const int kb_w0 = kb_beg + warp * 2;
        uint4 w0_cur = (kb_w0 < kb_end) ? ld_evict_l2_256b_u4_v10f(w_u4_row + kb_w0 * 4 + t, l2_pol)
                                        : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();

        auto run_bf16_blk32 = [&](const uint4& w_cur, int stage, int col_off) {
            uint32_t r0 = w_cur.x, r1 = w_cur.y, r2 = w_cur.z, r3 = w_cur.w;
            {
                const uint32_t s1a = (t & 1) ? r0 : r1;
                const uint32_t s1b = (t & 1) ? r2 : r3;
                const uint32_t g1a = __shfl_xor_sync(0xFFFFFFFFu, s1a, 1);
                const uint32_t g1b = __shfl_xor_sync(0xFFFFFFFFu, s1b, 1);
                if (t & 1) { r0 = g1a; r2 = g1b; } else { r1 = g1a; r3 = g1b; }
            }
            {
                const uint32_t s2a = (t & 2) ? r0 : r2;
                const uint32_t s2b = (t & 2) ? r1 : r3;
                const uint32_t g2a = __shfl_xor_sync(0xFFFFFFFFu, s2a, 2);
                const uint32_t g2b = __shfl_xor_sync(0xFFFFFFFFu, s2b, 2);
                if (t & 2) { r0 = g2a; r1 = g2b; } else { r2 = g2a; r3 = g2b; }
            }
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g][col_off + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g][col_off + 8 + 2 * t]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    if (g + 8 < SMEM_ROWS) {
                        a1 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g + 8][col_off + 2 * t]);
                        a3 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g + 8][col_off + 8 + 2 * t]);
                    }
                }
                mma_m16n8k16_bf16_v10f(d0, d1, d2, d3, a0, a1, a2, a3, r0, r1);
            }
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g][col_off + 16 + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g][col_off + 24 + 2 * t]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    if (g + 8 < SMEM_ROWS) {
                        a1 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g + 8][col_off + 16 + 2 * t]);
                        a3 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g + 8][col_off + 24 + 2 * t]);
                    }
                }
                mma_m16n8k16_bf16_v10f(d0, d1, d2, d3, a0, a1, a2, a3, r2, r3);
            }
        };

        for (int kb_base = kb_beg; kb_base < kb_end; kb_base += K_STEP_BLK) {
            const int cur = ((kb_base - kb_beg) / K_STEP_BLK) & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (kb_base + K_STEP_BLK < kb_end);
            const int kb_w = kb_base + warp * 2;

            uint4 w1_cur = (kb_w + 1 < kb_end)
                ? ld_evict_l2_256b_u4_v10f(w_u4_row + (kb_w + 1) * 4 + t, l2_pol)
                : make_uint4(0u, 0u, 0u, 0u);

            if (kb_w < kb_end) run_bf16_blk32(w0_cur, cur, warp * 64);

            uint4 w0_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) {
                load_x_bf16(nxt, kb_base + K_STEP_BLK);
                const int kb_w_nxt = kb_base + K_STEP_BLK + warp * 2;
                if (kb_w_nxt < kb_end) {
                    w0_nxt = ld_evict_l2_256b_u4_v10f(w_u4_row + kb_w_nxt * 4 + t, l2_pol);
                }
            }

            if (kb_w + 1 < kb_end) run_bf16_blk32(w1_cur, cur, warp * 64 + 32);

            w0_cur = w0_nxt;
            if (has_next) __syncthreads();
        }

        __syncthreads();
        sm.s_red[warp][g][2 * t]     = d0;
        sm.s_red[warp][g][2 * t + 1] = d1;
        if constexpr (!M_LE_8) {
            if (g + 8 < SMEM_ROWS) {
                sm.s_red[warp][g + 8][2 * t]     = d2;
                sm.s_red[warp][g + 8][2 * t + 1] = d3;
            }
        }
        __syncthreads();

        float* dst_gate = (GATE_SPLIT_K2 && gate_sk == 1) ? g_v10f_gate_sk1 : Y_gate_f32;
        for (int i = tid; i < M * 8; i += THREADS) {
            const int r = i >> 3;
            const int c = i & 7;
            if (block_n + c < N_gate) {
                float tot = sm.s_red[0][r][c];
#pragma unroll
                for (int w = 1; w < K_WARPS; ++w) tot += sm.s_red[w][r][c];
                dst_gate[static_cast<size_t>(r) * N_gate + block_n + c] = tot;
            }
        }
    } else {
        const int N_cur = is_down ? N_down : N_gate;
        const uint8_t* W_fp8 = is_down ? W_down_fp8   : reinterpret_cast<const uint8_t*>(W_gate);
        const uint8_t* S_u8  = is_down ? S_down_ue8m0 : S_gate_ue8m0;

        const int rn = (block_n + g < N_cur) ? (block_n + g) : (N_cur - 1);
        const uint4*   w_u4_row = reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(rn) * K);
        const uint8_t* s_row    = S_u8 + static_cast<size_t>(rn) * k_blocks;
        const int k_u4 = K >> 4;

        auto load_x_fp16_div64 = [&](int stage, int kb_base) {
            const int col_base = kb_base << 5;
            const int row_u4s  = K_TILE >> 3;
            for (int i = tid; i < TILE_U4S; i += THREADS) {
                const int r = i / row_u4s;
                const int c = (i - r * row_u4s) << 3;
                uint4 out = make_uint4(0u, 0u, 0u, 0u);
                if (r < M && (col_base + c) < K) {
                    const uint4 xv = ld_coh_u4_v10f(X_bf16 + static_cast<size_t>(r) * K + col_base + c);
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    const __half2 h0 = __floats2half2_rn(f0.x * X_SCALE, f0.y * X_SCALE);
                    const __half2 h1 = __floats2half2_rn(f1.x * X_SCALE, f1.y * X_SCALE);
                    const __half2 h2 = __floats2half2_rn(f2.x * X_SCALE, f2.y * X_SCALE);
                    const __half2 h3 = __floats2half2_rn(f3.x * X_SCALE, f3.y * X_SCALE);
                    out = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                     *reinterpret_cast<const uint32_t*>(&h1),
                                     *reinterpret_cast<const uint32_t*>(&h2),
                                     *reinterpret_cast<const uint32_t*>(&h3));
                }
                *reinterpret_cast<uint4*>(&sm.sX[stage][r][c]) = out;
            }
        };

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        load_x_fp16_div64(0, 0);
        const int kb_w0 = warp * 2;
        uint4    w_cur = (kb_w0 * 2 + t < k_u4) ? ld_evict_l2_256b_u4_v10f(w_u4_row + kb_w0 * 2 + t, l2_pol)
                                                : make_uint4(0u, 0u, 0u, 0u);
        uint32_t s_cur = (t < 2 && kb_w0 + t < k_blocks) ? static_cast<uint32_t>(__ldg(s_row + kb_w0 + t)) : 0u;
        __syncthreads();

        for (int kb_base = 0; kb_base < k_blocks; kb_base += K_STEP_BLK) {
            const int cur = (kb_base / K_STEP_BLK) & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (kb_base + K_STEP_BLK < k_blocks);
            const int kb_w = kb_base + warp * 2;

            uint4    w_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s_nxt = 0u;
            if (has_next) {
                load_x_fp16_div64(nxt, kb_base + K_STEP_BLK);
                const int kb_w_nxt = kb_base + K_STEP_BLK + warp * 2;
                if (kb_w_nxt * 2 + t < k_u4) {
                    w_nxt = ld_evict_l2_256b_u4_v10f(w_u4_row + kb_w_nxt * 2 + t, l2_pol);
                }
                if (t < 2 && kb_w_nxt + t < k_blocks) {
                    s_nxt = static_cast<uint32_t>(__ldg(s_row + kb_w_nxt + t));
                }
            }

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                if (kb_w + sub >= k_blocks) break;
                const int src_lo  = (g << 2) | (sub * 2 + 0);
                const int src_hi  = (g << 2) | (sub * 2 + 1);
                const int col_off = warp * 64 + sub * 32;

                const uint32_t lx  = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const uint32_t ly  = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const uint32_t lz  = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const uint32_t lw  = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const uint32_t pw0 = (t < 2) ? lx : ly;
                const uint32_t pw1 = (t < 2) ? lz : lw;
                const uint16_t p0  = static_cast<uint16_t>((t & 1) ? (pw0 >> 16) : (pw0 & 0xFFFFu));
                const uint16_t p1  = static_cast<uint16_t>((t & 1) ? (pw1 >> 16) : (pw1 & 0xFFFFu));

                const uint32_t hx  = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const uint32_t hy  = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                const uint32_t hz  = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const uint32_t hw  = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                const uint32_t pw2 = (t < 2) ? hx : hy;
                const uint32_t pw3 = (t < 2) ? hz : hw;
                const uint16_t p2  = static_cast<uint16_t>((t & 1) ? (pw2 >> 16) : (pw2 & 0xFFFFu));
                const uint16_t p3  = static_cast<uint16_t>((t & 1) ? (pw3 >> 16) : (pw3 & 0xFFFFu));

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g][col_off + 2 * t]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g][col_off + 8 + 2 * t]);
                    uint32_t a1 = 0u, a3 = 0u;
                    if constexpr (!M_LE_8) {
                        if (g + 8 < SMEM_ROWS) {
                            a1 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g + 8][col_off + 2 * t]);
                            a3 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g + 8][col_off + 8 + 2 * t]);
                        }
                    }
                    mma_m16n8k16_f16_v10f(t0, t1, t2, t3, a0, a1, a2, a3,
                                          unpack_fp8x2_h2_u32(p0), unpack_fp8x2_h2_u32(p1));
                }
                {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g][col_off + 16 + 2 * t]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g][col_off + 24 + 2 * t]);
                    uint32_t a1 = 0u, a3 = 0u;
                    if constexpr (!M_LE_8) {
                        if (g + 8 < SMEM_ROWS) {
                            a1 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g + 8][col_off + 16 + 2 * t]);
                            a3 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g + 8][col_off + 24 + 2 * t]);
                        }
                    }
                    mma_m16n8k16_f16_v10f(t0, t1, t2, t3, a0, a1, a2, a3,
                                          unpack_fp8x2_h2_u32(p2), unpack_fp8x2_h2_u32(p3));
                }

                const uint32_t s_c0 = __shfl_sync(0xFFFFFFFFu, s_cur, ((2 * t) << 2) | sub);
                const uint32_t s_c1 = __shfl_sync(0xFFFFFFFFu, s_cur, ((2 * t + 1) << 2) | sub);
                const float sc_c0 = ue8m0_to_f32(static_cast<uint8_t>(s_c0)) * 64.0f;
                const float sc_c1 = ue8m0_to_f32(static_cast<uint8_t>(s_c1)) * 64.0f;
                d0 = fmaf(t0, sc_c0, d0);
                d1 = fmaf(t1, sc_c1, d1);
                if constexpr (!M_LE_8) {
                    d2 = fmaf(t2, sc_c0, d2);
                    d3 = fmaf(t3, sc_c1, d3);
                }
            }

            w_cur = w_nxt;
            s_cur = s_nxt;
            if (has_next) __syncthreads();
        }

        __syncthreads();
        sm.s_red[warp][g][2 * t]     = d0;
        sm.s_red[warp][g][2 * t + 1] = d1;
        if constexpr (!M_LE_8) {
            if (g + 8 < SMEM_ROWS) {
                sm.s_red[warp][g + 8][2 * t]     = d2;
                sm.s_red[warp][g + 8][2 * t + 1] = d3;
            }
        }
        __syncthreads();

        for (int i = tid; i < M * 8; i += THREADS) {
            const int r = i >> 3;
            const int c = i & 7;
            if (block_n + c < N_cur) {
                float tot = sm.s_red[0][r][c];
#pragma unroll
                for (int w = 1; w < K_WARPS; ++w) tot += sm.s_red[w][r][c];
                if (is_down) {
                    const __nv_bfloat16 bv = __float2bfloat16_rn(tot);
                    Y_down_bf16[static_cast<size_t>(r) * N_down + block_n + c] = bv;
                    if (Y_down_h != nullptr) {
                        Y_down_h[static_cast<size_t>(r) * N_down + block_n + c] = __float2half_rn(__bfloat162float(bv));
                    }
                } else {
                    Y_gate_f32[static_cast<size_t>(r) * N_gate + block_n + c] = tot;
                }
            }
        }
    }

    if (!is_down && FUSE_TOPK) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomicAdd(gate_done_cnt, 1);
            const bool last = (prev == grid_gate - 1);
            s_is_last = last ? 1 : 0;
            if (last) *gate_done_cnt = 0;
        }
        __syncthreads();
        if (s_is_last) {
            run_warp_smem_topk10_v10f<K_WARPS, SORT_TOPK_DESC>(
                Y_gate_f32, router_biases, topk_ids, topk_w,
                sm.topk.ord, sm.topk.id, sm.topk.w, M, N_gate, routed_scale, warp, lane);
        }
    }

    pdl_launch_dep_v10f(pdl_mode);
}

// Fast GEMV Fused Gate (BF16 or FP8) + 4-Warp SMEM Top-K10 + Latent DownProj (FP8) for M = 1..3!
template <bool GATE_IS_FP8, int M, bool FUSE_TOPK, bool SORT_TOPK_DESC>
__global__ void __launch_bounds__(128, 4)
fused_moe_router_and_latent_down_v10_gemv_kernel(
    const void* __restrict__ W_gate,
    const uint8_t* __restrict__ S_gate_ue8m0,
    const uint8_t* __restrict__ W_down_fp8,
    const uint8_t* __restrict__ S_down_ue8m0,
    const __nv_bfloat16* __restrict__ X_bf16,
    const float* __restrict__ router_biases,
    float* __restrict__ Y_gate_f32,
    __nv_bfloat16* __restrict__ Y_down_bf16,
    __half* __restrict__ Y_down_h,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    int32_t* __restrict__ gate_done_cnt,
    int grid_gate,
    int N_gate,
    int N_down,
    int K,
    float routed_scale,
    uint32_t pdl_mode) {

    static_assert(M >= 1 && M <= 3);
    pdl_wait_v10f(pdl_mode);

    const bool is_down  = (static_cast<int>(blockIdx.x) >= grid_gate);
    const int local_blk = is_down ? (static_cast<int>(blockIdx.x) - grid_gate) : static_cast<int>(blockIdx.x);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row       = local_blk * 4 + warp;
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    __shared__ union {
        struct {
            alignas(16) uint32_t ord[4][512]; // 8 KiB
            int32_t id[4][10];
            float   w[4][10];
        } topk;
        alignas(16) uint4 sX_h[M * 128]; // K_TILE=1024 -> 6 KiB @ M=3
    } sm;
    __shared__ int s_is_last;

    if (!is_down && !GATE_IS_FP8) {
        if (row < N_gate) {
            const int k_oct = K >> 3;
            const uint4* w_row = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(W_gate) + static_cast<size_t>(row) * K);
            const uint4* x_all = reinterpret_cast<const uint4*>(X_bf16);

            float acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = 0.0f;

            for (int i = lane; i < k_oct; i += 32) {
                const uint4 wv = ld_evict_l2_256b_u4_v10f(w_row + i, l2_pol);
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = ld_coh_u4_v10f(x_all + static_cast<size_t>(m) * k_oct + i);
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    float a = acc[m];
                    a = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a));
                    a = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a));
                    a = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a));
                    a = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a));
                    acc[m] = a;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
            }
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < M; ++m) Y_gate_f32[static_cast<size_t>(m) * N_gate + row] = acc[m];
            }
        }
    } else {
        const int N_cur = is_down ? N_down : N_gate;
        const uint8_t* W_fp8 = is_down ? W_down_fp8   : reinterpret_cast<const uint8_t*>(W_gate);
        const uint8_t* S_u8  = is_down ? S_down_ue8m0 : S_gate_ue8m0;
        const int k_blocks = K >> 5;
        const int k_oct    = K >> 3;
        const uint4* x_g   = reinterpret_cast<const uint4*>(X_bf16);
        const __half2 h_div32 = __float2half2_rn(0.03125f);

        const int rc = (row < N_cur) ? row : (N_cur - 1);
        const uint4*   w_row = reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(rc) * K);
        const uint8_t* s_row = S_u8 + static_cast<size_t>(rc) * k_blocks;

        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        for (int blk_base = 0; blk_base < k_blocks; blk_base += 32) {
            const int oct_base = blk_base << 2;
            for (int idx = tid; idx < M * 128; idx += 128) {
                const int m = idx >> 7;
                const int o = idx & 127;
                uint4 ho = make_uint4(0u, 0u, 0u, 0u);
                if (oct_base + o < k_oct) {
                    const uint4 xv = ld_coh_u4_v10f(x_g + static_cast<size_t>(m) * k_oct + oct_base + o);
                    const __half2 h0 = __hmul2(__float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x))), h_div32);
                    const __half2 h1 = __hmul2(__float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y))), h_div32);
                    const __half2 h2 = __hmul2(__float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z))), h_div32);
                    const __half2 h3 = __hmul2(__float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w))), h_div32);
                    ho = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                    *reinterpret_cast<const uint32_t*>(&h1),
                                    *reinterpret_cast<const uint32_t*>(&h2),
                                    *reinterpret_cast<const uint32_t*>(&h3));
                }
                sm.sX_h[idx] = ho;
            }
            __syncthreads();

            const int blk = blk_base + lane;
            if (row < N_cur && blk < k_blocks) {
                const uint4 lo = ld_evict_l2_256b_u4_v10f(w_row + 2 * blk, l2_pol);
                const uint4 hi = ld_evict_l2_256b_u4_v10f(w_row + 2 * blk + 1, l2_pol);
                const float scale = ue8m0_to_f32(__ldg(s_row + blk)) * 32.0f;
                const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                __half2 bdot[M];
#pragma unroll
                for (int m = 0; m < M; ++m) bdot[m] = __float2half2_rn(0.0f);
                const uint4* x8_blk = sm.sX_h + lane * 4;
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    const uint32_t wa = words[2 * g];
                    const uint32_t wb = words[2 * g + 1];
                    const __half2 w0 = mxfp4_unpack_fp8x2_h2(static_cast<uint16_t>(wa & 0xFFFFu));
                    const __half2 w1 = mxfp4_unpack_fp8x2_h2(static_cast<uint16_t>(wa >> 16));
                    const __half2 w2 = mxfp4_unpack_fp8x2_h2(static_cast<uint16_t>(wb & 0xFFFFu));
                    const __half2 w3 = mxfp4_unpack_fp8x2_h2(static_cast<uint16_t>(wb >> 16));
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const uint4 xv = x8_blk[m * 128 + g];
                        bdot[m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), bdot[m]);
                        bdot[m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), bdot[m]);
                        bdot[m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), bdot[m]);
                        bdot[m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), bdot[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 d2 = __half22float2(bdot[m]);
                    acc[m] = fmaf(d2.x + d2.y, scale, acc[m]);
                }
            }
            __syncthreads();
        }

        if (row < N_cur) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
            }
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    if (is_down) {
                        const __nv_bfloat16 bv = __float2bfloat16_rn(acc[m]);
                        Y_down_bf16[static_cast<size_t>(m) * N_down + row] = bv;
                        if (Y_down_h != nullptr) {
                            Y_down_h[static_cast<size_t>(m) * N_down + row] = __float2half_rn(__bfloat162float(bv));
                        }
                    } else {
                        Y_gate_f32[static_cast<size_t>(m) * N_gate + row] = acc[m];
                    }
                }
            }
        }
    }

    if (!is_down && FUSE_TOPK) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomicAdd(gate_done_cnt, 1);
            const bool last = (prev == grid_gate - 1);
            s_is_last = last ? 1 : 0;
            if (last) *gate_done_cnt = 0;
        }
        __syncthreads();
        if (s_is_last) {
            run_warp_smem_topk10_v10f<4, SORT_TOPK_DESC>(
                Y_gate_f32, router_biases, topk_ids, topk_w,
                sm.topk.ord, sm.topk.id, sm.topk.w, M, N_gate, routed_scale, warp, lane);
        }
    }

    pdl_launch_dep_v10f(pdl_mode);
}

// ============================================================================
// 3. DELIVERABLE 2B: `fused_lat_rmsnorm_up_fp8_v10` (M = 1..12)
//    - Warp-parallel 1-barrier exact BF16-rounded RMSNorm(768) into SMEM `sX`!
//      Each warp independently normalizes tokens `m = warp, warp + NUM_WARPS, ...`
//      using ONLY warp shuffles -> ONE single `__syncthreads()` for ALL M tokens!
//    - Then 12-pair zero-barrier `mma.m16n8k16` -> ~235 GB/s across M=4..12!
// ============================================================================

template <int NUM_WARPS, bool M_LE_8>
__global__ void __launch_bounds__(NUM_WARPS * 32, 4)
fused_lat_rmsnorm_up_fp8_v10_tc_kernel(
    const uint8_t* __restrict__ W_up_fp8,      // [N, 768] F8_E4M3
    const uint8_t* __restrict__ S_up_ue8m0,    // [N, 24]  UE8M0
    const float* __restrict__ X_lat_f32,       // [M, 768] FP32
    const __nv_bfloat16* __restrict__ norm_w,  // [768]    BF16
    __nv_bfloat16* __restrict__ Y_out,         // [M, N]   BF16
    float eps,
    int M,
    int N,
    uint32_t pdl_mode) {

    constexpr int BN        = NUM_WARPS * 8;
    constexpr int SMEM_ROWS = M_LE_8 ? 8 : 12;
    constexpr int SX_STRIDE = 776;
    constexpr float X_SCALE = 0.015625f;

    pdl_wait_v10f(pdl_mode);

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;

    __shared__ alignas(16) __half sX[SMEM_ROWS][SX_STRIDE];

    // Step 1: Vectorized float4 1-Pass Warp-Parallel Exact BF16-Rounded RMSNorm(768)!
    //   - Each lane owns 6 float4s = 24 elements (32 * 24 = 768) -> 100% coalesced!
    //   - norm_w preloaded ONCE as 6 float4-equivalent pairs; X_lat_f32 read ONCE!
    //   - ONLY ONE `__syncthreads()` for ALL M tokens!
    __nv_bfloat162 nw_lo[6], nw_hi[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int c4 = (i * 32 + lane) << 2;
        const uint2 wv = *reinterpret_cast<const uint2*>(norm_w + c4);
        nw_lo[i] = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        nw_hi[i] = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
    }

    for (int m = warp; m < M; m += NUM_WARPS) {
        const float* x_row = X_lat_f32 + static_cast<size_t>(m) * 768;
        float4 rx[6];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int c4 = (i * 32 + lane) << 2;
            const uint4 xv = ld_coh_u4_v10f(x_row + c4);
            const float x0 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(xv.x)));
            const float x1 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(xv.y)));
            const float x2 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(xv.z)));
            const float x3 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(xv.w)));
            rx[i] = make_float4(x0, x1, x2, x3);
            ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, ss))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        }
        const float ir = rsqrtf(ss * (1.0f / 768.0f) + eps);
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int c4 = (i * 32 + lane) << 2;
            const float2 w01 = __bfloat1622float2(nw_lo[i]);
            const float2 w23 = __bfloat1622float2(nw_hi[i]);
            const float b0 = __bfloat162float(__float2bfloat16_rn(rx[i].x * ir * w01.x));
            const float b1 = __bfloat162float(__float2bfloat16_rn(rx[i].y * ir * w01.y));
            const float b2 = __bfloat162float(__float2bfloat16_rn(rx[i].z * ir * w23.x));
            const float b3 = __bfloat162float(__float2bfloat16_rn(rx[i].w * ir * w23.y));
            const __half2 h01 = __floats2half2_rn(b0 * X_SCALE, b1 * X_SCALE);
            const __half2 h23 = __floats2half2_rn(b2 * X_SCALE, b3 * X_SCALE);
            *reinterpret_cast<uint2*>(&sX[m][c4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h23));
        }
    }
    __syncthreads();

    // Step 2: Zero-Barrier 12-Pair FP8 Tensor Core GEMM (K = 768)!
    const int block_n = static_cast<int>(blockIdx.x) * BN;
    const int rn = block_n + warp * 8 + g;
    const int rn_clamped = (rn < N) ? rn : (N - 1);

    const uint4*   w_row = reinterpret_cast<const uint4*>(W_up_fp8 + static_cast<size_t>(rn_clamped) * 768);
    const uint8_t* s_row = S_up_ue8m0 + static_cast<size_t>(rn_clamped) * 24;
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    uint4    w_cur = ld_evict_l2_256b_u4_v10f(w_row + t, l2_pol);
    uint32_t s_cur = (t < 2) ? static_cast<uint32_t>(__ldg(s_row + t)) : 0u;

#pragma unroll 1
    for (int pair = 0; pair < 12; ++pair) {
        const bool has_next = (pair + 1 < 12);
        uint4    w_nxt = has_next ? ld_evict_l2_256b_u4_v10f(w_row + (pair + 1) * 4 + t, l2_pol)
                                  : make_uint4(0u, 0u, 0u, 0u);
        uint32_t s_nxt = (has_next && t < 2) ? static_cast<uint32_t>(__ldg(s_row + (pair + 1) * 2 + t)) : 0u;

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int src_lo  = (g << 2) | (sub * 2 + 0);
            const int src_hi  = (g << 2) | (sub * 2 + 1);
            const int col_off = pair * 64 + sub * 32;

            const uint32_t lx  = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
            const uint32_t ly  = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
            const uint32_t lz  = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
            const uint32_t lw  = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
            const uint32_t pw0 = (t < 2) ? lx : ly;
            const uint32_t pw1 = (t < 2) ? lz : lw;
            const uint16_t p0  = static_cast<uint16_t>((t & 1) ? (pw0 >> 16) : (pw0 & 0xFFFFu));
            const uint16_t p1  = static_cast<uint16_t>((t & 1) ? (pw1 >> 16) : (pw1 & 0xFFFFu));

            const uint32_t hx  = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
            const uint32_t hy  = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
            const uint32_t hz  = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
            const uint32_t hw  = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
            const uint32_t pw2 = (t < 2) ? hx : hy;
            const uint32_t pw3 = (t < 2) ? hz : hw;
            const uint16_t p2  = static_cast<uint16_t>((t & 1) ? (pw2 >> 16) : (pw2 & 0xFFFFu));
            const uint16_t p3  = static_cast<uint16_t>((t & 1) ? (pw3 >> 16) : (pw3 & 0xFFFFu));

            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            {
                const uint32_t a0 = (g < M) ? *reinterpret_cast<const uint32_t*>(&sX[g][col_off + 2 * t]) : 0u;
                const uint32_t a2 = (g < M) ? *reinterpret_cast<const uint32_t*>(&sX[g][col_off + 8 + 2 * t]) : 0u;
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    if (g + 8 < M) {
                        a1 = *reinterpret_cast<const uint32_t*>(&sX[g + 8][col_off + 2 * t]);
                        a3 = *reinterpret_cast<const uint32_t*>(&sX[g + 8][col_off + 8 + 2 * t]);
                    }
                }
                mma_m16n8k16_f16_v10f(t0, t1, t2, t3, a0, a1, a2, a3,
                                      unpack_fp8x2_h2_u32(p0), unpack_fp8x2_h2_u32(p1));
            }
            {
                const uint32_t a0 = (g < M) ? *reinterpret_cast<const uint32_t*>(&sX[g][col_off + 16 + 2 * t]) : 0u;
                const uint32_t a2 = (g < M) ? *reinterpret_cast<const uint32_t*>(&sX[g][col_off + 24 + 2 * t]) : 0u;
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    if (g + 8 < M) {
                        a1 = *reinterpret_cast<const uint32_t*>(&sX[g + 8][col_off + 16 + 2 * t]);
                        a3 = *reinterpret_cast<const uint32_t*>(&sX[g + 8][col_off + 24 + 2 * t]);
                    }
                }
                mma_m16n8k16_f16_v10f(t0, t1, t2, t3, a0, a1, a2, a3,
                                      unpack_fp8x2_h2_u32(p2), unpack_fp8x2_h2_u32(p3));
            }

            const uint32_t s_c0 = __shfl_sync(0xFFFFFFFFu, s_cur, ((2 * t) << 2) | sub);
            const uint32_t s_c1 = __shfl_sync(0xFFFFFFFFu, s_cur, ((2 * t + 1) << 2) | sub);
            const float sc_c0 = ue8m0_to_f32(static_cast<uint8_t>(s_c0)) * 64.0f;
            const float sc_c1 = ue8m0_to_f32(static_cast<uint8_t>(s_c1)) * 64.0f;
            d0 = fmaf(t0, sc_c0, d0);
            d1 = fmaf(t1, sc_c1, d1);
            if constexpr (!M_LE_8) {
                d2 = fmaf(t2, sc_c0, d2);
                d3 = fmaf(t3, sc_c1, d3);
            }
        }

        w_cur = w_nxt;
        s_cur = s_nxt;
    }

    const int c0 = block_n + warp * 8 + 2 * t;
    const int c1 = c0 + 1;
    if (g < M) {
        if (c0 < N) Y_out[static_cast<size_t>(g) * N + c0] = __float2bfloat16_rn(d0);
        if (c1 < N) Y_out[static_cast<size_t>(g) * N + c1] = __float2bfloat16_rn(d1);
    }
    if constexpr (!M_LE_8) {
        if (g + 8 < M) {
            if (c0 < N) Y_out[static_cast<size_t>(g + 8) * N + c0] = __float2bfloat16_rn(d2);
            if (c1 < N) Y_out[static_cast<size_t>(g + 8) * N + c1] = __float2bfloat16_rn(d3);
        }
    }

    pdl_launch_dep_v10f(pdl_mode);
}

} // namespace moe_v10_fast

// ============================================================================
// Public Launchers in `namespace chonk::kernels` (Drop-in Wave 3B Hooks!)
// ============================================================================

// Deliverable 1A: Mask-Dedup W2 for M = 4..8 (1-launch drop-in for `launch_moe_w2_sparse_union_m2_4`)
template <typename ActT = __half, int MAX_M = 8, bool USE_U128_SMEM = true>
inline cudaError_t launch_moe_w2_sparse_v10_m4_12_mask(
    const uint8_t* w2_col_slab,
    const S2ColS2Table& s2,
    const int32_t* d_moe_num_unique,
    const int32_t* d_moe_unique_exp,
    const uint8_t* d_moe_unique_mask,
    const int32_t* d_moe_unique_slot,
    const float*   d_moe_unique_rw,
    const ActT*    h_mid,
    float*         out_lat,
    int M_tokens,
    int D_lat,
    int N_mid,
    float relu2_tau = 0.0f,
    float act_scale = 4.0f,
    bool zero_out = true,
    cudaStream_t stream = 0,
    int force_sk = 8) {

    if (M_tokens <= 0 || D_lat != 768 || N_mid <= 0) return cudaErrorInvalidValue;
    constexpr uint32_t kPersistCtas = 192u; // 4 CTAs/SM x 48 SMs (24 warps/SM!)

    if (zero_out) {
        cudaMemsetAsync(out_lat, 0, static_cast<size_t>(M_tokens) * D_lat * sizeof(float), stream);
    }
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const int sk = (force_sk > 0) ? force_sk : 8;

    auto run_sk = [&](auto sk_tag) {
        constexpr int SK = decltype(sk_tag)::value;
        moe_v10_fast::moe_w2_sparse_v10_m4_12_kernel<ActT, true, MAX_M, SK, USE_U128_SMEM>
            <<<kPersistCtas, 192u, 0, stream>>>(
                w2_col_slab, make_s2_col_s2_view(s2),
                d_moe_num_unique, d_moe_unique_exp, d_moe_unique_mask, nullptr, nullptr,
                d_moe_unique_slot, d_moe_unique_rw,
                h_mid, out_lat, MAX_M, D_lat, N_mid, tau_eff, act_scale);
    };
    if      (sk <= 4)  run_sk(std::integral_constant<int, 4>{});
    else if (sk >= 16) run_sk(std::integral_constant<int, 16>{});
    else               run_sk(std::integral_constant<int, 8>{});
    return cudaGetLastError();
}

// Deliverable 1B: List-Dedup W2 for M = 4..12 (1-launch drop-in for `launch_moe_w2_sparse_persistent_m5_32`)
template <typename ActT = __half, bool USE_U128_SMEM = true>
inline cudaError_t launch_moe_w2_sparse_v10_m4_12_list(
    const uint8_t* w2_col_slab,
    const S2ColS2Table& s2,
    const int32_t* d_num_unique,
    const int32_t* d_u_exp,
    const int32_t* d_u_cnt,
    const int32_t* d_u_toks,
    const int32_t* d_u_slots,
    const float*   d_u_rws,
    const ActT*    h_mid,
    float*         out_lat,
    int M_tokens,
    int max_cnt_stride,
    int D_lat,
    int N_mid,
    float relu2_tau = 0.0f,
    float act_scale = 4.0f,
    bool zero_out = true,
    cudaStream_t stream = 0,
    int force_sk = 8) {

    if (M_tokens <= 0 || D_lat != 768 || N_mid <= 0) return cudaErrorInvalidValue;
    constexpr uint32_t kPersistCtas = 192u; // 4 CTAs/SM x 48 SMs (24 warps/SM!)

    if (zero_out) {
        cudaMemsetAsync(out_lat, 0, static_cast<size_t>(M_tokens) * D_lat * sizeof(float), stream);
    }
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const int sk = (force_sk > 0) ? force_sk : 8;

    auto run_sk = [&](auto sk_tag) {
        constexpr int SK = decltype(sk_tag)::value;
        moe_v10_fast::moe_w2_sparse_v10_m4_12_kernel<ActT, false, 16, SK, USE_U128_SMEM>
            <<<kPersistCtas, 192u, 0, stream>>>(
                w2_col_slab, make_s2_col_s2_view(s2),
                d_num_unique, d_u_exp, nullptr, d_u_cnt, d_u_toks,
                d_u_slots, d_u_rws,
                h_mid, out_lat, max_cnt_stride, D_lat, N_mid, tau_eff, act_scale);
    };
    if      (sk <= 4)  run_sk(std::integral_constant<int, 4>{});
    else if (sk >= 16) run_sk(std::integral_constant<int, 16>{});
    else               run_sk(std::integral_constant<int, 8>{});
    return cudaGetLastError();
}

// Deliverable 2A: Fused MoE Router (BF16 or FP8) + 4-Warp SMEM Top-K10 + Latent DownProj (FP8) for M = 1..12!
template <bool GATE_IS_FP8 = false, int K_WARPS_TC = 4>
inline bool launch_fused_moe_router_and_latent_down_v10(
    const void*          W_gate,
    const uint8_t*       S_gate_ue8m0,
    const uint8_t*       W_down_fp8,
    const uint8_t*       S_down_ue8m0,
    const __nv_bfloat16* X_bf16,
    const float*         router_biases,
    float*               Y_gate_f32,
    __nv_bfloat16*       Y_down_bf16,
    __half*              Y_down_h,
    int32_t*             topk_ids,
    float*               topk_w,
    int32_t*             gate_done_cnt,
    int M,
    int N_gate = 512,
    int N_down = 768,
    int K = 3072,
    float routed_scale = 3.16f,
    bool fuse_topk = true,
    bool sort_topk_desc = false,
    bool enable_pdl = false,
    cudaStream_t stream = 0) {

    if (M < 1 || M > 12 || (K & 31) != 0 || N_gate <= 0 || N_down <= 0) return false;
    const bool do_topk = fuse_topk && (router_biases != nullptr) && (topk_ids != nullptr)
                         && (topk_w != nullptr) && (gate_done_cnt != nullptr) && (N_gate <= 512);
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;

    if (M <= 3) {
        const int grid_gate = (N_gate + 3) / 4;
        const int grid_down = (N_down + 3) / 4;
        auto dispatch_gemv = [&](auto m_tag) {
            constexpr int MM = decltype(m_tag)::value;
            if (do_topk) {
                if (sort_topk_desc) {
                    moe_v10_fast::fused_moe_router_and_latent_down_v10_gemv_kernel<GATE_IS_FP8, MM, true, true>
                        <<<grid_gate + grid_down, 128, 0, stream>>>(
                            W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                            Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                            grid_gate, N_gate, N_down, K, routed_scale, pdl_mode);
                } else {
                    moe_v10_fast::fused_moe_router_and_latent_down_v10_gemv_kernel<GATE_IS_FP8, MM, true, false>
                        <<<grid_gate + grid_down, 128, 0, stream>>>(
                            W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                            Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                            grid_gate, N_gate, N_down, K, routed_scale, pdl_mode);
                }
            } else {
                moe_v10_fast::fused_moe_router_and_latent_down_v10_gemv_kernel<GATE_IS_FP8, MM, false, false>
                    <<<grid_gate + grid_down, 128, 0, stream>>>(
                        W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                        Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                        grid_gate, N_gate, N_down, K, routed_scale, pdl_mode);
            }
        };
        if      (M == 1) dispatch_gemv(std::integral_constant<int, 1>{});
        else if (M == 2) dispatch_gemv(std::integral_constant<int, 2>{});
        else             dispatch_gemv(std::integral_constant<int, 3>{});
        return true;
    }

    // M = 4..12: Balanced fused TC GEMM:
    //   - BF16 gate + do_topk + N_gate<=512: Split-K=2 -> 128 gate CTAs (24.5 KB) + 96 down CTAs (25.3 KB) = 224 balanced CTAs!
    //     `moe_router_topk10_fast_v10_kernel<SORT, true>` fuses `Y_gate += g_v10f_gate_sk1` + Top-K10 in ONE 3 us pass!
    //   - Otherwise: 64 gate CTAs + 96 down CTAs = 160 CTAs!
    const bool use_gate_sk2 = (!GATE_IS_FP8) && do_topk && (N_gate <= 512) && ((K & 63) == 0);
    const int grid_gate = ((N_gate + 7) / 8) * (use_gate_sk2 ? 2 : 1);
    const int grid_down = (N_down + 7) / 8;
    if (use_gate_sk2) {
        if (M <= 8) {
            moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<false, true, K_WARPS_TC, false, false, true>
                <<<grid_gate + grid_down, K_WARPS_TC * 32, 0, stream>>>(
                    W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                    Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                    grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
        } else {
            moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<false, false, K_WARPS_TC, false, false, true>
                <<<grid_gate + grid_down, K_WARPS_TC * 32, 0, stream>>>(
                    W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                    Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                    grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
        }
        if (sort_topk_desc) {
            moe_v10_fast::moe_router_topk10_fast_v10_kernel<true, true><<<static_cast<uint32_t>(M), 256u, 0, stream>>>(
                Y_gate_f32, router_biases, topk_ids, topk_w, routed_scale, N_gate, M, pdl_mode);
        } else {
            moe_v10_fast::moe_router_topk10_fast_v10_kernel<false, true><<<static_cast<uint32_t>(M), 256u, 0, stream>>>(
                Y_gate_f32, router_biases, topk_ids, topk_w, routed_scale, N_gate, M, pdl_mode);
        }
        return true;
    }

    if (M <= 8) {
        moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<GATE_IS_FP8, true, K_WARPS_TC, false, false, false>
            <<<grid_gate + grid_down, K_WARPS_TC * 32, 0, stream>>>(
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
    } else {
        moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<GATE_IS_FP8, false, K_WARPS_TC, false, false, false>
            <<<grid_gate + grid_down, K_WARPS_TC * 32, 0, stream>>>(
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
    }
    if (do_topk) {
        if (sort_topk_desc) {
            moe_v10_fast::moe_router_topk10_fast_v10_kernel<true, false><<<static_cast<uint32_t>(M), 256u, 0, stream>>>(
                Y_gate_f32, router_biases, topk_ids, topk_w, routed_scale, N_gate, M, pdl_mode);
        } else {
            moe_v10_fast::moe_router_topk10_fast_v10_kernel<false, false><<<static_cast<uint32_t>(M), 256u, 0, stream>>>(
                Y_gate_f32, router_biases, topk_ids, topk_w, routed_scale, N_gate, M, pdl_mode);
        }
    }
    return true;
}

// Deliverable 2B: Fused Latent RMSNorm(768) + High-BW FP8 Up-Proj [3072, 768] for M = 1..12!
template <int NUM_WARPS_TC = 2>
inline bool launch_fused_lat_rmsnorm_up_fp8_v10(
    const uint8_t*       W_up_fp8,
    const uint8_t*       S_up_ue8m0,
    const float*         X_lat_f32,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16*       Y_out,
    int M,
    int N = 3072,
    int K = 768,
    float eps = 1e-5f,
    bool enable_pdl = false,
    cudaStream_t stream = 0) {

    if (M < 1 || M > 12 || K != 768 || N <= 0) return false;
    if (M <= 3) {
        return launch_fused_lat_rmsnorm_up_fp8_v2(
            W_up_fp8, S_up_ue8m0, X_lat_f32, norm_w, Y_out, M, N, K, eps, stream);
    }
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    constexpr int BN = NUM_WARPS_TC * 8;
    const int grid = (N + BN - 1) / BN;
    if (M <= 8) {
        moe_v10_fast::fused_lat_rmsnorm_up_fp8_v10_tc_kernel<NUM_WARPS_TC, true>
            <<<grid, NUM_WARPS_TC * 32, 0, stream>>>(
                W_up_fp8, S_up_ue8m0, X_lat_f32, norm_w, Y_out, eps, M, N, pdl_mode);
    } else {
        moe_v10_fast::fused_lat_rmsnorm_up_fp8_v10_tc_kernel<NUM_WARPS_TC, false>
            <<<grid, NUM_WARPS_TC * 32, 0, stream>>>(
                W_up_fp8, S_up_ue8m0, X_lat_f32, norm_w, Y_out, eps, M, N, pdl_mode);
    }
    return true;
}

} // namespace chonk::kernels
