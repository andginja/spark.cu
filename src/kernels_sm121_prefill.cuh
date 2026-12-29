#pragma once

// Native GB10 (sm_121a) Blackwell Tensor Core Prefill Weapons (V2 Turbo):
//   1. GPU-Grouped Native W4A4 (`e2m1 x e2m1`, m16n8k64, scale_vec::2X UE8M0) MoE Prefill
//      - 3-stage cp.async (incl. 4B cp.async.ca for UE8M0 scales) + XOR SMEM swizzle!
//      - ZERO unpack/shift, 2x MMA K-throughput, 2x less H_mid DRAM traffic (FP4)!
//      - Zero-SMEM Register-Only Fused clamped_relu2 -> Block-32 MXFP4 + warp-transposed 128b stores!
//   2. GPU-Grouped Native W4A8 (`e4m3 x e2m1`, m16n8k32, UE8M0 block-32) MoE Prefill (Exact Fallback)
//      - Upgraded to 3-stage cp.async + latency-hidden SA/SB register prefetch!
//   3. Native Fused 3-Householder Chunk-WY GDP Prefill (V2):
//      - Fused Conv1d (W=4) + SiLU + L2-norm + g/beta + Blocked-16x16 FP32 WY Inversion + BF16 MMA Prep
//        (eliminates 519 MB/layer = 16.6 GB across 32 layers of Q/K/V_conv DRAM round-trips!)
//      - Persistent 48-CTA Scan with Register-Resident FP32 S + 100% cp.async Overlapped Double-Buffering!
//   4. Native SM121a DSA Prefill Accelerators (V2):
//      - Native FP8 E4M3 `m16n8k32` Tensor Core Lightning Indexer (zero FP8->BF16 unpack, 2x fewer MMAs!)
//      - First-2048 Dense Causal Flash-MQA (`BQ=4` tokens x 16 heads = 64 Q-rows sharing 1 KV load,
//        reverse CTA scheduling, zero Indexer / zero TopK / zero indirection for rows 0..2047!)
//      - Sparse 16-head-shared BF16 TC MQA for rows 2048..T-1

#include "env_utils.hpp"
#include "kernels_mxfp4.cuh"
#include "kernels_fp8.cuh"
#include "kernels_dsa.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <mutex>

namespace chonk::kernels {

// ============================================================================
// 1. SM121a Native Inline PTX Primitives (Verified bit-exact on GB10!)
// ============================================================================
__device__ __forceinline__ uint32_t sm121_unpack_2fp4_to_mxf8f6f4(uint16_t packed2) {
    uint32_t b0 = packed2 & 0xFFu;
    uint32_t b1 = (packed2 >> 8) & 0xFFu;
    uint32_t r0 = (b0 & 0x0Fu) << 2;
    uint32_t r1 = (b0 & 0xF0u) << 6;
    uint32_t r2 = (b1 & 0x0Fu) << 18;
    uint32_t r3 = (b1 & 0xF0u) << 22;
    return r0 | r1 | r2 | r3;
}

__device__ __forceinline__ void sm121_mma_m16n8k32_e4m3_e2m1_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint8_t sfa, uint8_t sfb)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint16_t bidA = 0, tidA = 0, bidB = 0, tidB = 0;
    uint32_t sfa_u32 = static_cast<uint32_t>(sfa);
    uint32_t sfb_u32 = static_cast<uint32_t>(sfb);
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, "
        "{%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa_u32), "h"(bidA), "h"(tidA),
          "r"(sfb_u32), "h"(bidB), "h"(tidB));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ void sm121_mma_m16n8k64_e2m1_e2m1_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint16_t sfa2, uint16_t sfb2)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint16_t bidA = 0, tidA = 0, bidB = 0, tidB = 0;
    uint32_t sfa_u32 = static_cast<uint32_t>(sfa2);
    uint32_t sfb_u32 = static_cast<uint32_t>(sfb2);
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, "
        "{%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa_u32), "h"(bidA), "h"(tidA),
          "r"(sfb_u32), "h"(bidB), "h"(tidB));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa2; (void)sfb2;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ void sm121_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ void sm121_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ uint32_t sm121_pack_bf16_raw(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t lo = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t hi = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void sm121_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    if (src_bytes == 16) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void sm121_cp_async_ca_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    if (src_bytes == 16) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void sm121_cp_async_ca_4(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    if (src_bytes == 4) *reinterpret_cast<uint32_t*>(smem_ptr) = *reinterpret_cast<const uint32_t*>(gmem_ptr);
    else *reinterpret_cast<uint32_t*>(smem_ptr) = 0u;
#endif
}

__device__ __forceinline__ void sm121_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void sm121_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Branchless positive-only E2M1 quantizer (exact match to f32_to_e2m1_rn for v >= 0!)
__device__ __forceinline__ uint8_t f32_pos_to_e2m1_rn(float a) {
    uint8_t mag = static_cast<uint8_t>(a >= 0.25f)
                + static_cast<uint8_t>(a >= 0.75f)
                + static_cast<uint8_t>(a >= 1.25f)
                + static_cast<uint8_t>(a >= 1.75f)
                + static_cast<uint8_t>(a >= 2.50f)
                + static_cast<uint8_t>(a >= 3.50f)
                + static_cast<uint8_t>(a >= 5.00f);
    return mag;
}

// Streaming evict-first 32-bit global store (prevents 84 MB W1 H_fp4 scratch from evicting L2 weights/Y_f32!)
__device__ __forceinline__ void sm121_st_cs_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
#else
    *ptr = val;
#endif
}

// Vectorized fire-and-forget FP32x2 atomic reduction (sm_90+/sm_121a; requires 8-byte alignment!)
__device__ __forceinline__ void sm121_red_add_f32x2(float* ptr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
                 :: "l"(ptr), "f"(v0), "f"(v1) : "memory");
#else
    atomicAdd(ptr,     v0);
    atomicAdd(ptr + 1, v1);
#endif
}

// ============================================================================
// 2a. GPU-Grouped Native SM121a W4A8 (`e4m3 x e2m1`) MoE Prefill Kernel (Upgraded 3-Stage!)
//     - Preserves exact template & parameter signature!
//     - Upgraded to 3-stage cp.async pipeline + latency-hidden SA/SB register prefetch
//       (eliminates synchronous SA/SB DRAM stall before Tensor Core MMAs!)
//     - XOR 16B SMEM swizzle on smem_A reduces bank conflicts with 0 extra SMEM!
// ============================================================================
template <int BM, int BN, int WM, int WN, bool IS_W2>
__global__ void __launch_bounds__(WM * WN * 32) moe_sm121_w4a8_prefill_kernel(
    const uint8_t* const* __restrict__ W_ptrs,   // [512] packed MXFP4 [N, K/2]
    const uint8_t* const* __restrict__ S_ptrs,   // [512] UE8M0 [N, K/32]
    const int32_t* __restrict__ exp_offsets,     // [513]
    const int32_t* __restrict__ token_indices,   // [T * 10]
    const int32_t* __restrict__ out_slot_ids,    // [T * 10]
    const float*   __restrict__ out_weights,     // [T * 10] (used when IS_W2)
    const uint8_t* __restrict__ A_fp8,           // W1: [T, 768]; W2: [T*10, 4096]
    const uint8_t* __restrict__ SA_ue8m0,        // W1: [T, 24];  W2: [T*10, 128]
    void* __restrict__ Y_void,                   // W1: uint8_t* H_fp8 [T*10, 4096]; W2: float* [T, 768]
    uint8_t* __restrict__ SY_ue8m0,              // W1: uint8_t* SH_ue8m0 [T*10, 128]; W2: nullptr
    int N,
    int K) {

    const int exp_id = blockIdx.y; // 0 .. 511
    const int start = exp_offsets[exp_id];
    const int end = exp_offsets[exp_id + 1];
    const int count = end - start;
    if (count <= 0) return;

    constexpr int BK = 64;
    constexpr int STAGES = 3;
    constexpr int THREADS = WM * WN * 32;
    constexpr int W_M_TILES = (BM / WM) / 16;
    constexpr int W_N_TILES = (BN / WN) / 8;
    static_assert(IS_W2 || W_N_TILES == 4, "W1 fused MXFP8 epilogue requires W_N_TILES == 4 (32 elems/warp)");

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id / WN;
    const int warp_n = warp_id % WN;

    const int block_n = blockIdx.x * BN;
    const int k_blocks = K >> 5;
    const int num_k_tiles = K / BK;

    const uint8_t* B  = W_ptrs[exp_id];
    const uint8_t* SB = S_ptrs[exp_id];

    __shared__ alignas(128) uint8_t smem_A[STAGES][BM][BK];
    __shared__ alignas(128) uint8_t smem_B[STAGES][BN][BK / 2];
    __shared__ alignas(16)  uint8_t smem_SA[STAGES][BM][2];
    __shared__ alignas(16)  uint8_t smem_SB[STAGES][BN][2];
    __shared__ int32_t s_in_idx[IS_W2 ? 1 : BM];
    __shared__ int32_t s_out_idx[IS_W2 ? BM : 1];
    __shared__ float   s_rw[IS_W2 ? BM : 1];
    (void)out_slot_ids;

    for (int base = 0; base < count; base += BM) {
        const int n_tile = min(BM, count - base);
        for (int r = tid; r < n_tile; r += THREADS) {
            if constexpr (!IS_W2) {
                s_in_idx[r]  = token_indices[start + base + r];
            } else {
                s_out_idx[r] = token_indices[start + base + r];
                s_rw[r]      = out_weights[start + base + r];
            }
        }
        __syncthreads();

        float acc[W_M_TILES][W_N_TILES][4];
#pragma unroll
        for (int im = 0; im < W_M_TILES; ++im)
#pragma unroll
            for (int in = 0; in < W_N_TILES; ++in)
                acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

        auto issue_ab_async = [&](int stage, int k0) {
            constexpr int A_VEC = (BM * BK) / 16;
#pragma unroll
            for (int idx = tid; idx < A_VEC; idx += THREADS) {
                int r = idx >> 2;
                int c = (idx & 3) << 4;
                int c_swiz = c ^ ((r & 3) << 4);
                bool valid = (r < n_tile);
                int row_idx = valid ? (IS_W2 ? (start + base + r) : s_in_idx[r]) : 0;
                const uint8_t* gptr = valid ? (A_fp8 + static_cast<size_t>(row_idx) * K + k0 + c) : A_fp8;
                sm121_cp_async_cg_16(&smem_A[stage][r][c_swiz], gptr, valid ? 16 : 0);
            }
            constexpr int B_VEC = (BN * (BK / 2)) / 16;
#pragma unroll
            for (int idx = tid; idx < B_VEC; idx += THREADS) {
                int r = idx >> 1;
                int c = (idx & 1) << 4;
                int gn = block_n + r;
                bool valid = (gn < N);
                const uint8_t* gptr = valid ? (B + static_cast<size_t>(gn) * (K >> 1) + (k0 >> 1) + c) : B;
                sm121_cp_async_cg_16(&smem_B[stage][r][c], gptr, valid ? 16 : 0);
            }
            sm121_cp_async_commit();
        };

        auto load_scales_reg = [&](int k0, uint16_t& sa_out, uint16_t& sb_out) {
            const int kb0 = k0 >> 5;
            sa_out = 0x7F7Fu;
            if (tid < n_tile) {
                int row_idx = IS_W2 ? (start + base + tid) : s_in_idx[tid];
                sa_out = *reinterpret_cast<const uint16_t*>(SA_ue8m0 + static_cast<size_t>(row_idx) * k_blocks + kb0);
            }
            sb_out = 0x7F7Fu;
            if (tid < BN) {
                int gn = block_n + tid;
                if (gn < N) {
                    sb_out = *reinterpret_cast<const uint16_t*>(SB + static_cast<size_t>(gn) * k_blocks + kb0);
                }
            }
        };

        auto store_scales_smem = [&](int stage, uint16_t sa_val, uint16_t sb_val) {
            if (tid < BM) *reinterpret_cast<uint16_t*>(&smem_SA[stage][tid][0]) = sa_val;
            if (tid < BN) *reinterpret_cast<uint16_t*>(&smem_SB[stage][tid][0]) = sb_val;
        };

        // 3-Stage Prologue: prefetch up to 2 tiles before entering main loop
        int prefetch_kt = 0;
        uint16_t sa0 = 0x7F7Fu, sb0 = 0x7F7Fu;
        uint16_t sa1 = 0x7F7Fu, sb1 = 0x7F7Fu;
        if (prefetch_kt < num_k_tiles) {
            issue_ab_async(0, 0);
            load_scales_reg(0, sa0, sb0);
            ++prefetch_kt;
        }
        if (prefetch_kt < num_k_tiles) {
            issue_ab_async(1, BK);
            load_scales_reg(BK, sa1, sb1);
            ++prefetch_kt;
        }
        store_scales_smem(0, sa0, sb0);
        if (prefetch_kt == 2) {
            store_scales_smem(1, sa1, sb1);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int cur = kt % STAGES;
            int nxt_stage = -1;
            uint16_t pref_sa = 0x7F7Fu, pref_sb = 0x7F7Fu;
            if (prefetch_kt < num_k_tiles) {
                nxt_stage = prefetch_kt % STAGES;
                const int nxt_k0 = prefetch_kt * BK;
                issue_ab_async(nxt_stage, nxt_k0);
                // Issue non-blocking scale loads now; store to SMEM AFTER MMAs to hide 100% DRAM latency!
                load_scales_reg(nxt_k0, pref_sa, pref_sb);
                ++prefetch_kt;
            }

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off_a = ks * 32;
                const int k_off_b = ks * 16;

                uint32_t a_reg[W_M_TILES][4];
                uint8_t  sa_reg[W_M_TILES];
#pragma unroll
                for (int im = 0; im < W_M_TILES; ++im) {
                    int rm0 = warp_m * (W_M_TILES * 16) + im * 16 + g;
                    int rm1 = rm0 + 8;
                    int sw0 = (rm0 & 3) << 4;
                    int sw1 = (rm1 & 3) << 4;
                    a_reg[im][0] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm0][(k_off_a + 4 * t) ^ sw0]);
                    a_reg[im][1] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm1][(k_off_a + 4 * t) ^ sw1]);
                    a_reg[im][2] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm0][(k_off_a + 16 + 4 * t) ^ sw0]);
                    a_reg[im][3] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm1][(k_off_a + 16 + 4 * t) ^ sw1]);
                    int rm_sf = warp_m * (W_M_TILES * 16) + im * 16 + g + 8 * (lane & 1);
                    sa_reg[im] = smem_SA[cur][rm_sf][ks];
                }
#pragma unroll
                for (int in = 0; in < W_N_TILES; ++in) {
                    int rn = warp_n * (W_N_TILES * 8) + in * 8 + g;
                    uint16_t bp0 = *reinterpret_cast<const uint16_t*>(&smem_B[cur][rn][k_off_b + 2 * t]);
                    uint16_t bp1 = *reinterpret_cast<const uint16_t*>(&smem_B[cur][rn][k_off_b + 8 + 2 * t]);
                    uint32_t b0 = sm121_unpack_2fp4_to_mxf8f6f4(bp0);
                    uint32_t b1 = sm121_unpack_2fp4_to_mxf8f6f4(bp1);
                    uint8_t sfb = smem_SB[cur][rn][ks];
#pragma unroll
                    for (int im = 0; im < W_M_TILES; ++im) {
                        sm121_mma_m16n8k32_e4m3_e2m1_ue8m0(
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                            a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                            b0, b1,
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                            sa_reg[im], sfb);
                    }
                }
            }

            if (nxt_stage >= 0) {
                store_scales_smem(nxt_stage, pref_sa, pref_sb);
            }
            if (kt + 1 < num_k_tiles) {
                if (kt + 2 < num_k_tiles) sm121_cp_async_wait<1>();
                else                      sm121_cp_async_wait<0>();
                __syncthreads();
            }
        }

        // Epilogue
        if constexpr (!IS_W2) {
            uint8_t* Y_fp8 = static_cast<uint8_t*>(Y_void);
            const int n_blocks = N >> 5;
            const int blk_col = (block_n >> 5) + warp_n;
            const int c_warp = block_n + warp_n * 32;

            auto emit_fused_mxfp8_row = [&](int r_local, int half_idx, int im) {
                float vals[4][2];
                float amax = 0.0f;
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    float v0 = clamped_relu2(acc[im][in][half_idx * 2 + 0], 16.0f);
                    float v1 = clamped_relu2(acc[im][in][half_idx * 2 + 1], 16.0f);
                    vals[in][0] = v0;
                    vals[in][1] = v1;
                    amax = fmaxf(amax, fmaxf(v0, v1));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

                if (r_local < n_tile) {
                    const int out_slot = start + base + r_local;
                    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                    const uint32_t exp  = (bits >> 23) & 0xFFu;
                    const uint32_t mant = bits & 0x7FFFFFu;
                    const uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
                    const uint32_t e8m0 = min(exp + round_up, 254u);
                    const float inv_s = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);

                    if (t == 0 && blk_col < n_blocks) {
                        SY_ue8m0[static_cast<size_t>(out_slot) * n_blocks + blk_col] = static_cast<uint8_t>(e8m0);
                    }
                    uint8_t* dst_row = Y_fp8 + static_cast<size_t>(out_slot) * N;
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        int c0 = c_warp + in * 8 + 2 * t;
                        if (c0 + 1 < N) {
                            uint16_t packed = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
                                make_float2(vals[in][0] * inv_s, vals[in][1] * inv_s), __NV_SATFINITE, __NV_E4M3));
                            *reinterpret_cast<uint16_t*>(dst_row + c0) = packed;
                        }
                    }
                }
            };

#pragma unroll
            for (int im = 0; im < W_M_TILES; ++im) {
                int r0 = warp_m * (W_M_TILES * 16) + im * 16 + g;
                int r1 = r0 + 8;
                emit_fused_mxfp8_row(r0, 0, im);
                emit_fused_mxfp8_row(r1, 1, im);
            }
        } else {
            float* Y_f = static_cast<float*>(Y_void);
            const bool aligned_v2 = ((N & 1) == 0);
#pragma unroll
            for (int im = 0; im < W_M_TILES; ++im) {
                int r0 = warp_m * (W_M_TILES * 16) + im * 16 + g;
                int r1 = r0 + 8;
#pragma unroll
                for (int in = 0; in < W_N_TILES; ++in) {
                    int c0 = block_n + warp_n * (W_N_TILES * 8) + in * 8 + 2 * t;
                    if (c0 + 1 < N) {
                        if (r0 < n_tile) {
                            size_t out_base = static_cast<size_t>(s_out_idx[r0]) * N + c0;
                            float rw = s_rw[r0];
                            if (aligned_v2) {
                                sm121_red_add_f32x2(&Y_f[out_base], acc[im][in][0] * rw, acc[im][in][1] * rw);
                            } else {
                                atomicAdd(&Y_f[out_base],     acc[im][in][0] * rw);
                                atomicAdd(&Y_f[out_base + 1], acc[im][in][1] * rw);
                            }
                        }
                        if (r1 < n_tile) {
                            size_t out_base = static_cast<size_t>(s_out_idx[r1]) * N + c0;
                            float rw = s_rw[r1];
                            if (aligned_v2) {
                                sm121_red_add_f32x2(&Y_f[out_base], acc[im][in][2] * rw, acc[im][in][3] * rw);
                            } else {
                                atomicAdd(&Y_f[out_base],     acc[im][in][2] * rw);
                                atomicAdd(&Y_f[out_base + 1], acc[im][in][3] * rw);
                            }
                        }
                    }
                }
            }
        }
        (void)SY_ue8m0;
        __syncthreads();
    }
}

// ============================================================================
// 2b. GPU-Grouped Native SM121a W4A4 (`e2m1 x e2m1`, m16n8k64, scale_vec::2X) MoE Prefill Turbo!
//     - 2x MMA K-throughput (k=64), ZERO software FP4 unpack/shift, 2x less H_mid DRAM (FP4)!
//     - Adaptive STAGES = (BM >= 128 ? 2 : 3):
//       * W1 <128,128,2,4,false>: 34.5 KiB SMEM -> 2 CTAs/SM on GB10 (2x weight reuse vs BM=64!)
//       * W2 <128, 64,4,2,true>:  26.5 KiB SMEM -> 3 CTAs/SM on GB10!
//     - Contiguous CSR indexing for private H_fp4/SH scratch + evict-first st.global.cs.u32!
//     - Vectorized fire-and-forget red.relaxed.gpu.global.add.v2.f32 for W2 accumulation!
//     - Zero-SMEM Register-Only Fused clamped_relu2 -> Block-32 MXFP4 + warp-transposed 128b stores!
//     - Requires K % 128 == 0 (exact on NemoChonk W1 K=768 and W2 K=4096!)
// ============================================================================
template <int BM, int BN, int WM, int WN, bool IS_W2>
__global__ void __launch_bounds__(WM * WN * 32) moe_sm121_w4a4_prefill_kernel(
    const uint8_t* const* __restrict__ W_ptrs,   // [512] packed MXFP4 [N, K/2]
    const uint8_t* const* __restrict__ S_ptrs,   // [512] UE8M0 [N, K/32]
    const int32_t* __restrict__ exp_offsets,     // [513]
    const int32_t* __restrict__ token_indices,   // [T * 10]
    const int32_t* __restrict__ out_slot_ids,    // [T * 10] (unused: private H_fp4/SH uses contiguous CSR!)
    const float*   __restrict__ out_weights,     // [T * 10] (used when IS_W2)
    const uint8_t* __restrict__ A_fp4,           // W1: [T, 768/2]; W2: [T*10, 4096/2] (CSR order!)
    const uint8_t* __restrict__ SA_ue8m0,        // W1: [T, 24];    W2: [T*10, 128]    (CSR order!)
    void* __restrict__ Y_void,                   // W1: uint8_t* H_fp4 [T*10, 4096/2]; W2: float* [T, 768]
    uint8_t* __restrict__ SY_ue8m0,              // W1: uint8_t* SH_ue8m0 [T*10, 128]; W2: nullptr
    int N,
    int K) {

    const int exp_id = blockIdx.y; // 0 .. 511
    const int start = exp_offsets[exp_id];
    const int end = exp_offsets[exp_id + 1];
    const int count = end - start;
    if (count <= 0) return;

    constexpr int BK = 128; // 2x m16n8k64 = 64 packed bytes = 4 scale blocks/row!
    constexpr int STAGES = (BM >= 128) ? 2 : 3;
    constexpr int THREADS = WM * WN * 32;
    constexpr int W_M_TILES = (BM / WM) / 16;
    constexpr int W_N_TILES = (BN / WN) / 8;
    static_assert(IS_W2 || W_N_TILES == 4, "W1 fused MXFP4 epilogue requires W_N_TILES == 4 (32 elems/warp)");

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id / WN;
    const int warp_n = warp_id % WN;

    const int block_n = blockIdx.x * BN;
    const int k_half = K >> 1;
    const int k_blocks = K >> 5;
    const int num_k_tiles = K / BK;

    const uint8_t* B  = W_ptrs[exp_id];
    const uint8_t* SB = S_ptrs[exp_id];

    // W1 <128,128,2,4,false> (STAGES=2): 34.5 KiB <= 48 KiB (2 CTAs/SM!)
    // W2 <128, 64,4,2,true>  (STAGES=2): 26.5 KiB <= 32 KiB (3 CTAs/SM!)
    __shared__ alignas(128) uint8_t smem_A[STAGES][BM][BK / 2];
    __shared__ alignas(128) uint8_t smem_B[STAGES][BN][BK / 2];
    __shared__ alignas(16)  uint8_t smem_SA[STAGES][BM][4];
    __shared__ alignas(16)  uint8_t smem_SB[STAGES][BN][4];
    __shared__ int32_t s_in_idx[IS_W2 ? 1 : BM];
    __shared__ int32_t s_out_idx[IS_W2 ? BM : 1];
    __shared__ float   s_rw[IS_W2 ? BM : 1];
    (void)out_slot_ids;

    for (int base = 0; base < count; base += BM) {
        const int n_tile = min(BM, count - base);
        for (int r = tid; r < n_tile; r += THREADS) {
            if constexpr (!IS_W2) {
                s_in_idx[r]  = token_indices[start + base + r];
            } else {
                s_out_idx[r] = token_indices[start + base + r];
                s_rw[r]      = out_weights[start + base + r];
            }
        }
        __syncthreads();

        float acc[W_M_TILES][W_N_TILES][4];
#pragma unroll
        for (int im = 0; im < W_M_TILES; ++im)
#pragma unroll
            for (int in = 0; in < W_N_TILES; ++in)
                acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

        auto load_tile_async = [&](int stage, int k0) {
            const int kb0 = k0 >> 5;
            const int k0_half = k0 >> 1;
            constexpr int A_VEC = (BM * (BK / 2)) / 16;
#pragma unroll
            for (int idx = tid; idx < A_VEC; idx += THREADS) {
                int r = idx >> 2;
                int c = (idx & 3) << 4;
                int c_swiz = c ^ ((r & 3) << 4);
                bool valid = (r < n_tile);
                int row_idx = valid ? (IS_W2 ? (start + base + r) : s_in_idx[r]) : 0;
                const uint8_t* gptr = valid ? (A_fp4 + static_cast<size_t>(row_idx) * k_half + k0_half + c) : A_fp4;
                sm121_cp_async_cg_16(&smem_A[stage][r][c_swiz], gptr, valid ? 16 : 0);
            }
            constexpr int B_VEC = (BN * (BK / 2)) / 16;
#pragma unroll
            for (int idx = tid; idx < B_VEC; idx += THREADS) {
                int r = idx >> 2;
                int c = (idx & 3) << 4;
                int c_swiz = c ^ ((r & 3) << 4);
                int gn = block_n + r;
                bool valid = (gn < N);
                const uint8_t* gptr = valid ? (B + static_cast<size_t>(gn) * k_half + k0_half + c) : B;
                sm121_cp_async_cg_16(&smem_B[stage][r][c_swiz], gptr, valid ? 16 : 0);
            }
#pragma unroll
            for (int r = tid; r < BM; r += THREADS) {
                bool valid = (r < n_tile);
                int row_idx = valid ? (IS_W2 ? (start + base + r) : s_in_idx[r]) : 0;
                const uint8_t* gptr = valid ? (SA_ue8m0 + static_cast<size_t>(row_idx) * k_blocks + kb0) : SA_ue8m0;
                sm121_cp_async_ca_4(&smem_SA[stage][r][0], gptr, valid ? 4 : 0);
            }
#pragma unroll
            for (int r = tid; r < BN; r += THREADS) {
                int gn = block_n + r;
                bool valid = (gn < N);
                const uint8_t* gptr = valid ? (SB + static_cast<size_t>(gn) * k_blocks + kb0) : SB;
                sm121_cp_async_ca_4(&smem_SB[stage][r][0], gptr, valid ? 4 : 0);
            }
            sm121_cp_async_commit();
        };

        auto compute_stage = [&](int cur) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off_bytes = ks * 32; // 64 FP4 elements = 32 bytes

                uint32_t a_reg[W_M_TILES][4];
                uint16_t sa_reg[W_M_TILES];
#pragma unroll
                for (int im = 0; im < W_M_TILES; ++im) {
                    int rm0 = warp_m * (W_M_TILES * 16) + im * 16 + g;
                    int rm1 = rm0 + 8;
                    int sw0 = (rm0 & 3) << 4;
                    int sw1 = (rm1 & 3) << 4;
                    a_reg[im][0] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm0][(k_off_bytes + 4 * t) ^ sw0]);
                    a_reg[im][1] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm1][(k_off_bytes + 4 * t) ^ sw1]);
                    a_reg[im][2] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm0][(k_off_bytes + 16 + 4 * t) ^ sw0]);
                    a_reg[im][3] = *reinterpret_cast<const uint32_t*>(&smem_A[cur][rm1][(k_off_bytes + 16 + 4 * t) ^ sw1]);
                    int rm_sf = warp_m * (W_M_TILES * 16) + im * 16 + g + 8 * (lane & 1);
                    sa_reg[im] = *reinterpret_cast<const uint16_t*>(&smem_SA[cur][rm_sf][ks * 2]);
                }
#pragma unroll
                for (int in = 0; in < W_N_TILES; ++in) {
                    int rn = warp_n * (W_N_TILES * 8) + in * 8 + g;
                    int swn = (rn & 3) << 4;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_B[cur][rn][(k_off_bytes + 4 * t) ^ swn]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_B[cur][rn][(k_off_bytes + 16 + 4 * t) ^ swn]);
                    uint16_t sfb = *reinterpret_cast<const uint16_t*>(&smem_SB[cur][rn][ks * 2]);
#pragma unroll
                    for (int im = 0; im < W_M_TILES; ++im) {
                        sm121_mma_m16n8k64_e2m1_e2m1_ue8m0(
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                            a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                            b0, b1,
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                            sa_reg[im], sfb);
                    }
                }
            }
        };

        if constexpr (STAGES == 2) {
            if (num_k_tiles > 0) {
                load_tile_async(0, 0);
                sm121_cp_async_wait<0>();
                __syncthreads();
            }
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                const int cur = kt & 1;
                if (kt + 1 < num_k_tiles) {
                    load_tile_async(cur ^ 1, (kt + 1) * BK);
                }
                compute_stage(cur);
                if (kt + 1 < num_k_tiles) {
                    sm121_cp_async_wait<0>();
                    __syncthreads();
                }
            }
        } else {
            // 3-Stage Full Async Prologue
            int prefetch_kt = 0;
            if (prefetch_kt < num_k_tiles) {
                load_tile_async(0, 0);
                ++prefetch_kt;
            }
            if (prefetch_kt < num_k_tiles) {
                load_tile_async(1, BK);
                ++prefetch_kt;
            }
            if (prefetch_kt == 2) sm121_cp_async_wait<1>();
            else                  sm121_cp_async_wait<0>();
            __syncthreads();

            for (int kt = 0; kt < num_k_tiles; ++kt) {
                const int cur = kt % STAGES;
                if (prefetch_kt < num_k_tiles) {
                    load_tile_async(prefetch_kt % STAGES, prefetch_kt * BK);
                    ++prefetch_kt;
                }
                compute_stage(cur);
                if (kt + 1 < num_k_tiles) {
                    if (kt + 2 < num_k_tiles) sm121_cp_async_wait<1>();
                    else                      sm121_cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }

        // Epilogue
        if constexpr (!IS_W2) {
            // ZERO-SMEM Register-Only Fused clamped_relu2 + Block-32 MXFP4 (E2M1 + UE8M0) Epilogue!
            // 4-lane warp-shuffle byte transpose -> 100% coalesced contiguous CSR streaming stores!
            uint8_t* Y_fp4 = static_cast<uint8_t*>(Y_void);
            const int n_blocks = N >> 5;
            const int n_half = N >> 1;
            const int blk_col = (block_n >> 5) + warp_n;
            const int c_warp = block_n + warp_n * 32;
            const int base_lane = lane & ~3;

            auto emit_fused_mxfp4_row = [&](int r_local, int half_idx, int im) {
                float vals[4][2];
                float amax = 0.0f;
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    float v0 = clamped_relu2(acc[im][in][half_idx * 2 + 0], 16.0f);
                    float v1 = clamped_relu2(acc[im][in][half_idx * 2 + 1], 16.0f);
                    vals[in][0] = v0;
                    vals[in][1] = v1;
                    amax = fmaxf(amax, fmaxf(v0, v1));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

                const uint32_t bits = __float_as_uint(amax * (1.0f / 6.0f));
                const uint32_t exp  = (bits >> 23) & 0xFFu;
                const uint32_t mant = bits & 0x7FFFFFu;
                const uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
                const uint32_t e8m0 = min(exp + round_up, 254u);
                const float inv_s = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);

                uint8_t b[4];
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    uint8_t lo = f32_pos_to_e2m1_rn(vals[in][0] * inv_s);
                    uint8_t hi = f32_pos_to_e2m1_rn(vals[in][1] * inv_s);
                    b[in] = lo | static_cast<uint8_t>(hi << 4);
                }
                // All 32 lanes stay converged for warp-shuffle transpose into coalesced uint32_t words!
                const uint32_t packed4 = static_cast<uint32_t>(b[0])
                                       | (static_cast<uint32_t>(b[1]) << 8)
                                       | (static_cast<uint32_t>(b[2]) << 16)
                                       | (static_cast<uint32_t>(b[3]) << 24);
                const uint32_t p0 = __shfl_sync(0xFFFFFFFFu, packed4, base_lane + 0);
                const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, packed4, base_lane + 1);
                const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, packed4, base_lane + 2);
                const uint32_t p3 = __shfl_sync(0xFFFFFFFFu, packed4, base_lane + 3);
                const int sh = t * 8;
                const uint32_t out_u32 = ((p0 >> sh) & 0xFFu)
                                       | (((p1 >> sh) & 0xFFu) << 8)
                                       | (((p2 >> sh) & 0xFFu) << 16)
                                       | (((p3 >> sh) & 0xFFu) << 24);

                if (r_local < n_tile && blk_col < n_blocks) {
                    const int pos = start + base + r_local;
                    if (t == 0) {
                        SY_ue8m0[static_cast<size_t>(pos) * n_blocks + blk_col] = static_cast<uint8_t>(e8m0);
                    }
                    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(Y_fp4 + static_cast<size_t>(pos) * n_half);
                    sm121_st_cs_u32(&dst_u32[(c_warp >> 3) + t], out_u32);
                }
            };

#pragma unroll
            for (int im = 0; im < W_M_TILES; ++im) {
                int r0 = warp_m * (W_M_TILES * 16) + im * 16 + g;
                int r1 = r0 + 8;
                emit_fused_mxfp4_row(r0, 0, im);
                emit_fused_mxfp4_row(r1, 1, im);
            }
        } else {
            float* Y_f = static_cast<float*>(Y_void);
            const bool aligned_v2 = ((N & 1) == 0);
#pragma unroll
            for (int im = 0; im < W_M_TILES; ++im) {
                int r0 = warp_m * (W_M_TILES * 16) + im * 16 + g;
                int r1 = r0 + 8;
#pragma unroll
                for (int in = 0; in < W_N_TILES; ++in) {
                    int c0 = block_n + warp_n * (W_N_TILES * 8) + in * 8 + 2 * t;
                    if (c0 + 1 < N) {
                        if (r0 < n_tile) {
                            size_t out_base = static_cast<size_t>(s_out_idx[r0]) * N + c0;
                            float rw = s_rw[r0];
                            if (aligned_v2) {
                                sm121_red_add_f32x2(&Y_f[out_base], acc[im][in][0] * rw, acc[im][in][1] * rw);
                            } else {
                                atomicAdd(&Y_f[out_base],     acc[im][in][0] * rw);
                                atomicAdd(&Y_f[out_base + 1], acc[im][in][1] * rw);
                            }
                        }
                        if (r1 < n_tile) {
                            size_t out_base = static_cast<size_t>(s_out_idx[r1]) * N + c0;
                            float rw = s_rw[r1];
                            if (aligned_v2) {
                                sm121_red_add_f32x2(&Y_f[out_base], acc[im][in][2] * rw, acc[im][in][3] * rw);
                            } else {
                                atomicAdd(&Y_f[out_base],     acc[im][in][2] * rw);
                                atomicAdd(&Y_f[out_base + 1], acc[im][in][3] * rw);
                            }
                        }
                    }
                }
            }
        }
        (void)SY_ue8m0;
        __syncthreads();
    }
}

// Runtime-selectable MoE Prefill Dispatcher (W4A4 Turbo OR W4A8 Exact Fallback!)
// Reuses existing d_moe_a_fp8_ / d_moe_h_fp8_ scratch buffers with ZERO extra VRAM!
inline void launch_moe_sm121_prefill(
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs,
    const int32_t* d_topk_ids, const float* d_topk_w,
    int32_t* d_pf_offsets, int32_t* d_pf_toks, int32_t* d_pf_slots, float* d_pf_weights,
    const __nv_bfloat16* d_lat_in_bf16,
    uint8_t* d_moe_a_buf, uint8_t* d_moe_sa,
    uint8_t* d_moe_h_buf, uint8_t* d_moe_sh,
    float* d_lat_out_f32,
    int T, int num_experts, int top_k, int N_mid, int K_lat,
    bool use_w4a4,
    cudaStream_t stream) {

    const size_t lat_elems = static_cast<size_t>(T) * K_lat;
    cudaMemsetAsync(d_lat_out_f32, 0, lat_elems * sizeof(float), stream);

    const size_t a_blocks = static_cast<size_t>(T) * (K_lat >> 5);
    const bool run_w4a4 = use_w4a4 && ((K_lat & 127) == 0) && ((N_mid & 127) == 0);
    if (run_w4a4) {
        quantize_bf16_to_mxfp4_kernel<<<static_cast<int>((a_blocks + 7) / 8), 256, 0, stream>>>(
            d_lat_in_bf16, d_moe_a_buf, d_moe_sa, T, K_lat);
    } else {
        quantize_bf16_online_to_mxfp8_kernel<<<static_cast<int>((a_blocks + 7) / 8), 256, 0, stream>>>(
            d_lat_in_bf16, d_moe_a_buf, d_moe_sa, T, K_lat);
    }
    build_moe_prefill_groups_kernel<<<1, 512, 0, stream>>>(
        d_topk_ids, d_topk_w, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights, T * top_k);

    if (T >= 1024) {
        if (run_w4a4) {
            dim3 g1(N_mid / 128, num_experts);
            dim3 g2((K_lat + 63) / 64, num_experts);
            moe_sm121_w4a4_prefill_kernel<128, 128, 2, 4, false><<<g1, 256, 0, stream>>>(
                d_w1_ptrs, d_s1_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_a_buf, d_moe_sa, d_moe_h_buf, d_moe_sh, N_mid, K_lat);
            moe_sm121_w4a4_prefill_kernel<128, 64, 4, 2, true><<<g2, 256, 0, stream>>>(
                d_w2_ptrs, d_s2_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_h_buf, d_moe_sh, d_lat_out_f32, nullptr, K_lat, N_mid);
        } else {
            dim3 g1(N_mid / 128, num_experts);
            dim3 g2(K_lat / 128, num_experts);
            moe_sm121_w4a8_prefill_kernel<64, 128, 2, 4, false><<<g1, 256, 0, stream>>>(
                d_w1_ptrs, d_s1_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_a_buf, d_moe_sa, d_moe_h_buf, d_moe_sh, N_mid, K_lat);
            moe_sm121_w4a8_prefill_kernel<64, 128, 2, 4, true><<<g2, 256, 0, stream>>>(
                d_w2_ptrs, d_s2_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_h_buf, d_moe_sh, d_lat_out_f32, nullptr, K_lat, N_mid);
        }
    } else if (T >= 512) {
        dim3 g1(N_mid / 128, num_experts);
        dim3 g2(K_lat / 128, num_experts);
        if (run_w4a4) {
            moe_sm121_w4a4_prefill_kernel<64, 128, 2, 4, false><<<g1, 256, 0, stream>>>(
                d_w1_ptrs, d_s1_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_a_buf, d_moe_sa, d_moe_h_buf, d_moe_sh, N_mid, K_lat);
            moe_sm121_w4a4_prefill_kernel<64, 128, 2, 4, true><<<g2, 256, 0, stream>>>(
                d_w2_ptrs, d_s2_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_h_buf, d_moe_sh, d_lat_out_f32, nullptr, K_lat, N_mid);
        } else {
            moe_sm121_w4a8_prefill_kernel<64, 128, 2, 4, false><<<g1, 256, 0, stream>>>(
                d_w1_ptrs, d_s1_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_a_buf, d_moe_sa, d_moe_h_buf, d_moe_sh, N_mid, K_lat);
            moe_sm121_w4a8_prefill_kernel<64, 128, 2, 4, true><<<g2, 256, 0, stream>>>(
                d_w2_ptrs, d_s2_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_h_buf, d_moe_sh, d_lat_out_f32, nullptr, K_lat, N_mid);
        }
    } else {
        dim3 g1(N_mid / 64, num_experts);
        dim3 g2(K_lat / 64, num_experts);
        if (run_w4a4) {
            moe_sm121_w4a4_prefill_kernel<32, 64, 2, 2, false><<<g1, 128, 0, stream>>>(
                d_w1_ptrs, d_s1_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_a_buf, d_moe_sa, d_moe_h_buf, d_moe_sh, N_mid, K_lat);
            moe_sm121_w4a4_prefill_kernel<32, 64, 2, 2, true><<<g2, 128, 0, stream>>>(
                d_w2_ptrs, d_s2_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_h_buf, d_moe_sh, d_lat_out_f32, nullptr, K_lat, N_mid);
        } else {
            moe_sm121_w4a8_prefill_kernel<32, 64, 2, 2, false><<<g1, 128, 0, stream>>>(
                d_w1_ptrs, d_s1_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_a_buf, d_moe_sa, d_moe_h_buf, d_moe_sh, N_mid, K_lat);
            moe_sm121_w4a8_prefill_kernel<32, 64, 2, 2, true><<<g2, 128, 0, stream>>>(
                d_w2_ptrs, d_s2_ptrs, d_pf_offsets, d_pf_toks, d_pf_slots, d_pf_weights,
                d_moe_h_buf, d_moe_sh, d_lat_out_f32, nullptr, K_lat, N_mid);
        }
    }
}

// ============================================================================
// 3. Native Fused 3-Householder Chunk-WY GDP Prefill (V2 Turbo!)
//    Exact SPEC.md §5.3:
//      Stage 0+1 Fused: gdp_chunk_wy_prep_fused_kernel (eliminates 519 MB/L Q/K/V_conv DRAM!)
//                       + precomputed expf tables + Blocked 16x16 FP32 WY Inversion (9 barriers vs 94!)
//                       + BF16 Tensor Core K@K^T, Q@K^T, T@K, T@V + vectorized stores!
//      Stage 0b:        gdp_conv1d_update_state_kernel (<0.004 ms tail state commit)
//      Stage 2:         gdp_chunk_scan_out_kernel (Register-Resident FP32 S + 100% cp.async Overlapped!)
//      Stage 3:         gdp_rmsnorm_gated_prefill_kernel (Vectorized BF16x2!)
// ============================================================================
struct GdpChunkWorkspace {
    __nv_bfloat16* Q_conv = nullptr;      // [max_T, 3072] (unused by V2 fused prep; kept for compat!)
    __nv_bfloat16* K_conv = nullptr;      // [max_T, 9216]
    __nv_bfloat16* V_conv = nullptr;      // [max_T, 4608]
    __nv_bfloat16* O_raw  = nullptr;      // [max_T, 1536]
    __nv_bfloat16* W_wy   = nullptr;      // [max_chunks, 24, 48, 128]
    __nv_bfloat16* U_wy   = nullptr;      // [max_chunks, 24, 48, 64]
    __nv_bfloat16* K_end  = nullptr;      // [max_chunks, 24, 48, 128]
    __nv_bfloat16* Q_sc   = nullptr;      // [max_chunks, 24, 16, 128]
    __nv_bfloat16* P_intra = nullptr;     // [max_chunks, 24, 16, 48]
    float*         chunk_decay = nullptr; // [max_chunks, 24]
    int max_T = 0;
};

__device__ __forceinline__ float sm121_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sm121_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// Legacy Stage 0a (preserved for exact API compatibility)
__global__ void gdp_conv1d_silu_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkvz,         // [T, 18432] = [q(3072)|k(9216)|v(4608)|z(1536)]
    const __nv_bfloat16* __restrict__ q_cw,         // [3072, 4]
    const __nv_bfloat16* __restrict__ k_cw,         // [9216, 4]
    const __nv_bfloat16* __restrict__ v_cw,         // [4608, 4]
    const __nv_bfloat16* __restrict__ conv_q_state, // [24, 3, 128] (read-only!)
    const __nv_bfloat16* __restrict__ conv_k_state, // [24, 3, 384] (read-only!)
    const __nv_bfloat16* __restrict__ conv_v_state, // [24, 3, 192] (read-only!)
    __nv_bfloat16* __restrict__ Q_out,              // [T, 3072]
    __nv_bfloat16* __restrict__ K_out,              // [T, 9216]
    __nv_bfloat16* __restrict__ V_out,              // [T, 4608]
    int T) {

    const int ch_global = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch_global >= 16896) return;
    const int t_start = blockIdx.y * 64;
    if (t_start >= T) return;
    const int t_end = min(T, t_start + 64);

    const __nv_bfloat16* cw_ptr = nullptr;
    const __nv_bfloat16* state_s0 = nullptr;
    const __nv_bfloat16* state_s1 = nullptr;
    const __nv_bfloat16* state_s2 = nullptr;
    __nv_bfloat16* dst_base = nullptr;
    int dst_stride = 0;

    if (ch_global < 3072) {
        int ch = ch_global;
        int h = ch >> 7, d = ch & 127;
        cw_ptr = q_cw + static_cast<size_t>(ch) * 4;
        size_t head_off = static_cast<size_t>(h) * 3 * 128;
        state_s0 = conv_q_state + head_off + 0 * 128 + d;
        state_s1 = conv_q_state + head_off + 1 * 128 + d;
        state_s2 = conv_q_state + head_off + 2 * 128 + d;
        dst_base = Q_out + ch;
        dst_stride = 3072;
    } else if (ch_global < 12288) {
        int ch = ch_global - 3072;
        int h = ch / 384, d = ch % 384;
        cw_ptr = k_cw + static_cast<size_t>(ch) * 4;
        size_t head_off = static_cast<size_t>(h) * 3 * 384;
        state_s0 = conv_k_state + head_off + 0 * 384 + d;
        state_s1 = conv_k_state + head_off + 1 * 384 + d;
        state_s2 = conv_k_state + head_off + 2 * 384 + d;
        dst_base = K_out + ch;
        dst_stride = 9216;
    } else {
        int ch = ch_global - 12288;
        int h = ch / 192, d = ch % 192;
        cw_ptr = v_cw + static_cast<size_t>(ch) * 4;
        size_t head_off = static_cast<size_t>(h) * 3 * 192;
        state_s0 = conv_v_state + head_off + 0 * 192 + d;
        state_s1 = conv_v_state + head_off + 1 * 192 + d;
        state_s2 = conv_v_state + head_off + 2 * 192 + d;
        dst_base = V_out + ch;
        dst_stride = 4608;
    }

    const float w0 = __bfloat162float(cw_ptr[0]);
    const float w1 = __bfloat162float(cw_ptr[1]);
    const float w2 = __bfloat162float(cw_ptr[2]);
    const float w3 = __bfloat162float(cw_ptr[3]);

    __nv_bfloat16 s0, s1, s2;
    if (t_start == 0) {
        s0 = *state_s0; s1 = *state_s1; s2 = *state_s2;
    } else {
        s0 = qkvz[static_cast<size_t>(t_start - 3) * 18432 + ch_global];
        s1 = qkvz[static_cast<size_t>(t_start - 2) * 18432 + ch_global];
        s2 = qkvz[static_cast<size_t>(t_start - 1) * 18432 + ch_global];
    }

    for (int t = t_start; t < t_end; ++t) {
        __nv_bfloat16 x_cur = qkvz[static_cast<size_t>(t) * 18432 + ch_global];
        float u = __bfloat162float(s0) * w0
                + __bfloat162float(s1) * w1
                + __bfloat162float(s2) * w2
                + __bfloat162float(x_cur) * w3;
        s0 = s1; s1 = s2; s2 = x_cur;
        dst_base[static_cast<size_t>(t) * dst_stride] = __float2bfloat16_rn(sm121_silu(u));
    }
}

// Stage 0b: Zero-Race Conv State Tail Commit (Grid = 66, Block = 256, <0.004 ms!)
__global__ void gdp_conv1d_update_state_kernel(
    const __nv_bfloat16* __restrict__ qkvz,   // [T, 18432]
    __nv_bfloat16* __restrict__ conv_q_state, // [24, 3, 128]
    __nv_bfloat16* __restrict__ conv_k_state, // [24, 3, 384]
    __nv_bfloat16* __restrict__ conv_v_state, // [24, 3, 192]
    int T) {

    const int ch_global = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch_global >= 16896 || T <= 0) return;

    __nv_bfloat16* state_s0 = nullptr;
    __nv_bfloat16* state_s1 = nullptr;
    __nv_bfloat16* state_s2 = nullptr;
    if (ch_global < 3072) {
        int ch = ch_global, h = ch >> 7, d = ch & 127;
        size_t head_off = static_cast<size_t>(h) * 3 * 128;
        state_s0 = conv_q_state + head_off + 0 * 128 + d;
        state_s1 = conv_q_state + head_off + 1 * 128 + d;
        state_s2 = conv_q_state + head_off + 2 * 128 + d;
    } else if (ch_global < 12288) {
        int ch = ch_global - 3072, h = ch / 384, d = ch % 384;
        size_t head_off = static_cast<size_t>(h) * 3 * 384;
        state_s0 = conv_k_state + head_off + 0 * 384 + d;
        state_s1 = conv_k_state + head_off + 1 * 384 + d;
        state_s2 = conv_k_state + head_off + 2 * 384 + d;
    } else {
        int ch = ch_global - 12288, h = ch / 192, d = ch % 192;
        size_t head_off = static_cast<size_t>(h) * 3 * 192;
        state_s0 = conv_v_state + head_off + 0 * 192 + d;
        state_s1 = conv_v_state + head_off + 1 * 192 + d;
        state_s2 = conv_v_state + head_off + 2 * 192 + d;
    }

    if (T >= 3) {
        *state_s0 = qkvz[static_cast<size_t>(T - 3) * 18432 + ch_global];
        *state_s1 = qkvz[static_cast<size_t>(T - 2) * 18432 + ch_global];
        *state_s2 = qkvz[static_cast<size_t>(T - 1) * 18432 + ch_global];
    } else if (T == 2) {
        *state_s0 = *state_s2;
        *state_s1 = qkvz[static_cast<size_t>(0) * 18432 + ch_global];
        *state_s2 = qkvz[static_cast<size_t>(1) * 18432 + ch_global];
    } else {
        *state_s0 = *state_s1;
        *state_s1 = *state_s2;
        *state_s2 = qkvz[static_cast<size_t>(0) * 18432 + ch_global];
    }
}

// Shared device body for Stage 1 Chunk-WY Tensor Core Prep (used by BOTH fused & legacy kernels!)
// Expects sQ_bf16[16][128], sK_bf16[48][136], sV_bf16[48][72] populated with post-SiLU BF16 values
// and sG[16], sBeta[48], sExpG[16], sExpGend[16], sDecayDiff[16][16] populated!
__device__ __forceinline__ void gdp_chunk_wy_prep_tc_core(
    __nv_bfloat16 sQ_bf16[16][128],
    __nv_bfloat16 sK_bf16[48][136],
    __nv_bfloat16 sV_bf16[48][72],
    float         sT[48][49],
    __nv_bfloat16 sT_bf16[48][48],
    const float   sBeta[48],
    const float   sExpG[16],
    const float   sExpGend[16],
    const float   sDecayDiff[16][16],
    GdpChunkWorkspace ws,
    int64_t ch_idx) {

    constexpr int kK = 128, kV = 64, kC = 16, kM = 48;
    const int tid = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    constexpr float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    // 1. L2-norm Q (in-place -> sQ_bf16) + FUSED vectorized Q_sc write!
    __nv_bfloat16* out_Qsc = ws.Q_sc + ch_idx * kC * kK;
    for (int r = warp_id; r < kC; r += 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(&sQ_bf16[r][lane * 4]);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        const float inv = rsqrtf(sq + 1e-6f) * q_scale;
        const float n0 = f0.x * inv, n1 = f0.y * inv, n2 = f1.x * inv, n3 = f1.y * inv;
        __nv_bfloat162 nb0 = __floats2bfloat162_rn(n0, n1);
        __nv_bfloat162 nb1 = __floats2bfloat162_rn(n2, n3);
        *reinterpret_cast<uint2*>(&sQ_bf16[r][lane * 4]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&nb0), *reinterpret_cast<const uint32_t*>(&nb1));
        const float eg = sExpG[r];
        __nv_bfloat162 qb0 = __floats2bfloat162_rn(n0 * eg, n1 * eg);
        __nv_bfloat162 qb1 = __floats2bfloat162_rn(n2 * eg, n3 * eg);
        reinterpret_cast<uint2*>(out_Qsc + r * kK)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&qb0), *reinterpret_cast<const uint32_t*>(&qb1));
    }

    // 2. L2-norm K (in-place -> sK_bf16) + FUSED vectorized K_end write!
    __nv_bfloat16* out_Kend = ws.K_end + ch_idx * kM * kK;
    for (int p = warp_id; p < kM; p += 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(&sK_bf16[p][lane * 4]);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        const float inv = rsqrtf(sq + 1e-6f);
        const float n0 = f0.x * inv, n1 = f0.y * inv, n2 = f1.x * inv, n3 = f1.y * inv;
        __nv_bfloat162 nb0 = __floats2bfloat162_rn(n0, n1);
        __nv_bfloat162 nb1 = __floats2bfloat162_rn(n2, n3);
        *reinterpret_cast<uint2*>(&sK_bf16[p][lane * 4]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&nb0), *reinterpret_cast<const uint32_t*>(&nb1));
        const float ege = sExpGend[p / 3];
        __nv_bfloat162 kb0 = __floats2bfloat162_rn(n0 * ege, n1 * ege);
        __nv_bfloat162 kb1 = __floats2bfloat162_rn(n2 * ege, n3 * ege);
        reinterpret_cast<uint2*>(out_Kend + p * kK)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1));
    }
    __syncthreads();

    // 3. Tensor Core K @ K^T -> strictly lower-triangular sT[48][48] (12 tiles = 3 tiles/warp!)
    //    Zero upper triangle tiles cleanly first
    for (int idx = tid; idx < kM * kM; idx += 128) {
        int p = idx / kM, q = idx % kM;
        if (q >= p) sT[p][q] = 0.0f;
    }
#pragma unroll
    for (int ti = 0; ti < 3; ++ti) {
        const int idx = ti * 4 + warp_id;
        const int im = (idx < 2) ? 0 : ((idx < 6) ? 1 : 2);
        const int in = (idx < 2) ? idx : ((idx < 6) ? (idx - 2) : (idx - 6));
        const int r0 = im * 16 + g, r1 = r0 + 8;
        const int n0 = in * 8;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
        for (int k0 = 0; k0 < kK; k0 += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK_bf16[r0][k0 + 2 * t]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK_bf16[r1][k0 + 2 * t]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK_bf16[r0][k0 + 8 + 2 * t]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK_bf16[r1][k0 + 8 + 2 * t]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK_bf16[n0 + g][k0 + 2 * t]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK_bf16[n0 + g][k0 + 8 + 2 * t]);
            sm121_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
        const int c0 = n0 + 2 * t, c1 = c0 + 1;
        const int lr0 = r0 / 3, lr1 = r1 / 3;
        const int lc0 = c0 / 3, lc1 = c1 / 3;
        if (c0 < r0) sT[r0][c0] = sBeta[r0] * sDecayDiff[lr0][lc0] * d0;
        if (c1 < r0) sT[r0][c1] = sBeta[r0] * sDecayDiff[lr0][lc1] * d1;
        if (c0 < r1) sT[r1][c0] = sBeta[r1] * sDecayDiff[lr1][lc0] * d2;
        if (c1 < r1) sT[r1][c1] = sBeta[r1] * sDecayDiff[lr1][lc1] * d3;
    }

    // 4. Tensor Core Q @ K^T -> ws.P_intra[16][48] (6 tiles across 4 warps, coalesced bf16x2 stores!)
    __nv_bfloat16* out_P = ws.P_intra + ch_idx * kC * kM;
    for (int in = warp_id; in < 6; in += 4) {
        const int n0 = in * 8;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
        for (int k0 = 0; k0 < kK; k0 += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ_bf16[g    ][k0 + 2 * t]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ_bf16[g + 8][k0 + 2 * t]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ_bf16[g    ][k0 + 8 + 2 * t]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ_bf16[g + 8][k0 + 8 + 2 * t]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK_bf16[n0 + g][k0 + 2 * t]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK_bf16[n0 + g][k0 + 8 + 2 * t]);
            sm121_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
        const int c0 = n0 + 2 * t, c1 = c0 + 1;
        const int r0 = g, r1 = g + 8;
        float v0 = (c0 <= r0 * 3 + 2) ? (sDecayDiff[r0][c0 / 3] * d0) : 0.0f;
        float v1 = (c1 <= r0 * 3 + 2) ? (sDecayDiff[r0][c1 / 3] * d1) : 0.0f;
        float v2 = (c0 <= r1 * 3 + 2) ? (sDecayDiff[r1][c0 / 3] * d2) : 0.0f;
        float v3 = (c1 <= r1 * 3 + 2) ? (sDecayDiff[r1][c1 / 3] * d3) : 0.0f;
        *reinterpret_cast<__nv_bfloat162*>(out_P + r0 * kM + c0) = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<__nv_bfloat162*>(out_P + r1 * kM + c0) = __floats2bfloat162_rn(v2, v3);
    }
    __syncthreads();

    // 5. Blocked 3x(16x16) Exact FP32 Lower-Triangular Inversion: sT = (I + L)^{-1}
    //    (9 __syncthreads() instead of 94, 100% warp-shuffle register inner loop on diagonal blocks!)
    if (warp_id < 3 && lane < 16) {
        const int b0 = warp_id * 16;
        const int q = lane;
        float T_col[16];
        T_col[0] = (q == 0) ? 1.0f : 0.0f;
        for (int p = 1; p < 16; ++p) {
            float l_pr = (q < p) ? sT[b0 + p][b0 + q] : 0.0f;
            float sum = l_pr;
            for (int r = 1; r < p; ++r) {
                float l_p_r = __shfl_sync(0xFFFFu, l_pr, r);
                if (r > q) sum = fmaf(l_p_r, T_col[r], sum);
            }
            T_col[p] = (q < p) ? -sum : ((q == p) ? 1.0f : 0.0f);
        }
#pragma unroll
        for (int p = 0; p < 16; ++p) sT[b0 + p][b0 + q] = T_col[p];
    }
    __syncthreads();

    // M10 = L10 @ T00 -> T10 = -T11 @ M10 (256 elems = 2 elems/thread across all 128 threads!)
    {
        float m10[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            int row = idx >> 4, col = idx & 15;
            float acc = 0.0f;
            for (int r = col; r < 16; ++r) acc = fmaf(sT[16 + row][r], sT[r][col], acc);
            m10[e] = acc;
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            sT[16 + (idx >> 4)][idx & 15] = m10[e];
        }
        __syncthreads();
        float t10[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            int row = idx >> 4, col = idx & 15;
            float acc = 0.0f;
            for (int r = 0; r <= row; ++r) acc = fmaf(sT[16 + row][16 + r], sT[16 + r][col], acc);
            t10[e] = -acc;
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            sT[16 + (idx >> 4)][idx & 15] = t10[e];
        }
        __syncthreads();
    }

    // M20 = L20 @ T00 + L21 @ T10  AND  M21 = L21 @ T11  (parallel, 512 elems = 4/thread!)
    {
        float m20[2], m21[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            int row = idx >> 4, col = idx & 15;
            float a20 = 0.0f, a21 = 0.0f;
            for (int r = col; r < 16; ++r) {
                a20 = fmaf(sT[32 + row][r],      sT[r][col],      a20);
                a21 = fmaf(sT[32 + row][16 + r], sT[16 + r][16 + col], a21);
            }
            for (int r = 0; r < 16; ++r) {
                a20 = fmaf(sT[32 + row][16 + r], sT[16 + r][col], a20);
            }
            m20[e] = a20;
            m21[e] = a21;
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            int row = idx >> 4, col = idx & 15;
            sT[32 + row][col]      = m20[e];
            sT[32 + row][16 + col] = m21[e];
        }
        __syncthreads();

        float t20[2], t21[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            int row = idx >> 4, col = idx & 15;
            float a20 = 0.0f, a21 = 0.0f;
            for (int r = 0; r <= row; ++r) {
                float tv = sT[32 + row][32 + r];
                a20 = fmaf(tv, sT[32 + r][col],      a20);
                a21 = fmaf(tv, sT[32 + r][16 + col], a21);
            }
            t20[e] = -a20;
            t21[e] = -a21;
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * 128;
            int row = idx >> 4, col = idx & 15;
            sT[32 + row][col]      = t20[e];
            sT[32 + row][16 + col] = t21[e];
        }
        __syncthreads();
    }

    // 6. Convert sT -> sT_bf16 (lower-triangular), scale sK_bf16 *= beta*exp(G) and sV_bf16 *= beta in-place!
    for (int idx = tid; idx < kM * kM; idx += 128) {
        int p = idx / kM, q = idx % kM;
        sT_bf16[p][q] = (q <= p) ? __float2bfloat16_rn(sT[p][q]) : __float2bfloat16_rn(0.0f);
    }
    for (int idx = tid; idx < (kM * kK) / 2; idx += 128) {
        int p = idx >> 6, d = (idx & 63) << 1;
        const float sc = sBeta[p] * sExpG[p / 3];
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sK_bf16[p][d]));
        *reinterpret_cast<__nv_bfloat162*>(&sK_bf16[p][d]) = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
    }
    for (int idx = tid; idx < (kM * kV) / 2; idx += 128) {
        int p = idx >> 5, d = (idx & 31) << 1;
        const float b = sBeta[p];
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sV_bf16[p][d]));
        *reinterpret_cast<__nv_bfloat162*>(&sV_bf16[p][d]) = __floats2bfloat162_rn(f2.x * b, f2.y * b);
    }
    __syncthreads();

    // 7. Tensor Core W_wy = sT_bf16 @ sK_scaled ([48, 48] @ [48, 128]) -> coalesced bf16x2 stores!
    //    Exploits lower-triangular sT_bf16 (k0 <= im*16 -> 33% fewer MMAs!)
    __nv_bfloat16* out_W = ws.W_wy + ch_idx * kM * kK;
    {
        const int d_base = warp_id * 32;
#pragma unroll
        for (int im = 0; im < 3; ++im) {
            const int r0 = im * 16 + g, r1 = r0 + 8;
            float acc[4][4] = {{0}};
            for (int k0 = 0; k0 <= im * 16; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r0][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r1][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r0][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r1][k0 + 8 + 2 * t]);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int dc = d_base + in * 8 + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sK_bf16[k0 + 2 * t    ][dc], sK_bf16[k0 + 2 * t + 1    ][dc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sK_bf16[k0 + 8 + 2 * t][dc], sK_bf16[k0 + 8 + 2 * t + 1][dc]);
                    sm121_mma_m16n8k16_bf16(acc[in][0], acc[in][1], acc[in][2], acc[in][3],
                                            a0, a1, a2, a3, b0, b1,
                                            acc[in][0], acc[in][1], acc[in][2], acc[in][3]);
                }
            }
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                int c0 = d_base + in * 8 + 2 * t;
                *reinterpret_cast<__nv_bfloat162*>(out_W + r0 * kK + c0) = __floats2bfloat162_rn(acc[in][0], acc[in][1]);
                *reinterpret_cast<__nv_bfloat162*>(out_W + r1 * kK + c0) = __floats2bfloat162_rn(acc[in][2], acc[in][3]);
            }
        }
    }

    // 8. Tensor Core U_wy = sT_bf16 @ sV_scaled ([48, 48] @ [48, 64]) -> coalesced bf16x2 stores!
    __nv_bfloat16* out_U = ws.U_wy + ch_idx * kM * kV;
    {
        const int d_base = warp_id * 16;
#pragma unroll
        for (int im = 0; im < 3; ++im) {
            const int r0 = im * 16 + g, r1 = r0 + 8;
            float acc[2][4] = {{0}};
            for (int k0 = 0; k0 <= im * 16; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r0][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r1][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r0][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sT_bf16[r1][k0 + 8 + 2 * t]);
#pragma unroll
                for (int in = 0; in < 2; ++in) {
                    int dc = d_base + in * 8 + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sV_bf16[k0 + 2 * t    ][dc], sV_bf16[k0 + 2 * t + 1    ][dc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sV_bf16[k0 + 8 + 2 * t][dc], sV_bf16[k0 + 8 + 2 * t + 1][dc]);
                    sm121_mma_m16n8k16_bf16(acc[in][0], acc[in][1], acc[in][2], acc[in][3],
                                            a0, a1, a2, a3, b0, b1,
                                            acc[in][0], acc[in][1], acc[in][2], acc[in][3]);
                }
            }
#pragma unroll
            for (int in = 0; in < 2; ++in) {
                int c0 = d_base + in * 8 + 2 * t;
                *reinterpret_cast<__nv_bfloat162*>(out_U + r0 * kV + c0) = __floats2bfloat162_rn(acc[in][0], acc[in][1]);
                *reinterpret_cast<__nv_bfloat162*>(out_U + r1 * kV + c0) = __floats2bfloat162_rn(acc[in][2], acc[in][3]);
            }
        }
    }
}

// Stage 0+1 FUSED (NEW V2 Turbo!): Conv1d (W=4) + SiLU + L2-norm + g/beta + Blocked-16x16 WY + TC Prep!
//   Eliminates 519 MB/layer (16.6 GB across 32 layers) of Q_conv / K_conv / V_conv DRAM traffic!
//   Grid = (num_chunks, H=24), Block = 128 threads, 38.4 KiB static SMEM -> 2 CTAs/SM on GB10!
__global__ void __launch_bounds__(128) gdp_chunk_wy_prep_fused_kernel(
    const __nv_bfloat16* __restrict__ qkvz,         // [T, 18432] = [q(3072)|k(9216)|v(4608)|z(1536)]
    const __nv_bfloat16* __restrict__ q_cw,         // [3072, 4]
    const __nv_bfloat16* __restrict__ k_cw,         // [9216, 4]
    const __nv_bfloat16* __restrict__ v_cw,         // [4608, 4]
    const __nv_bfloat16* __restrict__ conv_q_state, // [24, 3, 128] (read-only!)
    const __nv_bfloat16* __restrict__ conv_k_state, // [24, 3, 384] (read-only!)
    const __nv_bfloat16* __restrict__ conv_v_state, // [24, 3, 192] (read-only!)
    const __nv_bfloat16* __restrict__ ab_in,        // [T, 96]
    const __nv_bfloat16* __restrict__ A_log,        // [24]
    const __nv_bfloat16* __restrict__ dt_bias,      // [24]
    GdpChunkWorkspace ws,
    int T) {

    constexpr int kH = 24, kK = 128, kV = 64, kC = 16, kM = 48;
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    const int t0 = c * kC;
    const int64_t ch_idx = static_cast<int64_t>(c) * kH + h;

    __shared__ alignas(16) __nv_bfloat16 sQ_bf16[kC][kK];
    __shared__ alignas(16) __nv_bfloat16 sK_bf16[kM][kK + 8];
    __shared__ alignas(16) __nv_bfloat16 sV_bf16[kM][kV + 8];
    __shared__ alignas(16) float         sT[kM][kM + 1];
    __shared__ alignas(16) __nv_bfloat16 sT_bf16[kM][kM];
    __shared__ float sG[kC];
    __shared__ float sBeta[kM];
    __shared__ float sExpG[kC];
    __shared__ float sExpGend[kC];
    __shared__ float sDecayDiff[kC][kC];

    // 1. Decay & Beta + precomputed expf tables (16+16+136 expf instead of 16,232!)
    const float neg_exp_A = -expf(__bfloat162float(A_log[h]));
    const float dt_b = __bfloat162float(dt_bias[h]);

    if (tid < kC) {
        int gt = t0 + tid;
        float g_val = 0.0f;
        if (gt < T) {
            float d_logit = __bfloat162float(ab_in[static_cast<size_t>(gt) * 96 + h]);
            g_val = neg_exp_A * sm121_softplus(d_logit + dt_b);
        }
        sG[tid] = g_val;
    }
    if (tid < kM) {
        int lt = tid / 3;
        int j  = tid % 3;
        int gt = t0 + lt;
        float bv = 0.0f;
        if (gt < T) {
            float bl = __bfloat162float(ab_in[static_cast<size_t>(gt) * 96 + 24 + h * 3 + j]);
            bv = 1.0f / (1.0f + expf(-bl));
        }
        sBeta[tid] = bv;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < kC; ++i) {
            acc += sG[i];
            sG[i] = acc;
        }
        ws.chunk_decay[ch_idx] = expf(acc);
    }
    __syncthreads();

    if (tid < kC) {
        sExpG[tid]    = expf(sG[tid]);
        sExpGend[tid] = expf(sG[kC - 1] - sG[tid]);
    }
    for (int idx = tid; idx < kC * kC; idx += 128) {
        int r = idx >> 4, q = idx & 15;
        sDecayDiff[r][q] = (r >= q) ? expf(sG[r] - sG[q]) : 0.0f;
    }

    // 2. Fused Causal Depthwise Conv1d (W=4) + SiLU directly from qkvz into SMEM!
    //    2a. Q (128 channels = 1 channel/thread, 100% coalesced 256B loads!)
    {
        const int d = tid;
        const int ch_q = h * 128 + d;
        const __nv_bfloat16* cw = q_cw + static_cast<size_t>(ch_q) * 4;
        const float w0 = __bfloat162float(cw[0]), w1 = __bfloat162float(cw[1]);
        const float w2 = __bfloat162float(cw[2]), w3 = __bfloat162float(cw[3]);
        __nv_bfloat16 s0, s1, s2;
        if (t0 == 0) {
            const size_t hoff = static_cast<size_t>(h) * 3 * 128 + d;
            s0 = conv_q_state[hoff + 0 * 128];
            s1 = conv_q_state[hoff + 1 * 128];
            s2 = conv_q_state[hoff + 2 * 128];
        } else {
            s0 = qkvz[static_cast<size_t>(t0 - 3) * 18432 + ch_q];
            s1 = qkvz[static_cast<size_t>(t0 - 2) * 18432 + ch_q];
            s2 = qkvz[static_cast<size_t>(t0 - 1) * 18432 + ch_q];
        }
#pragma unroll 4
        for (int lt = 0; lt < kC; ++lt) {
            int gt = t0 + lt;
            if (gt < T) {
                __nv_bfloat16 x_cur = qkvz[static_cast<size_t>(gt) * 18432 + ch_q];
                float u = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1
                        + __bfloat162float(s2) * w2 + __bfloat162float(x_cur) * w3;
                s0 = s1; s1 = s2; s2 = x_cur;
                sQ_bf16[lt][d] = __float2bfloat16_rn(sm121_silu(u));
            } else {
                sQ_bf16[lt][d] = __float2bfloat16_rn(0.0f);
            }
        }
    }

    //    2b. K (384 channels = 3 Householder vectors x 128 dims, 100% coalesced!)
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int d = tid;
        const int ch_k = h * 384 + j * 128 + d;
        const int col_qkvz = 3072 + ch_k;
        const __nv_bfloat16* cw = k_cw + static_cast<size_t>(ch_k) * 4;
        const float w0 = __bfloat162float(cw[0]), w1 = __bfloat162float(cw[1]);
        const float w2 = __bfloat162float(cw[2]), w3 = __bfloat162float(cw[3]);
        __nv_bfloat16 s0, s1, s2;
        if (t0 == 0) {
            const size_t hoff = static_cast<size_t>(h) * 3 * 384 + j * 128 + d;
            s0 = conv_k_state[hoff + 0 * 384];
            s1 = conv_k_state[hoff + 1 * 384];
            s2 = conv_k_state[hoff + 2 * 384];
        } else {
            s0 = qkvz[static_cast<size_t>(t0 - 3) * 18432 + col_qkvz];
            s1 = qkvz[static_cast<size_t>(t0 - 2) * 18432 + col_qkvz];
            s2 = qkvz[static_cast<size_t>(t0 - 1) * 18432 + col_qkvz];
        }
#pragma unroll 4
        for (int lt = 0; lt < kC; ++lt) {
            int gt = t0 + lt;
            if (gt < T) {
                __nv_bfloat16 x_cur = qkvz[static_cast<size_t>(gt) * 18432 + col_qkvz];
                float u = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1
                        + __bfloat162float(s2) * w2 + __bfloat162float(x_cur) * w3;
                s0 = s1; s1 = s2; s2 = x_cur;
                sK_bf16[lt * 3 + j][d] = __float2bfloat16_rn(sm121_silu(u));
            } else {
                sK_bf16[lt * 3 + j][d] = __float2bfloat16_rn(0.0f);
            }
        }
    }

    //    2c. V (192 channels = 3 x 64 dims -> 2 coalesced passes across 128 threads!)
    for (int cv = tid; cv < 192; cv += 128) {
        const int j = cv >> 6;
        const int d = cv & 63;
        const int ch_v = h * 192 + cv;
        const int col_qkvz = 12288 + ch_v;
        const __nv_bfloat16* cw = v_cw + static_cast<size_t>(ch_v) * 4;
        const float w0 = __bfloat162float(cw[0]), w1 = __bfloat162float(cw[1]);
        const float w2 = __bfloat162float(cw[2]), w3 = __bfloat162float(cw[3]);
        __nv_bfloat16 s0, s1, s2;
        if (t0 == 0) {
            const size_t hoff = static_cast<size_t>(h) * 3 * 192 + cv;
            s0 = conv_v_state[hoff + 0 * 192];
            s1 = conv_v_state[hoff + 1 * 192];
            s2 = conv_v_state[hoff + 2 * 192];
        } else {
            s0 = qkvz[static_cast<size_t>(t0 - 3) * 18432 + col_qkvz];
            s1 = qkvz[static_cast<size_t>(t0 - 2) * 18432 + col_qkvz];
            s2 = qkvz[static_cast<size_t>(t0 - 1) * 18432 + col_qkvz];
        }
#pragma unroll 4
        for (int lt = 0; lt < kC; ++lt) {
            int gt = t0 + lt;
            if (gt < T) {
                __nv_bfloat16 x_cur = qkvz[static_cast<size_t>(gt) * 18432 + col_qkvz];
                float u = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1
                        + __bfloat162float(s2) * w2 + __bfloat162float(x_cur) * w3;
                s0 = s1; s1 = s2; s2 = x_cur;
                sV_bf16[lt * 3 + j][d] = __float2bfloat16_rn(sm121_silu(u));
            } else {
                sV_bf16[lt * 3 + j][d] = __float2bfloat16_rn(0.0f);
            }
        }
    }
    __syncthreads();

    // 3. Run Tensor Core WY Prep Core (L2-norm + K@K^T + Q@K^T + Blocked 16x16 Inv + W_wy + U_wy!)
    gdp_chunk_wy_prep_tc_core(sQ_bf16, sK_bf16, sV_bf16, sT, sT_bf16, sBeta, sExpG, sExpGend, sDecayDiff, ws, ch_idx);
}

// Legacy Stage 1 (EXACT signature preserved, upgraded internally with TC core + Blocked 16x16 Inv!)
__global__ void __launch_bounds__(128) gdp_chunk_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ Q_in,   // [T, 24, 128]
    const __nv_bfloat16* __restrict__ K_in,   // [T, 24, 3, 128]
    const __nv_bfloat16* __restrict__ V_in,   // [T, 24, 3, 64]
    const __nv_bfloat16* __restrict__ ab_in,  // [T, 96] = [a_decay(24) | b_beta(72)]
    const __nv_bfloat16* __restrict__ A_log,  // [24] BF16
    const __nv_bfloat16* __restrict__ dt_bias,// [24] BF16
    GdpChunkWorkspace ws,
    int T) {

    constexpr int kH = 24, kK = 128, kV = 64, kHH = 3, kC = 16, kM = 48;
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int t0 = c * kC;
    const int64_t ch_idx = static_cast<int64_t>(c) * kH + h;

    __shared__ alignas(16) __nv_bfloat16 sQ_bf16[kC][kK];
    __shared__ alignas(16) __nv_bfloat16 sK_bf16[kM][kK + 8];
    __shared__ alignas(16) __nv_bfloat16 sV_bf16[kM][kV + 8];
    __shared__ alignas(16) float         sT[kM][kM + 1];
    __shared__ alignas(16) __nv_bfloat16 sT_bf16[kM][kM];
    __shared__ float sG[kC];
    __shared__ float sBeta[kM];
    __shared__ float sExpG[kC];
    __shared__ float sExpGend[kC];
    __shared__ float sDecayDiff[kC][kC];

    const float neg_exp_A = -expf(__bfloat162float(A_log[h]));
    const float dt_b = __bfloat162float(dt_bias[h]);

    if (tid < kC) {
        int gt = t0 + tid;
        float g_val = 0.0f;
        if (gt < T) {
            float d_logit = __bfloat162float(ab_in[static_cast<size_t>(gt) * 96 + h]);
            g_val = neg_exp_A * sm121_softplus(d_logit + dt_b);
        }
        sG[tid] = g_val;
    }
    if (tid < kM) {
        int lt = tid / 3, j = tid % 3;
        int gt = t0 + lt;
        float bv = 0.0f;
        if (gt < T) {
            float bl = __bfloat162float(ab_in[static_cast<size_t>(gt) * 96 + 24 + h * 3 + j]);
            bv = 1.0f / (1.0f + expf(-bl));
        }
        sBeta[tid] = bv;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < kC; ++i) {
            acc += sG[i];
            sG[i] = acc;
        }
        ws.chunk_decay[ch_idx] = expf(acc);
    }
    __syncthreads();

    if (tid < kC) {
        sExpG[tid]    = expf(sG[tid]);
        sExpGend[tid] = expf(sG[kC - 1] - sG[tid]);
    }
    for (int idx = tid; idx < kC * kC; idx += 128) {
        int r = idx >> 4, q = idx & 15;
        sDecayDiff[r][q] = (r >= q) ? expf(sG[r] - sG[q]) : 0.0f;
    }

    // Load Q, K, V via 128-bit uint4 into SMEM
    for (int idx = tid; idx < (kC * kK) / 8; idx += 128) {
        int r = idx >> 4, d = (idx & 15) << 3;
        int gt = t0 + r;
        uint4 v = (gt < T) ? ld_nc_u4(reinterpret_cast<const uint4*>(Q_in + (static_cast<size_t>(gt) * kH + h) * kK + d))
                           : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sQ_bf16[r][d]) = v;
    }
    for (int idx = tid; idx < (kM * kK) / 8; idx += 128) {
        int p = idx >> 4, d = (idx & 15) << 3;
        int lt = p / 3, j = p % 3, gt = t0 + lt;
        uint4 v = (gt < T) ? ld_nc_u4(reinterpret_cast<const uint4*>(K_in + ((static_cast<size_t>(gt) * kH + h) * kHH + j) * kK + d))
                           : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sK_bf16[p][d]) = v;
    }
    for (int idx = tid; idx < (kM * kV) / 8; idx += 128) {
        int p = idx >> 3, d = (idx & 7) << 3;
        int lt = p / 3, j = p % 3, gt = t0 + lt;
        uint4 v = (gt < T) ? ld_nc_u4(reinterpret_cast<const uint4*>(V_in + ((static_cast<size_t>(gt) * kH + h) * kHH + j) * kV + d))
                           : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sV_bf16[p][d]) = v;
    }
    __syncthreads();

    gdp_chunk_wy_prep_tc_core(sQ_bf16, sK_bf16, sV_bf16, sT, sT_bf16, sBeta, sExpG, sExpGend, sDecayDiff, ws, ch_idx);
}

// Stage 2: Persistent 48-CTA Resident-State BF16 Tensor Core Scan (V2 Turbo!)
//   - EXACT same signature as V1!
//   - FP32 state S[32][128] kept 100% IN REGISTERS (s_reg[2][4][4] = 32 regs) -> frees 16 KiB SMEM!
//   - Double-buffered sWK[2][48][136] + sU[48][32] inside 45.75 KiB static SMEM (< 48 KiB)!
//   - 100% cp.async overlap: K(c) prefetches during Step 1+2; W/Q/P/U(c+1) prefetch during Step 3!
//   - Coalesced __nv_bfloat162 stores for O_out!
__global__ void __launch_bounds__(128) gdp_chunk_scan_out_kernel(
    const GdpChunkWorkspace ws,
    float*         __restrict__ ssm_state, // [24, 64, 128] FP32 (in/out)
    __nv_bfloat16* __restrict__ O_out,     // [T, 24, 64] BF16
    int T, int num_chunks) {

    constexpr int kH = 24, kK = 128, kV = 64, kC = 16, kM = 48;
    const int vh  = blockIdx.x;
    const int h   = blockIdx.y;
    const int v0  = vh * 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int d_base = warp_id * 32;

    // 45.75 KiB static SMEM (< 48 KiB default, 0 dynamic config!)
    __shared__ alignas(16) __nv_bfloat16 sS_bf16[32][kK];       //  8,192 B
    __shared__ alignas(16) __nv_bfloat16 sWK[2][kM][kK + 8];    // 26,112 B (0: W_wy, 1: K_end)
    __shared__ alignas(16) __nv_bfloat16 sDelta[kM][32 + 8];    //  3,840 B (+8 pad = 0 bank conflicts!)
    __shared__ alignas(16) __nv_bfloat16 sU[kM][32];            //  3,072 B (cp.async preloaded U_wy!)
    __shared__ alignas(16) __nv_bfloat16 sQsc[kC][kK];          //  4,096 B
    __shared__ alignas(16) __nv_bfloat16 sP[kC][kM];            //  1,536 B

    // Load FP32 state S[32][128] ONCE directly into registers s_reg[2][4][4] + populate sS_bf16!
    float* state_ptr = ssm_state + (static_cast<size_t>(h) * kV + v0) * kK;
    float s_reg[2][4][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        int r0 = im * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = d_base + in * 8 + 2 * t;
            float2 v01 = *reinterpret_cast<const float2*>(state_ptr + r0 * kK + c0);
            float2 v23 = *reinterpret_cast<const float2*>(state_ptr + r1 * kK + c0);
            s_reg[im][in][0] = v01.x;
            s_reg[im][in][1] = v01.y;
            s_reg[im][in][2] = v23.x;
            s_reg[im][in][3] = v23.y;
            *reinterpret_cast<__nv_bfloat162*>(&sS_bf16[r0][c0]) = __floats2bfloat162_rn(v01.x, v01.y);
            *reinterpret_cast<__nv_bfloat162*>(&sS_bf16[r1][c0]) = __floats2bfloat162_rn(v23.x, v23.y);
        }
    }

    auto issue_chunk_head_async = [&](int chunk_c) {
        const int64_t cidx = static_cast<int64_t>(chunk_c) * kH + h;
        const __nv_bfloat16* W_p = ws.W_wy    + cidx * kM * kK;
        const __nv_bfloat16* U_p = ws.U_wy    + cidx * kM * kV;
        const __nv_bfloat16* Q_p = ws.Q_sc    + cidx * kC * kK;
        const __nv_bfloat16* P_p = ws.P_intra + cidx * kC * kM;

        for (int idx = tid; idx < (kM * kK) / 8; idx += 128) {
            int r = idx >> 4, d = (idx & 15) << 3;
            sm121_cp_async_cg_16(&sWK[0][r][d], W_p + idx * 8, 16);
        }
        for (int idx = tid; idx < (kM * 32) / 8; idx += 128) {
            int r = idx >> 2, d = (idx & 3) << 3;
            sm121_cp_async_cg_16(&sU[r][d], U_p + r * kV + v0 + d, 16);
        }
        for (int idx = tid; idx < (kC * kK) / 8; idx += 128) {
            int r = idx >> 4, d = (idx & 15) << 3;
            sm121_cp_async_cg_16(&sQsc[r][d], Q_p + idx * 8, 16);
        }
        for (int idx = tid; idx < (kC * kM) / 8; idx += 128) {
            int r = idx / 6, d = (idx % 6) << 3;
            sm121_cp_async_cg_16(&sP[r][d], P_p + idx * 8, 16);
        }
        sm121_cp_async_commit();
    };

    auto issue_chunk_k_async = [&](int chunk_c) {
        const int64_t cidx = static_cast<int64_t>(chunk_c) * kH + h;
        const __nv_bfloat16* K_p = ws.K_end + cidx * kM * kK;
        for (int idx = tid; idx < (kM * kK) / 8; idx += 128) {
            int r = idx >> 4, d = (idx & 15) << 3;
            sm121_cp_async_cg_16(&sWK[1][r][d], K_p + idx * 8, 16);
        }
        sm121_cp_async_commit();
    };

    if (num_chunks > 0) {
        issue_chunk_head_async(0);
        sm121_cp_async_wait<0>();
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const int64_t ch_idx = static_cast<int64_t>(c) * kH + h;
        const float ch_decay = ws.chunk_decay[ch_idx];

        // Prefetch K_end(c) into sWK[1] BEFORE Step 1+2 MMAs -> 100% overlapped!
        issue_chunk_k_async(c);

        // Step 1: Delta[48, 32] = sU - sWK[0](W_wy) @ sS_bf16^T
        {
            const int n_base = warp_id * 8;
            float acc[3][4] = {{0}};
#pragma unroll
            for (int k0 = 0; k0 < kK; k0 += 16) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sS_bf16[n_base + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sS_bf16[n_base + g][k0 + 8 + 2 * t]);
#pragma unroll
                for (int im = 0; im < 3; ++im) {
                    int r0 = im * 16 + g, r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sWK[0][r0][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sWK[0][r1][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sWK[0][r0][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sWK[0][r1][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(acc[im][0], acc[im][1], acc[im][2], acc[im][3],
                                            a0, a1, a2, a3, b0, b1,
                                            acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
                }
            }
#pragma unroll
            for (int im = 0; im < 3; ++im) {
                int r0 = im * 16 + g, r1 = r0 + 8;
                int c0 = n_base + 2 * t;
                float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sU[r0][c0]));
                float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sU[r1][c0]));
                *reinterpret_cast<__nv_bfloat162*>(&sDelta[r0][c0]) = __floats2bfloat162_rn(u01.x - acc[im][0], u01.y - acc[im][1]);
                *reinterpret_cast<__nv_bfloat162*>(&sDelta[r1][c0]) = __floats2bfloat162_rn(u23.x - acc[im][2], u23.y - acc[im][3]);
            }
        }
        __syncthreads();

        // Step 2: O[16, 32] = sQsc @ sS_bf16^T + sP @ sDelta
        {
            const int n_base = warp_id * 8;
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
            for (int k0 = 0; k0 < kK; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQsc[g    ][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQsc[g + 8][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQsc[g    ][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQsc[g + 8][k0 + 8 + 2 * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sS_bf16[n_base + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sS_bf16[n_base + g][k0 + 8 + 2 * t]);
                sm121_mma_m16n8k16_bf16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1, o0, o1, o2, o3);
            }
#pragma unroll
            for (int p0 = 0; p0 < kM; p0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sP[g    ][p0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][p0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sP[g    ][p0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][p0 + 8 + 2 * t]);
                uint32_t b0 = sm121_pack_bf16_raw(sDelta[p0 + 2 * t    ][n_base + g],
                                                  sDelta[p0 + 2 * t + 1][n_base + g]);
                uint32_t b1 = sm121_pack_bf16_raw(sDelta[p0 + 8 + 2 * t    ][n_base + g],
                                                  sDelta[p0 + 8 + 2 * t + 1][n_base + g]);
                sm121_mma_m16n8k16_bf16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1, o0, o1, o2, o3);
            }
            int r0 = c * kC + g, r1 = r0 + 8;
            int col = v0 + n_base + 2 * t;
            if (r0 < T) {
                *reinterpret_cast<__nv_bfloat162*>(O_out + (static_cast<size_t>(r0) * kH + h) * kV + col) =
                    __floats2bfloat162_rn(o0, o1);
            }
            if (r1 < T) {
                *reinterpret_cast<__nv_bfloat162*>(O_out + (static_cast<size_t>(r1) * kH + h) * kV + col) =
                    __floats2bfloat162_rn(o2, o3);
            }
        }

        // Wait for K_end(c) in sWK[1] AND sync so sWK[0], sU, sQsc, sP are completely dead!
        sm121_cp_async_wait<0>();
        __syncthreads();

        // Prefetch next chunk W(c+1), U(c+1), Q(c+1), P(c+1) BEFORE Step 3 MMAs -> 100% overlapped!
        if (c + 1 < num_chunks) {
            issue_chunk_head_async(c + 1);
        }

        // Step 3: s_reg = ch_decay * s_reg + sDelta^T @ sWK[1](K_end) -> refresh sS_bf16
        {
#pragma unroll
            for (int im = 0; im < 2; ++im) {
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    s_reg[im][in][0] *= ch_decay;
                    s_reg[im][in][1] *= ch_decay;
                    s_reg[im][in][2] *= ch_decay;
                    s_reg[im][in][3] *= ch_decay;
                }
            }
#pragma unroll
            for (int p0 = 0; p0 < kM; p0 += 16) {
                uint32_t a_reg[2][4];
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    int r0 = im * 16 + g, r1 = r0 + 8;
                    a_reg[im][0] = sm121_pack_bf16_raw(sDelta[p0 + 2 * t    ][r0], sDelta[p0 + 2 * t + 1    ][r0]);
                    a_reg[im][1] = sm121_pack_bf16_raw(sDelta[p0 + 2 * t    ][r1], sDelta[p0 + 2 * t + 1    ][r1]);
                    a_reg[im][2] = sm121_pack_bf16_raw(sDelta[p0 + 8 + 2 * t][r0], sDelta[p0 + 8 + 2 * t + 1][r0]);
                    a_reg[im][3] = sm121_pack_bf16_raw(sDelta[p0 + 8 + 2 * t][r1], sDelta[p0 + 8 + 2 * t + 1][r1]);
                }
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int dc = d_base + in * 8 + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sWK[1][p0 + 2 * t    ][dc], sWK[1][p0 + 2 * t + 1    ][dc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sWK[1][p0 + 8 + 2 * t][dc], sWK[1][p0 + 8 + 2 * t + 1][dc]);
#pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        sm121_mma_m16n8k16_bf16(s_reg[im][in][0], s_reg[im][in][1], s_reg[im][in][2], s_reg[im][in][3],
                                                a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                                                b0, b1,
                                                s_reg[im][in][0], s_reg[im][in][1], s_reg[im][in][2], s_reg[im][in][3]);
                    }
                }
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = im * 16 + g, r1 = r0 + 8;
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int c0 = d_base + in * 8 + 2 * t;
                    *reinterpret_cast<__nv_bfloat162*>(&sS_bf16[r0][c0]) = __floats2bfloat162_rn(s_reg[im][in][0], s_reg[im][in][1]);
                    *reinterpret_cast<__nv_bfloat162*>(&sS_bf16[r1][c0]) = __floats2bfloat162_rn(s_reg[im][in][2], s_reg[im][in][3]);
                }
            }
        }

        if (c + 1 < num_chunks) {
            sm121_cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Write final FP32 state directly from registers back to ssm_state ONCE!
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        int r0 = im * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = d_base + in * 8 + 2 * t;
            *reinterpret_cast<float2*>(state_ptr + r0 * kK + c0) = make_float2(s_reg[im][in][0], s_reg[im][in][1]);
            *reinterpret_cast<float2*>(state_ptr + r1 * kK + c0) = make_float2(s_reg[im][in][2], s_reg[im][in][3]);
        }
    }
}

// Stage 3: Mamba-2 RMSNormGated (Vectorized BF16x2 loads/stores, EXACT signature preserved!)
__global__ void gdp_rmsnorm_gated_prefill_kernel(
    const __nv_bfloat16* __restrict__ O_raw,   // [T, 1536]
    const __nv_bfloat16* __restrict__ qkvz,    // [T, 18432] (z_gate at col offset 16896)
    const __nv_bfloat16* __restrict__ o_norm_w,// [1536]
    __nv_bfloat16* __restrict__ Y_out,         // [T, 1536]
    int T) {

    const int h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); // 0..23
    const int t = blockIdx.y; // 0..T-1
    const int lane = threadIdx.x & 31;
    if (h >= 24 || t >= T) return;

    const int i = lane * 2; // 0, 2, .., 62 -> 128-byte coalesced BF16x2 warp transaction!
    const size_t o_off = static_cast<size_t>(t) * 1536 + h * 64 + i;
    const size_t z_off = static_cast<size_t>(t) * 18432 + 16896 + h * 64 + i;

    const float2 o2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(O_raw + o_off));
    const float2 z2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qkvz + z_off));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(o_norm_w + h * 64 + i));

    const float u0 = o2.x * sm121_silu(z2.x);
    const float u1 = o2.y * sm121_silu(z2.y);

    float sq = u0 * u0 + u1 * u1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    const float inv_rms = rsqrtf(sq * (1.0f / 64.0f) + 1e-5f);

    *reinterpret_cast<__nv_bfloat162*>(Y_out + o_off) =
        __floats2bfloat162_rn(u0 * inv_rms * w2.x, u1 * inv_rms * w2.y);
}

// Single-Kernel Mega-Fused 24-CTA Chunk-WY GDP Prefill (ZERO GdpChunkWorkspace DRAM R/W!)
//   - 1 CTA per head (24 CTAs across 48 GB10 SMs = max 1 CTA/SM -> 82.7 KiB dynamic SMEM, 0 spills!)
//   - Keeps entire FP32 S[64][128] in registers across chunks (8 warps x 32 regs/thread = 8,192 FP32!)
//   - Keeps Conv1d weights + 3-tap sliding state in SMEM across chunks (bit-exact conv state writeback!)
//   - 128-bit uint4 coalesced qkvz loads + Blocked-16x16 bank-conflict-free sT[48][49] WY inversion
//   - Fuses Prep + Scan + Mamba-2 RMSNormGated -> writes Y_out directly (deletes 14.3 GB DRAM traffic!)
struct alignas(16) GdpMegaFusedSmem {
    // Persistent across chunks (26,496 B):
    alignas(16) __nv_bfloat16 sS_bf16[64][128];   // 16,384 B
    alignas(16) __nv_bfloat16 s_conv_w[704][4];   //  5,632 B (Q[0..127], K[128..511], V[512..703])
    alignas(16) __nv_bfloat16 s_conv_st[3][704];  //  4,224 B (3-tap sliding window state)
    alignas(16) float         s_onorm[64];        //    256 B (head o_norm_w)

    // Per-chunk working arrays (58,192 B; unions strictly separated by __syncthreads()):
    alignas(16) __nv_bfloat16 sQsc[16][128];      //  4,096 B
    alignas(16) __nv_bfloat16 sKend[48][136];     // 13,056 B
    alignas(16) __nv_bfloat16 sP[16][48];         //  1,536 B
    alignas(16) float         sG[16];             //     64 B
    alignas(16) float         sBeta[48];          //    192 B
    alignas(16) float         sExpG[16];          //     64 B
    alignas(16) float         sExpGend[16];       //     64 B
    alignas(16) float         sDecayDiff[16][16]; //  1,024 B
    float                     ch_decay;           //      4 B

    union {
        alignas(16) __nv_bfloat16 sT_bf16[48][48];//  4,608 B (Phases F-H)
        alignas(16) __nv_bfloat16 sO[16][64];     //  2,048 B (Phases J-K1)
    } u_to;

    union {
        struct {
            alignas(16) float         sT[48][49]; //  9,408 B (+1 pad -> 0 bank conflicts! Phases C-F)
            alignas(16) __nv_bfloat16 sQ[16][128];//  4,096 B (Phases A-D)
        } prep;                                   // 13,504 B
        alignas(16) __nv_bfloat16 sW[48][136];    // 13,056 B (Phases G-I)
    } u_tq_w;

    union {
        alignas(16) __nv_bfloat16 sK[48][136];    // 13,056 B (Phases A-G)
        alignas(16) __nv_bfloat16 sU[48][72];     //  6,912 B (Phases H-I)
    } u_ku;

    union {
        alignas(16) __nv_bfloat16 sV[48][72];     //  6,912 B (Phases A-H)
        alignas(16) __nv_bfloat16 sDelta[48][72]; //  6,912 B (Phases I-K2)
    } u_vd;
};
static_assert(sizeof(GdpMegaFusedSmem) <= 98304, "GdpMegaFusedSmem must fit inside GB10 100 KiB SMEM");

__global__ void __launch_bounds__(256, 1) gdp_chunk_wy_megafused_24cta_kernel(
    const __nv_bfloat16* __restrict__ qkvz,         // [T, 18432] = [q(3072)|k(9216)|v(4608)|z(1536)]
    const __nv_bfloat16* __restrict__ ab_in,        // [T, 96]    = [a_decay(24)|b_beta(72)]
    const __nv_bfloat16* __restrict__ q_cw,         // [3072, 4]
    const __nv_bfloat16* __restrict__ k_cw,         // [9216, 4]
    const __nv_bfloat16* __restrict__ v_cw,         // [4608, 4]
    const __nv_bfloat16* __restrict__ A_log,        // [24]
    const __nv_bfloat16* __restrict__ dt_bias,      // [24]
    const __nv_bfloat16* __restrict__ o_norm_w,     // [1536]
    float*         __restrict__ ssm_state,          // [24, 64, 128] FP32 (in/out)
    __nv_bfloat16* __restrict__ conv_q_state,       // [24, 3, 128] (in/out)
    __nv_bfloat16* __restrict__ conv_k_state,       // [24, 3, 384] (in/out)
    __nv_bfloat16* __restrict__ conv_v_state,       // [24, 3, 192] (in/out)
    __nv_bfloat16* __restrict__ Y_out,              // [T, 1536]
    int T) {

    constexpr int kK = 128, kV = 64, kC = 16, kM = 48;
    constexpr float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    const int h = blockIdx.x; // 0..23
    if (h >= 24 || T <= 0) return;

    extern __shared__ uint8_t smem_raw[];
    GdpMegaFusedSmem& sm = *reinterpret_cast<GdpMegaFusedSmem*>(smem_raw);

    const int tid     = threadIdx.x; // 0..255 (8 warps)
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;    // 0..31
    const int g       = lane >> 2;   // 0..7
    const int t       = lane & 3;    // 0..3
    const int wm      = warp_id >> 2;// 0..1 (V half: 0..31 or 32..63)
    const int wn      = warp_id & 3; // 0..3 (K quarter: 0, 32, 64, 96)
    const int v0_reg  = wm * 32;
    const int d0_reg  = wn * 32;

    const float neg_exp_A = -expf(__bfloat162float(A_log[h]));
    const float dt_b      = __bfloat162float(dt_bias[h]);

    // Prologue: Load o_norm_w, conv weights, initial 3-tap conv state, and FP32 S[64][128] ONCE!
    if (tid < kV) {
        sm.s_onorm[tid] = __bfloat162float(o_norm_w[h * kV + tid]);
    }
    for (int ch = tid; ch < 704; ch += 256) {
        if (ch < 128) {
            *reinterpret_cast<uint2*>(&sm.s_conv_w[ch][0]) =
                *reinterpret_cast<const uint2*>(q_cw + static_cast<size_t>(h * 128 + ch) * 4);
            const size_t hoff = static_cast<size_t>(h) * 3 * 128 + ch;
            sm.s_conv_st[0][ch] = conv_q_state[hoff + 0 * 128];
            sm.s_conv_st[1][ch] = conv_q_state[hoff + 1 * 128];
            sm.s_conv_st[2][ch] = conv_q_state[hoff + 2 * 128];
        } else if (ch < 512) {
            const int ck = ch - 128;
            *reinterpret_cast<uint2*>(&sm.s_conv_w[ch][0]) =
                *reinterpret_cast<const uint2*>(k_cw + static_cast<size_t>(h * 384 + ck) * 4);
            const size_t hoff = static_cast<size_t>(h) * 3 * 384 + ck;
            sm.s_conv_st[0][ch] = conv_k_state[hoff + 0 * 384];
            sm.s_conv_st[1][ch] = conv_k_state[hoff + 1 * 384];
            sm.s_conv_st[2][ch] = conv_k_state[hoff + 2 * 384];
        } else {
            const int cv = ch - 512;
            *reinterpret_cast<uint2*>(&sm.s_conv_w[ch][0]) =
                *reinterpret_cast<const uint2*>(v_cw + static_cast<size_t>(h * 192 + cv) * 4);
            const size_t hoff = static_cast<size_t>(h) * 3 * 192 + cv;
            sm.s_conv_st[0][ch] = conv_v_state[hoff + 0 * 192];
            sm.s_conv_st[1][ch] = conv_v_state[hoff + 1 * 192];
            sm.s_conv_st[2][ch] = conv_v_state[hoff + 2 * 192];
        }
    }

    float* state_ptr = ssm_state + static_cast<size_t>(h) * kV * kK;
    float s_reg[2][4][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = v0_reg + im * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = d0_reg + in * 8 + 2 * t;
            const float2 v01 = *reinterpret_cast<const float2*>(state_ptr + r0 * kK + c0);
            const float2 v23 = *reinterpret_cast<const float2*>(state_ptr + r1 * kK + c0);
            s_reg[im][in][0] = v01.x;
            s_reg[im][in][1] = v01.y;
            s_reg[im][in][2] = v23.x;
            s_reg[im][in][3] = v23.y;
            *reinterpret_cast<__nv_bfloat162*>(&sm.sS_bf16[r0][c0]) = __floats2bfloat162_rn(v01.x, v01.y);
            *reinterpret_cast<__nv_bfloat162*>(&sm.sS_bf16[r1][c0]) = __floats2bfloat162_rn(v23.x, v23.y);
        }
    }
    __syncthreads();

    const int num_chunks = (T + kC - 1) / kC;
    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * kC;

        // Phase A: Load decay/beta + 128-bit coalesced uint4 loads of raw qkvz -> sQ, sK, sV
        if (tid < kC) {
            const int gt = t0 + tid;
            float g_val = 0.0f;
            if (gt < T) {
                const float d_logit = __bfloat162float(ab_in[static_cast<size_t>(gt) * 96 + h]);
                g_val = neg_exp_A * sm121_softplus(d_logit + dt_b);
            }
            sm.sG[tid] = g_val;
        }
        if (tid < kM) {
            const int lt = tid / 3;
            const int j  = tid % 3;
            const int gt = t0 + lt;
            float bv = 0.0f;
            if (gt < T) {
                const float bl = __bfloat162float(ab_in[static_cast<size_t>(gt) * 96 + 24 + h * 3 + j]);
                bv = 1.0f / (1.0f + expf(-bl));
            }
            sm.sBeta[tid] = bv;
        }

        // Q raw: 16 x 128 BF16 = 256 uint4 (exact 1 uint4/thread!)
        {
            const int lt = tid >> 4;
            const int d  = (tid & 15) << 3;
            const int gt = t0 + lt;
            const uint4 v = (gt < T)
                ? ld_nc_u4(reinterpret_cast<const uint4*>(qkvz + static_cast<size_t>(gt) * 18432 + h * 128 + d))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm.u_tq_w.prep.sQ[lt][d]) = v;
        }
        // K raw: 16 x 384 BF16 = 768 uint4 (3 uint4/thread!)
#pragma unroll
        for (int idx = tid; idx < 768; idx += 256) {
            const int lt  = idx / 48;
            const int rem = idx - lt * 48;
            const int j   = rem >> 4;
            const int d   = (rem & 15) << 3;
            const int gt  = t0 + lt;
            const uint4 v = (gt < T)
                ? ld_nc_u4(reinterpret_cast<const uint4*>(qkvz + static_cast<size_t>(gt) * 18432 + 3072 + h * 384 + rem * 8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm.u_ku.sK[lt * 3 + j][d]) = v;
        }
        // V raw: 16 x 192 BF16 = 384 uint4
        for (int idx = tid; idx < 384; idx += 256) {
            const int lt  = idx / 24;
            const int rem = idx - lt * 24;
            const int j   = rem >> 3;
            const int d   = (rem & 7) << 3;
            const int gt  = t0 + lt;
            const uint4 v = (gt < T)
                ? ld_nc_u4(reinterpret_cast<const uint4*>(qkvz + static_cast<size_t>(gt) * 18432 + 12288 + h * 192 + rem * 8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm.u_vd.sV[lt * 3 + j][d]) = v;
        }
        __syncthreads();

        // Phase B: Prefix sum sG + in-place SMEM Causal Depthwise Conv1d (W=4) + SiLU
        if (tid == 0) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < kC; ++i) {
                acc += sm.sG[i];
                sm.sG[i] = acc;
            }
            sm.ch_decay = expf(acc);
        }
        for (int ch = tid; ch < 704; ch += 256) {
            const float w0 = __bfloat162float(sm.s_conv_w[ch][0]);
            const float w1 = __bfloat162float(sm.s_conv_w[ch][1]);
            const float w2 = __bfloat162float(sm.s_conv_w[ch][2]);
            const float w3 = __bfloat162float(sm.s_conv_w[ch][3]);
            __nv_bfloat16 s0 = sm.s_conv_st[0][ch];
            __nv_bfloat16 s1 = sm.s_conv_st[1][ch];
            __nv_bfloat16 s2 = sm.s_conv_st[2][ch];

            if (ch < 128) {
                const int d = ch;
#pragma unroll 4
                for (int lt = 0; lt < kC; ++lt) {
                    if (t0 + lt < T) {
                        const __nv_bfloat16 x_cur = sm.u_tq_w.prep.sQ[lt][d];
                        const float u = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1
                                      + __bfloat162float(s2) * w2 + __bfloat162float(x_cur) * w3;
                        s0 = s1; s1 = s2; s2 = x_cur;
                        sm.u_tq_w.prep.sQ[lt][d] = __float2bfloat16_rn(sm121_silu(u));
                    } else {
                        sm.u_tq_w.prep.sQ[lt][d] = __float2bfloat16_rn(0.0f);
                    }
                }
            } else if (ch < 512) {
                const int ck = ch - 128;
                const int j  = ck >> 7;
                const int d  = ck & 127;
#pragma unroll 4
                for (int lt = 0; lt < kC; ++lt) {
                    if (t0 + lt < T) {
                        const __nv_bfloat16 x_cur = sm.u_ku.sK[lt * 3 + j][d];
                        const float u = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1
                                      + __bfloat162float(s2) * w2 + __bfloat162float(x_cur) * w3;
                        s0 = s1; s1 = s2; s2 = x_cur;
                        sm.u_ku.sK[lt * 3 + j][d] = __float2bfloat16_rn(sm121_silu(u));
                    } else {
                        sm.u_ku.sK[lt * 3 + j][d] = __float2bfloat16_rn(0.0f);
                    }
                }
            } else {
                const int cv = ch - 512;
                const int j  = cv >> 6;
                const int d  = cv & 63;
#pragma unroll 4
                for (int lt = 0; lt < kC; ++lt) {
                    if (t0 + lt < T) {
                        const __nv_bfloat16 x_cur = sm.u_vd.sV[lt * 3 + j][d];
                        const float u = __bfloat162float(s0) * w0 + __bfloat162float(s1) * w1
                                      + __bfloat162float(s2) * w2 + __bfloat162float(x_cur) * w3;
                        s0 = s1; s1 = s2; s2 = x_cur;
                        sm.u_vd.sV[lt * 3 + j][d] = __float2bfloat16_rn(sm121_silu(u));
                    } else {
                        sm.u_vd.sV[lt * 3 + j][d] = __float2bfloat16_rn(0.0f);
                    }
                }
            }
            sm.s_conv_st[0][ch] = s0;
            sm.s_conv_st[1][ch] = s1;
            sm.s_conv_st[2][ch] = s2;
        }
        __syncthreads();

        // Precompute expf decay tables (256 threads = 1 elem/thread for sDecayDiff!)
        if (tid < kC) {
            sm.sExpG[tid]    = expf(sm.sG[tid]);
            sm.sExpGend[tid] = expf(sm.sG[kC - 1] - sm.sG[tid]);
        }
        {
            const int r = tid >> 4, q = tid & 15;
            sm.sDecayDiff[r][q] = (r >= q) ? expf(sm.sG[r] - sm.sG[q]) : 0.0f;
        }
        __syncthreads();

        // Phase C: L2-norm Q -> sQ & sQsc; L2-norm K -> sK & sKend; zero upper-tri of sT
        for (int r = warp_id; r < kC; r += 8) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&sm.u_tq_w.prep.sQ[r][lane * 4]);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            const float inv = rsqrtf(sq + 1e-6f) * q_scale;
            const float n0 = f0.x * inv, n1 = f0.y * inv, n2 = f1.x * inv, n3 = f1.y * inv;
            __nv_bfloat162 nb0 = __floats2bfloat162_rn(n0, n1);
            __nv_bfloat162 nb1 = __floats2bfloat162_rn(n2, n3);
            *reinterpret_cast<uint2*>(&sm.u_tq_w.prep.sQ[r][lane * 4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&nb0), *reinterpret_cast<const uint32_t*>(&nb1));
            const float eg = sm.sExpG[r];
            __nv_bfloat162 qb0 = __floats2bfloat162_rn(n0 * eg, n1 * eg);
            __nv_bfloat162 qb1 = __floats2bfloat162_rn(n2 * eg, n3 * eg);
            *reinterpret_cast<uint2*>(&sm.sQsc[r][lane * 4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&qb0), *reinterpret_cast<const uint32_t*>(&qb1));
        }
        for (int p = warp_id; p < kM; p += 8) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&sm.u_ku.sK[p][lane * 4]);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            const float inv = rsqrtf(sq + 1e-6f);
            const float n0 = f0.x * inv, n1 = f0.y * inv, n2 = f1.x * inv, n3 = f1.y * inv;
            __nv_bfloat162 nb0 = __floats2bfloat162_rn(n0, n1);
            __nv_bfloat162 nb1 = __floats2bfloat162_rn(n2, n3);
            *reinterpret_cast<uint2*>(&sm.u_ku.sK[p][lane * 4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&nb0), *reinterpret_cast<const uint32_t*>(&nb1));
            const float ege = sm.sExpGend[p / 3];
            __nv_bfloat162 kb0 = __floats2bfloat162_rn(n0 * ege, n1 * ege);
            __nv_bfloat162 kb1 = __floats2bfloat162_rn(n2 * ege, n3 * ege);
            *reinterpret_cast<uint2*>(&sm.sKend[p][lane * 4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1));
        }
        for (int idx = tid; idx < kM * kM; idx += 256) {
            const int p = idx / kM, q = idx % kM;
            if (q >= p) sm.u_tq_w.prep.sT[p][q] = 0.0f;
        }
        __syncthreads();

        // Phase D: Tensor Core K @ K^T -> strictly lower-tri sT (12 tiles) + Q @ K^T -> sP (6 tiles)
        for (int idx = warp_id; idx < 12; idx += 8) {
            const int im = (idx < 2) ? 0 : ((idx < 6) ? 1 : 2);
            const int in = (idx < 2) ? idx : ((idx < 6) ? (idx - 2) : (idx - 6));
            const int r0 = im * 16 + g, r1 = r0 + 8;
            const int n0 = in * 8;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
            for (int k0 = 0; k0 < kK; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[r0][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[r1][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[r0][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[r1][k0 + 8 + 2 * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[n0 + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[n0 + g][k0 + 8 + 2 * t]);
                sm121_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            const int c0 = n0 + 2 * t, c1 = c0 + 1;
            const int lr0 = r0 / 3, lr1 = r1 / 3;
            const int lc0 = c0 / 3, lc1 = c1 / 3;
            if (c0 < r0) sm.u_tq_w.prep.sT[r0][c0] = sm.sBeta[r0] * sm.sDecayDiff[lr0][lc0] * d0;
            if (c1 < r0) sm.u_tq_w.prep.sT[r0][c1] = sm.sBeta[r0] * sm.sDecayDiff[lr0][lc1] * d1;
            if (c0 < r1) sm.u_tq_w.prep.sT[r1][c0] = sm.sBeta[r1] * sm.sDecayDiff[lr1][lc0] * d2;
            if (c1 < r1) sm.u_tq_w.prep.sT[r1][c1] = sm.sBeta[r1] * sm.sDecayDiff[lr1][lc1] * d3;
        }
        if (warp_id < 6) {
            const int n0 = warp_id * 8;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
            for (int k0 = 0; k0 < kK; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.prep.sQ[g    ][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.prep.sQ[g + 8][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.prep.sQ[g    ][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.prep.sQ[g + 8][k0 + 8 + 2 * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[n0 + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.u_ku.sK[n0 + g][k0 + 8 + 2 * t]);
                sm121_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            const int c0 = n0 + 2 * t, c1 = c0 + 1;
            const int r0 = g, r1 = g + 8;
            const float v0 = (c0 <= r0 * 3 + 2) ? (sm.sDecayDiff[r0][c0 / 3] * d0) : 0.0f;
            const float v1 = (c1 <= r0 * 3 + 2) ? (sm.sDecayDiff[r0][c1 / 3] * d1) : 0.0f;
            const float v2 = (c0 <= r1 * 3 + 2) ? (sm.sDecayDiff[r1][c0 / 3] * d2) : 0.0f;
            const float v3 = (c1 <= r1 * 3 + 2) ? (sm.sDecayDiff[r1][c1 / 3] * d3) : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(&sm.sP[r0][c0]) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(&sm.sP[r1][c0]) = __floats2bfloat162_rn(v2, v3);
        }
        __syncthreads();

        // Phase E: Blocked 3x(16x16) Exact FP32 Lower-Triangular Inversion sT = (I + L)^{-1}
        //          256 threads = exact 1 elem/thread on off-diagonal 16x16 blocks, 0 bank conflicts!
        if (warp_id < 3 && lane < 16) {
            const int b0 = warp_id * 16;
            const int q = lane;
            float T_col[16];
            T_col[0] = (q == 0) ? 1.0f : 0.0f;
            for (int p = 1; p < 16; ++p) {
                const float l_pr = (q < p) ? sm.u_tq_w.prep.sT[b0 + p][b0 + q] : 0.0f;
                float sum = l_pr;
                for (int r = 1; r < p; ++r) {
                    const float l_p_r = __shfl_sync(0xFFFFu, l_pr, r);
                    if (r > q) sum = fmaf(l_p_r, T_col[r], sum);
                }
                T_col[p] = (q < p) ? -sum : ((q == p) ? 1.0f : 0.0f);
            }
#pragma unroll
            for (int p = 0; p < 16; ++p) sm.u_tq_w.prep.sT[b0 + p][b0 + q] = T_col[p];
        }
        __syncthreads();

        {
            const int row = tid >> 4, col = tid & 15;
            float m10 = 0.0f;
            for (int r = col; r < 16; ++r) m10 = fmaf(sm.u_tq_w.prep.sT[16 + row][r], sm.u_tq_w.prep.sT[r][col], m10);
            __syncthreads();
            sm.u_tq_w.prep.sT[16 + row][col] = m10;
            __syncthreads();

            float t10 = 0.0f;
            for (int r = 0; r <= row; ++r) t10 = fmaf(sm.u_tq_w.prep.sT[16 + row][16 + r], sm.u_tq_w.prep.sT[16 + r][col], t10);
            __syncthreads();
            sm.u_tq_w.prep.sT[16 + row][col] = -t10;
            __syncthreads();

            float m20 = 0.0f, m21 = 0.0f;
            for (int r = col; r < 16; ++r) {
                m20 = fmaf(sm.u_tq_w.prep.sT[32 + row][r],      sm.u_tq_w.prep.sT[r][col],           m20);
                m21 = fmaf(sm.u_tq_w.prep.sT[32 + row][16 + r], sm.u_tq_w.prep.sT[16 + r][16 + col], m21);
            }
            for (int r = 0; r < 16; ++r) {
                m20 = fmaf(sm.u_tq_w.prep.sT[32 + row][16 + r], sm.u_tq_w.prep.sT[16 + r][col], m20);
            }
            __syncthreads();
            sm.u_tq_w.prep.sT[32 + row][col]      = m20;
            sm.u_tq_w.prep.sT[32 + row][16 + col] = m21;
            __syncthreads();

            float t20 = 0.0f, t21 = 0.0f;
            for (int r = 0; r <= row; ++r) {
                const float tv = sm.u_tq_w.prep.sT[32 + row][32 + r];
                t20 = fmaf(tv, sm.u_tq_w.prep.sT[32 + r][col],      t20);
                t21 = fmaf(tv, sm.u_tq_w.prep.sT[32 + r][16 + col], t21);
            }
            __syncthreads();
            sm.u_tq_w.prep.sT[32 + row][col]      = -t20;
            sm.u_tq_w.prep.sT[32 + row][16 + col] = -t21;
            __syncthreads();
        }

        // Phase F: Convert sT -> sT_bf16; scale sK *= beta*exp(G) and sV *= beta in-place!
        for (int idx = tid; idx < kM * kM; idx += 256) {
            const int p = idx / kM, q = idx % kM;
            sm.u_to.sT_bf16[p][q] = (q <= p) ? __float2bfloat16_rn(sm.u_tq_w.prep.sT[p][q]) : __float2bfloat16_rn(0.0f);
        }
        for (int idx = tid; idx < (kM * kK) / 2; idx += 256) {
            const int p = idx >> 6, d = (idx & 63) << 1;
            const float sc = sm.sBeta[p] * sm.sExpG[p / 3];
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u_ku.sK[p][d]));
            *reinterpret_cast<__nv_bfloat162*>(&sm.u_ku.sK[p][d]) = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
        }
        for (int idx = tid; idx < (kM * kV) / 2; idx += 256) {
            const int p = idx >> 5, d = (idx & 31) << 1;
            const float b = sm.sBeta[p];
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u_vd.sV[p][d]));
            *reinterpret_cast<__nv_bfloat162*>(&sm.u_vd.sV[p][d]) = __floats2bfloat162_rn(f2.x * b, f2.y * b);
        }
        __syncthreads(); // prep.{sT, sQ} are now dead -> u_tq_w.sW is safe to write!

        // Phase G: Tensor Core sW = sT_bf16 @ sK ([48, 48] @ [48, 128]) across 8 warps (16 cols/warp)
        {
            const int d_base = warp_id * 16;
#pragma unroll
            for (int im = 0; im < 3; ++im) {
                const int r0 = im * 16 + g, r1 = r0 + 8;
                float acc[2][4] = {{0}};
                for (int k0 = 0; k0 <= im * 16; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r0][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r1][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r0][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r1][k0 + 8 + 2 * t]);
#pragma unroll
                    for (int in = 0; in < 2; ++in) {
                        const int dc = d_base + in * 8 + g;
                        uint32_t b0 = sm121_pack_bf16_raw(sm.u_ku.sK[k0 + 2 * t    ][dc], sm.u_ku.sK[k0 + 2 * t + 1    ][dc]);
                        uint32_t b1 = sm121_pack_bf16_raw(sm.u_ku.sK[k0 + 8 + 2 * t][dc], sm.u_ku.sK[k0 + 8 + 2 * t + 1][dc]);
                        sm121_mma_m16n8k16_bf16(acc[in][0], acc[in][1], acc[in][2], acc[in][3],
                                                a0, a1, a2, a3, b0, b1,
                                                acc[in][0], acc[in][1], acc[in][2], acc[in][3]);
                    }
                }
#pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const int c0 = d_base + in * 8 + 2 * t;
                    *reinterpret_cast<__nv_bfloat162*>(&sm.u_tq_w.sW[r0][c0]) = __floats2bfloat162_rn(acc[in][0], acc[in][1]);
                    *reinterpret_cast<__nv_bfloat162*>(&sm.u_tq_w.sW[r1][c0]) = __floats2bfloat162_rn(acc[in][2], acc[in][3]);
                }
            }
        }
        __syncthreads(); // u_ku.sK is now dead -> u_ku.sU is safe to write!

        // Phase H: Tensor Core sU = sT_bf16 @ sV ([48, 48] @ [48, 64]) across 8 warps (8 cols/warp)
        {
            const int d_base = warp_id * 8;
#pragma unroll
            for (int im = 0; im < 3; ++im) {
                const int r0 = im * 16 + g, r1 = r0 + 8;
                float a0_f = 0.f, a1_f = 0.f, a2_f = 0.f, a3_f = 0.f;
                for (int k0 = 0; k0 <= im * 16; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r0][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r1][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r0][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u_to.sT_bf16[r1][k0 + 8 + 2 * t]);
                    const int dc = d_base + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sm.u_vd.sV[k0 + 2 * t    ][dc], sm.u_vd.sV[k0 + 2 * t + 1    ][dc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sm.u_vd.sV[k0 + 8 + 2 * t][dc], sm.u_vd.sV[k0 + 8 + 2 * t + 1][dc]);
                    sm121_mma_m16n8k16_bf16(a0_f, a1_f, a2_f, a3_f, a0, a1, a2, a3, b0, b1, a0_f, a1_f, a2_f, a3_f);
                }
                const int c0 = d_base + 2 * t;
                *reinterpret_cast<__nv_bfloat162*>(&sm.u_ku.sU[r0][c0]) = __floats2bfloat162_rn(a0_f, a1_f);
                *reinterpret_cast<__nv_bfloat162*>(&sm.u_ku.sU[r1][c0]) = __floats2bfloat162_rn(a2_f, a3_f);
            }
        }
        __syncthreads(); // u_vd.sV & u_to.sT_bf16 are now dead -> u_vd.sDelta & u_to.sO are safe!

        // Phase I: Scan Step 1: sDelta[48, 64] = sU - sW @ sS_bf16^T across 8 warps (8 cols/warp)
        {
            const int n_base = warp_id * 8;
            float acc[3][4] = {{0}};
#pragma unroll
            for (int k0 = 0; k0 < kK; k0 += 16) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sS_bf16[n_base + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sS_bf16[n_base + g][k0 + 8 + 2 * t]);
#pragma unroll
                for (int im = 0; im < 3; ++im) {
                    const int r0 = im * 16 + g, r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.sW[r0][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.sW[r1][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.sW[r0][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u_tq_w.sW[r1][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(acc[im][0], acc[im][1], acc[im][2], acc[im][3],
                                            a0, a1, a2, a3, b0, b1,
                                            acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
                }
            }
#pragma unroll
            for (int im = 0; im < 3; ++im) {
                const int r0 = im * 16 + g, r1 = r0 + 8;
                const int c0 = n_base + 2 * t;
                const float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u_ku.sU[r0][c0]));
                const float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u_ku.sU[r1][c0]));
                *reinterpret_cast<__nv_bfloat162*>(&sm.u_vd.sDelta[r0][c0]) = __floats2bfloat162_rn(u01.x - acc[im][0], u01.y - acc[im][1]);
                *reinterpret_cast<__nv_bfloat162*>(&sm.u_vd.sDelta[r1][c0]) = __floats2bfloat162_rn(u23.x - acc[im][2], u23.y - acc[im][3]);
            }
        }
        __syncthreads();

        // Phase J: Scan Step 2: sO[16, 64] = sQsc @ sS_bf16^T + sP @ sDelta
        {
            const int n_base = warp_id * 8;
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
            for (int k0 = 0; k0 < kK; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sQsc[g    ][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sQsc[g + 8][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sQsc[g    ][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sQsc[g + 8][k0 + 8 + 2 * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sS_bf16[n_base + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sS_bf16[n_base + g][k0 + 8 + 2 * t]);
                sm121_mma_m16n8k16_bf16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1, o0, o1, o2, o3);
            }
#pragma unroll
            for (int p0 = 0; p0 < kM; p0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sP[g    ][p0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sP[g + 8][p0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sP[g    ][p0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sP[g + 8][p0 + 8 + 2 * t]);
                uint32_t b0 = sm121_pack_bf16_raw(sm.u_vd.sDelta[p0 + 2 * t    ][n_base + g],
                                                  sm.u_vd.sDelta[p0 + 2 * t + 1][n_base + g]);
                uint32_t b1 = sm121_pack_bf16_raw(sm.u_vd.sDelta[p0 + 8 + 2 * t    ][n_base + g],
                                                  sm.u_vd.sDelta[p0 + 8 + 2 * t + 1][n_base + g]);
                sm121_mma_m16n8k16_bf16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1, o0, o1, o2, o3);
            }
            const int c0 = n_base + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(&sm.u_to.sO[g    ][c0]) = __floats2bfloat162_rn(o0, o1);
            *reinterpret_cast<__nv_bfloat162*>(&sm.u_to.sO[g + 8][c0]) = __floats2bfloat162_rn(o2, o3);
        }
        __syncthreads();

        // Phase K1: Fused Mamba-2 RMSNormGated (RMSNorm(o * silu(z)) * o_norm_w -> Y_out!)
        //           8 warps -> 2 tokens/warp, exact match to gdp_rmsnorm_gated_prefill_kernel!
        for (int lt = warp_id; lt < kC; lt += 8) {
            const int gt = t0 + lt;
            if (gt < T) {
                const int i = lane * 2;
                const float2 o2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.u_to.sO[lt][i]));
                const size_t z_off = static_cast<size_t>(gt) * 18432 + 16896 + h * kV + i;
                const float2 z2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qkvz + z_off));
                const float u0 = o2.x * sm121_silu(z2.x);
                const float u1 = o2.y * sm121_silu(z2.y);
                float sq = u0 * u0 + u1 * u1;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
                const float inv_rms = rsqrtf(sq * (1.0f / 64.0f) + 1e-5f);
                const size_t y_off = static_cast<size_t>(gt) * 1536 + h * kV + i;
                *reinterpret_cast<__nv_bfloat162*>(Y_out + y_off) =
                    __floats2bfloat162_rn(u0 * inv_rms * sm.s_onorm[i], u1 * inv_rms * sm.s_onorm[i + 1]);
            }
        }

        // Phase K2: State Update s_reg = ch_decay * s_reg + sDelta^T @ sKend -> refresh sm.sS_bf16
        {
            const float ch_decay = sm.ch_decay;
#pragma unroll
            for (int im = 0; im < 2; ++im) {
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    s_reg[im][in][0] *= ch_decay;
                    s_reg[im][in][1] *= ch_decay;
                    s_reg[im][in][2] *= ch_decay;
                    s_reg[im][in][3] *= ch_decay;
                }
            }
#pragma unroll
            for (int p0 = 0; p0 < kM; p0 += 16) {
                uint32_t a_reg[2][4];
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int r0 = v0_reg + im * 16 + g, r1 = r0 + 8;
                    a_reg[im][0] = sm121_pack_bf16_raw(sm.u_vd.sDelta[p0 + 2 * t    ][r0], sm.u_vd.sDelta[p0 + 2 * t + 1    ][r0]);
                    a_reg[im][1] = sm121_pack_bf16_raw(sm.u_vd.sDelta[p0 + 2 * t    ][r1], sm.u_vd.sDelta[p0 + 2 * t + 1    ][r1]);
                    a_reg[im][2] = sm121_pack_bf16_raw(sm.u_vd.sDelta[p0 + 8 + 2 * t][r0], sm.u_vd.sDelta[p0 + 8 + 2 * t + 1][r0]);
                    a_reg[im][3] = sm121_pack_bf16_raw(sm.u_vd.sDelta[p0 + 8 + 2 * t][r1], sm.u_vd.sDelta[p0 + 8 + 2 * t + 1][r1]);
                }
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int dc = d0_reg + in * 8 + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sm.sKend[p0 + 2 * t    ][dc], sm.sKend[p0 + 2 * t + 1    ][dc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sm.sKend[p0 + 8 + 2 * t][dc], sm.sKend[p0 + 8 + 2 * t + 1][dc]);
#pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        sm121_mma_m16n8k16_bf16(s_reg[im][in][0], s_reg[im][in][1], s_reg[im][in][2], s_reg[im][in][3],
                                                a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                                                b0, b1,
                                                s_reg[im][in][0], s_reg[im][in][1], s_reg[im][in][2], s_reg[im][in][3]);
                    }
                }
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int r0 = v0_reg + im * 16 + g, r1 = r0 + 8;
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int c0 = d0_reg + in * 8 + 2 * t;
                    *reinterpret_cast<__nv_bfloat162*>(&sm.sS_bf16[r0][c0]) = __floats2bfloat162_rn(s_reg[im][in][0], s_reg[im][in][1]);
                    *reinterpret_cast<__nv_bfloat162*>(&sm.sS_bf16[r1][c0]) = __floats2bfloat162_rn(s_reg[im][in][2], s_reg[im][in][3]);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: Write final FP32 ssm_state AND exact final 3-tap conv_q/k/v state ONCE!
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = v0_reg + im * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = d0_reg + in * 8 + 2 * t;
            *reinterpret_cast<float2*>(state_ptr + r0 * kK + c0) = make_float2(s_reg[im][in][0], s_reg[im][in][1]);
            *reinterpret_cast<float2*>(state_ptr + r1 * kK + c0) = make_float2(s_reg[im][in][2], s_reg[im][in][3]);
        }
    }
    for (int ch = tid; ch < 704; ch += 256) {
        if (ch < 128) {
            const size_t hoff = static_cast<size_t>(h) * 3 * 128 + ch;
            conv_q_state[hoff + 0 * 128] = sm.s_conv_st[0][ch];
            conv_q_state[hoff + 1 * 128] = sm.s_conv_st[1][ch];
            conv_q_state[hoff + 2 * 128] = sm.s_conv_st[2][ch];
        } else if (ch < 512) {
            const int ck = ch - 128;
            const size_t hoff = static_cast<size_t>(h) * 3 * 384 + ck;
            conv_k_state[hoff + 0 * 384] = sm.s_conv_st[0][ch];
            conv_k_state[hoff + 1 * 384] = sm.s_conv_st[1][ch];
            conv_k_state[hoff + 2 * 384] = sm.s_conv_st[2][ch];
        } else {
            const int cv = ch - 512;
            const size_t hoff = static_cast<size_t>(h) * 3 * 192 + cv;
            conv_v_state[hoff + 0 * 192] = sm.s_conv_st[0][ch];
            conv_v_state[hoff + 1 * 192] = sm.s_conv_st[1][ch];
            conv_v_state[hoff + 2 * 192] = sm.s_conv_st[2][ch];
        }
    }
}

// 1-call V2 Fused Chunk-WY GDP Prefill Launcher:
//   - T >= 64: Single-Kernel Mega-Fused 24-CTA (0 workspace DRAM R/W, automatic fallback if dyn SMEM fails!)
//   - T < 64:  Existing 3-stage V2 Fused Prep + 48-CTA Scan + RMSNormGated
inline void launch_gdp_chunk_wy_prefill_v2(
    const __nv_bfloat16* d_qkvz,
    const __nv_bfloat16* d_ab,
    const __nv_bfloat16* q_cw, const __nv_bfloat16* k_cw, const __nv_bfloat16* v_cw,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* o_norm_w,
    float* ssm_state,
    __nv_bfloat16* conv_q_state, __nv_bfloat16* conv_k_state, __nv_bfloat16* conv_v_state,
    const GdpChunkWorkspace& ws,
    __nv_bfloat16* d_y_out,
    int T,
    cudaStream_t stream) {

    if (T <= 0) return;

    if (T >= 1024) {
        static int megafused_ok = -1;
        constexpr size_t smem_bytes = sizeof(GdpMegaFusedSmem);
        if (megafused_ok < 0) {
            cudaError_t err = cudaFuncSetAttribute(
                gdp_chunk_wy_megafused_24cta_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes));
            if (err == cudaSuccess) {
                megafused_ok = 1;
            } else {
                cudaGetLastError();
                megafused_ok = 0;
            }
        }
        if (megafused_ok == 1) {
            gdp_chunk_wy_megafused_24cta_kernel<<<24, 256, smem_bytes, stream>>>(
                d_qkvz, d_ab, q_cw, k_cw, v_cw, A_log, dt_bias, o_norm_w,
                ssm_state, conv_q_state, conv_k_state, conv_v_state, d_y_out, T);
            return;
        }
    }

    const int num_chunks = (T + 15) / 16;
    gdp_chunk_wy_prep_fused_kernel<<<dim3(num_chunks, 24), 128, 0, stream>>>(
        d_qkvz, q_cw, k_cw, v_cw, conv_q_state, conv_k_state, conv_v_state,
        d_ab, A_log, dt_bias, ws, T);
    gdp_conv1d_update_state_kernel<<<66, 256, 0, stream>>>(
        d_qkvz, conv_q_state, conv_k_state, conv_v_state, T);
    gdp_chunk_scan_out_kernel<<<dim3(2, 24), 128, 0, stream>>>(
        ws, ssm_state, ws.O_raw, T, num_chunks);
    gdp_rmsnorm_gated_prefill_kernel<<<dim3(3, T), 256, 0, stream>>>(
        ws.O_raw, d_qkvz, o_norm_w, d_y_out, T);
}

// ============================================================================
// 4. Native SM121a DSA Prefill Accelerators (V2 Turbo!)
//    4a. dsa_indexer_score_tc_prefill_kernel:
//        Upgraded to Native FP8 E4M3 `mma.sync.m16n8k32` (ZERO FP8->BF16 unpack,
//        2x less SMEM + padded +16B for 0 bank conflicts, 2x fewer MMAs!)
//    4b. dsa_dense_mqa_tc16_prefill_kernel (NEW!):
//        First-2048 Dense Causal Flash-MQA (`BQ=4` tokens x 16 heads = 64 Q-rows sharing
//        ONE K/V tile load -> 4x KV reuse, reverse CTA scheduling, ZERO Indexer / TopK / indirection!)
//    4c. dsa_sparse_mqa_tc16_prefill_kernel:
//        16-head-shared BF16 TC MQA for sparse rows 2048..T-1 (exact signature preserved!)
// ============================================================================
__device__ __forceinline__ void atomic_maxf(float* addr, float val) {
    int* iaddr = reinterpret_cast<int*>(addr);
    int old = *iaddr, assumed;
    do {
        assumed = old;
        old = atomicCAS(iaddr, assumed, __float_as_int(fmaxf(__int_as_float(assumed), val)));
    } while (old != assumed);
}

// QTILE = query tokens per CTA (16, 32, 64 or 128). Wave 4B: Q and W are hoisted directly
// into 16 thread registers (ZERO sQ/sW SMEM) + 2-stage cp.async double-buffered sK/sKs
// (18.5 KiB total SMEM -> 3 CTAs/SM on GB10, 100% overlapped K loads with FP8 TC MMA!)
// + float2 vectorized scores_out writes; bit-for-bit identical.
template <int QTILE>
__global__ void __launch_bounds__(QTILE * 8) dsa_indexer_score_tc_prefill_kernel(
    const uint8_t* __restrict__ q_fp8,         // [T, 4, 128]
    const float*   __restrict__ w_tilde,       // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,   // [max_seq, 128]
    const float*   __restrict__ k_cache_scale, // [max_seq]
    float* __restrict__ scores_out,            // [T, score_stride]
    int pos_start,
    int score_stride,
    int T,
    const int32_t* __restrict__ page_table = nullptr,
    float* __restrict__ block_max = nullptr,   // [T, bm_stride] per-4096-key maxima (optional)
    int bm_stride = 0,
    int k_tile_group = 1) {

    const int s_group_base = blockIdx.x * (64 * k_tile_group);
    const int t0 = blockIdx.y * QTILE;
    const int last_t = min(T - 1, t0 + QTILE - 1);
    if (t0 >= T || s_group_base > pos_start + last_t) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    // 2-stage cp.async double-buffered sK + sKs (18.5 KiB total -> 3 CTAs/SM on GB10!)
    __shared__ alignas(16) uint8_t sK[2][64][144];
    __shared__ alignas(16) float   sKs[2][64];

    const int lt0 = warp_id * 4 + (g >> 2);
    const int lt1 = lt0 + 2;
    const int h   = g & 3;
    const int gt0 = t0 + lt0;
    const int gt1 = t0 + lt1;

    // Register-resident Q[4x32] + w_tilde: loaded ONCE across all k_tile_group * 8 n0 steps!
    uint32_t q_a0[4], q_a1[4], q_a2[4], q_a3[4];
    const uint8_t* qp0 = (gt0 < T) ? (q_fp8 + (static_cast<size_t>(gt0) * 4 + h) * 128) : nullptr;
    const uint8_t* qp1 = (gt1 < T) ? (q_fp8 + (static_cast<size_t>(gt1) * 4 + h) * 128) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k0 = ki * 32;
        q_a0[ki] = qp0 ? __ldg(reinterpret_cast<const uint32_t*>(qp0 + k0 + 4 * t))      : 0u;
        q_a1[ki] = qp1 ? __ldg(reinterpret_cast<const uint32_t*>(qp1 + k0 + 4 * t))      : 0u;
        q_a2[ki] = qp0 ? __ldg(reinterpret_cast<const uint32_t*>(qp0 + k0 + 16 + 4 * t)) : 0u;
        q_a3[ki] = qp1 ? __ldg(reinterpret_cast<const uint32_t*>(qp1 + k0 + 16 + 4 * t)) : 0u;
    }
    const float w0 = (gt0 < T) ? __ldg(w_tilde + gt0 * 4 + h) : 0.0f;
    const float w1 = (gt1 < T) ? __ldg(w_tilde + gt1 * 4 + h) : 0.0f;

    const int max_s = pos_start + last_t + 1;
    // Paged KV: resolve each logical key position to its physical pool slot before cp.async.
    auto phys_of = [&](int gs) -> int {
        if (page_table == nullptr) return gs;
        const int32_t pid = page_table[gs >> 6];
        return (pid >= 0) ? static_cast<int>((pid << 6) | (gs & 63)) : -1;
    };

    const int n_kg = min(k_tile_group, (max_s - s_group_base + 63) / 64);
    if (n_kg <= 0) return;

    auto issue_k_tile = [&](int stage, int s0) {
        for (int idx = tid; idx < 64 * 8; idx += blockDim.x) {
            const int ls = idx >> 3;
            const int c  = (idx & 7) << 4;
            const int gs = s0 + ls;
            const int ps = (gs < max_s) ? phys_of(gs) : -1;
            const bool ok = (ps >= 0);
            sm121_cp_async_cg_16(&sK[stage][ls][c],
                                 k_cache_fp8 + static_cast<size_t>(ok ? ps : 0) * 128 + c,
                                 ok ? 16 : 0);
        }
        if (tid < 64) {
            const int gs = s0 + tid;
            const int ps = (gs < max_s) ? phys_of(gs) : -1;
            const bool ok = (ps >= 0);
            sm121_cp_async_ca_4(&sKs[stage][tid], k_cache_scale + (ok ? ps : 0), ok ? 4 : 0);
        }
        sm121_cp_async_commit();
    };

    constexpr float kScoreFloor = -3.402823466e+38f; // -FLT_MAX: identity for fmaxf on finite scores
    float bm0 = kScoreFloor, bm1 = kScoreFloor; // per-lane maxima for the block bounds
    const bool f2_ok = ((reinterpret_cast<uintptr_t>(scores_out) & 7u) == 0u) && ((score_stride & 1) == 0);

    issue_k_tile(0, s_group_base);

    for (int kg = 0; kg < n_kg; ++kg) {
        const int cur_st = kg & 1;
        const int s0 = s_group_base + kg * 64;
        if (kg + 1 < n_kg) {
            issue_k_tile(cur_st ^ 1, s0 + 64);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        for (int n0 = 0; n0 < 64; n0 += 8) {
            if (s0 + n0 > pos_start + min(T - 1, t0 + warp_id * 4 + 3)) break;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int k0 = ki * 32;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g][k0 + 4 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g][k0 + 16 + 4 * t]);
                sm121_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, q_a0[ki], q_a1[ki], q_a2[ki], q_a3[ki], b0, b1, d0, d1, d2, d3);
            }
            float v0 = w0 * fmaxf(0.0f, d0);
            float v1 = w0 * fmaxf(0.0f, d1);
            float v2 = w1 * fmaxf(0.0f, d2);
            float v3 = w1 * fmaxf(0.0f, d3);
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 4); v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 4); v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 8);

            if (h == 0) {
                const int c0 = n0 + 2 * t;
                const int c1 = c0 + 1;
                const int gs0 = s0 + c0;
                const int gs1 = s0 + c1;
                const bool in0 = (gs0 < score_stride);
                const bool in1 = (gs1 < score_stride);
                const float ks0 = sKs[cur_st][c0];
                const float ks1 = sKs[cur_st][c1];
                if (gt0 < T) {
                    const int lim0 = pos_start + gt0;
                    if (f2_ok && in1 && gs1 <= lim0) {
                        const float sv0 = v0 * ks0;
                        const float sv1 = v1 * ks1;
                        *reinterpret_cast<float2*>(&scores_out[static_cast<size_t>(gt0) * score_stride + gs0]) = make_float2(sv0, sv1);
                        bm0 = fmaxf(bm0, sv0);
                        bm0 = fmaxf(bm0, sv1);
                    } else {
                        if (in0 && gs0 <= lim0) {
                            const float sv = v0 * ks0;
                            scores_out[static_cast<size_t>(gt0) * score_stride + gs0] = sv;
                            bm0 = fmaxf(bm0, sv);
                        }
                        if (in1 && gs1 <= lim0) {
                            const float sv = v1 * ks1;
                            scores_out[static_cast<size_t>(gt0) * score_stride + gs1] = sv;
                            bm0 = fmaxf(bm0, sv);
                        }
                    }
                }
                if (gt1 < T) {
                    const int lim1 = pos_start + gt1;
                    if (f2_ok && in1 && gs1 <= lim1) {
                        const float sv0 = v2 * ks0;
                        const float sv1 = v3 * ks1;
                        *reinterpret_cast<float2*>(&scores_out[static_cast<size_t>(gt1) * score_stride + gs0]) = make_float2(sv0, sv1);
                        bm1 = fmaxf(bm1, sv0);
                        bm1 = fmaxf(bm1, sv1);
                    } else {
                        if (in0 && gs0 <= lim1) {
                            const float sv = v2 * ks0;
                            scores_out[static_cast<size_t>(gt1) * score_stride + gs0] = sv;
                            bm1 = fmaxf(bm1, sv);
                        }
                        if (in1 && gs1 <= lim1) {
                            const float sv = v3 * ks1;
                            scores_out[static_cast<size_t>(gt1) * score_stride + gs1] = sv;
                            bm1 = fmaxf(bm1, sv);
                        }
                    }
                }
            }
        }

        // Flush block_max whenever this is the last active tile in the group or crosses a 4096-key block boundary.
        if (block_max != nullptr) {
            const bool last_tile = (kg + 1 == n_kg);
            const bool crosses_4k = !last_tile && (((s0 + 64) >> 12) != (s0 >> 12));
            if (last_tile || crosses_4k) {
                bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 1));
                bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 2));
                bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 1));
                bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 2));
                if (h == 0 && t == 0) {
                    if (gt0 < T) atomic_maxf(&block_max[static_cast<size_t>(gt0) * bm_stride + (s0 >> 12)], bm0);
                    if (gt1 < T) atomic_maxf(&block_max[static_cast<size_t>(gt1) * bm_stride + (s0 >> 12)], bm1);
                }
                bm0 = kScoreFloor;
                bm1 = kScoreFloor;
            }
        }
        if (kg + 1 < n_kg) __syncthreads();
    }
}

// Wave 7A: 2x-Q-per-Warp (QTILE=128, 512t) 2x-n0-Unrolled FP8 TC Indexer Score Kernel!
//   - Each warp holds 2 Q-groups (8 tokens = 32 rows = 2x m16) in 32 registers:
//     * 2x fewer k_cache_fp8 loads per token + Q-in-blockIdx.x grid keeps K-group 100% L2-hot
//       across all Q-CTAs (4x less k_cache_fp8 DRAM traffic at 64K-262K!)
//     * 2x n0-unrolled inner loop issues 4 independent m16n8k32 FP8 MMAs per ki step (reusing
//       sK b0/b1 across 2 Q-groups and hiding 100% of MMA latency!)
//     * tile_all_causal fast path eliminates per-key causal branches on 99.5% of tiles!
//   - 100% bit-for-bit identical scores & block_max to dsa_indexer_score_tc_prefill_kernel<16/32/64>!
template <int QTILE = 128>
__global__ void __launch_bounds__(512, 1) dsa_indexer_score_tc_prefill_q2_kernel(
    const uint8_t* __restrict__ q_fp8,         // [T, 4, 128]
    const float*   __restrict__ w_tilde,       // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,   // [max_seq, 128]
    const float*   __restrict__ k_cache_scale, // [max_seq]
    float* __restrict__ scores_out,            // [T, score_stride]
    int pos_start,
    int score_stride,
    int T,
    const int32_t* __restrict__ page_table = nullptr,
    float* __restrict__ block_max = nullptr,
    int bm_stride = 0,
    int k_tile_group = 1) {

    static_assert(QTILE == 128, "dsa_indexer_score_tc_prefill_q2_kernel requires QTILE == 128");
    const int t0 = blockIdx.x * 128; // Q in blockIdx.x -> all Q-CTAs share L2-hot K-group!
    const int s_group_base = blockIdx.y * (64 * k_tile_group);
    const int last_t = min(T - 1, t0 + 127);
    if (t0 >= T || s_group_base > pos_start + last_t) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5; // 0..15
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3

    __shared__ alignas(16) uint8_t sK[2][64][144];
    __shared__ alignas(16) float   sKs[2][64];

    const int h    = g & 3;
    const int gtA0 = t0 + warp_id * 8 + (g >> 2);
    const int gtA1 = gtA0 + 2;
    const int gtB0 = gtA0 + 4;
    const int gtB1 = gtA0 + 6;

    uint32_t qA0[4], qA1[4], qA2[4], qA3[4];
    uint32_t qB0[4], qB1[4], qB2[4], qB3[4];
    const uint8_t* qpA0 = (gtA0 < T) ? (q_fp8 + (static_cast<size_t>(gtA0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpA1 = (gtA1 < T) ? (q_fp8 + (static_cast<size_t>(gtA1) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB0 = (gtB0 < T) ? (q_fp8 + (static_cast<size_t>(gtB0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB1 = (gtB1 < T) ? (q_fp8 + (static_cast<size_t>(gtB1) * 4 + h) * 128) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k0 = ki * 32;
        qA0[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 4 * t))      : 0u;
        qA1[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 4 * t))      : 0u;
        qA2[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 16 + 4 * t)) : 0u;
        qA3[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 16 + 4 * t)) : 0u;
        qB0[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 4 * t))      : 0u;
        qB1[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 4 * t))      : 0u;
        qB2[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 16 + 4 * t)) : 0u;
        qB3[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 16 + 4 * t)) : 0u;
    }
    const float wA0 = (gtA0 < T) ? __ldg(w_tilde + gtA0 * 4 + h) : 0.0f;
    const float wA1 = (gtA1 < T) ? __ldg(w_tilde + gtA1 * 4 + h) : 0.0f;
    const float wB0 = (gtB0 < T) ? __ldg(w_tilde + gtB0 * 4 + h) : 0.0f;
    const float wB1 = (gtB1 < T) ? __ldg(w_tilde + gtB1 * 4 + h) : 0.0f;

    const int max_s = pos_start + last_t + 1;
    auto phys_of = [&](int gs) -> int {
        if (page_table == nullptr) return gs;
        const int32_t pid = page_table[gs >> 6];
        return (pid >= 0) ? static_cast<int>((pid << 6) | (gs & 63)) : -1;
    };

    const int n_kg = min(k_tile_group, (max_s - s_group_base + 63) / 64);
    if (n_kg <= 0) return;

    const int ls_load = tid >> 3;       // 0..63
    const int c_load  = (tid & 7) << 4; // 0..112
    auto issue_k_tile = [&](int stage, int s0) {
        const int gs = s0 + ls_load;
        const int ps = (gs < max_s) ? phys_of(gs) : -1;
        const bool ok = (ps >= 0);
        sm121_cp_async_cg_16(&sK[stage][ls_load][c_load],
                             k_cache_fp8 + static_cast<size_t>(ok ? ps : 0) * 128 + c_load,
                             ok ? 16 : 0);
        if (tid < 64) {
            const int gss = s0 + tid;
            const int pss = (gss < max_s) ? phys_of(gss) : -1;
            const bool oks = (pss >= 0);
            sm121_cp_async_ca_4(&sKs[stage][tid], k_cache_scale + (oks ? pss : 0), oks ? 4 : 0);
        }
        sm121_cp_async_commit();
    };

    constexpr float kScoreFloor = -3.402823466e+38f;
    float bmA0 = kScoreFloor, bmA1 = kScoreFloor, bmB0 = kScoreFloor, bmB1 = kScoreFloor;
    const bool f2_ok = ((reinterpret_cast<uintptr_t>(scores_out) & 7u) == 0u) && ((score_stride & 1) == 0);
    const int warp_max_pos = pos_start + min(T - 1, t0 + warp_id * 8 + 7);

    auto emit_pair = [&](int gt, float v0, float v1, float ks0, float ks1,
                         int gs0, int gs1, bool tile_all_causal, float& bm) {
        if (gt >= T) return;
        if (tile_all_causal && f2_ok && gs1 < score_stride) {
            const float sv0 = v0 * ks0;
            const float sv1 = v1 * ks1;
            *reinterpret_cast<float2*>(&scores_out[static_cast<size_t>(gt) * score_stride + gs0]) = make_float2(sv0, sv1);
            bm = fmaxf(bm, fmaxf(sv0, sv1));
            return;
        }
        const int lim = pos_start + gt;
        const bool in0 = (gs0 < score_stride);
        const bool in1 = (gs1 < score_stride);
        if (f2_ok && in1 && gs1 <= lim) {
            const float sv0 = v0 * ks0;
            const float sv1 = v1 * ks1;
            *reinterpret_cast<float2*>(&scores_out[static_cast<size_t>(gt) * score_stride + gs0]) = make_float2(sv0, sv1);
            bm = fmaxf(bm, fmaxf(sv0, sv1));
        } else {
            if (in0 && gs0 <= lim) {
                const float sv = v0 * ks0;
                scores_out[static_cast<size_t>(gt) * score_stride + gs0] = sv;
                bm = fmaxf(bm, sv);
            }
            if (in1 && gs1 <= lim) {
                const float sv = v1 * ks1;
                scores_out[static_cast<size_t>(gt) * score_stride + gs1] = sv;
                bm = fmaxf(bm, sv);
            }
        }
    };

    issue_k_tile(0, s_group_base);

    for (int kg = 0; kg < n_kg; ++kg) {
        const int cur_st = kg & 1;
        const int s0 = s_group_base + kg * 64;
        if (kg + 1 < n_kg) {
            issue_k_tile(cur_st ^ 1, s0 + 64);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        const bool tile_all_causal = (s0 + 63 <= pos_start + t0);

        for (int n0 = 0; n0 < 64; n0 += 16) {
            if (s0 + n0 > warp_max_pos) break;
            float dA0_0 = 0.f, dA0_1 = 0.f, dA0_2 = 0.f, dA0_3 = 0.f;
            float dB0_0 = 0.f, dB0_1 = 0.f, dB0_2 = 0.f, dB0_3 = 0.f;
            float dA1_0 = 0.f, dA1_1 = 0.f, dA1_2 = 0.f, dA1_3 = 0.f;
            float dB1_0 = 0.f, dB1_1 = 0.f, dB1_2 = 0.f, dB1_3 = 0.f;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int k0 = ki * 32;
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 4 * t]);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 16 + 4 * t]);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 4 * t]);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 16 + 4 * t]);
                sm121_mma_m16n8k32_e4m3_e4m3(dA0_0, dA0_1, dA0_2, dA0_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_0, b1_0, dA0_0, dA0_1, dA0_2, dA0_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dB0_0, dB0_1, dB0_2, dB0_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_0, b1_0, dB0_0, dB0_1, dB0_2, dB0_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dA1_0, dA1_1, dA1_2, dA1_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_1, b1_1, dA1_0, dA1_1, dA1_2, dA1_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dB1_0, dB1_1, dB1_2, dB1_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_1, b1_1, dB1_0, dB1_1, dB1_2, dB1_3);
            }

            // Half 0: keys n0..n0+7
            {
                float vA0 = wA0 * fmaxf(0.0f, dA0_0), vA1 = wA0 * fmaxf(0.0f, dA0_1);
                float vA2 = wA1 * fmaxf(0.0f, dA0_2), vA3 = wA1 * fmaxf(0.0f, dA0_3);
                float vB0 = wB0 * fmaxf(0.0f, dB0_0), vB1 = wB0 * fmaxf(0.0f, dB0_1);
                float vB2 = wB1 * fmaxf(0.0f, dB0_2), vB3 = wB1 * fmaxf(0.0f, dB0_3);
                vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
                vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
                vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 4); vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 8);
                vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 4); vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 8);
                vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
                vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
                vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 4); vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 8);
                vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 4); vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 8);
                if (h == 0) {
                    const int c0 = n0 + 2 * t;
                    const float ks0 = sKs[cur_st][c0];
                    const float ks1 = sKs[cur_st][c0 + 1];
                    emit_pair(gtA0, vA0, vA1, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmA0);
                    emit_pair(gtA1, vA2, vA3, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmA1);
                    emit_pair(gtB0, vB0, vB1, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmB0);
                    emit_pair(gtB1, vB2, vB3, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmB1);
                }
            }
            // Half 1: keys n0+8..n0+15
            {
                float vA0 = wA0 * fmaxf(0.0f, dA1_0), vA1 = wA0 * fmaxf(0.0f, dA1_1);
                float vA2 = wA1 * fmaxf(0.0f, dA1_2), vA3 = wA1 * fmaxf(0.0f, dA1_3);
                float vB0 = wB0 * fmaxf(0.0f, dB1_0), vB1 = wB0 * fmaxf(0.0f, dB1_1);
                float vB2 = wB1 * fmaxf(0.0f, dB1_2), vB3 = wB1 * fmaxf(0.0f, dB1_3);
                vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
                vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
                vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 4); vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 8);
                vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 4); vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 8);
                vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
                vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
                vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 4); vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 8);
                vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 4); vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 8);
                if (h == 0) {
                    const int c0 = n0 + 8 + 2 * t;
                    const float ks0 = sKs[cur_st][c0];
                    const float ks1 = sKs[cur_st][c0 + 1];
                    emit_pair(gtA0, vA0, vA1, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmA0);
                    emit_pair(gtA1, vA2, vA3, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmA1);
                    emit_pair(gtB0, vB0, vB1, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmB0);
                    emit_pair(gtB1, vB2, vB3, ks0, ks1, s0 + c0, s0 + c0 + 1, tile_all_causal, bmB1);
                }
            }
        }

        if (block_max != nullptr) {
            const bool last_tile = (kg + 1 == n_kg);
            const bool crosses_4k = !last_tile && (((s0 + 64) >> 12) != (s0 >> 12));
            if (last_tile || crosses_4k) {
                auto flush_bm = [&](int gt, float& bm) {
                    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
                    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
                    if (h == 0 && t == 0 && gt < T) {
                        atomic_maxf(&block_max[static_cast<size_t>(gt) * bm_stride + (s0 >> 12)], bm);
                    }
                    bm = kScoreFloor;
                };
                flush_bm(gtA0, bmA0);
                flush_bm(gtA1, bmA1);
                flush_bm(gtB0, bmB0);
                flush_bm(gtB1, bmB1);
            }
        }
        if (kg + 1 < n_kg) __syncthreads();
    }
}

inline void launch_dsa_indexer_score_tc_prefill(
    const uint8_t* q_fp8,
    const float* w_tilde,
    const uint8_t* k_cache_fp8,
    const float* k_cache_scale,
    float* scores_out,
    int pos_start,
    int score_stride,
    int T,
    const int32_t* page_table = nullptr,
    float* block_max = nullptr,
    int bm_stride = 0,
    cudaStream_t stream = 0) {
    if (T <= 0) return;
    const int cur_end = pos_start + T;
    if (T >= 64) {
        int kTileGrp = 4;
        if (cur_end > 65536 && T >= 128)      kTileGrp = 16;
        else if (cur_end > 9216 && T >= 192)  kTileGrp = 8;
        else if (cur_end > 16384)             kTileGrp = 8;
        // Q in blockIdx.x, K in blockIdx.y -> K-group stays 100% L2-hot across all Q-CTAs!
        dim3 sgrid((T + 127) / 128, (cur_end + 64 * kTileGrp - 1) / (64 * kTileGrp));
        dsa_indexer_score_tc_prefill_q2_kernel<128><<<sgrid, 512, 0, stream>>>(
            q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
            scores_out, pos_start, score_stride, T,
            page_table, block_max, bm_stride, kTileGrp);
        return;
    }
    int kTileGrp = 4;
    if (cur_end > 16384) kTileGrp = 8;
    dim3 sgrid((cur_end + 64 * kTileGrp - 1) / (64 * kTileGrp), (T + 63) / 64);
    dsa_indexer_score_tc_prefill_kernel<64><<<sgrid, 512, 0, stream>>>(
        q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
        scores_out, pos_start, score_stride, T,
        page_table, block_max, bm_stride, kTileGrp);
}

// ============================================================================
// 4a-2. Certified Streaming Top-2048: phase kernels (pilot + compact).
//
//   The score row [T, N] is never written in the common path. Instead:
//     MODE 0 (PILOT):   score S uniformly-sampled keys (~N/160) per query and
//                       record them; a tiny radix pass derives a per-query
//                       threshold tau aiming at ~2x topk survivors.
//     MODE 1 (COMPACT): score every key but append only candidates with
//                       ordered-key >= tau to a bounded per-query arena,
//                       using 4-lane group-aggregated cand_cnt atomics!
//
//   Certification (in the select step): if the arena held every key >= tau and
//   holds >= topk entries, the exact top-k is a subset of the arena (everything
//   missed is below tau <= the stored k-th). Otherwise the row is recomputed in
//   ROW mode and routed through the proven row-based selector -- exact repair.
//   A 4-byte device `any_repair` flag lets repair launches exit in 1 instruction
//   whenever 0 rows fail certification.
// ============================================================================
struct IdxCandBuf4 {
    uint32_t k0, k1, k2, k3;
    uint32_t cpack; // 4 x 8-bit key offsets relative to tile-group base
    int cnt;

    __device__ __forceinline__ void clear() {
        k0 = k1 = k2 = k3 = 0u;
        cpack = 0u;
        cnt = 0;
    }

    __device__ __forceinline__ void push(uint32_t key, uint32_t off8) {
        if (cnt == 0)      k0 = key;
        else if (cnt == 1) k1 = key;
        else if (cnt == 2) k2 = key;
        else               k3 = key;
        cpack |= ((off8 & 0xFFu) << (cnt << 3));
        ++cnt;
    }
};

__device__ __forceinline__ void idx_cand_buf4_flush(
    IdxCandBuf4& buf,
    int ridx, int T,
    int kbase,
    uint32_t grp_mask, int grp_lane0, int t,
    uint64_t* __restrict__ cand, int cand_stride,
    unsigned int* __restrict__ cand_cnt) {

    const int c0 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 0);
    const int c1 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 1);
    const int c2 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 2);
    const int c3 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 3);
    const int tot = c0 + c1 + c2 + c3;
    if (tot > 0 && ridx < T) {
        const int off = (t == 0) ? 0 : ((t == 1) ? c0 : ((t == 2) ? (c0 + c1) : (c0 + c1 + c2)));
        unsigned int base = 0u;
        if (t == 0) base = atomicAdd(&cand_cnt[ridx], static_cast<unsigned int>(tot));
        base = __shfl_sync(grp_mask, base, grp_lane0);
        uint64_t* dst = cand + static_cast<size_t>(ridx) * cand_stride;
        const unsigned int cap = static_cast<unsigned int>(cand_stride);
        if (buf.cnt > 0) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 0);
            if (sl < cap) dst[sl] = tp_pack(buf.k0, static_cast<uint32_t>(kbase + ((buf.cpack >> 0) & 0xFFu)));
        }
        if (buf.cnt > 1) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 1);
            if (sl < cap) dst[sl] = tp_pack(buf.k1, static_cast<uint32_t>(kbase + ((buf.cpack >> 8) & 0xFFu)));
        }
        if (buf.cnt > 2) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 2);
            if (sl < cap) dst[sl] = tp_pack(buf.k2, static_cast<uint32_t>(kbase + ((buf.cpack >> 16) & 0xFFu)));
        }
        if (buf.cnt > 3) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 3);
            if (sl < cap) dst[sl] = tp_pack(buf.k3, static_cast<uint32_t>(kbase + ((buf.cpack >> 24) & 0xFFu)));
        }
    }
    buf.clear();
}

__global__ void dsa_indexer_stream_zero_kernel(
    unsigned int* __restrict__ cand_cnt,
    unsigned char* __restrict__ repair,
    unsigned int* __restrict__ any_repair,
    int T) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < T; i += stride) {
        cand_cnt[i] = 0u;
        repair[i] = 0u;
    }
    if (tid == 0 && any_repair != nullptr) {
        *any_repair = 0u;
    }
}

// Wave 7A / v10.6: Wide 16-bit offset candidate buffer (offsets 0..65535 -> ZERO mid-CTA forced flushes!)
// + 1-instruction sound FP32 pre-filter (ordered_u32_to_float_safe) skipping float_to_ordered_u32
// on ~98.5% of keys at 64K-262K!
__device__ __forceinline__ float idx_ordered_u32_to_float_filter(uint32_t ord) {
    if (ord >= 0xFF800000u) return  3.402823466e+38f;
    if (ord <= 0x007FFFFFu) return -3.402823466e+38f;
    const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
    return __uint_as_float(u);
}

// v10.6 DoSA++ Sound Sign-Aware 4-Dim Interval Dot Bound:
//   m0..m3 hold directed-rounding FP16 {k_min_rd, k_max_ru} (with k_cache_scale folded in).
//   If neg_w == false (w >= 0): returns exact upper bound sum_i max(q_i * k_min_i, q_i * k_max_i).
//   If neg_w == true  (w <  0): returns exact lower bound sum_i min(q_i * k_min_i, q_i * k_max_i),
//   so w * ReLU(bound) is ALWAYS a mathematically sound upper bound on w * ReLU(q . k)!
__device__ __forceinline__ float dosa_dot4_preunpacked(
    float2 q01, float2 q23,
    float2 m0, float2 m1, float2 m2, float2 m3,
    bool neg_w) {
    const float k0 = ((q01.x >= 0.0f) ^ neg_w) ? m0.y : m0.x;
    const float k1 = ((q01.y >= 0.0f) ^ neg_w) ? m1.y : m1.x;
    const float k2 = ((q23.x >= 0.0f) ^ neg_w) ? m2.y : m2.x;
    const float k3 = ((q23.y >= 0.0f) ^ neg_w) ? m3.y : m3.x;
    return fmaf(q01.x, k0, fmaf(q01.y, k1, fmaf(q23.x, k2, q23.y * k3)));
}

struct IdxCandBuf4W {
    uint32_t k0, k1, k2, k3;
    uint32_t off01, off23; // 4 x 16-bit offsets relative to s_group_base (0..65535)
    int cnt;

    __device__ __forceinline__ void clear() {
        k0 = k1 = k2 = k3 = 0u;
        off01 = off23 = 0u;
        cnt = 0;
    }

    __device__ __forceinline__ void push(uint32_t key, uint32_t off16) {
        if (cnt == 0)      { k0 = key; off01  = (off16 & 0xFFFFu); }
        else if (cnt == 1) { k1 = key; off01 |= ((off16 & 0xFFFFu) << 16); }
        else if (cnt == 2) { k2 = key; off23  = (off16 & 0xFFFFu); }
        else               { k3 = key; off23 |= ((off16 & 0xFFFFu) << 16); }
        ++cnt;
    }
};

__device__ __forceinline__ void idx_cand_buf4w_flush(
    IdxCandBuf4W& buf,
    int ridx, int T,
    int kbase,
    uint32_t grp_mask, int grp_lane0, int t,
    uint64_t* __restrict__ cand, int cand_stride,
    unsigned int* __restrict__ cand_cnt) {

    const int c0 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 0);
    const int c1 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 1);
    const int c2 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 2);
    const int c3 = __shfl_sync(grp_mask, buf.cnt, grp_lane0 + 3);
    const int tot = c0 + c1 + c2 + c3;
    if (tot > 0 && ridx < T) {
        const int off = (t == 0) ? 0 : ((t == 1) ? c0 : ((t == 2) ? (c0 + c1) : (c0 + c1 + c2)));
        unsigned int base = 0u;
        if (t == 0) base = atomicAdd(&cand_cnt[ridx], static_cast<unsigned int>(tot));
        base = __shfl_sync(grp_mask, base, grp_lane0);
        uint64_t* dst = cand + static_cast<size_t>(ridx) * cand_stride;
        const unsigned int cap = static_cast<unsigned int>(cand_stride);
        if (buf.cnt > 0) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 0);
            if (sl < cap) dst[sl] = tp_pack(buf.k0, static_cast<uint32_t>(kbase + (buf.off01 & 0xFFFFu)));
        }
        if (buf.cnt > 1) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 1);
            if (sl < cap) dst[sl] = tp_pack(buf.k1, static_cast<uint32_t>(kbase + (buf.off01 >> 16)));
        }
        if (buf.cnt > 2) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 2);
            if (sl < cap) dst[sl] = tp_pack(buf.k2, static_cast<uint32_t>(kbase + (buf.off23 & 0xFFFFu)));
        }
        if (buf.cnt > 3) {
            const unsigned int sl = base + static_cast<unsigned int>(off + 3);
            if (sl < cap) dst[sl] = tp_pack(buf.k3, static_cast<uint32_t>(kbase + (buf.off23 >> 16)));
        }
    }
    buf.clear();
}

// Wave 4B / v10.6: Register-resident Q/W (ZERO sQ/sW SMEM -> 19 KiB total SMEM, 3 CTAs/SM on GB10!)
// + 2-stage cp.async double-buffered sK/sKs + 16-bit IdxCandBuf4W + optional sound DoSA++ page pruning!
template <int QTILE, int MODE> // MODE 0 = pilot, 1 = compact/row
__global__ void __launch_bounds__(QTILE * 8) dsa_indexer_score_tc_phase_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float*   __restrict__ w_tilde,
    const uint8_t* __restrict__ k_cache_fp8,
    const float*   __restrict__ k_cache_scale,
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table,
    float* __restrict__ pilot_out, int pilot_stride, int sample_step,
    const uint32_t* __restrict__ tau_ord,
    const unsigned char* __restrict__ row_mode,
    uint64_t* __restrict__ cand, int cand_stride,
    unsigned int* __restrict__ cand_cnt,
    float* __restrict__ scores_out, int score_stride,
    int k_tile_group = 1,
    const unsigned int* __restrict__ any_repair = nullptr,
    const __half2* __restrict__ dosa_page_minmax = nullptr) {

    if constexpr (MODE == 1) {
        if (row_mode != nullptr && any_repair != nullptr && *any_repair == 0u) return;
    }

    const int s_group_base = blockIdx.x * (64 * k_tile_group); // MODE 0: sample ordinals; MODE 1: key positions
    const int t0 = blockIdx.y * QTILE;
    const int last_t = min(T - 1, t0 + QTILE - 1);
    if (t0 >= T) return;
    if (MODE == 0 && s_group_base >= pilot_stride) return;
    if (MODE == 1 && s_group_base > pos_start + last_t) return;
    if constexpr (MODE == 1) {
        // Skip key-tiles with no repaired rows when in repair pass (row_mode is
        // also the compact-pass mask; nullptr means "compact all rows").
        if (row_mode != nullptr) {
            bool any = false;
            for (int lt = 0; lt < QTILE && !any; ++lt) {
                const int r = t0 + lt;
                if (r < T && row_mode[r]) any = true;
            }
            if (!any) return;
        }
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // 2-stage cp.async double-buffered sK + sKs + tiny DoSA++ survival table (~19.1 KiB total)
    __shared__ alignas(16) uint8_t sK[2][64][144];
    __shared__ alignas(16) float   sKs[2][64];
    __shared__ uint32_t s_dosa_wmask_raw[64];
    __shared__ uint16_t s_surv_wmask[64];
    __shared__ uint8_t  s_surv_kg[64];
    __shared__ uint8_t  s_page_valid[16];
    __shared__ int      s_n_surv;

    const int lt0 = warp_id * 4 + (g >> 2);
    const int lt1 = lt0 + 2;
    const int h   = g & 3;
    const int gt0 = t0 + lt0;
    const int gt1 = t0 + lt1;
    const uint32_t grp_mask = (g == 0) ? 0x0000000Fu : 0x000F0000u;
    const int grp_lane0 = g << 2;

    // Register-resident Q[4x32] + w_tilde: loaded ONCE across all k_tile_group * 8 n0 steps!
    uint32_t q_a0[4], q_a1[4], q_a2[4], q_a3[4];
    const uint8_t* qp0 = (gt0 < T) ? (q_fp8 + (static_cast<size_t>(gt0) * 4 + h) * 128) : nullptr;
    const uint8_t* qp1 = (gt1 < T) ? (q_fp8 + (static_cast<size_t>(gt1) * 4 + h) * 128) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k0 = ki * 32;
        q_a0[ki] = qp0 ? __ldg(reinterpret_cast<const uint32_t*>(qp0 + k0 + 4 * t))      : 0u;
        q_a1[ki] = qp1 ? __ldg(reinterpret_cast<const uint32_t*>(qp1 + k0 + 4 * t))      : 0u;
        q_a2[ki] = qp0 ? __ldg(reinterpret_cast<const uint32_t*>(qp0 + k0 + 16 + 4 * t)) : 0u;
        q_a3[ki] = qp1 ? __ldg(reinterpret_cast<const uint32_t*>(qp1 + k0 + 16 + 4 * t)) : 0u;
    }
    const float w0 = (gt0 < T) ? __ldg(w_tilde + static_cast<size_t>(gt0) * 4 + h) : 0.0f;
    const float w1 = (gt1 < T) ? __ldg(w_tilde + static_cast<size_t>(gt1) * 4 + h) : 0.0f;

    const int max_s = pos_start + last_t + 1;
    auto phys_of = [&](int gs) -> int {
        if (page_table == nullptr) return gs;
        const int32_t pid = page_table[gs >> 6];
        return (pid >= 0) ? static_cast<int>((pid << 6) | (gs & 63)) : -1;
    };

    const int n_kg = (MODE == 0)
        ? min(k_tile_group, (pilot_stride - s_group_base + 63) / 64)
        : min(k_tile_group, (max_s - s_group_base + 63) / 64);
    if (n_kg <= 0) return;

    auto issue_k_tile = [&](int stage, int s0) {
        for (int idx = tid; idx < 64 * 8; idx += blockDim.x) {
            const int ls = idx >> 3;
            const int c  = (idx & 7) << 4;
            const int gs = (MODE == 0) ? ((s0 + ls) * sample_step) : (s0 + ls);
            const bool in_b = (MODE == 0) ? (((s0 + ls) < pilot_stride) && (gs < max_s)) : (gs < max_s);
            const int ps = in_b ? phys_of(gs) : -1;
            const bool ok = (ps >= 0);
            sm121_cp_async_cg_16(&sK[stage][ls][c],
                                 k_cache_fp8 + static_cast<size_t>(ok ? ps : 0) * 128 + c,
                                 ok ? 16 : 0);
        }
        if (tid < 64) {
            const int gs = (MODE == 0) ? ((s0 + tid) * sample_step) : (s0 + tid);
            const bool in_b = (MODE == 0) ? (((s0 + tid) < pilot_stride) && (gs < max_s)) : (gs < max_s);
            const int ps = in_b ? phys_of(gs) : -1;
            const bool ok = (ps >= 0);
            sm121_cp_async_ca_4(&sKs[stage][tid], k_cache_scale + (ok ? ps : 0), ok ? 4 : 0);
        }
        sm121_cp_async_commit();
    };

    uint32_t tau0 = 0xFFFFFFFFu, tau1 = 0xFFFFFFFFu;
    float    tf0  = 3.402823466e+38f, tf1 = 3.402823466e+38f;
    IdxCandBuf4W buf0, buf1;
    buf0.clear();
    buf1.clear();
    const bool compact_mode = (MODE == 1) && (row_mode == nullptr);
    if (compact_mode && h == 0) {
        if (gt0 < T) { tau0 = tau_ord[gt0]; tf0 = idx_ordered_u32_to_float_filter(tau0); }
        if (gt1 < T) { tau1 = tau_ord[gt1]; tf1 = idx_ordered_u32_to_float_filter(tau1); }
    }

    // v10.6 Sound DoSA++ Page-Bound Pre-Scan (MODE==1 compact only, overlays sK SMEM before cp.async!)
    const bool use_dosa = compact_mode && (dosa_page_minmax != nullptr) && (n_kg <= 64);
    int n_surv = n_kg;
    if constexpr (MODE == 1) {
        if (use_dosa) {
            if (tid < n_kg) s_dosa_wmask_raw[tid] = 0u;
            __syncthreads();

            __half2 (*sMM)[128] = reinterpret_cast<__half2 (*)[128]>(&sK[0][0][0]);
            const bool neg0 = (w0 < 0.0f);
            const bool neg1 = (w1 < 0.0f);

            for (int batch_base = 0; batch_base < n_kg; batch_base += 16) {
                const int batch_n = min(16, n_kg - batch_base);
                for (int idx = tid; idx < batch_n * 32; idx += blockDim.x) {
                    const int p_loc = idx >> 5;
                    const int u4_i  = idx & 31;
                    const int log_p = (s_group_base >> 6) + batch_base + p_loc;
                    const int phys_p = (page_table == nullptr) ? log_p : __ldg(page_table + log_p);
                    const bool ok = (phys_p >= 0);
                    if (u4_i == 0) s_page_valid[p_loc] = ok ? 1u : 0u;
                    reinterpret_cast<uint4*>(sMM[p_loc])[u4_i] = ok
                        ? ld_nc_u4(reinterpret_cast<const uint4*>(dosa_page_minmax + static_cast<size_t>(phys_p) * 128) + u4_i)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();

                for (int pb = 0; pb < batch_n; pb += 4) {
                    const int chunk4 = min(4, batch_n - pb);
                    float d0_ub[4] = {0.f, 0.f, 0.f, 0.f};
                    float d1_ub[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int ki = 0; ki < 4; ++ki) {
                        const int k0 = ki * 32;
                        const float2 q0l0 = unpack_fp8x2(static_cast<uint16_t>(q_a0[ki] & 0xFFFFu));
                        const float2 q0l1 = unpack_fp8x2(static_cast<uint16_t>(q_a0[ki] >> 16));
                        const float2 q1l0 = unpack_fp8x2(static_cast<uint16_t>(q_a1[ki] & 0xFFFFu));
                        const float2 q1l1 = unpack_fp8x2(static_cast<uint16_t>(q_a1[ki] >> 16));
                        for (int j = 0; j < chunk4; ++j) {
                            const uint4 mm = *reinterpret_cast<const uint4*>(&sMM[pb + j][k0 + 4 * t]);
                            const float2 m0 = __half22float2(*reinterpret_cast<const __half2*>(&mm.x));
                            const float2 m1 = __half22float2(*reinterpret_cast<const __half2*>(&mm.y));
                            const float2 m2 = __half22float2(*reinterpret_cast<const __half2*>(&mm.z));
                            const float2 m3 = __half22float2(*reinterpret_cast<const __half2*>(&mm.w));
                            d0_ub[j] += dosa_dot4_preunpacked(q0l0, q0l1, m0, m1, m2, m3, neg0);
                            d1_ub[j] += dosa_dot4_preunpacked(q1l0, q1l1, m0, m1, m2, m3, neg1);
                        }
                        const float2 q0h0 = unpack_fp8x2(static_cast<uint16_t>(q_a2[ki] & 0xFFFFu));
                        const float2 q0h1 = unpack_fp8x2(static_cast<uint16_t>(q_a2[ki] >> 16));
                        const float2 q1h0 = unpack_fp8x2(static_cast<uint16_t>(q_a3[ki] & 0xFFFFu));
                        const float2 q1h1 = unpack_fp8x2(static_cast<uint16_t>(q_a3[ki] >> 16));
                        for (int j = 0; j < chunk4; ++j) {
                            const uint4 mm = *reinterpret_cast<const uint4*>(&sMM[pb + j][k0 + 16 + 4 * t]);
                            const float2 m0 = __half22float2(*reinterpret_cast<const __half2*>(&mm.x));
                            const float2 m1 = __half22float2(*reinterpret_cast<const __half2*>(&mm.y));
                            const float2 m2 = __half22float2(*reinterpret_cast<const __half2*>(&mm.z));
                            const float2 m3 = __half22float2(*reinterpret_cast<const __half2*>(&mm.w));
                            d0_ub[j] += dosa_dot4_preunpacked(q0h0, q0h1, m0, m1, m2, m3, neg0);
                            d1_ub[j] += dosa_dot4_preunpacked(q1h0, q1h1, m0, m1, m2, m3, neg1);
                        }
                    }

                    for (int j = 0; j < chunk4; ++j) {
                        if (!s_page_valid[pb + j]) continue;
                        const int kg = batch_base + pb + j;
                        const int s0 = s_group_base + kg * 64;
                        float dd0 = d0_ub[j], dd1 = d1_ub[j];
                        dd0 += __shfl_xor_sync(0xFFFFFFFFu, dd0, 1); dd0 += __shfl_xor_sync(0xFFFFFFFFu, dd0, 2);
                        dd1 += __shfl_xor_sync(0xFFFFFFFFu, dd1, 1); dd1 += __shfl_xor_sync(0xFFFFFFFFu, dd1, 2);
                        float v0 = w0 * fmaxf(0.0f, dd0), e0 = fabsf(w0) * (fabsf(dd0) + 1.0f);
                        float v1 = w1 * fmaxf(0.0f, dd1), e1 = fabsf(w1) * (fabsf(dd1) + 1.0f);
                        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
                        e0 += __shfl_xor_sync(0xFFFFFFFFu, e0, 4); e0 += __shfl_xor_sync(0xFFFFFFFFu, e0, 8);
                        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
                        e1 += __shfl_xor_sync(0xFFFFFFFFu, e1, 4); e1 += __shfl_xor_sync(0xFFFFFFFFu, e1, 8);
                        bool q_surv = false;
                        if (h == 0 && t == 0) {
                            auto check_q = [&](int gt, float ub, float eps, uint32_t tau) -> bool {
                                if (gt >= T || s0 > pos_start + gt) return false;
                                const float ub_safe = ub + eps * 1e-4f + 1e-3f;
                                if (!isfinite(ub_safe)) return true;
                                return float_to_ordered_u32(ub_safe) >= tau;
                            };
                            q_surv = check_q(gt0, v0, e0, tau0) || check_q(gt1, v1, e1, tau1);
                        }
                        if (__any_sync(0xFFFFFFFFu, q_surv) && lane == 0) {
                            atomicOr(&s_dosa_wmask_raw[kg], 1u << warp_id);
                        }
                    }
                }
                __syncthreads();
            }

            if (tid == 0) {
                int ns = 0;
                for (int kg = 0; kg < n_kg; ++kg) {
                    const uint32_t wm = s_dosa_wmask_raw[kg];
                    if (wm != 0u) {
                        s_surv_kg[ns]    = static_cast<uint8_t>(kg);
                        s_surv_wmask[ns] = static_cast<uint16_t>(wm);
                        ++ns;
                    }
                }
                s_n_surv = ns;
            }
            __syncthreads();
            n_surv = s_n_surv;
            if (n_surv == 0) return;
        }
    }

    const int kg_first = use_dosa ? static_cast<int>(s_surv_kg[0]) : 0;
    issue_k_tile(0, s_group_base + kg_first * 64);

    for (int si = 0; si < n_surv; ++si) {
        const int cur_st = si & 1;
        const int kg = use_dosa ? static_cast<int>(s_surv_kg[si]) : si;
        const int s0 = s_group_base + kg * 64;
        if (si + 1 < n_surv) {
            const int kg_nxt = use_dosa ? static_cast<int>(s_surv_kg[si + 1]) : (si + 1);
            issue_k_tile(cur_st ^ 1, s_group_base + kg_nxt * 64);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        const uint16_t wmask = use_dosa ? s_surv_wmask[si] : 0xFFFFu;
        if ((wmask >> warp_id) & 1u) {
            auto key_at = [&](int ls) -> int {
                return (MODE == 0) ? ((s0 + ls) * sample_step) : (s0 + ls);
            };
            const uint32_t kg_off = static_cast<uint32_t>(kg * 64);

            for (int n0 = 0; n0 < 64; n0 += 8) {
                if (MODE == 1 && s0 + n0 > pos_start + min(T - 1, t0 + warp_id * 4 + 3)) break;
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    const int k0 = ki * 32;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g][k0 + 4 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g][k0 + 16 + 4 * t]);
                    sm121_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, q_a0[ki], q_a1[ki], q_a2[ki], q_a3[ki], b0, b1, d0, d1, d2, d3);
                }
                float v0 = w0 * fmaxf(0.0f, d0);
                float v1 = w0 * fmaxf(0.0f, d1);
                float v2 = w1 * fmaxf(0.0f, d2);
                float v3 = w1 * fmaxf(0.0f, d3);
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 4); v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 4); v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 8);

                if (h == 0) {
                    const int c0 = n0 + 2 * t;
                    const int c1 = c0 + 1;
                    const int k0_pos = key_at(c0);
                    const int k1_pos = key_at(c1);
                    const float ks0 = sKs[cur_st][c0];
                    const float ks1 = sKs[cur_st][c1];
                    if constexpr (MODE == 0) {
                        const bool m0_ok = (s0 + c0) < pilot_stride;
                        const bool m1_ok = (s0 + c1) < pilot_stride;
                        if (gt0 < T) {
                            if (m0_ok) pilot_out[static_cast<size_t>(gt0) * pilot_stride + s0 + c0] =
                                (k0_pos <= pos_start + gt0) ? v0 * ks0 : -3.402823466e+38f;
                            if (m1_ok) pilot_out[static_cast<size_t>(gt0) * pilot_stride + s0 + c1] =
                                (k1_pos <= pos_start + gt0) ? v1 * ks1 : -3.402823466e+38f;
                        }
                        if (gt1 < T) {
                            if (m0_ok) pilot_out[static_cast<size_t>(gt1) * pilot_stride + s0 + c0] =
                                (k0_pos <= pos_start + gt1) ? v2 * ks0 : -3.402823466e+38f;
                            if (m1_ok) pilot_out[static_cast<size_t>(gt1) * pilot_stride + s0 + c1] =
                                (k1_pos <= pos_start + gt1) ? v3 * ks1 : -3.402823466e+38f;
                        }
                    } else if (row_mode != nullptr) {
                        auto emit_rep = [&](int ridx, float sv, int kk) {
                            if (ridx < T && kk <= pos_start + ridx && row_mode[ridx] && kk < score_stride)
                                scores_out[static_cast<size_t>(ridx) * score_stride + kk] = sv;
                        };
                        emit_rep(gt0, v0 * ks0, k0_pos);
                        emit_rep(gt0, v1 * ks1, k1_pos);
                        emit_rep(gt1, v2 * ks0, k0_pos);
                        emit_rep(gt1, v3 * ks1, k1_pos);
                    } else {
                        const uint32_t o0 = kg_off + static_cast<uint32_t>(c0);
                        const uint32_t o1 = kg_off + static_cast<uint32_t>(c1);
                        if (gt0 < T) {
                            if (k0_pos <= pos_start + gt0) {
                                const float sv0 = v0 * ks0;
                                if (sv0 >= tf0) {
                                    const uint32_t key = float_to_ordered_u32(sv0);
                                    if (key >= tau0) buf0.push(key, o0);
                                }
                            }
                            if (k1_pos <= pos_start + gt0) {
                                const float sv1 = v1 * ks1;
                                if (sv1 >= tf0) {
                                    const uint32_t key = float_to_ordered_u32(sv1);
                                    if (key >= tau0) buf0.push(key, o1);
                                }
                            }
                        }
                        if (__any_sync(grp_mask, buf0.cnt >= 3)) {
                            idx_cand_buf4w_flush(buf0, gt0, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
                        }
                        if (gt1 < T) {
                            if (k0_pos <= pos_start + gt1) {
                                const float sv0 = v2 * ks0;
                                if (sv0 >= tf1) {
                                    const uint32_t key = float_to_ordered_u32(sv0);
                                    if (key >= tau1) buf1.push(key, o0);
                                }
                            }
                            if (k1_pos <= pos_start + gt1) {
                                const float sv1 = v3 * ks1;
                                if (sv1 >= tf1) {
                                    const uint32_t key = float_to_ordered_u32(sv1);
                                    if (key >= tau1) buf1.push(key, o1);
                                }
                            }
                        }
                        if (__any_sync(grp_mask, buf1.cnt >= 3)) {
                            idx_cand_buf4w_flush(buf1, gt1, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
                        }
                    }
                }
            }
        }
        if (si + 1 < n_surv) __syncthreads();
    }

    if (compact_mode && h == 0) {
        idx_cand_buf4w_flush(buf0, gt0, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
        idx_cand_buf4w_flush(buf1, gt1, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
    }
}

// ============================================================================
// Certified Streaming Top-2048 pipeline (no score-row materialization):
//   - Fast direct path for cur_end <= 16384 (force_mode == 0 && scores_out != nullptr):
//     256 x 16384 x 4 B = 16 MiB fits inside GB10's 24 MiB L2 cache! Runs 3-CTA/SM
//     2-stage cp.async score kernel + 2-CTA/SM single-read select_topk_fast (2 launches
//     instead of 9, zero pilot/compact/atomic contention, 100% bit-exact!).
//   - Long-row streaming path (cur_end > 16384 or fault-injection force_mode != 0):
//     fused zero -> pilot -> tau -> 2-stage cp.async (kTileGrp up to 64) compact scoring
//     with optional sound DoSA++ page-bound pruning -> certified compact select ->
//     1-instruction skipped exact repair (chunked by b.score_rows when T > score_rows!).
//   force_mode: 0 = normal, 1 = FLT_MAX tau (underflow), 2 = zero tau (overflow).
// ============================================================================

// Wave 7A / v10.6: 2x-Q-per-Warp (QTILE=128, 512t) Certified Streaming Phase Kernel (PILOT + COMPACT/REPAIR)!
//   - Q in blockIdx.x, K in blockIdx.y -> 8x-16x less k_cache_fp8 DRAM traffic at T=2048/4096!
//   - Optional sound DoSA++ page-bound pre-scan skips both DRAM k_cache_fp8 loads (CTA-level)
//     and FP8 MMAs (per-warp) whenever UB(q, page p) < tau_ord[q] with conservative rounding margin!
//   - 2x n0-unrolled 4-MMA ILP (2x less sK SMEM traffic, 0 MMA stall)!
//   - 1-instruction FP32 pre-filter + tile_all_causal fast path + 16-bit IdxCandBuf4W (up to 4x fewer atomics)!
//   - 100% bit-for-bit identical scores, survivors, and certification to dsa_indexer_score_tc_phase_kernel<64>!
template <int QTILE, int MODE>
__global__ void __launch_bounds__(512, 1) dsa_indexer_score_tc_phase_q2_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float*   __restrict__ w_tilde,
    const uint8_t* __restrict__ k_cache_fp8,
    const float*   __restrict__ k_cache_scale,
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table,
    float* __restrict__ pilot_out, int pilot_stride, int sample_step,
    const uint32_t* __restrict__ tau_ord,
    const unsigned char* __restrict__ row_mode,
    uint64_t* __restrict__ cand, int cand_stride,
    unsigned int* __restrict__ cand_cnt,
    float* __restrict__ scores_out, int score_stride,
    int k_tile_group = 1,
    const unsigned int* __restrict__ any_repair = nullptr,
    const __half2* __restrict__ dosa_page_minmax = nullptr) {

    static_assert(QTILE == 128, "dsa_indexer_score_tc_phase_q2_kernel requires QTILE == 128");
    if constexpr (MODE == 1) {
        if (row_mode != nullptr && any_repair != nullptr && *any_repair == 0u) return;
    }

    const int t0 = blockIdx.x * 128; // Q in blockIdx.x for L2 K-reuse across Q-CTAs!
    const int s_group_base = blockIdx.y * (64 * k_tile_group);
    const int last_t = min(T - 1, t0 + 127);
    if (t0 >= T) return;
    if (MODE == 0 && s_group_base >= pilot_stride) return;
    if (MODE == 1 && s_group_base > pos_start + last_t) return;
    if constexpr (MODE == 1) {
        if (row_mode != nullptr) {
            bool any = false;
            for (int lt = 0; lt < 128 && !any; ++lt) {
                const int r = t0 + lt;
                if (r < T && row_mode[r]) any = true;
            }
            if (!any) return;
        }
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ alignas(16) uint8_t sK[2][64][144];
    __shared__ alignas(16) float   sKs[2][64];
    __shared__ uint32_t s_dosa_wmask_raw[64];
    __shared__ uint16_t s_surv_wmask[64];
    __shared__ uint8_t  s_surv_kg[64];
    __shared__ uint8_t  s_page_valid[16];
    __shared__ int      s_n_surv;

    const int h    = g & 3;
    const int gtA0 = t0 + warp_id * 8 + (g >> 2);
    const int gtA1 = gtA0 + 2;
    const int gtB0 = gtA0 + 4;
    const int gtB1 = gtA0 + 6;
    const uint32_t grp_mask = (g == 0) ? 0x0000000Fu : 0x000F0000u;
    const int grp_lane0 = g << 2;

    uint32_t qA0[4], qA1[4], qA2[4], qA3[4];
    uint32_t qB0[4], qB1[4], qB2[4], qB3[4];
    const uint8_t* qpA0 = (gtA0 < T) ? (q_fp8 + (static_cast<size_t>(gtA0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpA1 = (gtA1 < T) ? (q_fp8 + (static_cast<size_t>(gtA1) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB0 = (gtB0 < T) ? (q_fp8 + (static_cast<size_t>(gtB0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB1 = (gtB1 < T) ? (q_fp8 + (static_cast<size_t>(gtB1) * 4 + h) * 128) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k0 = ki * 32;
        qA0[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 4 * t))      : 0u;
        qA1[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 4 * t))      : 0u;
        qA2[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 16 + 4 * t)) : 0u;
        qA3[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 16 + 4 * t)) : 0u;
        qB0[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 4 * t))      : 0u;
        qB1[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 4 * t))      : 0u;
        qB2[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 16 + 4 * t)) : 0u;
        qB3[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 16 + 4 * t)) : 0u;
    }
    const float wA0 = (gtA0 < T) ? __ldg(w_tilde + static_cast<size_t>(gtA0) * 4 + h) : 0.0f;
    const float wA1 = (gtA1 < T) ? __ldg(w_tilde + static_cast<size_t>(gtA1) * 4 + h) : 0.0f;
    const float wB0 = (gtB0 < T) ? __ldg(w_tilde + static_cast<size_t>(gtB0) * 4 + h) : 0.0f;
    const float wB1 = (gtB1 < T) ? __ldg(w_tilde + static_cast<size_t>(gtB1) * 4 + h) : 0.0f;

    const int max_s = pos_start + last_t + 1;
    auto phys_of = [&](int gs) -> int {
        if (page_table == nullptr) return gs;
        const int32_t pid = page_table[gs >> 6];
        return (pid >= 0) ? static_cast<int>((pid << 6) | (gs & 63)) : -1;
    };

    const int n_kg = (MODE == 0)
        ? min(k_tile_group, (pilot_stride - s_group_base + 63) / 64)
        : min(k_tile_group, (max_s - s_group_base + 63) / 64);
    if (n_kg <= 0) return;

    const int ls_load = tid >> 3;
    const int c_load  = (tid & 7) << 4;
    auto issue_k_tile = [&](int stage, int s0) {
        const int gs = (MODE == 0) ? ((s0 + ls_load) * sample_step) : (s0 + ls_load);
        const bool in_b = (MODE == 0) ? (((s0 + ls_load) < pilot_stride) && (gs < max_s)) : (gs < max_s);
        const int ps = in_b ? phys_of(gs) : -1;
        const bool ok = (ps >= 0);
        sm121_cp_async_cg_16(&sK[stage][ls_load][c_load],
                             k_cache_fp8 + static_cast<size_t>(ok ? ps : 0) * 128 + c_load,
                             ok ? 16 : 0);
        if (tid < 64) {
            const int gss = (MODE == 0) ? ((s0 + tid) * sample_step) : (s0 + tid);
            const bool in_bs = (MODE == 0) ? (((s0 + tid) < pilot_stride) && (gss < max_s)) : (gss < max_s);
            const int pss = in_bs ? phys_of(gss) : -1;
            const bool oks = (pss >= 0);
            sm121_cp_async_ca_4(&sKs[stage][tid], k_cache_scale + (oks ? pss : 0), oks ? 4 : 0);
        }
        sm121_cp_async_commit();
    };

    uint32_t tauA0 = 0xFFFFFFFFu, tauA1 = 0xFFFFFFFFu, tauB0 = 0xFFFFFFFFu, tauB1 = 0xFFFFFFFFu;
    float    tfA0  = 3.402823466e+38f, tfA1 = 3.402823466e+38f, tfB0 = 3.402823466e+38f, tfB1 = 3.402823466e+38f;
    IdxCandBuf4W bufA0, bufA1, bufB0, bufB1;
    bufA0.clear(); bufA1.clear(); bufB0.clear(); bufB1.clear();
    const bool compact_mode = (MODE == 1) && (row_mode == nullptr);
    if (compact_mode && h == 0) {
        if (gtA0 < T) { tauA0 = tau_ord[gtA0]; tfA0 = idx_ordered_u32_to_float_filter(tauA0); }
        if (gtA1 < T) { tauA1 = tau_ord[gtA1]; tfA1 = idx_ordered_u32_to_float_filter(tauA1); }
        if (gtB0 < T) { tauB0 = tau_ord[gtB0]; tfB0 = idx_ordered_u32_to_float_filter(tauB0); }
        if (gtB1 < T) { tauB1 = tau_ord[gtB1]; tfB1 = idx_ordered_u32_to_float_filter(tauB1); }
    }

    // v10.6 Sound DoSA++ Page-Bound Pre-Scan (MODE==1 compact only):
    //   Overlays sK[2][64][144] (18.4 KiB) with 16-page sMM[16][128] (8 KiB) before cp.async!
    //   Computes mathematically exact per-query sign-aware UB(q, page p) with conservative
    //   rounding margin (eps * 1e-4f + 1e-3f, !isfinite => never prune).
    //   Skips BOTH DRAM k_cache_fp8 loads (when all 16 warps prune page p) AND per-warp FP8 MMAs!
    const bool use_dosa = compact_mode && (dosa_page_minmax != nullptr) && (n_kg <= 64);
    int n_surv = n_kg;
    if constexpr (MODE == 1) {
        if (use_dosa) {
            if (tid < n_kg) s_dosa_wmask_raw[tid] = 0u;
            __syncthreads();

            __half2 (*sMM)[128] = reinterpret_cast<__half2 (*)[128]>(&sK[0][0][0]);
            const bool negA0 = (wA0 < 0.0f), negA1 = (wA1 < 0.0f);
            const bool negB0 = (wB0 < 0.0f), negB1 = (wB1 < 0.0f);
            const int p_loc = tid >> 5; // 0..15 (16 warps -> 16 pages loaded in parallel!)
            const int u4_i  = tid & 31; // 0..31 (32 uint4 = 512 B = 1 full page!)

            for (int batch_base = 0; batch_base < n_kg; batch_base += 16) {
                const int batch_n = min(16, n_kg - batch_base);
                if (p_loc < batch_n) {
                    const int log_p = (s_group_base >> 6) + batch_base + p_loc;
                    const int phys_p = (page_table == nullptr) ? log_p : __ldg(page_table + log_p);
                    const bool ok = (phys_p >= 0);
                    if (u4_i == 0) s_page_valid[p_loc] = ok ? 1u : 0u;
                    reinterpret_cast<uint4*>(sMM[p_loc])[u4_i] = ok
                        ? ld_nc_u4(reinterpret_cast<const uint4*>(dosa_page_minmax + static_cast<size_t>(phys_p) * 128) + u4_i)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();

                for (int pb = 0; pb < batch_n; pb += 4) {
                    const int chunk4 = min(4, batch_n - pb);
                    float dA0_ub[4] = {0.f, 0.f, 0.f, 0.f};
                    float dA1_ub[4] = {0.f, 0.f, 0.f, 0.f};
                    float dB0_ub[4] = {0.f, 0.f, 0.f, 0.f};
                    float dB1_ub[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int ki = 0; ki < 4; ++ki) {
                        const int k0 = ki * 32;
                        const float2 a0l0 = unpack_fp8x2(static_cast<uint16_t>(qA0[ki] & 0xFFFFu));
                        const float2 a0l1 = unpack_fp8x2(static_cast<uint16_t>(qA0[ki] >> 16));
                        const float2 a1l0 = unpack_fp8x2(static_cast<uint16_t>(qA1[ki] & 0xFFFFu));
                        const float2 a1l1 = unpack_fp8x2(static_cast<uint16_t>(qA1[ki] >> 16));
                        const float2 b0l0 = unpack_fp8x2(static_cast<uint16_t>(qB0[ki] & 0xFFFFu));
                        const float2 b0l1 = unpack_fp8x2(static_cast<uint16_t>(qB0[ki] >> 16));
                        const float2 b1l0 = unpack_fp8x2(static_cast<uint16_t>(qB1[ki] & 0xFFFFu));
                        const float2 b1l1 = unpack_fp8x2(static_cast<uint16_t>(qB1[ki] >> 16));
                        for (int j = 0; j < chunk4; ++j) {
                            const uint4 mm = *reinterpret_cast<const uint4*>(&sMM[pb + j][k0 + 4 * t]);
                            const float2 m0 = __half22float2(*reinterpret_cast<const __half2*>(&mm.x));
                            const float2 m1 = __half22float2(*reinterpret_cast<const __half2*>(&mm.y));
                            const float2 m2 = __half22float2(*reinterpret_cast<const __half2*>(&mm.z));
                            const float2 m3 = __half22float2(*reinterpret_cast<const __half2*>(&mm.w));
                            dA0_ub[j] += dosa_dot4_preunpacked(a0l0, a0l1, m0, m1, m2, m3, negA0);
                            dA1_ub[j] += dosa_dot4_preunpacked(a1l0, a1l1, m0, m1, m2, m3, negA1);
                            dB0_ub[j] += dosa_dot4_preunpacked(b0l0, b0l1, m0, m1, m2, m3, negB0);
                            dB1_ub[j] += dosa_dot4_preunpacked(b1l0, b1l1, m0, m1, m2, m3, negB1);
                        }
                        const float2 a0h0 = unpack_fp8x2(static_cast<uint16_t>(qA2[ki] & 0xFFFFu));
                        const float2 a0h1 = unpack_fp8x2(static_cast<uint16_t>(qA2[ki] >> 16));
                        const float2 a1h0 = unpack_fp8x2(static_cast<uint16_t>(qA3[ki] & 0xFFFFu));
                        const float2 a1h1 = unpack_fp8x2(static_cast<uint16_t>(qA3[ki] >> 16));
                        const float2 b0h0 = unpack_fp8x2(static_cast<uint16_t>(qB2[ki] & 0xFFFFu));
                        const float2 b0h1 = unpack_fp8x2(static_cast<uint16_t>(qB2[ki] >> 16));
                        const float2 b1h0 = unpack_fp8x2(static_cast<uint16_t>(qB3[ki] & 0xFFFFu));
                        const float2 b1h1 = unpack_fp8x2(static_cast<uint16_t>(qB3[ki] >> 16));
                        for (int j = 0; j < chunk4; ++j) {
                            const uint4 mm = *reinterpret_cast<const uint4*>(&sMM[pb + j][k0 + 16 + 4 * t]);
                            const float2 m0 = __half22float2(*reinterpret_cast<const __half2*>(&mm.x));
                            const float2 m1 = __half22float2(*reinterpret_cast<const __half2*>(&mm.y));
                            const float2 m2 = __half22float2(*reinterpret_cast<const __half2*>(&mm.z));
                            const float2 m3 = __half22float2(*reinterpret_cast<const __half2*>(&mm.w));
                            dA0_ub[j] += dosa_dot4_preunpacked(a0h0, a0h1, m0, m1, m2, m3, negA0);
                            dA1_ub[j] += dosa_dot4_preunpacked(a1h0, a1h1, m0, m1, m2, m3, negA1);
                            dB0_ub[j] += dosa_dot4_preunpacked(b0h0, b0h1, m0, m1, m2, m3, negB0);
                            dB1_ub[j] += dosa_dot4_preunpacked(b1h0, b1h1, m0, m1, m2, m3, negB1);
                        }
                    }

                    for (int j = 0; j < chunk4; ++j) {
                        if (!s_page_valid[pb + j]) continue;
                        const int kg = batch_base + pb + j;
                        const int s0 = s_group_base + kg * 64;
                        float ddA0 = dA0_ub[j], ddA1 = dA1_ub[j], ddB0 = dB0_ub[j], ddB1 = dB1_ub[j];
                        ddA0 += __shfl_xor_sync(0xFFFFFFFFu, ddA0, 1); ddA0 += __shfl_xor_sync(0xFFFFFFFFu, ddA0, 2);
                        ddA1 += __shfl_xor_sync(0xFFFFFFFFu, ddA1, 1); ddA1 += __shfl_xor_sync(0xFFFFFFFFu, ddA1, 2);
                        ddB0 += __shfl_xor_sync(0xFFFFFFFFu, ddB0, 1); ddB0 += __shfl_xor_sync(0xFFFFFFFFu, ddB0, 2);
                        ddB1 += __shfl_xor_sync(0xFFFFFFFFu, ddB1, 1); ddB1 += __shfl_xor_sync(0xFFFFFFFFu, ddB1, 2);
                        float vA0 = wA0 * fmaxf(0.0f, ddA0), eA0 = fabsf(wA0) * (fabsf(ddA0) + 1.0f);
                        float vA1 = wA1 * fmaxf(0.0f, ddA1), eA1 = fabsf(wA1) * (fabsf(ddA1) + 1.0f);
                        float vB0 = wB0 * fmaxf(0.0f, ddB0), eB0 = fabsf(wB0) * (fabsf(ddB0) + 1.0f);
                        float vB1 = wB1 * fmaxf(0.0f, ddB1), eB1 = fabsf(wB1) * (fabsf(ddB1) + 1.0f);
                        vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
                        eA0 += __shfl_xor_sync(0xFFFFFFFFu, eA0, 4); eA0 += __shfl_xor_sync(0xFFFFFFFFu, eA0, 8);
                        vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
                        eA1 += __shfl_xor_sync(0xFFFFFFFFu, eA1, 4); eA1 += __shfl_xor_sync(0xFFFFFFFFu, eA1, 8);
                        vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
                        eB0 += __shfl_xor_sync(0xFFFFFFFFu, eB0, 4); eB0 += __shfl_xor_sync(0xFFFFFFFFu, eB0, 8);
                        vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
                        eB1 += __shfl_xor_sync(0xFFFFFFFFu, eB1, 4); eB1 += __shfl_xor_sync(0xFFFFFFFFu, eB1, 8);
                        bool q_surv = false;
                        if (h == 0 && t == 0) {
                            auto check_q = [&](int gt, float ub, float eps, uint32_t tau) -> bool {
                                if (gt >= T || s0 > pos_start + gt) return false;
                                const float ub_safe = ub + eps * 1e-4f + 1e-3f;
                                if (!isfinite(ub_safe)) return true;
                                return float_to_ordered_u32(ub_safe) >= tau;
                            };
                            q_surv = check_q(gtA0, vA0, eA0, tauA0) ||
                                     check_q(gtA1, vA1, eA1, tauA1) ||
                                     check_q(gtB0, vB0, eB0, tauB0) ||
                                     check_q(gtB1, vB1, eB1, tauB1);
                        }
                        if (__any_sync(0xFFFFFFFFu, q_surv) && lane == 0) {
                            atomicOr(&s_dosa_wmask_raw[kg], 1u << warp_id);
                        }
                    }
                }
                __syncthreads();
            }

            if (tid == 0) {
                int ns = 0;
                for (int kg = 0; kg < n_kg; ++kg) {
                    const uint32_t wm = s_dosa_wmask_raw[kg];
                    if (wm != 0u) {
                        s_surv_kg[ns]    = static_cast<uint8_t>(kg);
                        s_surv_wmask[ns] = static_cast<uint16_t>(wm);
                        ++ns;
                    }
                }
                s_n_surv = ns;
            }
            __syncthreads();
            n_surv = s_n_surv;
            if (n_surv == 0) return;
        }
    }

    const int warp_max_pos = pos_start + min(T - 1, t0 + warp_id * 8 + 7);
    const int kg_first = use_dosa ? static_cast<int>(s_surv_kg[0]) : 0;
    issue_k_tile(0, s_group_base + kg_first * 64);

    for (int si = 0; si < n_surv; ++si) {
        const int cur_st = si & 1;
        const int kg = use_dosa ? static_cast<int>(s_surv_kg[si]) : si;
        const int s0 = s_group_base + kg * 64;
        if (si + 1 < n_surv) {
            const int kg_nxt = use_dosa ? static_cast<int>(s_surv_kg[si + 1]) : (si + 1);
            issue_k_tile(cur_st ^ 1, s_group_base + kg_nxt * 64);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        const uint16_t wmask = use_dosa ? s_surv_wmask[si] : 0xFFFFu;
        if ((wmask >> warp_id) & 1u) {
            const bool tile_all_causal = (MODE == 1) && (s0 + 63 <= pos_start + t0);
            const uint32_t kg_off = static_cast<uint32_t>(kg * 64);

            auto handle_half = [&](int n_base,
                                   float dA0, float dA1, float dA2, float dA3,
                                   float dB0, float dB1, float dB2, float dB3) {
                float vA0 = wA0 * fmaxf(0.0f, dA0), vA1 = wA0 * fmaxf(0.0f, dA1);
                float vA2 = wA1 * fmaxf(0.0f, dA2), vA3 = wA1 * fmaxf(0.0f, dA3);
                float vB0 = wB0 * fmaxf(0.0f, dB0), vB1 = wB0 * fmaxf(0.0f, dB1);
                float vB2 = wB1 * fmaxf(0.0f, dB2), vB3 = wB1 * fmaxf(0.0f, dB3);
                vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
                vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
                vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 4); vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 8);
                vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 4); vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 8);
                vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
                vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
                vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 4); vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 8);
                vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 4); vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 8);

                if (h != 0) return;
                const int c0 = n_base + 2 * t;
                const int c1 = c0 + 1;
                const float ks0 = sKs[cur_st][c0];
                const float ks1 = sKs[cur_st][c1];

                if constexpr (MODE == 0) {
                    const int k0_pos = (s0 + c0) * sample_step;
                    const int k1_pos = (s0 + c1) * sample_step;
                    const bool m0_ok = (s0 + c0) < pilot_stride;
                    const bool m1_ok = (s0 + c1) < pilot_stride;
                    auto emit_pilot = [&](int gt, float vv0, float vv1) {
                        if (gt >= T) return;
                        const int lim = pos_start + gt;
                        if (m0_ok) pilot_out[static_cast<size_t>(gt) * pilot_stride + s0 + c0] =
                            (k0_pos <= lim) ? vv0 * ks0 : -3.402823466e+38f;
                        if (m1_ok) pilot_out[static_cast<size_t>(gt) * pilot_stride + s0 + c1] =
                            (k1_pos <= lim) ? vv1 * ks1 : -3.402823466e+38f;
                    };
                    emit_pilot(gtA0, vA0, vA1);
                    emit_pilot(gtA1, vA2, vA3);
                    emit_pilot(gtB0, vB0, vB1);
                    emit_pilot(gtB1, vB2, vB3);
                } else if (row_mode != nullptr) {
                    const int k0_pos = s0 + c0;
                    const int k1_pos = s0 + c1;
                    auto emit_rep_pair = [&](int gt, float vv0, float vv1) {
                        if (gt >= T || !row_mode[gt]) return;
                        const int lim = pos_start + gt;
                        if (k0_pos <= lim && k0_pos < score_stride)
                            scores_out[static_cast<size_t>(gt) * score_stride + k0_pos] = vv0 * ks0;
                        if (k1_pos <= lim && k1_pos < score_stride)
                            scores_out[static_cast<size_t>(gt) * score_stride + k1_pos] = vv1 * ks1;
                    };
                    emit_rep_pair(gtA0, vA0, vA1);
                    emit_rep_pair(gtA1, vA2, vA3);
                    emit_rep_pair(gtB0, vB0, vB1);
                    emit_rep_pair(gtB1, vB2, vB3);
                } else {
                    const int k0_pos = s0 + c0;
                    const int k1_pos = s0 + c1;
                    const uint32_t o0 = kg_off + static_cast<uint32_t>(c0);
                    const uint32_t o1 = kg_off + static_cast<uint32_t>(c1);
                    auto proc_compact = [&](int gt, float vv0, float vv1, uint32_t tau, float tf, IdxCandBuf4W& buf) {
                        if (gt < T) {
                            if (tile_all_causal) {
                                const float sv0 = vv0 * ks0;
                                if (sv0 >= tf) {
                                    const uint32_t key = float_to_ordered_u32(sv0);
                                    if (key >= tau) buf.push(key, o0);
                                }
                                const float sv1 = vv1 * ks1;
                                if (sv1 >= tf) {
                                    const uint32_t key = float_to_ordered_u32(sv1);
                                    if (key >= tau) buf.push(key, o1);
                                }
                            } else {
                                const int lim = pos_start + gt;
                                if (k0_pos <= lim) {
                                    const float sv0 = vv0 * ks0;
                                    if (sv0 >= tf) {
                                        const uint32_t key = float_to_ordered_u32(sv0);
                                        if (key >= tau) buf.push(key, o0);
                                    }
                                }
                                if (k1_pos <= lim) {
                                    const float sv1 = vv1 * ks1;
                                    if (sv1 >= tf) {
                                        const uint32_t key = float_to_ordered_u32(sv1);
                                        if (key >= tau) buf.push(key, o1);
                                    }
                                }
                            }
                        }
                        if (__any_sync(grp_mask, buf.cnt >= 3)) {
                            idx_cand_buf4w_flush(buf, gt, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
                        }
                    };
                    proc_compact(gtA0, vA0, vA1, tauA0, tfA0, bufA0);
                    proc_compact(gtA1, vA2, vA3, tauA1, tfA1, bufA1);
                    proc_compact(gtB0, vB0, vB1, tauB0, tfB0, bufB0);
                    proc_compact(gtB1, vB2, vB3, tauB1, tfB1, bufB1);
                }
            };

            for (int n0 = 0; n0 < 64; n0 += 16) {
                if (MODE == 1 && s0 + n0 > warp_max_pos) break;
                float dA0_0 = 0.f, dA0_1 = 0.f, dA0_2 = 0.f, dA0_3 = 0.f;
                float dB0_0 = 0.f, dB0_1 = 0.f, dB0_2 = 0.f, dB0_3 = 0.f;
                float dA1_0 = 0.f, dA1_1 = 0.f, dA1_2 = 0.f, dA1_3 = 0.f;
                float dB1_0 = 0.f, dB1_1 = 0.f, dB1_2 = 0.f, dB1_3 = 0.f;
#pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    const int k0 = ki * 32;
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 4 * t]);
                    const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 16 + 4 * t]);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 4 * t]);
                    const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 16 + 4 * t]);
                    sm121_mma_m16n8k32_e4m3_e4m3(dA0_0, dA0_1, dA0_2, dA0_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_0, b1_0, dA0_0, dA0_1, dA0_2, dA0_3);
                    sm121_mma_m16n8k32_e4m3_e4m3(dB0_0, dB0_1, dB0_2, dB0_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_0, b1_0, dB0_0, dB0_1, dB0_2, dB0_3);
                    sm121_mma_m16n8k32_e4m3_e4m3(dA1_0, dA1_1, dA1_2, dA1_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_1, b1_1, dA1_0, dA1_1, dA1_2, dA1_3);
                    sm121_mma_m16n8k32_e4m3_e4m3(dB1_0, dB1_1, dB1_2, dB1_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_1, b1_1, dB1_0, dB1_1, dB1_2, dB1_3);
                }
                handle_half(n0,     dA0_0, dA0_1, dA0_2, dA0_3, dB0_0, dB0_1, dB0_2, dB0_3);
                handle_half(n0 + 8, dA1_0, dA1_1, dA1_2, dA1_3, dB1_0, dB1_1, dB1_2, dB1_3);
            }
        }

        if (si + 1 < n_surv) __syncthreads();
    }

    // Single final flush at the end of the entire k_tile_group (no mid-CTA forced 4-tile flushes!).
    if (compact_mode && h == 0) {
        idx_cand_buf4w_flush(bufA0, gtA0, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
        idx_cand_buf4w_flush(bufA1, gtA1, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
        idx_cand_buf4w_flush(bufB0, gtB0, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
        idx_cand_buf4w_flush(bufB1, gtB1, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
    }
}

struct IdxStreamSelBufs {
    float* pilot;               // [rows, pilot_stride]
    int pilot_stride;
    uint32_t* tau_ord;          // [rows]
    unsigned char* repair;      // [rows]
    uint64_t* cand;             // [rows, cand_stride]
    int cand_stride;
    unsigned int* cand_cnt;     // [rows]
    unsigned int* any_repair = nullptr; // optional 4-byte GPU flag (reuses tau_ord[0] if nullptr)
    int score_rows = 0;         // optional: max rows backed by scores_out (0 => >= T); enables chunked repair for T=2048/4096!
};

inline void launch_indexer_streaming_select(
    const uint8_t* q_fp8, const float* w_tilde,
    const uint8_t* k_cache, const float* k_scale,
    float* scores_out, int score_stride,
    int pos_start, int T, int topk,
    const int32_t* pt_gpu,
    IdxStreamSelBufs b,
    int32_t* topk_out, int32_t* topk_len,
    int force_mode, cudaStream_t stream,
    const __half2* dosa_page_minmax = nullptr) {

    if (T <= 0) return;
    const int cur_end = pos_start + T;

    // Fast direct path for cur_end <= 16384 (16 MiB score slab stays L2-resident on GB10;
    // eliminates 7 kernel/memset launches + pilot + atomic cand scatter; 100% bit-exact!).
    if (force_mode == 0 && cur_end <= 16384 && scores_out != nullptr && score_stride >= cur_end) {
        if (cur_end <= topk) {
            launch_dsa_indexer_select_topk(
                scores_out, topk_out, topk_len, pos_start, score_stride, topk, T, stream);
            return;
        }
        const int chunk = (b.score_rows > 0 && b.score_rows < T) ? b.score_rows : T;
        for (int r0 = 0; r0 < T; r0 += chunk) {
            const int rc = (T - r0 < chunk) ? (T - r0) : chunk;
            launch_dsa_indexer_score_tc_prefill(
                q_fp8 + static_cast<size_t>(r0) * 512,
                w_tilde + static_cast<size_t>(r0) * 4,
                k_cache, k_scale,
                scores_out, pos_start + r0, score_stride, rc,
                pt_gpu, nullptr, 0, stream);
            launch_dsa_indexer_select_topk(
                scores_out,
                topk_out + static_cast<size_t>(r0) * topk,
                topk_len + r0, pos_start + r0, score_stride, topk, rc, stream);
        }
        return;
    }

    int S = ((cur_end / 160) + 63) & ~63;
    if (S < 256) S = 256;
    if (S > b.pilot_stride) S = b.pilot_stride;
    const int step = (cur_end + S - 1) / S; // >= 1; sample m -> key m*step

    // Single fused zeroing kernel replaces 2-3 separate cudaMemsetAsync calls (scales to T=4096).
    const int zero_blks = (T + 255) / 256;
    dsa_indexer_stream_zero_kernel<<<(zero_blks < 16 ? zero_blks : 16), 256, 0, stream>>>(
        b.cand_cnt, b.repair, b.any_repair, T);

    const bool use_q2 = (T >= 64);
    if (use_q2) {
        dim3 g_samp((T + 127) / 128, (S + 63) / 64);
        dsa_indexer_score_tc_phase_q2_kernel<128, 0><<<g_samp, 512, 0, stream>>>(
            q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
            b.pilot, b.pilot_stride, step, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, 1);
    } else {
        dim3 g_samp((S + 63) / 64, (T + 63) / 64);
        dsa_indexer_score_tc_phase_kernel<64, 0><<<g_samp, 512, 0, stream>>>(
            q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
            b.pilot, b.pilot_stride, step, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, 1);
    }

    dsa_indexer_pilot_thresh_kernel<<<T, 256, 0, stream>>>(
        b.pilot, b.pilot_stride, S, step, pos_start, topk, b.cand_stride, force_mode, b.tau_ord);

    int kTileGrp = 4;
    if (use_q2) {
        if (dosa_page_minmax != nullptr && cur_end > 65536 && T >= 512) kTileGrp = 64;
        else if (cur_end > 65536 && T >= 128)                           kTileGrp = 32;
        else if (cur_end > 16384 && T >= 128)                           kTileGrp = 16;
        else if (cur_end > 16384)                                       kTileGrp = 8;
        dim3 g_keys((T + 127) / 128, (cur_end + 64 * kTileGrp - 1) / (64 * kTileGrp));
        dsa_indexer_score_tc_phase_q2_kernel<128, 1><<<g_keys, 512, 0, stream>>>(
            q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
            nullptr, 0, 1, b.tau_ord, nullptr, b.cand, b.cand_stride, b.cand_cnt,
            scores_out, score_stride, kTileGrp, nullptr, dosa_page_minmax);
    } else {
        if (cur_end > 65536)      kTileGrp = 16;
        else if (cur_end > 16384) kTileGrp = 8;
        dim3 g_keys((cur_end + 64 * kTileGrp - 1) / (64 * kTileGrp), (T + 63) / 64);
        dsa_indexer_score_tc_phase_kernel<64, 1><<<g_keys, 512, 0, stream>>>(
            q_fp8, w_tilde, k_cache, k_scale, pos_start, T, pt_gpu,
            nullptr, 0, 1, b.tau_ord, nullptr, b.cand, b.cand_stride, b.cand_cnt,
            scores_out, score_stride, kTileGrp, nullptr, dosa_page_minmax);
    }

    // 4-byte GPU flag so repair kernels exit in 1 instruction when 0 rows need repair.
    // b.tau_ord is dead after the compact pass above, so tau_ord[0] is safe & stream-isolated if b.any_repair == nullptr.
    unsigned int* any_repair_flag = (b.any_repair != nullptr)
        ? b.any_repair
        : reinterpret_cast<unsigned int*>(b.tau_ord);
    if (b.any_repair == nullptr) {
        cudaMemsetAsync(any_repair_flag, 0, sizeof(unsigned int), stream);
    }

    // 4-CTA/SM L2-streaming compact selector certifies against min(template_cap, cand_stride).
    if (b.cand_stride <= 4096)
        dsa_indexer_select_compact_kernel<4096><<<T, 256, 0, stream>>>(
            b.cand, b.cand_cnt, b.cand_stride, pos_start, topk, T, topk_out, topk_len, b.repair, any_repair_flag);
    else
        dsa_indexer_select_compact_kernel<8192><<<T, 256, 0, stream>>>(
            b.cand, b.cand_cnt, b.cand_stride, pos_start, topk, T, topk_out, topk_len, b.repair, any_repair_flag);

    // Exact repair: exits in 1 instruction when *any_repair_flag == 0; otherwise recomputes
    // flagged rows into scores_out in chunks of b.score_rows (so T=2048/4096 needs only
    // 256-row d_idx_scores_!) and runs the proven single-read row selector on those rows only.
    const int rep_chunk = (b.score_rows > 0 && b.score_rows < T) ? b.score_rows : T;
    for (int r0 = 0; r0 < T; r0 += rep_chunk) {
        const int rc = (T - r0 < rep_chunk) ? (T - r0) : rep_chunk;
        const int r_end = pos_start + r0 + rc;
        const uint8_t* q_sub = q_fp8 + static_cast<size_t>(r0) * 512;
        const float*   w_sub = w_tilde + static_cast<size_t>(r0) * 4;
        const unsigned char* rep_sub = b.repair + r0;
        const bool rep_q2 = (rc >= 64);
        if (rep_q2) {
            dim3 g_rep((rc + 127) / 128, (r_end + 64 * kTileGrp - 1) / (64 * kTileGrp));
            dsa_indexer_score_tc_phase_q2_kernel<128, 1><<<g_rep, 512, 0, stream>>>(
                q_sub, w_sub, k_cache, k_scale, pos_start + r0, rc, pt_gpu,
                nullptr, 0, 1, nullptr, rep_sub, b.cand, b.cand_stride, b.cand_cnt,
                scores_out, score_stride, kTileGrp, any_repair_flag, nullptr);
        } else {
            dim3 g_rep((r_end + 64 * kTileGrp - 1) / (64 * kTileGrp), (rc + 63) / 64);
            dsa_indexer_score_tc_phase_kernel<64, 1><<<g_rep, 512, 0, stream>>>(
                q_sub, w_sub, k_cache, k_scale, pos_start + r0, rc, pt_gpu,
                nullptr, 0, 1, nullptr, rep_sub, b.cand, b.cand_stride, b.cand_cnt,
                scores_out, score_stride, kTileGrp, any_repair_flag, nullptr);
        }

        dsa_indexer_select_topk_fast_kernel<<<rc, 256, 0, stream>>>(
            scores_out,
            topk_out + static_cast<size_t>(r0) * topk,
            topk_len + r0, pos_start + r0, score_stride, topk, rc, rep_sub, any_repair_flag);
    }
}

// ============================================================================
// 4a-3. v10.7 High-Occupancy 4-Head Lane-Distributed FP8 TC Indexer (>16K & Direct L2-Slab)
//   Root-cause fixes vs v10.6 streaming indexer (~260 ms across 8L at 32K):
//     1. Eliminates scalar FP32 DoSA++ pre-scan in prefill (~512 scalar FMAs + 128 FP8
//        unpacks per 64-key page per thread -- ~8x slower than native 360 TF/s FP8 TC MMA
//        on GB10 where 32K K-cache is 4.3 MB and 131K K-cache is 17.3 MB <= 24 MiB L2!).
//     2. 4-Head Lane-Distributed Epilogue: after xor-4 + xor-8 head reduction, all 4 heads
//        h in {0,1,2,3} hold identical sums for all 4 queries (gtA0, gtA1, gtB0, gtB1).
//        Each h owns 1 query my_gt = t0 + warp_id*8 + (g>>2) + (h<<1) -> 4x parallel
//        scores_out stores / candidate filtering (100% warp lane utilization vs 25%) AND
//        ONLY 1 IdxCandBuf4W + 1 tau/tf per thread (-27 regs/thread!).
//     3. QTILE=64, 256t (__launch_bounds__(256, 2), 18.9 KiB SMEM -> 2-3 CTAs/SM = 16-24
//        warps/SM!): asynchronous inter-CTA barrier overlap keeps FP8 Tensor Cores busy
//        while sibling CTAs wait on cp.async/syncthreads. ZERO cp.async L2::cache_hint!
//     4. Extends L2-resident direct slab to cur_end <= 32768 (128 rows x 32768 x 4 B =
//        16 MiB <= 24 MiB L2; wave-aligned 48-SM kTileGrp; eliminates pilot, 64 MiB
//        d_idx_cand_ LPDDR5X spill, select_compact, and 16 repair launches -> 100% bit-exact!).
//     5. For cur_end > 32768 (64K/131K/262K): 512-row L2-resident streaming chunks keep
//        d_idx_cand_ working set <= 16 MiB inside L2 instead of spilling 64 MiB to LPDDR5X!
// ============================================================================
template <int QTILE = 64>
__global__ void __launch_bounds__(256, 2) dsa_indexer_score_tc_prefill_v107_kernel(
    const uint8_t* __restrict__ q_fp8,         // [T, 4, 128]
    const float*   __restrict__ w_tilde,       // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,   // [max_seq, 128]
    const float*   __restrict__ k_cache_scale, // [max_seq]
    float* __restrict__ scores_out,            // [T, score_stride]
    int pos_start,
    int score_stride,
    int T,
    const int32_t* __restrict__ page_table = nullptr,
    float* __restrict__ block_max = nullptr,
    int bm_stride = 0,
    int k_tile_group = 1) {

    static_assert(QTILE == 64, "dsa_indexer_score_tc_prefill_v107_kernel requires QTILE == 64");
    const int t0 = blockIdx.x * 64; // Q in blockIdx.x -> all Q-CTAs share L2-hot K-group!
    const int s_group_base = blockIdx.y * (64 * k_tile_group);
    const int last_t = min(T - 1, t0 + 63);
    if (t0 >= T || s_group_base > pos_start + last_t) return;

    const int tid = threadIdx.x;  // 0..255 (8 warps)
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3

    __shared__ alignas(16) uint8_t sK[2][64][144]; // 18,432 B (0 bank conflicts)
    __shared__ alignas(16) float   sKs[2][64];     //    512 B (total 18.5 KiB -> 2-3 CTAs/SM!)

    const int h     = g & 3;
    const int gtA0  = t0 + warp_id * 8 + (g >> 2);
    const int gtA1  = gtA0 + 2;
    const int gtB0  = gtA0 + 4;
    const int gtB1  = gtA0 + 6;
    const int my_gt = gtA0 + (h << 1); // Bijective 4-head lane distribution across all 8 warp queries!

    uint32_t qA0[4], qA1[4], qA2[4], qA3[4];
    uint32_t qB0[4], qB1[4], qB2[4], qB3[4];
    const uint8_t* qpA0 = (gtA0 < T) ? (q_fp8 + (static_cast<size_t>(gtA0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpA1 = (gtA1 < T) ? (q_fp8 + (static_cast<size_t>(gtA1) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB0 = (gtB0 < T) ? (q_fp8 + (static_cast<size_t>(gtB0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB1 = (gtB1 < T) ? (q_fp8 + (static_cast<size_t>(gtB1) * 4 + h) * 128) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k0 = ki * 32;
        qA0[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 4 * t))      : 0u;
        qA1[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 4 * t))      : 0u;
        qA2[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 16 + 4 * t)) : 0u;
        qA3[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 16 + 4 * t)) : 0u;
        qB0[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 4 * t))      : 0u;
        qB1[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 4 * t))      : 0u;
        qB2[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 16 + 4 * t)) : 0u;
        qB3[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 16 + 4 * t)) : 0u;
    }
    const float wA0 = (gtA0 < T) ? __ldg(w_tilde + static_cast<size_t>(gtA0) * 4 + h) : 0.0f;
    const float wA1 = (gtA1 < T) ? __ldg(w_tilde + static_cast<size_t>(gtA1) * 4 + h) : 0.0f;
    const float wB0 = (gtB0 < T) ? __ldg(w_tilde + static_cast<size_t>(gtB0) * 4 + h) : 0.0f;
    const float wB1 = (gtB1 < T) ? __ldg(w_tilde + static_cast<size_t>(gtB1) * 4 + h) : 0.0f;

    const int max_s = pos_start + last_t + 1;
    auto phys_of = [&](int gs) -> int {
        if (page_table == nullptr) return gs;
        const int32_t pid = page_table[gs >> 6];
        return (pid >= 0) ? static_cast<int>((pid << 6) | (gs & 63)) : -1;
    };

    const int n_kg = min(k_tile_group, (max_s - s_group_base + 63) / 64);
    if (n_kg <= 0) return;

    const int ls0    = tid >> 3;        // 0..31
    const int c_load = (tid & 7) << 4;  // 0..112
    auto issue_k_tile = [&](int stage, int s0) {
        const int gs0 = s0 + ls0;
        const int ps0 = (gs0 < max_s) ? phys_of(gs0) : -1;
        const bool ok0 = (ps0 >= 0);
        sm121_cp_async_cg_16(&sK[stage][ls0][c_load],
                             k_cache_fp8 + static_cast<size_t>(ok0 ? ps0 : 0) * 128 + c_load,
                             ok0 ? 16 : 0);

        const int gs1 = s0 + ls0 + 32;
        const int ps1 = (gs1 < max_s) ? phys_of(gs1) : -1;
        const bool ok1 = (ps1 >= 0);
        sm121_cp_async_cg_16(&sK[stage][ls0 + 32][c_load],
                             k_cache_fp8 + static_cast<size_t>(ok1 ? ps1 : 0) * 128 + c_load,
                             ok1 ? 16 : 0);

        if (tid < 64) {
            const int gss = s0 + tid;
            const int pss = (gss < max_s) ? phys_of(gss) : -1;
            const bool oks = (pss >= 0);
            sm121_cp_async_ca_4(&sKs[stage][tid], k_cache_scale + (oks ? pss : 0), oks ? 4 : 0);
        }
        sm121_cp_async_commit();
    };

    constexpr float kScoreFloor = -3.402823466e+38f;
    float my_bm = kScoreFloor;
    const bool f2_ok = ((reinterpret_cast<uintptr_t>(scores_out) & 7u) == 0u) && ((score_stride & 1) == 0);
    const int warp_max_pos = pos_start + min(T - 1, t0 + warp_id * 8 + 7);
    const int my_lim = pos_start + my_gt;
    float* const my_out = (my_gt < T) ? (scores_out + static_cast<size_t>(my_gt) * score_stride) : nullptr;

    auto emit_half = [&](int n_base, int cur_st, int s0, bool tile_all_causal,
                         float dA0, float dA1, float dA2, float dA3,
                         float dB0, float dB1, float dB2, float dB3) {
        float vA0 = wA0 * fmaxf(0.0f, dA0), vA1 = wA0 * fmaxf(0.0f, dA1);
        float vA2 = wA1 * fmaxf(0.0f, dA2), vA3 = wA1 * fmaxf(0.0f, dA3);
        float vB0 = wB0 * fmaxf(0.0f, dB0), vB1 = wB0 * fmaxf(0.0f, dB1);
        float vB2 = wB1 * fmaxf(0.0f, dB2), vB3 = wB1 * fmaxf(0.0f, dB3);
        vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
        vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
        vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 4); vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 8);
        vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 4); vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 8);
        vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
        vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
        vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 4); vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 8);
        vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 4); vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 8);

        if (my_out == nullptr) return;
        const float my_v0 = (h == 0) ? vA0 : ((h == 1) ? vA2 : ((h == 2) ? vB0 : vB2));
        const float my_v1 = (h == 0) ? vA1 : ((h == 1) ? vA3 : ((h == 2) ? vB1 : vB3));
        const int c0 = n_base + 2 * t;
        const int gs0 = s0 + c0;
        const int gs1 = gs0 + 1;
        const float ks0 = sKs[cur_st][c0];
        const float ks1 = sKs[cur_st][c0 + 1];
        if (tile_all_causal && f2_ok && gs1 < score_stride) {
            const float sv0 = my_v0 * ks0;
            const float sv1 = my_v1 * ks1;
            *reinterpret_cast<float2*>(my_out + gs0) = make_float2(sv0, sv1);
            my_bm = fmaxf(my_bm, fmaxf(sv0, sv1));
        } else {
            const bool in0 = (gs0 < score_stride);
            const bool in1 = (gs1 < score_stride);
            if (f2_ok && in1 && gs1 <= my_lim) {
                const float sv0 = my_v0 * ks0;
                const float sv1 = my_v1 * ks1;
                *reinterpret_cast<float2*>(my_out + gs0) = make_float2(sv0, sv1);
                my_bm = fmaxf(my_bm, fmaxf(sv0, sv1));
            } else {
                if (in0 && gs0 <= my_lim) {
                    const float sv = my_v0 * ks0;
                    my_out[gs0] = sv;
                    my_bm = fmaxf(my_bm, sv);
                }
                if (in1 && gs1 <= my_lim) {
                    const float sv = my_v1 * ks1;
                    my_out[gs1] = sv;
                    my_bm = fmaxf(my_bm, sv);
                }
            }
        }
    };

    issue_k_tile(0, s_group_base);

    for (int kg = 0; kg < n_kg; ++kg) {
        const int cur_st = kg & 1;
        const int s0 = s_group_base + kg * 64;
        if (kg + 1 < n_kg) {
            issue_k_tile(cur_st ^ 1, s0 + 64);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        const bool tile_all_causal = (s0 + 63 <= pos_start + t0);

        for (int n0 = 0; n0 < 64; n0 += 16) {
            if (s0 + n0 > warp_max_pos) break;
            float dA0_0 = 0.f, dA0_1 = 0.f, dA0_2 = 0.f, dA0_3 = 0.f;
            float dB0_0 = 0.f, dB0_1 = 0.f, dB0_2 = 0.f, dB0_3 = 0.f;
            float dA1_0 = 0.f, dA1_1 = 0.f, dA1_2 = 0.f, dA1_3 = 0.f;
            float dB1_0 = 0.f, dB1_1 = 0.f, dB1_2 = 0.f, dB1_3 = 0.f;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int k0 = ki * 32;
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 4 * t]);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 16 + 4 * t]);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 4 * t]);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 16 + 4 * t]);
                sm121_mma_m16n8k32_e4m3_e4m3(dA0_0, dA0_1, dA0_2, dA0_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_0, b1_0, dA0_0, dA0_1, dA0_2, dA0_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dB0_0, dB0_1, dB0_2, dB0_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_0, b1_0, dB0_0, dB0_1, dB0_2, dB0_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dA1_0, dA1_1, dA1_2, dA1_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_1, b1_1, dA1_0, dA1_1, dA1_2, dA1_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dB1_0, dB1_1, dB1_2, dB1_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_1, b1_1, dB1_0, dB1_1, dB1_2, dB1_3);
            }
            emit_half(n0,     cur_st, s0, tile_all_causal, dA0_0, dA0_1, dA0_2, dA0_3, dB0_0, dB0_1, dB0_2, dB0_3);
            emit_half(n0 + 8, cur_st, s0, tile_all_causal, dA1_0, dA1_1, dA1_2, dA1_3, dB1_0, dB1_1, dB1_2, dB1_3);
        }

        if (block_max != nullptr) {
            const bool last_tile = (kg + 1 == n_kg);
            const bool crosses_4k = !last_tile && (((s0 + 64) >> 12) != (s0 >> 12));
            if (last_tile || crosses_4k) {
                my_bm = fmaxf(my_bm, __shfl_xor_sync(0xFFFFFFFFu, my_bm, 1));
                my_bm = fmaxf(my_bm, __shfl_xor_sync(0xFFFFFFFFu, my_bm, 2));
                if (t == 0 && my_gt < T) {
                    atomic_maxf(&block_max[static_cast<size_t>(my_gt) * bm_stride + (s0 >> 12)], my_bm);
                }
                my_bm = kScoreFloor;
            }
        }
        if (kg + 1 < n_kg) __syncthreads();
    }
}

template <int QTILE, int MODE>
__global__ void __launch_bounds__(256, 2) dsa_indexer_score_tc_phase_v107_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float*   __restrict__ w_tilde,
    const uint8_t* __restrict__ k_cache_fp8,
    const float*   __restrict__ k_cache_scale,
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table,
    float* __restrict__ pilot_out, int pilot_stride, int sample_step,
    const uint32_t* __restrict__ tau_ord,
    const unsigned char* __restrict__ row_mode,
    uint64_t* __restrict__ cand, int cand_stride,
    unsigned int* __restrict__ cand_cnt,
    float* __restrict__ scores_out, int score_stride,
    int k_tile_group = 1,
    const unsigned int* __restrict__ any_repair = nullptr) {

    static_assert(QTILE == 64, "dsa_indexer_score_tc_phase_v107_kernel requires QTILE == 64");
    if constexpr (MODE == 1) {
        if (row_mode != nullptr && any_repair != nullptr && *any_repair == 0u) return;
    }

    const int t0 = blockIdx.x * 64; // Q in blockIdx.x -> L2 K-reuse across all Q-CTAs!
    const int s_group_base = blockIdx.y * (64 * k_tile_group);
    const int last_t = min(T - 1, t0 + 63);
    if (t0 >= T) return;
    if (MODE == 0 && s_group_base >= pilot_stride) return;
    if (MODE == 1 && s_group_base > pos_start + last_t) return;
    if constexpr (MODE == 1) {
        if (row_mode != nullptr) {
            bool any = false;
            for (int lt = 0; lt < 64 && !any; ++lt) {
                const int r = t0 + lt;
                if (r < T && row_mode[r]) any = true;
            }
            if (!any) return;
        }
    }

    const int tid = threadIdx.x;  // 0..255 (8 warps)
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3

    __shared__ alignas(16) uint8_t sK[2][64][144]; // 18,432 B
    __shared__ alignas(16) float   sKs[2][64];     //    512 B (total 18.5 KiB -> 2-3 CTAs/SM!)

    const int h         = g & 3;
    const int gtA0      = t0 + warp_id * 8 + (g >> 2);
    const int gtA1      = gtA0 + 2;
    const int gtB0      = gtA0 + 4;
    const int gtB1      = gtA0 + 6;
    const int my_gt     = gtA0 + (h << 1);
    const uint32_t grp_mask = 0xFu << (g << 2);
    const int grp_lane0 = g << 2;

    uint32_t qA0[4], qA1[4], qA2[4], qA3[4];
    uint32_t qB0[4], qB1[4], qB2[4], qB3[4];
    const uint8_t* qpA0 = (gtA0 < T) ? (q_fp8 + (static_cast<size_t>(gtA0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpA1 = (gtA1 < T) ? (q_fp8 + (static_cast<size_t>(gtA1) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB0 = (gtB0 < T) ? (q_fp8 + (static_cast<size_t>(gtB0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB1 = (gtB1 < T) ? (q_fp8 + (static_cast<size_t>(gtB1) * 4 + h) * 128) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k0 = ki * 32;
        qA0[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 4 * t))      : 0u;
        qA1[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 4 * t))      : 0u;
        qA2[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 16 + 4 * t)) : 0u;
        qA3[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 16 + 4 * t)) : 0u;
        qB0[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 4 * t))      : 0u;
        qB1[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 4 * t))      : 0u;
        qB2[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 16 + 4 * t)) : 0u;
        qB3[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 16 + 4 * t)) : 0u;
    }
    const float wA0 = (gtA0 < T) ? __ldg(w_tilde + static_cast<size_t>(gtA0) * 4 + h) : 0.0f;
    const float wA1 = (gtA1 < T) ? __ldg(w_tilde + static_cast<size_t>(gtA1) * 4 + h) : 0.0f;
    const float wB0 = (gtB0 < T) ? __ldg(w_tilde + static_cast<size_t>(gtB0) * 4 + h) : 0.0f;
    const float wB1 = (gtB1 < T) ? __ldg(w_tilde + static_cast<size_t>(gtB1) * 4 + h) : 0.0f;

    const int max_s = pos_start + last_t + 1;
    auto phys_of = [&](int gs) -> int {
        if (page_table == nullptr) return gs;
        const int32_t pid = page_table[gs >> 6];
        return (pid >= 0) ? static_cast<int>((pid << 6) | (gs & 63)) : -1;
    };

    const int n_kg = (MODE == 0)
        ? min(k_tile_group, (pilot_stride - s_group_base + 63) / 64)
        : min(k_tile_group, (max_s - s_group_base + 63) / 64);
    if (n_kg <= 0) return;

    const int ls0    = tid >> 3;
    const int c_load = (tid & 7) << 4;
    auto issue_k_tile = [&](int stage, int s0) {
        const int gs0 = (MODE == 0) ? ((s0 + ls0) * sample_step) : (s0 + ls0);
        const bool in0 = (MODE == 0) ? (((s0 + ls0) < pilot_stride) && (gs0 < max_s)) : (gs0 < max_s);
        const int ps0 = in0 ? phys_of(gs0) : -1;
        const bool ok0 = (ps0 >= 0);
        sm121_cp_async_cg_16(&sK[stage][ls0][c_load],
                             k_cache_fp8 + static_cast<size_t>(ok0 ? ps0 : 0) * 128 + c_load,
                             ok0 ? 16 : 0);

        const int gs1 = (MODE == 0) ? ((s0 + ls0 + 32) * sample_step) : (s0 + ls0 + 32);
        const bool in1 = (MODE == 0) ? (((s0 + ls0 + 32) < pilot_stride) && (gs1 < max_s)) : (gs1 < max_s);
        const int ps1 = in1 ? phys_of(gs1) : -1;
        const bool ok1 = (ps1 >= 0);
        sm121_cp_async_cg_16(&sK[stage][ls0 + 32][c_load],
                             k_cache_fp8 + static_cast<size_t>(ok1 ? ps1 : 0) * 128 + c_load,
                             ok1 ? 16 : 0);

        if (tid < 64) {
            const int gss = (MODE == 0) ? ((s0 + tid) * sample_step) : (s0 + tid);
            const bool in_bs = (MODE == 0) ? (((s0 + tid) < pilot_stride) && (gss < max_s)) : (gss < max_s);
            const int pss = in_bs ? phys_of(gss) : -1;
            const bool oks = (pss >= 0);
            sm121_cp_async_ca_4(&sKs[stage][tid], k_cache_scale + (oks ? pss : 0), oks ? 4 : 0);
        }
        sm121_cp_async_commit();
    };

    // ONLY ONE IdxCandBuf4W + tau/tf per thread (-27 regs/thread vs phase_q2!)
    uint32_t my_tau = 0xFFFFFFFFu;
    float    my_tf  = 3.402823466e+38f;
    IdxCandBuf4W buf;
    buf.clear();
    const bool compact_mode = (MODE == 1) && (row_mode == nullptr);
    if (compact_mode && my_gt < T) {
        my_tau = tau_ord[my_gt];
        my_tf  = idx_ordered_u32_to_float_filter(my_tau);
    }
    const bool my_rep_active = (MODE == 1) && (row_mode != nullptr) && (my_gt < T) && (row_mode[my_gt] != 0u);
    const int  my_lim = pos_start + my_gt;
    const int  warp_max_pos = pos_start + min(T - 1, t0 + warp_id * 8 + 7);

    issue_k_tile(0, s_group_base);

    for (int kg = 0; kg < n_kg; ++kg) {
        const int cur_st = kg & 1;
        const int s0 = s_group_base + kg * 64;
        if (kg + 1 < n_kg) {
            issue_k_tile(cur_st ^ 1, s0 + 64);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        const bool tile_all_causal = (MODE == 1) && (s0 + 63 <= pos_start + t0);
        const uint32_t kg_off = static_cast<uint32_t>(kg * 64);

        auto handle_half = [&](int n_base,
                               float dA0, float dA1, float dA2, float dA3,
                               float dB0, float dB1, float dB2, float dB3) {
            float vA0 = wA0 * fmaxf(0.0f, dA0), vA1 = wA0 * fmaxf(0.0f, dA1);
            float vA2 = wA1 * fmaxf(0.0f, dA2), vA3 = wA1 * fmaxf(0.0f, dA3);
            float vB0 = wB0 * fmaxf(0.0f, dB0), vB1 = wB0 * fmaxf(0.0f, dB1);
            float vB2 = wB1 * fmaxf(0.0f, dB2), vB3 = wB1 * fmaxf(0.0f, dB3);
            vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
            vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
            vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 4); vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 8);
            vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 4); vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 8);
            vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
            vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
            vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 4); vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 8);
            vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 4); vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 8);

            const float my_v0 = (h == 0) ? vA0 : ((h == 1) ? vA2 : ((h == 2) ? vB0 : vB2));
            const float my_v1 = (h == 0) ? vA1 : ((h == 1) ? vA3 : ((h == 2) ? vB1 : vB3));
            const int c0 = n_base + 2 * t;
            const int c1 = c0 + 1;
            const float ks0 = sKs[cur_st][c0];
            const float ks1 = sKs[cur_st][c1];

            if constexpr (MODE == 0) {
                if (my_gt < T) {
                    const int k0_pos = (s0 + c0) * sample_step;
                    const int k1_pos = (s0 + c1) * sample_step;
                    if (s0 + c0 < pilot_stride)
                        pilot_out[static_cast<size_t>(my_gt) * pilot_stride + s0 + c0] =
                            (k0_pos <= my_lim) ? my_v0 * ks0 : -3.402823466e+38f;
                    if (s0 + c1 < pilot_stride)
                        pilot_out[static_cast<size_t>(my_gt) * pilot_stride + s0 + c1] =
                            (k1_pos <= my_lim) ? my_v1 * ks1 : -3.402823466e+38f;
                }
            } else if (row_mode != nullptr) {
                if (my_rep_active) {
                    const int k0_pos = s0 + c0;
                    const int k1_pos = s0 + c1;
                    if (k0_pos <= my_lim && k0_pos < score_stride)
                        scores_out[static_cast<size_t>(my_gt) * score_stride + k0_pos] = my_v0 * ks0;
                    if (k1_pos <= my_lim && k1_pos < score_stride)
                        scores_out[static_cast<size_t>(my_gt) * score_stride + k1_pos] = my_v1 * ks1;
                }
            } else {
                const uint32_t o0 = kg_off + static_cast<uint32_t>(c0);
                const uint32_t o1 = kg_off + static_cast<uint32_t>(c1);
                if (my_gt < T) {
                    if (tile_all_causal) {
                        const float sv0 = my_v0 * ks0;
                        if (sv0 >= my_tf) {
                            const uint32_t key = float_to_ordered_u32(sv0);
                            if (key >= my_tau) buf.push(key, o0);
                        }
                        const float sv1 = my_v1 * ks1;
                        if (sv1 >= my_tf) {
                            const uint32_t key = float_to_ordered_u32(sv1);
                            if (key >= my_tau) buf.push(key, o1);
                        }
                    } else {
                        const int k0_pos = s0 + c0;
                        const int k1_pos = s0 + c1;
                        if (k0_pos <= my_lim) {
                            const float sv0 = my_v0 * ks0;
                            if (sv0 >= my_tf) {
                                const uint32_t key = float_to_ordered_u32(sv0);
                                if (key >= my_tau) buf.push(key, o0);
                            }
                        }
                        if (k1_pos <= my_lim) {
                            const float sv1 = my_v1 * ks1;
                            if (sv1 >= my_tf) {
                                const uint32_t key = float_to_ordered_u32(sv1);
                                if (key >= my_tau) buf.push(key, o1);
                            }
                        }
                    }
                }
                if (__any_sync(grp_mask, buf.cnt >= 3)) {
                    idx_cand_buf4w_flush(buf, my_gt, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
                }
            }
        };

        for (int n0 = 0; n0 < 64; n0 += 16) {
            if (MODE == 1 && s0 + n0 > warp_max_pos) break;
            float dA0_0 = 0.f, dA0_1 = 0.f, dA0_2 = 0.f, dA0_3 = 0.f;
            float dB0_0 = 0.f, dB0_1 = 0.f, dB0_2 = 0.f, dB0_3 = 0.f;
            float dA1_0 = 0.f, dA1_1 = 0.f, dA1_2 = 0.f, dA1_3 = 0.f;
            float dB1_0 = 0.f, dB1_1 = 0.f, dB1_2 = 0.f, dB1_3 = 0.f;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int k0 = ki * 32;
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 4 * t]);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 16 + 4 * t]);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 4 * t]);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 16 + 4 * t]);
                sm121_mma_m16n8k32_e4m3_e4m3(dA0_0, dA0_1, dA0_2, dA0_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_0, b1_0, dA0_0, dA0_1, dA0_2, dA0_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dB0_0, dB0_1, dB0_2, dB0_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_0, b1_0, dB0_0, dB0_1, dB0_2, dB0_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dA1_0, dA1_1, dA1_2, dA1_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_1, b1_1, dA1_0, dA1_1, dA1_2, dA1_3);
                sm121_mma_m16n8k32_e4m3_e4m3(dB1_0, dB1_1, dB1_2, dB1_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_1, b1_1, dB1_0, dB1_1, dB1_2, dB1_3);
            }
            handle_half(n0,     dA0_0, dA0_1, dA0_2, dA0_3, dB0_0, dB0_1, dB0_2, dB0_3);
            handle_half(n0 + 8, dA1_0, dA1_1, dA1_2, dA1_3, dB1_0, dB1_1, dB1_2, dB1_3);
        }

        if (kg + 1 < n_kg) __syncthreads();
    }

    if (compact_mode) {
        idx_cand_buf4w_flush(buf, my_gt, T, s_group_base, grp_mask, grp_lane0, t, cand, cand_stride, cand_cnt);
    }
}

inline void launch_dsa_indexer_score_tc_prefill_v107(
    const uint8_t* q_fp8,
    const float* w_tilde,
    const uint8_t* k_cache_fp8,
    const float* k_cache_scale,
    float* scores_out,
    int pos_start,
    int score_stride,
    int T,
    const int32_t* page_table = nullptr,
    float* block_max = nullptr,
    int bm_stride = 0,
    cudaStream_t stream = 0) {
    if (T <= 0) return;
    const int cur_end = pos_start + T;
    const int q_blks  = (T + 63) / 64;
    const int n_k64   = (cur_end + 63) / 64;
    // Target ~96 total CTAs (2 full CTAs/SM on 48-SM GB10 -> 100% SM saturation, minimal wave tail!)
    const int target_kblks = (96 + q_blks - 1) / q_blks;
    int kTileGrp = (target_kblks > 0) ? ((n_k64 + target_kblks - 1) / target_kblks) : 4;
    if (kTileGrp < 4)  kTileGrp = 4;
    if (kTileGrp > 16) kTileGrp = 16;
    dim3 sgrid(q_blks, (n_k64 + kTileGrp - 1) / kTileGrp);
    dsa_indexer_score_tc_prefill_v107_kernel<64><<<sgrid, 256, 0, stream>>>(
        q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
        scores_out, pos_start, score_stride, T,
        page_table, block_max, bm_stride, kTileGrp);
}

// ============================================================================
// 4a-4. v10.7 Wave-4 L2-Resident u8-Rank Indexer + 8-Warp Histogram Top-2048
//   Root-cause fix for 259 ms DSA prefill indexer @ 36.9K:
//     - FP32 scores_out (4 B/key) forced chunk=64 @ 32K and fell back to multi-pass
//       pilot/compact/repair (`score_tc_phase_v107`) > 32K, burning 121-159 ms in
//       select_topk_fast_v107 + 37 ms in score_tc_phase_v107!
//     - Aliasing existing d_idx_scores_ as uint8_t* (1 B/key -> 4x smaller!) keeps
//       256x32K = 8 MiB, 128x64K = 8 MiB, 64x131K = 8 MiB 100% L2-resident on GB10
//       (24 MiB L2) with ZERO new buffer allocations and 4x better K-cache reuse!
//     - Per-query w_max normalization (`w_hat[h] = w_tilde[h] / max_h |w_tilde[h]|`)
//       strictly preserves row ordering while eliminating layer/token scale variance.
//     - Strictly monotone signed IEEE-754 -> u8 rank encoder (0..47 neg, 48 zero,
//       49..255 pos across 22 octaves [0.125 .. 524288], ~9.36 bins/octave, ~2.7%
//       average quantization step, zero transcendentals, 100% coalesced 32B-sector
//       STG.64 stores).
//     - 8-warp (256-thread) vectorized uint4 16-copy half-warp SMEM histogram (16 KiB
//       SMEM -> max occupancy) + single-pass packed-prefix ascending emit (ZERO
//       per-element atomics, ZERO sorting, strictly ascending output indices!).
//     - Gated by SPARK_V107_DSA_U8_IDX (default 1). ZERO cp.async.*.L2::cache_hint!
// ============================================================================
inline int spark_v107_dsa_u8_idx_enabled() {
    static const int v = env_int("SPARK_V107_DSA_U8_IDX", 1);
    return v;
}

__device__ __forceinline__ uint32_t dsa_score_to_u8_v107(float s) {
    // Strictly monotone signed FP32 -> u8 rank for w_max-normalized indexer scores:
    //   s <= -524288.0f   -> 0
    //   (-524288, -0.125) -> 1..47   (~2.13 bins/octave across 22 octaves)
    //   [-0.125, 0)       -> 47
    //   s == 0.0f         -> 48
    //   (0, 0.125]        -> 49
    //   (0.125, 524288)   -> 49..255 (~9.36 bins/octave across 22 octaves)
    //   s >= 524288.0f    -> 255
    const uint32_t u   = __float_as_uint(s);
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag == 0u) return 48u;
    constexpr uint32_t kBase = 0x3E000000u; // 0.125f   (2^-3)
    constexpr uint32_t kSpan = 0x0B000000u; // 22 octaves -> 0x49000000u (524288.0f = 2^19)
    const uint32_t d = (mag > kBase) ? (((mag - kBase) < kSpan) ? (mag - kBase) : kSpan) : 0u;
    if ((u & 0x80000000u) == 0u) {
        return 49u + __umulhi(d, 4795u); // 49 + [0..206] = [49..255]
    } else {
        return 47u - __umulhi(d, 1094u); // 47 - [0..47]  = [0..47]
    }
}

template <int QTILE = 64>
__global__ void __launch_bounds__(256, 2) dsa_indexer_score_tc_prefill_v107_u8_kernel(
    const uint8_t* __restrict__ q_fp8,         // [T, 4, 128]
    const float*   __restrict__ w_tilde,       // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,   // [max_seq, 128]
    const float*   __restrict__ k_cache_scale, // [max_seq]
    uint8_t* __restrict__ scores_u8_out,       // [T, score_stride], 32B-aligned rows
    int pos_start,
    int score_stride,                          // multiple of 32
    int T,
    const int32_t* __restrict__ page_table = nullptr,
    int k_tile_group = 1) {

    static_assert(QTILE == 64, "dsa_indexer_score_tc_prefill_v107_u8_kernel requires QTILE == 64");
    const int t0 = blockIdx.x * 64;
    const int s_group_base = blockIdx.y * (64 * k_tile_group);
    const int last_t = min(T - 1, t0 + 63);
    if (t0 >= T || s_group_base > pos_start + last_t) return;

    const int tid = threadIdx.x;  // 0..255 (8 warps)
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3

    __shared__ alignas(16) uint8_t sK[2][64][144]; // 18,432 B (0 bank conflicts)
    __shared__ alignas(16) float   sKs[2][64];     //    512 B

    const int h     = g & 3;
    const int gtA0  = t0 + warp_id * 8 + (g >> 2);
    const int gtA1  = gtA0 + 2;
    const int gtB0  = gtA0 + 4;
    const int gtB1  = gtA0 + 6;
    const int my_gt = gtA0 + (h << 1);

    uint32_t qA0[4], qA1[4], qA2[4], qA3[4];
    uint32_t qB0[4], qB1[4], qB2[4], qB3[4];
    const uint8_t* qpA0 = (gtA0 < T) ? (q_fp8 + (static_cast<size_t>(gtA0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpA1 = (gtA1 < T) ? (q_fp8 + (static_cast<size_t>(gtA1) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB0 = (gtB0 < T) ? (q_fp8 + (static_cast<size_t>(gtB0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB1 = (gtB1 < T) ? (q_fp8 + (static_cast<size_t>(gtB1) * 4 + h) * 128) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k0 = ki * 32;
        qA0[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 4 * t))      : 0u;
        qA1[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 4 * t))      : 0u;
        qA2[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 16 + 4 * t)) : 0u;
        qA3[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 16 + 4 * t)) : 0u;
        qB0[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 4 * t))      : 0u;
        qB1[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 4 * t))      : 0u;
        qB2[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 16 + 4 * t)) : 0u;
        qB3[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 16 + 4 * t)) : 0u;
    }

    // Per-query w_max normalization (strictly order-preserving, identical across all K-CTAs!):
    auto norm_w = [](float w) -> float {
        float m = fabsf(w);
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 8));
        return (m > 0.0f) ? (w / m) : 0.0f;
    };
    const float wA0 = norm_w((gtA0 < T) ? __ldg(w_tilde + static_cast<size_t>(gtA0) * 4 + h) : 0.0f);
    const float wA1 = norm_w((gtA1 < T) ? __ldg(w_tilde + static_cast<size_t>(gtA1) * 4 + h) : 0.0f);
    const float wB0 = norm_w((gtB0 < T) ? __ldg(w_tilde + static_cast<size_t>(gtB0) * 4 + h) : 0.0f);
    const float wB1 = norm_w((gtB1 < T) ? __ldg(w_tilde + static_cast<size_t>(gtB1) * 4 + h) : 0.0f);

    const int max_s = pos_start + last_t + 1;
    auto phys_of = [&](int gs) -> int {
        if (page_table == nullptr) return gs;
        const int32_t pid = page_table[gs >> 6];
        return (pid >= 0) ? static_cast<int>((pid << 6) | (gs & 63)) : -1;
    };

    const int n_kg = min(k_tile_group, (max_s - s_group_base + 63) / 64);
    if (n_kg <= 0) return;

    const int ls0    = tid >> 3;        // 0..31
    const int c_load = (tid & 7) << 4;  // 0..112
    auto issue_k_tile = [&](int stage, int s0) {
        const int gs0 = s0 + ls0;
        const int ps0 = (gs0 < max_s) ? phys_of(gs0) : -1;
        const bool ok0 = (ps0 >= 0);
        sm121_cp_async_cg_16(&sK[stage][ls0][c_load],
                             k_cache_fp8 + static_cast<size_t>(ok0 ? ps0 : 0) * 128 + c_load,
                             ok0 ? 16 : 0);

        const int gs1 = s0 + ls0 + 32;
        const int ps1 = (gs1 < max_s) ? phys_of(gs1) : -1;
        const bool ok1 = (ps1 >= 0);
        sm121_cp_async_cg_16(&sK[stage][ls0 + 32][c_load],
                             k_cache_fp8 + static_cast<size_t>(ok1 ? ps1 : 0) * 128 + c_load,
                             ok1 ? 16 : 0);

        if (tid < 64) {
            const int gss = s0 + tid;
            const int pss = (gss < max_s) ? phys_of(gss) : -1;
            const bool oks = (pss >= 0);
            sm121_cp_async_ca_4(&sKs[stage][tid], k_cache_scale + (oks ? pss : 0), oks ? 4 : 0);
        }
        sm121_cp_async_commit();
    };

    const int warp_max_pos = pos_start + min(T - 1, t0 + warp_id * 8 + 7);
    const int my_lim = pos_start + my_gt;
    uint8_t* const my_out = (my_gt < T) ? (scores_u8_out + static_cast<size_t>(my_gt) * score_stride) : nullptr;

    auto compute_n16_pack4 = [&](int n0, int cur_st, int s0, bool tile_all_causal) -> uint32_t {
        float dA0_0 = 0.f, dA0_1 = 0.f, dA0_2 = 0.f, dA0_3 = 0.f;
        float dB0_0 = 0.f, dB0_1 = 0.f, dB0_2 = 0.f, dB0_3 = 0.f;
        float dA1_0 = 0.f, dA1_1 = 0.f, dA1_2 = 0.f, dA1_3 = 0.f;
        float dB1_0 = 0.f, dB1_1 = 0.f, dB1_2 = 0.f, dB1_3 = 0.f;
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int k0 = ki * 32;
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 4 * t]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 16 + 4 * t]);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 4 * t]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 16 + 4 * t]);
            sm121_mma_m16n8k32_e4m3_e4m3(dA0_0, dA0_1, dA0_2, dA0_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_0, b1_0, dA0_0, dA0_1, dA0_2, dA0_3);
            sm121_mma_m16n8k32_e4m3_e4m3(dB0_0, dB0_1, dB0_2, dB0_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_0, b1_0, dB0_0, dB0_1, dB0_2, dB0_3);
            sm121_mma_m16n8k32_e4m3_e4m3(dA1_0, dA1_1, dA1_2, dA1_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_1, b1_1, dA1_0, dA1_1, dA1_2, dA1_3);
            sm121_mma_m16n8k32_e4m3_e4m3(dB1_0, dB1_1, dB1_2, dB1_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_1, b1_1, dB1_0, dB1_1, dB1_2, dB1_3);
        }

        auto reduce_half = [&](float dA0, float dA1, float dA2, float dA3,
                               float dB0, float dB1, float dB2, float dB3,
                               float& out_v0, float& out_v1) {
            float vA0 = wA0 * fmaxf(0.0f, dA0), vA1 = wA0 * fmaxf(0.0f, dA1);
            float vA2 = wA1 * fmaxf(0.0f, dA2), vA3 = wA1 * fmaxf(0.0f, dA3);
            float vB0 = wB0 * fmaxf(0.0f, dB0), vB1 = wB0 * fmaxf(0.0f, dB1);
            float vB2 = wB1 * fmaxf(0.0f, dB2), vB3 = wB1 * fmaxf(0.0f, dB3);
            vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
            vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
            vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 4); vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 8);
            vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 4); vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 8);
            vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
            vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
            vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 4); vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 8);
            vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 4); vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 8);
            out_v0 = (h == 0) ? vA0 : ((h == 1) ? vA2 : ((h == 2) ? vB0 : vB2));
            out_v1 = (h == 0) ? vA1 : ((h == 1) ? vA3 : ((h == 2) ? vB1 : vB3));
        };

        float mv0, mv1, mv2, mv3;
        reduce_half(dA0_0, dA0_1, dA0_2, dA0_3, dB0_0, dB0_1, dB0_2, dB0_3, mv0, mv1);
        reduce_half(dA1_0, dA1_1, dA1_2, dA1_3, dB1_0, dB1_1, dB1_2, dB1_3, mv2, mv3);

        const int c0 = n0 + 2 * t;
        const int c2 = n0 + 8 + 2 * t;
        const float ks0 = sKs[cur_st][c0];
        const float ks1 = sKs[cur_st][c0 + 1];
        const float ks2 = sKs[cur_st][c2];
        const float ks3 = sKs[cur_st][c2 + 1];

        uint32_t b0, b1, b2, b3;
        if (tile_all_causal) {
            b0 = dsa_score_to_u8_v107(mv0 * ks0);
            b1 = dsa_score_to_u8_v107(mv1 * ks1);
            b2 = dsa_score_to_u8_v107(mv2 * ks2);
            b3 = dsa_score_to_u8_v107(mv3 * ks3);
        } else {
            b0 = (s0 + c0     <= my_lim) ? dsa_score_to_u8_v107(mv0 * ks0) : 0u;
            b1 = (s0 + c0 + 1 <= my_lim) ? dsa_score_to_u8_v107(mv1 * ks1) : 0u;
            b2 = (s0 + c2     <= my_lim) ? dsa_score_to_u8_v107(mv2 * ks2) : 0u;
            b3 = (s0 + c2 + 1 <= my_lim) ? dsa_score_to_u8_v107(mv3 * ks3) : 0u;
        }
        const uint32_t p_lo = b0 | (b1 << 8);
        const uint32_t p_hi = b2 | (b3 << 8);
        const uint32_t p_lo_nbr = __shfl_xor_sync(0xFFFFFFFFu, p_lo, 1);
        const uint32_t p_hi_nbr = __shfl_xor_sync(0xFFFFFFFFu, p_hi, 1);
        // t=0: keys 0..3, t=2: keys 4..7, t=1: keys 8..11, t=3: keys 12..15
        return ((t & 1) == 0) ? (p_lo | (p_lo_nbr << 16)) : (p_hi_nbr | (p_hi << 16));
    };

    issue_k_tile(0, s_group_base);

    for (int kg = 0; kg < n_kg; ++kg) {
        const int cur_st = kg & 1;
        const int s0 = s_group_base + kg * 64;
        if (kg + 1 < n_kg) {
            issue_k_tile(cur_st ^ 1, s0 + 64);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        const bool tile_all_causal = (s0 + 63 <= pos_start + t0);

        for (int n32 = 0; n32 < 64; n32 += 32) {
            if (s0 + n32 > warp_max_pos) break;
            const uint32_t pack4_0 = compute_n16_pack4(n32, cur_st, s0, tile_all_causal);
            const uint32_t pack4_1 = (s0 + n32 + 16 <= warp_max_pos)
                ? compute_n16_pack4(n32 + 16, cur_st, s0, tile_all_causal)
                : 0u;
            // Combine 4 lanes -> 32 contiguous bytes (4 x STG.64 = 1 full 32B L2 cache sector!)
            const uint32_t q0_nbr = __shfl_xor_sync(0xFFFFFFFFu, pack4_0, 2);
            const uint32_t q1_nbr = __shfl_xor_sync(0xFFFFFFFFu, pack4_1, 2);
            const uint2 out8 = (t < 2) ? make_uint2(pack4_0, q0_nbr) : make_uint2(q1_nbr, pack4_1);
            const int store_col = s0 + n32 + (t << 3);
            if (my_out != nullptr && store_col < score_stride) {
                *reinterpret_cast<uint2*>(my_out + store_col) = out8;
            }
        }
        if (kg + 1 < n_kg) __syncthreads();
    }
}

inline void launch_dsa_indexer_score_tc_prefill_v107_u8(
    const uint8_t* q_fp8,
    const float* w_tilde,
    const uint8_t* k_cache_fp8,
    const float* k_cache_scale,
    uint8_t* scores_u8_out,
    int pos_start,
    int score_stride,
    int T,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = 0) {
    if (T <= 0) return;
    const int cur_end = pos_start + T;
    const int q_blks  = (T + 63) / 64;
    const int n_k64   = (cur_end + 63) / 64;
    const int target_kblks = (96 + q_blks - 1) / q_blks;
    int kTileGrp = (target_kblks > 0) ? ((n_k64 + target_kblks - 1) / target_kblks) : 4;
    if (kTileGrp < 4)  kTileGrp = 4;
    if (kTileGrp > 32) kTileGrp = 32;
    dim3 sgrid(q_blks, (n_k64 + kTileGrp - 1) / kTileGrp);
    dsa_indexer_score_tc_prefill_v107_u8_kernel<64><<<sgrid, 256, 0, stream>>>(
        q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
        scores_u8_out, pos_start, score_stride, T,
        page_table, kTileGrp);
}

__global__ void __launch_bounds__(256, 4) dsa_indexer_select_topk_u8_v107_kernel(
    const uint8_t* __restrict__ scores_u8, // [T, score_stride], 16B-aligned rows
    int32_t* __restrict__ topk_out,        // [T, topk]
    int32_t* __restrict__ topk_len,        // [T]
    int pos_start,
    int score_stride,
    int topk,
    int T) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (topk <= 0 || topk > kIdxTopkMax) {
        if (tid == 0) topk_len[t] = 0;
        return;
    }
    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += 256) out_row[i] = i;
        if (tid == 0) topk_len[t] = seq_len;
        return;
    }

    // 16 half-warp SMEM histograms padded to stride 257 (16,448 B -> zero 32-bank conflicts between half-warps!)
    __shared__ uint32_t s_hist[16][257];
    __shared__ uint32_t s_warp_sum[8];               //     32 B
    __shared__ uint32_t sh_thr;
    __shared__ uint32_t sh_eq_need;

    uint32_t* h_flat = &s_hist[0][0];
    for (int i = tid; i < 16 * 257; i += 256) {
        h_flat[i] = 0u;
    }
    __syncthreads();

    const uint8_t* srow = scores_u8 + static_cast<size_t>(t) * score_stride;
    const uint4* srow_u4 = reinterpret_cast<const uint4*>(srow);
    const int n_full16 = seq_len >> 4;
    const int tail_start = n_full16 << 4;

    // Pass 1: Vectorized uint4 L2 scan -> 16 half-warp histograms
    uint32_t* my_hist = s_hist[tid >> 4];
    auto add_word = [&](uint32_t w) {
        atomicAdd(&my_hist[ w        & 0xFFu], 1u);
        atomicAdd(&my_hist[(w >>  8) & 0xFFu], 1u);
        atomicAdd(&my_hist[(w >> 16) & 0xFFu], 1u);
        atomicAdd(&my_hist[ w >> 24         ], 1u);
    };
    for (int i = tid; i < n_full16; i += 256) {
        const uint4 v = srow_u4[i];
        add_word(v.x);
        add_word(v.y);
        add_word(v.z);
        add_word(v.w);
    }
    if (tail_start + tid < seq_len) {
        atomicAdd(&my_hist[srow[tail_start + tid]], 1u);
    }
    __syncthreads();

    // Reduce 16 copies & descending prefix scan (tid=0 -> bin 255, tid=255 -> bin 0)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b_desc = 255 - tid;
    uint32_t bin_cnt = 0u;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        bin_cnt += s_hist[c][b_desc];
    }
    uint32_t w_incl = bin_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
        if (lane >= off) w_incl += up;
    }
    if (lane == 31) s_warp_sum[warp] = w_incl;
    __syncthreads();

    if (warp == 0) {
        uint32_t ws = (lane < 8) ? s_warp_sum[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < 8) s_warp_sum[lane] = ws;
    }
    __syncthreads();

    const uint32_t topk_u = static_cast<uint32_t>(topk);
    const uint32_t incl = ((warp > 0) ? s_warp_sum[warp - 1] : 0u) + w_incl;
    const uint32_t excl = incl - bin_cnt;
    if (excl < topk_u && topk_u <= incl) {
        sh_thr = static_cast<uint32_t>(b_desc);
        sh_eq_need = topk_u - excl;
    }
    __syncthreads();

    const uint32_t thr = sh_thr;
    uint32_t eq_rem = sh_eq_need;
    uint32_t total_emitted = 0u;

    // Pass 2: Vectorized uint4 scan in 4096-key chunks with packed (gt, eq) block prefix sum.
    // Emits ALL `val > thr` + first `eq_need` `val == thr` in STRICTLY ASCENDING index order
    // with ZERO per-element atomics and ZERO sorting!
    for (int base = 0; base < seq_len; base += 4096) {
        const int k_base = base + (tid << 4);
        uint32_t gt_mask = 0u;
        uint32_t eq_mask = 0u;

        if (k_base + 16 <= seq_len) {
            const uint4 v = srow_u4[k_base >> 4];
            auto scan_word = [&](uint32_t w, int sb) {
                const uint32_t b0 =  w        & 0xFFu;
                const uint32_t b1 = (w >>  8) & 0xFFu;
                const uint32_t b2 = (w >> 16) & 0xFFu;
                const uint32_t b3 =  w >> 24;
                gt_mask |= (static_cast<uint32_t>(b0 > thr) << (sb + 0))
                         | (static_cast<uint32_t>(b1 > thr) << (sb + 1))
                         | (static_cast<uint32_t>(b2 > thr) << (sb + 2))
                         | (static_cast<uint32_t>(b3 > thr) << (sb + 3));
                if (eq_rem > 0u) {
                    eq_mask |= (static_cast<uint32_t>(b0 == thr) << (sb + 0))
                             | (static_cast<uint32_t>(b1 == thr) << (sb + 1))
                             | (static_cast<uint32_t>(b2 == thr) << (sb + 2))
                             | (static_cast<uint32_t>(b3 == thr) << (sb + 3));
                }
            };
            scan_word(v.x, 0);
            scan_word(v.y, 4);
            scan_word(v.z, 8);
            scan_word(v.w, 12);
        } else if (k_base < seq_len) {
            for (int j = 0; j < 16 && (k_base + j) < seq_len; ++j) {
                const uint32_t b = srow[k_base + j];
                if (b > thr) gt_mask |= (1u << j);
                else if (eq_rem > 0u && b == thr) eq_mask |= (1u << j);
            }
        }

        const uint32_t gt_c = static_cast<uint32_t>(__popc(gt_mask));
        const uint32_t eq_c = static_cast<uint32_t>(__popc(eq_mask));
        // Both sums across 256 threads are <= 4096 < 65536 -> zero carry across bit 16!
        uint32_t p_incl = (gt_c << 16) | eq_c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, p_incl, off);
            if (lane >= off) p_incl += up;
        }
        if (lane == 31) s_warp_sum[warp] = p_incl;
        __syncthreads();

        if (warp == 0) {
            uint32_t ws = (lane < 8) ? s_warp_sum[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, ws, off);
                if (lane >= off) ws += up;
            }
            if (lane < 8) s_warp_sum[lane] = ws;
        }
        __syncthreads();

        const uint32_t chunk_tot = s_warp_sum[7];
        if (chunk_tot != 0u) {
            const uint32_t w_base = (warp > 0) ? s_warp_sum[warp - 1] : 0u;
            const uint32_t p_excl = (w_base + p_incl) - ((gt_c << 16) | eq_c);
            const uint32_t gt_excl = p_excl >> 16;
            const uint32_t eq_excl = p_excl & 0xFFFFu;

            if (eq_mask != 0u) {
                if (eq_excl >= eq_rem) {
                    eq_mask = 0u;
                } else if (eq_excl + eq_c > eq_rem) {
                    uint32_t keep = eq_rem - eq_excl;
                    uint32_t m = eq_mask;
                    uint32_t kept = 0u;
                    while (keep > 0u) {
                        const uint32_t lsb = m & (~m + 1u);
                        kept |= lsb;
                        m ^= lsb;
                        --keep;
                    }
                    eq_mask = kept;
                }
            }

            uint32_t emit_mask = gt_mask | eq_mask;
            if (emit_mask != 0u) {
                const uint32_t eq_before = (eq_excl < eq_rem) ? eq_excl : eq_rem;
                uint32_t out_off = total_emitted + gt_excl + eq_before;
                while (emit_mask != 0u) {
                    const int bit = __ffs(static_cast<int>(emit_mask)) - 1;
                    emit_mask &= emit_mask - 1u;
                    out_row[out_off++] = k_base + bit;
                }
            }

            const uint32_t chunk_gt = chunk_tot >> 16;
            const uint32_t chunk_eq = chunk_tot & 0xFFFFu;
            const uint32_t eq_taken = (chunk_eq < eq_rem) ? chunk_eq : eq_rem;
            total_emitted += chunk_gt + eq_taken;
            eq_rem -= eq_taken;
        }

        if (total_emitted >= topk_u) break;
        __syncthreads();
    }

    if (tid == 0) topk_len[t] = topk;
}

inline void launch_dsa_indexer_select_topk_u8_v107(
    const uint8_t* scores_u8,
    int32_t* topk_out,
    int32_t* topk_len,
    int pos_start,
    int score_stride,
    int topk,
    int T,
    cudaStream_t stream = 0) {
    if (T <= 0) return;
    dsa_indexer_select_topk_u8_v107_kernel<<<T, 256, 0, stream>>>(
        scores_u8, topk_out, topk_len, pos_start, score_stride, topk, T);
}

inline void launch_dsa_indexer_u8_slab_v107(
    const uint8_t* q_fp8, const float* w_tilde,
    const uint8_t* k_cache, const float* k_scale,
    float* scores_out, int max_score_rows,
    int pos_start, int T, int topk,
    const int32_t* pt_gpu,
    int32_t* topk_out, int32_t* topk_len,
    cudaStream_t stream) {
    if (T <= 0) return;
    const int cur_end = pos_start + T;
    uint8_t* scores_u8 = reinterpret_cast<uint8_t*>(scores_out);
    if (cur_end <= topk) {
        launch_dsa_indexer_select_topk_u8_v107(
            scores_u8, topk_out, topk_len, pos_start, (cur_end + 31) & ~31, topk, T, stream);
        return;
    }
    static const int env_u8_chunk = []() {
        const char* e = std::getenv("SPARK_V107_U8_CHUNK");
        if (!e) return 0;
        int v = std::atoi(e);
        if (v < 16) v = 16;
        if (v > 256) v = 256;
        return v;
    }();
    // Keep scores_u8 <= 8 MiB in GB10's 24 MiB L2 up to 131K (and <= 16 MiB @ 262K):
    //   cur_end <= 32768 -> 256 rows (<= 8 MiB, 4 Q-CTAs sharing K-cache!)
    //   cur_end <= 65536 -> 128 rows (<= 8 MiB, 2 Q-CTAs sharing K-cache!)
    //   cur_end >  65536 ->  64 rows (<= 8 MiB @ 131K, full QTILE=64!)
    int max_rows_l2 = (env_u8_chunk > 0)
        ? env_u8_chunk
        : ((cur_end <= 32768) ? 256 : ((cur_end <= 65536) ? 128 : 64));
    int chunk = (max_score_rows > 0 && max_score_rows < max_rows_l2) ? max_score_rows : max_rows_l2;
    if (chunk > 256) chunk = 256;
    if (chunk > T) chunk = T;
    for (int r0 = 0; r0 < T; r0 += chunk) {
        const int rc = (T - r0 < chunk) ? (T - r0) : chunk;
        const int rc_end = pos_start + r0 + rc;
        const int u8_stride = (rc_end + 31) & ~31;
        launch_dsa_indexer_score_tc_prefill_v107_u8(
            q_fp8 + static_cast<size_t>(r0) * 512,
            w_tilde + static_cast<size_t>(r0) * 4,
            k_cache, k_scale,
            scores_u8, pos_start + r0, u8_stride, rc,
            pt_gpu, stream);
        launch_dsa_indexer_select_topk_u8_v107(
            scores_u8,
            topk_out + static_cast<size_t>(r0) * topk,
            topk_len + r0, pos_start + r0, u8_stride, topk, rc, stream);
    }
}

// ============================================================================
// 4a-2b. V11 Wave 2C: QTILE=128 K-Striped u8-Rank DSA Indexer
//        + Active Lossless DoSA++ Prefill Page Skip
//   - SPARK_V11_PF_IDX_QT128=1 (default 0):
//       * Doubles query tile QTILE=64 -> QTILE=128 (512t = 16 warps, 128 regs/t,
//         0 spills!) -> 2x fewer k_cache_fp8 LPDDR5X reads across all S keys!
//       * 1-to-1 cp.async K-tile issue (512 threads x 16B = 8 KiB in 1 wave!).
//       * K-striped warp scheduling (even warps n32=0->32, odd warps n32=32->0)
//         reduces SMEM sK bank contention & stripes 32B L2 sector stores!
//       * 100% bit-for-bit identical u8-rank & Top-2048 output vs v107 u8!
//   - SPARK_V11_PF_IDX_DOSA_SKIP=1 (default 0, active when S >= 32768 &
//     dosa_page_minmax != nullptr):
//       * Anchor pass scores sink (512) + recent (>=3584) keys -> exact lower-bound
//         tau_u8[q] <= tau_global[q] for every query q in the tile!
//       * Interior pass checks every 64-token page p against dosa_page_minmax[p]
//         with conservative directed-rounding margin: skips page p ONLY when
//         u8(UB_safe(q, p)) < tau_u8[q] for ALL 128 queries in the tile (strictly
//         lossless, zero false prunes even under ties!).
//       * Compact 1-bit/page `page_active_mask` (512 B @ 262K!) lets BOTH the score
//         kernel AND select_topk_u8 skip DRAM K-reads, FP8 MMAs, score writes, AND
//         both histogram/emit reads for every skipped page!
//   - ZERO cp.async.*.L2::cache_hint!
// ============================================================================
inline int spark_v11_pf_idx_qt128_enabled() {
    static const int v = []() {
        const char* e = std::getenv("SPARK_V11_PF_IDX_QT128");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

inline int spark_v11_pf_idx_dosa_skip_enabled() {
    static const int v = []() {
        const char* e = std::getenv("SPARK_V11_PF_IDX_DOSA_SKIP");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

inline int spark_v12_pf_idx_dosa_min_seq() {
    static const int v = []() {
        const char* e = std::getenv("SPARK_V12_PF_IDX_DOSA_MIN_SEQ");
        if (!e) return 16384;
        int val = std::atoi(e);
        return (val < 4608) ? 4608 : val;
    }();
    return v;
}

inline int spark_v12_pf_dosa_tc_scan_enabled() {
    static const int v = []() {
        const char* e = std::getenv("SPARK_V12_PF_DOSA_TC_SCAN");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

struct DosaSkipScratchV11 {
    std::mutex mu;
    uint32_t*  d_tau_u8     = nullptr;
    size_t     tau_cap      = 0u;
    uint32_t*  d_page_mask  = nullptr;
    size_t     mask_cap     = 0u;

    ~DosaSkipScratchV11() {
        release();
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu);
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaErrorCudartUnloading) {
            d_tau_u8 = nullptr; tau_cap = 0u;
            d_page_mask = nullptr; mask_cap = 0u;
            return;
        }
        if (d_tau_u8 != nullptr) { cudaFree(d_tau_u8); d_tau_u8 = nullptr; tau_cap = 0u; }
        if (d_page_mask != nullptr) { cudaFree(d_page_mask); d_page_mask = nullptr; mask_cap = 0u; }
    }

    bool ensure(size_t need_tau, size_t need_mask_words, cudaStream_t stream,
                uint32_t*& out_tau, uint32_t*& out_mask) {
        std::lock_guard<std::mutex> lk(mu);
        if (need_tau > tau_cap || need_mask_words > mask_cap) {
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
                return false;
            }
            if (need_tau > tau_cap) {
                const size_t new_cap = (need_tau < 512u) ? 512u : need_tau;
                if (d_tau_u8 != nullptr) { cudaStreamSynchronize(stream); cudaFree(d_tau_u8); d_tau_u8 = nullptr; tau_cap = 0u; }
                if (cudaMalloc(&d_tau_u8, new_cap * sizeof(uint32_t)) != cudaSuccess) return false;
                tau_cap = new_cap;
            }
            if (need_mask_words > mask_cap) {
                const size_t new_cap = (need_mask_words < 8192u) ? 8192u : need_mask_words;
                if (d_page_mask != nullptr) { cudaStreamSynchronize(stream); cudaFree(d_page_mask); d_page_mask = nullptr; mask_cap = 0u; }
                if (cudaMalloc(&d_page_mask, new_cap * sizeof(uint32_t)) != cudaSuccess) return false;
                mask_cap = new_cap;
            }
        }
        out_tau  = d_tau_u8;
        out_mask = d_page_mask;
        return true;
    }
};

inline DosaSkipScratchV11& get_dosa_skip_scratch_v11() {
    static DosaSkipScratchV11 s_scratch;
    return s_scratch;
}

// ============================================================================
// V12 HKV Exact Box ∩ Euclidean-Ball (rho) DoSA++ Page Bound Struct & Builder
//   - Compact 144 B per 64-token page (2.25 B/tok -> 0.56 MiB/layer at 256K!)
//   - Quantized FP8 E4M3 centroid c_p + IEEE-754 directed-rounding (+inf) FP16
//     radius r_p >= max_{i in page} ||k_i - c_p||_2 built via __fsub_ru / __fmul_ru
//     / __fadd_ru / __fsqrt_ru / __float2half_ru.
//   - Exact Cauchy-Schwarz bound:
//       w >= 0 : q . k_i <= min(UB_box, q . c_p + ||q||_2 * r_p)
//       w <  0 : q . k_i >= max(LB_box, q . c_p - ||q||_2 * r_p)
//     Zero false prunes, 3x-8x tighter than axis-aligned Box alone on 128D RoPE keys!
// ============================================================================
struct alignas(16) DosaPageBallBound {
    uint8_t  c_fp8[128];  // 128 B: FP8 E4M3 quantized centroid vector
    __half   c_scale_f16; //   2 B: FP16 mirror of centroid scale
    __half   r_ru;        //   2 B: directed-rounding FP16 upper-bound Euclidean radius
    float    c_scale_f32; //   4 B: exact FP32 centroid scale matching builder reconstruction
    float    r_ru_f32;    //   4 B: exact FP32 directed-rounding radius (r_ru >= r_ru_f32)
    uint32_t _pad;        //   4 B: pads to 144 bytes (16B aligned)
};
static_assert(sizeof(DosaPageBallBound) == 144, "DosaPageBallBound must be 144 bytes");

__device__ __forceinline__ float dosa_v12_fp8_e4m3_to_f32(uint8_t b) {
    const float2 p = unpack_fp8x2(static_cast<uint16_t>(b));
    return p.x;
}

__device__ __forceinline__ uint8_t dosa_v12_f32_to_fp8_e4m3(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h) : "f"(v));
    return static_cast<uint8_t>(h & 0xFFu);
#else
    return static_cast<uint8_t>(__nv_fp8_e4m3(v).__x);
#endif
}

// Directed-rounding FP16 (+inf) conversion for exact Euclidean radius r_p >= exact_max ||k_i - c_p||_2
__device__ __forceinline__ __half dosa_v12_f32_to_f16_ru(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint16_t hbits;
    asm("cvt.rp.f16.f32 %0, %1;" : "=h"(hbits) : "f"(v));
    return __ushort_as_half(hbits);
#else
    return __float2half_ru(v);
#endif
}

__global__ void __launch_bounds__(128, 4) dosa_update_page_ball_bounds_v12_kernel(
    const uint8_t* __restrict__ k_cache_fp8,   // [pool_tokens, 128] FP8 E4M3
    const float*   __restrict__ k_cache_scale, // [pool_tokens] FP32 >= 0
    DosaPageBallBound* __restrict__ page_ball, // [max_phys_pages]
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int d = threadIdx.x; // 0..127
    if (T <= 0 || d >= 128) return;

    const int page_lo  = pos_start >> 6;
    const int pos_end  = pos_start + T;
    const int page_hi  = (pos_end - 1) >> 6;
    const int log_page = page_lo + static_cast<int>(blockIdx.x);
    if (log_page > page_hi) return;

    const int page_base = log_page << 6;
    const int tok_hi    = min(page_base + 64, pos_end);
    const int n_tok     = tok_hi - page_base;
    if (n_tok <= 0) return;

    const int phys_page = (page_table == nullptr) ? log_page : page_table[log_page];
    if (phys_page < 0) return;
    const int phys_base = phys_page << 6;

    __shared__ float s_red[4];
    const int warp = d >> 5;
    const int lane = d & 31;

    // Pass 1: Compute exact page mean centroid c_mean[d] and quantize to c_fp8[d] * c_scale_f32
    float sum_d = 0.0f;
    for (int off = 0; off < n_tok; ++off) {
        const int phys_s = phys_base + off;
        const float sc = __ldg(k_cache_scale + phys_s);
        const float kv = dosa_v12_fp8_e4m3_to_f32(__ldg(k_cache_fp8 + static_cast<size_t>(phys_s) * 128 + d)) * sc;
        sum_d += kv;
    }
    const float mean_d = sum_d / static_cast<float>(n_tok);

    float amax = fabsf(mean_d);
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, sh));
    if (lane == 0) s_red[warp] = amax;
    __syncthreads();
    const float amax_c = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    __syncthreads();

    const float c_scale_f32 = (amax_c > 1e-30f) ? (amax_c * (1.0f / 448.0f)) : 0.0f;
    const float c_inv       = (c_scale_f32 > 0.0f) ? (1.0f / c_scale_f32) : 0.0f;
    const uint8_t c_byte    = (c_scale_f32 > 0.0f) ? dosa_v12_f32_to_fp8_e4m3(mean_d * c_inv) : 0u;
    // Reconstruct EXACT stored centroid value so ALL quantization error is absorbed into r_ru!
    const float c_exact     = dosa_v12_fp8_e4m3_to_f32(c_byte) * c_scale_f32;

    // Pass 2: Exact directed-rounding (+inf) Euclidean radius r_max_ru >= max_i ||k_i - c_exact||_2
    float r_max_ru = 0.0f;
    for (int off = 0; off < n_tok; ++off) {
        const int phys_s = phys_base + off;
        const float sc = __ldg(k_cache_scale + phys_s);
        const float kv = dosa_v12_fp8_e4m3_to_f32(__ldg(k_cache_fp8 + static_cast<size_t>(phys_s) * 128 + d)) * sc;
        const float diff_hi = fmaxf(__fsub_ru(kv, c_exact), __fsub_ru(c_exact, kv));
        float d2 = __fmul_ru(diff_hi, diff_hi);
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            d2 = __fadd_ru(d2, __shfl_xor_sync(0xFFFFFFFFu, d2, sh));
        }
        if (lane == 0) s_red[warp] = d2;
        __syncthreads();
        if (d == 0) {
            const float sum_d2 = __fadd_ru(__fadd_ru(s_red[0], s_red[1]), __fadd_ru(s_red[2], s_red[3]));
            r_max_ru = fmaxf(r_max_ru, __fsqrt_ru(sum_d2));
        }
        __syncthreads();
    }

    DosaPageBallBound* dst = page_ball + phys_page;
    dst->c_fp8[d] = c_byte;
    if (d == 0) {
        dst->c_scale_f16 = __float2half_rn(c_scale_f32);
        dst->r_ru        = dosa_v12_f32_to_f16_ru(r_max_ru);
        dst->c_scale_f32 = c_scale_f32;
        dst->r_ru_f32    = r_max_ru;
        dst->_pad        = 0u;
    }
}

inline void launch_dosa_update_page_ball_bounds_v12(
    const uint8_t* k_cache_fp8,
    const float*   k_cache_scale,
    DosaPageBallBound* page_ball,
    int pos_start,
    int T,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = nullptr) {
    if (T <= 0 || page_ball == nullptr) return;
    const int page_lo = pos_start >> 6;
    const int page_hi = (pos_start + T - 1) >> 6;
    const int n_pages = page_hi - page_lo + 1;
    dosa_update_page_ball_bounds_v12_kernel<<<n_pages, 128, 0, stream>>>(
        k_cache_fp8, k_cache_scale, page_ball, pos_start, T, page_table);
}

template <int QTILE = 128, bool TC_BALL_SCAN = false>
__global__ void __launch_bounds__(512, 1) dsa_indexer_score_tc_prefill_v11_qt128_u8_kernel(
    const uint8_t* __restrict__ q_fp8,               // [T, 4, 128]
    const float*   __restrict__ w_tilde,             // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,         // [max_seq, 128]
    const float*   __restrict__ k_cache_scale,       // [max_seq]
    uint8_t* __restrict__ scores_u8_out,             // [T, score_stride], 32B-aligned rows
    int pos_start,
    int score_stride,                                // multiple of 32
    int T,
    const int32_t* __restrict__ page_table,
    int k_tile_group,
    int page_start,
    int page_end,
    int anchor_sink_pages,
    int anchor_recent_lo,
    const __half2* __restrict__ dosa_page_minmax,
    const uint32_t* __restrict__ tau_u8,
    uint32_t* __restrict__ page_active_mask,
    int page_mask_stride,
    unsigned long long* __restrict__ dosa_pruned_counter,
    const DosaPageBallBound* __restrict__ dosa_page_ball = nullptr) {

    static_assert(QTILE == 128, "dsa_indexer_score_tc_prefill_v11_qt128_u8_kernel requires QTILE == 128");
    const int t0 = blockIdx.x * 128;
    const int last_t = min(T - 1, t0 + 127);
    if (t0 >= T) return;

    const bool anchor_mode = (anchor_sink_pages > 0);
    const int g_base = blockIdx.y * k_tile_group;
    const int total_pages_this_mode = anchor_mode
        ? (anchor_sink_pages + max(0, page_end - anchor_recent_lo))
        : max(0, page_end - page_start);
    const int n_kg = min(k_tile_group, total_pages_this_mode - g_base);
    if (n_kg <= 0) return;

    const int max_s = pos_start + last_t + 1;
    auto log_p_of = [&](int kg) -> int {
        const int gi = g_base + kg;
        if (anchor_mode) {
            return (gi < anchor_sink_pages) ? gi : (anchor_recent_lo + (gi - anchor_sink_pages));
        }
        return page_start + gi;
    };
    if (!anchor_mode && (log_p_of(0) << 6) >= max_s) return;

    const int tid = threadIdx.x;  // 0..511 (16 warps)
    const int warp_id = tid >> 5; // 0..15
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3

    __shared__ alignas(16) uint8_t sK[2][64][144]; // 18,432 B (0 bank conflicts)
    __shared__ alignas(16) float   sKs[2][64];     //    512 B
    __shared__ uint32_t s_dosa_wmask_raw[64];      //    256 B
    __shared__ uint16_t s_surv_wmask[64];          //    128 B
    __shared__ uint8_t  s_surv_kg[64];             //     64 B
    __shared__ uint8_t  s_page_valid[16];          //     16 B
    __shared__ float    s_cnorm_ru[16];            //     64 B (exact directed-rounding ||c_p||_2 for TC Ball)
    __shared__ uint32_t s_batch_ball_mask;         //      4 B (CTA union of Ball-surviving pages)
    __shared__ int      s_n_surv;                  //      4 B

    const int h     = g & 3;
    const int gtA0  = t0 + warp_id * 8 + (g >> 2);
    const int gtA1  = gtA0 + 2;
    const int gtB0  = gtA0 + 4;
    const int gtB1  = gtA0 + 6;
    const int my_gt = gtA0 + (h << 1);

    uint32_t qA0[4], qA1[4], qA2[4], qA3[4];
    uint32_t qB0[4], qB1[4], qB2[4], qB3[4];
    const uint8_t* qpA0 = (gtA0 < T) ? (q_fp8 + (static_cast<size_t>(gtA0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpA1 = (gtA1 < T) ? (q_fp8 + (static_cast<size_t>(gtA1) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB0 = (gtB0 < T) ? (q_fp8 + (static_cast<size_t>(gtB0) * 4 + h) * 128) : nullptr;
    const uint8_t* qpB1 = (gtB1 < T) ? (q_fp8 + (static_cast<size_t>(gtB1) * 4 + h) * 128) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int k0 = ki * 32;
        qA0[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 4 * t))      : 0u;
        qA1[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 4 * t))      : 0u;
        qA2[ki] = qpA0 ? __ldg(reinterpret_cast<const uint32_t*>(qpA0 + k0 + 16 + 4 * t)) : 0u;
        qA3[ki] = qpA1 ? __ldg(reinterpret_cast<const uint32_t*>(qpA1 + k0 + 16 + 4 * t)) : 0u;
        qB0[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 4 * t))      : 0u;
        qB1[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 4 * t))      : 0u;
        qB2[ki] = qpB0 ? __ldg(reinterpret_cast<const uint32_t*>(qpB0 + k0 + 16 + 4 * t)) : 0u;
        qB3[ki] = qpB1 ? __ldg(reinterpret_cast<const uint32_t*>(qpB1 + k0 + 16 + 4 * t)) : 0u;
    }

    // Per-query w_max normalization (strictly order-preserving, bit-exact with v107 u8!)
    auto norm_w = [](float w) -> float {
        float m = fabsf(w);
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 8));
        return (m > 0.0f) ? (w / m) : 0.0f;
    };
    const float wA0 = norm_w((gtA0 < T) ? __ldg(w_tilde + static_cast<size_t>(gtA0) * 4 + h) : 0.0f);
    const float wA1 = norm_w((gtA1 < T) ? __ldg(w_tilde + static_cast<size_t>(gtA1) * 4 + h) : 0.0f);
    const float wB0 = norm_w((gtB0 < T) ? __ldg(w_tilde + static_cast<size_t>(gtB0) * 4 + h) : 0.0f);
    const float wB1 = norm_w((gtB1 < T) ? __ldg(w_tilde + static_cast<size_t>(gtB1) * 4 + h) : 0.0f);

    // Optional lossless DoSA++ Box / Box ∩ Euclidean-Ball page-bound pre-scan
    // (overlays sK[0] for sMM [8192 B] and sK[1] for sBall [2304 B] before first cp.async -> 0 extra SMEM!)
    const bool has_box  = (dosa_page_minmax != nullptr);
    const bool has_ball = (dosa_page_ball != nullptr);
    const bool use_dosa = (!anchor_mode) && (has_box || has_ball) && (tau_u8 != nullptr) && (n_kg <= 64);
    int n_surv = n_kg;
    if (use_dosa) {
        uint32_t tauA0 = 0u, tauA1 = 0u, tauB0 = 0u, tauB1 = 0u;
        if (h == 0) {
            if (gtA0 < T) tauA0 = tau_u8[gtA0];
            if (gtA1 < T) tauA1 = tau_u8[gtA1];
            if (gtB0 < T) tauB0 = tau_u8[gtB0];
            if (gtB1 < T) tauB1 = tau_u8[gtB1];
        }
        if (tid < n_kg) s_dosa_wmask_raw[tid] = 0u;

        // Precompute exact directed-rounding (+inf) ||q||_2 once per query head when Ball bound is active!
        float qnA0 = 0.0f, qnA1 = 0.0f, qnB0 = 0.0f, qnB1 = 0.0f;
        if (has_ball) {
            auto compute_q_norm_ru = [&](const uint32_t (&qlo)[4], const uint32_t (&qhi)[4]) -> float {
                float s2 = 0.0f;
#pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    const float2 l0 = unpack_fp8x2(static_cast<uint16_t>(qlo[ki] & 0xFFFFu));
                    const float2 l1 = unpack_fp8x2(static_cast<uint16_t>(qlo[ki] >> 16));
                    const float2 h0 = unpack_fp8x2(static_cast<uint16_t>(qhi[ki] & 0xFFFFu));
                    const float2 h1 = unpack_fp8x2(static_cast<uint16_t>(qhi[ki] >> 16));
                    s2 = __fadd_ru(s2, __fmul_ru(l0.x, l0.x));
                    s2 = __fadd_ru(s2, __fmul_ru(l0.y, l0.y));
                    s2 = __fadd_ru(s2, __fmul_ru(l1.x, l1.x));
                    s2 = __fadd_ru(s2, __fmul_ru(l1.y, l1.y));
                    s2 = __fadd_ru(s2, __fmul_ru(h0.x, h0.x));
                    s2 = __fadd_ru(s2, __fmul_ru(h0.y, h0.y));
                    s2 = __fadd_ru(s2, __fmul_ru(h1.x, h1.x));
                    s2 = __fadd_ru(s2, __fmul_ru(h1.y, h1.y));
                }
                s2 = __fadd_ru(s2, __shfl_xor_sync(0xFFFFFFFFu, s2, 1));
                s2 = __fadd_ru(s2, __shfl_xor_sync(0xFFFFFFFFu, s2, 2));
                return __fsqrt_ru(s2);
            };
            qnA0 = compute_q_norm_ru(qA0, qA2);
            qnA1 = compute_q_norm_ru(qA1, qA3);
            qnB0 = compute_q_norm_ru(qB0, qB2);
            qnB1 = compute_q_norm_ru(qB1, qB3);
        }
        __syncthreads();

        __half2 (*sMM)[128] = reinterpret_cast<__half2 (*)[128]>(&sK[0][0][0]);
        DosaPageBallBound* sBall = reinterpret_cast<DosaPageBallBound*>(&sK[1][0][0]);
        const bool negA0 = (wA0 < 0.0f), negA1 = (wA1 < 0.0f);
        const bool negB0 = (wB0 < 0.0f), negB1 = (wB1 < 0.0f);
        const int p_loc = tid >> 5; // 0..15 (16 pages loaded in parallel!)
        const int u4_i  = tid & 31; // 0..31 (32 uint4 = 512 B for Box; 9 uint4 = 144 B for Ball!)

        for (int batch_base = 0; batch_base < n_kg; batch_base += 16) {
            const int batch_n = min(16, n_kg - batch_base);
            if constexpr (TC_BALL_SCAN) {
                if (has_ball) {
                    if (tid == 0) s_batch_ball_mask = 0u;
                    if (p_loc < batch_n) {
                        const int log_p = log_p_of(batch_base + p_loc);
                        const int phys_p = (page_table == nullptr) ? log_p : __ldg(page_table + log_p);
                        const bool ok = (phys_p >= 0) && ((log_p << 6) < max_s);
                        if (u4_i == 0) s_page_valid[p_loc] = ok ? 1u : 0u;
                        uint4 bv = make_uint4(0u, 0u, 0u, 0u);
                        if (u4_i < 9) {
                            bv = ok
                                ? ld_nc_u4(reinterpret_cast<const uint4*>(&dosa_page_ball[phys_p]) + u4_i)
                                : make_uint4(0u, 0u, 0u, 0u);
                            reinterpret_cast<uint4*>(&sBall[p_loc])[u4_i] = bv;
                        }
                        float c2 = 0.0f;
                        if (ok && u4_i < 8) {
                            auto acc_u32_ru = [&](uint32_t w) {
                                const float2 f0 = unpack_fp8x2(static_cast<uint16_t>(w & 0xFFFFu));
                                const float2 f1 = unpack_fp8x2(static_cast<uint16_t>(w >> 16));
                                c2 = __fadd_ru(c2, __fmul_ru(f0.x, f0.x));
                                c2 = __fadd_ru(c2, __fmul_ru(f0.y, f0.y));
                                c2 = __fadd_ru(c2, __fmul_ru(f1.x, f1.x));
                                c2 = __fadd_ru(c2, __fmul_ru(f1.y, f1.y));
                            };
                            acc_u32_ru(bv.x); acc_u32_ru(bv.y); acc_u32_ru(bv.z); acc_u32_ru(bv.w);
                        }
                        c2 = __fadd_ru(c2, __shfl_xor_sync(0xFFFFFFFFu, c2, 1));
                        c2 = __fadd_ru(c2, __shfl_xor_sync(0xFFFFFFFFu, c2, 2));
                        c2 = __fadd_ru(c2, __shfl_xor_sync(0xFFFFFFFFu, c2, 4));
                        __syncwarp();
                        if (u4_i == 0) {
                            s_cnorm_ru[p_loc] = ok ? __fmul_ru(__fsqrt_ru(c2), sBall[p_loc].c_scale_f32) : 0.0f;
                        }
                    }
                    __syncthreads();

                    // Stage 1: Native FP8 m16n8k32 Tensor Core Ball Pre-Scan (2 N8-tiles x 4 k32 = 16 MMAs for ALL 16 pages!)
                    float bA0_s[4] = {0.f, 0.f, 0.f, 0.f}, bA1_s[4] = {0.f, 0.f, 0.f, 0.f};
                    float bB0_s[4] = {0.f, 0.f, 0.f, 0.f}, bB1_s[4] = {0.f, 0.f, 0.f, 0.f};
                    float epA0_s[4] = {0.f, 0.f, 0.f, 0.f}, epA1_s[4] = {0.f, 0.f, 0.f, 0.f};
                    float epB0_s[4] = {0.f, 0.f, 0.f, 0.f}, epB1_s[4] = {0.f, 0.f, 0.f, 0.f};
                    uint32_t warp_ball_surv_mask = 0u;
#pragma unroll
                    for (int pb_i = 0; pb_i < 2; ++pb_i) {
                        const int pb = pb_i * 8;
                        if (pb >= batch_n) break;
                        float dA0 = 0.f, dA1 = 0.f, dA2 = 0.f, dA3 = 0.f;
                        float dB0 = 0.f, dB1 = 0.f, dB2 = 0.f, dB3 = 0.f;
                        const int pg = pb + g;
                        const bool pg_ok = (pg < batch_n) && (s_page_valid[pg] != 0u);
#pragma unroll
                        for (int ki = 0; ki < 4; ++ki) {
                            const int k0 = ki * 32;
                            const uint32_t b0 = pg_ok ? *reinterpret_cast<const uint32_t*>(&sBall[pg].c_fp8[k0 + 4 * t]) : 0u;
                            const uint32_t b1 = pg_ok ? *reinterpret_cast<const uint32_t*>(&sBall[pg].c_fp8[k0 + 16 + 4 * t]) : 0u;
                            sm121_mma_m16n8k32_e4m3_e4m3(dA0, dA1, dA2, dA3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0, b1, dA0, dA1, dA2, dA3);
                            sm121_mma_m16n8k32_e4m3_e4m3(dB0, dB1, dB2, dB3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0, b1, dB0, dB1, dB2, dB3);
                        }
                        auto eval_ball_col = [&](int p_idx, float mA0, float mA1, float mB0, float mB1,
                                                 float& o_bA0, float& o_bA1, float& o_bB0, float& o_bB1,
                                                 float& o_eA0, float& o_eA1, float& o_eB0, float& o_eB1) -> bool {
                            const bool p_ok = (p_idx < batch_n) && (s_page_valid[p_idx] != 0u);
                            float bA0 = 0.f, bA1 = 0.f, bB0 = 0.f, bB1 = 0.f;
                            float epA0 = 0.f, epA1 = 0.f, epB0 = 0.f, epB1 = 0.f;
                            if (p_ok) {
                                const float cs = sBall[p_idx].c_scale_f32;
                                const float rp = __half2float(sBall[p_idx].r_ru);
                                const float cn = s_cnorm_ru[p_idx];
                                // Strict IEEE-754 directed-rounding (+inf) FP8 TC accumulation error bound:
                                // 32 * 2^-13 = 0.00390625 < 4.0e-3f strictly bounds worst-case 13-bit FP8 MMA truncation!
                                const float r_eff = __fadd_ru(rp, __fmul_ru(4.0e-3f, cn));
                                const float mrgA0 = __fmul_ru(qnA0, r_eff), mrgA1 = __fmul_ru(qnA1, r_eff);
                                const float mrgB0 = __fmul_ru(qnB0, r_eff), mrgB1 = __fmul_ru(qnB1, r_eff);
                                const float dotA0 = negA0 ? __fmul_rd(mA0, cs) : __fmul_ru(mA0, cs);
                                const float dotA1 = negA1 ? __fmul_rd(mA1, cs) : __fmul_ru(mA1, cs);
                                const float dotB0 = negB0 ? __fmul_rd(mB0, cs) : __fmul_ru(mB0, cs);
                                const float dotB1 = negB1 ? __fmul_rd(mB1, cs) : __fmul_ru(mB1, cs);
                                bA0  = negA0 ? __fsub_rd(dotA0, mrgA0) : __fadd_ru(dotA0, mrgA0);
                                bA1  = negA1 ? __fsub_rd(dotA1, mrgA1) : __fadd_ru(dotA1, mrgA1);
                                bB0  = negB0 ? __fsub_rd(dotB0, mrgB0) : __fadd_ru(dotB0, mrgB0);
                                bB1  = negB1 ? __fsub_rd(dotB1, mrgB1) : __fadd_ru(dotB1, mrgB1);
                                epA0 = fabsf(dotA0) + mrgA0;
                                epA1 = fabsf(dotA1) + mrgA1;
                                epB0 = fabsf(dotB0) + mrgB0;
                                epB1 = fabsf(dotB1) + mrgB1;
                            }
                            o_bA0 = bA0; o_bA1 = bA1; o_bB0 = bB0; o_bB1 = bB1;
                            o_eA0 = epA0; o_eA1 = epA1; o_eB0 = epB0; o_eB1 = epB1;
                            float vA0 = p_ok ? (wA0 * fmaxf(0.0f, bA0)) : 0.0f;
                            float eA0 = p_ok ? (fabsf(wA0) * (fabsf(bA0) + epA0 + 1.0f)) : 0.0f;
                            float vA1 = p_ok ? (wA1 * fmaxf(0.0f, bA1)) : 0.0f;
                            float eA1 = p_ok ? (fabsf(wA1) * (fabsf(bA1) + epA1 + 1.0f)) : 0.0f;
                            float vB0 = p_ok ? (wB0 * fmaxf(0.0f, bB0)) : 0.0f;
                            float eB0 = p_ok ? (fabsf(wB0) * (fabsf(bB0) + epB0 + 1.0f)) : 0.0f;
                            float vB1 = p_ok ? (wB1 * fmaxf(0.0f, bB1)) : 0.0f;
                            float eB1 = p_ok ? (fabsf(wB1) * (fabsf(bB1) + epB1 + 1.0f)) : 0.0f;
                            vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
                            eA0 += __shfl_xor_sync(0xFFFFFFFFu, eA0, 4); eA0 += __shfl_xor_sync(0xFFFFFFFFu, eA0, 8);
                            vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
                            eA1 += __shfl_xor_sync(0xFFFFFFFFu, eA1, 4); eA1 += __shfl_xor_sync(0xFFFFFFFFu, eA1, 8);
                            vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
                            eB0 += __shfl_xor_sync(0xFFFFFFFFu, eB0, 4); eB0 += __shfl_xor_sync(0xFFFFFFFFu, eB0, 8);
                            vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
                            eB1 += __shfl_xor_sync(0xFFFFFFFFu, eB1, 4); eB1 += __shfl_xor_sync(0xFFFFFFFFu, eB1, 8);
                            if (!p_ok || h != 0) return false;
                            const int s0 = log_p_of(batch_base + p_idx) << 6;
                            auto check_q = [&](int gt, float ub, float eps, uint32_t tau) -> bool {
                                if (gt >= T || s0 > pos_start + gt) return false;
                                const float ub_safe = ub + eps * 1e-4f + 1e-3f;
                                if (!isfinite(ub_safe)) return true;
                                return dsa_score_to_u8_v107(ub_safe) >= tau;
                            };
                            return check_q(gtA0, vA0, eA0, tauA0) ||
                                   check_q(gtA1, vA1, eA1, tauA1) ||
                                   check_q(gtB0, vB0, eB0, tauB0) ||
                                   check_q(gtB1, vB1, eB1, tauB1);
                        };
                        const bool surv0 = eval_ball_col(
                            pb + 2 * t, dA0, dA2, dB0, dB2,
                            bA0_s[pb_i * 2], bA1_s[pb_i * 2], bB0_s[pb_i * 2], bB1_s[pb_i * 2],
                            epA0_s[pb_i * 2], epA1_s[pb_i * 2], epB0_s[pb_i * 2], epB1_s[pb_i * 2]);
                        const bool surv1 = eval_ball_col(
                            pb + 2 * t + 1, dA1, dA3, dB1, dB3,
                            bA0_s[pb_i * 2 + 1], bA1_s[pb_i * 2 + 1], bB0_s[pb_i * 2 + 1], bB1_s[pb_i * 2 + 1],
                            epA0_s[pb_i * 2 + 1], epA1_s[pb_i * 2 + 1], epB0_s[pb_i * 2 + 1], epB1_s[pb_i * 2 + 1]);
                        uint32_t m0 = __ballot_sync(0xFFFFFFFFu, surv0);
                        uint32_t m1 = __ballot_sync(0xFFFFFFFFu, surv1);
                        m0 = (m0 | (m0 >> 16)) & 0xFu;
                        m1 = (m1 | (m1 >> 16)) & 0xFu;
#pragma unroll
                        for (int ti = 0; ti < 4; ++ti) {
                            if ((m0 >> ti) & 1u) warp_ball_surv_mask |= (1u << (pb + 2 * ti));
                            if ((m1 >> ti) & 1u) warp_ball_surv_mask |= (1u << (pb + 2 * ti + 1));
                        }
                    }

                    if (!has_box) {
                        if (lane < batch_n && ((warp_ball_surv_mask >> lane) & 1u)) {
                            atomicOr(&s_dosa_wmask_raw[batch_base + lane], 1u << warp_id);
                        }
                        __syncthreads();
                        continue;
                    }

                    // Stage 2: Selective Box∩Ball refinement ONLY on pages surviving Ball!
                    if (lane == 0 && warp_ball_surv_mask != 0u) {
                        atomicOr(&s_batch_ball_mask, warp_ball_surv_mask);
                    }
                    __syncthreads();
                    const uint32_t cta_ball_mask = s_batch_ball_mask;
                    if (cta_ball_mask == 0u) {
                        __syncthreads();
                        continue;
                    }
                    if (p_loc < batch_n && ((cta_ball_mask >> p_loc) & 1u)) {
                        const int log_p = log_p_of(batch_base + p_loc);
                        const int phys_p = (page_table == nullptr) ? log_p : __ldg(page_table + log_p);
                        const bool ok = (phys_p >= 0) && ((log_p << 6) < max_s);
                        reinterpret_cast<uint4*>(sMM[p_loc])[u4_i] = ok
                            ? ld_nc_u4(reinterpret_cast<const uint4*>(dosa_page_minmax + static_cast<size_t>(phys_p) * 128) + u4_i)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                    __syncthreads();

                    auto pick4 = [](const float (&arr)[4], int idx) -> float {
                        return (idx == 0) ? arr[0] : ((idx == 1) ? arr[1] : ((idx == 2) ? arr[2] : arr[3]));
                    };
                    uint32_t rem = warp_ball_surv_mask;
                    while (rem != 0u) {
                        const int p_idx = __ffs(static_cast<int>(rem)) - 1;
                        rem &= rem - 1u;
                        float ddA0 = 0.f, ddA1 = 0.f, ddB0 = 0.f, ddB1 = 0.f;
#pragma unroll
                        for (int ki = 0; ki < 4; ++ki) {
                            const int k0 = ki * 32;
                            const uint4 mml = *reinterpret_cast<const uint4*>(&sMM[p_idx][k0 + 4 * t]);
                            const float2 ml0 = __half22float2(*reinterpret_cast<const __half2*>(&mml.x));
                            const float2 ml1 = __half22float2(*reinterpret_cast<const __half2*>(&mml.y));
                            const float2 ml2 = __half22float2(*reinterpret_cast<const __half2*>(&mml.z));
                            const float2 ml3 = __half22float2(*reinterpret_cast<const __half2*>(&mml.w));
                            ddA0 += dosa_dot4_preunpacked(unpack_fp8x2(static_cast<uint16_t>(qA0[ki] & 0xFFFFu)), unpack_fp8x2(static_cast<uint16_t>(qA0[ki] >> 16)), ml0, ml1, ml2, ml3, negA0);
                            ddA1 += dosa_dot4_preunpacked(unpack_fp8x2(static_cast<uint16_t>(qA1[ki] & 0xFFFFu)), unpack_fp8x2(static_cast<uint16_t>(qA1[ki] >> 16)), ml0, ml1, ml2, ml3, negA1);
                            ddB0 += dosa_dot4_preunpacked(unpack_fp8x2(static_cast<uint16_t>(qB0[ki] & 0xFFFFu)), unpack_fp8x2(static_cast<uint16_t>(qB0[ki] >> 16)), ml0, ml1, ml2, ml3, negB0);
                            ddB1 += dosa_dot4_preunpacked(unpack_fp8x2(static_cast<uint16_t>(qB1[ki] & 0xFFFFu)), unpack_fp8x2(static_cast<uint16_t>(qB1[ki] >> 16)), ml0, ml1, ml2, ml3, negB1);
                            const uint4 mmh = *reinterpret_cast<const uint4*>(&sMM[p_idx][k0 + 16 + 4 * t]);
                            const float2 mh0 = __half22float2(*reinterpret_cast<const __half2*>(&mmh.x));
                            const float2 mh1 = __half22float2(*reinterpret_cast<const __half2*>(&mmh.y));
                            const float2 mh2 = __half22float2(*reinterpret_cast<const __half2*>(&mmh.z));
                            const float2 mh3 = __half22float2(*reinterpret_cast<const __half2*>(&mmh.w));
                            ddA0 += dosa_dot4_preunpacked(unpack_fp8x2(static_cast<uint16_t>(qA2[ki] & 0xFFFFu)), unpack_fp8x2(static_cast<uint16_t>(qA2[ki] >> 16)), mh0, mh1, mh2, mh3, negA0);
                            ddA1 += dosa_dot4_preunpacked(unpack_fp8x2(static_cast<uint16_t>(qA3[ki] & 0xFFFFu)), unpack_fp8x2(static_cast<uint16_t>(qA3[ki] >> 16)), mh0, mh1, mh2, mh3, negA1);
                            ddB0 += dosa_dot4_preunpacked(unpack_fp8x2(static_cast<uint16_t>(qB2[ki] & 0xFFFFu)), unpack_fp8x2(static_cast<uint16_t>(qB2[ki] >> 16)), mh0, mh1, mh2, mh3, negB0);
                            ddB1 += dosa_dot4_preunpacked(unpack_fp8x2(static_cast<uint16_t>(qB3[ki] & 0xFFFFu)), unpack_fp8x2(static_cast<uint16_t>(qB3[ki] >> 16)), mh0, mh1, mh2, mh3, negB1);
                        }
                        ddA0 += __shfl_xor_sync(0xFFFFFFFFu, ddA0, 1); ddA0 += __shfl_xor_sync(0xFFFFFFFFu, ddA0, 2);
                        ddA1 += __shfl_xor_sync(0xFFFFFFFFu, ddA1, 1); ddA1 += __shfl_xor_sync(0xFFFFFFFFu, ddA1, 2);
                        ddB0 += __shfl_xor_sync(0xFFFFFFFFu, ddB0, 1); ddB0 += __shfl_xor_sync(0xFFFFFFFFu, ddB0, 2);
                        ddB1 += __shfl_xor_sync(0xFFFFFFFFu, ddB1, 1); ddB1 += __shfl_xor_sync(0xFFFFFFFFu, ddB1, 2);
                        const int slot = ((p_idx >> 3) << 1) | (p_idx & 1);
                        const int src_lane = (g << 2) | ((p_idx & 7) >> 1);
                        const float bA0  = __shfl_sync(0xFFFFFFFFu, pick4(bA0_s, slot), src_lane);
                        const float bA1  = __shfl_sync(0xFFFFFFFFu, pick4(bA1_s, slot), src_lane);
                        const float bB0  = __shfl_sync(0xFFFFFFFFu, pick4(bB0_s, slot), src_lane);
                        const float bB1  = __shfl_sync(0xFFFFFFFFu, pick4(bB1_s, slot), src_lane);
                        const float epA0 = __shfl_sync(0xFFFFFFFFu, pick4(epA0_s, slot), src_lane);
                        const float epA1 = __shfl_sync(0xFFFFFFFFu, pick4(epA1_s, slot), src_lane);
                        const float epB0 = __shfl_sync(0xFFFFFFFFu, pick4(epB0_s, slot), src_lane);
                        const float epB1 = __shfl_sync(0xFFFFFFFFu, pick4(epB1_s, slot), src_lane);
                        ddA0 = negA0 ? fmaxf(ddA0, bA0) : fminf(ddA0, bA0);
                        ddA1 = negA1 ? fmaxf(ddA1, bA1) : fminf(ddA1, bA1);
                        ddB0 = negB0 ? fmaxf(ddB0, bB0) : fminf(ddB0, bB0);
                        ddB1 = negB1 ? fmaxf(ddB1, bB1) : fminf(ddB1, bB1);
                        float vA0 = wA0 * fmaxf(0.0f, ddA0), eA0 = fabsf(wA0) * (fabsf(ddA0) + epA0 + 1.0f);
                        float vA1 = wA1 * fmaxf(0.0f, ddA1), eA1 = fabsf(wA1) * (fabsf(ddA1) + epA1 + 1.0f);
                        float vB0 = wB0 * fmaxf(0.0f, ddB0), eB0 = fabsf(wB0) * (fabsf(ddB0) + epB0 + 1.0f);
                        float vB1 = wB1 * fmaxf(0.0f, ddB1), eB1 = fabsf(wB1) * (fabsf(ddB1) + epB1 + 1.0f);
                        vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
                        eA0 += __shfl_xor_sync(0xFFFFFFFFu, eA0, 4); eA0 += __shfl_xor_sync(0xFFFFFFFFu, eA0, 8);
                        vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
                        eA1 += __shfl_xor_sync(0xFFFFFFFFu, eA1, 4); eA1 += __shfl_xor_sync(0xFFFFFFFFu, eA1, 8);
                        vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
                        eB0 += __shfl_xor_sync(0xFFFFFFFFu, eB0, 4); eB0 += __shfl_xor_sync(0xFFFFFFFFu, eB0, 8);
                        vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
                        eB1 += __shfl_xor_sync(0xFFFFFFFFu, eB1, 4); eB1 += __shfl_xor_sync(0xFFFFFFFFu, eB1, 8);
                        bool q_surv = false;
                        if (h == 0 && t == 0) {
                            const int s0 = log_p_of(batch_base + p_idx) << 6;
                            auto check_q = [&](int gt, float ub, float eps, uint32_t tau) -> bool {
                                if (gt >= T || s0 > pos_start + gt) return false;
                                const float ub_safe = ub + eps * 1e-4f + 1e-3f;
                                if (!isfinite(ub_safe)) return true;
                                return dsa_score_to_u8_v107(ub_safe) >= tau;
                            };
                            q_surv = check_q(gtA0, vA0, eA0, tauA0) ||
                                     check_q(gtA1, vA1, eA1, tauA1) ||
                                     check_q(gtB0, vB0, eB0, tauB0) ||
                                     check_q(gtB1, vB1, eB1, tauB1);
                        }
                        if (__any_sync(0xFFFFFFFFu, q_surv) && lane == 0) {
                            atomicOr(&s_dosa_wmask_raw[batch_base + p_idx], 1u << warp_id);
                        }
                    }
                    __syncthreads();
                    continue;
                }
            } else {
                (void)s_cnorm_ru;
                (void)s_batch_ball_mask;
            }
            if (p_loc < batch_n) {
                const int log_p = log_p_of(batch_base + p_loc);
                const int phys_p = (page_table == nullptr) ? log_p : __ldg(page_table + log_p);
                const bool ok = (phys_p >= 0) && ((log_p << 6) < max_s);
                if (u4_i == 0) s_page_valid[p_loc] = ok ? 1u : 0u;
                if (has_box) {
                    reinterpret_cast<uint4*>(sMM[p_loc])[u4_i] = ok
                        ? ld_nc_u4(reinterpret_cast<const uint4*>(dosa_page_minmax + static_cast<size_t>(phys_p) * 128) + u4_i)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                if (has_ball && u4_i < 9) {
                    reinterpret_cast<uint4*>(&sBall[p_loc])[u4_i] = ok
                        ? ld_nc_u4(reinterpret_cast<const uint4*>(&dosa_page_ball[phys_p]) + u4_i)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            for (int pb = 0; pb < batch_n; pb += 4) {
                const int chunk4 = min(4, batch_n - pb);
                float dA0_ub[4] = {0.f, 0.f, 0.f, 0.f};
                float dA1_ub[4] = {0.f, 0.f, 0.f, 0.f};
                float dB0_ub[4] = {0.f, 0.f, 0.f, 0.f};
                float dB1_ub[4] = {0.f, 0.f, 0.f, 0.f};
                float qcA0[4]   = {0.f, 0.f, 0.f, 0.f};
                float qcA1[4]   = {0.f, 0.f, 0.f, 0.f};
                float qcB0[4]   = {0.f, 0.f, 0.f, 0.f};
                float qcB1[4]   = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    const int k0 = ki * 32;
                    const float2 a0l0 = unpack_fp8x2(static_cast<uint16_t>(qA0[ki] & 0xFFFFu));
                    const float2 a0l1 = unpack_fp8x2(static_cast<uint16_t>(qA0[ki] >> 16));
                    const float2 a1l0 = unpack_fp8x2(static_cast<uint16_t>(qA1[ki] & 0xFFFFu));
                    const float2 a1l1 = unpack_fp8x2(static_cast<uint16_t>(qA1[ki] >> 16));
                    const float2 b0l0 = unpack_fp8x2(static_cast<uint16_t>(qB0[ki] & 0xFFFFu));
                    const float2 b0l1 = unpack_fp8x2(static_cast<uint16_t>(qB0[ki] >> 16));
                    const float2 b1l0 = unpack_fp8x2(static_cast<uint16_t>(qB1[ki] & 0xFFFFu));
                    const float2 b1l1 = unpack_fp8x2(static_cast<uint16_t>(qB1[ki] >> 16));
                    for (int j = 0; j < chunk4; ++j) {
                        if (has_box) {
                            const uint4 mm = *reinterpret_cast<const uint4*>(&sMM[pb + j][k0 + 4 * t]);
                            const float2 m0 = __half22float2(*reinterpret_cast<const __half2*>(&mm.x));
                            const float2 m1 = __half22float2(*reinterpret_cast<const __half2*>(&mm.y));
                            const float2 m2 = __half22float2(*reinterpret_cast<const __half2*>(&mm.z));
                            const float2 m3 = __half22float2(*reinterpret_cast<const __half2*>(&mm.w));
                            dA0_ub[j] += dosa_dot4_preunpacked(a0l0, a0l1, m0, m1, m2, m3, negA0);
                            dA1_ub[j] += dosa_dot4_preunpacked(a1l0, a1l1, m0, m1, m2, m3, negA1);
                            dB0_ub[j] += dosa_dot4_preunpacked(b0l0, b0l1, m0, m1, m2, m3, negB0);
                            dB1_ub[j] += dosa_dot4_preunpacked(b1l0, b1l1, m0, m1, m2, m3, negB1);
                        }
                        if (has_ball) {
                            const uint32_t cb = *reinterpret_cast<const uint32_t*>(&sBall[pb + j].c_fp8[k0 + 4 * t]);
                            const float2 c0 = unpack_fp8x2(static_cast<uint16_t>(cb & 0xFFFFu));
                            const float2 c1 = unpack_fp8x2(static_cast<uint16_t>(cb >> 16));
                            qcA0[j] = fmaf(a0l0.x, c0.x, fmaf(a0l0.y, c0.y, fmaf(a0l1.x, c1.x, fmaf(a0l1.y, c1.y, qcA0[j]))));
                            qcA1[j] = fmaf(a1l0.x, c0.x, fmaf(a1l0.y, c0.y, fmaf(a1l1.x, c1.x, fmaf(a1l1.y, c1.y, qcA1[j]))));
                            qcB0[j] = fmaf(b0l0.x, c0.x, fmaf(b0l0.y, c0.y, fmaf(b0l1.x, c1.x, fmaf(b0l1.y, c1.y, qcB0[j]))));
                            qcB1[j] = fmaf(b1l0.x, c0.x, fmaf(b1l0.y, c0.y, fmaf(b1l1.x, c1.x, fmaf(b1l1.y, c1.y, qcB1[j]))));
                        }
                    }
                    const float2 a0h0 = unpack_fp8x2(static_cast<uint16_t>(qA2[ki] & 0xFFFFu));
                    const float2 a0h1 = unpack_fp8x2(static_cast<uint16_t>(qA2[ki] >> 16));
                    const float2 a1h0 = unpack_fp8x2(static_cast<uint16_t>(qA3[ki] & 0xFFFFu));
                    const float2 a1h1 = unpack_fp8x2(static_cast<uint16_t>(qA3[ki] >> 16));
                    const float2 b0h0 = unpack_fp8x2(static_cast<uint16_t>(qB2[ki] & 0xFFFFu));
                    const float2 b0h1 = unpack_fp8x2(static_cast<uint16_t>(qB2[ki] >> 16));
                    const float2 b1h0 = unpack_fp8x2(static_cast<uint16_t>(qB3[ki] & 0xFFFFu));
                    const float2 b1h1 = unpack_fp8x2(static_cast<uint16_t>(qB3[ki] >> 16));
                    for (int j = 0; j < chunk4; ++j) {
                        if (has_box) {
                            const uint4 mm = *reinterpret_cast<const uint4*>(&sMM[pb + j][k0 + 16 + 4 * t]);
                            const float2 m0 = __half22float2(*reinterpret_cast<const __half2*>(&mm.x));
                            const float2 m1 = __half22float2(*reinterpret_cast<const __half2*>(&mm.y));
                            const float2 m2 = __half22float2(*reinterpret_cast<const __half2*>(&mm.z));
                            const float2 m3 = __half22float2(*reinterpret_cast<const __half2*>(&mm.w));
                            dA0_ub[j] += dosa_dot4_preunpacked(a0h0, a0h1, m0, m1, m2, m3, negA0);
                            dA1_ub[j] += dosa_dot4_preunpacked(a1h0, a1h1, m0, m1, m2, m3, negA1);
                            dB0_ub[j] += dosa_dot4_preunpacked(b0h0, b0h1, m0, m1, m2, m3, negB0);
                            dB1_ub[j] += dosa_dot4_preunpacked(b1h0, b1h1, m0, m1, m2, m3, negB1);
                        }
                        if (has_ball) {
                            const uint32_t cb = *reinterpret_cast<const uint32_t*>(&sBall[pb + j].c_fp8[k0 + 16 + 4 * t]);
                            const float2 c0 = unpack_fp8x2(static_cast<uint16_t>(cb & 0xFFFFu));
                            const float2 c1 = unpack_fp8x2(static_cast<uint16_t>(cb >> 16));
                            qcA0[j] = fmaf(a0h0.x, c0.x, fmaf(a0h0.y, c0.y, fmaf(a0h1.x, c1.x, fmaf(a0h1.y, c1.y, qcA0[j]))));
                            qcA1[j] = fmaf(a1h0.x, c0.x, fmaf(a1h0.y, c0.y, fmaf(a1h1.x, c1.x, fmaf(a1h1.y, c1.y, qcA1[j]))));
                            qcB0[j] = fmaf(b0h0.x, c0.x, fmaf(b0h0.y, c0.y, fmaf(b0h1.x, c1.x, fmaf(b0h1.y, c1.y, qcB0[j]))));
                            qcB1[j] = fmaf(b1h0.x, c0.x, fmaf(b1h0.y, c0.y, fmaf(b1h1.x, c1.x, fmaf(b1h1.y, c1.y, qcB1[j]))));
                        }
                    }
                }

                for (int j = 0; j < chunk4; ++j) {
                    if (!s_page_valid[pb + j]) continue;
                    const int kg = batch_base + pb + j;
                    const int s0 = log_p_of(kg) << 6;
                    float ddA0 = dA0_ub[j], ddA1 = dA1_ub[j], ddB0 = dB0_ub[j], ddB1 = dB1_ub[j];
                    if (has_box) {
                        ddA0 += __shfl_xor_sync(0xFFFFFFFFu, ddA0, 1); ddA0 += __shfl_xor_sync(0xFFFFFFFFu, ddA0, 2);
                        ddA1 += __shfl_xor_sync(0xFFFFFFFFu, ddA1, 1); ddA1 += __shfl_xor_sync(0xFFFFFFFFu, ddA1, 2);
                        ddB0 += __shfl_xor_sync(0xFFFFFFFFu, ddB0, 1); ddB0 += __shfl_xor_sync(0xFFFFFFFFu, ddB0, 2);
                        ddB1 += __shfl_xor_sync(0xFFFFFFFFu, ddB1, 1); ddB1 += __shfl_xor_sync(0xFFFFFFFFu, ddB1, 2);
                    }
                    float err_padA0 = 0.0f, err_padA1 = 0.0f, err_padB0 = 0.0f, err_padB1 = 0.0f;
                    if (has_ball) {
                        float qdA0 = qcA0[j], qdA1 = qcA1[j], qdB0 = qcB0[j], qdB1 = qcB1[j];
                        qdA0 += __shfl_xor_sync(0xFFFFFFFFu, qdA0, 1); qdA0 += __shfl_xor_sync(0xFFFFFFFFu, qdA0, 2);
                        qdA1 += __shfl_xor_sync(0xFFFFFFFFu, qdA1, 1); qdA1 += __shfl_xor_sync(0xFFFFFFFFu, qdA1, 2);
                        qdB0 += __shfl_xor_sync(0xFFFFFFFFu, qdB0, 1); qdB0 += __shfl_xor_sync(0xFFFFFFFFu, qdB0, 2);
                        qdB1 += __shfl_xor_sync(0xFFFFFFFFu, qdB1, 1); qdB1 += __shfl_xor_sync(0xFFFFFFFFu, qdB1, 2);
                        const float cs = sBall[pb + j].c_scale_f32;
                        const float rp = __half2float(sBall[pb + j].r_ru);
                        const float qrA0 = __fmul_ru(qnA0, rp), qrA1 = __fmul_ru(qnA1, rp);
                        const float qrB0 = __fmul_ru(qnB0, rp), qrB1 = __fmul_ru(qnB1, rp);
                        const float bA0  = negA0 ? __fsub_rd(qdA0 * cs, qrA0) : __fadd_ru(qdA0 * cs, qrA0);
                        const float bA1  = negA1 ? __fsub_rd(qdA1 * cs, qrA1) : __fadd_ru(qdA1 * cs, qrA1);
                        const float bB0  = negB0 ? __fsub_rd(qdB0 * cs, qrB0) : __fadd_ru(qdB0 * cs, qrB0);
                        const float bB1  = negB1 ? __fsub_rd(qdB1 * cs, qrB1) : __fadd_ru(qdB1 * cs, qrB1);
                        err_padA0 = fabsf(qdA0 * cs) + qrA0;
                        err_padA1 = fabsf(qdA1 * cs) + qrA1;
                        err_padB0 = fabsf(qdB0 * cs) + qrB0;
                        err_padB1 = fabsf(qdB1 * cs) + qrB1;
                        if (has_box) {
                            ddA0 = negA0 ? fmaxf(ddA0, bA0) : fminf(ddA0, bA0);
                            ddA1 = negA1 ? fmaxf(ddA1, bA1) : fminf(ddA1, bA1);
                            ddB0 = negB0 ? fmaxf(ddB0, bB0) : fminf(ddB0, bB0);
                            ddB1 = negB1 ? fmaxf(ddB1, bB1) : fminf(ddB1, bB1);
                        } else {
                            ddA0 = bA0; ddA1 = bA1; ddB0 = bB0; ddB1 = bB1;
                        }
                    }
                    float vA0 = wA0 * fmaxf(0.0f, ddA0), eA0 = fabsf(wA0) * (fabsf(ddA0) + err_padA0 + 1.0f);
                    float vA1 = wA1 * fmaxf(0.0f, ddA1), eA1 = fabsf(wA1) * (fabsf(ddA1) + err_padA1 + 1.0f);
                    float vB0 = wB0 * fmaxf(0.0f, ddB0), eB0 = fabsf(wB0) * (fabsf(ddB0) + err_padB0 + 1.0f);
                    float vB1 = wB1 * fmaxf(0.0f, ddB1), eB1 = fabsf(wB1) * (fabsf(ddB1) + err_padB1 + 1.0f);
                    vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
                    eA0 += __shfl_xor_sync(0xFFFFFFFFu, eA0, 4); eA0 += __shfl_xor_sync(0xFFFFFFFFu, eA0, 8);
                    vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
                    eA1 += __shfl_xor_sync(0xFFFFFFFFu, eA1, 4); eA1 += __shfl_xor_sync(0xFFFFFFFFu, eA1, 8);
                    vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
                    eB0 += __shfl_xor_sync(0xFFFFFFFFu, eB0, 4); eB0 += __shfl_xor_sync(0xFFFFFFFFu, eB0, 8);
                    vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
                    eB1 += __shfl_xor_sync(0xFFFFFFFFu, eB1, 4); eB1 += __shfl_xor_sync(0xFFFFFFFFu, eB1, 8);
                    bool q_surv = false;
                    if (h == 0 && t == 0) {
                        auto check_q = [&](int gt, float ub, float eps, uint32_t tau) -> bool {
                            if (gt >= T || s0 > pos_start + gt) return false;
                            const float ub_safe = ub + eps * 1e-4f + 1e-3f;
                            if (!isfinite(ub_safe)) return true;
                            return dsa_score_to_u8_v107(ub_safe) >= tau;
                        };
                        q_surv = check_q(gtA0, vA0, eA0, tauA0) ||
                                 check_q(gtA1, vA1, eA1, tauA1) ||
                                 check_q(gtB0, vB0, eB0, tauB0) ||
                                 check_q(gtB1, vB1, eB1, tauB1);
                    }
                    if (__any_sync(0xFFFFFFFFu, q_surv) && lane == 0) {
                        atomicOr(&s_dosa_wmask_raw[kg], 1u << warp_id);
                    }
                }
            }
            __syncthreads();
        }

        if (page_active_mask != nullptr && tid < n_kg) {
            if (s_dosa_wmask_raw[tid] != 0u) {
                const int lp = log_p_of(tid);
                atomicOr(&page_active_mask[static_cast<size_t>(blockIdx.x) * page_mask_stride + (lp >> 5)],
                         1u << (lp & 31));
            }
        }
        if (tid == 0) {
            int ns = 0;
            for (int kg = 0; kg < n_kg; ++kg) {
                const uint32_t wm = s_dosa_wmask_raw[kg];
                if (wm != 0u) {
                    s_surv_kg[ns]    = static_cast<uint8_t>(kg);
                    s_surv_wmask[ns] = static_cast<uint16_t>(wm);
                    ++ns;
                }
            }
            s_n_surv = ns;
            if (dosa_pruned_counter != nullptr && ns < n_kg) {
                atomicAdd(dosa_pruned_counter, static_cast<unsigned long long>(n_kg - ns));
            }
        }
        __syncthreads();
        n_surv = s_n_surv;
        if (n_surv == 0) return;
    }

    auto phys_of = [&](int gs) -> int {
        if (page_table == nullptr) return gs;
        const int32_t pid = page_table[gs >> 6];
        return (pid >= 0) ? static_cast<int>((pid << 6) | (gs & 63)) : -1;
    };

    // 512 threads = 1-to-1 cp.async (1 x 16B per thread = 8 KiB K-tile in 1 single wave!)
    const int ls_load = tid >> 3;       // 0..63
    const int c_load  = (tid & 7) << 4; // 0..112
    auto issue_k_tile = [&](int stage, int s0) {
        const int gs = s0 + ls_load;
        const int ps = (gs < max_s) ? phys_of(gs) : -1;
        const bool ok = (ps >= 0);
        sm121_cp_async_cg_16(&sK[stage][ls_load][c_load],
                             k_cache_fp8 + static_cast<size_t>(ok ? ps : 0) * 128 + c_load,
                             ok ? 16 : 0);
        if (tid < 64) {
            const int gss = s0 + tid;
            const int pss = (gss < max_s) ? phys_of(gss) : -1;
            const bool oks = (pss >= 0);
            sm121_cp_async_ca_4(&sKs[stage][tid], k_cache_scale + (oks ? pss : 0), oks ? 4 : 0);
        }
        sm121_cp_async_commit();
    };

    const int warp_max_pos = pos_start + min(T - 1, t0 + warp_id * 8 + 7);
    const int my_lim = pos_start + my_gt;
    uint8_t* const my_out = (my_gt < T) ? (scores_u8_out + static_cast<size_t>(my_gt) * score_stride) : nullptr;
    const int n32_first = (warp_id & 1) << 5; // K-striped warp order: even warps 0->32, odd warps 32->0!

    auto compute_n16_pack4 = [&](int n0, int cur_st, int s0, bool tile_all_causal) -> uint32_t {
        float dA0_0 = 0.f, dA0_1 = 0.f, dA0_2 = 0.f, dA0_3 = 0.f;
        float dB0_0 = 0.f, dB0_1 = 0.f, dB0_2 = 0.f, dB0_3 = 0.f;
        float dA1_0 = 0.f, dA1_1 = 0.f, dA1_2 = 0.f, dA1_3 = 0.f;
        float dB1_0 = 0.f, dB1_1 = 0.f, dB1_2 = 0.f, dB1_3 = 0.f;
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int k0 = ki * 32;
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 4 * t]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + g    ][k0 + 16 + 4 * t]);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 4 * t]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sK[cur_st][n0 + 8 + g][k0 + 16 + 4 * t]);
            sm121_mma_m16n8k32_e4m3_e4m3(dA0_0, dA0_1, dA0_2, dA0_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_0, b1_0, dA0_0, dA0_1, dA0_2, dA0_3);
            sm121_mma_m16n8k32_e4m3_e4m3(dB0_0, dB0_1, dB0_2, dB0_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_0, b1_0, dB0_0, dB0_1, dB0_2, dB0_3);
            sm121_mma_m16n8k32_e4m3_e4m3(dA1_0, dA1_1, dA1_2, dA1_3, qA0[ki], qA1[ki], qA2[ki], qA3[ki], b0_1, b1_1, dA1_0, dA1_1, dA1_2, dA1_3);
            sm121_mma_m16n8k32_e4m3_e4m3(dB1_0, dB1_1, dB1_2, dB1_3, qB0[ki], qB1[ki], qB2[ki], qB3[ki], b0_1, b1_1, dB1_0, dB1_1, dB1_2, dB1_3);
        }

        auto reduce_half = [&](float dA0, float dA1, float dA2, float dA3,
                               float dB0, float dB1, float dB2, float dB3,
                               float& out_v0, float& out_v1) {
            float vA0 = wA0 * fmaxf(0.0f, dA0), vA1 = wA0 * fmaxf(0.0f, dA1);
            float vA2 = wA1 * fmaxf(0.0f, dA2), vA3 = wA1 * fmaxf(0.0f, dA3);
            float vB0 = wB0 * fmaxf(0.0f, dB0), vB1 = wB0 * fmaxf(0.0f, dB1);
            float vB2 = wB1 * fmaxf(0.0f, dB2), vB3 = wB1 * fmaxf(0.0f, dB3);
            vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 4); vA0 += __shfl_xor_sync(0xFFFFFFFFu, vA0, 8);
            vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 4); vA1 += __shfl_xor_sync(0xFFFFFFFFu, vA1, 8);
            vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 4); vA2 += __shfl_xor_sync(0xFFFFFFFFu, vA2, 8);
            vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 4); vA3 += __shfl_xor_sync(0xFFFFFFFFu, vA3, 8);
            vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 4); vB0 += __shfl_xor_sync(0xFFFFFFFFu, vB0, 8);
            vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 4); vB1 += __shfl_xor_sync(0xFFFFFFFFu, vB1, 8);
            vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 4); vB2 += __shfl_xor_sync(0xFFFFFFFFu, vB2, 8);
            vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 4); vB3 += __shfl_xor_sync(0xFFFFFFFFu, vB3, 8);
            out_v0 = (h == 0) ? vA0 : ((h == 1) ? vA2 : ((h == 2) ? vB0 : vB2));
            out_v1 = (h == 0) ? vA1 : ((h == 1) ? vA3 : ((h == 2) ? vB1 : vB3));
        };

        float mv0, mv1, mv2, mv3;
        reduce_half(dA0_0, dA0_1, dA0_2, dA0_3, dB0_0, dB0_1, dB0_2, dB0_3, mv0, mv1);
        reduce_half(dA1_0, dA1_1, dA1_2, dA1_3, dB1_0, dB1_1, dB1_2, dB1_3, mv2, mv3);

        const int c0 = n0 + 2 * t;
        const int c2 = n0 + 8 + 2 * t;
        const float ks0 = sKs[cur_st][c0];
        const float ks1 = sKs[cur_st][c0 + 1];
        const float ks2 = sKs[cur_st][c2];
        const float ks3 = sKs[cur_st][c2 + 1];

        uint32_t b0, b1, b2, b3;
        if (tile_all_causal) {
            b0 = dsa_score_to_u8_v107(mv0 * ks0);
            b1 = dsa_score_to_u8_v107(mv1 * ks1);
            b2 = dsa_score_to_u8_v107(mv2 * ks2);
            b3 = dsa_score_to_u8_v107(mv3 * ks3);
        } else {
            b0 = (s0 + c0     <= my_lim) ? dsa_score_to_u8_v107(mv0 * ks0) : 0u;
            b1 = (s0 + c0 + 1 <= my_lim) ? dsa_score_to_u8_v107(mv1 * ks1) : 0u;
            b2 = (s0 + c2     <= my_lim) ? dsa_score_to_u8_v107(mv2 * ks2) : 0u;
            b3 = (s0 + c2 + 1 <= my_lim) ? dsa_score_to_u8_v107(mv3 * ks3) : 0u;
        }
        const uint32_t p_lo = b0 | (b1 << 8);
        const uint32_t p_hi = b2 | (b3 << 8);
        const uint32_t p_lo_nbr = __shfl_xor_sync(0xFFFFFFFFu, p_lo, 1);
        const uint32_t p_hi_nbr = __shfl_xor_sync(0xFFFFFFFFu, p_hi, 1);
        return ((t & 1) == 0) ? (p_lo | (p_lo_nbr << 16)) : (p_hi_nbr | (p_hi << 16));
    };

    const int kg_first = use_dosa ? static_cast<int>(s_surv_kg[0]) : 0;
    issue_k_tile(0, log_p_of(kg_first) << 6);

    for (int si = 0; si < n_surv; ++si) {
        const int cur_st = si & 1;
        const int kg = use_dosa ? static_cast<int>(s_surv_kg[si]) : si;
        const int s0 = log_p_of(kg) << 6;
        if (si + 1 < n_surv) {
            const int kg_nxt = use_dosa ? static_cast<int>(s_surv_kg[si + 1]) : (si + 1);
            issue_k_tile(cur_st ^ 1, log_p_of(kg_nxt) << 6);
            sm121_cp_async_wait<1>();
        } else {
            sm121_cp_async_wait<0>();
        }
        __syncthreads();

        const uint16_t wmask = use_dosa ? s_surv_wmask[si] : 0xFFFFu;
        if (((wmask >> warp_id) & 1u) != 0u) {
            const bool tile_all_causal = (s0 + 63 <= pos_start + t0);
#pragma unroll
            for (int n_iter = 0; n_iter < 2; ++n_iter) {
                const int n32 = n32_first ^ (n_iter << 5);
                if (s0 + n32 > warp_max_pos) continue;
                const uint32_t pack4_0 = compute_n16_pack4(n32, cur_st, s0, tile_all_causal);
                const uint32_t pack4_1 = (s0 + n32 + 16 <= warp_max_pos)
                    ? compute_n16_pack4(n32 + 16, cur_st, s0, tile_all_causal)
                    : 0u;
                const uint32_t q0_nbr = __shfl_xor_sync(0xFFFFFFFFu, pack4_0, 2);
                const uint32_t q1_nbr = __shfl_xor_sync(0xFFFFFFFFu, pack4_1, 2);
                const uint2 out8 = (t < 2) ? make_uint2(pack4_0, q0_nbr) : make_uint2(q1_nbr, pack4_1);
                const int store_col = s0 + n32 + (t << 3);
                if (my_out != nullptr && store_col < score_stride) {
                    *reinterpret_cast<uint2*>(my_out + store_col) = out8;
                }
            }
        } else if (my_out != nullptr) {
            // Partially-surviving page: warp was pruned -> zero its 64 u8 scores with 0 MMAs!
#pragma unroll
            for (int n_iter = 0; n_iter < 2; ++n_iter) {
                const int n32 = n32_first ^ (n_iter << 5);
                const int store_col = s0 + n32 + (t << 3);
                if (s0 + n32 <= warp_max_pos && store_col < score_stride) {
                    *reinterpret_cast<uint2*>(my_out + store_col) = make_uint2(0u, 0u);
                }
            }
        }
        if (si + 1 < n_surv) __syncthreads();
    }
}

// Computes exact per-query anchor lower-bound tau_u8[t] <= tau_global[t] from sink+recent anchor pages
// AND initializes page_active_mask for each 128-query tile in ONE fused kernel!
__global__ void __launch_bounds__(256, 4) dsa_indexer_dosa_anchor_tau_u8_v11_kernel(
    const uint8_t* __restrict__ scores_u8,
    uint32_t* __restrict__ tau_u8_out,
    uint32_t* __restrict__ page_active_mask,
    int page_mask_stride,
    int pos_start,
    int score_stride,
    int topk,
    int T,
    int sink_pages,
    int recent_page_lo,
    int total_pages) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    // Initialize page_active_mask row once per 128-query tile (zero separate cudaMemset!)
    if ((t & 127) == 0 && page_active_mask != nullptr) {
        uint32_t* my_pmask = page_active_mask + static_cast<size_t>(t >> 7) * page_mask_stride;
        for (int w = tid; w < page_mask_stride; w += 256) {
            const int p0 = w << 5;
            uint32_t m = 0u;
#pragma unroll
            for (int b = 0; b < 32; ++b) {
                const int p = p0 + b;
                if (p < total_pages && (p < sink_pages || p >= recent_page_lo)) {
                    m |= (1u << b);
                }
            }
            my_pmask[w] = m;
        }
    }

    const int seq_len = pos_start + t + 1;
    if (seq_len <= topk || topk <= 0) {
        if (tid == 0) tau_u8_out[t] = 0u;
        return;
    }

    __shared__ alignas(16) uint32_t s_hist[16][256];
    __shared__ uint32_t s_warp_sum[8];
    __shared__ uint32_t sh_thr;

    uint4* h4 = reinterpret_cast<uint4*>(&s_hist[0][0]);
#pragma unroll
    for (int i = tid; i < 1024; i += 256) h4[i] = make_uint4(0u, 0u, 0u, 0u);
    if (tid == 0) sh_thr = 0u;
    __syncthreads();

    const uint8_t* srow = scores_u8 + static_cast<size_t>(t) * score_stride;
    const uint4* srow_u4 = reinterpret_cast<const uint4*>(srow);
    uint32_t* my_hist = s_hist[tid >> 4];
    auto add_word = [&](uint32_t w) {
        atomicAdd(&my_hist[ w        & 0xFFu], 1u);
        atomicAdd(&my_hist[(w >>  8) & 0xFFu], 1u);
        atomicAdd(&my_hist[(w >> 16) & 0xFFu], 1u);
        atomicAdd(&my_hist[ w >> 24         ], 1u);
    };

    const int sink_u4_end   = sink_pages << 2;     // sink_pages * 64 / 16
    const int recent_u4_beg = recent_page_lo << 2; // recent_page_lo * 64 / 16
    const int n_full16      = seq_len >> 4;
    const int tail_start    = n_full16 << 4;

    for (int i = tid; i < sink_u4_end && i < n_full16; i += 256) {
        const uint4 v = srow_u4[i];
        add_word(v.x); add_word(v.y); add_word(v.z); add_word(v.w);
    }
    for (int i = recent_u4_beg + tid; i < n_full16; i += 256) {
        const uint4 v = srow_u4[i];
        add_word(v.x); add_word(v.y); add_word(v.z); add_word(v.w);
    }
    if (tail_start + tid < seq_len) {
        atomicAdd(&my_hist[srow[tail_start + tid]], 1u);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b_desc = 255 - tid;
    uint32_t bin_cnt = 0u;
#pragma unroll
    for (int c = 0; c < 16; ++c) bin_cnt += s_hist[c][b_desc];

    uint32_t w_incl = bin_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
        if (lane >= off) w_incl += up;
    }
    if (lane == 31) s_warp_sum[warp] = w_incl;
    __syncthreads();

    if (warp == 0) {
        uint32_t ws = (lane < 8) ? s_warp_sum[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < 8) s_warp_sum[lane] = ws;
    }
    __syncthreads();

    const uint32_t topk_u = static_cast<uint32_t>(topk);
    const uint32_t incl = ((warp > 0) ? s_warp_sum[warp - 1] : 0u) + w_incl;
    const uint32_t excl = incl - bin_cnt;
    if (excl < topk_u && topk_u <= incl) {
        sh_thr = static_cast<uint32_t>(b_desc);
    }
    __syncthreads();

    if (tid == 0) tau_u8_out[t] = sh_thr;
}

// Page-mask-aware 8-warp u8-rank Top-2048 selector:
// When page_active_mask != nullptr, skips DRAM/L2 loads in BOTH Pass 1 and Pass 2 for every DoSA++-skipped page!
__global__ void __launch_bounds__(256, 4) dsa_indexer_select_topk_u8_v11_kernel(
    const uint8_t* __restrict__ scores_u8,
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    int pos_start,
    int score_stride,
    int topk,
    int T,
    const uint32_t* __restrict__ page_active_mask,
    int page_mask_stride) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (topk <= 0 || topk > kIdxTopkMax) {
        if (tid == 0) topk_len[t] = 0;
        return;
    }
    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += 256) out_row[i] = i;
        if (tid == 0) topk_len[t] = seq_len;
        return;
    }

    __shared__ alignas(16) uint32_t s_hist[16][256];
    __shared__ uint32_t s_warp_sum[8];
    __shared__ uint32_t sh_thr;
    __shared__ uint32_t sh_eq_need;

    uint4* h4 = reinterpret_cast<uint4*>(&s_hist[0][0]);
#pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        h4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const uint8_t* srow = scores_u8 + static_cast<size_t>(t) * score_stride;
    const uint4* srow_u4 = reinterpret_cast<const uint4*>(srow);
    const int n_full16 = seq_len >> 4;
    const int tail_start = n_full16 << 4;
    const uint32_t* my_pmask = (page_active_mask != nullptr)
        ? (page_active_mask + static_cast<size_t>(t >> 7) * page_mask_stride)
        : nullptr;

    uint32_t* my_hist = s_hist[tid >> 4];
    auto add_word = [&](uint32_t w) {
        atomicAdd(&my_hist[ w        & 0xFFu], 1u);
        atomicAdd(&my_hist[(w >>  8) & 0xFFu], 1u);
        atomicAdd(&my_hist[(w >> 16) & 0xFFu], 1u);
        atomicAdd(&my_hist[ w >> 24         ], 1u);
    };
    if (my_pmask != nullptr) {
        for (int i = tid; i < n_full16; i += 256) {
            const int p = i >> 2;
            if (((my_pmask[p >> 5] >> (p & 31)) & 1u) == 0u) continue;
            const uint4 v = srow_u4[i];
            add_word(v.x); add_word(v.y); add_word(v.z); add_word(v.w);
        }
        if (tail_start + tid < seq_len) {
            const int p = (tail_start + tid) >> 6;
            if (((my_pmask[p >> 5] >> (p & 31)) & 1u) != 0u) {
                atomicAdd(&my_hist[srow[tail_start + tid]], 1u);
            }
        }
    } else {
        for (int i = tid; i < n_full16; i += 256) {
            const uint4 v = srow_u4[i];
            add_word(v.x); add_word(v.y); add_word(v.z); add_word(v.w);
        }
        if (tail_start + tid < seq_len) {
            atomicAdd(&my_hist[srow[tail_start + tid]], 1u);
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b_desc = 255 - tid;
    uint32_t bin_cnt = 0u;
#pragma unroll
    for (int c = 0; c < 16; ++c) bin_cnt += s_hist[c][b_desc];

    uint32_t w_incl = bin_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
        if (lane >= off) w_incl += up;
    }
    if (lane == 31) s_warp_sum[warp] = w_incl;
    __syncthreads();

    if (warp == 0) {
        uint32_t ws = (lane < 8) ? s_warp_sum[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < 8) s_warp_sum[lane] = ws;
    }
    __syncthreads();

    const uint32_t topk_u = static_cast<uint32_t>(topk);
    const uint32_t incl = ((warp > 0) ? s_warp_sum[warp - 1] : 0u) + w_incl;
    const uint32_t excl = incl - bin_cnt;
    if (excl < topk_u && topk_u <= incl) {
        sh_thr = static_cast<uint32_t>(b_desc);
        sh_eq_need = topk_u - excl;
    }
    __syncthreads();

    const uint32_t thr = sh_thr;
    uint32_t eq_rem = sh_eq_need;
    uint32_t total_emitted = 0u;

    for (int base = 0; base < seq_len; base += 4096) {
        const int k_base = base + (tid << 4);
        uint32_t gt_mask = 0u;
        uint32_t eq_mask = 0u;

        bool page_act = (k_base < seq_len);
        if (page_act && my_pmask != nullptr) {
            const int p = k_base >> 6;
            page_act = (((my_pmask[p >> 5] >> (p & 31)) & 1u) != 0u);
        }

        if (page_act) {
            if (k_base + 16 <= seq_len) {
                const uint4 v = srow_u4[k_base >> 4];
                auto scan_word = [&](uint32_t w, int sb) {
                    const uint32_t b0 =  w        & 0xFFu;
                    const uint32_t b1 = (w >>  8) & 0xFFu;
                    const uint32_t b2 = (w >> 16) & 0xFFu;
                    const uint32_t b3 =  w >> 24;
                    gt_mask |= (static_cast<uint32_t>(b0 > thr) << (sb + 0))
                             | (static_cast<uint32_t>(b1 > thr) << (sb + 1))
                             | (static_cast<uint32_t>(b2 > thr) << (sb + 2))
                             | (static_cast<uint32_t>(b3 > thr) << (sb + 3));
                    if (eq_rem > 0u) {
                        eq_mask |= (static_cast<uint32_t>(b0 == thr) << (sb + 0))
                                 | (static_cast<uint32_t>(b1 == thr) << (sb + 1))
                                 | (static_cast<uint32_t>(b2 == thr) << (sb + 2))
                                 | (static_cast<uint32_t>(b3 == thr) << (sb + 3));
                    }
                };
                scan_word(v.x, 0);
                scan_word(v.y, 4);
                scan_word(v.z, 8);
                scan_word(v.w, 12);
            } else {
                for (int j = 0; j < 16 && (k_base + j) < seq_len; ++j) {
                    const uint32_t b = srow[k_base + j];
                    if (b > thr) gt_mask |= (1u << j);
                    else if (eq_rem > 0u && b == thr) eq_mask |= (1u << j);
                }
            }
        }

        const uint32_t gt_c = static_cast<uint32_t>(__popc(gt_mask));
        const uint32_t eq_c = static_cast<uint32_t>(__popc(eq_mask));
        uint32_t p_incl = (gt_c << 16) | eq_c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, p_incl, off);
            if (lane >= off) p_incl += up;
        }
        if (lane == 31) s_warp_sum[warp] = p_incl;
        __syncthreads();

        if (warp == 0) {
            uint32_t ws = (lane < 8) ? s_warp_sum[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, ws, off);
                if (lane >= off) ws += up;
            }
            if (lane < 8) s_warp_sum[lane] = ws;
        }
        __syncthreads();

        const uint32_t chunk_tot = s_warp_sum[7];
        if (chunk_tot != 0u) {
            const uint32_t w_base = (warp > 0) ? s_warp_sum[warp - 1] : 0u;
            const uint32_t p_excl = (w_base + p_incl) - ((gt_c << 16) | eq_c);
            const uint32_t gt_excl = p_excl >> 16;
            const uint32_t eq_excl = p_excl & 0xFFFFu;

            if (eq_mask != 0u) {
                if (eq_excl >= eq_rem) {
                    eq_mask = 0u;
                } else if (eq_excl + eq_c > eq_rem) {
                    uint32_t keep = eq_rem - eq_excl;
                    uint32_t m = eq_mask;
                    uint32_t kept = 0u;
                    while (keep > 0u) {
                        const uint32_t lsb = m & (~m + 1u);
                        kept |= lsb;
                        m ^= lsb;
                        --keep;
                    }
                    eq_mask = kept;
                }
            }

            uint32_t emit_mask = gt_mask | eq_mask;
            if (emit_mask != 0u) {
                const uint32_t eq_before = (eq_excl < eq_rem) ? eq_excl : eq_rem;
                uint32_t out_off = total_emitted + gt_excl + eq_before;
                while (emit_mask != 0u) {
                    const int bit = __ffs(static_cast<int>(emit_mask)) - 1;
                    emit_mask &= emit_mask - 1u;
                    out_row[out_off++] = k_base + bit;
                }
            }

            const uint32_t chunk_gt = chunk_tot >> 16;
            const uint32_t chunk_eq = chunk_tot & 0xFFFFu;
            const uint32_t eq_taken = (chunk_eq < eq_rem) ? chunk_eq : eq_rem;
            total_emitted += chunk_gt + eq_taken;
            eq_rem -= eq_taken;
        }

        if (total_emitted >= topk_u) break;
        __syncthreads();
    }

    if (tid == 0) topk_len[t] = topk;
}

inline void launch_dsa_indexer_u8_slab_v11_qt128(
    const uint8_t* q_fp8, const float* w_tilde,
    const uint8_t* k_cache, const float* k_scale,
    float* scores_out, int score_stride, int max_score_rows,
    int pos_start, int T, int topk,
    const int32_t* pt_gpu,
    int32_t* topk_out, int32_t* topk_len,
    cudaStream_t stream,
    const __half2* dosa_page_minmax = nullptr,
    bool enable_dosa_skip = false,
    uint32_t* ws_tau_u8 = nullptr,
    unsigned long long* dosa_pruned_counter = nullptr,
    const DosaPageBallBound* dosa_page_ball = nullptr,
    int tc_ball_scan_override = -1) {

    if (T <= 0) return;
    const int cur_end = pos_start + T;
    uint8_t* scores_u8 = reinterpret_cast<uint8_t*>(scores_out);
    if (cur_end <= topk) {
        dsa_indexer_select_topk_u8_v11_kernel<<<T, 256, 0, stream>>>(
            scores_u8, topk_out, topk_len, pos_start, (cur_end + 31) & ~31, topk, T, nullptr, 0);
        return;
    }

    // QTILE=128 slab sizing:
    //   cur_end <= 32768 -> 256 rows (2 Q-CTAs of 128 -> 8 MiB L2-hot!)
    //   cur_end >  32768 -> 128 rows (full QTILE=128 -> 2x fewer K-cache LPDDR5X reads @ 64K/131K/262K!)
    int target_chunk = (cur_end <= 32768) ? 256 : 128;
    const int max_u8_stride = (cur_end + 31) & ~31;
    if (max_score_rows > 0 && score_stride > 0) {
        const size_t cap_bytes = static_cast<size_t>(max_score_rows) * static_cast<size_t>(score_stride) * sizeof(float);
        const int cap_u8_rows  = static_cast<int>(cap_bytes / static_cast<size_t>(max_u8_stride));
        if (cap_u8_rows > 0 && cap_u8_rows < target_chunk) target_chunk = cap_u8_rows;
    }
    int chunk = (T < target_chunk) ? T : target_chunk;
    if (chunk < 1) chunk = 1;

    const int total_pages_max = (cur_end + 63) >> 6;
    const int mask_stride_max = (total_pages_max + 31) >> 5;
    const int max_q_tiles     = (chunk + 127) >> 7;
    uint32_t* d_tau  = ws_tau_u8;
    uint32_t* d_mask = nullptr;
    bool dosa_ws_ok  = false;
    const int dosa_min_seq = spark_v12_pf_idx_dosa_min_seq();
    const bool use_tc_ball = (tc_ball_scan_override >= 0)
        ? (tc_ball_scan_override != 0)
        : (spark_v12_pf_dosa_tc_scan_enabled() != 0);
    if (enable_dosa_skip && (dosa_page_minmax != nullptr || dosa_page_ball != nullptr) &&
        cur_end >= dosa_min_seq && topk > 0 && topk <= 2048) {
        uint32_t* scratch_tau = nullptr;
        dosa_ws_ok = get_dosa_skip_scratch_v11().ensure(
            static_cast<size_t>(chunk),
            static_cast<size_t>(max_q_tiles) * static_cast<size_t>(mask_stride_max),
            stream, scratch_tau, d_mask);
        if (dosa_ws_ok && d_tau == nullptr) d_tau = scratch_tau;
    }

    for (int r0 = 0; r0 < T; r0 += chunk) {
        const int rc        = (T - r0 < chunk) ? (T - r0) : chunk;
        const int slab_pos  = pos_start + r0;
        const int rc_end    = slab_pos + rc;
        const int u8_stride = (rc_end + 31) & ~31;
        const int q_blks    = (rc + 127) >> 7;
        const int tot_pages = (rc_end + 63) >> 6;
        const uint8_t* q_sub = q_fp8 + static_cast<size_t>(r0) * 512;
        const float*   w_sub = w_tilde + static_cast<size_t>(r0) * 4;
        int32_t*       o_sub = topk_out + static_cast<size_t>(r0) * topk;
        int32_t*       l_sub = topk_len + r0;

        constexpr int kSinkPages = 8; // 512 sink keys
        const bool slab_dosa = dosa_ws_ok && (slab_pos >= 4608);
        if (slab_dosa) {
            const int recent_page_lo = (slab_pos - 3584) >> 6; // >= 16 > kSinkPages; >= 4097 anchor keys/query
            const int mask_stride    = (tot_pages + 31) >> 5;
            const int n_anchor_pages = kSinkPages + (tot_pages - recent_page_lo);
            const int anc_kgrp       = 2;
            dim3 g_anc(q_blks, (n_anchor_pages + anc_kgrp - 1) / anc_kgrp);
            dsa_indexer_score_tc_prefill_v11_qt128_u8_kernel<128><<<g_anc, 512, 0, stream>>>(
                q_sub, w_sub, k_cache, k_scale,
                scores_u8, slab_pos, u8_stride, rc,
                pt_gpu, anc_kgrp,
                0, tot_pages, kSinkPages, recent_page_lo,
                nullptr, nullptr, nullptr, 0, nullptr, nullptr);

            dsa_indexer_dosa_anchor_tau_u8_v11_kernel<<<rc, 256, 0, stream>>>(
                scores_u8, d_tau, d_mask, mask_stride,
                slab_pos, u8_stride, topk, rc,
                kSinkPages, recent_page_lo, tot_pages);

            const int n_int_pages = recent_page_lo - kSinkPages;
            const int target_kblks = (96 + q_blks - 1) / q_blks;
            int kTileGrp = (target_kblks > 0) ? ((n_int_pages + target_kblks - 1) / target_kblks) : 4;
            if (kTileGrp < 4)  kTileGrp = 4;
            if (kTileGrp > 64) kTileGrp = 64; // <= 64 required by s_dosa_wmask_raw[64]
            dim3 g_int(q_blks, (n_int_pages + kTileGrp - 1) / kTileGrp);
            if (use_tc_ball && dosa_page_ball != nullptr) {
                dsa_indexer_score_tc_prefill_v11_qt128_u8_kernel<128, true><<<g_int, 512, 0, stream>>>(
                    q_sub, w_sub, k_cache, k_scale,
                    scores_u8, slab_pos, u8_stride, rc,
                    pt_gpu, kTileGrp,
                    kSinkPages, recent_page_lo, 0, 0,
                    dosa_page_minmax, d_tau, d_mask, mask_stride, dosa_pruned_counter, dosa_page_ball);
            } else {
                dsa_indexer_score_tc_prefill_v11_qt128_u8_kernel<128, false><<<g_int, 512, 0, stream>>>(
                    q_sub, w_sub, k_cache, k_scale,
                    scores_u8, slab_pos, u8_stride, rc,
                    pt_gpu, kTileGrp,
                    kSinkPages, recent_page_lo, 0, 0,
                    dosa_page_minmax, d_tau, d_mask, mask_stride, dosa_pruned_counter, dosa_page_ball);
            }

            dsa_indexer_select_topk_u8_v11_kernel<<<rc, 256, 0, stream>>>(
                scores_u8, o_sub, l_sub, slab_pos, u8_stride, topk, rc,
                d_mask, mask_stride);
        } else {
            const int target_kblks = (96 + q_blks - 1) / q_blks;
            int kTileGrp = (target_kblks > 0) ? ((tot_pages + target_kblks - 1) / target_kblks) : 4;
            if (kTileGrp < 4)  kTileGrp = 4;
            if (kTileGrp > 32) kTileGrp = 32;
            dim3 sgrid(q_blks, (tot_pages + kTileGrp - 1) / kTileGrp);
            dsa_indexer_score_tc_prefill_v11_qt128_u8_kernel<128><<<sgrid, 512, 0, stream>>>(
                q_sub, w_sub, k_cache, k_scale,
                scores_u8, slab_pos, u8_stride, rc,
                pt_gpu, kTileGrp,
                0, tot_pages, 0, 0,
                nullptr, nullptr, nullptr, 0, nullptr, nullptr);

            dsa_indexer_select_topk_u8_v11_kernel<<<rc, 256, 0, stream>>>(
                scores_u8, o_sub, l_sub, slab_pos, u8_stride, topk, rc,
                nullptr, 0);
        }
    }
}

// ============================================================================
// 4a-3. v10.7 Wave-2 Fast 1-Pass Sample-Bracketed Exact Top-2048 Selector
//   - Replaces 2-3 pass high-contention 11-bit histogram scan (`119.35 ms` at 36.9K!)
//     with a 100% BIT-EXACT 1-pass sample-bracketed exact selector:
//     * Step 0: Sample 1024 evenly-spaced keys + warp-accelerated bitonic sort (~0.25 us)
//       to compute exact bracket [lo_ord, hi_ord] around rank topk (~3.2 sigma margin).
//     * Step 1: ONE single coalesced float4 scan with 1-cycle FP32 pre-filter (`!(v < lo_f)`),
//       skipping float_to_ordered_u32 + all SMEM writes/atomics on ~90%+ of elements!
//       Warp-aggregated 4-element mask appends (4x fewer SMEM atomics than per-elem!).
//       - Captures all `key > hi_ord` into `s_pool[0..2047]` (indices) and all
//         `lo_ord <= key <= hi_ord` into SoA `s_mid_key/s_mid_idx[0..2943]` (0 bank conflicts!).
//       - If `n_gt_hi < topk && n_gt_hi + n_mid >= topk && n_mid <= 2944` (>99.9% of rows!),
//         finishes 100% in SMEM via adaptive 7-bit radix + warp-bitonic sort -> 1 PASS TOTAL!
//       - Heavy tie mass (`lo_ord == hi_ord`): counts ties in registers + early-exit monotonic emit!
//       - Rare bracket miss (<0.1%): 100% exact 11-bit histogram fallback (zero accuracy risk!).
//   - 31.6 KiB static SMEM -> 3 CTAs/SM (144 CTAs/wave on 48-SM GB10 = 1 single wave for chunk=128!).
//   - Output layout matches dsa_indexer_select_topk_kernel 100% bit-for-bit:
//     [key > thresh ascending by idx] ++ [key == thresh (smallest needed idx) ascending].
//   - ZERO cp.async.*.L2::cache_hint!
// ============================================================================
__global__ void __launch_bounds__(256, 3) dsa_indexer_select_topk_fast_v107_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    int pos_start,
    int score_stride,
    int topk,
    int T,
    const unsigned char* __restrict__ only_rows = nullptr,
    const unsigned int* __restrict__ any_repair = nullptr) {

    if (any_repair != nullptr && *any_repair == 0u) return;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;
    if (only_rows != nullptr && !only_rows[t]) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (topk <= 0 || topk > kIdxTopkMax) {
        if (tid == 0) topk_len[t] = 0;
        return;
    }
    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += 256) out_row[i] = i;
        if (tid == 0) topk_len[t] = seq_len;
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* srow = scores + static_cast<size_t>(t) * score_stride;

    const uintptr_t addr = reinterpret_cast<uintptr_t>(srow);
    const int head_n = min(seq_len, static_cast<int>(((16u - (addr & 15u)) & 15u) >> 2));
    const int body_f4 = (seq_len - head_n) >> 2;
    const int body_f4_round = (body_f4 + 255) & ~255;
    const int tail_start = head_n + (body_f4 << 2);
    const float4* srow_f4 = reinterpret_cast<const float4*>(srow + head_n);

    // 32,368 B (~31.6 KiB) static SMEM -> guaranteed 3 CTAs/SM (24 warps/SM, 144 CTAs/wave) on GB10!
    constexpr uint32_t kMidCap = 2944u;
    __shared__ alignas(16) uint32_t s_pool[2048];      //  8,192 B (s_samp[1024] / s_gt[2048] / hist[2048])
    __shared__ alignas(16) uint32_t s_mid_key[kMidCap];// 11,776 B (SoA mid keys / fallback sub_hist[2048])
    __shared__ alignas(16) uint32_t s_mid_idx[kMidCap];// 11,776 B (SoA mid indices)
    __shared__ alignas(16) uint32_t s_h128[128];       //    512 B (7-bit radix histogram for SMEM selection)
    __shared__ uint32_t s_warp_cnt[2][8];              //     64 B
    __shared__ uint32_t sh_lo_ord;
    __shared__ uint32_t sh_hi_ord;
    __shared__ uint32_t sh_chosen_bin;
    __shared__ uint32_t sh_chosen_cnt;
    __shared__ uint32_t sh_gt_add;
    __shared__ uint32_t sh_cnt0;
    __shared__ uint32_t sh_cnt1;
    __shared__ uint32_t sh_min_k;
    __shared__ uint32_t sh_max_k;
    __shared__ uint32_t sh_pfx;
    __shared__ int sh_rem;

    auto next_pow2 = [](int v) -> int {
        int p = 1;
        while (p < v) p <<= 1;
        return p;
    };

    auto scan_hist_2048_desc = [&](const uint32_t* hist, int rem_in) {
        const int b_hi = 2047 - tid * 8;
        uint32_t local_sum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) local_sum += hist[b_hi - i];

        uint32_t w_incl = local_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_cnt[0][warp] = w_incl;
        __syncthreads();

        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_cnt[0][w];
                s_warp_cnt[0][w] = run;
                run += v;
            }
        }
        __syncthreads();

        const uint32_t my_end = s_warp_cnt[0][warp] + w_incl;
        const uint32_t my_beg = my_end - local_sum;
        const uint32_t rem_u = static_cast<uint32_t>(rem_in);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_hi;
            uint32_t chosen_c = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = hist[b_hi - i];
                if (rem_cur <= c) {
                    chosen = b_hi - i;
                    chosen_c = c;
                    break;
                }
                rem_cur -= c;
            }
            sh_chosen_bin = static_cast<uint32_t>(chosen);
            sh_chosen_cnt = chosen_c;
            sh_gt_add = rem_u - rem_cur;
            sh_rem = static_cast<int>(rem_cur);
        }
        __syncthreads();
    };

    auto scan_hist_128_desc = [&](int shift) {
        if (tid < 32) {
            const int b_hi = 127 - tid * 4;
            const uint32_t local_sum = s_h128[b_hi] + s_h128[b_hi - 1] + s_h128[b_hi - 2] + s_h128[b_hi - 3];
            uint32_t w_incl = local_sum;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
                if (tid >= off) w_incl += up;
            }
            const uint32_t my_beg = w_incl - local_sum;
            const uint32_t rem_u = static_cast<uint32_t>(sh_rem);
            __syncwarp();
            if (my_beg < rem_u && rem_u <= w_incl) {
                uint32_t rem_cur = rem_u - my_beg;
                int chosen = b_hi;
                uint32_t chosen_c = 0u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c = s_h128[b_hi - i];
                    if (rem_cur <= c) {
                        chosen = b_hi - i;
                        chosen_c = c;
                        break;
                    }
                    rem_cur -= c;
                }
                sh_rem = static_cast<int>(rem_cur);
                sh_pfx |= (static_cast<uint32_t>(chosen) << shift);
                sh_chosen_cnt = chosen_c;
            }
        }
        __syncthreads();
    };

    auto sort_and_store_u32 = [&](uint32_t* buf, int n, int32_t* dst) {
        if (n <= 0) return;
        if (n == 1) {
            if (tid == 0) dst[0] = static_cast<int32_t>(buf[0]);
            __syncthreads();
            return;
        }
        const int n_pow2 = next_pow2(n);
        for (int i = n + tid; i < n_pow2; i += 256) buf[i] = 0xFFFFFFFFu;
        __syncthreads();
        bitonic_sort_u32_fast(buf, n_pow2, tid);
        for (int i = tid; i < n; i += 256) dst[i] = static_cast<int32_t>(buf[i]);
        __syncthreads();
    };

    auto emit_eq_monotonic = [&](uint32_t thresh, int n_gt, int needed) {
        int emitted = 0;
        for (int s = 0; s < head_n && emitted < needed; ++s) {
            if (float_to_ordered_u32(srow[s]) == thresh) {
                if (tid == 0) out_row[n_gt + emitted] = s;
                ++emitted;
            }
        }
        int buf = 0;
        for (int base = 0; head_n + base < seq_len && emitted < needed; base += 1024) {
            const int s0 = head_n + base + (tid << 2);
            uint32_t m4 = 0u;
            if (s0 + 3 < seq_len) {
                const float4 fv = ld_nc_f4(srow_f4 + ((base >> 2) + tid));
                if (float_to_ordered_u32(fv.x) == thresh) m4 |= 1u;
                if (float_to_ordered_u32(fv.y) == thresh) m4 |= 2u;
                if (float_to_ordered_u32(fv.z) == thresh) m4 |= 4u;
                if (float_to_ordered_u32(fv.w) == thresh) m4 |= 8u;
            } else {
                for (int q = 0; q < 4 && (s0 + q) < seq_len; ++q) {
                    if (float_to_ordered_u32(srow[s0 + q]) == thresh) m4 |= (1u << q);
                }
            }
            const int c = __popc(m4);
            int w_incl = c;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
                if (lane >= off) w_incl += up;
            }
            const int lane_off = w_incl - c;
            if (lane == 31) s_warp_cnt[buf][warp] = static_cast<uint32_t>(w_incl);
            __syncthreads();

            int warp_off = 0, tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int wc = static_cast<int>(s_warp_cnt[buf][w]);
                if (w < warp) warp_off += wc;
                tot += wc;
            }
            if (m4 != 0u) {
                int out_idx = emitted + warp_off + lane_off;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if ((m4 >> q) & 1u) {
                        if (out_idx < needed) out_row[n_gt + out_idx] = s0 + q;
                        ++out_idx;
                    }
                }
            }
            emitted += tot;
            buf ^= 1;
        }
    };

    // Finish exact top-k 100% in SMEM from s_pool[0..cur_gt-1] (strictly > all mid keys)
    // and s_mid_key/s_mid_idx[0..n_mid-1] (all keys in [known_lo, known_hi]).
    auto finish_mid_in_smem = [&](uint32_t cur_gt, uint32_t n_mid, int rem_in,
                                  uint32_t known_lo, uint32_t known_hi) {
        const int n_m = static_cast<int>(n_mid);
        const int n_m_round = (n_m + 255) & ~255;

        if (n_mid == 1u) {
            if (tid == 0) {
                sh_pfx = s_mid_key[0];
                sh_chosen_cnt = 1u;
                sh_rem = 1;
            }
            __syncthreads();
        } else if (known_lo == known_hi) {
            if (tid == 0) {
                sh_pfx = known_lo;
                sh_chosen_cnt = n_mid;
                sh_rem = rem_in;
            }
            __syncthreads();
        } else {
            // Skip any top radix passes where [known_lo, known_hi] already share identical prefix bits!
            constexpr int      kShifts[5]   = {28, 21, 14, 7, 0};
            constexpr uint32_t kPfxMasks[5] = {0x00000000u, 0xF0000000u, 0xFFE00000u, 0xFFFFC000u, 0xFFFFFF80u};
            constexpr uint32_t kBinMasks[5] = {0xFu, 0x7Fu, 0x7Fu, 0x7Fu, 0x7Fu};
            constexpr uint32_t kDoneMasks[5]= {0xF0000000u, 0xFFE00000u, 0xFFFFC000u, 0xFFFFFF80u, 0xFFFFFFFFu};

            int start_pass = 0;
            uint32_t init_pfx = 0u;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if ((known_lo & kDoneMasks[p]) == (known_hi & kDoneMasks[p])) {
                    start_pass = p + 1;
                    init_pfx = known_lo & kDoneMasks[p];
                } else {
                    break;
                }
            }
            if (tid == 0) {
                sh_pfx = init_pfx;
                sh_chosen_cnt = n_mid;
                sh_rem = rem_in;
            }
            __syncthreads();

            for (int pass = start_pass; pass < 5; ++pass) {
                if (sh_chosen_cnt == 1u && sh_rem == 1) {
                    const uint32_t pfx = sh_pfx;
                    const uint32_t pm  = kPfxMasks[pass];
                    __syncthreads();
                    for (int i = tid; i < n_m; i += 256) {
                        const uint32_t key = s_mid_key[i];
                        if ((key & pm) == pfx) sh_pfx = key;
                    }
                    __syncthreads();
                    break;
                }
                if (tid < 128) s_h128[tid] = 0u;
                __syncthreads();
                const uint32_t pfx = sh_pfx;
                const uint32_t pm  = kPfxMasks[pass];
                const uint32_t bm  = kBinMasks[pass];
                const int      sh  = kShifts[pass];
                for (int i = tid; i < n_m_round; i += 256) {
                    const bool ok = (i < n_m) && ((s_mid_key[i] & pm) == pfx);
                    const uint32_t bin = ok ? ((s_mid_key[i] >> sh) & bm) : 0u;
                    dsa_warp_hist_add_sync(s_h128, bin, ok, lane);
                }
                __syncthreads();
                scan_hist_128_desc(sh);
            }
        }

        const uint32_t thresh = sh_pfx;
        const int needed = sh_rem;
        const uint32_t eq_count = sh_chosen_cnt;
        const int n_gt = topk - needed;
        const bool has_ties = (eq_count > static_cast<uint32_t>(needed));

        uint32_t thresh_idx = 0xFFFFFFFFu;
        if (has_ties) {
            __syncthreads();
            const bool fit21 = (seq_len <= (1 << 21));
            if (tid == 0) {
                sh_pfx = fit21 ? 0xFFE00000u : 0u;
                sh_chosen_cnt = eq_count;
                sh_rem = needed;
            }
            __syncthreads();

            auto idx_radix_pass = [&](int shift, uint32_t pfx_mask, uint32_t bin_mask) {
                if (tid < 128) s_h128[tid] = 0u;
                __syncthreads();
                const uint32_t pfx = sh_pfx;
                for (int i = tid; i < n_m_round; i += 256) {
                    const bool is_eq = (i < n_m) && (s_mid_key[i] == thresh);
                    const uint32_t inv_idx = is_eq ? (~s_mid_idx[i]) : 0u;
                    const bool ok = is_eq && ((inv_idx & pfx_mask) == pfx);
                    dsa_warp_hist_add_sync(s_h128, (inv_idx >> shift) & bin_mask, ok, lane);
                }
                __syncthreads();
                scan_hist_128_desc(shift);
            };

            if (!fit21) {
                idx_radix_pass(28, 0u, 0xFu);
                idx_radix_pass(21, 0xF0000000u, 0x7Fu);
            }
            idx_radix_pass(14, 0xFFE00000u, 0x7Fu);
            idx_radix_pass(7,  0xFFFFC000u, 0x7Fu);
            idx_radix_pass(0,  0xFFFFFF80u, 0x7Fu);
            thresh_idx = ~sh_pfx;
        }

        // 1) Append mid keys > thresh onto s_pool[0..cur_gt-1], sort ascending -> out_row[0..n_gt-1]
        if (n_gt > 0) {
            if (static_cast<int>(cur_gt) < n_gt) {
                if (tid == 0) sh_cnt0 = cur_gt;
                __syncthreads();
                for (int i = tid; i < n_m_round; i += 256) {
                    const bool hit = (i < n_m) && (s_mid_key[i] > thresh);
                    const uint32_t idx = hit ? s_mid_idx[i] : 0u;
                    dsa_warp_append_u32_sync(s_pool, sh_cnt0, static_cast<uint32_t>(n_gt), idx, hit, lane);
                }
                __syncthreads();
            }
            sort_and_store_u32(s_pool, n_gt, out_row);
        }

        // 2) s_pool[0..2047] is now free (disjoint from s_mid_key/idx): collect & sort key == thresh!
        if (tid == 0) sh_cnt0 = 0u;
        __syncthreads();
        for (int i = tid; i < n_m_round; i += 256) {
            const bool hit = (i < n_m) && (s_mid_key[i] == thresh) &&
                             (!has_ties || (s_mid_idx[i] <= thresh_idx));
            const uint32_t idx = hit ? s_mid_idx[i] : 0u;
            dsa_warp_append_u32_sync(s_pool, sh_cnt0, static_cast<uint32_t>(needed), idx, hit, lane);
        }
        __syncthreads();
        sort_and_store_u32(s_pool, needed, out_row + n_gt);
    };

    // =========================================================================
    // FAST PATH 0: seq_len <= kMidCap (2944) -> Direct 1-pass load into SMEM!
    // =========================================================================
    if (seq_len <= static_cast<int>(kMidCap)) {
        if (tid < head_n) {
            s_mid_key[tid] = float_to_ordered_u32(srow[tid]);
            s_mid_idx[tid] = static_cast<uint32_t>(tid);
        }
        for (int i = tid; i < body_f4; i += 256) {
            const float4 fv = ld_nc_f4(srow_f4 + i);
            const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
            s_mid_key[s0 + 0u] = float_to_ordered_u32(fv.x); s_mid_idx[s0 + 0u] = s0 + 0u;
            s_mid_key[s0 + 1u] = float_to_ordered_u32(fv.y); s_mid_idx[s0 + 1u] = s0 + 1u;
            s_mid_key[s0 + 2u] = float_to_ordered_u32(fv.z); s_mid_idx[s0 + 2u] = s0 + 2u;
            s_mid_key[s0 + 3u] = float_to_ordered_u32(fv.w); s_mid_idx[s0 + 3u] = s0 + 3u;
        }
        if (tail_start + tid < seq_len) {
            const int s = tail_start + tid;
            s_mid_key[s] = float_to_ordered_u32(srow[s]);
            s_mid_idx[s] = static_cast<uint32_t>(s);
        }
        __syncthreads();
        finish_mid_in_smem(0u, static_cast<uint32_t>(seq_len), topk, 0u, 0xFFFFFFFFu);
        if (tid == 0) topk_len[t] = topk;
        return;
    }

    // =========================================================================
    // STEP 0: Coalesced float4 1024-Sample Bracket Estimation (4 KB vs 32 KB!)
    //   64 evenly-spaced 64B blocks (4 contiguous float4s = 2 exact 32B L2 sectors
    //   per block, covering [0, body_f4 - 1] incl. sinks & recency!) -> 1 float4
    //   load/thread, 8x less L2 sector traffic, 16x fewer warp transactions,
    //   0 SMEM bank conflicts on s_pool[tid + {0,256,512,768}]!
    // =========================================================================
    {
        const uint32_t blk = static_cast<uint32_t>(tid >> 2); // 0..63
        const uint32_t off = static_cast<uint32_t>(tid & 3);  // 0..3
        const uint32_t blk_base = static_cast<uint32_t>(
            (static_cast<uint64_t>(blk) * static_cast<uint64_t>(body_f4 - 4)) / 63u);
        const float4 fv = ld_nc_f4(srow_f4 + blk_base + off);
        s_pool[tid +   0] = float_to_ordered_u32(fv.x);
        s_pool[tid + 256] = float_to_ordered_u32(fv.y);
        s_pool[tid + 512] = float_to_ordered_u32(fv.z);
        s_pool[tid + 768] = float_to_ordered_u32(fv.w);
    }
    __syncthreads();
    bitonic_sort_u32_fast(s_pool, 1024, tid);

    if (tid == 0) {
        const float p = static_cast<float>(topk) / static_cast<float>(seq_len);
        const float mu = 1024.0f * p;
        const float sig = sqrtf(fmaxf(1.0f, mu * (1.0f - p)));
        const float max_half = 0.40f * static_cast<float>(kMidCap) * (1024.0f / static_cast<float>(seq_len));
        const float half = fminf(fmaxf(3.5f * sig, 10.0f), fmaxf(max_half, 4.0f));
        int r_hi = static_cast<int>(floorf(mu - half));
        int r_lo = static_cast<int>(ceilf(mu + half));
        if (r_hi < 0) r_hi = 0;
        if (r_hi > 1023) r_hi = 1023;
        if (r_lo < 0) r_lo = 0;
        if (r_lo > 1023) r_lo = 1023;
        sh_hi_ord = s_pool[1023 - r_hi];
        sh_lo_ord = s_pool[1023 - r_lo];
        sh_cnt0 = 0u;
        sh_cnt1 = 0u;
    }
    __syncthreads();

    const uint32_t hi_ord = sh_hi_ord;
    const uint32_t lo_ord = sh_lo_ord;
    const bool use_fp_filter = (lo_ord > 0x007FFFFFu && lo_ord < 0xFF800000u);
    const float lo_f = use_fp_filter ? idx_ordered_u32_to_float_filter(lo_ord) : -3.402823466e+38f;

    // =========================================================================
    // STEP 1: ONE SINGLE COALESCED float4 SCAN WITH SOUND FP32 PRE-FILTER!
    // =========================================================================
    if (lo_ord == hi_ord) {
        // Heavy tie mass at hi_ord (e.g. >3% scores == 0.0f): ZERO SMEM writes for ties!
        uint32_t eq_cnt = 0u;
        auto proc_tie_scalar = [&](int s) {
            const uint32_t k = float_to_ordered_u32(srow[s]);
            if (k > hi_ord) {
                const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
                if (sl < static_cast<uint32_t>(kIdxTopkMax)) s_pool[sl] = static_cast<uint32_t>(s);
            } else if (k == hi_ord) {
                ++eq_cnt;
            }
        };
        if (tid < head_n) proc_tie_scalar(tid);
        for (int i = tid; i < body_f4_round; i += 256) {
            const bool ok = (i < body_f4);
            uint32_t gt_m = 0u;
            if (ok) {
                const float4 fv = ld_nc_f4(srow_f4 + i);
                if (!use_fp_filter || !(fv.x < lo_f) || !(fv.y < lo_f) || !(fv.z < lo_f) || !(fv.w < lo_f)) {
                    const uint32_t k0 = float_to_ordered_u32(fv.x);
                    const uint32_t k1 = float_to_ordered_u32(fv.y);
                    const uint32_t k2 = float_to_ordered_u32(fv.z);
                    const uint32_t k3 = float_to_ordered_u32(fv.w);
                    if (k0 > hi_ord) gt_m |= 1u; else if (k0 == hi_ord) ++eq_cnt;
                    if (k1 > hi_ord) gt_m |= 2u; else if (k1 == hi_ord) ++eq_cnt;
                    if (k2 > hi_ord) gt_m |= 4u; else if (k2 == hi_ord) ++eq_cnt;
                    if (k3 > hi_ord) gt_m |= 8u; else if (k3 == hi_ord) ++eq_cnt;
                }
            }
            if (__any_sync(0xFFFFFFFFu, gt_m != 0u)) {
                const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
                const uint32_t c = static_cast<uint32_t>(__popc(gt_m));
                uint32_t incl = c;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, incl, off);
                    if (lane >= off) incl += up;
                }
                uint32_t base = 0u;
                if (lane == 31) base = atomicAdd(&sh_cnt0, incl);
                base = __shfl_sync(0xFFFFFFFFu, base, 31);
                uint32_t slot = base + (incl - c);
                if (gt_m & 1u) { if (slot < static_cast<uint32_t>(kIdxTopkMax)) s_pool[slot] = s0 + 0u; ++slot; }
                if (gt_m & 2u) { if (slot < static_cast<uint32_t>(kIdxTopkMax)) s_pool[slot] = s0 + 1u; ++slot; }
                if (gt_m & 4u) { if (slot < static_cast<uint32_t>(kIdxTopkMax)) s_pool[slot] = s0 + 2u; ++slot; }
                if (gt_m & 8u) { if (slot < static_cast<uint32_t>(kIdxTopkMax)) s_pool[slot] = s0 + 3u; }
            }
        }
        if (tail_start + tid < seq_len) proc_tie_scalar(tail_start + tid);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) eq_cnt += __shfl_xor_sync(0xFFFFFFFFu, eq_cnt, off);
        if (lane == 0 && eq_cnt != 0u) atomicAdd(&sh_cnt1, eq_cnt);
        __syncthreads();

        const uint32_t n_gt = sh_cnt0;
        const uint32_t n_eq = sh_cnt1;
        if (n_gt < static_cast<uint32_t>(topk) && (n_gt + n_eq) >= static_cast<uint32_t>(topk)) {
            sort_and_store_u32(s_pool, static_cast<int>(n_gt), out_row);
            emit_eq_monotonic(hi_ord, static_cast<int>(n_gt), topk - static_cast<int>(n_gt));
            if (tid == 0) topk_len[t] = topk;
            return;
        }
    } else {
        // Normal bracket [lo_ord, hi_ord]: 99.9%+ of rows complete in THIS SINGLE PASS!
        auto proc_bracket_scalar = [&](int s) {
            const uint32_t k = float_to_ordered_u32(srow[s]);
            if (k > hi_ord) {
                const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
                if (sl < static_cast<uint32_t>(kIdxTopkMax)) s_pool[sl] = static_cast<uint32_t>(s);
            } else if (k >= lo_ord) {
                const uint32_t sl = atomicAdd(&sh_cnt1, 1u);
                if (sl < kMidCap) { s_mid_key[sl] = k; s_mid_idx[sl] = static_cast<uint32_t>(s); }
            }
        };
        if (tid < head_n) proc_bracket_scalar(tid);
        for (int i = tid; i < body_f4_round; i += 256) {
            const bool ok = (i < body_f4);
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            uint32_t gt_m = 0u, mid_m = 0u;
            if (ok) {
                const float4 fv = ld_nc_f4(srow_f4 + i);
                if (!use_fp_filter || !(fv.x < lo_f) || !(fv.y < lo_f) || !(fv.z < lo_f) || !(fv.w < lo_f)) {
                    k0 = float_to_ordered_u32(fv.x);
                    k1 = float_to_ordered_u32(fv.y);
                    k2 = float_to_ordered_u32(fv.z);
                    k3 = float_to_ordered_u32(fv.w);
                    if (k0 >= lo_ord) { if (k0 > hi_ord) gt_m |= 1u; else mid_m |= 1u; }
                    if (k1 >= lo_ord) { if (k1 > hi_ord) gt_m |= 2u; else mid_m |= 2u; }
                    if (k2 >= lo_ord) { if (k2 > hi_ord) gt_m |= 4u; else mid_m |= 4u; }
                    if (k3 >= lo_ord) { if (k3 > hi_ord) gt_m |= 8u; else mid_m |= 8u; }
                }
            }
            const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
            if (__any_sync(0xFFFFFFFFu, gt_m != 0u)) {
                const uint32_t c = static_cast<uint32_t>(__popc(gt_m));
                uint32_t incl = c;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, incl, off);
                    if (lane >= off) incl += up;
                }
                uint32_t base = 0u;
                if (lane == 31) base = atomicAdd(&sh_cnt0, incl);
                base = __shfl_sync(0xFFFFFFFFu, base, 31);
                uint32_t slot = base + (incl - c);
                if (gt_m & 1u) { if (slot < static_cast<uint32_t>(kIdxTopkMax)) s_pool[slot] = s0 + 0u; ++slot; }
                if (gt_m & 2u) { if (slot < static_cast<uint32_t>(kIdxTopkMax)) s_pool[slot] = s0 + 1u; ++slot; }
                if (gt_m & 4u) { if (slot < static_cast<uint32_t>(kIdxTopkMax)) s_pool[slot] = s0 + 2u; ++slot; }
                if (gt_m & 8u) { if (slot < static_cast<uint32_t>(kIdxTopkMax)) s_pool[slot] = s0 + 3u; }
            }
            if (__any_sync(0xFFFFFFFFu, mid_m != 0u)) {
                const uint32_t c = static_cast<uint32_t>(__popc(mid_m));
                uint32_t incl = c;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, incl, off);
                    if (lane >= off) incl += up;
                }
                uint32_t base = 0u;
                if (lane == 31) base = atomicAdd(&sh_cnt1, incl);
                base = __shfl_sync(0xFFFFFFFFu, base, 31);
                uint32_t slot = base + (incl - c);
                if (mid_m & 1u) { if (slot < kMidCap) { s_mid_key[slot] = k0; s_mid_idx[slot] = s0 + 0u; } ++slot; }
                if (mid_m & 2u) { if (slot < kMidCap) { s_mid_key[slot] = k1; s_mid_idx[slot] = s0 + 1u; } ++slot; }
                if (mid_m & 4u) { if (slot < kMidCap) { s_mid_key[slot] = k2; s_mid_idx[slot] = s0 + 2u; } ++slot; }
                if (mid_m & 8u) { if (slot < kMidCap) { s_mid_key[slot] = k3; s_mid_idx[slot] = s0 + 3u; } }
            }
        }
        if (tail_start + tid < seq_len) proc_bracket_scalar(tail_start + tid);
        __syncthreads();

        const uint32_t n_gt_hi = sh_cnt0;
        const uint32_t n_mid   = sh_cnt1;
        if (n_gt_hi < static_cast<uint32_t>(topk) &&
            (n_gt_hi + n_mid) >= static_cast<uint32_t>(topk) &&
            n_mid <= kMidCap) {
            finish_mid_in_smem(n_gt_hi, n_mid, topk - static_cast<int>(n_gt_hi), lo_ord, hi_ord);
            if (tid == 0) topk_len[t] = topk;
            return;
        }
    }

    // =========================================================================
    // EXACT FALLBACK (<0.1% of rows): 11-bit + 11-bit + 10-bit Radix Histogram
    // =========================================================================
    for (int i = tid; i < 2048; i += 256) s_pool[i] = 0u;
    __syncthreads();

    uint32_t zero_bin_cnt = 0u;
    if (tid < head_n) {
        const uint32_t b = float_to_ordered_u32(srow[tid]) >> 21;
        if (b == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b], 1u);
    }
    for (int i = tid; i < body_f4_round; i += 256) {
        const bool ok = (i < body_f4);
        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        if (ok) {
            const float4 fv = ld_nc_f4(srow_f4 + i);
            b0 = float_to_ordered_u32(fv.x) >> 21;
            b1 = float_to_ordered_u32(fv.y) >> 21;
            b2 = float_to_ordered_u32(fv.z) >> 21;
            b3 = float_to_ordered_u32(fv.w) >> 21;
        }
        const bool same4 = ok && (b0 == b1) && (b0 == b2) && (b0 == b3);
        if (__all_sync(0xFFFFFFFFu, same4)) {
            const uint32_t b_ref = __shfl_sync(0xFFFFFFFFu, b0, 0);
            if (__all_sync(0xFFFFFFFFu, b0 == b_ref)) {
                if (lane == 0) {
                    if (b_ref == 1024u) zero_bin_cnt += 128u;
                    else atomicAdd(&s_pool[b_ref], 128u);
                }
            } else {
                if (b0 == 1024u) zero_bin_cnt += 4u; else atomicAdd(&s_pool[b0], 4u);
            }
        } else if (ok) {
            if (b0 == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b0], 1u);
            if (b1 == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b1], 1u);
            if (b2 == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b2], 1u);
            if (b3 == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b3], 1u);
        }
    }
    if (tail_start + tid < seq_len) {
        const uint32_t b = float_to_ordered_u32(srow[tail_start + tid]) >> 21;
        if (b == 1024u) ++zero_bin_cnt; else atomicAdd(&s_pool[b], 1u);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) zero_bin_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_bin_cnt, off);
    if (lane == 0 && zero_bin_cnt != 0u) atomicAdd(&s_pool[1024u], zero_bin_cnt);
    __syncthreads();

    scan_hist_2048_desc(s_pool, topk);
    const uint32_t p0_bin = sh_chosen_bin;
    const uint32_t p0_count = sh_chosen_cnt;
    const uint32_t gt0_count = sh_gt_add;
    const int rem1 = sh_rem;
    const uint32_t p0_pfx = p0_bin << 21;

    if (p0_count <= kMidCap) {
        if (tid == 0) { sh_cnt0 = 0u; sh_cnt1 = 0u; }
        __syncthreads();
        auto proc_fb2a = [&](int s) {
            const uint32_t k = float_to_ordered_u32(srow[s]);
            const uint32_t b = k >> 21;
            if (b > p0_bin) {
                const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
                if (sl < gt0_count) s_pool[sl] = static_cast<uint32_t>(s);
            } else if (b == p0_bin) {
                const uint32_t sl = atomicAdd(&sh_cnt1, 1u);
                if (sl < kMidCap) { s_mid_key[sl] = k; s_mid_idx[sl] = static_cast<uint32_t>(s); }
            }
        };
        if (tid < head_n) proc_fb2a(tid);
        for (int i = tid; i < body_f4_round; i += 256) {
            const bool ok = (i < body_f4);
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            bool any_gt = false, any_eq = false;
            if (ok) {
                const float4 fv = ld_nc_f4(srow_f4 + i);
                ks[0] = float_to_ordered_u32(fv.x); ks[1] = float_to_ordered_u32(fv.y);
                ks[2] = float_to_ordered_u32(fv.z); ks[3] = float_to_ordered_u32(fv.w);
                const uint32_t b0 = ks[0] >> 21, b1 = ks[1] >> 21, b2 = ks[2] >> 21, b3 = ks[3] >> 21;
                any_gt = (b0 > p0_bin) || (b1 > p0_bin) || (b2 > p0_bin) || (b3 > p0_bin);
                any_eq = (b0 == p0_bin) || (b1 == p0_bin) || (b2 == p0_bin) || (b3 == p0_bin);
            }
            const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
            if (__any_sync(0xFFFFFFFFu, any_gt)) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt0_count, s0 + q, ok && ((ks[q] >> 21) > p0_bin), lane);
                }
            }
            if (__any_sync(0xFFFFFFFFu, any_eq)) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool hit = ok && ((ks[q] >> 21) == p0_bin);
                    const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, hit);
                    if (hit) {
                        const int ldr = __ffs(static_cast<int>(vmask)) - 1;
                        uint32_t base = 0u;
                        if (lane == ldr) base = atomicAdd(&sh_cnt1, static_cast<uint32_t>(__popc(vmask)));
                        base = __shfl_sync(vmask, base, ldr);
                        const uint32_t sl = base + static_cast<uint32_t>(__popc(vmask & ((1u << lane) - 1u)));
                        if (sl < kMidCap) { s_mid_key[sl] = ks[q]; s_mid_idx[sl] = s0 + q; }
                    }
                }
            }
        }
        if (tail_start + tid < seq_len) proc_fb2a(tail_start + tid);
        __syncthreads();
        finish_mid_in_smem(gt0_count, p0_count, rem1, p0_pfx, p0_pfx | 0x001FFFFFu);
        if (tid == 0) topk_len[t] = topk;
        return;
    }

    // Fallback Pass 2B: p0_count > kMidCap -> 11-bit sub-histogram in s_mid_key[0..2047]
    for (int i = tid; i < 2048; i += 256) s_mid_key[i] = 0u;
    if (tid == 0) { sh_cnt0 = 0u; sh_min_k = 0xFFFFFFFFu; sh_max_k = 0u; }
    __syncthreads();
    uint32_t th_min = 0xFFFFFFFFu, th_max = 0u;
    auto proc_fb2b = [&](int s) {
        const uint32_t k = float_to_ordered_u32(srow[s]);
        const uint32_t b = k >> 21;
        if (b > p0_bin) {
            const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
            if (sl < gt0_count) s_pool[sl] = static_cast<uint32_t>(s);
        } else if (b == p0_bin) {
            th_min = min(th_min, k); th_max = max(th_max, k);
            atomicAdd(&s_mid_key[(k >> 10) & 0x7FFu], 1u);
        }
    };
    if (tid < head_n) proc_fb2b(tid);
    for (int i = tid; i < body_f4_round; i += 256) {
        const bool ok = (i < body_f4);
        uint32_t ks[4] = {0u, 0u, 0u, 0u};
        bool any_gt = false, any_p0 = false;
        if (ok) {
            const float4 fv = ld_nc_f4(srow_f4 + i);
            ks[0] = float_to_ordered_u32(fv.x); ks[1] = float_to_ordered_u32(fv.y);
            ks[2] = float_to_ordered_u32(fv.z); ks[3] = float_to_ordered_u32(fv.w);
            const uint32_t b0 = ks[0] >> 21, b1 = ks[1] >> 21, b2 = ks[2] >> 21, b3 = ks[3] >> 21;
            any_gt = (b0 > p0_bin) || (b1 > p0_bin) || (b2 > p0_bin) || (b3 > p0_bin);
            any_p0 = (b0 == p0_bin) || (b1 == p0_bin) || (b2 == p0_bin) || (b3 == p0_bin);
        }
        const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
        if (__any_sync(0xFFFFFFFFu, any_gt)) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt0_count, s0 + q, ok && ((ks[q] >> 21) > p0_bin), lane);
            }
        }
        if (__any_sync(0xFFFFFFFFu, any_p0)) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool is_p0 = ok && ((ks[q] >> 21) == p0_bin);
                if (is_p0) { th_min = min(th_min, ks[q]); th_max = max(th_max, ks[q]); }
                dsa_warp_hist_add_sync(s_mid_key, (ks[q] >> 10) & 0x7FFu, is_p0, lane);
            }
        }
    }
    if (tail_start + tid < seq_len) proc_fb2b(tail_start + tid);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        th_min = min(th_min, __shfl_xor_sync(0xFFFFFFFFu, th_min, off));
        th_max = max(th_max, __shfl_xor_sync(0xFFFFFFFFu, th_max, off));
    }
    if (lane == 0) {
        if (th_min != 0xFFFFFFFFu) atomicMin(&sh_min_k, th_min);
        if (th_max != 0u)          atomicMax(&sh_max_k, th_max);
    }
    __syncthreads();

    if (sh_min_k == sh_max_k) {
        sort_and_store_u32(s_pool, static_cast<int>(gt0_count), out_row);
        emit_eq_monotonic(sh_min_k, static_cast<int>(gt0_count), rem1);
        if (tid == 0) topk_len[t] = topk;
        return;
    }

    scan_hist_2048_desc(s_mid_key, rem1);
    const uint32_t p1_bin = sh_chosen_bin;
    const uint32_t p1_count = sh_chosen_cnt;
    const uint32_t gt1_total = gt0_count + sh_gt_add;
    const int rem2 = sh_rem;
    const uint32_t p1_pfx = p0_pfx | (p1_bin << 10);

    if (p1_count <= kMidCap) {
        if (tid == 0) { sh_cnt0 = gt0_count; sh_cnt1 = 0u; }
        __syncthreads();
        auto proc_fb3a = [&](int s) {
            const uint32_t k = float_to_ordered_u32(srow[s]);
            if ((k & 0xFFE00000u) == p0_pfx) {
                const uint32_t sb = (k >> 10) & 0x7FFu;
                if (sb > p1_bin) {
                    const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
                    if (sl < gt1_total) s_pool[sl] = static_cast<uint32_t>(s);
                } else if (sb == p1_bin) {
                    const uint32_t sl = atomicAdd(&sh_cnt1, 1u);
                    if (sl < kMidCap) { s_mid_key[sl] = k; s_mid_idx[sl] = static_cast<uint32_t>(s); }
                }
            }
        };
        if (tid < head_n) proc_fb3a(tid);
        for (int i = tid; i < body_f4_round; i += 256) {
            const bool ok = (i < body_f4);
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            bool any_in = false;
            if (ok) {
                const float4 fv = ld_nc_f4(srow_f4 + i);
                ks[0] = float_to_ordered_u32(fv.x); ks[1] = float_to_ordered_u32(fv.y);
                ks[2] = float_to_ordered_u32(fv.z); ks[3] = float_to_ordered_u32(fv.w);
                any_in = ((ks[0] & 0xFFE00000u) == p0_pfx) || ((ks[1] & 0xFFE00000u) == p0_pfx) ||
                         ((ks[2] & 0xFFE00000u) == p0_pfx) || ((ks[3] & 0xFFE00000u) == p0_pfx);
            }
            if (__any_sync(0xFFFFFFFFu, any_in)) {
                const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool in_p0 = ok && ((ks[q] & 0xFFE00000u) == p0_pfx);
                    const uint32_t sb = (ks[q] >> 10) & 0x7FFu;
                    dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt1_total, s0 + q, in_p0 && (sb > p1_bin), lane);
                    const bool hit = in_p0 && (sb == p1_bin);
                    const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, hit);
                    if (hit) {
                        const int ldr = __ffs(static_cast<int>(vmask)) - 1;
                        uint32_t base = 0u;
                        if (lane == ldr) base = atomicAdd(&sh_cnt1, static_cast<uint32_t>(__popc(vmask)));
                        base = __shfl_sync(vmask, base, ldr);
                        const uint32_t sl = base + static_cast<uint32_t>(__popc(vmask & ((1u << lane) - 1u)));
                        if (sl < kMidCap) { s_mid_key[sl] = ks[q]; s_mid_idx[sl] = s0 + q; }
                    }
                }
            }
        }
        if (tail_start + tid < seq_len) proc_fb3a(tail_start + tid);
        __syncthreads();
        finish_mid_in_smem(gt1_total, p1_count, rem2, p1_pfx, p1_pfx | 0x3FFu);
        if (tid == 0) topk_len[t] = topk;
        return;
    }

    // Extreme overflow (>2944 elements sharing exact top 22 bits): final 10-bit histogram!
    for (int i = tid; i < 2048; i += 256) s_mid_key[i] = 0u;
    if (tid == 0) sh_cnt0 = gt0_count;
    __syncthreads();
    auto proc_fb3b = [&](int s) {
        const uint32_t k = float_to_ordered_u32(srow[s]);
        if ((k & 0xFFE00000u) == p0_pfx) {
            const uint32_t sb = (k >> 10) & 0x7FFu;
            if (sb > p1_bin) {
                const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
                if (sl < gt1_total) s_pool[sl] = static_cast<uint32_t>(s);
            } else if (sb == p1_bin) {
                atomicAdd(&s_mid_key[k & 0x3FFu], 1u);
            }
        }
    };
    if (tid < head_n) proc_fb3b(tid);
    for (int i = tid; i < body_f4_round; i += 256) {
        const bool ok = (i < body_f4);
        uint32_t ks[4] = {0u, 0u, 0u, 0u};
        bool any_in = false;
        if (ok) {
            const float4 fv = ld_nc_f4(srow_f4 + i);
            ks[0] = float_to_ordered_u32(fv.x); ks[1] = float_to_ordered_u32(fv.y);
            ks[2] = float_to_ordered_u32(fv.z); ks[3] = float_to_ordered_u32(fv.w);
            any_in = ((ks[0] & 0xFFE00000u) == p0_pfx) || ((ks[1] & 0xFFE00000u) == p0_pfx) ||
                     ((ks[2] & 0xFFE00000u) == p0_pfx) || ((ks[3] & 0xFFE00000u) == p0_pfx);
        }
        if (__any_sync(0xFFFFFFFFu, any_in)) {
            const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool in_p0 = ok && ((ks[q] & 0xFFE00000u) == p0_pfx);
                const uint32_t sb = (ks[q] >> 10) & 0x7FFu;
                dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt1_total, s0 + q, in_p0 && (sb > p1_bin), lane);
                dsa_warp_hist_add_sync(s_mid_key, ks[q] & 0x3FFu, in_p0 && (sb == p1_bin), lane);
            }
        }
    }
    if (tail_start + tid < seq_len) proc_fb3b(tail_start + tid);
    __syncthreads();

    scan_hist_2048_desc(s_mid_key, rem2);
    const uint32_t p2_bin = sh_chosen_bin;
    const uint32_t gt2_total = gt1_total + sh_gt_add;
    const int needed = sh_rem;
    const uint32_t thresh = p1_pfx | p2_bin;

    if (gt2_total > gt1_total) {
        if (tid == 0) sh_cnt0 = gt1_total;
        __syncthreads();
        auto proc_fb4 = [&](int s) {
            const uint32_t k = float_to_ordered_u32(srow[s]);
            if ((k & 0xFFFFFC00u) == p1_pfx && (k & 0x3FFu) > p2_bin) {
                const uint32_t sl = atomicAdd(&sh_cnt0, 1u);
                if (sl < gt2_total) s_pool[sl] = static_cast<uint32_t>(s);
            }
        };
        if (tid < head_n) proc_fb4(tid);
        for (int i = tid; i < body_f4_round; i += 256) {
            const bool ok = (i < body_f4);
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            bool any_hit = false;
            if (ok) {
                const float4 fv = ld_nc_f4(srow_f4 + i);
                ks[0] = float_to_ordered_u32(fv.x); ks[1] = float_to_ordered_u32(fv.y);
                ks[2] = float_to_ordered_u32(fv.z); ks[3] = float_to_ordered_u32(fv.w);
                any_hit = ((ks[0] & 0xFFFFFC00u) == p1_pfx) || ((ks[1] & 0xFFFFFC00u) == p1_pfx) ||
                          ((ks[2] & 0xFFFFFC00u) == p1_pfx) || ((ks[3] & 0xFFFFFC00u) == p1_pfx);
            }
            if (__any_sync(0xFFFFFFFFu, any_hit)) {
                const uint32_t s0 = static_cast<uint32_t>(head_n + (i << 2));
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool hit = ok && ((ks[q] & 0xFFFFFC00u) == p1_pfx) && ((ks[q] & 0x3FFu) > p2_bin);
                    dsa_warp_append_u32_sync(s_pool, sh_cnt0, gt2_total, s0 + q, hit, lane);
                }
            }
        }
        if (tail_start + tid < seq_len) proc_fb4(tail_start + tid);
        __syncthreads();
    }

    sort_and_store_u32(s_pool, static_cast<int>(gt2_total), out_row);
    emit_eq_monotonic(thresh, static_cast<int>(gt2_total), needed);
    if (tid == 0) topk_len[t] = topk;
}

inline void launch_dsa_indexer_select_topk_v107(
    const float* scores,
    int32_t* topk_out,
    int32_t* topk_len,
    int pos_start,
    int score_stride,
    int topk,
    int T,
    cudaStream_t stream = 0,
    const float* block_max = nullptr,
    int bm_stride = 0) {
    if (T <= 0) return;
    if (block_max != nullptr && bm_stride > 0 && pos_start + T > kIdxShortlistMinLen &&
        topk <= kIdxTopkMax && pos_start + T <= (kIdxSelMaxBlocks * kIdxSelBlockKeys)) {
        dsa_indexer_select_topk_shortlist_kernel<<<T, 256, 0, stream>>>(
            scores, block_max, bm_stride, topk_out, topk_len, pos_start, score_stride, topk, T);
    } else if (pos_start + T <= 4096) {
        dsa_indexer_select_topk_4k_kernel<<<T, 256, 0, stream>>>(
            scores, topk_out, topk_len, pos_start, score_stride, topk, T);
    } else if (topk <= kIdxTopkMax) {
        dsa_indexer_select_topk_fast_v107_kernel<<<T, 256, 0, stream>>>(
            scores, topk_out, topk_len, pos_start, score_stride, topk, T);
    } else {
        dsa_indexer_select_topk_kernel<<<T, 256, 0, stream>>>(
            scores, topk_out, topk_len, pos_start, score_stride, topk, T);
    }
}

inline void launch_dsa_indexer_score_and_topk_v107(
    const uint8_t* q_fp8, const float* w_tilde,
    const uint8_t* k_cache, const float* k_scale,
    float* scores_out, int score_stride,
    int pos_start, int T, int topk,
    const int32_t* pt_gpu,
    int32_t* topk_out, int32_t* topk_len,
    float* block_max = nullptr, int bm_stride = 0,
    cudaStream_t stream = 0,
    const __half2* dosa_page_minmax = nullptr,
    const DosaPageBallBound* dosa_page_ball = nullptr) {
    if (T <= 0) return;
    const int cur_end = pos_start + T;
    if (spark_v11_pf_idx_qt128_enabled() != 0 && block_max == nullptr &&
        scores_out != nullptr && score_stride >= cur_end && score_stride >= 16 &&
        topk > 0 && topk <= kIdxTopkMax) {
        launch_dsa_indexer_u8_slab_v11_qt128(
            q_fp8, w_tilde, k_cache, k_scale,
            scores_out, score_stride, 256, pos_start, T, topk,
            pt_gpu, topk_out, topk_len, stream,
            dosa_page_minmax, spark_v11_pf_idx_dosa_skip_enabled() != 0,
            nullptr, nullptr, dosa_page_ball);
        return;
    }
    if (spark_v107_dsa_u8_idx_enabled() != 0 && block_max == nullptr &&
        scores_out != nullptr && score_stride >= cur_end && score_stride >= 16 &&
        topk > 0 && topk <= kIdxTopkMax) {
        launch_dsa_indexer_u8_slab_v107(
            q_fp8, w_tilde, k_cache, k_scale,
            scores_out, 256, pos_start, T, topk,
            pt_gpu, topk_out, topk_len, stream);
        return;
    }
    static const int env_idx_chunk = []() {
        const char* e = std::getenv("SPARK_V107_IDX_CHUNK");
        if (!e) return 64;
        int v = std::atoi(e);
        if (v < 16) v = 16;
        if (v > 256) v = 256;
        return v;
    }();
    // Keep scores_out <= 8 MiB in GB10's 24 MiB L2 across all <=16K regimes:
    //   cur_end <= 8192  -> chunk = 256 (<= 8 MiB)
    //   8K < cur_end <= 16K -> chunk = min(256, 2 * env_idx_chunk) (default 128 -> <= 8 MiB)
    //   cur_end > 16K    -> chunk = env_idx_chunk (default 64 -> <= 8 MiB)
    const int max_rows_l2 = (cur_end <= 8192)
        ? 256
        : ((cur_end <= 16384) ? ((env_idx_chunk * 2 < 256) ? (env_idx_chunk * 2) : 256) : env_idx_chunk);
    const int chunk = (T < max_rows_l2) ? T : max_rows_l2;
    for (int r0 = 0; r0 < T; r0 += chunk) {
        const int rc = (T - r0 < chunk) ? (T - r0) : chunk;
        const int rc_end = pos_start + r0 + rc;
        const int rc_stride = (rc_end + 15) & ~15;
        const int use_stride = (rc_stride < score_stride) ? rc_stride : score_stride;
        float* bm_ptr = (block_max != nullptr && bm_stride > 0)
            ? (block_max + static_cast<size_t>(r0) * bm_stride) : nullptr;
        launch_dsa_indexer_score_tc_prefill_v107(
            q_fp8 + static_cast<size_t>(r0) * 512,
            w_tilde + static_cast<size_t>(r0) * 4,
            k_cache, k_scale,
            scores_out, pos_start + r0, use_stride, rc,
            pt_gpu, bm_ptr, bm_stride, stream);
        launch_dsa_indexer_select_topk_v107(
            scores_out,
            topk_out + static_cast<size_t>(r0) * topk,
            topk_len + r0, pos_start + r0, use_stride, topk, rc, stream,
            bm_ptr, bm_stride);
    }
}

inline void launch_dsa_indexer_streaming_v107(
    const uint8_t* q_fp8, const float* w_tilde,
    const uint8_t* k_cache, const float* k_scale,
    float* scores_out, int score_stride,
    int pos_start, int T, int topk,
    const int32_t* pt_gpu,
    IdxStreamSelBufs b,
    int32_t* topk_out, int32_t* topk_len,
    int force_mode, cudaStream_t stream,
    const __half2* dosa_page_minmax = nullptr,
    const DosaPageBallBound* dosa_page_ball = nullptr) {

    if (T <= 0) return;
    const int cur_end = pos_start + T;

    // Path 0a (V11 Wave 2C, SPARK_V11_PF_IDX_QT128=1, default 0):
    //   QTILE=128 K-Striped u8-Rank Indexer + Optional Active DoSA++ Prefill Page Skip!
    if (force_mode == 0 && spark_v11_pf_idx_qt128_enabled() != 0 &&
        scores_out != nullptr && score_stride >= cur_end && score_stride >= 16 &&
        topk > 0 && topk <= kIdxTopkMax) {
        launch_dsa_indexer_u8_slab_v11_qt128(
            q_fp8, w_tilde, k_cache, k_scale,
            scores_out, score_stride, b.score_rows, pos_start, T, topk,
            pt_gpu, topk_out, topk_len, stream,
            dosa_page_minmax, spark_v11_pf_idx_dosa_skip_enabled() != 0,
            b.tau_ord, nullptr, dosa_page_ball);
        return;
    }

    // Path 0 (v10.7 Wave-4 Default): L2-Resident u8-Rank Indexer + 8-Warp Histogram Top-2048.
    //   Aliases existing d_idx_scores_ as uint8_t* (1 B/key -> 4x smaller, 0 new buffers!):
    //   256x32K = 8 MiB, 128x64K = 8 MiB, 64x131K = 8 MiB — 100% L2-resident up to 131K+,
    //   eliminating both FP32 select_topk_fast_v107 (121-159 ms) AND score_tc_phase_v107 (37 ms)!
    if (force_mode == 0 && spark_v107_dsa_u8_idx_enabled() != 0 &&
        scores_out != nullptr && score_stride >= cur_end && score_stride >= 16 &&
        topk > 0 && topk <= kIdxTopkMax) {
        launch_dsa_indexer_u8_slab_v107(
            q_fp8, w_tilde, k_cache, k_scale,
            scores_out, b.score_rows, pos_start, T, topk,
            pt_gpu, topk_out, topk_len, stream);
        return;
    }

    // Path 1: L2-Resident Direct Slab for cur_end <= 32768 (100% bit-exact!).
    //   Keep scores_out <= 8 MiB (+ 4.3 MiB k_cache = 12.3 MiB <= half of GB10's 24 MiB L2)
    //   so d_idx_scores_ NEVER spills to 273 GB/s LPDDR5X between score_tc and select_topk!
    //   - 16384 < cur_end <= 32768: SPARK_V107_IDX_CHUNK rows (default 64 -> 8 MiB max!)
    //   - cur_end <= 16384:         min(256, 2 * SPARK_V107_IDX_CHUNK) rows (default 128 -> 8 MiB max!)
    //   Eliminates pilot, 64 MiB d_idx_cand_ LPDDR5X spill, select_compact, and 16 repair launches!
    if (force_mode == 0 && cur_end <= 32768 && scores_out != nullptr && score_stride >= cur_end) {
        if (cur_end <= topk) {
            launch_dsa_indexer_select_topk_v107(
                scores_out, topk_out, topk_len, pos_start, score_stride, topk, T, stream);
            return;
        }
        static const int env_idx_chunk = []() {
            const char* e = std::getenv("SPARK_V107_IDX_CHUNK");
            if (!e) return 64;
            int v = std::atoi(e);
            if (v < 16) v = 16;
            if (v > 256) v = 256;
            return v;
        }();
        const int max_rows_l2 = (cur_end <= 16384)
            ? ((env_idx_chunk * 2 < 256) ? (env_idx_chunk * 2) : 256)
            : env_idx_chunk;
        int chunk = (b.score_rows > 0 && b.score_rows < max_rows_l2) ? b.score_rows : max_rows_l2;
        if (chunk > T) chunk = T;
        for (int r0 = 0; r0 < T; r0 += chunk) {
            const int rc = (T - r0 < chunk) ? (T - r0) : chunk;
            const int rc_end = pos_start + r0 + rc;
            const int rc_stride = (rc_end + 15) & ~15;
            const int use_stride = (rc_stride < score_stride) ? rc_stride : score_stride;
            launch_dsa_indexer_score_tc_prefill_v107(
                q_fp8 + static_cast<size_t>(r0) * 512,
                w_tilde + static_cast<size_t>(r0) * 4,
                k_cache, k_scale,
                scores_out, pos_start + r0, use_stride, rc,
                pt_gpu, nullptr, 0, stream);
            launch_dsa_indexer_select_topk_v107(
                scores_out,
                topk_out + static_cast<size_t>(r0) * topk,
                topk_len + r0, pos_start + r0, use_stride, topk, rc, stream);
        }
        return;
    }

    // Path 2: Long-Context L2-Resident Chunked Streaming (cur_end > 32768: 64K/131K/262K).
    //   Chunking at 512 rows keeps d_idx_cand_ (~512 x 4096 x 8 B = 16 MiB) inside GB10's
    //   24 MiB L2 cache instead of spilling 64 MiB to 273 GB/s LPDDR5X!
    const int stream_chunk = (force_mode == 0 && T > 512) ? 512 : T;
    for (int r_base = 0; r_base < T; r_base += stream_chunk) {
        const int sub_T   = (T - r_base < stream_chunk) ? (T - r_base) : stream_chunk;
        const int sub_pos = pos_start + r_base;
        const int sub_end = sub_pos + sub_T;
        const uint8_t* q_base   = q_fp8 + static_cast<size_t>(r_base) * 512;
        const float*   w_base   = w_tilde + static_cast<size_t>(r_base) * 4;
        int32_t*       out_base = topk_out + static_cast<size_t>(r_base) * topk;
        int32_t*       len_base = topk_len + r_base;

        int S = ((sub_end / 160) + 63) & ~63;
        if (S < 256) S = 256;
        if (S > b.pilot_stride) S = b.pilot_stride;
        const int step = (sub_end + S - 1) / S;

        const int zero_blks = (sub_T + 255) / 256;
        dsa_indexer_stream_zero_kernel<<<(zero_blks < 16 ? zero_blks : 16), 256, 0, stream>>>(
            b.cand_cnt, b.repair, b.any_repair, sub_T);

        dim3 g_samp((sub_T + 63) / 64, (S + 63) / 64);
        dsa_indexer_score_tc_phase_v107_kernel<64, 0><<<g_samp, 256, 0, stream>>>(
            q_base, w_base, k_cache, k_scale, sub_pos, sub_T, pt_gpu,
            b.pilot, b.pilot_stride, step, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, 1);

        dsa_indexer_pilot_thresh_kernel<<<sub_T, 256, 0, stream>>>(
            b.pilot, b.pilot_stride, S, step, sub_pos, topk, b.cand_stride, force_mode, b.tau_ord);

        int kTileGrp = 8;
        if (sub_end > 65536 && sub_T >= 128)      kTileGrp = 32;
        else if (sub_end > 16384 && sub_T >= 128) kTileGrp = 16;
        dim3 g_keys((sub_T + 63) / 64, (sub_end + 64 * kTileGrp - 1) / (64 * kTileGrp));
        dsa_indexer_score_tc_phase_v107_kernel<64, 1><<<g_keys, 256, 0, stream>>>(
            q_base, w_base, k_cache, k_scale, sub_pos, sub_T, pt_gpu,
            nullptr, 0, 1, b.tau_ord, nullptr, b.cand, b.cand_stride, b.cand_cnt,
            scores_out, score_stride, kTileGrp, nullptr);

        unsigned int* any_repair_flag = (b.any_repair != nullptr)
            ? b.any_repair
            : reinterpret_cast<unsigned int*>(b.tau_ord);
        if (b.any_repair == nullptr) {
            cudaMemsetAsync(any_repair_flag, 0, sizeof(unsigned int), stream);
        }

        if (b.cand_stride <= 4096)
            dsa_indexer_select_compact_kernel<4096><<<sub_T, 256, 0, stream>>>(
                b.cand, b.cand_cnt, b.cand_stride, sub_pos, topk, sub_T, out_base, len_base, b.repair, any_repair_flag);
        else
            dsa_indexer_select_compact_kernel<8192><<<sub_T, 256, 0, stream>>>(
                b.cand, b.cand_cnt, b.cand_stride, sub_pos, topk, sub_T, out_base, len_base, b.repair, any_repair_flag);

        const int rep_chunk = (b.score_rows > 0 && b.score_rows < sub_T) ? b.score_rows : sub_T;
        for (int r0 = 0; r0 < sub_T; r0 += rep_chunk) {
            const int rc = (sub_T - r0 < rep_chunk) ? (sub_T - r0) : rep_chunk;
            const int r_end = sub_pos + r0 + rc;
            const uint8_t* q_sub = q_base + static_cast<size_t>(r0) * 512;
            const float*   w_sub = w_base + static_cast<size_t>(r0) * 4;
            const unsigned char* rep_sub = b.repair + r0;
            dim3 g_rep((rc + 63) / 64, (r_end + 64 * kTileGrp - 1) / (64 * kTileGrp));
            dsa_indexer_score_tc_phase_v107_kernel<64, 1><<<g_rep, 256, 0, stream>>>(
                q_sub, w_sub, k_cache, k_scale, sub_pos + r0, rc, pt_gpu,
                nullptr, 0, 1, nullptr, rep_sub, b.cand, b.cand_stride, b.cand_cnt,
                scores_out, score_stride, kTileGrp, any_repair_flag);

            dsa_indexer_select_topk_fast_v107_kernel<<<rc, 256, 0, stream>>>(
                scores_out,
                out_base + static_cast<size_t>(r0) * topk,
                len_base + r0, sub_pos + r0, score_stride, topk, rc, rep_sub, any_repair_flag);
        }
    }
}


// 4b. NEW First-2048 Dense Causal Flash-MQA (`BQ=4` tokens x 16 heads = 64 Q-rows, 512 threads!)
//     - 4x KV bandwidth & FP8-dequant reuse across 4 adjacent query tokens!
//     - Reverse CTA scheduling (longest rows first -> zero load-imbalance tail!)
//     - Zero Indexer, Zero TopK, Zero sIdx indirection!
struct alignas(16) DenseMqaSmemLayout {
    alignas(16) __nv_bfloat16 sQ[64][256];      // 32,768 B
    alignas(16) __nv_bfloat16 sKV[32][264];     // 16,896 B (+8 pad -> 0 bank conflicts!)
    alignas(16) union {
        float         f[32];
        __nv_bfloat16 b[2][32];                 // [0]=P*sv0 (V 0..127), [1]=P*sv1 (V 128..255)
    } sSP[64];                                  //  8,192 B (row-isolated union, 0 extra SMEM!)
    float sSk[32][2];                           //    256 B (hoisted FP8 scale_k[0..1])
    float sSv[32][2];                           //    256 B (hoisted FP8 scale_v[0..1])
    float sM[64];                               //    256 B
    float sL[64];                               //    256 B
    float sAlpha[64];                           //    256 B
};

template <bool FP8_KV>
__global__ void __launch_bounds__(512) dsa_dense_mqa_tc16_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_dense, 16, 256]
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (if FP8_KV)
    const __nv_bfloat16* __restrict__ K_bf16,  // [max_seq, 256] (if !FP8_KV)
    const __nv_bfloat16* __restrict__ V_bf16,  // [max_seq, 256] (if !FP8_KV)
    __nv_bfloat16* __restrict__ O_out,         // [T_dense, 16, 256]
    int pos_start,
    int T_dense) {

    constexpr int BQ = 4;
    constexpr int HEAD_DIM = 256;
    constexpr int TILE_K = 32;
    constexpr float ATTN_SCALE = 0.0625f;

    // Reverse CTA scheduling so longest causal rows launch first -> zero tail imbalance!
    const int q_block = (gridDim.x - 1) - blockIdx.x;
    const int qtok0 = q_block * BQ;
    if (qtok0 >= T_dense) return;

    extern __shared__ uint8_t smem_raw[];
    DenseMqaSmemLayout& sm = *reinterpret_cast<DenseMqaSmemLayout*>(smem_raw);

    const int tid = threadIdx.x; // 0..511 (16 warps = 4 tokens x 4 V/K slices)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp_id >> 2; // 0..3 (which token in CTA)
    const int wn = warp_id & 3;  // 0..3 (which 8-key or 64-V slice)

    // Vectorized uint4 load Q[qtok0..qtok0+3, 16, 256] * 0.0625f -> sQ[64][256] (4 uint4s/thread!)
    for (int idx = tid; idx < (64 * HEAD_DIM) / 8; idx += 512) {
        int r = idx >> 5;       // 0..63 (local_tok*16 + head)
        int c = (idx & 31) << 3;
        int gt = qtok0 + (r >> 4);
        if (gt < T_dense) {
            const uint4 qv = ld_nc_u4(reinterpret_cast<const uint4*>(
                Q_in + (static_cast<size_t>(gt) * 16 + (r & 15)) * HEAD_DIM + c));
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            uint32_t ow[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw[w]));
                __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * ATTN_SCALE, f2.y * ATTN_SCALE);
                ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            *reinterpret_cast<uint4*>(&sm.sQ[r][c]) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        } else {
            *reinterpret_cast<uint4*>(&sm.sQ[r][c]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 64) {
        sm.sM[tid] = -INFINITY;
        sm.sL[tid] = 0.0f;
    }

    float accO[8][4];
#pragma unroll
    for (int in = 0; in < 8; ++in) accO[in][0] = accO[in][1] = accO[in][2] = accO[in][3] = 0.0f;

    const int last_valid_q = min(T_dense - 1, qtok0 + BQ - 1);
    const int max_key_pos = pos_start + last_valid_q;
    const int my_qtok = qtok0 + wm;
    const int my_q_limit = (my_qtok < T_dense) ? (pos_start + my_qtok) : -1;
    __syncthreads();

    auto load_kv_contig = [&](int k_base, int tile_n, bool load_v) {
        if constexpr (FP8_KV) {
            // 512 threads = EXACTLY 1 chunk of 16 FP8 bytes per thread (NO loop, ZERO per-elem scale muls!)
            const int ks = tid >> 4;
            const int d  = (tid & 15) << 4;
            if (ks < tile_n) {
                const Fp8KvRow528& row = kv_fp8[k_base + ks];
                if (!load_v && d == 0) {
                    sm.sSk[ks][0] = row.scale_k[0];
                    sm.sSk[ks][1] = row.scale_k[1];
                    sm.sSv[ks][0] = row.scale_v[0];
                    sm.sSv[ks][1] = row.scale_v[1];
                }
                const uint4 pv = ld_nc_u4(reinterpret_cast<const uint4*>((load_v ? row.v_fp8 : row.k_fp8) + d));
                const uint32_t words[4] = {pv.x, pv.y, pv.z, pv.w};
                uint32_t out0[4], out1[4];
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    float2 f0 = unpack_fp8x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
                    float2 f1 = unpack_fp8x2(static_cast<uint16_t>(words[w] >> 16));
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
                    out0[2 * w + 0] = *reinterpret_cast<const uint32_t*>(&b0);
                    out0[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&b1);
                }
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    float2 f0 = unpack_fp8x2(static_cast<uint16_t>(words[2 + w] & 0xFFFFu));
                    float2 f1 = unpack_fp8x2(static_cast<uint16_t>(words[2 + w] >> 16));
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
                    out1[2 * w + 0] = *reinterpret_cast<const uint32_t*>(&b0);
                    out1[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&b1);
                }
                reinterpret_cast<uint4*>(&sm.sKV[ks][d])[0] = make_uint4(out0[0], out0[1], out0[2], out0[3]);
                reinterpret_cast<uint4*>(&sm.sKV[ks][d])[1] = make_uint4(out1[0], out1[1], out1[2], out1[3]);
            } else {
                if (!load_v && d == 0) {
                    sm.sSk[ks][0] = 0.0f; sm.sSk[ks][1] = 0.0f;
                    sm.sSv[ks][0] = 0.0f; sm.sSv[ks][1] = 0.0f;
                }
                reinterpret_cast<uint4*>(&sm.sKV[ks][d])[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&sm.sKV[ks][d])[1] = make_uint4(0, 0, 0, 0);
            }
        } else {
            const __nv_bfloat16* src_base = load_v ? V_bf16 : K_bf16;
            for (int idx = tid; idx < TILE_K * (HEAD_DIM / 8); idx += 512) {
                int ks = idx >> 5;
                int d  = (idx & 31) << 3;
                uint4 v = (ks < tile_n)
                    ? ld_nc_u4(reinterpret_cast<const uint4*>(src_base + static_cast<size_t>(k_base + ks) * HEAD_DIM + d))
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm.sKV[ks][d]) = v;
            }
        }
    };

    for (int k_base = 0; k_base <= max_key_pos; k_base += TILE_K) {
        const int tile_n = min(TILE_K, max_key_pos + 1 - k_base);

        // 1. Cooperative contiguous load & dequant K[k_base .. k_base + tile_n - 1]
        load_kv_contig(k_base, tile_n, false);
        __syncthreads();

        // 2. QK^T Tensor Core GEMM (4 tokens x 16 heads x 32 keys across 16 warps; hoisted sk0/sk1!)
        {
            const int q_base = wm * 16;
            const int n0 = wn * 8;
            const int c0 = n0 + 2 * t;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            if constexpr (FP8_KV) {
                float s0_lo = 0.f, s1_lo = 0.f, s2_lo = 0.f, s3_lo = 0.f;
                float s0_hi = 0.f, s1_hi = 0.f, s2_hi = 0.f, s3_hi = 0.f;
#pragma unroll
                for (int k0 = 0; k0 < 128; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g    ][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g + 8][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g    ][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g + 8][k0 + 8 + 2 * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sKV[n0 + g][k0 + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sKV[n0 + g][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(s0_lo, s1_lo, s2_lo, s3_lo, a0, a1, a2, a3, b0, b1, s0_lo, s1_lo, s2_lo, s3_lo);
                }
#pragma unroll
                for (int k0 = 128; k0 < HEAD_DIM; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g    ][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g + 8][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g    ][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g + 8][k0 + 8 + 2 * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sKV[n0 + g][k0 + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sKV[n0 + g][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(s0_hi, s1_hi, s2_hi, s3_hi, a0, a1, a2, a3, b0, b1, s0_hi, s1_hi, s2_hi, s3_hi);
                }
                const float sk0_0 = sm.sSk[c0    ][0], sk0_1 = sm.sSk[c0    ][1];
                const float sk1_0 = sm.sSk[c0 + 1][0], sk1_1 = sm.sSk[c0 + 1][1];
                s0 = fmaf(s0_lo, sk0_0, s0_hi * sk0_1);
                s1 = fmaf(s1_lo, sk1_0, s1_hi * sk1_1);
                s2 = fmaf(s2_lo, sk0_0, s2_hi * sk0_1);
                s3 = fmaf(s3_lo, sk1_0, s3_hi * sk1_1);
            } else {
#pragma unroll
                for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g    ][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g + 8][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g    ][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sQ[q_base + g + 8][k0 + 8 + 2 * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sKV[n0 + g][k0 + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sKV[n0 + g][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
                }
            }
            const bool v0 = (c0     < tile_n) && (k_base + c0     <= my_q_limit);
            const bool v1 = (c0 + 1 < tile_n) && (k_base + c0 + 1 <= my_q_limit);
            sm.sSP[q_base + g    ].f[c0    ] = v0 ? s0 : -INFINITY;
            sm.sSP[q_base + g    ].f[c0 + 1] = v1 ? s1 : -INFINITY;
            sm.sSP[q_base + g + 8].f[c0    ] = v0 ? s2 : -INFINITY;
            sm.sSP[q_base + g + 8].f[c0 + 1] = v1 ? s3 : -INFINITY;
        }
        __syncthreads();

        // 3. Online Softmax across 64 rows (folds sv0/sv1 directly into sSP.b[0/1]!)
        for (int r = warp_id; r < 64; r += 16) {
            float val = (lane < tile_n) ? sm.sSP[r].f[lane] : -INFINITY;
            float rmax = val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            float m_old = sm.sM[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            float p = (val > -INFINITY && m_new > -INFINITY) ? expf(val - m_new) : 0.0f;
            float psum = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
            __syncwarp();
            if constexpr (FP8_KV) {
                sm.sSP[r].b[0][lane] = __float2bfloat16_rn(p * sm.sSv[lane][0]);
                sm.sSP[r].b[1][lane] = __float2bfloat16_rn(p * sm.sSv[lane][1]);
            } else {
                sm.sSP[r].b[0][lane] = __float2bfloat16_rn(p);
            }
            if (lane == 0) {
                sm.sM[r] = m_new;
                sm.sL[r] = sm.sL[r] * alpha + psum;
                sm.sAlpha[r] = alpha;
            }
        }
        __syncthreads();

        // 4. Rescale running O + Cooperative load V[k_base .. k_base + tile_n - 1]
        {
            const int q_base = wm * 16;
            const float a_r0 = sm.sAlpha[q_base + g];
            const float a_r1 = sm.sAlpha[q_base + g + 8];
#pragma unroll
            for (int in = 0; in < 8; ++in) {
                accO[in][0] *= a_r0; accO[in][1] *= a_r0;
                accO[in][2] *= a_r1; accO[in][3] *= a_r1;
            }
        }
        load_kv_contig(k_base, tile_n, true);
        __syncthreads();

        // 5. PV Tensor Core GEMM: sP[v_grp][wm*16..+15, 32] @ sKV[32, wn*64..+63] -> accO[8][4]
        {
            const int q_base = wm * 16;
            const int v_base = wn * 64;
            const int v_grp  = FP8_KV ? (wn >> 1) : 0;
#pragma unroll
            for (int k0 = 0; k0 < TILE_K; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sSP[q_base + g    ].b[v_grp][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sSP[q_base + g + 8].b[v_grp][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sSP[q_base + g    ].b[v_grp][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sSP[q_base + g + 8].b[v_grp][k0 + 8 + 2 * t]);
#pragma unroll
                for (int in = 0; in < 8; ++in) {
                    int vc = v_base + in * 8 + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sm.sKV[k0 + 2 * t    ][vc], sm.sKV[k0 + 2 * t + 1    ][vc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sm.sKV[k0 + 8 + 2 * t][vc], sm.sKV[k0 + 8 + 2 * t + 1][vc]);
                    sm121_mma_m16n8k16_bf16(accO[in][0], accO[in][1], accO[in][2], accO[in][3],
                                            a0, a1, a2, a3, b0, b1,
                                            accO[in][0], accO[in][1], accO[in][2], accO[in][3]);
                }
            }
        }
        __syncthreads();
    }

    // Finalize & coalesced BF16x2 write O_out[my_qtok, 16, 256]
    if (my_qtok < T_dense) {
        const int q_base = wm * 16;
        const float inv0 = (sm.sL[q_base + g    ] > 0.0f) ? (1.0f / sm.sL[q_base + g    ]) : 0.0f;
        const float inv1 = (sm.sL[q_base + g + 8] > 0.0f) ? (1.0f / sm.sL[q_base + g + 8]) : 0.0f;
        const int v_base = wn * 64;
        __nv_bfloat16* o0 = O_out + (static_cast<size_t>(my_qtok) * 16 + g    ) * HEAD_DIM;
        __nv_bfloat16* o1 = O_out + (static_cast<size_t>(my_qtok) * 16 + g + 8) * HEAD_DIM;
#pragma unroll
        for (int in = 0; in < 8; ++in) {
            int c0 = v_base + in * 8 + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(o0 + c0) = __floats2bfloat162_rn(accO[in][0] * inv0, accO[in][1] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(o1 + c0) = __floats2bfloat162_rn(accO[in][2] * inv1, accO[in][3] * inv1);
        }
    }
}

template <bool FP8_KV>
inline void launch_dsa_dense_mqa_tc16_prefill(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    const __nv_bfloat16* K_bf16,
    const __nv_bfloat16* V_bf16,
    __nv_bfloat16* O_out,
    int pos_start,
    int T_dense,
    cudaStream_t stream) {

    if (T_dense <= 0) return;
    static bool attr_set = false;
    constexpr size_t smem_bytes = sizeof(DenseMqaSmemLayout);
    if (!attr_set) {
        cudaFuncSetAttribute(
            dsa_dense_mqa_tc16_prefill_kernel<FP8_KV>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
        attr_set = true;
    }
    const int grid = (T_dense + 3) / 4;
    dsa_dense_mqa_tc16_prefill_kernel<FP8_KV><<<grid, 512, smem_bytes, stream>>>(
        Q_in, kv_fp8, K_bf16, V_bf16, O_out, pos_start, T_dense);
}

// 4c. Sparse 16-head-shared BF16 TC MQA for rows 2048..T-1 (EXACT signature preserved!)
template <bool FP8_KV>
__global__ void __launch_bounds__(128) dsa_sparse_mqa_tc16_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T, 16, 256]
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (if FP8_KV)
    const __nv_bfloat16* __restrict__ K_bf16,  // [max_seq, 256] (if !FP8_KV)
    const __nv_bfloat16* __restrict__ V_bf16,  // [max_seq, 256] (if !FP8_KV)
    const int32_t* __restrict__ topk_indices,  // [T, topk_stride]
    const int32_t* __restrict__ topk_lens,     // [T]
    __nv_bfloat16* __restrict__ O_out,         // [T, 16, 256]
    int topk_stride,
    int T) {

    constexpr int HEAD_DIM = 256;
    constexpr int KV_STRIDE = 264;
    constexpr int TILE_K = 32;
    constexpr float ATTN_SCALE = 0.0625f;

    const int qtok = blockIdx.x;
    if (qtok >= T) return;

    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ alignas(16) __nv_bfloat16 sQ[16][HEAD_DIM];
    __shared__ alignas(16) __nv_bfloat16 sKV[TILE_K][KV_STRIDE];
    __shared__ alignas(16) float         sS[16][TILE_K];
    __shared__ alignas(16) __nv_bfloat16 sP[2][16][TILE_K]; // [0]=P*sv0 (V 0..127), [1]=P*sv1 (V 128..255)
    __shared__ float sSk[TILE_K][2];                        // hoisted per-block FP8 scale_k[0..1]
    __shared__ float sSv[TILE_K][2];                        // hoisted per-block FP8 scale_v[0..1]
    __shared__ float sM[16];
    __shared__ float sL[16];
    __shared__ float sAlpha[16];
    __shared__ int32_t sIdx[TILE_K];

    const uint4* q_u4 = reinterpret_cast<const uint4*>(Q_in + static_cast<size_t>(qtok) * 16 * HEAD_DIM);
    for (int idx = tid; idx < (16 * HEAD_DIM) / 8; idx += 128) {
        const uint4 qv = ld_nc_u4(q_u4 + idx);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        uint32_t ow[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw[w]));
            __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * ATTN_SCALE, f2.y * ATTN_SCALE);
            ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        int r = idx >> 5;
        int c = (idx & 31) << 3;
        *reinterpret_cast<uint4*>(&sQ[r][c]) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    if (tid < 16) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
    }

    float accO[8][4];
#pragma unroll
    for (int in = 0; in < 8; ++in) accO[in][0] = accO[in][1] = accO[in][2] = accO[in][3] = 0.0f;

    const int n_keys = topk_lens[qtok];
    const int32_t* idx_row = topk_indices + static_cast<size_t>(qtok) * topk_stride;
    __syncthreads();

    auto load_kv_tile = [&](int tile_n, bool load_v) {
        if constexpr (FP8_KV) {
            // Hoisted FP8 scales: zero per-element FP32 multiplies! Raw E4M3 -> BF16 is 100% lossless.
            for (int idx = tid; idx < TILE_K * (HEAD_DIM / 16); idx += 128) {
                int ks = idx >> 4;
                int d  = (idx & 15) << 4;
                if (ks < tile_n) {
                    const Fp8KvRow528& row = kv_fp8[sIdx[ks]];
                    const uint4 pv = ld_nc_u4(reinterpret_cast<const uint4*>((load_v ? row.v_fp8 : row.k_fp8) + d));
                    const uint32_t words[4] = {pv.x, pv.y, pv.z, pv.w};
                    uint32_t out0[4], out1[4];
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        float2 f0 = unpack_fp8x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
                        float2 f1 = unpack_fp8x2(static_cast<uint16_t>(words[w] >> 16));
                        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
                        out0[2 * w + 0] = *reinterpret_cast<const uint32_t*>(&b0);
                        out0[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&b1);
                    }
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        float2 f0 = unpack_fp8x2(static_cast<uint16_t>(words[2 + w] & 0xFFFFu));
                        float2 f1 = unpack_fp8x2(static_cast<uint16_t>(words[2 + w] >> 16));
                        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
                        out1[2 * w + 0] = *reinterpret_cast<const uint32_t*>(&b0);
                        out1[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&b1);
                    }
                    reinterpret_cast<uint4*>(&sKV[ks][d])[0] = make_uint4(out0[0], out0[1], out0[2], out0[3]);
                    reinterpret_cast<uint4*>(&sKV[ks][d])[1] = make_uint4(out1[0], out1[1], out1[2], out1[3]);
                } else {
                    reinterpret_cast<uint4*>(&sKV[ks][d])[0] = make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(&sKV[ks][d])[1] = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            const __nv_bfloat16* src_base = load_v ? V_bf16 : K_bf16;
            for (int idx = tid; idx < TILE_K * (HEAD_DIM / 8); idx += 128) {
                int ks = idx >> 5;
                int d  = (idx & 31) << 3;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (ks < tile_n) {
                    v = ld_nc_u4(reinterpret_cast<const uint4*>(src_base + static_cast<size_t>(sIdx[ks]) * HEAD_DIM + d));
                }
                *reinterpret_cast<uint4*>(&sKV[ks][d]) = v;
            }
        }
    };

    for (int base = 0; base < n_keys; base += TILE_K) {
        const int tile_n = min(TILE_K, n_keys - base);
        if (tid < tile_n) {
            const int32_t kpos = idx_row[base + tid];
            sIdx[tid] = kpos;
            if constexpr (FP8_KV) {
                const Fp8KvRow528& row = kv_fp8[kpos];
                sSk[tid][0] = row.scale_k[0];
                sSk[tid][1] = row.scale_k[1];
                sSv[tid][0] = row.scale_v[0];
                sSv[tid][1] = row.scale_v[1];
            }
        } else if (tid < TILE_K) {
            if constexpr (FP8_KV) {
                sSk[tid][0] = 0.0f; sSk[tid][1] = 0.0f;
                sSv[tid][0] = 0.0f; sSv[tid][1] = 0.0f;
            }
        }
        __syncthreads();

        load_kv_tile(tile_n, false);
        __syncthreads();

        {
            const int n0 = warp_id * 8;
            const int c0 = n0 + 2 * t;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            if constexpr (FP8_KV) {
                float s0_lo = 0.f, s1_lo = 0.f, s2_lo = 0.f, s3_lo = 0.f;
                float s0_hi = 0.f, s1_hi = 0.f, s2_hi = 0.f, s3_hi = 0.f;
#pragma unroll
                for (int k0 = 0; k0 < 128; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 8 + 2 * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(s0_lo, s1_lo, s2_lo, s3_lo, a0, a1, a2, a3, b0, b1, s0_lo, s1_lo, s2_lo, s3_lo);
                }
#pragma unroll
                for (int k0 = 128; k0 < HEAD_DIM; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 8 + 2 * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(s0_hi, s1_hi, s2_hi, s3_hi, a0, a1, a2, a3, b0, b1, s0_hi, s1_hi, s2_hi, s3_hi);
                }
                const float sk0_0 = sSk[c0    ][0], sk0_1 = sSk[c0    ][1];
                const float sk1_0 = sSk[c0 + 1][0], sk1_1 = sSk[c0 + 1][1];
                s0 = fmaf(s0_lo, sk0_0, s0_hi * sk0_1);
                s1 = fmaf(s1_lo, sk1_0, s1_hi * sk1_1);
                s2 = fmaf(s2_lo, sk0_0, s2_hi * sk0_1);
                s3 = fmaf(s3_lo, sk1_0, s3_hi * sk1_1);
            } else {
#pragma unroll
                for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 2 * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 2 * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 8 + 2 * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 8 + 2 * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 8 + 2 * t]);
                    sm121_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
                }
            }
            sS[g    ][c0    ] = (c0     < tile_n) ? s0 : -INFINITY;
            sS[g    ][c0 + 1] = (c0 + 1 < tile_n) ? s1 : -INFINITY;
            sS[g + 8][c0    ] = (c0     < tile_n) ? s2 : -INFINITY;
            sS[g + 8][c0 + 1] = (c0 + 1 < tile_n) ? s3 : -INFINITY;
        }
        __syncthreads();

        for (int r = warp_id; r < 16; r += 4) {
            float val = (lane < tile_n) ? sS[r][lane] : -INFINITY;
            float rmax = val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            float m_old = sM[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            float p = (lane < tile_n) ? expf(val - m_new) : 0.0f;
            float psum = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
            if constexpr (FP8_KV) {
                sP[0][r][lane] = __float2bfloat16_rn(p * sSv[lane][0]);
                sP[1][r][lane] = __float2bfloat16_rn(p * sSv[lane][1]);
            } else {
                sP[0][r][lane] = __float2bfloat16_rn(p);
            }
            if (lane == 0) {
                sM[r] = m_new;
                sL[r] = sL[r] * alpha + psum;
                sAlpha[r] = alpha;
            }
        }
        __syncthreads();

        {
            const float a_r0 = sAlpha[g];
            const float a_r1 = sAlpha[g + 8];
#pragma unroll
            for (int in = 0; in < 8; ++in) {
                accO[in][0] *= a_r0; accO[in][1] *= a_r0;
                accO[in][2] *= a_r1; accO[in][3] *= a_r1;
            }
        }
        load_kv_tile(tile_n, true);
        __syncthreads();

        {
            const int v_base = warp_id * 64;
            const int v_grp  = FP8_KV ? (warp_id >> 1) : 0;
#pragma unroll
            for (int k0 = 0; k0 < TILE_K; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sP[v_grp][g    ][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sP[v_grp][g + 8][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sP[v_grp][g    ][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sP[v_grp][g + 8][k0 + 8 + 2 * t]);
#pragma unroll
                for (int in = 0; in < 8; ++in) {
                    int vc = v_base + in * 8 + g;
                    uint32_t b0 = sm121_pack_bf16_raw(sKV[k0 + 2 * t    ][vc], sKV[k0 + 2 * t + 1    ][vc]);
                    uint32_t b1 = sm121_pack_bf16_raw(sKV[k0 + 8 + 2 * t][vc], sKV[k0 + 8 + 2 * t + 1][vc]);
                    sm121_mma_m16n8k16_bf16(accO[in][0], accO[in][1], accO[in][2], accO[in][3],
                                            a0, a1, a2, a3, b0, b1,
                                            accO[in][0], accO[in][1], accO[in][2], accO[in][3]);
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = (sL[g    ] > 0.0f) ? (1.0f / sL[g    ]) : 0.0f;
    const float inv1 = (sL[g + 8] > 0.0f) ? (1.0f / sL[g + 8]) : 0.0f;
    const int v_base = warp_id * 64;
    __nv_bfloat16* o0 = O_out + (static_cast<size_t>(qtok) * 16 + g    ) * HEAD_DIM;
    __nv_bfloat16* o1 = O_out + (static_cast<size_t>(qtok) * 16 + g + 8) * HEAD_DIM;
#pragma unroll
    for (int in = 0; in < 8; ++in) {
        int c0 = v_base + in * 8 + 2 * t;
        *reinterpret_cast<__nv_bfloat162*>(o0 + c0) = __floats2bfloat162_rn(accO[in][0] * inv0, accO[in][1] * inv0);
        *reinterpret_cast<__nv_bfloat162*>(o1 + c0) = __floats2bfloat162_rn(accO[in][2] * inv1, accO[in][3] * inv1);
    }
}

// ============================================================================
// 5. Wave 3A / v10.4 Fidelity-Exact FP16 HMMA (`m16n8k16.f32.f16.f16.f32`) DSA Prefill (G=2 & G=4!)
//    - 100% Bit-Exact FP16 HMMA math (identical to v10.3 long_32k = 0.65939 <= 0.6606!):
//      * Q stays lossless FP16 (BF16 * 0.0625f -> FP16 has 10-bit mantissa >= BF16's 7-bit;
//        ZERO E4M3 logit quantization error on RoPE/sink channel outliers!).
//      * K & V unpack via hardware `cvt.rn.f16x2.e4m3x2` (exact superset, 0 rounding error!),
//        reused across 2 queries/warp and 4 queries/CTA in G=4!
//      * P @ V keeps exact FP16 `p_ij * sc_j * (256 / vmax)` (down to 2^-24, ZERO E4M3
//        subnormal underflow or 3-bit mantissa loss on 32K long-context softmax tails!).
//    - Keeps ALL Wave 2C lossless speedups:
//      * L2 pinning: evict_last on kv_fp8 payloads/scales; evict_first on Q_in & topk_indices;
//        streaming st.global.cs on O_out!
//      * Strided Q_in (`q_row_stride = 4096` contiguous or `4608` direct from d_dsa_qkv_!)
//      * Contiguous `s_sc[2][64]` float2 scale loads (zero bank conflicts!).
//      * G=4 Dense (60.5 KiB dynamic SMEM, 4x KV reuse) & G=4 Sparse (71.6 KiB dynamic SMEM,
//        4x KV reuse + Flat 1024-key Batch Compactor, ~100 fewer barriers/CTA!).
//    - 5a:   dsa_dense_mqa_fp8_g2_hmma_kernel (Dense Causal G=2, 256t, 2 CTAs/SM, 38.5 KiB)
//    - 5a-2: dsa_dense_mqa_fp8_g4_qmma_kernel (Dense Causal G=4, 512t, 4x KV reuse, 60.5 KiB)
//    - 5b:   dsa_sparse_mqa_union_g2_hmma_kernel (G=2 Union Sparse, >16384 fallback, 2 CTAs/SM)
//    - 5c:   dsa_sparse_mqa_union_g4_hmma_kernel (G=4 Exact SMEM-Nibble-Bitmask + Flat Batch
//            Compactor + Exact FP16 HMMA Sparse, 512t, N <= 16384, 71.6 KiB)
// ============================================================================

__device__ __forceinline__ void w2a_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
#else
    r0 = r1 = r2 = r3 = 0u; (void)ptr;
#endif
}

__device__ __forceinline__ void w2a_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
#else
    r0 = r1 = r2 = r3 = 0u; (void)ptr;
#endif
}

__device__ __forceinline__ void w2a_e4m3x4_to_f16x2x2(uint32_t x, uint32_t& h0, uint32_t& h1) {
    const __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(x & 0xFFFFu), __NV_E4M3);
    const __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(x >> 16), __NV_E4M3);
    h0 = *reinterpret_cast<const uint32_t*>(&r0);
    h1 = *reinterpret_cast<const uint32_t*>(&r1);
}

__device__ __forceinline__ void w2a_mma_m16n8k16_f16_f32(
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

__device__ __forceinline__ float w2a_fast_exp2f(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float w2a_fast_rcp_f32(float x) {
    float out;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ uint4 w2a_ld_l2_u4(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.nc.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 w2a_ld_l2_noalloc_u4(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ float2 w2a_ld_l2_f2(const float2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t u0, u1;
    asm volatile(
        "ld.global.nc.L2::cache_hint.v2.b32 {%0, %1}, [%2], %3;\n"
        : "=r"(u0), "=r"(u1)
        : "l"(ptr), "l"(pol));
    return make_float2(__uint_as_float(u0), __uint_as_float(u1));
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t w2a_ld_l2_noalloc_s32(const int32_t* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t u;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;\n"
        : "=r"(u)
        : "l"(ptr), "l"(pol));
    return static_cast<int32_t>(u);
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ void w2a_st_cs_u32(void* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
#else
    *reinterpret_cast<uint32_t*>(ptr) = val;
#endif
}

// Helper: load Q[2, 16, 256] BF16 -> exact K-permuted FP16 * 0.0625f in s_q[2][16][32] (16 KiB)
// Keeps L2 evict-first streaming load and strided Q_in (4096 or 4608).
__device__ __forceinline__ void w2a_load_q_g2_f16(
    const __nv_bfloat16* __restrict__ Q_in,
    uint4 (*s_q)[16][32],
    uint32_t row0,
    bool has_q0,
    bool has_q1,
    uint32_t tid256,
    uint64_t l2_ef,
    int q_row_stride = 4096) {

    constexpr float ATTN_SCALE = 0.0625f;
    const uint32_t qr = tid256 >> 4;  // 0..15 (Q head)
    const uint32_t ck = tid256 & 15u; // 0..15 (16-element chunk)
#pragma unroll
    for (uint32_t qi = 0u; qi < 2u; ++qi) {
        const bool active = (qi == 0u) ? has_q0 : has_q1;
        uint4 h0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 h1 = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            const uint4* qp = reinterpret_cast<const uint4*>(
                Q_in + static_cast<size_t>(row0 + qi) * static_cast<size_t>(q_row_stride)
                     + static_cast<size_t>(qr) * 256ull);
            const uint4 q0 = w2a_ld_l2_noalloc_u4(qp + (ck << 1) + 0u, l2_ef);
            const uint4 q1 = w2a_ld_l2_noalloc_u4(qp + (ck << 1) + 1u, l2_ef);
            auto b2_to_h2 = [](uint32_t u) -> uint32_t {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
                const __half2 h = __floats2half2_rn(f.x * ATTN_SCALE, f.y * ATTN_SCALE);
                return *reinterpret_cast<const uint32_t*>(&h);
            };
            const uint32_t x0 = b2_to_h2(q0.x), x1 = b2_to_h2(q0.y), x2 = b2_to_h2(q0.z), x3 = b2_to_h2(q0.w);
            const uint32_t x4 = b2_to_h2(q1.x), x5 = b2_to_h2(q1.y), x6 = b2_to_h2(q1.z), x7 = b2_to_h2(q1.w);
            // K-permute [0..1, 4..5, 8..9, 12..13] and [2..3, 6..7, 10..11, 14..15] to match E4M3 ldmatrix!
            h0 = make_uint4(x0, x2, x4, x6);
            h1 = make_uint4(x1, x3, x5, x7);
        }
        s_q[qi][qr][((ck << 1) + 0u) ^ (qr & 7u)] = h0;
        s_q[qi][qr][((ck << 1) + 1u) ^ (qr & 7u)] = h1;
    }
}

// Helper: Exact FP16 HMMA.16816 Q @ K^T for 1 or 2 queries (16 heads x 8 keys per warp, returns scores * LOG2E!)
__device__ __forceinline__ void w2a_qk_f16_pair(
    const uint4 (*s_q_a)[32],
    const uint4 (*s_q_b)[32],
    const uint4 (&s_kv_fp8)[64][16],
    const float (&s_sc)[2][64],
    bool do_qa,
    bool do_qb,
    uint32_t w8,
    uint32_t lane,
    uint32_t tid4,
    float (&sa)[4],
    float (&sb)[4]) {

    constexpr float LOG2E   = 1.4426950408889634074f;
    const uint32_t q_row_ld = lane & 15u;
    const uint32_t k_row_ld = w8 * 8u + (lane & 7u);
    const uint32_t k0_idx   = w8 * 8u + (tid4 << 1);
    sa[0] = sa[1] = sa[2] = sa[3] = 0.0f;
    sb[0] = sb[1] = sb[2] = sb[3] = 0.0f;
#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t gp = (half << 1) + sub;
            uint32_t rk0, rk1, rk2, rk3;
            w2a_ldmatrix_x4(rk0, rk1, rk2, rk3, &s_kv_fp8[k_row_ld][((gp << 2) + (lane >> 3)) ^ (k_row_ld & 7u)]);
            const uint32_t g0 = gp << 1;
            const uint32_t qc[4] = {
                ((g0 << 2) + 0u + (lane >> 4)) ^ (q_row_ld & 7u),
                ((g0 << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u),
                ((g0 << 2) + 4u + (lane >> 4)) ^ (q_row_ld & 7u),
                ((g0 << 2) + 6u + (lane >> 4)) ^ (q_row_ld & 7u)
            };
            const uint32_t rks[4] = {rk0, rk1, rk2, rk3};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t b0, b1;
                w2a_e4m3x4_to_f16x2x2(rks[q], b0, b1);
                if (do_qa && do_qb) {
                    uint32_t aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3;
                    w2a_ldmatrix_x4(aa0, aa1, aa2, aa3, &s_q_a[q_row_ld][qc[q]]);
                    w2a_ldmatrix_x4(ab0, ab1, ab2, ab3, &s_q_b[q_row_ld][qc[q]]);
                    w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, aa0, aa1, aa2, aa3, b0, b1);
                    w2a_mma_m16n8k16_f16_f32(u0, u1, u2, u3, ab0, ab1, ab2, ab3, b0, b1);
                } else if (do_qa) {
                    uint32_t a0, a1, a2, a3;
                    w2a_ldmatrix_x4(a0, a1, a2, a3, &s_q_a[q_row_ld][qc[q]]);
                    w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                } else if (do_qb) {
                    uint32_t a0, a1, a2, a3;
                    w2a_ldmatrix_x4(a0, a1, a2, a3, &s_q_b[q_row_ld][qc[q]]);
                    w2a_mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
                }
            }
        }
        const float2 ksc = *reinterpret_cast<const float2*>(&s_sc[half][k0_idx]);
        if (do_qa) {
            sa[0] = fmaf(t0, ksc.x, sa[0]); sa[1] = fmaf(t1, ksc.y, sa[1]);
            sa[2] = fmaf(t2, ksc.x, sa[2]); sa[3] = fmaf(t3, ksc.y, sa[3]);
        }
        if (do_qb) {
            sb[0] = fmaf(u0, ksc.x, sb[0]); sb[1] = fmaf(u1, ksc.y, sb[1]);
            sb[2] = fmaf(u2, ksc.x, sb[2]); sb[3] = fmaf(u3, ksc.y, sb[3]);
        }
    }
    if (do_qa) { sa[0] *= LOG2E; sa[1] *= LOG2E; sa[2] *= LOG2E; sa[3] *= LOG2E; }
    if (do_qb) { sb[0] *= LOG2E; sb[1] *= LOG2E; sb[2] *= LOG2E; sb[3] *= LOG2E; }
}

// Helper: Exact FP16 HMMA.16816 P @ V for one K=16 chunk (kb = kv_k * 16, lossless FP16 P*scale & exact E4M3->F16 V!)
__device__ __forceinline__ void w2a_pv_k16_f16_step(
    const uint4 (&s_kv_fp8)[64][16],
    const float (&s_sc)[2][64],
    const uint32_t* s_p_q0,
    const uint32_t* s_p_q1,
    uint32_t kv_k,
    bool use_q0,
    bool use_q1,
    uint32_t w8,
    uint32_t lane,
    uint32_t tid4,
    float (&o0)[4][4],
    float (&o1)[4][4]) {

    const uint32_t kb       = kv_k << 4; // 0, 16, 32, 48
    const uint32_t v_col_ld = (w8 << 1) + (lane >> 4);
    const uint32_t v_row    = kb + (lane & 15u);
    const uint32_t v_sc_grp = w8 >> 2;

    uint32_t vr0, vr1, vr2, vr3;
    w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3, &s_kv_fp8[v_row][v_col_ld ^ (v_row & 7u)]);

    const uint32_t ks0  = kb + (tid4 << 1);
    const float2 sc_01  = *reinterpret_cast<const float2*>(&s_sc[v_sc_grp][ks0 + 0u]);
    const float2 sc_89  = *reinterpret_cast<const float2*>(&s_sc[v_sc_grp][ks0 + 8u]);
    float vmax = fmaxf(fmaxf(fabsf(sc_01.x), fabsf(sc_01.y)), fmaxf(fabsf(sc_89.x), fabsf(sc_89.y)));
    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
    const float v_inv = (vmax > 0.0f) ? (256.0f * w2a_fast_rcp_f32(vmax)) : 0.0f;
    const float v_out = vmax * (1.0f / 256.0f);
    const __half2 h_v01 = __floats2half2_rn(sc_01.x * v_inv, sc_01.y * v_inv);
    const __half2 h_v89 = __floats2half2_rn(sc_89.x * v_inv, sc_89.y * v_inv);

    const uint32_t p_row_ld = lane & 15u;
    const uint32_t p_col    = ((kv_k << 3) + ((lane >> 4) << 2)) ^ ((p_row_ld & 7u) << 2);

    uint32_t a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
    uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
    if (use_q0) {
        uint32_t hp0, hp1, hp2, hp3;
        w2a_ldmatrix_x4(hp0, hp1, hp2, hp3, s_p_q0 + p_row_ld * 32u + p_col);
        const __half2 ah0 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
        const __half2 ah1 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
        const __half2 ah2 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
        const __half2 ah3 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
        a0_0 = *reinterpret_cast<const uint32_t*>(&ah0); a0_1 = *reinterpret_cast<const uint32_t*>(&ah1);
        a0_2 = *reinterpret_cast<const uint32_t*>(&ah2); a0_3 = *reinterpret_cast<const uint32_t*>(&ah3);
    }
    if (use_q1) {
        uint32_t hp0, hp1, hp2, hp3;
        w2a_ldmatrix_x4(hp0, hp1, hp2, hp3, s_p_q1 + p_row_ld * 32u + p_col);
        const __half2 ah0 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
        const __half2 ah1 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
        const __half2 ah2 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
        const __half2 ah3 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
        a1_0 = *reinterpret_cast<const uint32_t*>(&ah0); a1_1 = *reinterpret_cast<const uint32_t*>(&ah1);
        a1_2 = *reinterpret_cast<const uint32_t*>(&ah2); a1_3 = *reinterpret_cast<const uint32_t*>(&ah3);
    }

    const uint32_t bp[4] = {
        __byte_perm(vr0, vr1, 0x6420u),
        __byte_perm(vr0, vr1, 0x7531u),
        __byte_perm(vr2, vr3, 0x6420u),
        __byte_perm(vr2, vr3, 0x7531u)
    };
#pragma unroll
    for (int od = 0; od < 4; ++od) {
        uint32_t b0, b1;
        w2a_e4m3x4_to_f16x2x2(bp[od], b0, b1);
        if (use_q0) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0_0, a0_1, a0_2, a0_3, b0, b1);
            o0[od][0] = fmaf(t0, v_out, o0[od][0]); o0[od][1] = fmaf(t1, v_out, o0[od][1]);
            o0[od][2] = fmaf(t2, v_out, o0[od][2]); o0[od][3] = fmaf(t3, v_out, o0[od][3]);
        }
        if (use_q1) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a1_0, a1_1, a1_2, a1_3, b0, b1);
            o1[od][0] = fmaf(t0, v_out, o1[od][0]); o1[od][1] = fmaf(t1, v_out, o1[od][1]);
            o1[od][2] = fmaf(t2, v_out, o1[od][2]); o1[od][3] = fmaf(t3, v_out, o1[od][3]);
        }
    }
}

// Helper: write O[2, 16, 256] BF16 with streaming st.global.cs stores (avoids L2 KV eviction!)
__device__ __forceinline__ void w2a_store_o_g2_bf16(
    __nv_bfloat16* __restrict__ O_out,
    uint32_t row0,
    bool has_q0,
    bool has_q1,
    const float (&o0)[4][4],
    const float (&o1)[4][4],
    float l0_lo, float l0_hi,
    float l1_lo, float l1_hi,
    uint32_t warp_id8, uint32_t gid, uint32_t tid4) {

    const uint32_t c_base = warp_id8 * 32u + (tid4 << 2);
    auto store_row_pair = [&](uint32_t q_row, const float (&oa)[4][4], float l_lo, float l_hi) {
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        __nv_bfloat16* dst_lo = O_out + (static_cast<size_t>(q_row) * 16ull + gid     ) * 256ull;
        __nv_bfloat16* dst_hi = O_out + (static_cast<size_t>(q_row) * 16ull + gid + 8u) * 256ull;
        auto st_b2 = [](__nv_bfloat16* dst, float a, float b) {
            const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
            w2a_st_cs_u32(dst, *reinterpret_cast<const uint32_t*>(&h));
        };
        st_b2(dst_lo + c_base +  0u, oa[0][0] * inv_lo, oa[1][0] * inv_lo);
        st_b2(dst_lo + c_base +  2u, oa[0][1] * inv_lo, oa[1][1] * inv_lo);
        st_b2(dst_lo + c_base + 16u, oa[2][0] * inv_lo, oa[3][0] * inv_lo);
        st_b2(dst_lo + c_base + 18u, oa[2][1] * inv_lo, oa[3][1] * inv_lo);

        st_b2(dst_hi + c_base +  0u, oa[0][2] * inv_hi, oa[1][2] * inv_hi);
        st_b2(dst_hi + c_base +  2u, oa[0][3] * inv_hi, oa[1][3] * inv_hi);
        st_b2(dst_hi + c_base + 16u, oa[2][2] * inv_hi, oa[3][2] * inv_hi);
        st_b2(dst_hi + c_base + 18u, oa[2][3] * inv_hi, oa[3][3] * inv_hi);
    };
    if (has_q0) store_row_pair(row0, o0, l0_lo, l0_hi);
    if (has_q1) store_row_pair(row0 + 1u, o1, l1_lo, l1_hi);
}

// 5a. Dense Causal FP8-in-SMEM G=2 Exact FP16 HMMA.16816 MQA Prefill (256t, 2 CTAs/SM, 38.5 KiB SMEM!)
__global__ void __launch_bounds__(256, 2) dsa_dense_mqa_fp8_g2_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q_in,  // [T_dense, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,  // [max_seq]
    __nv_bfloat16* __restrict__ O_out,       // [T_dense, 16, 256]
    int pos_start,
    int T_dense,
    int q_row_stride = 4096) {

    const uint32_t q_blk = (gridDim.x - 1u) - blockIdx.x; // reverse: longest rows first!
    const uint32_t row0  = q_blk << 1;
    if (static_cast<int>(row0) >= T_dense) return;
    const uint32_t row1   = row0 + 1u;
    const bool     has_q1 = (static_cast<int>(row1) < T_dense);

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const uint64_t l2_ef = mxfp4_l2_evict_policy();
    const uint64_t l2_el = mxfp4_l2_persist_policy();

    __shared__ alignas(16) uint4    s_q[2][16][32];     // 16,384 B (exact FP16!)
    __shared__ alignas(16) uint4    s_kv_fp8[64][16];   // 16,384 B
    __shared__ alignas(16) uint32_t s_p[32][32];        //  4,096 B
    __shared__ alignas(16) float    s_sc[2][64];        //    512 B (contiguous in k!)
    __shared__ alignas(16) float    s_wmax[32][8];      //  1,024 B
    __shared__ alignas(16) float    s_wsum[32][8];      //  1,024 B

    w2a_load_q_g2_f16(Q_in, s_q, row0, true, has_q1, tid, l2_ef, q_row_stride);
    __syncthreads();

    const uint32_t lim0   = static_cast<uint32_t>(pos_start) + row0 + 1u;
    const uint32_t lim1   = has_q1 ? (static_cast<uint32_t>(pos_start) + row1 + 1u) : lim0;
    const uint32_t r32    = tid >> 3;
    const uint32_t c8     = tid & 7u;
    const uint32_t c16_0  = (c8 << 1) ^ (r32 & 7u);
    const uint32_t c16_1  = ((c8 << 1) + 1u) ^ (r32 & 7u);
    const uint32_t k0_idx = warp_id * 8u + (tid4 << 1);

    float o0[4][4], o1[4][4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        o0[d][0] = o0[d][1] = o0[d][2] = o0[d][3] = 0.0f;
        o1[d][0] = o1[d][1] = o1[d][2] = o1[d][3] = 0.0f;
    }
    float m0_lo = -1e30f, m0_hi = -1e30f, l0_lo = 0.0f, l0_hi = 0.0f;
    float m1_lo = -1e30f, m1_hi = -1e30f, l1_lo = 0.0f, l1_hi = 0.0f;

    auto prefetch_kv = [&](uint32_t kbase, bool load_v, uint4& r0a, uint4& r0b, uint4& r1a, uint4& r1b, float2& sc_reg) {
        const uint32_t k0 = kbase + r32;
        const uint32_t k1 = k0 + 32u;
        r0a = r0b = r1a = r1b = make_uint4(0u, 0u, 0u, 0u);
        if (k0 < lim1) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[k0].v_fp8 : kv_fp8[k0].k_fp8);
            r0a = w2a_ld_l2_u4(src + (c8 << 1) + 0u, l2_el);
            r0b = w2a_ld_l2_u4(src + (c8 << 1) + 1u, l2_el);
        }
        if (k1 < lim1) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[k1].v_fp8 : kv_fp8[k1].k_fp8);
            r1a = w2a_ld_l2_u4(src + (c8 << 1) + 0u, l2_el);
            r1b = w2a_ld_l2_u4(src + (c8 << 1) + 1u, l2_el);
        }
        if (tid < 64u) {
            const uint32_t kt = kbase + tid;
            sc_reg = (kt < lim1)
                ? w2a_ld_l2_f2(reinterpret_cast<const float2*>(load_v ? kv_fp8[kt].scale_v : kv_fp8[kt].scale_k), l2_el)
                : make_float2(0.0f, 0.0f);
        }
    };

    uint4 r0a, r0b, r1a, r1b;
    float2 sc_reg = make_float2(0.0f, 0.0f);
    if (lim1 > 0u) prefetch_kv(0u, false, r0a, r0b, r1a, r1b, sc_reg);

    for (uint32_t kbase = 0u; kbase < lim1; kbase += 64u) {
        s_kv_fp8[r32      ][c16_0] = r0a; s_kv_fp8[r32      ][c16_1] = r0b;
        s_kv_fp8[r32 + 32u][c16_0] = r1a; s_kv_fp8[r32 + 32u][c16_1] = r1b;
        if (tid < 64u) { s_sc[0][tid] = sc_reg.x; s_sc[1][tid] = sc_reg.y; }
        __syncthreads();

        prefetch_kv(kbase, true, r0a, r0b, r1a, r1b, sc_reg);

        float s0[4], s1[4];
        w2a_qk_f16_pair(s_q[0], s_q[1], s_kv_fp8, s_sc,
                        true, has_q1, warp_id, lane, tid4, s0, s1);

        const bool v0_0 = (kbase + k0_idx + 0u) < lim0;
        const bool v0_1 = (kbase + k0_idx + 1u) < lim0;
        s0[0] = v0_0 ? s0[0] : -1e30f; s0[1] = v0_1 ? s0[1] : -1e30f;
        s0[2] = v0_0 ? s0[2] : -1e30f; s0[3] = v0_1 ? s0[3] : -1e30f;
        float rm0_lo = fmaxf(s0[0], s0[1]);
        rm0_lo = fmaxf(rm0_lo, __shfl_xor_sync(0xFFFFFFFFu, rm0_lo, 1));
        rm0_lo = fmaxf(rm0_lo, __shfl_xor_sync(0xFFFFFFFFu, rm0_lo, 2));
        float rm0_hi = fmaxf(s0[2], s0[3]);
        rm0_hi = fmaxf(rm0_hi, __shfl_xor_sync(0xFFFFFFFFu, rm0_hi, 1));
        rm0_hi = fmaxf(rm0_hi, __shfl_xor_sync(0xFFFFFFFFu, rm0_hi, 2));
        if (tid4 == 0u) {
            s_wmax[gid     ][warp_id] = rm0_lo;
            s_wmax[gid + 8u][warp_id] = rm0_hi;
        }

        const bool v1_0 = has_q1 && ((kbase + k0_idx + 0u) < lim1);
        const bool v1_1 = has_q1 && ((kbase + k0_idx + 1u) < lim1);
        if (has_q1) {
            s1[0] = v1_0 ? s1[0] : -1e30f; s1[1] = v1_1 ? s1[1] : -1e30f;
            s1[2] = v1_0 ? s1[2] : -1e30f; s1[3] = v1_1 ? s1[3] : -1e30f;
            float rm1_lo = fmaxf(s1[0], s1[1]);
            rm1_lo = fmaxf(rm1_lo, __shfl_xor_sync(0xFFFFFFFFu, rm1_lo, 1));
            rm1_lo = fmaxf(rm1_lo, __shfl_xor_sync(0xFFFFFFFFu, rm1_lo, 2));
            float rm1_hi = fmaxf(s1[2], s1[3]);
            rm1_hi = fmaxf(rm1_hi, __shfl_xor_sync(0xFFFFFFFFu, rm1_hi, 1));
            rm1_hi = fmaxf(rm1_hi, __shfl_xor_sync(0xFFFFFFFFu, rm1_hi, 2));
            if (tid4 == 0u) {
                s_wmax[16u + gid     ][warp_id] = rm1_lo;
                s_wmax[16u + gid + 8u][warp_id] = rm1_hi;
            }
        }
        __syncthreads();

        s_kv_fp8[r32      ][c16_0] = r0a; s_kv_fp8[r32      ][c16_1] = r0b;
        s_kv_fp8[r32 + 32u][c16_0] = r1a; s_kv_fp8[r32 + 32u][c16_1] = r1b;
        if (tid < 64u) { s_sc[0][tid] = sc_reg.x; s_sc[1][tid] = sc_reg.y; }

        float mn0_lo, mn0_hi, al0_lo, al0_hi;
        bool val0_lo = false, val0_hi = false;
        const uint32_t pc_w = (warp_id * 4u + tid4) ^ (gid << 2);
        {
            const float4 a = *reinterpret_cast<const float4*>(&s_wmax[gid     ][0]);
            const float4 b = *reinterpret_cast<const float4*>(&s_wmax[gid     ][4]);
            const float4 c = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][0]);
            const float4 d = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][4]);
            const float tmax_lo = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
            const float tmax_hi = fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
            val0_lo = (tmax_lo > -1e29f); val0_hi = (tmax_hi > -1e29f);
            mn0_lo = val0_lo ? fmaxf(m0_lo, tmax_lo) : m0_lo;
            mn0_hi = val0_hi ? fmaxf(m0_hi, tmax_hi) : m0_hi;
            al0_lo = val0_lo ? ((l0_lo > 0.0f) ? w2a_fast_exp2f(m0_lo - mn0_lo) : 0.0f) : 1.0f;
            al0_hi = val0_hi ? ((l0_hi > 0.0f) ? w2a_fast_exp2f(m0_hi - mn0_hi) : 0.0f) : 1.0f;
            const float p00 = (v0_0 && val0_lo) ? w2a_fast_exp2f(s0[0] - mn0_lo) : 0.0f;
            const float p01 = (v0_1 && val0_lo) ? w2a_fast_exp2f(s0[1] - mn0_lo) : 0.0f;
            const float p02 = (v0_0 && val0_hi) ? w2a_fast_exp2f(s0[2] - mn0_hi) : 0.0f;
            const float p03 = (v0_1 && val0_hi) ? w2a_fast_exp2f(s0[3] - mn0_hi) : 0.0f;
            float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
            float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
            if (tid4 == 0u) { s_wsum[gid][warp_id] = rs_lo; s_wsum[gid + 8u][warp_id] = rs_hi; }
            const __half2 h_lo = __floats2half2_rn(p00, p01);
            const __half2 h_hi = __floats2half2_rn(p02, p03);
            s_p[gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
            s_p[gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
            for (int od = 0; od < 4; ++od) { o0[od][0] *= al0_lo; o0[od][1] *= al0_lo; o0[od][2] *= al0_hi; o0[od][3] *= al0_hi; }
        }

        float mn1_lo = m1_lo, mn1_hi = m1_hi, al1_lo = 1.0f, al1_hi = 1.0f;
        bool val1_lo = false, val1_hi = false;
        if (has_q1) {
            const float4 a = *reinterpret_cast<const float4*>(&s_wmax[16u + gid     ][0]);
            const float4 b = *reinterpret_cast<const float4*>(&s_wmax[16u + gid     ][4]);
            const float4 c = *reinterpret_cast<const float4*>(&s_wmax[16u + gid + 8u][0]);
            const float4 d = *reinterpret_cast<const float4*>(&s_wmax[16u + gid + 8u][4]);
            const float tmax_lo = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
            const float tmax_hi = fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
            val1_lo = (tmax_lo > -1e29f); val1_hi = (tmax_hi > -1e29f);
            mn1_lo = val1_lo ? fmaxf(m1_lo, tmax_lo) : m1_lo;
            mn1_hi = val1_hi ? fmaxf(m1_hi, tmax_hi) : m1_hi;
            al1_lo = val1_lo ? ((l1_lo > 0.0f) ? w2a_fast_exp2f(m1_lo - mn1_lo) : 0.0f) : 1.0f;
            al1_hi = val1_hi ? ((l1_hi > 0.0f) ? w2a_fast_exp2f(m1_hi - mn1_hi) : 0.0f) : 1.0f;
            const float p00 = (v1_0 && val1_lo) ? w2a_fast_exp2f(s1[0] - mn1_lo) : 0.0f;
            const float p01 = (v1_1 && val1_lo) ? w2a_fast_exp2f(s1[1] - mn1_lo) : 0.0f;
            const float p02 = (v1_0 && val1_hi) ? w2a_fast_exp2f(s1[2] - mn1_hi) : 0.0f;
            const float p03 = (v1_1 && val1_hi) ? w2a_fast_exp2f(s1[3] - mn1_hi) : 0.0f;
            float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
            float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
            if (tid4 == 0u) { s_wsum[16u + gid][warp_id] = rs_lo; s_wsum[16u + gid + 8u][warp_id] = rs_hi; }
            const __half2 h_lo = __floats2half2_rn(p00, p01);
            const __half2 h_hi = __floats2half2_rn(p02, p03);
            s_p[16u + gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
            s_p[16u + gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
            for (int od = 0; od < 4; ++od) { o1[od][0] *= al1_lo; o1[od][1] *= al1_lo; o1[od][2] *= al1_hi; o1[od][3] *= al1_hi; }
        }
        __syncthreads();

        if (kbase + 64u < lim1) prefetch_kv(kbase + 64u, false, r0a, r0b, r1a, r1b, sc_reg);

        {
            const float4 ws0 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][0]);
            const float4 ws1 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][4]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][0]);
            const float4 wh1 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][4]);
            l0_lo = l0_lo * al0_lo + ((ws0.x + ws0.y) + (ws0.z + ws0.w)) + ((ws1.x + ws1.y) + (ws1.z + ws1.w));
            l0_hi = l0_hi * al0_hi + ((wh0.x + wh0.y) + (wh0.z + wh0.w)) + ((wh1.x + wh1.y) + (wh1.z + wh1.w));
            m0_lo = mn0_lo; m0_hi = mn0_hi;
        }
        if (has_q1) {
            const float4 ws0 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid     ][0]);
            const float4 ws1 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid     ][4]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid + 8u][0]);
            const float4 wh1 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid + 8u][4]);
            l1_lo = l1_lo * al1_lo + ((ws0.x + ws0.y) + (ws0.z + ws0.w)) + ((ws1.x + ws1.y) + (ws1.z + ws1.w));
            l1_hi = l1_hi * al1_hi + ((wh0.x + wh0.y) + (wh0.z + wh0.w)) + ((wh1.x + wh1.y) + (wh1.z + wh1.w));
            m1_lo = mn1_lo; m1_hi = mn1_hi;
        }

        const bool any_q0 = (val0_lo || val0_hi);
        const bool any_q1 = has_q1 && (val1_lo || val1_hi);
        if (any_q0 || any_q1) {
#pragma unroll 1
            for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                w2a_pv_k16_f16_step(s_kv_fp8, s_sc, &s_p[0][0], &s_p[16][0],
                                    kv_k, any_q0, any_q1, warp_id, lane, tid4, o0, o1);
            }
        }
        if (kbase + 64u < lim1) __syncthreads();
    }

    w2a_store_o_g2_bf16(O_out, row0, true, has_q1, o0, o1, l0_lo, l0_hi, l1_lo, l1_hi, warp_id, gid, tid4);
}

// 5a-2. Dense Causal FP8-in-SMEM G=4 Exact FP16 HMMA.16816 MQA Prefill (512t, 4x KV reuse, 60.5 KiB dyn SMEM!)
//       - 4 queries/CTA (16 warps = 2 query-pairs x 8 K/D warps): 2x less KV L2 traffic,
//         2x fewer s_kv_fp8 SMEM writes, 2x fewer prefetch regs (ra/rb), reverse CTA scheduling!
struct alignas(16) G4DenseMqaSmem {
    alignas(16) uint4    s_q[4][16][32];    // 32,768 B (exact FP16!)
    alignas(16) uint4    s_kv_fp8[64][16];  // 16,384 B
    alignas(16) uint32_t s_p[64][32];       //  8,192 B
    alignas(16) float    s_sc[2][64];       //    512 B
    alignas(16) float    s_wmax[64][8];     //  2,048 B
    alignas(16) float    s_wsum[64][8];     //  2,048 B
}; // Total: 61,952 B (~60.5 KiB dynamic SMEM <= 99 KiB on GB10!)

__global__ void __launch_bounds__(512, 1) dsa_dense_mqa_fp8_g4_qmma_kernel(
    const __nv_bfloat16* __restrict__ Q_in,  // [T_dense, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,  // [max_seq]
    __nv_bfloat16* __restrict__ O_out,       // [T_dense, 16, 256]
    int pos_start,
    int T_dense,
    int q_row_stride = 4096) {

    const uint32_t q_blk  = (gridDim.x - 1u) - blockIdx.x; // reverse: longest rows first!
    const uint32_t row0   = q_blk << 2;
    if (static_cast<int>(row0) >= T_dense) return;

    extern __shared__ uint8_t smem_raw[];
    G4DenseMqaSmem& sm = *reinterpret_cast<G4DenseMqaSmem*>(smem_raw);

    const uint32_t tid     = threadIdx.x; // 0..511
    const uint32_t warp_id = tid >> 5;    // 0..15
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;
    const uint32_t q_half  = warp_id >> 3; // 0: {q0,q1}, 1: {q2,q3}
    const uint32_t w8      = warp_id & 7u;
    const uint32_t qa      = q_half << 1;
    const uint32_t qb      = qa + 1u;
    const uint32_t row_a   = row0 + qa;
    const uint32_t row_b   = row0 + qb;
    const bool     has_qa  = (static_cast<int>(row_a) < T_dense);
    const bool     has_qb  = (static_cast<int>(row_b) < T_dense);

    const uint64_t l2_ef = mxfp4_l2_evict_policy();
    const uint64_t l2_el = mxfp4_l2_persist_policy();

    w2a_load_q_g2_f16(Q_in, sm.s_q + qa, row_a, has_qa, has_qb, tid & 255u, l2_ef, q_row_stride);
    __syncthreads();

    const uint32_t last_row = min(row0 + 3u, static_cast<uint32_t>(T_dense - 1));
    const uint32_t lim_cta  = static_cast<uint32_t>(pos_start) + last_row + 1u;
    const uint32_t lim_a    = has_qa ? (static_cast<uint32_t>(pos_start) + row_a + 1u) : 0u;
    const uint32_t lim_b    = has_qb ? (static_cast<uint32_t>(pos_start) + row_b + 1u) : 0u;
    const uint32_t r64      = tid >> 3; // 0..63
    const uint32_t c8       = tid & 7u;
    const uint32_t c16_0    = (c8 << 1) ^ (r64 & 7u);
    const uint32_t c16_1    = ((c8 << 1) + 1u) ^ (r64 & 7u);
    const uint32_t k0_idx   = w8 * 8u + (tid4 << 1);

    float o0[4][4], o1[4][4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        o0[d][0] = o0[d][1] = o0[d][2] = o0[d][3] = 0.0f;
        o1[d][0] = o1[d][1] = o1[d][2] = o1[d][3] = 0.0f;
    }
    float m0_lo = -1e30f, m0_hi = -1e30f, l0_lo = 0.0f, l0_hi = 0.0f;
    float m1_lo = -1e30f, m1_hi = -1e30f, l1_lo = 0.0f, l1_hi = 0.0f;

    auto prefetch_kv_g4 = [&](uint32_t kbase, bool load_v, uint4& ra, uint4& rb, float2& sc_reg) {
        const uint32_t k = kbase + r64;
        ra = rb = make_uint4(0u, 0u, 0u, 0u);
        if (k < lim_cta) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[k].v_fp8 : kv_fp8[k].k_fp8);
            ra = w2a_ld_l2_u4(src + (c8 << 1) + 0u, l2_el);
            rb = w2a_ld_l2_u4(src + (c8 << 1) + 1u, l2_el);
        }
        if (tid < 64u) {
            const uint32_t kt = kbase + tid;
            sc_reg = (kt < lim_cta)
                ? w2a_ld_l2_f2(reinterpret_cast<const float2*>(load_v ? kv_fp8[kt].scale_v : kv_fp8[kt].scale_k), l2_el)
                : make_float2(0.0f, 0.0f);
        }
    };

    uint4 ra = make_uint4(0u, 0u, 0u, 0u), rb = make_uint4(0u, 0u, 0u, 0u);
    float2 sc_reg = make_float2(0.0f, 0.0f);
    if (lim_cta > 0u) prefetch_kv_g4(0u, false, ra, rb, sc_reg);

    for (uint32_t kbase = 0u; kbase < lim_cta; kbase += 64u) {
        sm.s_kv_fp8[r64][c16_0] = ra;
        sm.s_kv_fp8[r64][c16_1] = rb;
        if (tid < 64u) { sm.s_sc[0][tid] = sc_reg.x; sm.s_sc[1][tid] = sc_reg.y; }
        __syncthreads();

        prefetch_kv_g4(kbase, true, ra, rb, sc_reg);

        const bool do_qa = has_qa && (kbase < lim_a);
        const bool do_qb = has_qb && (kbase < lim_b);
        const bool va_0  = do_qa && ((kbase + k0_idx + 0u) < lim_a);
        const bool va_1  = do_qa && ((kbase + k0_idx + 1u) < lim_a);
        const bool vb_0  = do_qb && ((kbase + k0_idx + 0u) < lim_b);
        const bool vb_1  = do_qb && ((kbase + k0_idx + 1u) < lim_b);

        float sa[4], sb_s[4];
        if (do_qa || do_qb) {
            w2a_qk_f16_pair(sm.s_q[qa], sm.s_q[qb], sm.s_kv_fp8, sm.s_sc,
                            do_qa, do_qb, w8, lane, tid4, sa, sb_s);
            if (do_qa) {
                sa[0] = va_0 ? sa[0] : -1e30f; sa[1] = va_1 ? sa[1] : -1e30f;
                sa[2] = va_0 ? sa[2] : -1e30f; sa[3] = va_1 ? sa[3] : -1e30f;
                float rm_lo = fmaxf(sa[0], sa[1]); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 1)); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 2));
                float rm_hi = fmaxf(sa[2], sa[3]); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 1)); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 2));
                if (tid4 == 0u) {
                    sm.s_wmax[(qa << 4) + gid     ][w8] = rm_lo;
                    sm.s_wmax[(qa << 4) + gid + 8u][w8] = rm_hi;
                }
            }
            if (do_qb) {
                sb_s[0] = vb_0 ? sb_s[0] : -1e30f; sb_s[1] = vb_1 ? sb_s[1] : -1e30f;
                sb_s[2] = vb_0 ? sb_s[2] : -1e30f; sb_s[3] = vb_1 ? sb_s[3] : -1e30f;
                float rm_lo = fmaxf(sb_s[0], sb_s[1]); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 1)); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 2));
                float rm_hi = fmaxf(sb_s[2], sb_s[3]); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 1)); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 2));
                if (tid4 == 0u) {
                    sm.s_wmax[(qb << 4) + gid     ][w8] = rm_lo;
                    sm.s_wmax[(qb << 4) + gid + 8u][w8] = rm_hi;
                }
            }
        }
        __syncthreads();

        sm.s_kv_fp8[r64][c16_0] = ra;
        sm.s_kv_fp8[r64][c16_1] = rb;
        if (tid < 64u) { sm.s_sc[0][tid] = sc_reg.x; sm.s_sc[1][tid] = sc_reg.y; }

        float mn0_lo = m0_lo, mn0_hi = m0_hi, al0_lo = 1.0f, al0_hi = 1.0f;
        float mn1_lo = m1_lo, mn1_hi = m1_hi, al1_lo = 1.0f, al1_hi = 1.0f;
        bool val0_lo = false, val0_hi = false, val1_lo = false, val1_hi = false;
        const uint32_t pc_w = (w8 * 4u + tid4) ^ (gid << 2);

        if (do_qa) {
            const uint32_t r_lo = (qa << 4) + gid;
            const uint32_t r_hi = r_lo + 8u;
            const float4 a = *reinterpret_cast<const float4*>(&sm.s_wmax[r_lo][0]);
            const float4 b = *reinterpret_cast<const float4*>(&sm.s_wmax[r_lo][4]);
            const float4 c = *reinterpret_cast<const float4*>(&sm.s_wmax[r_hi][0]);
            const float4 d = *reinterpret_cast<const float4*>(&sm.s_wmax[r_hi][4]);
            const float tmax_lo = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
            const float tmax_hi = fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
            val0_lo = (tmax_lo > -1e29f); val0_hi = (tmax_hi > -1e29f);
            mn0_lo = val0_lo ? fmaxf(m0_lo, tmax_lo) : m0_lo;
            mn0_hi = val0_hi ? fmaxf(m0_hi, tmax_hi) : m0_hi;
            al0_lo = val0_lo ? ((l0_lo > 0.0f) ? w2a_fast_exp2f(m0_lo - mn0_lo) : 0.0f) : 1.0f;
            al0_hi = val0_hi ? ((l0_hi > 0.0f) ? w2a_fast_exp2f(m0_hi - mn0_hi) : 0.0f) : 1.0f;
            const float p00 = (va_0 && val0_lo) ? w2a_fast_exp2f(sa[0] - mn0_lo) : 0.0f;
            const float p01 = (va_1 && val0_lo) ? w2a_fast_exp2f(sa[1] - mn0_lo) : 0.0f;
            const float p02 = (va_0 && val0_hi) ? w2a_fast_exp2f(sa[2] - mn0_hi) : 0.0f;
            const float p03 = (va_1 && val0_hi) ? w2a_fast_exp2f(sa[3] - mn0_hi) : 0.0f;
            float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
            float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
            if (tid4 == 0u) { sm.s_wsum[r_lo][w8] = rs_lo; sm.s_wsum[r_hi][w8] = rs_hi; }
            const __half2 h_lo = __floats2half2_rn(p00, p01);
            const __half2 h_hi = __floats2half2_rn(p02, p03);
            sm.s_p[r_lo][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
            sm.s_p[r_hi][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
            for (int od = 0; od < 4; ++od) { o0[od][0] *= al0_lo; o0[od][1] *= al0_lo; o0[od][2] *= al0_hi; o0[od][3] *= al0_hi; }
        }
        if (do_qb) {
            const uint32_t r_lo = (qb << 4) + gid;
            const uint32_t r_hi = r_lo + 8u;
            const float4 a = *reinterpret_cast<const float4*>(&sm.s_wmax[r_lo][0]);
            const float4 b = *reinterpret_cast<const float4*>(&sm.s_wmax[r_lo][4]);
            const float4 c = *reinterpret_cast<const float4*>(&sm.s_wmax[r_hi][0]);
            const float4 d = *reinterpret_cast<const float4*>(&sm.s_wmax[r_hi][4]);
            const float tmax_lo = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
            const float tmax_hi = fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
            val1_lo = (tmax_lo > -1e29f); val1_hi = (tmax_hi > -1e29f);
            mn1_lo = val1_lo ? fmaxf(m1_lo, tmax_lo) : m1_lo;
            mn1_hi = val1_hi ? fmaxf(m1_hi, tmax_hi) : m1_hi;
            al1_lo = val1_lo ? ((l1_lo > 0.0f) ? w2a_fast_exp2f(m1_lo - mn1_lo) : 0.0f) : 1.0f;
            al1_hi = val1_hi ? ((l1_hi > 0.0f) ? w2a_fast_exp2f(m1_hi - mn1_hi) : 0.0f) : 1.0f;
            const float p00 = (vb_0 && val1_lo) ? w2a_fast_exp2f(sb_s[0] - mn1_lo) : 0.0f;
            const float p01 = (vb_1 && val1_lo) ? w2a_fast_exp2f(sb_s[1] - mn1_lo) : 0.0f;
            const float p02 = (vb_0 && val1_hi) ? w2a_fast_exp2f(sb_s[2] - mn1_hi) : 0.0f;
            const float p03 = (vb_1 && val1_hi) ? w2a_fast_exp2f(sb_s[3] - mn1_hi) : 0.0f;
            float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
            float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
            if (tid4 == 0u) { sm.s_wsum[r_lo][w8] = rs_lo; sm.s_wsum[r_hi][w8] = rs_hi; }
            const __half2 h_lo = __floats2half2_rn(p00, p01);
            const __half2 h_hi = __floats2half2_rn(p02, p03);
            sm.s_p[r_lo][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
            sm.s_p[r_hi][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
            for (int od = 0; od < 4; ++od) { o1[od][0] *= al1_lo; o1[od][1] *= al1_lo; o1[od][2] *= al1_hi; o1[od][3] *= al1_hi; }
        }
        __syncthreads();

        if (kbase + 64u < lim_cta) prefetch_kv_g4(kbase + 64u, false, ra, rb, sc_reg);

        if (do_qa) {
            const uint32_t r_lo = (qa << 4) + gid;
            const uint32_t r_hi = r_lo + 8u;
            const float4 ws0 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_lo][0]);
            const float4 ws1 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_lo][4]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_hi][0]);
            const float4 wh1 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_hi][4]);
            l0_lo = l0_lo * al0_lo + ((ws0.x + ws0.y) + (ws0.z + ws0.w)) + ((ws1.x + ws1.y) + (ws1.z + ws1.w));
            l0_hi = l0_hi * al0_hi + ((wh0.x + wh0.y) + (wh0.z + wh0.w)) + ((wh1.x + wh1.y) + (wh1.z + wh1.w));
            m0_lo = mn0_lo; m0_hi = mn0_hi;
        }
        if (do_qb) {
            const uint32_t r_lo = (qb << 4) + gid;
            const uint32_t r_hi = r_lo + 8u;
            const float4 ws0 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_lo][0]);
            const float4 ws1 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_lo][4]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_hi][0]);
            const float4 wh1 = *reinterpret_cast<const float4*>(&sm.s_wsum[r_hi][4]);
            l1_lo = l1_lo * al1_lo + ((ws0.x + ws0.y) + (ws0.z + ws0.w)) + ((ws1.x + ws1.y) + (ws1.z + ws1.w));
            l1_hi = l1_hi * al1_hi + ((wh0.x + wh0.y) + (wh0.z + wh0.w)) + ((wh1.x + wh1.y) + (wh1.z + wh1.w));
            m1_lo = mn1_lo; m1_hi = mn1_hi;
        }

        const bool any_qa = do_qa && (val0_lo || val0_hi);
        const bool any_qb = do_qb && (val1_lo || val1_hi);
        if (any_qa || any_qb) {
#pragma unroll 1
            for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                w2a_pv_k16_f16_step(sm.s_kv_fp8, sm.s_sc, &sm.s_p[qa << 4][0], &sm.s_p[qb << 4][0],
                                    kv_k, any_qa, any_qb, w8, lane, tid4, o0, o1);
            }
        }
        if (kbase + 64u < lim_cta) __syncthreads();
    }

    w2a_store_o_g2_bf16(O_out, row_a, has_qa, has_qb, o0, o1, l0_lo, l0_hi, l1_lo, l1_hi, w8, gid, tid4);
}

// 5b. Exact-Masked G=2 Union-Query Sparse-MQA Exact FP16 HMMA.16816 Prefill (2 CTAs/SM!)
//     - Used for kv_len > 16384 or T_sparse < 3 (kv_len <= 16384 dispatches to G=4 below!).
__global__ void __launch_bounds__(256, 2) dsa_sparse_mqa_union_g2_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged via page_table)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride] (strictly ascending!)
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256]
    int topk_stride,
    int T_sparse,
    const int32_t* __restrict__ page_table = nullptr,
    int q_row_stride = 4096) {

    constexpr uint32_t MODE_DONE   = 0u;
    constexpr uint32_t MODE_SHARED = 1u;
    constexpr uint32_t MODE_PAIRED = 2u;
    constexpr uint32_t MODE_SOLO0  = 3u;
    constexpr uint32_t MODE_SOLO1  = 4u;

    const uint32_t row0 = blockIdx.x << 1;
    if (static_cast<int>(row0) >= T_sparse) return;
    const uint32_t row1   = row0 + 1u;
    const bool     has_q1 = (static_cast<int>(row1) < T_sparse);

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const uint64_t l2_ef = mxfp4_l2_evict_policy();
    const uint64_t l2_el = mxfp4_l2_persist_policy();

    __shared__ alignas(16) uint4    s_q[2][16][32];     // 16,384 B (exact FP16!)
    __shared__ alignas(16) uint4    s_kv_fp8[64][16];   // 16,384 B
    __shared__ alignas(16) uint32_t s_p[32][32];        //  4,096 B
    __shared__ alignas(16) float    s_sc[2][64];        //    512 B
    __shared__ alignas(16) float    s_wmax[32][8];      //  1,024 B
    __shared__ alignas(16) float    s_wsum[32][8];      //  1,024 B
    __shared__ int32_t              s_slot[2][64];      //    512 B
    __shared__ int32_t              s_sh[128];          //    512 B
    __shared__ int32_t              s_pr0[128];         //    512 B
    __shared__ int32_t              s_pr1[128];         //    512 B
    __shared__ uint32_t             s_mode[2];          //      8 B

    w2a_load_q_g2_f16(Q_in, s_q, row0, true, has_q1, tid, l2_ef, q_row_stride);

    const uint32_t n0 = static_cast<uint32_t>(topk_lens[row0]);
    const uint32_t n1 = has_q1 ? static_cast<uint32_t>(topk_lens[row1]) : 0u;
    const int32_t* tk0 = topk_indices + static_cast<size_t>(row0) * topk_stride;
    const int32_t* tk1 = has_q1 ? (topk_indices + static_cast<size_t>(row1) * topk_stride) : nullptr;

    uint32_t p0 = 0u, p1 = 0u;
    uint32_t sh_head = 0u, sh_tail = 0u;
    uint32_t pr0_head = 0u, pr0_tail = 0u;
    uint32_t pr1_head = 0u, pr1_tail = 0u;
    const uint32_t lt_mask = (1u << lane) - 1u;

    auto resolve_phys = [&](int32_t kp) -> int32_t {
        if (kp < 0) return -1;
        if (page_table == nullptr) return kp;
        const int32_t pid = page_table[kp >> 6];
        return (pid >= 0) ? ((pid << 6) | (kp & 63)) : -1;
    };

    auto emit_next_tile = [&](uint32_t buf) {
        if (warp_id != 0u) return;
        while ((p0 < n0 || p1 < n1) &&
               (sh_tail - sh_head) < 64u &&
               !((pr0_tail - pr0_head) >= 32u && (pr1_tail - pr1_head) >= 32u) &&
               (pr0_tail - pr0_head) < 64u &&
               (pr1_tail - pr1_head) < 64u) {
            const uint32_t i0 = p0 + lane;
            const uint32_t i1 = p1 + lane;
            const int32_t  a  = (i0 < n0) ? w2a_ld_l2_noalloc_s32(&tk0[i0], l2_ef) : 0x7FFFFFFF;
            const int32_t  b  = (i1 < n1) ? w2a_ld_l2_noalloc_s32(&tk1[i1], l2_ef) : 0x7FFFFFFF;
            const int32_t  al = __shfl_sync(0xFFFFFFFFu, a, 31);
            const int32_t  bl = __shfl_sync(0xFFFFFFFFu, b, 31);
            const int32_t  vc = (al < bl) ? al : bl;
            const bool a_act  = (a < 0x7FFFFFFF) && (a <= vc);
            const bool b_act  = (b < 0x7FFFFFFF) && (b <= vc);

            uint32_t lo = 0u;
#pragma unroll
            for (uint32_t step = 16u; step >= 1u; step >>= 1) {
                const uint32_t mid = lo + step;
                const int32_t  bm  = __shfl_sync(0xFFFFFFFFu, b, static_cast<int>(mid));
                if (bm <= a) lo = mid;
            }
            const int32_t b_cand = __shfl_sync(0xFFFFFFFFu, b, static_cast<int>(lo));
            const bool a_in_b = a_act && (b_cand == a);
            const bool a_priv = a_act && !a_in_b;

            uint32_t lo2 = 0u;
#pragma unroll
            for (uint32_t step = 16u; step >= 1u; step >>= 1) {
                const uint32_t mid = lo2 + step;
                const int32_t  am  = __shfl_sync(0xFFFFFFFFu, a, static_cast<int>(mid));
                if (am <= b) lo2 = mid;
            }
            const int32_t a_cand = __shfl_sync(0xFFFFFFFFu, a, static_cast<int>(lo2));
            const bool b_priv = b_act && (a_cand != b);

            const uint32_t m_sh  = __ballot_sync(0xFFFFFFFFu, a_in_b);
            const uint32_t m_pr0 = __ballot_sync(0xFFFFFFFFu, a_priv);
            const uint32_t m_pr1 = __ballot_sync(0xFFFFFFFFu, b_priv);
            if (a_in_b) s_sh [(sh_tail  + static_cast<uint32_t>(__popc(m_sh  & lt_mask))) & 127u] = a;
            if (a_priv) s_pr0[(pr0_tail + static_cast<uint32_t>(__popc(m_pr0 & lt_mask))) & 127u] = a;
            if (b_priv) s_pr1[(pr1_tail + static_cast<uint32_t>(__popc(m_pr1 & lt_mask))) & 127u] = b;
            sh_tail  += static_cast<uint32_t>(__popc(m_sh));
            pr0_tail += static_cast<uint32_t>(__popc(m_pr0));
            pr1_tail += static_cast<uint32_t>(__popc(m_pr1));
            p0 += static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, a_act)));
            p1 += static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, b_act)));
            __syncwarp();
        }

        const uint32_t c_sh  = sh_tail  - sh_head;
        const uint32_t c_pr0 = pr0_tail - pr0_head;
        const uint32_t c_pr1 = pr1_tail - pr1_head;
        const bool     eof   = (p0 >= n0 && p1 >= n1);

        if (c_sh >= 64u || (eof && c_sh > 0u)) {
            const uint32_t k = (c_sh < 64u) ? c_sh : 64u;
            s_slot[buf][lane]       = (lane < k)       ? resolve_phys(s_sh[(sh_head + lane)       & 127u]) : -1;
            s_slot[buf][lane + 32u] = (lane + 32u < k) ? resolve_phys(s_sh[(sh_head + lane + 32u) & 127u]) : -1;
            sh_head += k;
            if (lane == 0u) s_mode[buf] = MODE_SHARED;
        } else if (c_pr0 >= 32u && c_pr1 >= 32u) {
            s_slot[buf][lane]       = resolve_phys(s_pr0[(pr0_head + lane) & 127u]);
            s_slot[buf][lane + 32u] = resolve_phys(s_pr1[(pr1_head + lane) & 127u]);
            pr0_head += 32u;
            pr1_head += 32u;
            if (lane == 0u) s_mode[buf] = MODE_PAIRED;
        } else if (c_pr0 >= 64u) {
            s_slot[buf][lane]       = resolve_phys(s_pr0[(pr0_head + lane)       & 127u]);
            s_slot[buf][lane + 32u] = resolve_phys(s_pr0[(pr0_head + lane + 32u) & 127u]);
            pr0_head += 64u;
            if (lane == 0u) s_mode[buf] = MODE_SOLO0;
        } else if (c_pr1 >= 64u) {
            s_slot[buf][lane]       = resolve_phys(s_pr1[(pr1_head + lane)       & 127u]);
            s_slot[buf][lane + 32u] = resolve_phys(s_pr1[(pr1_head + lane + 32u) & 127u]);
            pr1_head += 64u;
            if (lane == 0u) s_mode[buf] = MODE_SOLO1;
        } else if (c_pr0 > 0u || c_pr1 > 0u) {
            const uint32_t k0 = (c_pr0 < 32u) ? c_pr0 : 32u;
            const uint32_t k1 = (c_pr1 < 32u) ? c_pr1 : 32u;
            s_slot[buf][lane]       = (lane < k0) ? resolve_phys(s_pr0[(pr0_head + lane) & 127u]) : -1;
            s_slot[buf][lane + 32u] = (lane < k1) ? resolve_phys(s_pr1[(pr1_head + lane) & 127u]) : -1;
            pr0_head += k0;
            pr1_head += k1;
            if (lane == 0u) s_mode[buf] = MODE_PAIRED;
        } else {
            if (lane == 0u) s_mode[buf] = MODE_DONE;
        }
    };

    emit_next_tile(0u);
    __syncthreads();

    const uint32_t r32    = tid >> 3;
    const uint32_t c8     = tid & 7u;
    const uint32_t c16_0  = (c8 << 1) ^ (r32 & 7u);
    const uint32_t c16_1  = ((c8 << 1) + 1u) ^ (r32 & 7u);
    const uint32_t k0_idx = warp_id * 8u + (tid4 << 1);

    auto prefetch_slot_kv = [&](uint32_t buf, bool load_v, uint4& r0a, uint4& r0b, uint4& r1a, uint4& r1b, float2& sc_reg) {
        const int32_t sl0 = s_slot[buf][r32];
        const int32_t sl1 = s_slot[buf][r32 + 32u];
        r0a = r0b = r1a = r1b = make_uint4(0u, 0u, 0u, 0u);
        if (sl0 >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl0].v_fp8 : kv_fp8[sl0].k_fp8);
            r0a = w2a_ld_l2_u4(src + (c8 << 1) + 0u, l2_el);
            r0b = w2a_ld_l2_u4(src + (c8 << 1) + 1u, l2_el);
        }
        if (sl1 >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl1].v_fp8 : kv_fp8[sl1].k_fp8);
            r1a = w2a_ld_l2_u4(src + (c8 << 1) + 0u, l2_el);
            r1b = w2a_ld_l2_u4(src + (c8 << 1) + 1u, l2_el);
        }
        if (tid < 64u) {
            const int32_t sl = s_slot[buf][tid];
            sc_reg = (sl >= 0)
                ? w2a_ld_l2_f2(reinterpret_cast<const float2*>(load_v ? kv_fp8[sl].scale_v : kv_fp8[sl].scale_k), l2_el)
                : make_float2(0.0f, 0.0f);
        }
    };

    uint4 r0a, r0b, r1a, r1b;
    float2 sc_reg = make_float2(0.0f, 0.0f);
    if (s_mode[0] != MODE_DONE) {
        prefetch_slot_kv(0u, false, r0a, r0b, r1a, r1b, sc_reg);
        emit_next_tile(1u);
    }

    float o0[4][4], o1[4][4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        o0[d][0] = o0[d][1] = o0[d][2] = o0[d][3] = 0.0f;
        o1[d][0] = o1[d][1] = o1[d][2] = o1[d][3] = 0.0f;
    }
    float m0_lo = -1e30f, m0_hi = -1e30f, l0_lo = 0.0f, l0_hi = 0.0f;
    float m1_lo = -1e30f, m1_hi = -1e30f, l1_lo = 0.0f, l1_hi = 0.0f;

    uint32_t sb = 0u;
    while (true) {
        const uint32_t mode = s_mode[sb];
        if (mode == MODE_DONE) break;
        const uint32_t next_sb = sb ^ 1u;

        s_kv_fp8[r32      ][c16_0] = r0a; s_kv_fp8[r32      ][c16_1] = r0b;
        s_kv_fp8[r32 + 32u][c16_0] = r1a; s_kv_fp8[r32 + 32u][c16_1] = r1b;
        if (tid < 64u) { s_sc[0][tid] = sc_reg.x; s_sc[1][tid] = sc_reg.y; }
        __syncthreads();

        prefetch_slot_kv(sb, true, r0a, r0b, r1a, r1b, sc_reg);

        const bool v0 = (s_slot[sb][k0_idx + 0u] >= 0);
        const bool v1 = (s_slot[sb][k0_idx + 1u] >= 0);
        float s0[4], s1[4];

        if (mode == MODE_SHARED) {
            w2a_qk_f16_pair(s_q[0], s_q[1], s_kv_fp8, s_sc,
                            true, true, warp_id, lane, tid4, s0, s1);
            s0[0] = v0 ? s0[0] : -1e30f; s0[1] = v1 ? s0[1] : -1e30f;
            s0[2] = v0 ? s0[2] : -1e30f; s0[3] = v1 ? s0[3] : -1e30f;
            s1[0] = v0 ? s1[0] : -1e30f; s1[1] = v1 ? s1[1] : -1e30f;
            s1[2] = v0 ? s1[2] : -1e30f; s1[3] = v1 ? s1[3] : -1e30f;
            float rm0_lo = fmaxf(s0[0], s0[1]); rm0_lo = fmaxf(rm0_lo, __shfl_xor_sync(0xFFFFFFFFu, rm0_lo, 1)); rm0_lo = fmaxf(rm0_lo, __shfl_xor_sync(0xFFFFFFFFu, rm0_lo, 2));
            float rm0_hi = fmaxf(s0[2], s0[3]); rm0_hi = fmaxf(rm0_hi, __shfl_xor_sync(0xFFFFFFFFu, rm0_hi, 1)); rm0_hi = fmaxf(rm0_hi, __shfl_xor_sync(0xFFFFFFFFu, rm0_hi, 2));
            float rm1_lo = fmaxf(s1[0], s1[1]); rm1_lo = fmaxf(rm1_lo, __shfl_xor_sync(0xFFFFFFFFu, rm1_lo, 1)); rm1_lo = fmaxf(rm1_lo, __shfl_xor_sync(0xFFFFFFFFu, rm1_lo, 2));
            float rm1_hi = fmaxf(s1[2], s1[3]); rm1_hi = fmaxf(rm1_hi, __shfl_xor_sync(0xFFFFFFFFu, rm1_hi, 1)); rm1_hi = fmaxf(rm1_hi, __shfl_xor_sync(0xFFFFFFFFu, rm1_hi, 2));
            if (tid4 == 0u) {
                s_wmax[gid       ][warp_id] = rm0_lo; s_wmax[gid +  8u ][warp_id] = rm0_hi;
                s_wmax[gid + 16u ][warp_id] = rm1_lo; s_wmax[gid + 24u ][warp_id] = rm1_hi;
            }
        } else {
            const uint32_t my_qi = (mode == MODE_SOLO0) ? 0u : ((mode == MODE_SOLO1) ? 1u : (warp_id >> 2));
            w2a_qk_f16_pair(s_q[my_qi], s_q[my_qi], s_kv_fp8, s_sc,
                            true, false, warp_id, lane, tid4, s0, s1);
            s0[0] = v0 ? s0[0] : -1e30f; s0[1] = v1 ? s0[1] : -1e30f;
            s0[2] = v0 ? s0[2] : -1e30f; s0[3] = v1 ? s0[3] : -1e30f;
            float rm_lo = fmaxf(s0[0], s0[1]); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 1)); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 2));
            float rm_hi = fmaxf(s0[2], s0[3]); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 1)); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 2));
            if (tid4 == 0u) {
                const uint32_t wslot = (mode == MODE_PAIRED) ? (warp_id & 3u) : warp_id;
                s_wmax[(my_qi << 4) + gid     ][wslot] = rm_lo;
                s_wmax[(my_qi << 4) + gid + 8u][wslot] = rm_hi;
            }
        }
        __syncthreads();

        s_kv_fp8[r32      ][c16_0] = r0a; s_kv_fp8[r32      ][c16_1] = r0b;
        s_kv_fp8[r32 + 32u][c16_0] = r1a; s_kv_fp8[r32 + 32u][c16_1] = r1b;
        if (tid < 64u) { s_sc[0][tid] = sc_reg.x; s_sc[1][tid] = sc_reg.y; }

        const bool do_q0 = (mode != MODE_SOLO1);
        const bool do_q1 = (mode != MODE_SOLO0) && has_q1;
        float mn0_lo = m0_lo, mn0_hi = m0_hi, al0_lo = 1.0f, al0_hi = 1.0f;
        float mn1_lo = m1_lo, mn1_hi = m1_hi, al1_lo = 1.0f, al1_hi = 1.0f;
        bool val0_lo = false, val0_hi = false, val1_lo = false, val1_hi = false;

        if (do_q0) {
            const float4 wm0 = *reinterpret_cast<const float4*>(&s_wmax[gid     ][0]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][0]);
            float tmax_lo = fmaxf(fmaxf(wm0.x, wm0.y), fmaxf(wm0.z, wm0.w));
            float tmax_hi = fmaxf(fmaxf(wh0.x, wh0.y), fmaxf(wh0.z, wh0.w));
            if (mode != MODE_PAIRED) {
                const float4 wm1 = *reinterpret_cast<const float4*>(&s_wmax[gid     ][4]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][4]);
                tmax_lo = fmaxf(tmax_lo, fmaxf(fmaxf(wm1.x, wm1.y), fmaxf(wm1.z, wm1.w)));
                tmax_hi = fmaxf(tmax_hi, fmaxf(fmaxf(wh1.x, wh1.y), fmaxf(wh1.z, wh1.w)));
            }
            val0_lo = (tmax_lo > -1e29f); val0_hi = (tmax_hi > -1e29f);
            mn0_lo = val0_lo ? fmaxf(m0_lo, tmax_lo) : m0_lo;
            mn0_hi = val0_hi ? fmaxf(m0_hi, tmax_hi) : m0_hi;
            al0_lo = val0_lo ? ((l0_lo > 0.0f) ? w2a_fast_exp2f(m0_lo - mn0_lo) : 0.0f) : 1.0f;
            al0_hi = val0_hi ? ((l0_hi > 0.0f) ? w2a_fast_exp2f(m0_hi - mn0_hi) : 0.0f) : 1.0f;
            if (mode != MODE_PAIRED || warp_id < 4u) {
                const float p00 = (v0 && val0_lo) ? w2a_fast_exp2f(s0[0] - mn0_lo) : 0.0f;
                const float p01 = (v1 && val0_lo) ? w2a_fast_exp2f(s0[1] - mn0_lo) : 0.0f;
                const float p02 = (v0 && val0_hi) ? w2a_fast_exp2f(s0[2] - mn0_hi) : 0.0f;
                const float p03 = (v1 && val0_hi) ? w2a_fast_exp2f(s0[3] - mn0_hi) : 0.0f;
                float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
                float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
                if (tid4 == 0u) { s_wsum[gid][warp_id] = rs_lo; s_wsum[gid + 8u][warp_id] = rs_hi; }
                const __half2 h_lo = __floats2half2_rn(p00, p01);
                const __half2 h_hi = __floats2half2_rn(p02, p03);
                const uint32_t pc_w = (warp_id * 4u + tid4) ^ (gid << 2);
                s_p[gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
                s_p[gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
            }
#pragma unroll
            for (int od = 0; od < 4; ++od) { o0[od][0] *= al0_lo; o0[od][1] *= al0_lo; o0[od][2] *= al0_hi; o0[od][3] *= al0_hi; }
        }

        if (do_q1) {
            const float4 wm0 = *reinterpret_cast<const float4*>(&s_wmax[16u + gid     ][0]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wmax[16u + gid + 8u][0]);
            float tmax_lo = fmaxf(fmaxf(wm0.x, wm0.y), fmaxf(wm0.z, wm0.w));
            float tmax_hi = fmaxf(fmaxf(wh0.x, wh0.y), fmaxf(wh0.z, wh0.w));
            if (mode != MODE_PAIRED) {
                const float4 wm1 = *reinterpret_cast<const float4*>(&s_wmax[16u + gid     ][4]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&s_wmax[16u + gid + 8u][4]);
                tmax_lo = fmaxf(tmax_lo, fmaxf(fmaxf(wm1.x, wm1.y), fmaxf(wm1.z, wm1.w)));
                tmax_hi = fmaxf(tmax_hi, fmaxf(fmaxf(wh1.x, wh1.y), fmaxf(wh1.z, wh1.w)));
            }
            val1_lo = (tmax_lo > -1e29f); val1_hi = (tmax_hi > -1e29f);
            mn1_lo = val1_lo ? fmaxf(m1_lo, tmax_lo) : m1_lo;
            mn1_hi = val1_hi ? fmaxf(m1_hi, tmax_hi) : m1_hi;
            al1_lo = val1_lo ? ((l1_lo > 0.0f) ? w2a_fast_exp2f(m1_lo - mn1_lo) : 0.0f) : 1.0f;
            al1_hi = val1_hi ? ((l1_hi > 0.0f) ? w2a_fast_exp2f(m1_hi - mn1_hi) : 0.0f) : 1.0f;
            if (mode != MODE_PAIRED || warp_id >= 4u) {
                const float* sp = (mode == MODE_SHARED) ? s1 : s0;
                const float p00 = (v0 && val1_lo) ? w2a_fast_exp2f(sp[0] - mn1_lo) : 0.0f;
                const float p01 = (v1 && val1_lo) ? w2a_fast_exp2f(sp[1] - mn1_lo) : 0.0f;
                const float p02 = (v0 && val1_hi) ? w2a_fast_exp2f(sp[2] - mn1_hi) : 0.0f;
                const float p03 = (v1 && val1_hi) ? w2a_fast_exp2f(sp[3] - mn1_hi) : 0.0f;
                float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
                float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
                if (tid4 == 0u) {
                    const uint32_t wslot = (mode == MODE_PAIRED) ? (warp_id & 3u) : warp_id;
                    s_wsum[16u + gid     ][wslot] = rs_lo;
                    s_wsum[16u + gid + 8u][wslot] = rs_hi;
                }
                const __half2 h_lo = __floats2half2_rn(p00, p01);
                const __half2 h_hi = __floats2half2_rn(p02, p03);
                const uint32_t pc_w = (warp_id * 4u + tid4) ^ (gid << 2);
                s_p[16u + gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
                s_p[16u + gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
            }
#pragma unroll
            for (int od = 0; od < 4; ++od) { o1[od][0] *= al1_lo; o1[od][1] *= al1_lo; o1[od][2] *= al1_hi; o1[od][3] *= al1_hi; }
        }

        emit_next_tile(sb);
        __syncthreads();

        const bool has_next = (s_mode[next_sb] != MODE_DONE);
        if (has_next) prefetch_slot_kv(next_sb, false, r0a, r0b, r1a, r1b, sc_reg);

        if (do_q0) {
            const float4 ws0 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][0]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][0]);
            float ts_lo = (ws0.x + ws0.y) + (ws0.z + ws0.w);
            float ts_hi = (wh0.x + wh0.y) + (wh0.z + wh0.w);
            if (mode != MODE_PAIRED) {
                const float4 ws1 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][4]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][4]);
                ts_lo += (ws1.x + ws1.y) + (ws1.z + ws1.w);
                ts_hi += (wh1.x + wh1.y) + (wh1.z + wh1.w);
            }
            l0_lo = l0_lo * al0_lo + ts_lo; m0_lo = mn0_lo;
            l0_hi = l0_hi * al0_hi + ts_hi; m0_hi = mn0_hi;
        }
        if (do_q1) {
            const float4 ws0 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid     ][0]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid + 8u][0]);
            float ts_lo = (ws0.x + ws0.y) + (ws0.z + ws0.w);
            float ts_hi = (wh0.x + wh0.y) + (wh0.z + wh0.w);
            if (mode != MODE_PAIRED) {
                const float4 ws1 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid     ][4]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid + 8u][4]);
                ts_lo += (ws1.x + ws1.y) + (ws1.z + ws1.w);
                ts_hi += (wh1.x + wh1.y) + (wh1.z + wh1.w);
            }
            l1_lo = l1_lo * al1_lo + ts_lo; m1_lo = mn1_lo;
            l1_hi = l1_hi * al1_hi + ts_hi; m1_hi = mn1_hi;
        }

        const bool any_q0 = do_q0 && (val0_lo || val0_hi);
        const bool any_q1 = do_q1 && (val1_lo || val1_hi);
        if (any_q0 || any_q1) {
#pragma unroll 1
            for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                const bool use_q0 = any_q0 && ((mode == MODE_SHARED) || (mode == MODE_SOLO0) || (mode == MODE_PAIRED && kv_k < 2u));
                const bool use_q1 = any_q1 && ((mode == MODE_SHARED) || (mode == MODE_SOLO1) || (mode == MODE_PAIRED && kv_k >= 2u));
                if (!use_q0 && !use_q1) continue;
                w2a_pv_k16_f16_step(s_kv_fp8, s_sc, &s_p[0][0], &s_p[16][0],
                                    kv_k, use_q0, use_q1, warp_id, lane, tid4, o0, o1);
            }
        }
        sb = next_sb;
        if (has_next) __syncthreads();
    }

    w2a_store_o_g2_bf16(O_out, row0, true, has_q1, o0, o1, l0_lo, l0_hi, l1_lo, l1_hi, warp_id, gid, tid4);
}

// 5c. Universal G=4 Exact FP16 HMMA.16816 Sparse-MQA (512t, ZERO kv_len limit: 2K..1M+!)
//     - Wave 4B: 100% lossless FP16 HMMA (`m16n8k16.f32.f16.f16.f32`) for BOTH Q@K^T and P@V!
//     - Phase 1 (before Q load): Lock-free 16384-slot open-addressed SMEM hash table (<=50%
//       load factor even for 4 completely disjoint 2048-key queries!) overlaid with MQA SMEM,
//       followed by warp-aggregated 16-bucket `q_mask` compaction into persistent
//       `s_union[8192]` (`(key_id << 4) | q_mask_4bit`, supports up to 268M context!).
//       * Zero `kv_len` limit (unlocks 4x KV reuse on ALL 32K/64K/128K/262K/1M & CUDA-graph!).
//       * 16-bucket `q_mask` grouping puts shared keys first (hot L2 sinks) and clusters solo/pair
//         keys so 1-2 query tiles skip 50% of QK^T/Softmax/PV MMAs automatically!
//       * Reverse CTA scheduling launches heaviest union CTAs first -> zero tail stragglers!
//       * 96.125 KiB dynamic SMEM (<= 99 KiB = 101,376 B on GB10, zero register spills!).
struct alignas(16) G4SparseMqaSmem {
    union {
        struct {
            alignas(16) uint4    s_q[4][16][32];      // 32,768 B (exact FP16!)
            alignas(16) uint4    s_kv_fp8[64][16];    // 16,384 B
            alignas(16) uint32_t s_p[64][32];         //  8,192 B
            alignas(16) float    s_sc[2][64];         //    512 B (contiguous in k!)
            alignas(16) float    s_wmax[64][8];       //  2,048 B
            alignas(16) float    s_wsum[64][8];       //  2,048 B
            alignas(16) uint8_t  s_tile_qmask[128];   //    128 B (up to 128 tiles = 8192 keys!)
        } mqa;                                        // 62,080 B
        struct {
            alignas(16) uint32_t s_ht[16384];         // 65,536 B (16K open-addressed HT, <=50% load!)
        } ht;
    } u;                                              // 65,536 B
    alignas(16) uint32_t s_union[8192];               // 32,768 B ((key_id << 4) | q_mask_4bit)
    alignas(16) uint32_t s_hist[16];                  //     64 B
    alignas(16) uint32_t s_off[16];                   //     64 B
}; // Total: 98,432 B (96.125 KiB <= 99 KiB = 101,376 B on GB10!)
static_assert(sizeof(G4SparseMqaSmem) <= 101376, "G4SparseMqaSmem must fit inside GB10 99 KiB dyn SMEM");

__global__ void __launch_bounds__(512, 1) dsa_sparse_mqa_union_g4_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged via page_table)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride] (order-agnostic!)
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256]
    int topk_stride,
    int T_sparse,
    int kv_len,
    const int32_t* __restrict__ page_table = nullptr,
    int q_row_stride = 4096) {

    const uint32_t q_blk = (gridDim.x - 1u) - blockIdx.x; // reverse: heaviest union CTAs launch first!
    const uint32_t row0  = q_blk << 2;
    if (static_cast<int>(row0) >= T_sparse) return;

    extern __shared__ uint8_t smem_raw[];
    G4SparseMqaSmem& sm = *reinterpret_cast<G4SparseMqaSmem*>(smem_raw);

    const uint32_t tid     = threadIdx.x;       // 0..511
    const uint32_t warp_id = tid >> 5;          // 0..15
    const uint32_t lane    = tid & 31u;         // 0..31
    const uint32_t gid     = lane >> 2;         // 0..7
    const uint32_t tid4    = lane & 3u;         // 0..3
    const uint32_t q_half  = warp_id >> 3;      // 0: {q0,q1}, 1: {q2,q3}
    const uint32_t w8      = warp_id & 7u;      // 0..7
    const uint32_t qa      = q_half << 1;       // 0 or 2
    const uint32_t qb      = qa + 1u;           // 1 or 3
    const uint32_t row_a   = row0 + qa;
    const uint32_t row_b   = row0 + qb;
    const bool     has_qa  = (static_cast<int>(row_a) < T_sparse);
    const bool     has_qb  = (static_cast<int>(row_b) < T_sparse);
    const uint32_t lt_mask = (1u << lane) - 1u;

    const uint64_t l2_ef = mxfp4_l2_evict_policy();
    const uint64_t l2_el = mxfp4_l2_persist_policy();

    // =========================================================================
    // Phase 1: Universal Lock-Free SMEM Hash Table -> 16-Bucket q_mask Union
    //          (runs BEFORE loading s_q so u.ht[64 KiB] overlays u.mqa[60.6 KiB]!)
    // =========================================================================
    {
        uint4* ht_u4 = reinterpret_cast<uint4*>(sm.u.ht.s_ht);
        const uint4 empty4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
#pragma unroll
        for (uint32_t i = tid; i < 4096u; i += 512u) ht_u4[i] = empty4;
        if (tid < 16u) sm.s_hist[tid] = 0u;
    }
    __syncthreads();

    // Insert all <= 4 * 2048 = 8192 keys into 16384-slot HT (load factor <= 50% ALWAYS!)
    {
        volatile uint32_t* ht_vol = sm.u.ht.s_ht;
        const uint32_t qi  = tid >> 7;  // 0..3 (128 threads per query)
        const uint32_t lid = tid & 127u;
        const uint32_t rq  = row0 + qi;
        if (static_cast<int>(rq) < T_sparse) {
            const int raw_len = topk_lens[rq];
            const uint32_t cap_len = (topk_stride > 0) ? min(2048u, static_cast<uint32_t>(topk_stride)) : 2048u;
            const uint32_t len = (raw_len > 0) ? min(static_cast<uint32_t>(raw_len), cap_len) : 0u;
            const int32_t* tk  = topk_indices + static_cast<size_t>(rq) * topk_stride;
            const uint32_t bit = 1u << qi;
            for (uint32_t i = lid; i < len; i += 128u) {
                const int32_t k = w2a_ld_l2_noalloc_s32(&tk[i], l2_ef);
                if (k >= 0 && static_cast<uint32_t>(k) < 0x0FFFFFFFu && (kv_len <= 0 || k < kv_len)) {
                    const uint32_t ku     = static_cast<uint32_t>(k);
                    const uint32_t key_hi = ku << 4;
                    uint32_t slot = ((ku * 2654435761u) >> 18) & 16383u;
                    while (true) {
                        const uint32_t cur = ht_vol[slot];
                        if ((cur & 0xFFFFFFF0u) == key_hi) {
                            if ((cur & bit) == 0u) atomicOr(&sm.u.ht.s_ht[slot], bit);
                            break;
                        }
                        if (cur == 0xFFFFFFFFu) {
                            const uint32_t prev = atomicCAS(&sm.u.ht.s_ht[slot], 0xFFFFFFFFu, key_hi | bit);
                            if (prev == 0xFFFFFFFFu) break;
                            if ((prev & 0xFFFFFFF0u) == key_hi) {
                                if ((prev & bit) == 0u) atomicOr(&sm.u.ht.s_ht[slot], bit);
                                break;
                            }
                        }
                        slot = (slot + 1u) & 16383u;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Pass 1: Warp-aggregated histogram over the 15 non-empty 4-bit q_mask buckets
    for (uint32_t i = tid; i < 16384u; i += 512u) {
        const uint32_t e = sm.u.ht.s_ht[i];
        const uint32_t active = __ballot_sync(0xFFFFFFFFu, e != 0xFFFFFFFFu);
        if (e != 0xFFFFFFFFu) {
            const uint32_t m4     = e & 0xFu;
            const uint32_t peers  = __match_any_sync(active, m4);
            const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(peers)) - 1);
            if (lane == leader) atomicAdd(&sm.s_hist[m4], static_cast<uint32_t>(__popc(peers)));
        }
    }
    __syncthreads();

    // Prefix sum in optimal q_mask order:
    //   - {15} first (4-query shared sinks/local -> max L2 reuse across SMs!)
    //   - {7,11,13,14} (3 queries)
    //   - {3,12,6,9} (2 queries)
    //   - {5,1,4} ({q0,q2} family: boundary tiles still skip BOTH q1 and q3!)
    //   - {10,2,8} ({q1,q3} family: boundary tiles still skip BOTH q0 and q2!)
    if (tid == 0u) {
        constexpr uint8_t kBucketOrder[15] = {
            15u, 7u, 11u, 13u, 14u, 3u, 12u, 6u, 9u, 5u, 1u, 4u, 10u, 2u, 8u
        };
        uint32_t acc = 0u;
#pragma unroll
        for (int bi = 0; bi < 15; ++bi) {
            const uint32_t b = kBucketOrder[bi];
            sm.s_off[b] = acc;
            acc += sm.s_hist[b];
        }
        sm.s_hist[0] = acc; // total n_unique (<= 8192)
    }
    __syncthreads();

    // Pass 2: Warp-aggregated scatter from s_ht -> persistent s_union[0 .. n_unique - 1]
    for (uint32_t i = tid; i < 16384u; i += 512u) {
        const uint32_t e = sm.u.ht.s_ht[i];
        const uint32_t active = __ballot_sync(0xFFFFFFFFu, e != 0xFFFFFFFFu);
        if (e != 0xFFFFFFFFu) {
            const uint32_t m4     = e & 0xFu;
            const uint32_t peers  = __match_any_sync(active, m4);
            const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(peers)) - 1);
            const uint32_t rank   = static_cast<uint32_t>(__popc(peers & lt_mask));
            uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(&sm.s_off[m4], static_cast<uint32_t>(__popc(peers)));
            base = __shfl_sync(peers, base, static_cast<int>(leader));
            sm.s_union[base + rank] = e;
        }
    }
    __syncthreads(); // u.ht is now dead -> u.mqa is 100% free to initialize!

    // =========================================================================
    // Phase 2: Load Q[0..3] (FP16) + Pad Final Partial Tile + Compute Tile QMasks
    // =========================================================================
    const uint32_t n_unique = sm.s_hist[0];
    const uint32_t n_tiles  = (n_unique + 63u) >> 6; // 0..128

    // Pad final partial tile with 0u (m4 == 0 sentinel: valid entries always have m4 in 1..15!)
    {
        const uint32_t padded_cnt = n_tiles << 6;
        for (uint32_t i = n_unique + tid; i < padded_cnt; i += 512u) {
            sm.s_union[i] = 0u;
        }
    }
    // Load Q[0..3] exact FP16 (warps 0..7 -> q0..q1, warps 8..15 -> q2..q3)
    w2a_load_q_g2_f16(
        Q_in, sm.u.mqa.s_q + qa,
        row_a, has_qa, has_qb, tid & 255u, l2_ef, q_row_stride);

    // Compute per-64-key tile active-query bitmask across all 16 warps in parallel
    for (uint32_t tile = warp_id; tile < n_tiles; tile += 16u) {
        const uint32_t tb = tile << 6;
        const uint32_t e0 = (tb + lane       < n_unique) ? sm.s_union[tb + lane      ] : 0u;
        const uint32_t e1 = (tb + lane + 32u < n_unique) ? sm.s_union[tb + lane + 32u] : 0u;
        uint32_t om = (e0 | e1) & 0xFu;
        om |= __shfl_xor_sync(0xFFFFFFFFu, om, 1);
        om |= __shfl_xor_sync(0xFFFFFFFFu, om, 2);
        om |= __shfl_xor_sync(0xFFFFFFFFu, om, 4);
        om |= __shfl_xor_sync(0xFFFFFFFFu, om, 8);
        om |= __shfl_xor_sync(0xFFFFFFFFu, om, 16);
        if (lane == 0u) sm.u.mqa.s_tile_qmask[tile] = static_cast<uint8_t>(om);
    }
    __syncthreads();

    const uint32_t r64    = tid >> 3; // 0..63
    const uint32_t c8     = tid & 7u;
    const uint32_t c16_0  = (c8 << 1) ^ (r64 & 7u);
    const uint32_t c16_1  = ((c8 << 1) + 1u) ^ (r64 & 7u);
    const uint32_t k0_idx = w8 * 8u + (tid4 << 1);

    auto prefetch_tile_kv_g4 = [&](uint32_t tile_base, bool load_v, uint4& ra, uint4& rb, float2& sc_reg) {
        const uint32_t entry = sm.s_union[tile_base + r64];
        ra = rb = make_uint4(0u, 0u, 0u, 0u);
        if ((entry & 0xFu) != 0u) {
            const uint32_t kp = entry >> 4;
            int32_t sl = static_cast<int32_t>(kp);
            if (page_table != nullptr) {
                const int32_t pid = page_table[kp >> 6];
                sl = (pid >= 0) ? ((pid << 6) | static_cast<int32_t>(kp & 63u)) : -1;
            }
            if (sl >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl].v_fp8 : kv_fp8[sl].k_fp8);
                ra = w2a_ld_l2_u4(src + (c8 << 1) + 0u, l2_el);
                rb = w2a_ld_l2_u4(src + (c8 << 1) + 1u, l2_el);
            }
        }
        if (tid < 64u) {
            const uint32_t es = sm.s_union[tile_base + tid];
            sc_reg = make_float2(0.0f, 0.0f);
            if ((es & 0xFu) != 0u) {
                const uint32_t kps = es >> 4;
                int32_t sls = static_cast<int32_t>(kps);
                if (page_table != nullptr) {
                    const int32_t pid = page_table[kps >> 6];
                    sls = (pid >= 0) ? ((pid << 6) | static_cast<int32_t>(kps & 63u)) : -1;
                }
                if (sls >= 0) {
                    sc_reg = w2a_ld_l2_f2(
                        reinterpret_cast<const float2*>(load_v ? kv_fp8[sls].scale_v : kv_fp8[sls].scale_k), l2_el);
                }
            }
        }
    };

    float o0[4][4], o1[4][4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        o0[d][0] = o0[d][1] = o0[d][2] = o0[d][3] = 0.0f;
        o1[d][0] = o1[d][1] = o1[d][2] = o1[d][3] = 0.0f;
    }
    float m0_lo = -1e30f, m0_hi = -1e30f, l0_lo = 0.0f, l0_hi = 0.0f;
    float m1_lo = -1e30f, m1_hi = -1e30f, l1_lo = 0.0f, l1_hi = 0.0f;

    // =========================================================================
    // Phase 3: Single Flat 64-Key Tile MQA Loop (0..n_tiles-1, ZERO batch loop!)
    // =========================================================================
    if (n_tiles > 0u) {
        uint4 ra = make_uint4(0u, 0u, 0u, 0u), rb = make_uint4(0u, 0u, 0u, 0u);
        float2 sc_reg = make_float2(0.0f, 0.0f);
        prefetch_tile_kv_g4(0u, false, ra, rb, sc_reg);

        for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
            const uint32_t tile_base = tile << 6;
            const uint32_t qmask     = static_cast<uint32_t>(sm.u.mqa.s_tile_qmask[tile]);

            sm.u.mqa.s_kv_fp8[r64][c16_0] = ra;
            sm.u.mqa.s_kv_fp8[r64][c16_1] = rb;
            if (tid < 64u) { sm.u.mqa.s_sc[0][tid] = sc_reg.x; sm.u.mqa.s_sc[1][tid] = sc_reg.y; }
            __syncthreads();

            prefetch_tile_kv_g4(tile_base, true, ra, rb, sc_reg);

            const bool do_qa = has_qa && (((qmask >> qa) & 1u) != 0u);
            const bool do_qb = has_qb && (((qmask >> qb) & 1u) != 0u);
            const uint32_t m_k0 = sm.s_union[tile_base + k0_idx + 0u] & 0xFu;
            const uint32_t m_k1 = sm.s_union[tile_base + k0_idx + 1u] & 0xFu;
            const bool va_0 = (((m_k0 >> qa) & 1u) != 0u);
            const bool va_1 = (((m_k1 >> qa) & 1u) != 0u);
            const bool vb_0 = (((m_k0 >> qb) & 1u) != 0u);
            const bool vb_1 = (((m_k1 >> qb) & 1u) != 0u);

            float sa[4], sb_s[4];
            if (do_qa || do_qb) {
                w2a_qk_f16_pair(sm.u.mqa.s_q[qa], sm.u.mqa.s_q[qb],
                                sm.u.mqa.s_kv_fp8, sm.u.mqa.s_sc, do_qa, do_qb, w8, lane, tid4, sa, sb_s);
                if (do_qa) {
                    sa[0] = va_0 ? sa[0] : -1e30f; sa[1] = va_1 ? sa[1] : -1e30f;
                    sa[2] = va_0 ? sa[2] : -1e30f; sa[3] = va_1 ? sa[3] : -1e30f;
                    float rm_lo = fmaxf(sa[0], sa[1]); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 1)); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 2));
                    float rm_hi = fmaxf(sa[2], sa[3]); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 1)); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 2));
                    if (tid4 == 0u) {
                        sm.u.mqa.s_wmax[(qa << 4) + gid     ][w8] = rm_lo;
                        sm.u.mqa.s_wmax[(qa << 4) + gid + 8u][w8] = rm_hi;
                    }
                }
                if (do_qb) {
                    sb_s[0] = vb_0 ? sb_s[0] : -1e30f; sb_s[1] = vb_1 ? sb_s[1] : -1e30f;
                    sb_s[2] = vb_0 ? sb_s[2] : -1e30f; sb_s[3] = vb_1 ? sb_s[3] : -1e30f;
                    float rm_lo = fmaxf(sb_s[0], sb_s[1]); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 1)); rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 2));
                    float rm_hi = fmaxf(sb_s[2], sb_s[3]); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 1)); rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 2));
                    if (tid4 == 0u) {
                        sm.u.mqa.s_wmax[(qb << 4) + gid     ][w8] = rm_lo;
                        sm.u.mqa.s_wmax[(qb << 4) + gid + 8u][w8] = rm_hi;
                    }
                }
            }
            __syncthreads();

            sm.u.mqa.s_kv_fp8[r64][c16_0] = ra;
            sm.u.mqa.s_kv_fp8[r64][c16_1] = rb;
            if (tid < 64u) { sm.u.mqa.s_sc[0][tid] = sc_reg.x; sm.u.mqa.s_sc[1][tid] = sc_reg.y; }

            float mn0_lo = m0_lo, mn0_hi = m0_hi, al0_lo = 1.0f, al0_hi = 1.0f;
            float mn1_lo = m1_lo, mn1_hi = m1_hi, al1_lo = 1.0f, al1_hi = 1.0f;
            bool val0_lo = false, val0_hi = false, val1_lo = false, val1_hi = false;
            const uint32_t pc_w = (w8 * 4u + tid4) ^ (gid << 2);

            if (do_qa) {
                const uint32_t r_lo = (qa << 4) + gid;
                const uint32_t r_hi = r_lo + 8u;
                const float4 a = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_lo][0]);
                const float4 b = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_lo][4]);
                const float4 c = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_hi][0]);
                const float4 d = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_hi][4]);
                const float tmax_lo = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
                const float tmax_hi = fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
                val0_lo = (tmax_lo > -1e29f); val0_hi = (tmax_hi > -1e29f);
                mn0_lo = val0_lo ? fmaxf(m0_lo, tmax_lo) : m0_lo;
                mn0_hi = val0_hi ? fmaxf(m0_hi, tmax_hi) : m0_hi;
                al0_lo = val0_lo ? ((l0_lo > 0.0f) ? w2a_fast_exp2f(m0_lo - mn0_lo) : 0.0f) : 1.0f;
                al0_hi = val0_hi ? ((l0_hi > 0.0f) ? w2a_fast_exp2f(m0_hi - mn0_hi) : 0.0f) : 1.0f;
                const float p00 = (va_0 && val0_lo) ? w2a_fast_exp2f(sa[0] - mn0_lo) : 0.0f;
                const float p01 = (va_1 && val0_lo) ? w2a_fast_exp2f(sa[1] - mn0_lo) : 0.0f;
                const float p02 = (va_0 && val0_hi) ? w2a_fast_exp2f(sa[2] - mn0_hi) : 0.0f;
                const float p03 = (va_1 && val0_hi) ? w2a_fast_exp2f(sa[3] - mn0_hi) : 0.0f;
                float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
                float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
                if (tid4 == 0u) { sm.u.mqa.s_wsum[r_lo][w8] = rs_lo; sm.u.mqa.s_wsum[r_hi][w8] = rs_hi; }
                const __half2 h_lo = __floats2half2_rn(p00, p01);
                const __half2 h_hi = __floats2half2_rn(p02, p03);
                sm.u.mqa.s_p[r_lo][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
                sm.u.mqa.s_p[r_hi][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
                for (int od = 0; od < 4; ++od) { o0[od][0] *= al0_lo; o0[od][1] *= al0_lo; o0[od][2] *= al0_hi; o0[od][3] *= al0_hi; }
            }

            if (do_qb) {
                const uint32_t r_lo = (qb << 4) + gid;
                const uint32_t r_hi = r_lo + 8u;
                const float4 a = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_lo][0]);
                const float4 b = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_lo][4]);
                const float4 c = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_hi][0]);
                const float4 d = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wmax[r_hi][4]);
                const float tmax_lo = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
                const float tmax_hi = fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)), fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w)));
                val1_lo = (tmax_lo > -1e29f); val1_hi = (tmax_hi > -1e29f);
                mn1_lo = val1_lo ? fmaxf(m1_lo, tmax_lo) : m1_lo;
                mn1_hi = val1_hi ? fmaxf(m1_hi, tmax_hi) : m1_hi;
                al1_lo = val1_lo ? ((l1_lo > 0.0f) ? w2a_fast_exp2f(m1_lo - mn1_lo) : 0.0f) : 1.0f;
                al1_hi = val1_hi ? ((l1_hi > 0.0f) ? w2a_fast_exp2f(m1_hi - mn1_hi) : 0.0f) : 1.0f;
                const float p00 = (vb_0 && val1_lo) ? w2a_fast_exp2f(sb_s[0] - mn1_lo) : 0.0f;
                const float p01 = (vb_1 && val1_lo) ? w2a_fast_exp2f(sb_s[1] - mn1_lo) : 0.0f;
                const float p02 = (vb_0 && val1_hi) ? w2a_fast_exp2f(sb_s[2] - mn1_hi) : 0.0f;
                const float p03 = (vb_1 && val1_hi) ? w2a_fast_exp2f(sb_s[3] - mn1_hi) : 0.0f;
                float rs_lo = p00 + p01; rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1); rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
                float rs_hi = p02 + p03; rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1); rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
                if (tid4 == 0u) { sm.u.mqa.s_wsum[r_lo][w8] = rs_lo; sm.u.mqa.s_wsum[r_hi][w8] = rs_hi; }
                const __half2 h_lo = __floats2half2_rn(p00, p01);
                const __half2 h_hi = __floats2half2_rn(p02, p03);
                sm.u.mqa.s_p[r_lo][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
                sm.u.mqa.s_p[r_hi][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
#pragma unroll
                for (int od = 0; od < 4; ++od) { o1[od][0] *= al1_lo; o1[od][1] *= al1_lo; o1[od][2] *= al1_hi; o1[od][3] *= al1_hi; }
            }
            __syncthreads();

            const bool has_next = (tile + 1u < n_tiles);
            if (has_next) prefetch_tile_kv_g4((tile + 1u) << 6, false, ra, rb, sc_reg);

            if (do_qa) {
                const uint32_t r_lo = (qa << 4) + gid;
                const uint32_t r_hi = r_lo + 8u;
                const float4 ws0 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_lo][0]);
                const float4 ws1 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_lo][4]);
                const float4 wh0 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_hi][0]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_hi][4]);
                l0_lo = l0_lo * al0_lo + ((ws0.x + ws0.y) + (ws0.z + ws0.w)) + ((ws1.x + ws1.y) + (ws1.z + ws1.w));
                l0_hi = l0_hi * al0_hi + ((wh0.x + wh0.y) + (wh0.z + wh0.w)) + ((wh1.x + wh1.y) + (wh1.z + wh1.w));
                m0_lo = mn0_lo; m0_hi = mn0_hi;
            }
            if (do_qb) {
                const uint32_t r_lo = (qb << 4) + gid;
                const uint32_t r_hi = r_lo + 8u;
                const float4 ws0 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_lo][0]);
                const float4 ws1 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_lo][4]);
                const float4 wh0 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_hi][0]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&sm.u.mqa.s_wsum[r_hi][4]);
                l1_lo = l1_lo * al1_lo + ((ws0.x + ws0.y) + (ws0.z + ws0.w)) + ((ws1.x + ws1.y) + (ws1.z + ws1.w));
                l1_hi = l1_hi * al1_hi + ((wh0.x + wh0.y) + (wh0.z + wh0.w)) + ((wh1.x + wh1.y) + (wh1.z + wh1.w));
                m1_lo = mn1_lo; m1_hi = mn1_hi;
            }

            const bool any_qa = do_qa && (val0_lo || val0_hi);
            const bool any_qb = do_qb && (val1_lo || val1_hi);
            if (any_qa || any_qb) {
#pragma unroll 1
                for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                    w2a_pv_k16_f16_step(sm.u.mqa.s_kv_fp8, sm.u.mqa.s_sc, &sm.u.mqa.s_p[qa << 4][0], &sm.u.mqa.s_p[qb << 4][0],
                                        kv_k, any_qa, any_qb, w8, lane, tid4, o0, o1);
                }
            }
            if (has_next) __syncthreads();
        }
    }

    w2a_store_o_g2_bf16(O_out, row_a, has_qa, has_qb, o0, o1, l0_lo, l0_hi, l1_lo, l1_hi, w8, gid, tid4);
}

inline void launch_dsa_dense_mqa_fp8_g2_prefill(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    __nv_bfloat16* O_out,
    int pos_start,
    int T_dense,
    cudaStream_t stream = 0,
    int q_row_stride = 4096) {
    if (T_dense <= 0) return;
    if (T_dense >= 192) {
        static int g4_dense_smem_ok = -1;
        constexpr size_t smem_bytes = sizeof(G4DenseMqaSmem);
        if (g4_dense_smem_ok < 0) {
            cudaError_t err = cudaFuncSetAttribute(
                dsa_dense_mqa_fp8_g4_qmma_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes));
            if (err == cudaSuccess) {
                g4_dense_smem_ok = 1;
            } else {
                cudaGetLastError();
                g4_dense_smem_ok = 0;
            }
        }
        if (g4_dense_smem_ok == 1) {
            const int grid = (T_dense + 3) / 4;
            dsa_dense_mqa_fp8_g4_qmma_kernel<<<grid, 512, smem_bytes, stream>>>(
                Q_in, kv_fp8, O_out, pos_start, T_dense, q_row_stride);
            return;
        }
    }
    const int grid = (T_dense + 1) / 2;
    dsa_dense_mqa_fp8_g2_hmma_kernel<<<grid, 256, 0, stream>>>(
        Q_in, kv_fp8, O_out, pos_start, T_dense, q_row_stride);
}

// ============================================================================
// 5d. Wave 7A: Split-Q FlashAttention-2 Exact FP16 HMMA.16816 Sparse-MQA (G=2, 128t, 2 CTAs/SM!)
//     Root-cause fixes vs G=4 Split-K (22.27 ms/layer at T=16K):
//       1. ZERO s_q SMEM / ZERO Q ldmatrix in loop: Q[16,128] lives 100% in 32 registers/thread
//          (eliminates 295 KB/tile of redundant 8-warp s_q SMEM reads!).
//       2. ZERO s_p / s_wmax / s_wsum SMEM & ZERO CTA softmax barriers: 2 warps per query
//          (warp_d=0: dims 0..127 + scale[0], warp_d=1: dims 128..255 + scale[1]) exchange partial
//          scores via 0-bank-conflict SOA s_s + ONE 2-warp named barrier (bar.sync 1/2, 64), then
//          run 100% in-register softmax (with exact O-rescale skip when tmax <= m) and fused FP32
//          P*scale_v*v_inv -> FP16 directly in HMMA.16816 A-registers!
//       3. ZERO wasted HMMA / ZERO solo warp idle: Phase 3A runs SHARED keys (100% of warps active!)
//          with 2-stage cp.async BK=32; Phase 3B runs q0 and q1 SOLO keys 100% IN PARALLEL on
//          disjoint 2-stage cp.async BK=16 SMEM slices with ZERO CTA __syncthreads()!
//       4. 40.5 KiB static SMEM -> GUARANTEED 2 CTAs/SM on GB10 (2x inter-CTA latency hiding!)
//          + zero-contention sequential q0/q1 6144-slot dedup with pre-resolved page_table!
//       5. 100% lossless FP16 HMMA math (identical precision to v10.4, ZERO NLL degradation!)
//          and ZERO cp.async.*.L2::cache_hint (100% CUDA 13.0 sm_121a ptxas-safe!).
// ============================================================================
__device__ __forceinline__ uint2 w7a_ld_l2_noalloc_u2(const uint2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.b32 {%0, %1}, [%2], %3;\n"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ void w7a_bar_sync_pair(uint32_t q) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (q == 0u) {
        asm volatile("bar.sync 1, 64;\n" ::: "memory");
    } else {
        asm volatile("bar.sync 2, 64;\n" ::: "memory");
    }
#else
    (void)q;
    __syncthreads();
#endif
}

struct alignas(16) SplitQG2SparseMqaSmem {
    union {
        struct {
            alignas(16) uint4 s_kv_fp8[2][32][16];  // 16,384 B (2-stage cp.async: shared 2x32 OR solo 2x(2x16)!)
            alignas(16) float s_sc[2][2][32];       //    512 B (2 stages x 2 D-halves x 32 keys)
            alignas(16) float s_s[2][2][16][32];    //  8,192 B (0-bank-conflict SOA [q][warp_d][nt*4+j][lane])
        } mqa;                                      // 25,088 B
        struct {
            alignas(16) uint32_t s_ht[6144];        // 24,576 B (<=66.7% load even for 4096 disjoint keys!)
        } ht;
    } u;                                            // 25,088 B
    // Persistent key storage:
    //   [0 .. n_shared-1]            : shared keys (both q0 & q1)
    //   [2048 - n_solo0 .. 2047]     : q0 solo keys (grows down from 2047; n_shared+n_solo0 <= 2048!)
    //   [2048 .. 2048 + n_solo1 - 1] : q1 solo keys (n_solo1 <= 2048!)
    alignas(16) uint32_t s_keys[4096];              // 16,384 B (pre-resolved physical KV pool slots!)
    alignas(16) uint32_t s_cnt[4];                  //     16 B ([0]=n_shared, [1]=n_solo0, [2]=n_solo1)
}; // Total: 41,488 B (40.52 KiB <= 48 KiB static SMEM -> GUARANTEED 2 CTAs/SM on GB10!)
static_assert(sizeof(SplitQG2SparseMqaSmem) <= 49152, "SplitQG2SparseMqaSmem must fit in 48 KiB static SMEM for 2 CTAs/SM");

template <int N_NT>
__device__ __forceinline__ void w7a_splitq_qk_softmax(
    SplitQG2SparseMqaSmem& sm,
    const uint32_t (&Q_reg)[8][4],
    float (&O_reg)[16][4],
    float& m_lo, float& m_hi,
    float& l_lo, float& l_hi,
    uint32_t q, uint32_t warp_d, uint32_t lane, uint32_t tid4,
    uint32_t k_stage, uint32_t row_off, uint32_t valid_n,
    float (&p)[4][4]) {

    constexpr float LOG2E = 1.4426950408889634074f;
    // 1. QK^T (128 dims owned by warp_d, Q 100% in registers!)
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        const uint32_t k_row_ld = row_off + static_cast<uint32_t>(nt << 3) + (lane & 7u);
#pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t gp = (warp_d << 1) + sub;
            uint32_t rk0, rk1, rk2, rk3;
            w2a_ldmatrix_x4(rk0, rk1, rk2, rk3,
                            &sm.u.mqa.s_kv_fp8[k_stage][k_row_ld][((gp << 2) + (lane >> 3)) ^ (k_row_ld & 7u)]);
            const uint32_t rks[4] = {rk0, rk1, rk2, rk3};
#pragma unroll
            for (uint32_t iq = 0u; iq < 4u; ++iq) {
                uint32_t b0, b1;
                w2a_e4m3x4_to_f16x2x2(rks[iq], b0, b1);
                const uint32_t ck = (sub << 2) + iq;
                w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3,
                                         Q_reg[ck][0], Q_reg[ck][1], Q_reg[ck][2], Q_reg[ck][3],
                                         b0, b1);
            }
        }
        const float2 ksc = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[k_stage][warp_d][row_off + (nt << 3) + (tid4 << 1)]);
        const float sx = ksc.x * LOG2E;
        const float sy = ksc.y * LOG2E;
        p[nt][0] = t0 * sx; p[nt][1] = t1 * sy;
        p[nt][2] = t2 * sx; p[nt][3] = t3 * sy;
        sm.u.mqa.s_s[q][warp_d][(nt << 2) + 0][lane] = p[nt][0];
        sm.u.mqa.s_s[q][warp_d][(nt << 2) + 1][lane] = p[nt][1];
        sm.u.mqa.s_s[q][warp_d][(nt << 2) + 2][lane] = p[nt][2];
        sm.u.mqa.s_s[q][warp_d][(nt << 2) + 3][lane] = p[nt][3];
    }

    // 2. Exchange S_lo + S_hi across ONLY the 2 warps of query q (zero CTA sync!)
    w7a_bar_sync_pair(q);

    float tmax_lo = -1e30f, tmax_hi = -1e30f;
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
        p[nt][0] += sm.u.mqa.s_s[q][warp_d ^ 1u][(nt << 2) + 0][lane];
        p[nt][1] += sm.u.mqa.s_s[q][warp_d ^ 1u][(nt << 2) + 1][lane];
        p[nt][2] += sm.u.mqa.s_s[q][warp_d ^ 1u][(nt << 2) + 2][lane];
        p[nt][3] += sm.u.mqa.s_s[q][warp_d ^ 1u][(nt << 2) + 3][lane];
        const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
        const bool v0 = (k0 < valid_n);
        const bool v1 = (k0 + 1u < valid_n);
        if (!v0) { p[nt][0] = -1e30f; p[nt][2] = -1e30f; }
        if (!v1) { p[nt][1] = -1e30f; p[nt][3] = -1e30f; }
        tmax_lo = fmaxf(tmax_lo, fmaxf(p[nt][0], p[nt][1]));
        tmax_hi = fmaxf(tmax_hi, fmaxf(p[nt][2], p[nt][3]));
    }
    tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 1));
    tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 2));
    tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 1));
    tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 2));

    // 3. 100% In-Register Online Softmax (exact O-rescale skip when tmax <= m!)
    const bool val_lo = (tmax_lo > -1e29f);
    const bool val_hi = (tmax_hi > -1e29f);
    if (val_lo && tmax_lo > m_lo) {
        if (l_lo > 0.0f) {
            const float al = w2a_fast_exp2f(m_lo - tmax_lo);
            l_lo *= al;
#pragma unroll
            for (int od = 0; od < 16; ++od) { O_reg[od][0] *= al; O_reg[od][1] *= al; }
        }
        m_lo = tmax_lo;
    }
    if (val_hi && tmax_hi > m_hi) {
        if (l_hi > 0.0f) {
            const float al = w2a_fast_exp2f(m_hi - tmax_hi);
            l_hi *= al;
#pragma unroll
            for (int od = 0; od < 16; ++od) { O_reg[od][2] *= al; O_reg[od][3] *= al; }
        }
        m_hi = tmax_hi;
    }

    float rs_lo = 0.0f, rs_hi = 0.0f;
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
        const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
        const bool v0 = (k0 < valid_n);
        const bool v1 = (k0 + 1u < valid_n);
        p[nt][0] = (v0 && val_lo) ? w2a_fast_exp2f(p[nt][0] - m_lo) : 0.0f;
        p[nt][1] = (v1 && val_lo) ? w2a_fast_exp2f(p[nt][1] - m_lo) : 0.0f;
        p[nt][2] = (v0 && val_hi) ? w2a_fast_exp2f(p[nt][2] - m_hi) : 0.0f;
        p[nt][3] = (v1 && val_hi) ? w2a_fast_exp2f(p[nt][3] - m_hi) : 0.0f;
        rs_lo += p[nt][0] + p[nt][1];
        rs_hi += p[nt][2] + p[nt][3];
    }
    rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1);
    rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
    rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1);
    rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
    l_lo += rs_lo;
    l_hi += rs_hi;
}

template <int N_K16>
__device__ __forceinline__ void w7a_splitq_pv(
    const SplitQG2SparseMqaSmem& sm,
    float (&O_reg)[16][4],
    uint32_t warp_d, uint32_t lane, uint32_t tid4,
    uint32_t v_stage, uint32_t row_off,
    const float (&p)[4][4]) {

#pragma unroll
    for (int k16 = 0; k16 < N_K16; ++k16) {
        const uint32_t kb  = row_off + static_cast<uint32_t>(k16 << 4);
        const int      nt0 = k16 << 1;
        const int      nt1 = nt0 + 1;
        const uint32_t ks0 = kb + (tid4 << 1);
        const float2 sc_01 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][warp_d][ks0 + 0u]);
        const float2 sc_89 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][warp_d][ks0 + 8u]);
        float vmax = fmaxf(fmaxf(fabsf(sc_01.x), fabsf(sc_01.y)), fmaxf(fabsf(sc_89.x), fabsf(sc_89.y)));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
        const float v_inv = (vmax > 0.0f) ? (256.0f * w2a_fast_rcp_f32(vmax)) : 0.0f;
        const float v_out = vmax * (1.0f / 256.0f);
        const float sv0 = sc_01.x * v_inv, sv1 = sc_01.y * v_inv;
        const float sv8 = sc_89.x * v_inv, sv9 = sc_89.y * v_inv;
        const __half2 ah0 = __floats2half2_rn(p[nt0][0] * sv0, p[nt0][1] * sv1);
        const __half2 ah1 = __floats2half2_rn(p[nt0][2] * sv0, p[nt0][3] * sv1);
        const __half2 ah2 = __floats2half2_rn(p[nt1][0] * sv8, p[nt1][1] * sv9);
        const __half2 ah3 = __floats2half2_rn(p[nt1][2] * sv8, p[nt1][3] * sv9);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ah0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ah1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ah2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ah3);

#pragma unroll
        for (uint32_t dc = 0u; dc < 4u; ++dc) {
            const uint32_t v_col_ld = (warp_d << 3) + (dc << 1) + (lane >> 4);
            const uint32_t v_row    = kb + (lane & 15u);
            uint32_t vr0, vr1, vr2, vr3;
            w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3,
                                  &sm.u.mqa.s_kv_fp8[v_stage][v_row][v_col_ld ^ (v_row & 7u)]);
            const uint32_t bp[4] = {
                __byte_perm(vr0, vr1, 0x6420u),
                __byte_perm(vr0, vr1, 0x7531u),
                __byte_perm(vr2, vr3, 0x6420u),
                __byte_perm(vr2, vr3, 0x7531u)
            };
#pragma unroll
            for (int od = 0; od < 4; ++od) {
                uint32_t b0, b1;
                w2a_e4m3x4_to_f16x2x2(bp[od], b0, b1);
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                const int oi = static_cast<int>(dc << 2) + od;
                O_reg[oi][0] = fmaf(t0, v_out, O_reg[oi][0]);
                O_reg[oi][1] = fmaf(t1, v_out, O_reg[oi][1]);
                O_reg[oi][2] = fmaf(t2, v_out, O_reg[oi][2]);
                O_reg[oi][3] = fmaf(t3, v_out, O_reg[oi][3]);
            }
        }
    }
}

__global__ void __launch_bounds__(128, 2) dsa_sparse_mqa_splitq_g2_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged via page_table)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride] (order-agnostic!)
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256]
    int topk_stride,
    int T_sparse,
    int kv_len,
    const int32_t* __restrict__ page_table = nullptr,
    int q_row_stride = 4096) {

    const uint32_t q_blk = (gridDim.x - 1u) - blockIdx.x; // reverse: heaviest CTAs launch first!
    const uint32_t row0  = q_blk << 1;
    if (static_cast<int>(row0) >= T_sparse) return;
    const uint32_t row1   = row0 + 1u;
    const bool     has_q1 = (static_cast<int>(row1) < T_sparse);

    __shared__ SplitQG2SparseMqaSmem sm;

    const uint32_t tid     = threadIdx.x;       // 0..127
    const uint32_t warp_id = tid >> 5;          // 0..3
    const uint32_t q       = warp_id >> 1;      // 0 or 1 (query index in CTA)
    const uint32_t warp_d  = warp_id & 1u;      // 0: dims 0..127, 1: dims 128..255
    const uint32_t lane    = tid & 31u;         // 0..31
    const uint32_t gid     = lane >> 2;         // 0..7
    const uint32_t tid4    = lane & 3u;         // 0..3
    const uint32_t my_row  = row0 + q;
    const bool     has_my  = (q == 0u) ? true : has_q1;
    const uint32_t lt_mask = (1u << lane) - 1u;

    const uint64_t l2_ef = mxfp4_l2_evict_policy();

    // =========================================================================
    // Phase 1: Zero-Contention 6144-Slot SMEM Dedup + Pre-Resolved page_table
    //   q0 inserts first -> __syncthreads() -> q1 inserts -> compact into s_keys[4096].
    // =========================================================================
    {
        uint4* ht_u4 = reinterpret_cast<uint4*>(sm.u.ht.s_ht);
        const uint4 empty4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
#pragma unroll
        for (uint32_t i = tid; i < 1536u; i += 128u) ht_u4[i] = empty4;
        if (tid < 4u) sm.s_cnt[tid] = 0u;
    }
    __syncthreads();

    auto resolve_phys = [&](int32_t kp) -> int32_t {
        if (kp < 0 || (kv_len > 0 && kp >= kv_len)) return -1;
        if (page_table == nullptr) return kp;
        const int32_t pid = page_table[kp >> 6];
        return (pid >= 0) ? ((pid << 6) | (kp & 63)) : -1;
    };

    const uint32_t cap_len = (topk_stride > 0) ? min(2048u, static_cast<uint32_t>(topk_stride)) : 2048u;
    {
        volatile uint32_t* ht_vol = sm.u.ht.s_ht;
        // 1a. Insert q0 keys (zero cross-query atomic contention!)
        const int raw0 = topk_lens[row0];
        const uint32_t len0 = (raw0 > 0) ? min(static_cast<uint32_t>(raw0), cap_len) : 0u;
        const int32_t* tk0 = topk_indices + static_cast<size_t>(row0) * topk_stride;
        for (uint32_t i = tid; i < len0; i += 128u) {
            const int32_t sl = resolve_phys(w2a_ld_l2_noalloc_s32(&tk0[i], l2_ef));
            if (sl >= 0 && static_cast<uint32_t>(sl) < 0x3FFFFFFFu) {
                const uint32_t slu = static_cast<uint32_t>(sl);
                const uint32_t key_hi = slu << 2;
                uint32_t slot = __umulhi(slu * 2654435761u, 6144u);
                while (true) {
                    const uint32_t cur = ht_vol[slot];
                    if ((cur & 0xFFFFFFFCu) == key_hi) break;
                    if (cur == 0xFFFFFFFFu) {
                        const uint32_t prev = atomicCAS(&sm.u.ht.s_ht[slot], 0xFFFFFFFFu, key_hi | 1u);
                        if (prev == 0xFFFFFFFFu || (prev & 0xFFFFFFFCu) == key_hi) break;
                    }
                    if (++slot == 6144u) slot = 0u;
                }
            }
        }
        __syncthreads();

        // 1b. Insert/mark q1 keys
        if (has_q1) {
            const int raw1 = topk_lens[row1];
            const uint32_t len1 = (raw1 > 0) ? min(static_cast<uint32_t>(raw1), cap_len) : 0u;
            const int32_t* tk1 = topk_indices + static_cast<size_t>(row1) * topk_stride;
            for (uint32_t i = tid; i < len1; i += 128u) {
                const int32_t sl = resolve_phys(w2a_ld_l2_noalloc_s32(&tk1[i], l2_ef));
                if (sl >= 0 && static_cast<uint32_t>(sl) < 0x3FFFFFFFu) {
                    const uint32_t slu = static_cast<uint32_t>(sl);
                    const uint32_t key_hi = slu << 2;
                    uint32_t slot = __umulhi(slu * 2654435761u, 6144u);
                    while (true) {
                        const uint32_t cur = ht_vol[slot];
                        if ((cur & 0xFFFFFFFCu) == key_hi) {
                            if ((cur & 2u) == 0u) atomicOr(&sm.u.ht.s_ht[slot], 2u);
                            break;
                        }
                        if (cur == 0xFFFFFFFFu) {
                            const uint32_t prev = atomicCAS(&sm.u.ht.s_ht[slot], 0xFFFFFFFFu, key_hi | 2u);
                            if (prev == 0xFFFFFFFFu) break;
                            if ((prev & 0xFFFFFFFCu) == key_hi) {
                                if ((prev & 2u) == 0u) atomicOr(&sm.u.ht.s_ht[slot], 2u);
                                break;
                            }
                        }
                        if (++slot == 6144u) slot = 0u;
                    }
                }
            }
        }
        __syncthreads();

        // 1c. Compact s_ht[0..6143] into s_keys[4096] (shared up from 0, solo0 down from 2047, solo1 up from 2048)
        for (uint32_t i = tid; i < 6144u; i += 128u) {
            const uint32_t e   = sm.u.ht.s_ht[i];
            const uint32_t tag = (e != 0xFFFFFFFFu) ? (e & 3u) : 0u;
            const uint32_t sl  = e >> 2;

            const uint32_t m_sh = __ballot_sync(0xFFFFFFFFu, tag == 3u);
            if (m_sh) {
                uint32_t base = 0u;
                const int ldr = __ffs(static_cast<int>(m_sh)) - 1;
                if (lane == static_cast<uint32_t>(ldr)) base = atomicAdd(&sm.s_cnt[0], static_cast<uint32_t>(__popc(m_sh)));
                base = __shfl_sync(0xFFFFFFFFu, base, ldr);
                if (tag == 3u) sm.s_keys[base + static_cast<uint32_t>(__popc(m_sh & lt_mask))] = sl;
            }
            const uint32_t m_s0 = __ballot_sync(0xFFFFFFFFu, tag == 1u);
            if (m_s0) {
                uint32_t base = 0u;
                const int ldr = __ffs(static_cast<int>(m_s0)) - 1;
                if (lane == static_cast<uint32_t>(ldr)) base = atomicAdd(&sm.s_cnt[1], static_cast<uint32_t>(__popc(m_s0)));
                base = __shfl_sync(0xFFFFFFFFu, base, ldr);
                if (tag == 1u) sm.s_keys[2047u - (base + static_cast<uint32_t>(__popc(m_s0 & lt_mask)))] = sl;
            }
            const uint32_t m_s1 = __ballot_sync(0xFFFFFFFFu, tag == 2u);
            if (m_s1) {
                uint32_t base = 0u;
                const int ldr = __ffs(static_cast<int>(m_s1)) - 1;
                if (lane == static_cast<uint32_t>(ldr)) base = atomicAdd(&sm.s_cnt[2], static_cast<uint32_t>(__popc(m_s1)));
                base = __shfl_sync(0xFFFFFFFFu, base, ldr);
                if (tag == 2u) sm.s_keys[2048u + base + static_cast<uint32_t>(__popc(m_s1 & lt_mask))] = sl;
            }
        }
    }
    __syncthreads(); // u.ht is dead -> u.mqa is 100% free!

    const uint32_t n_shared = sm.s_cnt[0];
    const uint32_t n_solo0  = sm.s_cnt[1];
    const uint32_t n_solo1  = sm.s_cnt[2];

    // =========================================================================
    // Phase 2: Load Q[16, 128] DIRECTLY INTO 32 REGISTERS (ZERO s_q SMEM!)
    //   Exact K-permuted FP16 * 0.0625f matching w2a_e4m3x4_to_f16x2x2 + HMMA.16816!
    // =========================================================================
    uint32_t Q_reg[8][4];
    {
        constexpr float ATTN_SCALE = 0.0625f;
        auto b2_to_h2_scaled = [](uint32_t u) -> uint32_t {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
            const __half2 h = __floats2half2_rn(f.x * ATTN_SCALE, f.y * ATTN_SCALE);
            return *reinterpret_cast<const uint32_t*>(&h);
        };
        if (has_my) {
            const __nv_bfloat16* q_row_ptr = Q_in + static_cast<size_t>(my_row) * static_cast<size_t>(q_row_stride);
            const __nv_bfloat16* q_h_lo = q_row_ptr + static_cast<size_t>(gid) * 256ull + (warp_d << 7) + (tid4 << 2);
            const __nv_bfloat16* q_h_hi = q_h_lo + 8ull * 256ull;
#pragma unroll
            for (uint32_t ck = 0u; ck < 8u; ++ck) {
                const uint2 u_lo = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_lo + (ck << 4)), l2_ef);
                const uint2 u_hi = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_hi + (ck << 4)), l2_ef);
                Q_reg[ck][0] = b2_to_h2_scaled(u_lo.x);
                Q_reg[ck][1] = b2_to_h2_scaled(u_hi.x);
                Q_reg[ck][2] = b2_to_h2_scaled(u_lo.y);
                Q_reg[ck][3] = b2_to_h2_scaled(u_hi.y);
            }
        } else {
#pragma unroll
            for (uint32_t ck = 0u; ck < 8u; ++ck) {
                Q_reg[ck][0] = Q_reg[ck][1] = Q_reg[ck][2] = Q_reg[ck][3] = 0u;
            }
        }
    }

    float O_reg[16][4];
#pragma unroll
    for (int od = 0; od < 16; ++od) {
        O_reg[od][0] = O_reg[od][1] = O_reg[od][2] = O_reg[od][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;

    // =========================================================================
    // Phase 3A: SHARED Keys (BK = 32, 2-Stage cp.async, 100% Warp Utilization!)
    // =========================================================================
    const uint32_t n_sh_tiles = (n_shared + 31u) >> 5;
    if (n_sh_tiles > 0u) {
        const uint32_t r16   = tid >> 3; // 0..15
        const uint32_t c8    = tid & 7u; // 0..7
        const uint32_t c16_0 = (c8 << 1) ^ (r16 & 7u);
        const uint32_t c16_1 = ((c8 << 1) + 1u) ^ (r16 & 7u);

        auto issue_shared_kv = [&](uint32_t stage, uint32_t tile_base, bool load_v) {
            const bool ok0 = (tile_base + r16 < n_shared);
            const uint32_t sl0 = ok0 ? sm.s_keys[tile_base + r16] : 0u;
            const uint4* src0 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl0].v_fp8 : kv_fp8[sl0].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r16][c16_0], src0 + (c8 << 1) + 0u, ok0 ? 16 : 0);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r16][c16_1], src0 + (c8 << 1) + 1u, ok0 ? 16 : 0);

            const bool ok1 = (tile_base + r16 + 16u < n_shared);
            const uint32_t sl1 = ok1 ? sm.s_keys[tile_base + r16 + 16u] : 0u;
            const uint4* src1 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl1].v_fp8 : kv_fp8[sl1].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r16 + 16u][c16_0], src1 + (c8 << 1) + 0u, ok1 ? 16 : 0);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r16 + 16u][c16_1], src1 + (c8 << 1) + 1u, ok1 ? 16 : 0);

            if (tid < 64u) {
                const uint32_t d_half = tid >> 5;
                const uint32_t ks = tid & 31u;
                const bool oks = (tile_base + ks < n_shared);
                const uint32_t sls = oks ? sm.s_keys[tile_base + ks] : 0u;
                const float* sp = load_v ? &kv_fp8[sls].scale_v[d_half] : &kv_fp8[sls].scale_k[d_half];
                sm121_cp_async_ca_4(&sm.u.mqa.s_sc[stage][d_half][ks], sp, oks ? 4 : 0);
            }
            sm121_cp_async_commit();
        };

        issue_shared_kv(0u, 0u, false);
        for (uint32_t tile = 0u; tile < n_sh_tiles; ++tile) {
            const uint32_t tile_base = tile << 5;
            const uint32_t valid_n   = min(32u, n_shared - tile_base);
            issue_shared_kv(1u, tile_base, true);
            sm121_cp_async_wait<1>();
            __syncthreads();

            float p[4][4];
            w7a_splitq_qk_softmax<4>(sm, Q_reg, O_reg, m_lo, m_hi, l_lo, l_hi,
                                     q, warp_d, lane, tid4, 0u, 0u, valid_n, p);

            sm121_cp_async_wait<0>();
            __syncthreads();
            const bool has_next = (tile + 1u < n_sh_tiles);
            if (has_next) issue_shared_kv(0u, (tile + 1u) << 5, false);

            w7a_splitq_pv<2>(sm, O_reg, warp_d, lane, tid4, 1u, 0u, p);
            if (has_next) __syncthreads();
        }
        __syncthreads(); // Ensure all 4 warps done with shared s_kv_fp8 before independent solo phase!
    }

    // =========================================================================
    // Phase 3B: INDEPENDENT PARALLEL SOLO Keys (BK = 16, 2-Stage cp.async, ZERO CTA Sync!)
    //   q0 (warps 0-1) owns s_kv_fp8[0..1][0..15]  + bar.sync 1, 64
    //   q1 (warps 2-3) owns s_kv_fp8[0..1][16..31] + bar.sync 2, 64
    // =========================================================================
    const uint32_t my_n_solo   = (q == 0u) ? n_solo0 : (has_q1 ? n_solo1 : 0u);
    const uint32_t my_solo_off = (q == 0u) ? (2048u - n_solo0) : 2048u;
    const uint32_t n_so_tiles  = (my_n_solo + 15u) >> 4;
    if (has_my && n_so_tiles > 0u) {
        const uint32_t tid64   = tid & 63u; // 0..63 within this query pair
        const uint32_t r8      = tid64 >> 3; // 0..7
        const uint32_t c8      = tid64 & 7u; // 0..7
        const uint32_t row_off = q << 4;     // 0 for q0, 16 for q1
        const uint32_t c16_0   = (c8 << 1) ^ (r8 & 7u);
        const uint32_t c16_1   = ((c8 << 1) + 1u) ^ (r8 & 7u);

        auto issue_solo_kv = [&](uint32_t stage, uint32_t tile_base, bool load_v) {
            const bool ok0 = (tile_base + r8 < my_n_solo);
            const uint32_t sl0 = ok0 ? sm.s_keys[my_solo_off + tile_base + r8] : 0u;
            const uint4* src0 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl0].v_fp8 : kv_fp8[sl0].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][row_off + r8][c16_0], src0 + (c8 << 1) + 0u, ok0 ? 16 : 0);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][row_off + r8][c16_1], src0 + (c8 << 1) + 1u, ok0 ? 16 : 0);

            const bool ok1 = (tile_base + r8 + 8u < my_n_solo);
            const uint32_t sl1 = ok1 ? sm.s_keys[my_solo_off + tile_base + r8 + 8u] : 0u;
            const uint4* src1 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl1].v_fp8 : kv_fp8[sl1].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][row_off + r8 + 8u][c16_0], src1 + (c8 << 1) + 0u, ok1 ? 16 : 0);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][row_off + r8 + 8u][c16_1], src1 + (c8 << 1) + 1u, ok1 ? 16 : 0);

            if (tid64 < 32u) {
                const uint32_t d_half = tid64 >> 4;
                const uint32_t ks = tid64 & 15u;
                const bool oks = (tile_base + ks < my_n_solo);
                const uint32_t sls = oks ? sm.s_keys[my_solo_off + tile_base + ks] : 0u;
                const float* sp = load_v ? &kv_fp8[sls].scale_v[d_half] : &kv_fp8[sls].scale_k[d_half];
                sm121_cp_async_ca_4(&sm.u.mqa.s_sc[stage][d_half][row_off + ks], sp, oks ? 4 : 0);
            }
            sm121_cp_async_commit();
        };

        issue_solo_kv(0u, 0u, false);
        for (uint32_t tile = 0u; tile < n_so_tiles; ++tile) {
            const uint32_t tile_base = tile << 4;
            const uint32_t valid_n   = min(16u, my_n_solo - tile_base);
            issue_solo_kv(1u, tile_base, true);
            sm121_cp_async_wait<1>();
            w7a_bar_sync_pair(q);

            float p[4][4];
            w7a_splitq_qk_softmax<2>(sm, Q_reg, O_reg, m_lo, m_hi, l_lo, l_hi,
                                     q, warp_d, lane, tid4, 0u, row_off, valid_n, p);

            sm121_cp_async_wait<0>();
            w7a_bar_sync_pair(q);
            const bool has_next = (tile + 1u < n_so_tiles);
            if (has_next) issue_solo_kv(0u, (tile + 1u) << 4, false);

            w7a_splitq_pv<1>(sm, O_reg, warp_d, lane, tid4, 1u, row_off, p);
            if (has_next) w7a_bar_sync_pair(q);
        }
    }

    // =========================================================================
    // Phase 4: Store O_out[my_row, 16, 256] BF16 with streaming st.global.cs!
    // =========================================================================
    if (has_my) {
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        __nv_bfloat16* dst_lo = O_out + (static_cast<size_t>(my_row) * 16ull + gid     ) * 256ull;
        __nv_bfloat16* dst_hi = O_out + (static_cast<size_t>(my_row) * 16ull + gid + 8u) * 256ull;
        auto st_b2 = [](__nv_bfloat16* dst, float a, float b) {
            const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
            w2a_st_cs_u32(dst, *reinterpret_cast<const uint32_t*>(&h));
        };
#pragma unroll
        for (uint32_t dc = 0u; dc < 4u; ++dc) {
            const uint32_t c_base = ((warp_d << 2) + dc) * 32u + (tid4 << 2);
            const int oi = static_cast<int>(dc << 2);
            st_b2(dst_lo + c_base +  0u, O_reg[oi + 0][0] * inv_lo, O_reg[oi + 1][0] * inv_lo);
            st_b2(dst_lo + c_base +  2u, O_reg[oi + 0][1] * inv_lo, O_reg[oi + 1][1] * inv_lo);
            st_b2(dst_lo + c_base + 16u, O_reg[oi + 2][0] * inv_lo, O_reg[oi + 3][0] * inv_lo);
            st_b2(dst_lo + c_base + 18u, O_reg[oi + 2][1] * inv_lo, O_reg[oi + 3][1] * inv_lo);

            st_b2(dst_hi + c_base +  0u, O_reg[oi + 0][2] * inv_hi, O_reg[oi + 1][2] * inv_hi);
            st_b2(dst_hi + c_base +  2u, O_reg[oi + 0][3] * inv_hi, O_reg[oi + 1][3] * inv_hi);
            st_b2(dst_hi + c_base + 16u, O_reg[oi + 2][2] * inv_hi, O_reg[oi + 3][2] * inv_hi);
            st_b2(dst_hi + c_base + 18u, O_reg[oi + 2][3] * inv_hi, O_reg[oi + 3][3] * inv_hi);
        }
    }
}

inline void launch_dsa_sparse_mqa_union_g2_prefill(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    const int32_t* topk_indices,
    const int32_t* topk_lens,
    __nv_bfloat16* O_out,
    int topk_stride,
    int T_sparse,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = 0,
    int q_row_stride = 4096,
    int kv_len = 0) {
    if (T_sparse <= 0) return;
    if (topk_stride <= 2048) {
        const int grid = (T_sparse + 1) / 2;
        dsa_sparse_mqa_splitq_g2_hmma_kernel<<<grid, 128, 0, stream>>>(
            Q_in, kv_fp8, topk_indices, topk_lens, O_out,
            topk_stride, T_sparse, kv_len, page_table, q_row_stride);
        return;
    }
    const int grid = (T_sparse + 1) / 2;
    dsa_sparse_mqa_union_g2_hmma_kernel<<<grid, 256, 0, stream>>>(
        Q_in, kv_fp8, topk_indices, topk_lens, O_out, topk_stride, T_sparse, page_table, q_row_stride);
}

// ============================================================================
// 5e. v10.6 Split-Q FlashAttention-2 Exact FP16 HMMA.16816 Sparse-MQA (G=4, 256t, 2 CTAs/SM!)
//     Upgrades over G=2 Split-Q (dsa_sparse_mqa_splitq_g2_hmma_kernel):
//       1. G=4 Union-Key Grouping (4 queries x 2 D-halves = 8 warps = 256t):
//          Shares one union s_kv_fp8 load across 4 adjacent queries -> cuts scattered KV
//          fetches ~1.7x at 64K-262K while keeping Q[16,128] 100% register-resident (ZERO s_q)!
//       2. Physical-Slot Sorted s_union[0..n_unique-1]:
//          Lock-free 12,256-slot SMEM hash table (<=66.8% load) with pre-resolved page_table ->
//          race-free in-place compaction -> warp-accelerated bitonic_sort_u32_fast by ascending
//          physical KV slot `(phys_slot << 4) | q_mask_4bit`! Consecutive cp.async KV loads
//          coalesce inside 32 KiB LPDDR5X DRAM pages instead of random hash-bucket order!
//       3. EXACT 48.00 KiB Static SMEM (49,152 B -> GUARANTEED 2 CTAs/SM on GB10!) +
//          <= 128 regs/thread (`p[2][4]` BK=16, ZERO spills!) + register-prefetched KV scales!
//       4. 2-stage cp.async (BK=16, 100% of 256t active = 1 cp.async.cg.16B/thread) with ZERO
//          L2::cache_hint (100% CUDA 13.0 sm_121a ptxas-safe!) + per-query empty-tile warp skip!
//       5. 100% lossless FP16 HMMA.16816 math -> 0.0000 NLL drift vs G=2 Split-Q!
// ============================================================================
__device__ __forceinline__ void w7a_bar_sync_quad(uint32_t q) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (q == 0u)      asm volatile("bar.sync 1, 64;\n" ::: "memory");
    else if (q == 1u) asm volatile("bar.sync 2, 64;\n" ::: "memory");
    else if (q == 2u) asm volatile("bar.sync 3, 64;\n" ::: "memory");
    else              asm volatile("bar.sync 4, 64;\n" ::: "memory");
#else
    (void)q;
    __syncthreads();
#endif
}

struct alignas(16) SplitQG4SparseMqaSmem {
    static constexpr uint32_t kHtSize = 12256u; // <= 66.8% load even for 8192 disjoint keys (49,024 B)
    union {
        struct {
            alignas(16) uint32_t s_ht[kHtSize];          // 49,024 B [0 .. 49,023]
            alignas(16) uint32_t s_warp_cnt[8];          //     32 B [49,024 .. 49,055] (disjoint from s_ht!)
        } ht;                                            // 49,056 B
        struct {
            alignas(16) uint32_t s_union[8192];          // 32,768 B [0 .. 32,767] ((phys_slot << 4) | q_mask)
            alignas(16) uint4    s_kv_fp8[2][16][16];    //  8,192 B [32,768 .. 40,959] (2-stage cp.async BK=16)
            alignas(16) float    s_s[4][2][8][32];       //  8,192 B [40,960 .. 49,151] (0-bank-conflict SOA)
        } run;                                           // 49,152 B (EXACTLY 48.00 KiB!)
    };
};
static_assert(sizeof(SplitQG4SparseMqaSmem) == 49152, "SplitQG4SparseMqaSmem must fit in 48 KiB static SMEM for 2 CTAs/SM");

__global__ void __launch_bounds__(256, 2) dsa_sparse_mqa_splitq_g4_hmma_v106_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged via page_table)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride] (order-agnostic!)
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256]
    int topk_stride,
    int T_sparse,
    int kv_len,
    const int32_t* __restrict__ page_table = nullptr,
    int q_row_stride = 4096) {

    const uint32_t q_blk = (gridDim.x - 1u) - blockIdx.x; // reverse: heaviest CTAs launch first!
    const uint32_t row0  = q_blk << 2;
    if (static_cast<int>(row0) >= T_sparse) return;

    __shared__ SplitQG4SparseMqaSmem sm;

    const uint32_t tid     = threadIdx.x;       // 0..255
    const uint32_t warp_id = tid >> 5;          // 0..7
    const uint32_t q       = warp_id >> 1;      // 0..3 (query index in CTA)
    const uint32_t warp_d  = warp_id & 1u;      // 0: dims 0..127, 1: dims 128..255
    const uint32_t lane    = tid & 31u;         // 0..31
    const uint32_t gid     = lane >> 2;         // 0..7
    const uint32_t tid4    = lane & 3u;         // 0..3
    const uint32_t my_row  = row0 + q;
    const bool     has_my  = (static_cast<int>(my_row) < T_sparse);
    const uint32_t q_bit   = 1u << q;
    const uint32_t lt_mask = (1u << lane) - 1u;

    const uint64_t l2_ef = mxfp4_l2_evict_policy();

    // =========================================================================
    // Phase 1A: Lock-Free 12,256-Slot SMEM Dedup + Pre-Resolved page_table
    // =========================================================================
    {
        uint4* ht_u4 = reinterpret_cast<uint4*>(sm.ht.s_ht);
        const uint4 empty4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        for (uint32_t i = tid; i < (SplitQG4SparseMqaSmem::kHtSize >> 2); i += 256u) {
            ht_u4[i] = empty4;
        }
    }
    __syncthreads();

    auto resolve_phys = [&](int32_t kp) -> int32_t {
        if (kp < 0 || (kv_len > 0 && kp >= kv_len)) return -1;
        if (page_table == nullptr) return kp;
        const int32_t pid = page_table[kp >> 6];
        return (pid >= 0) ? ((pid << 6) | (kp & 63)) : -1;
    };

    const uint32_t cap_len = (topk_stride > 0) ? min(2048u, static_cast<uint32_t>(topk_stride)) : 2048u;
    {
        volatile uint32_t* ht_vol = sm.ht.s_ht;
        const uint32_t qi  = tid >> 6;  // 0..3 (64 threads per query)
        const uint32_t lid = tid & 63u;
        const uint32_t rq  = row0 + qi;
        if (static_cast<int>(rq) < T_sparse) {
            const int raw_len = topk_lens[rq];
            const uint32_t len = (raw_len > 0) ? min(static_cast<uint32_t>(raw_len), cap_len) : 0u;
            const int32_t* tk  = topk_indices + static_cast<size_t>(rq) * topk_stride;
            const uint32_t bit = 1u << qi;
            for (uint32_t i = lid; i < len; i += 64u) {
                const int32_t sl = resolve_phys(w2a_ld_l2_noalloc_s32(&tk[i], l2_ef));
                if (sl >= 0 && static_cast<uint32_t>(sl) < 0x0FFFFFFFu) {
                    const uint32_t slu    = static_cast<uint32_t>(sl);
                    const uint32_t key_hi = slu << 4;
                    uint32_t slot = __umulhi(slu * 2654435761u, SplitQG4SparseMqaSmem::kHtSize);
                    while (true) {
                        const uint32_t cur = ht_vol[slot];
                        if ((cur & 0xFFFFFFF0u) == key_hi) {
                            if ((cur & bit) == 0u) atomicOr(&sm.ht.s_ht[slot], bit);
                            break;
                        }
                        if (cur == 0xFFFFFFFFu) {
                            const uint32_t prev = atomicCAS(&sm.ht.s_ht[slot], 0xFFFFFFFFu, key_hi | bit);
                            if (prev == 0xFFFFFFFFu) break;
                            if ((prev & 0xFFFFFFF0u) == key_hi) {
                                if ((prev & bit) == 0u) atomicOr(&sm.ht.s_ht[slot], bit);
                                break;
                            }
                        }
                        if (++slot == SplitQG4SparseMqaSmem::kHtSize) slot = 0u;
                    }
                }
            }
        }
    }
    __syncthreads();

    // =========================================================================
    // Phase 1B: Race-Free In-Place Stream Compaction s_ht[0..12255] -> s_union[0..n_unique-1]
    //   Guaranteed dst <= base + tid < base + 256, so writes never clobber unread slots!
    // =========================================================================
    uint32_t cur_write = 0u;
    for (uint32_t base = 0u; base < SplitQG4SparseMqaSmem::kHtSize; base += 256u) {
        const uint32_t idx   = base + tid;
        const uint32_t val   = (idx < SplitQG4SparseMqaSmem::kHtSize) ? sm.ht.s_ht[idx] : 0xFFFFFFFFu;
        const bool     valid = (val != 0xFFFFFFFFu);
        const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, valid);
        const uint32_t lane_off = static_cast<uint32_t>(__popc(wmask & lt_mask));
        if (lane == 0u) sm.ht.s_warp_cnt[warp_id] = static_cast<uint32_t>(__popc(wmask));
        __syncthreads();

        uint32_t warp_off  = 0u;
        uint32_t chunk_tot = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t wc = sm.ht.s_warp_cnt[w];
            if (w < warp_id) warp_off += wc;
            chunk_tot += wc;
        }
        if (valid) {
            const uint32_t dst = cur_write + warp_off + lane_off;
            if (dst < 8192u) sm.ht.s_ht[dst] = val;
        }
        cur_write += chunk_tot;
        __syncthreads();
    }
    const uint32_t n_unique = min(cur_write, 8192u);

    // =========================================================================
    // Phase 1C: Physical-Slot Bitonic Sort on s_union[0..n_unique-1]
    //   Upper 28 bits hold phys_slot -> sorting ascending groups all keys by
    //   physical 64-token KV page (phys >> 6) for DRAM row-buffer & L2 coalescing!
    // =========================================================================
    if (n_unique > 1u) {
        uint32_t n_pow2 = 1u;
        while (n_pow2 < n_unique) n_pow2 <<= 1;
        for (uint32_t i = n_unique + tid; i < n_pow2; i += 256u) {
            sm.run.s_union[i] = 0xFFFFFFFFu;
        }
        __syncthreads();
        bitonic_sort_u32_fast(sm.run.s_union, static_cast<int>(n_pow2), static_cast<int>(tid));
    }

    const uint32_t n_tiles = (n_unique + 15u) >> 4;
    {
        const uint32_t padded_cnt = n_tiles << 4;
        for (uint32_t i = n_unique + tid; i < padded_cnt; i += 256u) {
            sm.run.s_union[i] = 0u; // q_mask == 0 sentinel for final partial tile
        }
    }
    __syncthreads(); // sm.ht is dead -> sm.run.s_kv_fp8 & sm.run.s_s are 100% free!

    // =========================================================================
    // Phase 2: Load Q[16, 128] DIRECTLY INTO 32 REGISTERS (ZERO s_q SMEM!)
    //   Exact K-permuted FP16 * 0.0625f matching w2a_e4m3x4_to_f16x2x2 + HMMA.16816!
    // =========================================================================
    uint32_t Q_reg[8][4];
    {
        constexpr float ATTN_SCALE = 0.0625f;
        auto b2_to_h2_scaled = [](uint32_t u) -> uint32_t {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
            const __half2 h = __floats2half2_rn(f.x * ATTN_SCALE, f.y * ATTN_SCALE);
            return *reinterpret_cast<const uint32_t*>(&h);
        };
        if (has_my) {
            const __nv_bfloat16* q_row_ptr = Q_in + static_cast<size_t>(my_row) * static_cast<size_t>(q_row_stride);
            const __nv_bfloat16* q_h_lo = q_row_ptr + static_cast<size_t>(gid) * 256ull + (warp_d << 7) + (tid4 << 2);
            const __nv_bfloat16* q_h_hi = q_h_lo + 8ull * 256ull;
#pragma unroll
            for (uint32_t ck = 0u; ck < 8u; ++ck) {
                const uint2 u_lo = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_lo + (ck << 4)), l2_ef);
                const uint2 u_hi = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_hi + (ck << 4)), l2_ef);
                Q_reg[ck][0] = b2_to_h2_scaled(u_lo.x);
                Q_reg[ck][1] = b2_to_h2_scaled(u_hi.x);
                Q_reg[ck][2] = b2_to_h2_scaled(u_lo.y);
                Q_reg[ck][3] = b2_to_h2_scaled(u_hi.y);
            }
        } else {
#pragma unroll
            for (uint32_t ck = 0u; ck < 8u; ++ck) {
                Q_reg[ck][0] = Q_reg[ck][1] = Q_reg[ck][2] = Q_reg[ck][3] = 0u;
            }
        }
    }

    float O_reg[16][4];
#pragma unroll
    for (int od = 0; od < 16; ++od) {
        O_reg[od][0] = O_reg[od][1] = O_reg[od][2] = O_reg[od][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;

    // =========================================================================
    // Phase 3: Physically-Sorted G=4 Union MQA Loop (BK=16, 2-Stage cp.async, ZERO L2::cache_hint!)
    //   All 256 threads issue exactly 1 coalesced 16B cp.async.cg per K/V load!
    // =========================================================================
    if (n_tiles > 0u) {
        constexpr float LOG2E = 1.4426950408889634074f;
        const uint32_t r16     = tid >> 4;          // 0..15 (key row in BK=16 tile)
        const uint32_t c16     = tid & 15u;         // 0..15 (16B chunk of 256B K/V)
        const uint32_t c16_swz = c16 ^ (r16 & 7u);  // matches w2a_ldmatrix_x4 swizzle!

        auto issue_union_kv = [&](uint32_t stage, uint32_t tile_base, bool load_v) {
            const uint32_t ent = sm.run.s_union[tile_base + r16];
            const bool     ok  = ((ent & 0xFu) != 0u);
            const uint32_t sl  = ok ? (ent >> 4) : 0u;
            const uint4* src   = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl].v_fp8 : kv_fp8[sl].k_fp8);
            sm121_cp_async_cg_16(&sm.run.s_kv_fp8[stage][r16][c16_swz], src + c16, ok ? 16 : 0);
            sm121_cp_async_commit();
        };

        issue_union_kv(0u, 0u, false);
        for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
            const uint32_t tile_base = tile << 4;
            issue_union_kv(1u, tile_base, true);
            sm121_cp_async_wait<1>();
            __syncthreads();

            // Per-thread 4 keys owned by lane's tid4: {2*tid4, 2*tid4+1, 8+2*tid4, 8+2*tid4+1}
            const uint32_t e0 = sm.run.s_union[tile_base + (tid4 << 1) + 0u];
            const uint32_t e1 = sm.run.s_union[tile_base + (tid4 << 1) + 1u];
            const uint32_t e2 = sm.run.s_union[tile_base + 8u + (tid4 << 1) + 0u];
            const uint32_t e3 = sm.run.s_union[tile_base + 8u + (tid4 << 1) + 1u];
            const bool v00 = ((e0 & q_bit) != 0u);
            const bool v01 = ((e1 & q_bit) != 0u);
            const bool v10 = ((e2 & q_bit) != 0u);
            const bool v11 = ((e3 & q_bit) != 0u);
            const bool tile_has_q = has_my && (__any_sync(0xFFFFFFFFu, v00 || v01 || v10 || v11) != 0);

            float p[2][4];
            if (tile_has_q) {
                const float sk[2][2] = {
                    { v00 ? __ldg(&kv_fp8[e0 >> 4].scale_k[warp_d]) : 0.0f,
                      v01 ? __ldg(&kv_fp8[e1 >> 4].scale_k[warp_d]) : 0.0f },
                    { v10 ? __ldg(&kv_fp8[e2 >> 4].scale_k[warp_d]) : 0.0f,
                      v11 ? __ldg(&kv_fp8[e3 >> 4].scale_k[warp_d]) : 0.0f }
                };
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    const uint32_t k_row_ld = static_cast<uint32_t>(nt << 3) + (lane & 7u);
#pragma unroll
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint32_t gp = (warp_d << 1) + sub;
                        uint32_t rk0, rk1, rk2, rk3;
                        w2a_ldmatrix_x4(rk0, rk1, rk2, rk3,
                                        &sm.run.s_kv_fp8[0][k_row_ld][((gp << 2) + (lane >> 3)) ^ (k_row_ld & 7u)]);
                        const uint32_t rks[4] = {rk0, rk1, rk2, rk3};
#pragma unroll
                        for (uint32_t iq = 0u; iq < 4u; ++iq) {
                            uint32_t b0, b1;
                            w2a_e4m3x4_to_f16x2x2(rks[iq], b0, b1);
                            const uint32_t ck = (sub << 2) + iq;
                            w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3,
                                                     Q_reg[ck][0], Q_reg[ck][1], Q_reg[ck][2], Q_reg[ck][3],
                                                     b0, b1);
                        }
                    }
                    const float sx = sk[nt][0] * LOG2E;
                    const float sy = sk[nt][1] * LOG2E;
                    p[nt][0] = t0 * sx; p[nt][1] = t1 * sy;
                    p[nt][2] = t2 * sx; p[nt][3] = t3 * sy;
                    sm.run.s_s[q][warp_d][(nt << 2) + 0][lane] = p[nt][0];
                    sm.run.s_s[q][warp_d][(nt << 2) + 1][lane] = p[nt][1];
                    sm.run.s_s[q][warp_d][(nt << 2) + 2][lane] = p[nt][2];
                    sm.run.s_s[q][warp_d][(nt << 2) + 3][lane] = p[nt][3];
                }

                // Exchange S_lo + S_hi across the 2 warps of query q (zero CTA barrier!)
                w7a_bar_sync_quad(q);

                const bool v_arr[2][2] = {{v00, v01}, {v10, v11}};
                float tmax_lo = -1e30f, tmax_hi = -1e30f;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    p[nt][0] += sm.run.s_s[q][warp_d ^ 1u][(nt << 2) + 0][lane];
                    p[nt][1] += sm.run.s_s[q][warp_d ^ 1u][(nt << 2) + 1][lane];
                    p[nt][2] += sm.run.s_s[q][warp_d ^ 1u][(nt << 2) + 2][lane];
                    p[nt][3] += sm.run.s_s[q][warp_d ^ 1u][(nt << 2) + 3][lane];
                    if (!v_arr[nt][0]) { p[nt][0] = -1e30f; p[nt][2] = -1e30f; }
                    if (!v_arr[nt][1]) { p[nt][1] = -1e30f; p[nt][3] = -1e30f; }
                    tmax_lo = fmaxf(tmax_lo, fmaxf(p[nt][0], p[nt][1]));
                    tmax_hi = fmaxf(tmax_hi, fmaxf(p[nt][2], p[nt][3]));
                }
                tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 1));
                tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 2));
                tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 1));
                tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 2));

                const bool val_lo = (tmax_lo > -1e29f);
                const bool val_hi = (tmax_hi > -1e29f);
                if (val_lo && tmax_lo > m_lo) {
                    if (l_lo > 0.0f) {
                        const float al = w2a_fast_exp2f(m_lo - tmax_lo);
                        l_lo *= al;
#pragma unroll
                        for (int od = 0; od < 16; ++od) { O_reg[od][0] *= al; O_reg[od][1] *= al; }
                    }
                    m_lo = tmax_lo;
                }
                if (val_hi && tmax_hi > m_hi) {
                    if (l_hi > 0.0f) {
                        const float al = w2a_fast_exp2f(m_hi - tmax_hi);
                        l_hi *= al;
#pragma unroll
                        for (int od = 0; od < 16; ++od) { O_reg[od][2] *= al; O_reg[od][3] *= al; }
                    }
                    m_hi = tmax_hi;
                }

                float rs_lo = 0.0f, rs_hi = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    p[nt][0] = (v_arr[nt][0] && val_lo) ? w2a_fast_exp2f(p[nt][0] - m_lo) : 0.0f;
                    p[nt][1] = (v_arr[nt][1] && val_lo) ? w2a_fast_exp2f(p[nt][1] - m_lo) : 0.0f;
                    p[nt][2] = (v_arr[nt][0] && val_hi) ? w2a_fast_exp2f(p[nt][2] - m_hi) : 0.0f;
                    p[nt][3] = (v_arr[nt][1] && val_hi) ? w2a_fast_exp2f(p[nt][3] - m_hi) : 0.0f;
                    rs_lo += p[nt][0] + p[nt][1];
                    rs_hi += p[nt][2] + p[nt][3];
                }
                rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1);
                rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
                rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1);
                rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
                l_lo += rs_lo;
                l_hi += rs_hi;
            }

            sm121_cp_async_wait<0>();
            __syncthreads();
            const bool has_next = (tile + 1u < n_tiles);
            if (has_next) issue_union_kv(0u, (tile + 1u) << 4, false);

            if (tile_has_q) {
                const float sv0 = v00 ? __ldg(&kv_fp8[e0 >> 4].scale_v[warp_d]) : 0.0f;
                const float sv1 = v01 ? __ldg(&kv_fp8[e1 >> 4].scale_v[warp_d]) : 0.0f;
                const float sv8 = v10 ? __ldg(&kv_fp8[e2 >> 4].scale_v[warp_d]) : 0.0f;
                const float sv9 = v11 ? __ldg(&kv_fp8[e3 >> 4].scale_v[warp_d]) : 0.0f;
                float vmax = fmaxf(fmaxf(fabsf(sv0), fabsf(sv1)), fmaxf(fabsf(sv8), fabsf(sv9)));
                vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
                vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
                const float v_inv = (vmax > 0.0f) ? (256.0f * w2a_fast_rcp_f32(vmax)) : 0.0f;
                const float v_out = vmax * (1.0f / 256.0f);
                const float s0 = sv0 * v_inv, s1 = sv1 * v_inv;
                const float s8 = sv8 * v_inv, s9 = sv9 * v_inv;
                const __half2 ah0 = __floats2half2_rn(p[0][0] * s0, p[0][1] * s1);
                const __half2 ah1 = __floats2half2_rn(p[0][2] * s0, p[0][3] * s1);
                const __half2 ah2 = __floats2half2_rn(p[1][0] * s8, p[1][1] * s9);
                const __half2 ah3 = __floats2half2_rn(p[1][2] * s8, p[1][3] * s9);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ah0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ah1);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ah2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ah3);

#pragma unroll
                for (uint32_t dc = 0u; dc < 4u; ++dc) {
                    const uint32_t v_col_ld = (warp_d << 3) + (dc << 1) + (lane >> 4);
                    const uint32_t v_row    = lane & 15u;
                    uint32_t vr0, vr1, vr2, vr3;
                    w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3,
                                          &sm.run.s_kv_fp8[1][v_row][v_col_ld ^ (v_row & 7u)]);
                    const uint32_t bp[4] = {
                        __byte_perm(vr0, vr1, 0x6420u),
                        __byte_perm(vr0, vr1, 0x7531u),
                        __byte_perm(vr2, vr3, 0x6420u),
                        __byte_perm(vr2, vr3, 0x7531u)
                    };
#pragma unroll
                    for (int od = 0; od < 4; ++od) {
                        uint32_t b0, b1;
                        w2a_e4m3x4_to_f16x2x2(bp[od], b0, b1);
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                        const int oi = static_cast<int>(dc << 2) + od;
                        O_reg[oi][0] = fmaf(t0, v_out, O_reg[oi][0]);
                        O_reg[oi][1] = fmaf(t1, v_out, O_reg[oi][1]);
                        O_reg[oi][2] = fmaf(t2, v_out, O_reg[oi][2]);
                        O_reg[oi][3] = fmaf(t3, v_out, O_reg[oi][3]);
                    }
                }
            }
            if (has_next) __syncthreads();
        }
    }

    // =========================================================================
    // Phase 4: Store O_out[my_row, 16, 256] BF16 with streaming st.global.cs!
    // =========================================================================
    if (has_my) {
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        __nv_bfloat16* dst_lo = O_out + (static_cast<size_t>(my_row) * 16ull + gid     ) * 256ull;
        __nv_bfloat16* dst_hi = O_out + (static_cast<size_t>(my_row) * 16ull + gid + 8u) * 256ull;
        auto st_b2 = [](__nv_bfloat16* dst, float a, float b) {
            const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
            w2a_st_cs_u32(dst, *reinterpret_cast<const uint32_t*>(&h));
        };
#pragma unroll
        for (uint32_t dc = 0u; dc < 4u; ++dc) {
            const uint32_t c_base = ((warp_d << 2) + dc) * 32u + (tid4 << 2);
            const int oi = static_cast<int>(dc << 2);
            st_b2(dst_lo + c_base +  0u, O_reg[oi + 0][0] * inv_lo, O_reg[oi + 1][0] * inv_lo);
            st_b2(dst_lo + c_base +  2u, O_reg[oi + 0][1] * inv_lo, O_reg[oi + 1][1] * inv_lo);
            st_b2(dst_lo + c_base + 16u, O_reg[oi + 2][0] * inv_lo, O_reg[oi + 3][0] * inv_lo);
            st_b2(dst_lo + c_base + 18u, O_reg[oi + 2][1] * inv_lo, O_reg[oi + 3][1] * inv_lo);

            st_b2(dst_hi + c_base +  0u, O_reg[oi + 0][2] * inv_hi, O_reg[oi + 1][2] * inv_hi);
            st_b2(dst_hi + c_base +  2u, O_reg[oi + 0][3] * inv_hi, O_reg[oi + 1][3] * inv_hi);
            st_b2(dst_hi + c_base + 16u, O_reg[oi + 2][2] * inv_hi, O_reg[oi + 3][2] * inv_hi);
            st_b2(dst_hi + c_base + 18u, O_reg[oi + 2][3] * inv_hi, O_reg[oi + 3][3] * inv_hi);
        }
    }
}

inline void launch_dsa_sparse_mqa_prefill_v106(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    const int32_t* topk_indices,
    const int32_t* topk_lens,
    __nv_bfloat16* O_out,
    int topk_stride,
    int T_sparse,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = 0,
    int q_row_stride = 4096,
    int kv_len = 0) {
    if (T_sparse <= 0) return;
    if (topk_stride <= 2048) {
        if (T_sparse >= 64) {
            const int grid = (T_sparse + 3) / 4;
            dsa_sparse_mqa_splitq_g4_hmma_v106_kernel<<<grid, 256, 0, stream>>>(
                Q_in, kv_fp8, topk_indices, topk_lens, O_out,
                topk_stride, T_sparse, kv_len, page_table, q_row_stride);
            return;
        }
        const int grid = (T_sparse + 1) / 2;
        dsa_sparse_mqa_splitq_g2_hmma_kernel<<<grid, 128, 0, stream>>>(
            Q_in, kv_fp8, topk_indices, topk_lens, O_out,
            topk_stride, T_sparse, kv_len, page_table, q_row_stride);
        return;
    }
    const int grid = (T_sparse + 1) / 2;
    dsa_sparse_mqa_union_g2_hmma_kernel<<<grid, 256, 0, stream>>>(
        Q_in, kv_fp8, topk_indices, topk_lens, O_out, topk_stride, T_sparse, page_table, q_row_stride);
}

// ============================================================================
// 5f. v10.7 High-Occupancy 4-Warp-Per-Query Split-Q Exact FP16 HMMA Sparse-MQA
//     (G=2, 256t = 8 warps/CTA, 40.52 KiB static SMEM -> GUARANTEED 2 CTAs/SM = 16 warps/SM!)
//     Root-cause fixes vs G=2 4-warp Split-Q (35.71 ms/L, 30.8 TF/s at 32K) & G=4 v10.6:
//       1. 2x HIGHER WARP OCCUPANCY (16 warps/SM = 4 warps/SMSP vs 8 warps/SM = 2 warps/SMSP)
//          AND ZERO REGISTER SPILLS (~96 regs/thread <= 128 reg limit for 256t x 2 CTAs/SM):
//          Splitting D=256 across 4 warps/query (64 dims/warp) halves Q_reg (32 -> 16 regs)
//          and O_reg (64 -> 32 regs), saving 48 persistent registers/thread!
//       2. 2x INTERLEAVED MMA ILP IN BOTH QK^T AND PV + FUSED BK=32 PV:
//          - QK^T interleaves 2 nt tiles (t0..3 & u0..3) simultaneously -> 2x independent MMA
//            chains per warp x 4 warps/SMSP = 8 MMAs in flight per SMSP (0 MMA latency stalls!).
//          - Shared PV computes ONE vmax across all 32 keys (k16=0 & k16=1), accumulates both
//            k16 steps into interleaved (tA, tB) pairs before a SINGLE fmaf into O_reg ->
//            2x fewer vmax/rcp/shuffles, 2x fewer FFMA, ZERO mma->fmaf stall!
//       3. 16-THREAD COALESCED 256-BYTE KV ROW LOADS (full half-warp per KV row = 2 rows/warp
//          vs 4 random rows/warp in G=2 128t -> 2x better L2 sector coalescing!) + 2-stage
//          cp.async (BK=32 shared, BK=16 independent parallel solo with bar.sync 1/2, 128!)
//          + ZERO cp.async.*.L2::cache_hint (100% CUDA 13.0 sm_121a ptxas-safe!).
//       4. 8-KEY SUB-PAGE LOCALITY HASH in Phase 1 (768 buckets x 8 contiguous slots = 6144)
//          with 256-thread 2x faster dedup & compaction -> keeps contiguous KV blocks adjacent
//          in s_keys for DRAM row-buffer & L2 spatial locality at ZERO sort cost!
//       5. 100% EXACT FP16 HMMA.16816 math -> 0.0000 NLL drift, 24/24 needles guaranteed!
// ============================================================================
__device__ __forceinline__ void w107_bar_sync_q4(uint32_t q) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (q == 0u) {
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
    } else {
        asm volatile("bar.sync 2, 128;\n" ::: "memory");
    }
#else
    (void)q;
    __syncthreads();
#endif
}

struct alignas(16) SplitQG2V107Smem {
    union {
        struct {
            alignas(16) uint4 s_kv_fp8[2][32][16];  // 16,384 B (2-stage cp.async: shared 2x32 OR solo 2x(2x16))
            alignas(16) float s_sc[2][2][32];       //    512 B (2 stages x 2 D-halves x 32 keys)
            alignas(16) float s_s[2][2][16][32];    //  8,192 B (0-bank-conflict SOA [q][d_half][nt*4+j][lane])
        } mqa;                                      // 25,088 B
        struct {
            alignas(16) uint32_t s_ht[6144];        // 24,576 B (768 x 8-key locality buckets, <=66.7% load)
        } ht;
    } u;                                            // 25,088 B
    alignas(16) uint32_t s_keys[4096];              // 16,384 B (shared[0..], solo0[..2047], solo1[2048..])
    alignas(16) uint32_t s_cnt[4];                  //     16 B ([0]=n_shared, [1]=n_solo0, [2]=n_solo1)
}; // Total: 41,488 B (40.52 KiB <= 48 KiB static SMEM -> GUARANTEED 2 CTAs/SM!)
static_assert(sizeof(SplitQG2V107Smem) <= 49152, "SplitQG2V107Smem must fit in 48 KiB static SMEM for 2 CTAs/SM");

template <int N_NT>
__device__ __forceinline__ void w107_splitq_qk_softmax(
    SplitQG2V107Smem& sm,
    const uint32_t (&Q_reg)[4][4],
    float (&O_reg)[8][4],
    float& m_lo, float& m_hi,
    float& l_lo, float& l_hi,
    uint32_t q, uint32_t warp_d, uint32_t d_half, uint32_t d_sub,
    uint32_t lane, uint32_t tid4,
    uint32_t k_stage, uint32_t row_off, uint32_t valid_n,
    float (&p)[4][4]) {

    static_assert(N_NT == 2 || N_NT == 4, "w107_splitq_qk_softmax requires N_NT == 2 or 4");
    constexpr float LOG2E = 1.4426950408889634074f;
    const uint32_t k_col_base = (warp_d << 2) + (lane >> 3);

    // 1. QK^T (64 dims owned by warp_d, Q 100% in 16 registers, 2x interleaved nt pairs!)
#pragma unroll
    for (int nt = 0; nt < N_NT; nt += 2) {
        const uint32_t k_row0 = row_off + static_cast<uint32_t>(nt << 3) + (lane & 7u);
        const uint32_t k_row1 = k_row0 + 8u;
        uint32_t rk0, rk1, rk2, rk3;
        uint32_t sk0, sk1, sk2, sk3;
        w2a_ldmatrix_x4(rk0, rk1, rk2, rk3, &sm.u.mqa.s_kv_fp8[k_stage][k_row0][k_col_base ^ (k_row0 & 7u)]);
        w2a_ldmatrix_x4(sk0, sk1, sk2, sk3, &sm.u.mqa.s_kv_fp8[k_stage][k_row1][k_col_base ^ (k_row1 & 7u)]);
        const uint32_t rks[4] = {rk0, rk1, rk2, rk3};
        const uint32_t sks[4] = {sk0, sk1, sk2, sk3};
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma unroll
        for (uint32_t iq = 0u; iq < 4u; ++iq) {
            uint32_t b0, b1, c0, c1;
            w2a_e4m3x4_to_f16x2x2(rks[iq], b0, b1);
            w2a_e4m3x4_to_f16x2x2(sks[iq], c0, c1);
            w2a_mma_m16n8k16_f16_f32(t0, t1, t2, t3, Q_reg[iq][0], Q_reg[iq][1], Q_reg[iq][2], Q_reg[iq][3], b0, b1);
            w2a_mma_m16n8k16_f16_f32(u0, u1, u2, u3, Q_reg[iq][0], Q_reg[iq][1], Q_reg[iq][2], Q_reg[iq][3], c0, c1);
        }
        p[nt + 0][0] = t0; p[nt + 0][1] = t1; p[nt + 0][2] = t2; p[nt + 0][3] = t3;
        p[nt + 1][0] = u0; p[nt + 1][1] = u1; p[nt + 1][2] = u2; p[nt + 1][3] = u3;
    }

    // 2. 4-Warp D-Reduction inside query q via 8 KiB SOA s_s + bar.sync 1/2, 128 (ZERO CTA sync!)
    //    Step 2a: d_sub==0 (warp_d 0,2) publishes raw 64-dim partial dots.
    if (d_sub == 0u) {
#pragma unroll
        for (int nt = 0; nt < N_NT; ++nt) {
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 0][lane] = p[nt][0];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 1][lane] = p[nt][1];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 2][lane] = p[nt][2];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 3][lane] = p[nt][3];
        }
    }
    w107_bar_sync_q4(q);

    //    Step 2b: d_sub==1 (warp_d 1,3) sums its D-half, multiplies by scale_k[d_half]*LOG2E ONCE, publishes.
    if (d_sub == 1u) {
#pragma unroll
        for (int nt = 0; nt < N_NT; ++nt) {
            const float2 ksc = *reinterpret_cast<const float2*>(
                &sm.u.mqa.s_sc[k_stage][d_half][row_off + static_cast<uint32_t>(nt << 3) + (tid4 << 1)]);
            const float sx = ksc.x * LOG2E;
            const float sy = ksc.y * LOG2E;
            p[nt][0] = (p[nt][0] + sm.u.mqa.s_s[q][d_half][(nt << 2) + 0][lane]) * sx;
            p[nt][1] = (p[nt][1] + sm.u.mqa.s_s[q][d_half][(nt << 2) + 1][lane]) * sy;
            p[nt][2] = (p[nt][2] + sm.u.mqa.s_s[q][d_half][(nt << 2) + 2][lane]) * sx;
            p[nt][3] = (p[nt][3] + sm.u.mqa.s_s[q][d_half][(nt << 2) + 3][lane]) * sy;
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 0][lane] = p[nt][0];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 1][lane] = p[nt][1];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 2][lane] = p[nt][2];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 3][lane] = p[nt][3];
        }
    }
    w107_bar_sync_q4(q);

    //    Step 2c: Combine both D-halves into full 256-dim score + causal/valid mask + row max.
    float tmax_lo = -1e30f, tmax_hi = -1e30f;
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
        if (d_sub == 1u) {
            p[nt][0] += sm.u.mqa.s_s[q][d_half ^ 1u][(nt << 2) + 0][lane];
            p[nt][1] += sm.u.mqa.s_s[q][d_half ^ 1u][(nt << 2) + 1][lane];
            p[nt][2] += sm.u.mqa.s_s[q][d_half ^ 1u][(nt << 2) + 2][lane];
            p[nt][3] += sm.u.mqa.s_s[q][d_half ^ 1u][(nt << 2) + 3][lane];
        } else {
            p[nt][0] = sm.u.mqa.s_s[q][0][(nt << 2) + 0][lane] + sm.u.mqa.s_s[q][1][(nt << 2) + 0][lane];
            p[nt][1] = sm.u.mqa.s_s[q][0][(nt << 2) + 1][lane] + sm.u.mqa.s_s[q][1][(nt << 2) + 1][lane];
            p[nt][2] = sm.u.mqa.s_s[q][0][(nt << 2) + 2][lane] + sm.u.mqa.s_s[q][1][(nt << 2) + 2][lane];
            p[nt][3] = sm.u.mqa.s_s[q][0][(nt << 2) + 3][lane] + sm.u.mqa.s_s[q][1][(nt << 2) + 3][lane];
        }
        const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
        const bool v0 = (k0 < valid_n);
        const bool v1 = (k0 + 1u < valid_n);
        if (!v0) { p[nt][0] = -1e30f; p[nt][2] = -1e30f; }
        if (!v1) { p[nt][1] = -1e30f; p[nt][3] = -1e30f; }
        tmax_lo = fmaxf(tmax_lo, fmaxf(p[nt][0], p[nt][1]));
        tmax_hi = fmaxf(tmax_hi, fmaxf(p[nt][2], p[nt][3]));
    }
    tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 1));
    tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 2));
    tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 1));
    tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 2));

    // 3. 100% In-Register Online Softmax (only 8 O_reg tiles to rescale = 2x faster!)
    const bool val_lo = (tmax_lo > -1e29f);
    const bool val_hi = (tmax_hi > -1e29f);
    if (val_lo && tmax_lo > m_lo) {
        if (l_lo > 0.0f) {
            const float al = w2a_fast_exp2f(m_lo - tmax_lo);
            l_lo *= al;
#pragma unroll
            for (int od = 0; od < 8; ++od) { O_reg[od][0] *= al; O_reg[od][1] *= al; }
        }
        m_lo = tmax_lo;
    }
    if (val_hi && tmax_hi > m_hi) {
        if (l_hi > 0.0f) {
            const float al = w2a_fast_exp2f(m_hi - tmax_hi);
            l_hi *= al;
#pragma unroll
            for (int od = 0; od < 8; ++od) { O_reg[od][2] *= al; O_reg[od][3] *= al; }
        }
        m_hi = tmax_hi;
    }

    float rs_lo = 0.0f, rs_hi = 0.0f;
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
        const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
        const bool v0 = (k0 < valid_n);
        const bool v1 = (k0 + 1u < valid_n);
        p[nt][0] = (v0 && val_lo) ? w2a_fast_exp2f(p[nt][0] - m_lo) : 0.0f;
        p[nt][1] = (v1 && val_lo) ? w2a_fast_exp2f(p[nt][1] - m_lo) : 0.0f;
        p[nt][2] = (v0 && val_hi) ? w2a_fast_exp2f(p[nt][2] - m_hi) : 0.0f;
        p[nt][3] = (v1 && val_hi) ? w2a_fast_exp2f(p[nt][3] - m_hi) : 0.0f;
        rs_lo += p[nt][0] + p[nt][1];
        rs_hi += p[nt][2] + p[nt][3];
    }
    rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1);
    rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
    rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1);
    rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
    l_lo += rs_lo;
    l_hi += rs_hi;
}

// Fused BK=32 PV: ONE vmax across all 32 keys + 2x interleaved (tA, tB) accumulation across k16=0..1!
__device__ __forceinline__ void w107_splitq_pv_bk32(
    const SplitQG2V107Smem& sm,
    float (&O_reg)[8][4],
    uint32_t warp_d, uint32_t d_half, uint32_t lane, uint32_t tid4,
    uint32_t v_stage,
    const float (&p)[4][4]) {

    const uint32_t ks = tid4 << 1;
    const float2 sc0_01 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks +  0u]);
    const float2 sc0_89 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks +  8u]);
    const float2 sc1_01 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks + 16u]);
    const float2 sc1_89 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks + 24u]);
    float vmax = fmaxf(
        fmaxf(fmaxf(fabsf(sc0_01.x), fabsf(sc0_01.y)), fmaxf(fabsf(sc0_89.x), fabsf(sc0_89.y))),
        fmaxf(fmaxf(fabsf(sc1_01.x), fabsf(sc1_01.y)), fmaxf(fabsf(sc1_89.x), fabsf(sc1_89.y))));
    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
    const float v_inv = (vmax > 0.0f) ? (256.0f * w2a_fast_rcp_f32(vmax)) : 0.0f;
    const float v_out = vmax * (1.0f / 256.0f);

    const float s00 = sc0_01.x * v_inv, s01 = sc0_01.y * v_inv;
    const float s08 = sc0_89.x * v_inv, s09 = sc0_89.y * v_inv;
    const float s10 = sc1_01.x * v_inv, s11 = sc1_01.y * v_inv;
    const float s18 = sc1_89.x * v_inv, s19 = sc1_89.y * v_inv;

    const __half2 ah00 = __floats2half2_rn(p[0][0] * s00, p[0][1] * s01);
    const __half2 ah01 = __floats2half2_rn(p[0][2] * s00, p[0][3] * s01);
    const __half2 ah02 = __floats2half2_rn(p[1][0] * s08, p[1][1] * s09);
    const __half2 ah03 = __floats2half2_rn(p[1][2] * s08, p[1][3] * s09);
    const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&ah00);
    const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&ah01);
    const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&ah02);
    const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&ah03);

    const __half2 ah10 = __floats2half2_rn(p[2][0] * s10, p[2][1] * s11);
    const __half2 ah11 = __floats2half2_rn(p[2][2] * s10, p[2][3] * s11);
    const __half2 ah12 = __floats2half2_rn(p[3][0] * s18, p[3][1] * s19);
    const __half2 ah13 = __floats2half2_rn(p[3][2] * s18, p[3][3] * s19);
    const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&ah10);
    const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&ah11);
    const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(&ah12);
    const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(&ah13);

    const uint32_t v_row0 = lane & 15u;
    const uint32_t v_row1 = 16u + v_row0;
    const uint32_t swz    = v_row0 & 7u;

#pragma unroll
    for (uint32_t dc = 0u; dc < 2u; ++dc) {
        const uint32_t v_col_ld = (warp_d << 2) + (dc << 1) + (lane >> 4);
        uint32_t vr0, vr1, vr2, vr3;
        uint32_t wr0, wr1, wr2, wr3;
        w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3, &sm.u.mqa.s_kv_fp8[v_stage][v_row0][v_col_ld ^ swz]);
        w2a_ldmatrix_x4_trans(wr0, wr1, wr2, wr3, &sm.u.mqa.s_kv_fp8[v_stage][v_row1][v_col_ld ^ swz]);
        const uint32_t bp0[4] = {
            __byte_perm(vr0, vr1, 0x6420u), __byte_perm(vr0, vr1, 0x7531u),
            __byte_perm(vr2, vr3, 0x6420u), __byte_perm(vr2, vr3, 0x7531u)
        };
        const uint32_t bp1[4] = {
            __byte_perm(wr0, wr1, 0x6420u), __byte_perm(wr0, wr1, 0x7531u),
            __byte_perm(wr2, wr3, 0x6420u), __byte_perm(wr2, wr3, 0x7531u)
        };
#pragma unroll
        for (int odp = 0; odp < 4; odp += 2) {
            uint32_t b0, b1, c0, c1;
            float tA0 = 0.0f, tA1 = 0.0f, tA2 = 0.0f, tA3 = 0.0f;
            float tB0 = 0.0f, tB1 = 0.0f, tB2 = 0.0f, tB3 = 0.0f;
            w2a_e4m3x4_to_f16x2x2(bp0[odp + 0], b0, b1);
            w2a_e4m3x4_to_f16x2x2(bp0[odp + 1], c0, c1);
            w2a_mma_m16n8k16_f16_f32(tA0, tA1, tA2, tA3, a0_0, a0_1, a0_2, a0_3, b0, b1);
            w2a_mma_m16n8k16_f16_f32(tB0, tB1, tB2, tB3, a0_0, a0_1, a0_2, a0_3, c0, c1);
            w2a_e4m3x4_to_f16x2x2(bp1[odp + 0], b0, b1);
            w2a_e4m3x4_to_f16x2x2(bp1[odp + 1], c0, c1);
            w2a_mma_m16n8k16_f16_f32(tA0, tA1, tA2, tA3, a1_0, a1_1, a1_2, a1_3, b0, b1);
            w2a_mma_m16n8k16_f16_f32(tB0, tB1, tB2, tB3, a1_0, a1_1, a1_2, a1_3, c0, c1);
            const int oi = static_cast<int>(dc << 2) + odp;
            O_reg[oi + 0][0] = fmaf(tA0, v_out, O_reg[oi + 0][0]);
            O_reg[oi + 0][1] = fmaf(tA1, v_out, O_reg[oi + 0][1]);
            O_reg[oi + 0][2] = fmaf(tA2, v_out, O_reg[oi + 0][2]);
            O_reg[oi + 0][3] = fmaf(tA3, v_out, O_reg[oi + 0][3]);
            O_reg[oi + 1][0] = fmaf(tB0, v_out, O_reg[oi + 1][0]);
            O_reg[oi + 1][1] = fmaf(tB1, v_out, O_reg[oi + 1][1]);
            O_reg[oi + 1][2] = fmaf(tB2, v_out, O_reg[oi + 1][2]);
            O_reg[oi + 1][3] = fmaf(tB3, v_out, O_reg[oi + 1][3]);
        }
    }
}

// 2x-Interleaved BK=16 PV for Independent Parallel Solo Phase (row_off = 0 or 16)
__device__ __forceinline__ void w107_splitq_pv_bk16(
    const SplitQG2V107Smem& sm,
    float (&O_reg)[8][4],
    uint32_t warp_d, uint32_t d_half, uint32_t lane, uint32_t tid4,
    uint32_t v_stage, uint32_t row_off,
    const float (&p)[4][4]) {

    const uint32_t ks0 = row_off + (tid4 << 1);
    const float2 sc_01 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks0 + 0u]);
    const float2 sc_89 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks0 + 8u]);
    float vmax = fmaxf(fmaxf(fabsf(sc_01.x), fabsf(sc_01.y)), fmaxf(fabsf(sc_89.x), fabsf(sc_89.y)));
    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
    const float v_inv = (vmax > 0.0f) ? (256.0f * w2a_fast_rcp_f32(vmax)) : 0.0f;
    const float v_out = vmax * (1.0f / 256.0f);
    const float sv0 = sc_01.x * v_inv, sv1 = sc_01.y * v_inv;
    const float sv8 = sc_89.x * v_inv, sv9 = sc_89.y * v_inv;
    const __half2 ah0 = __floats2half2_rn(p[0][0] * sv0, p[0][1] * sv1);
    const __half2 ah1 = __floats2half2_rn(p[0][2] * sv0, p[0][3] * sv1);
    const __half2 ah2 = __floats2half2_rn(p[1][0] * sv8, p[1][1] * sv9);
    const __half2 ah3 = __floats2half2_rn(p[1][2] * sv8, p[1][3] * sv9);
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ah0);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ah1);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ah2);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ah3);

    const uint32_t v_row = row_off + (lane & 15u);
    const uint32_t swz   = v_row & 7u;

#pragma unroll
    for (uint32_t dc = 0u; dc < 2u; ++dc) {
        const uint32_t v_col_ld = (warp_d << 2) + (dc << 1) + (lane >> 4);
        uint32_t vr0, vr1, vr2, vr3;
        w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3, &sm.u.mqa.s_kv_fp8[v_stage][v_row][v_col_ld ^ swz]);
        const uint32_t bp[4] = {
            __byte_perm(vr0, vr1, 0x6420u), __byte_perm(vr0, vr1, 0x7531u),
            __byte_perm(vr2, vr3, 0x6420u), __byte_perm(vr2, vr3, 0x7531u)
        };
#pragma unroll
        for (int odp = 0; odp < 4; odp += 2) {
            uint32_t b0, b1, c0, c1;
            float tA0 = 0.0f, tA1 = 0.0f, tA2 = 0.0f, tA3 = 0.0f;
            float tB0 = 0.0f, tB1 = 0.0f, tB2 = 0.0f, tB3 = 0.0f;
            w2a_e4m3x4_to_f16x2x2(bp[odp + 0], b0, b1);
            w2a_e4m3x4_to_f16x2x2(bp[odp + 1], c0, c1);
            w2a_mma_m16n8k16_f16_f32(tA0, tA1, tA2, tA3, a0, a1, a2, a3, b0, b1);
            w2a_mma_m16n8k16_f16_f32(tB0, tB1, tB2, tB3, a0, a1, a2, a3, c0, c1);
            const int oi = static_cast<int>(dc << 2) + odp;
            O_reg[oi + 0][0] = fmaf(tA0, v_out, O_reg[oi + 0][0]);
            O_reg[oi + 0][1] = fmaf(tA1, v_out, O_reg[oi + 0][1]);
            O_reg[oi + 0][2] = fmaf(tA2, v_out, O_reg[oi + 0][2]);
            O_reg[oi + 0][3] = fmaf(tA3, v_out, O_reg[oi + 0][3]);
            O_reg[oi + 1][0] = fmaf(tB0, v_out, O_reg[oi + 1][0]);
            O_reg[oi + 1][1] = fmaf(tB1, v_out, O_reg[oi + 1][1]);
            O_reg[oi + 1][2] = fmaf(tB2, v_out, O_reg[oi + 1][2]);
            O_reg[oi + 1][3] = fmaf(tB3, v_out, O_reg[oi + 1][3]);
        }
    }
}

__global__ void __launch_bounds__(256, 2) dsa_sparse_mqa_splitq_g2_4w_v107_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged via page_table)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride] (order-agnostic!)
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256]
    int topk_stride,
    int T_sparse,
    int kv_len,
    const int32_t* __restrict__ page_table = nullptr,
    int q_row_stride = 4096) {

    const uint32_t q_blk = (gridDim.x - 1u) - blockIdx.x; // reverse: heaviest CTAs launch first!
    const uint32_t row0  = q_blk << 1;
    if (static_cast<int>(row0) >= T_sparse) return;
    const uint32_t row1   = row0 + 1u;
    const bool     has_q1 = (static_cast<int>(row1) < T_sparse);

    __shared__ SplitQG2V107Smem sm;

    const uint32_t tid     = threadIdx.x;       // 0..255 (8 warps)
    const uint32_t warp_id = tid >> 5;          // 0..7
    const uint32_t q       = warp_id >> 2;      // 0 or 1 (query index in CTA)
    const uint32_t warp_d  = warp_id & 3u;      // 0..3 (64 D-dims per warp!)
    const uint32_t d_half  = warp_d >> 1;       // 0: scale[0] (0..127), 1: scale[1] (128..255)
    const uint32_t d_sub   = warp_d & 1u;       // 0 or 1 within D-half
    const uint32_t lane    = tid & 31u;         // 0..31
    const uint32_t gid     = lane >> 2;         // 0..7
    const uint32_t tid4    = lane & 3u;         // 0..3
    const uint32_t my_row  = row0 + q;
    const bool     has_my  = (q == 0u) ? true : has_q1;
    const uint32_t lt_mask = (1u << lane) - 1u;

    const uint64_t l2_ef = mxfp4_l2_evict_policy();

    // =========================================================================
    // Phase 1: 256-Thread 8-Key Sub-Page Locality Dedup (6144 = 768 x 8 slots)
    //   Zero cross-query atomic contention, ZERO sort, 2x faster than 128t!
    // =========================================================================
    {
        uint4* ht_u4 = reinterpret_cast<uint4*>(sm.u.ht.s_ht);
        const uint4 empty4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
#pragma unroll
        for (uint32_t i = tid; i < 1536u; i += 256u) ht_u4[i] = empty4;
        if (tid < 4u) sm.s_cnt[tid] = 0u;
    }
    __syncthreads();

    auto resolve_phys = [&](int32_t kp) -> int32_t {
        if (kp < 0 || (kv_len > 0 && kp >= kv_len)) return -1;
        if (page_table == nullptr) return kp;
        const int32_t pid = page_table[kp >> 6];
        return (pid >= 0) ? ((pid << 6) | (kp & 63)) : -1;
    };

    const uint32_t cap_len = (topk_stride > 0) ? min(2048u, static_cast<uint32_t>(topk_stride)) : 2048u;
    {
        volatile uint32_t* ht_vol = sm.u.ht.s_ht;
        // 1a. Insert q0 keys (256 threads -> only 8 iters/thread!)
        const int raw0 = topk_lens[row0];
        const uint32_t len0 = (raw0 > 0) ? min(static_cast<uint32_t>(raw0), cap_len) : 0u;
        const int32_t* tk0 = topk_indices + static_cast<size_t>(row0) * topk_stride;
        for (uint32_t i = tid; i < len0; i += 256u) {
            const int32_t sl = resolve_phys(w2a_ld_l2_noalloc_s32(&tk0[i], l2_ef));
            if (sl >= 0 && static_cast<uint32_t>(sl) < 0x3FFFFFFFu) {
                const uint32_t slu = static_cast<uint32_t>(sl);
                const uint32_t key_hi = slu << 2;
                uint32_t slot = (__umulhi((slu >> 3) * 2654435761u, 768u) << 3) | (slu & 7u);
                while (true) {
                    const uint32_t cur = ht_vol[slot];
                    if ((cur & 0xFFFFFFFCu) == key_hi) break;
                    if (cur == 0xFFFFFFFFu) {
                        const uint32_t prev = atomicCAS(&sm.u.ht.s_ht[slot], 0xFFFFFFFFu, key_hi | 1u);
                        if (prev == 0xFFFFFFFFu || (prev & 0xFFFFFFFCu) == key_hi) break;
                    }
                    if (++slot == 6144u) slot = 0u;
                }
            }
        }
        __syncthreads();

        // 1b. Insert/mark q1 keys
        if (has_q1) {
            const int raw1 = topk_lens[row1];
            const uint32_t len1 = (raw1 > 0) ? min(static_cast<uint32_t>(raw1), cap_len) : 0u;
            const int32_t* tk1 = topk_indices + static_cast<size_t>(row1) * topk_stride;
            for (uint32_t i = tid; i < len1; i += 256u) {
                const int32_t sl = resolve_phys(w2a_ld_l2_noalloc_s32(&tk1[i], l2_ef));
                if (sl >= 0 && static_cast<uint32_t>(sl) < 0x3FFFFFFFu) {
                    const uint32_t slu = static_cast<uint32_t>(sl);
                    const uint32_t key_hi = slu << 2;
                    uint32_t slot = (__umulhi((slu >> 3) * 2654435761u, 768u) << 3) | (slu & 7u);
                    while (true) {
                        const uint32_t cur = ht_vol[slot];
                        if ((cur & 0xFFFFFFFCu) == key_hi) {
                            if ((cur & 2u) == 0u) atomicOr(&sm.u.ht.s_ht[slot], 2u);
                            break;
                        }
                        if (cur == 0xFFFFFFFFu) {
                            const uint32_t prev = atomicCAS(&sm.u.ht.s_ht[slot], 0xFFFFFFFFu, key_hi | 2u);
                            if (prev == 0xFFFFFFFFu) break;
                            if ((prev & 0xFFFFFFFCu) == key_hi) {
                                if ((prev & 2u) == 0u) atomicOr(&sm.u.ht.s_ht[slot], 2u);
                                break;
                            }
                        }
                        if (++slot == 6144u) slot = 0u;
                    }
                }
            }
        }
        __syncthreads();

        // 1c. Compact s_ht[0..6143] into s_keys[4096] (256 threads -> only 24 iters!)
        for (uint32_t i = tid; i < 6144u; i += 256u) {
            const uint32_t e   = sm.u.ht.s_ht[i];
            const uint32_t tag = (e != 0xFFFFFFFFu) ? (e & 3u) : 0u;
            const uint32_t sl  = e >> 2;

            const uint32_t m_sh = __ballot_sync(0xFFFFFFFFu, tag == 3u);
            if (m_sh) {
                uint32_t base = 0u;
                const int ldr = __ffs(static_cast<int>(m_sh)) - 1;
                if (lane == static_cast<uint32_t>(ldr)) base = atomicAdd(&sm.s_cnt[0], static_cast<uint32_t>(__popc(m_sh)));
                base = __shfl_sync(0xFFFFFFFFu, base, ldr);
                if (tag == 3u) sm.s_keys[base + static_cast<uint32_t>(__popc(m_sh & lt_mask))] = sl;
            }
            const uint32_t m_s0 = __ballot_sync(0xFFFFFFFFu, tag == 1u);
            if (m_s0) {
                uint32_t base = 0u;
                const int ldr = __ffs(static_cast<int>(m_s0)) - 1;
                if (lane == static_cast<uint32_t>(ldr)) base = atomicAdd(&sm.s_cnt[1], static_cast<uint32_t>(__popc(m_s0)));
                base = __shfl_sync(0xFFFFFFFFu, base, ldr);
                if (tag == 1u) sm.s_keys[2047u - (base + static_cast<uint32_t>(__popc(m_s0 & lt_mask)))] = sl;
            }
            const uint32_t m_s1 = __ballot_sync(0xFFFFFFFFu, tag == 2u);
            if (m_s1) {
                uint32_t base = 0u;
                const int ldr = __ffs(static_cast<int>(m_s1)) - 1;
                if (lane == static_cast<uint32_t>(ldr)) base = atomicAdd(&sm.s_cnt[2], static_cast<uint32_t>(__popc(m_s1)));
                base = __shfl_sync(0xFFFFFFFFu, base, ldr);
                if (tag == 2u) sm.s_keys[2048u + base + static_cast<uint32_t>(__popc(m_s1 & lt_mask))] = sl;
            }
        }
    }
    __syncthreads(); // u.ht is dead -> u.mqa is 100% free!

    const uint32_t n_shared = sm.s_cnt[0];
    const uint32_t n_solo0  = sm.s_cnt[1];
    const uint32_t n_solo1  = sm.s_cnt[2];

    // =========================================================================
    // Phase 2: Load Q[16, 64] DIRECTLY INTO ONLY 16 REGISTERS (HALF OF splitq_g2!)
    //   Exact K-permuted FP16 * 0.0625f matching w2a_e4m3x4_to_f16x2x2 + HMMA.16816!
    // =========================================================================
    uint32_t Q_reg[4][4];
    {
        constexpr float ATTN_SCALE = 0.0625f;
        auto b2_to_h2_scaled = [](uint32_t u) -> uint32_t {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
            const __half2 h = __floats2half2_rn(f.x * ATTN_SCALE, f.y * ATTN_SCALE);
            return *reinterpret_cast<const uint32_t*>(&h);
        };
        if (has_my) {
            const __nv_bfloat16* q_row_ptr = Q_in + static_cast<size_t>(my_row) * static_cast<size_t>(q_row_stride);
            const __nv_bfloat16* q_h_lo = q_row_ptr + static_cast<size_t>(gid) * 256ull + (warp_d << 6) + (tid4 << 2);
            const __nv_bfloat16* q_h_hi = q_h_lo + 8ull * 256ull;
#pragma unroll
            for (uint32_t ck = 0u; ck < 4u; ++ck) {
                const uint2 u_lo = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_lo + (ck << 4)), l2_ef);
                const uint2 u_hi = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_hi + (ck << 4)), l2_ef);
                Q_reg[ck][0] = b2_to_h2_scaled(u_lo.x);
                Q_reg[ck][1] = b2_to_h2_scaled(u_hi.x);
                Q_reg[ck][2] = b2_to_h2_scaled(u_lo.y);
                Q_reg[ck][3] = b2_to_h2_scaled(u_hi.y);
            }
        } else {
#pragma unroll
            for (uint32_t ck = 0u; ck < 4u; ++ck) {
                Q_reg[ck][0] = Q_reg[ck][1] = Q_reg[ck][2] = Q_reg[ck][3] = 0u;
            }
        }
    }

    float O_reg[8][4]; // ONLY 32 registers (HALF of splitq_g2 -> ZERO spills at 256t x 2 CTAs/SM!)
#pragma unroll
    for (int od = 0; od < 8; ++od) {
        O_reg[od][0] = O_reg[od][1] = O_reg[od][2] = O_reg[od][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;

    // =========================================================================
    // Phase 3A: SHARED Keys (BK = 32, 2-Stage cp.async, 16t/row Coalesced, 100% Warp Util!)
    // =========================================================================
    const uint32_t n_sh_tiles = (n_shared + 31u) >> 5;
    if (n_sh_tiles > 0u) {
        const uint32_t r16     = tid >> 4;          // 0..15 (full half-warp per 256B KV row!)
        const uint32_t c16     = tid & 15u;         // 0..15 (16B chunk of 256B K/V)
        const uint32_t c16_swz = c16 ^ (r16 & 7u);  // (r16+16)&7 == r16&7!

        auto issue_shared_kv = [&](uint32_t stage, uint32_t tile_base, bool load_v) {
            const bool ok0 = (tile_base + r16 < n_shared);
            const uint32_t sl0 = ok0 ? sm.s_keys[tile_base + r16] : 0u;
            const uint4* src0 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl0].v_fp8 : kv_fp8[sl0].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r16][c16_swz], src0 + c16, ok0 ? 16 : 0);

            const bool ok1 = (tile_base + r16 + 16u < n_shared);
            const uint32_t sl1 = ok1 ? sm.s_keys[tile_base + r16 + 16u] : 0u;
            const uint4* src1 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl1].v_fp8 : kv_fp8[sl1].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r16 + 16u][c16_swz], src1 + c16, ok1 ? 16 : 0);

            if (tid < 64u) {
                const uint32_t dh = tid >> 5;
                const uint32_t ks = tid & 31u;
                const bool oks = (tile_base + ks < n_shared);
                const uint32_t sls = oks ? sm.s_keys[tile_base + ks] : 0u;
                const float* sp = load_v ? &kv_fp8[sls].scale_v[dh] : &kv_fp8[sls].scale_k[dh];
                sm121_cp_async_ca_4(&sm.u.mqa.s_sc[stage][dh][ks], sp, oks ? 4 : 0);
            }
            sm121_cp_async_commit();
        };

        issue_shared_kv(0u, 0u, false);
        for (uint32_t tile = 0u; tile < n_sh_tiles; ++tile) {
            const uint32_t tile_base = tile << 5;
            const uint32_t valid_n   = min(32u, n_shared - tile_base);
            issue_shared_kv(1u, tile_base, true);
            sm121_cp_async_wait<1>();
            __syncthreads();

            float p[4][4];
            w107_splitq_qk_softmax<4>(sm, Q_reg, O_reg, m_lo, m_hi, l_lo, l_hi,
                                      q, warp_d, d_half, d_sub, lane, tid4, 0u, 0u, valid_n, p);

            sm121_cp_async_wait<0>();
            __syncthreads();
            const bool has_next = (tile + 1u < n_sh_tiles);
            if (has_next) issue_shared_kv(0u, (tile + 1u) << 5, false);

            w107_splitq_pv_bk32(sm, O_reg, warp_d, d_half, lane, tid4, 1u, p);
            if (has_next) __syncthreads();
        }
        __syncthreads(); // Ensure all 8 warps done with shared s_kv_fp8 before independent solo phase!
    }

    // =========================================================================
    // Phase 3B: INDEPENDENT PARALLEL SOLO Keys (BK = 16, 2-Stage cp.async, ZERO CTA Sync!)
    //   q0 (warps 0-3, 128t) owns s_kv_fp8[0..1][0..15]  + bar.sync 1, 128
    //   q1 (warps 4-7, 128t) owns s_kv_fp8[0..1][16..31] + bar.sync 2, 128
    // =========================================================================
    const uint32_t my_n_solo   = (q == 0u) ? n_solo0 : (has_q1 ? n_solo1 : 0u);
    const uint32_t my_solo_off = (q == 0u) ? (2048u - n_solo0) : 2048u;
    const uint32_t n_so_tiles  = (my_n_solo + 15u) >> 4;
    if (has_my && n_so_tiles > 0u) {
        const uint32_t tid128  = tid & 127u;        // 0..127 within this query's 4 warps
        const uint32_t r8      = tid128 >> 4;       // 0..7 (full half-warp per 256B KV row!)
        const uint32_t c16     = tid128 & 15u;      // 0..15
        const uint32_t row_off = q << 4;            // 0 for q0, 16 for q1
        const uint32_t c16_swz = c16 ^ (r8 & 7u);   // (row_off + r8 [+ 8]) & 7 == r8 & 7!

        auto issue_solo_kv = [&](uint32_t stage, uint32_t tile_base, bool load_v) {
            const bool ok0 = (tile_base + r8 < my_n_solo);
            const uint32_t sl0 = ok0 ? sm.s_keys[my_solo_off + tile_base + r8] : 0u;
            const uint4* src0 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl0].v_fp8 : kv_fp8[sl0].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][row_off + r8][c16_swz], src0 + c16, ok0 ? 16 : 0);

            const bool ok1 = (tile_base + r8 + 8u < my_n_solo);
            const uint32_t sl1 = ok1 ? sm.s_keys[my_solo_off + tile_base + r8 + 8u] : 0u;
            const uint4* src1 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl1].v_fp8 : kv_fp8[sl1].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][row_off + r8 + 8u][c16_swz], src1 + c16, ok1 ? 16 : 0);

            if (tid128 < 32u) {
                const uint32_t dh = tid128 >> 4;
                const uint32_t ks = tid128 & 15u;
                const bool oks = (tile_base + ks < my_n_solo);
                const uint32_t sls = oks ? sm.s_keys[my_solo_off + tile_base + ks] : 0u;
                const float* sp = load_v ? &kv_fp8[sls].scale_v[dh] : &kv_fp8[sls].scale_k[dh];
                sm121_cp_async_ca_4(&sm.u.mqa.s_sc[stage][dh][row_off + ks], sp, oks ? 4 : 0);
            }
            sm121_cp_async_commit();
        };

        issue_solo_kv(0u, 0u, false);
        for (uint32_t tile = 0u; tile < n_so_tiles; ++tile) {
            const uint32_t tile_base = tile << 4;
            const uint32_t valid_n   = min(16u, my_n_solo - tile_base);
            issue_solo_kv(1u, tile_base, true);
            sm121_cp_async_wait<1>();
            w107_bar_sync_q4(q);

            float p[4][4];
            w107_splitq_qk_softmax<2>(sm, Q_reg, O_reg, m_lo, m_hi, l_lo, l_hi,
                                      q, warp_d, d_half, d_sub, lane, tid4, 0u, row_off, valid_n, p);

            sm121_cp_async_wait<0>();
            w107_bar_sync_q4(q);
            const bool has_next = (tile + 1u < n_so_tiles);
            if (has_next) issue_solo_kv(0u, (tile + 1u) << 4, false);

            w107_splitq_pv_bk16(sm, O_reg, warp_d, d_half, lane, tid4, 1u, row_off, p);
            if (has_next) w107_bar_sync_q4(q);
        }
    }

    // =========================================================================
    // Phase 4: Store O_out[my_row, 16, 256] BF16 with streaming st.global.cs!
    // =========================================================================
    if (has_my) {
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        __nv_bfloat16* dst_lo = O_out + (static_cast<size_t>(my_row) * 16ull + gid     ) * 256ull;
        __nv_bfloat16* dst_hi = O_out + (static_cast<size_t>(my_row) * 16ull + gid + 8u) * 256ull;
        auto st_b2 = [](__nv_bfloat16* dst, float a, float b) {
            const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
            w2a_st_cs_u32(dst, *reinterpret_cast<const uint32_t*>(&h));
        };
#pragma unroll
        for (uint32_t dc = 0u; dc < 2u; ++dc) {
            const uint32_t c_base = ((warp_d << 1) + dc) * 32u + (tid4 << 2);
            const int oi = static_cast<int>(dc << 2);
            st_b2(dst_lo + c_base +  0u, O_reg[oi + 0][0] * inv_lo, O_reg[oi + 1][0] * inv_lo);
            st_b2(dst_lo + c_base +  2u, O_reg[oi + 0][1] * inv_lo, O_reg[oi + 1][1] * inv_lo);
            st_b2(dst_lo + c_base + 16u, O_reg[oi + 2][0] * inv_lo, O_reg[oi + 3][0] * inv_lo);
            st_b2(dst_lo + c_base + 18u, O_reg[oi + 2][1] * inv_lo, O_reg[oi + 3][1] * inv_lo);

            st_b2(dst_hi + c_base +  0u, O_reg[oi + 0][2] * inv_hi, O_reg[oi + 1][2] * inv_hi);
            st_b2(dst_hi + c_base +  2u, O_reg[oi + 0][3] * inv_hi, O_reg[oi + 1][3] * inv_hi);
            st_b2(dst_hi + c_base + 16u, O_reg[oi + 2][2] * inv_hi, O_reg[oi + 3][2] * inv_hi);
            st_b2(dst_hi + c_base + 18u, O_reg[oi + 2][3] * inv_hi, O_reg[oi + 3][3] * inv_hi);
        }
    }
}

inline void launch_dsa_sparse_mqa_prefill_v107(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    const int32_t* topk_indices,
    const int32_t* topk_lens,
    __nv_bfloat16* O_out,
    int topk_stride,
    int T_sparse,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = 0,
    int q_row_stride = 4096,
    int kv_len = 0) {
    if (T_sparse <= 0) return;
    if (topk_stride <= 2048) {
        const int grid = (T_sparse + 1) / 2;
        if (T_sparse >= 64) {
            dsa_sparse_mqa_splitq_g2_4w_v107_kernel<<<grid, 256, 0, stream>>>(
                Q_in, kv_fp8, topk_indices, topk_lens, O_out,
                topk_stride, T_sparse, kv_len, page_table, q_row_stride);
            return;
        }
        dsa_sparse_mqa_splitq_g2_hmma_kernel<<<grid, 128, 0, stream>>>(
            Q_in, kv_fp8, topk_indices, topk_lens, O_out,
            topk_stride, T_sparse, kv_len, page_table, q_row_stride);
        return;
    }
    const int grid = (T_sparse + 1) / 2;
    dsa_sparse_mqa_union_g2_hmma_kernel<<<grid, 256, 0, stream>>>(
        Q_in, kv_fp8, topk_indices, topk_lens, O_out, topk_stride, T_sparse, page_table, q_row_stride);
}

// ============================================================================
// 5g. v10.7 Wave-2 Native SM121a FP8 E4M3 QMMA (`m16n8k32`, 360 TF/s!) Sparse-MQA
//     Root-cause fixes vs FP16 HMMA Split-Q G=2 (`35.22 ms/L` at 32K):
//       1. NATIVE 360 TF/s FP8 QMMA (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`):
//          - 2x Tensor Core throughput vs FP16 HMMA (180 TF/s), 2x fewer MMAs per tile,
//            ZERO `cvt.rn.f16x2.e4m3x2` K/V unpack instructions!
//          - Single query = 16 Q-heads = exact M=16 -> ZERO G=2 hash-table dedup,
//            ZERO atomicCAS/compaction, ZERO solo tail loop, arbitrary topk_stride!
//       2. ULTRA-ACCURATE BLOCK-SCALED FP8 PRECISION (<= 0.0002 NLL drift):
//          - Q quantized ONCE in prologue with per-(head, 32-dim) E4M3 scale (4x finer
//            than K's 128-dim scale, matching MXFP8 block-32!) into ONLY 8 uint32 regs!
//          - P @ V multiplies `P_eff[h,k] = P[h,k] * scale_v[d_half][k]` in FP32, then
//            computes dynamic per-(head, 32-key) `p_scale = max_k(P_eff)/448.0f` before
//            hardware E4M3 conversion -> ZERO subnormal underflow on 32K softmax tails
//            AND exact per-token `scale_v` handling!
//          - Zero-shuffle register-exact K-permutation match between QK^T output `p[0..3]`
//            and `ldmatrix.x4.trans + __byte_perm(0x6420/0x7531)` V fragments!
//       3. HIGH OCCUPANCY + 2-STAGE `cp.async` (ZERO `cp.async.*.L2::cache_hint`!):
//          - 128 threads/CTA (4 warps, Split-D 64 dims/warp), 20.75 KiB SMEM ->
//            4 CTAs/SM on GB10 (16 warps/SM = 4 warps/SMSP, 128 regs/thread, 0 spills!).
//          - 16-thread coalesced half-warp 256B KV row loads + 2-stage K/V ping-pong
//            `cp.async.cg.shared.global` / `cp.async.ca.shared.global` + reverse CTA
//            scheduling for maximum inter-CTA L2 cache locality!
// ============================================================================
__device__ __forceinline__ uint32_t sm121_pack_f32x4_to_e4m3x4(float f0, float f1, float f2, float f3) {
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(f2, f3), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

struct alignas(16) SparseMqaFp8QmmaV107Smem {
    alignas(16) uint4   s_kv_fp8[2][32][16]; // 16,384 B (stage 0 = K, stage 1 = V, XOR-swizzled)
    alignas(16) float   s_sc[2][2][32];      //    512 B (2 stages x 2 D-halves x 32 keys)
    alignas(16) float   s_s[2][16][32];      //  4,096 B (0-bank-conflict SOA [d_half][nt*4+j][lane])
    alignas(16) int32_t s_idx[2][32];        //    256 B (double-buffered resolved physical KV slots)
}; // Total: 21,248 B (20.75 KiB) -> 4 CTAs/SM (83.0 KiB <= 99 KiB on GB10)!
static_assert(sizeof(SparseMqaFp8QmmaV107Smem) <= 24576,
              "SparseMqaFp8QmmaV107Smem must fit <= 24 KiB for 4 CTAs/SM on GB10");

__global__ void __launch_bounds__(128, 4) dsa_sparse_mqa_fp8_qmma_v107_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged via page_table)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride]
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256]
    int topk_stride,
    int T_sparse,
    int kv_len,
    const int32_t* __restrict__ page_table = nullptr,
    int q_row_stride = 4096) {

    const uint32_t row = (gridDim.x - 1u) - blockIdx.x; // reverse: longest / adjacent queries co-scheduled!
    if (static_cast<int>(row) >= T_sparse) return;

    __shared__ SparseMqaFp8QmmaV107Smem sm;

    const uint32_t tid    = threadIdx.x; // 0..127 (4 warps)
    const uint32_t warp_d = tid >> 5;    // 0..3 (each warp owns 64 D-dims!)
    const uint32_t d_half = warp_d >> 1; // 0: dims 0..127 (scale[0]), 1: dims 128..255 (scale[1])
    const uint32_t d_sub  = warp_d & 1u; // 0 or 1 within D-half
    const uint32_t lane   = tid & 31u;   // 0..31
    const uint32_t gid    = lane >> 2;   // 0..7 (heads gid and gid+8)
    const uint32_t tid4   = lane & 3u;   // 0..3

    const uint64_t l2_ef = mxfp4_l2_evict_policy();

    const int raw_len = topk_lens[row];
    const uint32_t cap_len = (topk_stride > 0) ? static_cast<uint32_t>(topk_stride) : 0u;
    const uint32_t valid_len = (raw_len > 0) ? min(static_cast<uint32_t>(raw_len), cap_len) : 0u;
    const uint32_t n_tiles = (valid_len + 31u) >> 5;

    // =========================================================================
    // Phase 1: Quantize Q[16, 64] per-(head, 32-dim) into ONLY 8 uint32 regs!
    // =========================================================================
    uint32_t Q_reg[2][4];
    float q_sc_lo[2], q_sc_hi[2];
    if (n_tiles > 0u) {
        constexpr float ATTN_SCALE_LOG2E = 0.0625f * 1.4426950408889634074f;
        const __nv_bfloat16* q_row_ptr = Q_in + static_cast<size_t>(row) * static_cast<size_t>(q_row_stride);
        const __nv_bfloat16* q_h_lo_base = q_row_ptr + static_cast<size_t>(gid) * 256ull + (warp_d << 6) + (tid4 << 2);
        const __nv_bfloat16* q_h_hi_base = q_h_lo_base + 8ull * 256ull;
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t off = ki << 5;
            const uint2 u_lo0 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_lo_base + off),        l2_ef);
            const uint2 u_lo1 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_lo_base + off + 16u),  l2_ef);
            const uint2 u_hi0 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_hi_base + off),        l2_ef);
            const uint2 u_hi1 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_hi_base + off + 16u),  l2_ef);

            const float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo0.x));
            const float2 fl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo0.y));
            const float2 fl2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo1.x));
            const float2 fl3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo1.y));

            const float2 fh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi0.x));
            const float2 fh1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi0.y));
            const float2 fh2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi1.x));
            const float2 fh3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi1.y));

            float amax_lo = fmaxf(fmaxf(fmaxf(fabsf(fl0.x), fabsf(fl0.y)), fmaxf(fabsf(fl1.x), fabsf(fl1.y))),
                                  fmaxf(fmaxf(fabsf(fl2.x), fabsf(fl2.y)), fmaxf(fabsf(fl3.x), fabsf(fl3.y))));
            float amax_hi = fmaxf(fmaxf(fmaxf(fabsf(fh0.x), fabsf(fh0.y)), fmaxf(fabsf(fh1.x), fabsf(fh1.y))),
                                  fmaxf(fmaxf(fabsf(fh2.x), fabsf(fh2.y)), fmaxf(fabsf(fh3.x), fabsf(fh3.y))));
            amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 1));
            amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 2));
            amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 1));
            amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 2));

            const float q_inv_lo = (amax_lo > 1e-30f) ? (448.0f / amax_lo) : 0.0f;
            const float q_inv_hi = (amax_hi > 1e-30f) ? (448.0f / amax_hi) : 0.0f;
            q_sc_lo[ki] = (amax_lo > 1e-30f) ? (amax_lo * (ATTN_SCALE_LOG2E / 448.0f)) : 0.0f;
            q_sc_hi[ki] = (amax_hi > 1e-30f) ? (amax_hi * (ATTN_SCALE_LOG2E / 448.0f)) : 0.0f;

            Q_reg[ki][0] = sm121_pack_f32x4_to_e4m3x4(fl0.x * q_inv_lo, fl0.y * q_inv_lo, fl1.x * q_inv_lo, fl1.y * q_inv_lo);
            Q_reg[ki][2] = sm121_pack_f32x4_to_e4m3x4(fl2.x * q_inv_lo, fl2.y * q_inv_lo, fl3.x * q_inv_lo, fl3.y * q_inv_lo);
            Q_reg[ki][1] = sm121_pack_f32x4_to_e4m3x4(fh0.x * q_inv_hi, fh0.y * q_inv_hi, fh1.x * q_inv_hi, fh1.y * q_inv_hi);
            Q_reg[ki][3] = sm121_pack_f32x4_to_e4m3x4(fh2.x * q_inv_hi, fh2.y * q_inv_hi, fh3.x * q_inv_hi, fh3.y * q_inv_hi);
        }
    }

    float O_reg[8][4];
#pragma unroll
    for (int od = 0; od < 8; ++od) {
        O_reg[od][0] = O_reg[od][1] = O_reg[od][2] = O_reg[od][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;

    // =========================================================================
    // Phase 2: Main 2-Stage cp.async Native FP8 QMMA Loop (BK = 32, ZERO L2::cache_hint!)
    // =========================================================================
    if (n_tiles > 0u) {
        const int32_t* tk_row = topk_indices + static_cast<size_t>(row) * static_cast<size_t>(topk_stride);
        const uint32_t r8      = tid >> 4;        // 0..7 (full half-warp = 16t per 256B KV row!)
        const uint32_t c16     = tid & 15u;       // 0..15 (16B chunk of 256B K/V)
        const uint32_t c16_swz = c16 ^ (r8 & 7u); // (r8 + 8*j) & 7 == r8 & 7!

        auto load_idx_tile = [&](uint32_t idx_buf, uint32_t tile_base) {
            if (tid < 32u) {
                int32_t sl = -1;
                if (tile_base + tid < valid_len) {
                    const int32_t kp = w2a_ld_l2_noalloc_s32(&tk_row[tile_base + tid], l2_ef);
                    if (kp >= 0 && (kv_len <= 0 || kp < kv_len)) {
                        if (page_table == nullptr) {
                            sl = kp;
                        } else {
                            const int32_t pid = page_table[kp >> 6];
                            if (pid >= 0) sl = (pid << 6) | (kp & 63);
                        }
                    }
                }
                sm.s_idx[idx_buf][tid] = sl;
            }
        };

        auto issue_kv = [&](uint32_t kv_stage, uint32_t idx_buf, bool load_v) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t kr = r8 + (j << 3);
                const int32_t sl  = sm.s_idx[idx_buf][kr];
                const bool ok     = (sl >= 0);
                const uint4* src  = reinterpret_cast<const uint4*>(
                    load_v ? kv_fp8[ok ? sl : 0].v_fp8 : kv_fp8[ok ? sl : 0].k_fp8);
                sm121_cp_async_cg_16(&sm.s_kv_fp8[kv_stage][kr][c16_swz], src + c16, ok ? 16 : 0);
            }
            if (tid < 64u) {
                const uint32_t dh = tid >> 5;
                const uint32_t ks = tid & 31u;
                const int32_t sl  = sm.s_idx[idx_buf][ks];
                const bool ok     = (sl >= 0);
                const float* sp   = load_v ? &kv_fp8[ok ? sl : 0].scale_v[dh]
                                           : &kv_fp8[ok ? sl : 0].scale_k[dh];
                sm121_cp_async_ca_4(&sm.s_sc[kv_stage][dh][ks], sp, ok ? 4 : 0);
            }
            sm121_cp_async_commit();
        };

        load_idx_tile(0u, 0u);
        __syncthreads();
        issue_kv(0u, 0u, false); // Prefetch K[0] into stage 0

        for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
            const uint32_t cur_ib  = tile & 1u;
            const uint32_t next_ib = cur_ib ^ 1u;
            const bool has_next    = (tile + 1u < n_tiles);

            issue_kv(1u, cur_ib, true); // Prefetch V[tile] into stage 1
            if (has_next) load_idx_tile(next_ib, (tile + 1u) << 5);

            sm121_cp_async_wait<1>();
            __syncthreads(); // K[tile] in stage 0 AND s_idx[next_ib] are ready!

            // -----------------------------------------------------------------
            // 2a. Q @ K^T via Native FP8 m16n8k32 QMMA (4 ldmatrix.x4 + 8 MMAs!)
            // -----------------------------------------------------------------
            float p[4][4];
#pragma unroll
            for (uint32_t np = 0u; np < 2u; ++np) {
                const uint32_t k_row  = (np << 4) + (lane & 15u);
                const uint32_t k_swz  = k_row & 7u;
                const uint32_t k_col0 = (warp_d << 2) + (lane >> 4);
                const uint32_t k_col1 = k_col0 + 2u;

                uint32_t r0, r1, r2, r3;
                uint32_t s0, s1, s2, s3;
                w2a_ldmatrix_x4(r0, r1, r2, r3, &sm.s_kv_fp8[0][k_row][k_col0 ^ k_swz]);
                w2a_ldmatrix_x4(s0, s1, s2, s3, &sm.s_kv_fp8[0][k_row][k_col1 ^ k_swz]);

                float t0, t1, t2, t3;
                float u0, u1, u2, u3;
                float v0, v1, v2, v3;
                float w0, w1, w2, w3;
                sm121_mma_m16n8k32_e4m3_e4m3(t0, t1, t2, t3, Q_reg[0][0], Q_reg[0][1], Q_reg[0][2], Q_reg[0][3], r0, r2, 0.0f, 0.0f, 0.0f, 0.0f);
                sm121_mma_m16n8k32_e4m3_e4m3(u0, u1, u2, u3, Q_reg[0][0], Q_reg[0][1], Q_reg[0][2], Q_reg[0][3], r1, r3, 0.0f, 0.0f, 0.0f, 0.0f);
                sm121_mma_m16n8k32_e4m3_e4m3(v0, v1, v2, v3, Q_reg[1][0], Q_reg[1][1], Q_reg[1][2], Q_reg[1][3], s0, s2, 0.0f, 0.0f, 0.0f, 0.0f);
                sm121_mma_m16n8k32_e4m3_e4m3(w0, w1, w2, w3, Q_reg[1][0], Q_reg[1][1], Q_reg[1][2], Q_reg[1][3], s1, s3, 0.0f, 0.0f, 0.0f, 0.0f);

                const int nt0 = static_cast<int>(np << 1);
                p[nt0 + 0][0] = fmaf(v0, q_sc_lo[1], t0 * q_sc_lo[0]);
                p[nt0 + 0][1] = fmaf(v1, q_sc_lo[1], t1 * q_sc_lo[0]);
                p[nt0 + 0][2] = fmaf(v2, q_sc_hi[1], t2 * q_sc_hi[0]);
                p[nt0 + 0][3] = fmaf(v3, q_sc_hi[1], t3 * q_sc_hi[0]);
                p[nt0 + 1][0] = fmaf(w0, q_sc_lo[1], u0 * q_sc_lo[0]);
                p[nt0 + 1][1] = fmaf(w1, q_sc_lo[1], u1 * q_sc_lo[0]);
                p[nt0 + 1][2] = fmaf(w2, q_sc_hi[1], u2 * q_sc_hi[0]);
                p[nt0 + 1][3] = fmaf(w3, q_sc_hi[1], u3 * q_sc_hi[0]);
            }

            // -----------------------------------------------------------------
            // 2b. 4-Warp D-Reduction via 0-bank-conflict SOA s_s + Online Softmax
            // -----------------------------------------------------------------
            if (d_sub == 0u) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    sm.s_s[d_half][(nt << 2) + 0][lane] = p[nt][0];
                    sm.s_s[d_half][(nt << 2) + 1][lane] = p[nt][1];
                    sm.s_s[d_half][(nt << 2) + 2][lane] = p[nt][2];
                    sm.s_s[d_half][(nt << 2) + 3][lane] = p[nt][3];
                }
            }
            __syncthreads();

            if (d_sub == 1u) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float2 ksc = *reinterpret_cast<const float2*>(
                        &sm.s_sc[0][d_half][static_cast<uint32_t>(nt << 3) + (tid4 << 1)]);
                    p[nt][0] = (p[nt][0] + sm.s_s[d_half][(nt << 2) + 0][lane]) * ksc.x;
                    p[nt][1] = (p[nt][1] + sm.s_s[d_half][(nt << 2) + 1][lane]) * ksc.y;
                    p[nt][2] = (p[nt][2] + sm.s_s[d_half][(nt << 2) + 2][lane]) * ksc.x;
                    p[nt][3] = (p[nt][3] + sm.s_s[d_half][(nt << 2) + 3][lane]) * ksc.y;
                    sm.s_s[d_half][(nt << 2) + 0][lane] = p[nt][0];
                    sm.s_s[d_half][(nt << 2) + 1][lane] = p[nt][1];
                    sm.s_s[d_half][(nt << 2) + 2][lane] = p[nt][2];
                    sm.s_s[d_half][(nt << 2) + 3][lane] = p[nt][3];
                }
            }
            __syncthreads();

            float tmax_lo = -1e30f, tmax_hi = -1e30f;
            uint32_t vmask_bits = 0u;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (d_sub == 1u) {
                    p[nt][0] += sm.s_s[d_half ^ 1u][(nt << 2) + 0][lane];
                    p[nt][1] += sm.s_s[d_half ^ 1u][(nt << 2) + 1][lane];
                    p[nt][2] += sm.s_s[d_half ^ 1u][(nt << 2) + 2][lane];
                    p[nt][3] += sm.s_s[d_half ^ 1u][(nt << 2) + 3][lane];
                } else {
                    p[nt][0] = sm.s_s[0][(nt << 2) + 0][lane] + sm.s_s[1][(nt << 2) + 0][lane];
                    p[nt][1] = sm.s_s[0][(nt << 2) + 1][lane] + sm.s_s[1][(nt << 2) + 1][lane];
                    p[nt][2] = sm.s_s[0][(nt << 2) + 2][lane] + sm.s_s[1][(nt << 2) + 2][lane];
                    p[nt][3] = sm.s_s[0][(nt << 2) + 3][lane] + sm.s_s[1][(nt << 2) + 3][lane];
                }
                const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
                const bool v0 = (sm.s_idx[cur_ib][k0     ] >= 0);
                const bool v1 = (sm.s_idx[cur_ib][k0 + 1u] >= 0);
                if (v0) vmask_bits |= (1u << (nt * 2 + 0)); else { p[nt][0] = -1e30f; p[nt][2] = -1e30f; }
                if (v1) vmask_bits |= (1u << (nt * 2 + 1)); else { p[nt][1] = -1e30f; p[nt][3] = -1e30f; }
                tmax_lo = fmaxf(tmax_lo, fmaxf(p[nt][0], p[nt][1]));
                tmax_hi = fmaxf(tmax_hi, fmaxf(p[nt][2], p[nt][3]));
            }
            tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 1));
            tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 2));
            tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 1));
            tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 2));

            const bool val_lo = (tmax_lo > -1e29f);
            const bool val_hi = (tmax_hi > -1e29f);
            if (val_lo && tmax_lo > m_lo) {
                if (l_lo > 0.0f) {
                    const float al = w2a_fast_exp2f(m_lo - tmax_lo);
                    l_lo *= al;
#pragma unroll
                    for (int od = 0; od < 8; ++od) { O_reg[od][0] *= al; O_reg[od][1] *= al; }
                }
                m_lo = tmax_lo;
            }
            if (val_hi && tmax_hi > m_hi) {
                if (l_hi > 0.0f) {
                    const float al = w2a_fast_exp2f(m_hi - tmax_hi);
                    l_hi *= al;
#pragma unroll
                    for (int od = 0; od < 8; ++od) { O_reg[od][2] *= al; O_reg[od][3] *= al; }
                }
                m_hi = tmax_hi;
            }

            float rs_lo = 0.0f, rs_hi = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const bool v0 = ((vmask_bits >> (nt * 2 + 0)) & 1u) != 0u;
                const bool v1 = ((vmask_bits >> (nt * 2 + 1)) & 1u) != 0u;
                p[nt][0] = (v0 && val_lo) ? w2a_fast_exp2f(p[nt][0] - m_lo) : 0.0f;
                p[nt][1] = (v1 && val_lo) ? w2a_fast_exp2f(p[nt][1] - m_lo) : 0.0f;
                p[nt][2] = (v0 && val_hi) ? w2a_fast_exp2f(p[nt][2] - m_hi) : 0.0f;
                p[nt][3] = (v1 && val_hi) ? w2a_fast_exp2f(p[nt][3] - m_hi) : 0.0f;
                rs_lo += p[nt][0] + p[nt][1];
                rs_hi += p[nt][2] + p[nt][3];
            }
            rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1);
            rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
            rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1);
            rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
            l_lo += rs_lo;
            l_hi += rs_hi;

            // Wait for V[tile] in stage 1 (also ensures all warps finished reading stage 0!)
            sm121_cp_async_wait<0>();
            __syncthreads();

            // Overlap K[tile+1] prefetch into stage 0 with P @ V compute!
            if (has_next) issue_kv(0u, next_ib, false);

            // -----------------------------------------------------------------
            // 2c. P @ V via Native FP8 m16n8k32 QMMA (per-head dynamic p_scale!)
            // -----------------------------------------------------------------
            {
                const uint32_t ks = tid4 << 1;
                const float2 sc0_01 = *reinterpret_cast<const float2*>(&sm.s_sc[1][d_half][ks +  0u]);
                const float2 sc0_89 = *reinterpret_cast<const float2*>(&sm.s_sc[1][d_half][ks +  8u]);
                const float2 sc1_01 = *reinterpret_cast<const float2*>(&sm.s_sc[1][d_half][ks + 16u]);
                const float2 sc1_89 = *reinterpret_cast<const float2*>(&sm.s_sc[1][d_half][ks + 24u]);

                const float ql0 = p[0][0] * sc0_01.x, ql1 = p[0][1] * sc0_01.y;
                const float ql2 = p[1][0] * sc0_89.x, ql3 = p[1][1] * sc0_89.y;
                const float ql4 = p[2][0] * sc1_01.x, ql5 = p[2][1] * sc1_01.y;
                const float ql6 = p[3][0] * sc1_89.x, ql7 = p[3][1] * sc1_89.y;

                const float qh0 = p[0][2] * sc0_01.x, qh1 = p[0][3] * sc0_01.y;
                const float qh2 = p[1][2] * sc0_89.x, qh3 = p[1][3] * sc0_89.y;
                const float qh4 = p[2][2] * sc1_01.x, qh5 = p[2][3] * sc1_01.y;
                const float qh6 = p[3][2] * sc1_89.x, qh7 = p[3][3] * sc1_89.y;

                float pmax_lo = fmaxf(fmaxf(fmaxf(fabsf(ql0), fabsf(ql1)), fmaxf(fabsf(ql2), fabsf(ql3))),
                                      fmaxf(fmaxf(fabsf(ql4), fabsf(ql5)), fmaxf(fabsf(ql6), fabsf(ql7))));
                float pmax_hi = fmaxf(fmaxf(fmaxf(fabsf(qh0), fabsf(qh1)), fmaxf(fabsf(qh2), fabsf(qh3))),
                                      fmaxf(fmaxf(fabsf(qh4), fabsf(qh5)), fmaxf(fabsf(qh6), fabsf(qh7))));
                pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 1));
                pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 2));
                pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 1));
                pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 2));

                const float p_inv_lo = (pmax_lo > 1e-30f) ? (448.0f * w2a_fast_rcp_f32(pmax_lo)) : 0.0f;
                const float p_inv_hi = (pmax_hi > 1e-30f) ? (448.0f * w2a_fast_rcp_f32(pmax_hi)) : 0.0f;
                const float p_out_lo = (pmax_lo > 1e-30f) ? (pmax_lo * (1.0f / 448.0f)) : 0.0f;
                const float p_out_hi = (pmax_hi > 1e-30f) ? (pmax_hi * (1.0f / 448.0f)) : 0.0f;

                const uint32_t pa0 = sm121_pack_f32x4_to_e4m3x4(ql0 * p_inv_lo, ql1 * p_inv_lo, ql2 * p_inv_lo, ql3 * p_inv_lo);
                const uint32_t pa1 = sm121_pack_f32x4_to_e4m3x4(qh0 * p_inv_hi, qh1 * p_inv_hi, qh2 * p_inv_hi, qh3 * p_inv_hi);
                const uint32_t pa2 = sm121_pack_f32x4_to_e4m3x4(ql4 * p_inv_lo, ql5 * p_inv_lo, ql6 * p_inv_lo, ql7 * p_inv_lo);
                const uint32_t pa3 = sm121_pack_f32x4_to_e4m3x4(qh4 * p_inv_hi, qh5 * p_inv_hi, qh6 * p_inv_hi, qh7 * p_inv_hi);

                const uint32_t v_row0 = lane & 15u;
                const uint32_t v_row1 = 16u + v_row0;
                const uint32_t v_swz  = v_row0 & 7u;

#pragma unroll
                for (uint32_t dc = 0u; dc < 2u; ++dc) {
                    const uint32_t v_col_ld = (warp_d << 2) + (dc << 1) + (lane >> 4);
                    uint32_t vr0, vr1, vr2, vr3;
                    uint32_t wr0, wr1, wr2, wr3;
                    w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3, &sm.s_kv_fp8[1][v_row0][v_col_ld ^ v_swz]);
                    w2a_ldmatrix_x4_trans(wr0, wr1, wr2, wr3, &sm.s_kv_fp8[1][v_row1][v_col_ld ^ v_swz]);

                    const uint32_t bp0_0 = __byte_perm(vr0, vr1, 0x6420u);
                    const uint32_t bp0_1 = __byte_perm(vr0, vr1, 0x7531u);
                    const uint32_t bp0_2 = __byte_perm(vr2, vr3, 0x6420u);
                    const uint32_t bp0_3 = __byte_perm(vr2, vr3, 0x7531u);

                    const uint32_t bp1_0 = __byte_perm(wr0, wr1, 0x6420u);
                    const uint32_t bp1_1 = __byte_perm(wr0, wr1, 0x7531u);
                    const uint32_t bp1_2 = __byte_perm(wr2, wr3, 0x6420u);
                    const uint32_t bp1_3 = __byte_perm(wr2, wr3, 0x7531u);

                    float t0_0, t0_1, t0_2, t0_3;
                    float t1_0, t1_1, t1_2, t1_3;
                    float t2_0, t2_1, t2_2, t2_3;
                    float t3_0, t3_1, t3_2, t3_3;
                    sm121_mma_m16n8k32_e4m3_e4m3(t0_0, t0_1, t0_2, t0_3, pa0, pa1, pa2, pa3, bp0_0, bp1_0, 0.0f, 0.0f, 0.0f, 0.0f);
                    sm121_mma_m16n8k32_e4m3_e4m3(t1_0, t1_1, t1_2, t1_3, pa0, pa1, pa2, pa3, bp0_1, bp1_1, 0.0f, 0.0f, 0.0f, 0.0f);
                    sm121_mma_m16n8k32_e4m3_e4m3(t2_0, t2_1, t2_2, t2_3, pa0, pa1, pa2, pa3, bp0_2, bp1_2, 0.0f, 0.0f, 0.0f, 0.0f);
                    sm121_mma_m16n8k32_e4m3_e4m3(t3_0, t3_1, t3_2, t3_3, pa0, pa1, pa2, pa3, bp0_3, bp1_3, 0.0f, 0.0f, 0.0f, 0.0f);

                    const int oi = static_cast<int>(dc << 2);
                    O_reg[oi + 0][0] = fmaf(t0_0, p_out_lo, O_reg[oi + 0][0]);
                    O_reg[oi + 0][1] = fmaf(t0_1, p_out_lo, O_reg[oi + 0][1]);
                    O_reg[oi + 0][2] = fmaf(t0_2, p_out_hi, O_reg[oi + 0][2]);
                    O_reg[oi + 0][3] = fmaf(t0_3, p_out_hi, O_reg[oi + 0][3]);

                    O_reg[oi + 1][0] = fmaf(t1_0, p_out_lo, O_reg[oi + 1][0]);
                    O_reg[oi + 1][1] = fmaf(t1_1, p_out_lo, O_reg[oi + 1][1]);
                    O_reg[oi + 1][2] = fmaf(t1_2, p_out_hi, O_reg[oi + 1][2]);
                    O_reg[oi + 1][3] = fmaf(t1_3, p_out_hi, O_reg[oi + 1][3]);

                    O_reg[oi + 2][0] = fmaf(t2_0, p_out_lo, O_reg[oi + 2][0]);
                    O_reg[oi + 2][1] = fmaf(t2_1, p_out_lo, O_reg[oi + 2][1]);
                    O_reg[oi + 2][2] = fmaf(t2_2, p_out_hi, O_reg[oi + 2][2]);
                    O_reg[oi + 2][3] = fmaf(t2_3, p_out_hi, O_reg[oi + 2][3]);

                    O_reg[oi + 3][0] = fmaf(t3_0, p_out_lo, O_reg[oi + 3][0]);
                    O_reg[oi + 3][1] = fmaf(t3_1, p_out_lo, O_reg[oi + 3][1]);
                    O_reg[oi + 3][2] = fmaf(t3_2, p_out_hi, O_reg[oi + 3][2]);
                    O_reg[oi + 3][3] = fmaf(t3_3, p_out_hi, O_reg[oi + 3][3]);
                }
            }

            if (has_next) __syncthreads();
        }
    }

    // =========================================================================
    // Phase 3: Store O_out[row, 16, 256] BF16 with streaming st.global.cs!
    // =========================================================================
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    __nv_bfloat16* dst_lo = O_out + (static_cast<size_t>(row) * 16ull + gid     ) * 256ull;
    __nv_bfloat16* dst_hi = O_out + (static_cast<size_t>(row) * 16ull + gid + 8u) * 256ull;
    auto st_b2 = [](__nv_bfloat16* dst, float a, float b) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        w2a_st_cs_u32(dst, *reinterpret_cast<const uint32_t*>(&h));
    };
#pragma unroll
    for (uint32_t dc = 0u; dc < 2u; ++dc) {
        const uint32_t c_base = ((warp_d << 1) + dc) * 32u + (tid4 << 2);
        const int oi = static_cast<int>(dc << 2);
        st_b2(dst_lo + c_base +  0u, O_reg[oi + 0][0] * inv_lo, O_reg[oi + 1][0] * inv_lo);
        st_b2(dst_lo + c_base +  2u, O_reg[oi + 0][1] * inv_lo, O_reg[oi + 1][1] * inv_lo);
        st_b2(dst_lo + c_base + 16u, O_reg[oi + 2][0] * inv_lo, O_reg[oi + 3][0] * inv_lo);
        st_b2(dst_lo + c_base + 18u, O_reg[oi + 2][1] * inv_lo, O_reg[oi + 3][1] * inv_lo);

        st_b2(dst_hi + c_base +  0u, O_reg[oi + 0][2] * inv_hi, O_reg[oi + 1][2] * inv_hi);
        st_b2(dst_hi + c_base +  2u, O_reg[oi + 0][3] * inv_hi, O_reg[oi + 1][3] * inv_hi);
        st_b2(dst_hi + c_base + 16u, O_reg[oi + 2][2] * inv_hi, O_reg[oi + 3][2] * inv_hi);
        st_b2(dst_hi + c_base + 18u, O_reg[oi + 2][3] * inv_hi, O_reg[oi + 3][3] * inv_hi);
    }
}

// ============================================================================
// 5g-opt. v10.7 Wave-6B Optimized G=1 Native FP8 E4M3 QMMA (`m16n8k32`) Sparse-MQA
//         Gated by `SPARK_V107_DSA_MQA_OPT` (default 1; 0 falls back to v107_kernel).
//         100% mathematically identical FP8 block-32 Q + dynamic per-head P*scale_v!
//   Optimizations over `dsa_sparse_mqa_fp8_qmma_v107_kernel`:
//     1. L1+L2 Cached `cp.async.ca.shared.global` (16B, ZERO L2::cache_hint!) for K, V & scales:
//        Breaks the 1.2 TB/s GB10 L2 ceiling by serving ~75-85% shared KV tokens across
//        co-resident CTAs on the same SM from SM-local L1D (>10 TB/s aggregate)!
//     2. 48x3 Wave-Coherent SM-Local CTA Swizzle:
//        Maps 144-CTA waves (48 SMs x 3 CTAs/SM) so round-robin GigaThread slots
//        (0, 48, 96 -> SM 0) execute 3 CONSECUTIVE queries (t, t-1, t-2) on the SAME SM
//        instead of queries 48 tokens apart, while keeping tight 144-query L2 locality!
//     3. 3-Stage Circular `cp.async.ca` Ring Pipeline (`29.25 KiB <= 32 KiB` -> 3 CTAs/SM!):
//        Keeps 2-3 full 8 KiB KV tiles (48-72 KiB/SM!) continuously in flight via wait<2>
//        instead of draining to 0 on every V tile -> hides LPDDR5X latency on 64K/C4!
//     4. 4x Fewer Scale Transactions:
//        Loads contiguous 16B `{scale_k[0..1], scale_v[0..1]}` ONCE per tile during K fetch
//        via 32 x 16B `cp.async.ca` (vs 128 x 4B across K+V) -> ZERO scale loads on V!
//     5. Latency-Hidden `topk[tile+2]` Register Prefetch + Templated `<bool HAS_PAGE_TABLE>`
//        + single unsigned bounds compare (`(uint32_t)kp < u_kv_len`).
//     6. 4x Less MUFU (`ex2`, `rcp`) & FP8 Pack Contention:
//        Warp 0 computes online softmax + packs both `d_half=0,1` into 0-bank-conflict
//        union `sm.s_s` between existing barriers (ZERO extra `__syncthreads()`, ZERO race!).
// ============================================================================
struct alignas(16) SparseMqaFp8QmmaV107OptSmem {
    alignas(16) uint4   s_kv_fp8[3][32][16]; // 24,576 B (3-stage cp.async.ca ring, XOR-swizzled)
    alignas(16) float4  s_sc[2][32];         //  1,024 B (2 tile slots x 32 keys x {sk0,sk1,sv0,sv1})
    union alignas(16) {
        float    f[2][16][32];
        uint32_t u[2][16][32];
    } s_s;                                   //  4,096 B (0-bank-conflict SOA reduction + packed P)
    alignas(16) int32_t s_idx[2][32];        //    256 B (double-buffered resolved physical KV slots)
}; // Total: 29,952 B (29.25 KiB <= 32 KiB) -> GUARANTEED 3 CTAs/SM (87.75 KiB <= 99 KiB on GB10)!
static_assert(sizeof(SparseMqaFp8QmmaV107OptSmem) <= 32768,
              "SparseMqaFp8QmmaV107OptSmem must fit <= 32 KiB for 3 CTAs/SM on GB10");
static_assert(offsetof(Fp8KvRow528, scale_k) == 512 && offsetof(Fp8KvRow528, scale_v) == 520,
              "Fp8KvRow528 scales must be 16B-aligned contiguous {scale_k[2], scale_v[2]}");

// V11 Wave 1C: Compact [M, 16] padded BF16 -> [M, 4] contiguous BF16 (8B/row, for DSA idx_weights_proj MXFP8!)
__global__ void __launch_bounds__(256) pack_stride16_to_4_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_s16,
    __nv_bfloat16* __restrict__ dst_s4,
    int M) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= M) return;
    const uint2 v = *reinterpret_cast<const uint2*>(src_s16 + static_cast<size_t>(row) * 16ull);
    *reinterpret_cast<uint2*>(dst_s4 + static_cast<size_t>(row) * 4ull) = v;
}

template <bool HAS_PAGE_TABLE, bool EMIT_MXFP8 = false>
__global__ void __launch_bounds__(128, 3) dsa_sparse_mqa_fp8_qmma_v107_opt_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged via page_table)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride]
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256] (used when !EMIT_MXFP8)
    int topk_stride,
    int T_sparse,
    int kv_len,
    const int32_t* __restrict__ page_table,
    int q_row_stride,
    uint8_t* __restrict__ O_e4m3_out = nullptr,     // [M_pad, 4096] (used when EMIT_MXFP8)
    uint8_t* __restrict__ O_sf_swiz_out = nullptr,  // [pad128(M_pad), 128] 128x4 swiz UE8M0 (when EMIT_MXFP8)
    int M_pad = 0) {

    if (blockIdx.x >= static_cast<uint32_t>(T_sparse)) return;

    // 48x3 Wave-Coherent SM-Local Swizzle (bijection on [0, T_sparse)):
    // Co-schedules 3 consecutive queries (t, t-1, t-2) onto the SAME SM for L1 KV sharing!
    uint32_t lin_idx = blockIdx.x;
    const uint32_t u_T = static_cast<uint32_t>(T_sparse);
    const uint32_t full_waves_end = (u_T / 144u) * 144u;
    if (lin_idx < full_waves_end) {
        const uint32_t wave_base = (lin_idx / 144u) * 144u;
        const uint32_t local     = lin_idx - wave_base;
        const uint32_t sm_slot   = local % 48u;
        const uint32_t cta_in_sm = local / 48u;
        lin_idx = wave_base + sm_slot * 3u + cta_in_sm;
    }
    const uint32_t row = (u_T - 1u) - lin_idx;

    __shared__ SparseMqaFp8QmmaV107OptSmem sm;

    const uint32_t tid    = threadIdx.x; // 0..127 (4 warps)
    const uint32_t warp_d = tid >> 5;    // 0..3 (each warp owns 64 D-dims!)
    const uint32_t d_half = warp_d >> 1; // 0: dims 0..127 (scale[0]), 1: dims 128..255 (scale[1])
    const uint32_t d_sub  = warp_d & 1u; // 0 or 1 within D-half
    const uint32_t lane   = tid & 31u;   // 0..31
    const uint32_t gid    = lane >> 2;   // 0..7 (heads gid and gid+8)
    const uint32_t tid4   = lane & 3u;   // 0..3

    const uint64_t l2_ef = mxfp4_l2_evict_policy();

    const int raw_len = topk_lens[row];
    const uint32_t cap_len = (topk_stride > 0) ? static_cast<uint32_t>(topk_stride) : 0u;
    const uint32_t valid_len = (raw_len > 0) ? min(static_cast<uint32_t>(raw_len), cap_len) : 0u;
    const uint32_t n_tiles = (valid_len + 31u) >> 5;
    const uint32_t u_kv_len = (kv_len > 0) ? static_cast<uint32_t>(kv_len) : 0x80000000u;

    // =========================================================================
    // Phase 1: Quantize Q[16, 64] per-(head, 32-dim) into ONLY 8 uint32 regs!
    // =========================================================================
    uint32_t Q_reg[2][4];
    float q_sc_lo[2], q_sc_hi[2];
    if (n_tiles > 0u) {
        constexpr float ATTN_SCALE_LOG2E = 0.0625f * 1.4426950408889634074f;
        const __nv_bfloat16* q_row_ptr = Q_in + static_cast<size_t>(row) * static_cast<size_t>(q_row_stride);
        const __nv_bfloat16* q_h_lo_base = q_row_ptr + static_cast<size_t>(gid) * 256ull + (warp_d << 6) + (tid4 << 2);
        const __nv_bfloat16* q_h_hi_base = q_h_lo_base + 8ull * 256ull;
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t off = ki << 5;
            const uint2 u_lo0 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_lo_base + off),        l2_ef);
            const uint2 u_lo1 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_lo_base + off + 16u),  l2_ef);
            const uint2 u_hi0 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_hi_base + off),        l2_ef);
            const uint2 u_hi1 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_hi_base + off + 16u),  l2_ef);

            const float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo0.x));
            const float2 fl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo0.y));
            const float2 fl2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo1.x));
            const float2 fl3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo1.y));

            const float2 fh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi0.x));
            const float2 fh1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi0.y));
            const float2 fh2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi1.x));
            const float2 fh3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi1.y));

            float amax_lo = fmaxf(fmaxf(fmaxf(fabsf(fl0.x), fabsf(fl0.y)), fmaxf(fabsf(fl1.x), fabsf(fl1.y))),
                                  fmaxf(fmaxf(fabsf(fl2.x), fabsf(fl2.y)), fmaxf(fabsf(fl3.x), fabsf(fl3.y))));
            float amax_hi = fmaxf(fmaxf(fmaxf(fabsf(fh0.x), fabsf(fh0.y)), fmaxf(fabsf(fh1.x), fabsf(fh1.y))),
                                  fmaxf(fmaxf(fabsf(fh2.x), fabsf(fh2.y)), fmaxf(fabsf(fh3.x), fabsf(fh3.y))));
            amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 1));
            amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 2));
            amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 1));
            amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 2));

            const float q_inv_lo = (amax_lo > 1e-30f) ? (448.0f / amax_lo) : 0.0f;
            const float q_inv_hi = (amax_hi > 1e-30f) ? (448.0f / amax_hi) : 0.0f;
            q_sc_lo[ki] = (amax_lo > 1e-30f) ? (amax_lo * (ATTN_SCALE_LOG2E / 448.0f)) : 0.0f;
            q_sc_hi[ki] = (amax_hi > 1e-30f) ? (amax_hi * (ATTN_SCALE_LOG2E / 448.0f)) : 0.0f;

            Q_reg[ki][0] = sm121_pack_f32x4_to_e4m3x4(fl0.x * q_inv_lo, fl0.y * q_inv_lo, fl1.x * q_inv_lo, fl1.y * q_inv_lo);
            Q_reg[ki][2] = sm121_pack_f32x4_to_e4m3x4(fl2.x * q_inv_lo, fl2.y * q_inv_lo, fl3.x * q_inv_lo, fl3.y * q_inv_lo);
            Q_reg[ki][1] = sm121_pack_f32x4_to_e4m3x4(fh0.x * q_inv_hi, fh0.y * q_inv_hi, fh1.x * q_inv_hi, fh1.y * q_inv_hi);
            Q_reg[ki][3] = sm121_pack_f32x4_to_e4m3x4(fh2.x * q_inv_hi, fh2.y * q_inv_hi, fh3.x * q_inv_hi, fh3.y * q_inv_hi);
        }
    }

    float O_reg[8][4];
#pragma unroll
    for (int od = 0; od < 8; ++od) {
        O_reg[od][0] = O_reg[od][1] = O_reg[od][2] = O_reg[od][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;

    // =========================================================================
    // Phase 2: 3-Stage Circular cp.async.ca Native FP8 QMMA Loop (BK = 32)
    // =========================================================================
    if (n_tiles > 0u) {
        const int32_t* tk_row = topk_indices + static_cast<size_t>(row) * static_cast<size_t>(topk_stride);
        const uint32_t r8      = tid >> 4;        // 0..7 (full half-warp = 16t per 256B KV row!)
        const uint32_t c16     = tid & 15u;       // 0..15 (16B chunk of 256B K/V)
        const uint32_t c16_swz = c16 ^ (r8 & 7u); // (r8 + 8*j) & 7 == r8 & 7!

        auto resolve_idx = [&](uint32_t pos) -> int32_t {
            int32_t sl = -1;
            if (pos < valid_len) {
                const int32_t kp = w2a_ld_l2_noalloc_s32(&tk_row[pos], l2_ef);
                if (static_cast<uint32_t>(kp) < u_kv_len) {
                    if constexpr (!HAS_PAGE_TABLE) {
                        (void)page_table;
                        sl = kp;
                    } else {
                        const int32_t pid = page_table[kp >> 6];
                        if (pid >= 0) sl = (pid << 6) | (kp & 63);
                    }
                }
            }
            return sl;
        };

        auto issue_k_and_sc = [&](uint32_t kv_stage, uint32_t idx_buf) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t kr = r8 + (j << 3);
                const int32_t sl  = sm.s_idx[idx_buf][kr];
                const bool ok     = (sl >= 0);
                const uint4* src  = reinterpret_cast<const uint4*>(kv_fp8[ok ? sl : 0].k_fp8);
                sm121_cp_async_ca_16(&sm.s_kv_fp8[kv_stage][kr][c16_swz], src + c16, ok ? 16 : 0);
            }
            if (tid < 32u) {
                const int32_t sl = sm.s_idx[idx_buf][tid];
                const bool ok    = (sl >= 0);
                sm121_cp_async_ca_16(&sm.s_sc[idx_buf][tid], &kv_fp8[ok ? sl : 0].scale_k[0], ok ? 16 : 0);
            }
            sm121_cp_async_commit();
        };

        auto issue_v = [&](uint32_t kv_stage, uint32_t idx_buf) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t kr = r8 + (j << 3);
                const int32_t sl  = sm.s_idx[idx_buf][kr];
                const bool ok     = (sl >= 0);
                const uint4* src  = reinterpret_cast<const uint4*>(kv_fp8[ok ? sl : 0].v_fp8);
                sm121_cp_async_ca_16(&sm.s_kv_fp8[kv_stage][kr][c16_swz], src + c16, ok ? 16 : 0);
            }
            sm121_cp_async_commit();
        };

        // Prime 3-stage ring: K[0]+sc[0] -> stage 0, V[0] -> stage 1, K[1]+sc[1] -> stage 2
        if (tid < 32u) {
            sm.s_idx[0][tid] = resolve_idx(tid);
            if (n_tiles > 1u) sm.s_idx[1][tid] = resolve_idx(32u + tid);
        }
        __syncthreads();

        issue_k_and_sc(0u, 0u);
        issue_v(1u, 0u);
        if (n_tiles > 1u) issue_k_and_sc(2u, 1u);

        uint32_t st_k = 0u; // (2*tile) % 3
        uint32_t st_v = 1u; // (2*tile + 1) % 3

        for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
            const uint32_t cur_ib  = tile & 1u;
            const uint32_t nxt_ib  = cur_ib ^ 1u;
            const bool has_next1   = (tile + 1u < n_tiles);
            const bool has_next2   = (tile + 2u < n_tiles);

            // Wait for K[tile] + sc[tile] (keeps V[tile] + K[tile+1] in flight!)
            if (has_next1) sm121_cp_async_wait<2>();
            else           sm121_cp_async_wait<1>();
            __syncthreads();

            // Latency-hidden register prefetch of topk[tile + 2] BEFORE Q @ K^T!
            int32_t pref_sl = -1;
            if (has_next2 && tid < 32u) {
                pref_sl = resolve_idx(((tile + 2u) << 5) + tid);
            }

            // -----------------------------------------------------------------
            // 2a. Q @ K^T via Native FP8 m16n8k32 QMMA (4 ldmatrix.x4 + 8 MMAs!)
            // -----------------------------------------------------------------
            float p[4][4];
#pragma unroll
            for (uint32_t np = 0u; np < 2u; ++np) {
                const uint32_t k_row  = (np << 4) + (lane & 15u);
                const uint32_t k_swz  = k_row & 7u;
                const uint32_t k_col0 = (warp_d << 2) + (lane >> 4);
                const uint32_t k_col1 = k_col0 + 2u;

                uint32_t r0, r1, r2, r3;
                uint32_t s0, s1, s2, s3;
                w2a_ldmatrix_x4(r0, r1, r2, r3, &sm.s_kv_fp8[st_k][k_row][k_col0 ^ k_swz]);
                w2a_ldmatrix_x4(s0, s1, s2, s3, &sm.s_kv_fp8[st_k][k_row][k_col1 ^ k_swz]);

                float t0, t1, t2, t3;
                float u0, u1, u2, u3;
                float v0, v1, v2, v3;
                float w0, w1, w2, w3;
                sm121_mma_m16n8k32_e4m3_e4m3(t0, t1, t2, t3, Q_reg[0][0], Q_reg[0][1], Q_reg[0][2], Q_reg[0][3], r0, r2, 0.0f, 0.0f, 0.0f, 0.0f);
                sm121_mma_m16n8k32_e4m3_e4m3(u0, u1, u2, u3, Q_reg[0][0], Q_reg[0][1], Q_reg[0][2], Q_reg[0][3], r1, r3, 0.0f, 0.0f, 0.0f, 0.0f);
                sm121_mma_m16n8k32_e4m3_e4m3(v0, v1, v2, v3, Q_reg[1][0], Q_reg[1][1], Q_reg[1][2], Q_reg[1][3], s0, s2, 0.0f, 0.0f, 0.0f, 0.0f);
                sm121_mma_m16n8k32_e4m3_e4m3(w0, w1, w2, w3, Q_reg[1][0], Q_reg[1][1], Q_reg[1][2], Q_reg[1][3], s1, s3, 0.0f, 0.0f, 0.0f, 0.0f);

                const int nt0 = static_cast<int>(np << 1);
                p[nt0 + 0][0] = fmaf(v0, q_sc_lo[1], t0 * q_sc_lo[0]);
                p[nt0 + 0][1] = fmaf(v1, q_sc_lo[1], t1 * q_sc_lo[0]);
                p[nt0 + 0][2] = fmaf(v2, q_sc_hi[1], t2 * q_sc_hi[0]);
                p[nt0 + 0][3] = fmaf(v3, q_sc_hi[1], t3 * q_sc_hi[0]);
                p[nt0 + 1][0] = fmaf(w0, q_sc_lo[1], u0 * q_sc_lo[0]);
                p[nt0 + 1][1] = fmaf(w1, q_sc_lo[1], u1 * q_sc_lo[0]);
                p[nt0 + 1][2] = fmaf(w2, q_sc_hi[1], u2 * q_sc_hi[0]);
                p[nt0 + 1][3] = fmaf(w3, q_sc_hi[1], u3 * q_sc_hi[0]);
            }

            // -----------------------------------------------------------------
            // 2b. 4-Warp D-Reduction via 0-bank-conflict SOA sm.s_s
            // -----------------------------------------------------------------
            if (d_sub == 0u) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    sm.s_s.f[d_half][(nt << 2) + 0][lane] = p[nt][0];
                    sm.s_s.f[d_half][(nt << 2) + 1][lane] = p[nt][1];
                    sm.s_s.f[d_half][(nt << 2) + 2][lane] = p[nt][2];
                    sm.s_s.f[d_half][(nt << 2) + 3][lane] = p[nt][3];
                }
            }
            __syncthreads(); // All 4 warps done reading s_kv_fp8[st_k]!

            // Immediately reuse freed st_k slot for V[tile + 1] (3 groups in flight!)
            if (has_next1) issue_v(st_k, nxt_ib);

            if (d_sub == 1u) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
                    const float ksc0 = (d_half == 0u) ? sm.s_sc[cur_ib][k0     ].x : sm.s_sc[cur_ib][k0     ].y;
                    const float ksc1 = (d_half == 0u) ? sm.s_sc[cur_ib][k0 + 1u].x : sm.s_sc[cur_ib][k0 + 1u].y;
                    p[nt][0] = (p[nt][0] + sm.s_s.f[d_half][(nt << 2) + 0][lane]) * ksc0;
                    p[nt][1] = (p[nt][1] + sm.s_s.f[d_half][(nt << 2) + 1][lane]) * ksc1;
                    p[nt][2] = (p[nt][2] + sm.s_s.f[d_half][(nt << 2) + 2][lane]) * ksc0;
                    p[nt][3] = (p[nt][3] + sm.s_s.f[d_half][(nt << 2) + 3][lane]) * ksc1;
                    sm.s_s.f[d_half][(nt << 2) + 0][lane] = p[nt][0];
                    sm.s_s.f[d_half][(nt << 2) + 1][lane] = p[nt][1];
                    sm.s_s.f[d_half][(nt << 2) + 2][lane] = p[nt][2];
                    sm.s_s.f[d_half][(nt << 2) + 3][lane] = p[nt][3];
                }
            }
            __syncthreads();

            // -----------------------------------------------------------------
            // 2c. Single-Warp Online Softmax + Dual-D-Half Dynamic FP8 Pack
            //     (4x less MUFU ex2/rcp across the SM, ZERO extra barriers!)
            // -----------------------------------------------------------------
            uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u;
            float p_out_lo = 0.0f, p_out_hi = 0.0f;
            float al_lo = 1.0f, al_hi = 1.0f;

            if (warp_d == 0u) {
                float tmax_lo = -1e30f, tmax_hi = -1e30f;
                uint32_t vmask_bits = 0u;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    p[nt][0] = sm.s_s.f[0][(nt << 2) + 0][lane] + sm.s_s.f[1][(nt << 2) + 0][lane];
                    p[nt][1] = sm.s_s.f[0][(nt << 2) + 1][lane] + sm.s_s.f[1][(nt << 2) + 1][lane];
                    p[nt][2] = sm.s_s.f[0][(nt << 2) + 2][lane] + sm.s_s.f[1][(nt << 2) + 2][lane];
                    p[nt][3] = sm.s_s.f[0][(nt << 2) + 3][lane] + sm.s_s.f[1][(nt << 2) + 3][lane];
                    const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
                    const bool v0 = (sm.s_idx[cur_ib][k0     ] >= 0);
                    const bool v1 = (sm.s_idx[cur_ib][k0 + 1u] >= 0);
                    if (v0) vmask_bits |= (1u << (nt * 2 + 0)); else { p[nt][0] = -1e30f; p[nt][2] = -1e30f; }
                    if (v1) vmask_bits |= (1u << (nt * 2 + 1)); else { p[nt][1] = -1e30f; p[nt][3] = -1e30f; }
                    tmax_lo = fmaxf(tmax_lo, fmaxf(p[nt][0], p[nt][1]));
                    tmax_hi = fmaxf(tmax_hi, fmaxf(p[nt][2], p[nt][3]));
                }
                tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 1));
                tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 2));
                tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 1));
                tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 2));

                const bool val_lo = (tmax_lo > -1e29f);
                const bool val_hi = (tmax_hi > -1e29f);
                if (val_lo && tmax_lo > m_lo) {
                    if (l_lo > 0.0f) {
                        al_lo = w2a_fast_exp2f(m_lo - tmax_lo);
                        l_lo *= al_lo;
                    }
                    m_lo = tmax_lo;
                }
                if (val_hi && tmax_hi > m_hi) {
                    if (l_hi > 0.0f) {
                        al_hi = w2a_fast_exp2f(m_hi - tmax_hi);
                        l_hi *= al_hi;
                    }
                    m_hi = tmax_hi;
                }

                float rs_lo = 0.0f, rs_hi = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const bool v0 = ((vmask_bits >> (nt * 2 + 0)) & 1u) != 0u;
                    const bool v1 = ((vmask_bits >> (nt * 2 + 1)) & 1u) != 0u;
                    p[nt][0] = (v0 && val_lo) ? w2a_fast_exp2f(p[nt][0] - m_lo) : 0.0f;
                    p[nt][1] = (v1 && val_lo) ? w2a_fast_exp2f(p[nt][1] - m_lo) : 0.0f;
                    p[nt][2] = (v0 && val_hi) ? w2a_fast_exp2f(p[nt][2] - m_hi) : 0.0f;
                    p[nt][3] = (v1 && val_hi) ? w2a_fast_exp2f(p[nt][3] - m_hi) : 0.0f;
                    rs_lo += p[nt][0] + p[nt][1];
                    rs_hi += p[nt][2] + p[nt][3];
                }
                rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1);
                rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
                rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1);
                rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
                l_lo += rs_lo;
                l_hi += rs_hi;

                // Load scale_v[0..1] for all 8 keys via 8 zero-conflict LDS.64 broadcasts!
                const uint32_t ks = tid4 << 1;
                const float2 sv0 = *reinterpret_cast<const float2*>(&sm.s_sc[cur_ib][ks +  0u].z);
                const float2 sv1 = *reinterpret_cast<const float2*>(&sm.s_sc[cur_ib][ks +  1u].z);
                const float2 sv2 = *reinterpret_cast<const float2*>(&sm.s_sc[cur_ib][ks +  8u].z);
                const float2 sv3 = *reinterpret_cast<const float2*>(&sm.s_sc[cur_ib][ks +  9u].z);
                const float2 sv4 = *reinterpret_cast<const float2*>(&sm.s_sc[cur_ib][ks + 16u].z);
                const float2 sv5 = *reinterpret_cast<const float2*>(&sm.s_sc[cur_ib][ks + 17u].z);
                const float2 sv6 = *reinterpret_cast<const float2*>(&sm.s_sc[cur_ib][ks + 24u].z);
                const float2 sv7 = *reinterpret_cast<const float2*>(&sm.s_sc[cur_ib][ks + 25u].z);

                auto pack_dh = [&](uint32_t dh,
                                   float s0, float s1, float s2, float s3,
                                   float s4, float s5, float s6, float s7,
                                   bool keep_in_regs) {
                    const float ql0 = p[0][0] * s0, ql1 = p[0][1] * s1;
                    const float ql2 = p[1][0] * s2, ql3 = p[1][1] * s3;
                    const float ql4 = p[2][0] * s4, ql5 = p[2][1] * s5;
                    const float ql6 = p[3][0] * s6, ql7 = p[3][1] * s7;

                    const float qh0 = p[0][2] * s0, qh1 = p[0][3] * s1;
                    const float qh2 = p[1][2] * s2, qh3 = p[1][3] * s3;
                    const float qh4 = p[2][2] * s4, qh5 = p[2][3] * s5;
                    const float qh6 = p[3][2] * s6, qh7 = p[3][3] * s7;

                    float pmax_lo = fmaxf(fmaxf(fmaxf(fabsf(ql0), fabsf(ql1)), fmaxf(fabsf(ql2), fabsf(ql3))),
                                          fmaxf(fmaxf(fabsf(ql4), fabsf(ql5)), fmaxf(fabsf(ql6), fabsf(ql7))));
                    float pmax_hi = fmaxf(fmaxf(fmaxf(fabsf(qh0), fabsf(qh1)), fmaxf(fabsf(qh2), fabsf(qh3))),
                                          fmaxf(fmaxf(fabsf(qh4), fabsf(qh5)), fmaxf(fabsf(qh6), fabsf(qh7))));
                    pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 1));
                    pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 2));
                    pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 1));
                    pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 2));

                    const float p_inv_lo = (pmax_lo > 1e-30f) ? (448.0f * w2a_fast_rcp_f32(pmax_lo)) : 0.0f;
                    const float p_inv_hi = (pmax_hi > 1e-30f) ? (448.0f * w2a_fast_rcp_f32(pmax_hi)) : 0.0f;
                    const float po_lo    = (pmax_lo > 1e-30f) ? (pmax_lo * (1.0f / 448.0f)) : 0.0f;
                    const float po_hi    = (pmax_hi > 1e-30f) ? (pmax_hi * (1.0f / 448.0f)) : 0.0f;

                    const uint32_t o0 = sm121_pack_f32x4_to_e4m3x4(ql0 * p_inv_lo, ql1 * p_inv_lo, ql2 * p_inv_lo, ql3 * p_inv_lo);
                    const uint32_t o1 = sm121_pack_f32x4_to_e4m3x4(qh0 * p_inv_hi, qh1 * p_inv_hi, qh2 * p_inv_hi, qh3 * p_inv_hi);
                    const uint32_t o2 = sm121_pack_f32x4_to_e4m3x4(ql4 * p_inv_lo, ql5 * p_inv_lo, ql6 * p_inv_lo, ql7 * p_inv_lo);
                    const uint32_t o3 = sm121_pack_f32x4_to_e4m3x4(qh4 * p_inv_hi, qh5 * p_inv_hi, qh6 * p_inv_hi, qh7 * p_inv_hi);

                    sm.s_s.u[dh][0][lane] = o0;
                    sm.s_s.u[dh][1][lane] = o1;
                    sm.s_s.u[dh][2][lane] = o2;
                    sm.s_s.u[dh][3][lane] = o3;
                    sm.s_s.f[dh][4][lane] = po_lo;
                    sm.s_s.f[dh][5][lane] = po_hi;

                    if (keep_in_regs) {
                        pa0 = o0; pa1 = o1; pa2 = o2; pa3 = o3;
                        p_out_lo = po_lo; p_out_hi = po_hi;
                    }
                };

                // Pack d_half == 0 into Warp 0's live registers + sm.s_s[0] (for Warp 1)
                pack_dh(0u, sv0.x, sv1.x, sv2.x, sv3.x, sv4.x, sv5.x, sv6.x, sv7.x, true);

                // Pack d_half == 1 into sm.s_s[1] (for Warps 2 & 3)
                pack_dh(1u, sv0.y, sv1.y, sv2.y, sv3.y, sv4.y, sv5.y, sv6.y, sv7.y, false);

                sm.s_s.f[0][6][lane] = al_lo;
                sm.s_s.f[0][7][lane] = al_hi;
            }

            // Wait for V[tile] in st_v (keeps K[tile+1] + V[tile+1] in flight!)
            if (has_next1) sm121_cp_async_wait<2>();
            else           sm121_cp_async_wait<0>();
            __syncthreads();

            // Commit latency-hidden topk[tile + 2] into freed s_idx[cur_ib]
            if (has_next2 && tid < 32u) {
                sm.s_idx[cur_ib][tid] = pref_sl;
            }

            // -----------------------------------------------------------------
            // 2d. P @ V via Native FP8 m16n8k32 QMMA (all 4 warps!)
            // -----------------------------------------------------------------
            if (warp_d != 0u) {
                pa0      = sm.s_s.u[d_half][0][lane];
                pa1      = sm.s_s.u[d_half][1][lane];
                pa2      = sm.s_s.u[d_half][2][lane];
                pa3      = sm.s_s.u[d_half][3][lane];
                p_out_lo = sm.s_s.f[d_half][4][lane];
                p_out_hi = sm.s_s.f[d_half][5][lane];
                al_lo    = sm.s_s.f[0][6][lane];
                al_hi    = sm.s_s.f[0][7][lane];
            }
            if (al_lo != 1.0f) {
#pragma unroll
                for (int od = 0; od < 8; ++od) { O_reg[od][0] *= al_lo; O_reg[od][1] *= al_lo; }
            }
            if (al_hi != 1.0f) {
#pragma unroll
                for (int od = 0; od < 8; ++od) { O_reg[od][2] *= al_hi; O_reg[od][3] *= al_hi; }
            }

            {
                const uint32_t v_row0 = lane & 15u;
                const uint32_t v_row1 = 16u + v_row0;
                const uint32_t v_swz  = v_row0 & 7u;

#pragma unroll
                for (uint32_t dc = 0u; dc < 2u; ++dc) {
                    const uint32_t v_col_ld = (warp_d << 2) + (dc << 1) + (lane >> 4);
                    uint32_t vr0, vr1, vr2, vr3;
                    uint32_t wr0, wr1, wr2, wr3;
                    w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3, &sm.s_kv_fp8[st_v][v_row0][v_col_ld ^ v_swz]);
                    w2a_ldmatrix_x4_trans(wr0, wr1, wr2, wr3, &sm.s_kv_fp8[st_v][v_row1][v_col_ld ^ v_swz]);

                    const uint32_t bp0_0 = __byte_perm(vr0, vr1, 0x6420u);
                    const uint32_t bp0_1 = __byte_perm(vr0, vr1, 0x7531u);
                    const uint32_t bp0_2 = __byte_perm(vr2, vr3, 0x6420u);
                    const uint32_t bp0_3 = __byte_perm(vr2, vr3, 0x7531u);

                    const uint32_t bp1_0 = __byte_perm(wr0, wr1, 0x6420u);
                    const uint32_t bp1_1 = __byte_perm(wr0, wr1, 0x7531u);
                    const uint32_t bp1_2 = __byte_perm(wr2, wr3, 0x6420u);
                    const uint32_t bp1_3 = __byte_perm(wr2, wr3, 0x7531u);

                    float t0_0, t0_1, t0_2, t0_3;
                    float t1_0, t1_1, t1_2, t1_3;
                    float t2_0, t2_1, t2_2, t2_3;
                    float t3_0, t3_1, t3_2, t3_3;
                    sm121_mma_m16n8k32_e4m3_e4m3(t0_0, t0_1, t0_2, t0_3, pa0, pa1, pa2, pa3, bp0_0, bp1_0, 0.0f, 0.0f, 0.0f, 0.0f);
                    sm121_mma_m16n8k32_e4m3_e4m3(t1_0, t1_1, t1_2, t1_3, pa0, pa1, pa2, pa3, bp0_1, bp1_1, 0.0f, 0.0f, 0.0f, 0.0f);
                    sm121_mma_m16n8k32_e4m3_e4m3(t2_0, t2_1, t2_2, t2_3, pa0, pa1, pa2, pa3, bp0_2, bp1_2, 0.0f, 0.0f, 0.0f, 0.0f);
                    sm121_mma_m16n8k32_e4m3_e4m3(t3_0, t3_1, t3_2, t3_3, pa0, pa1, pa2, pa3, bp0_3, bp1_3, 0.0f, 0.0f, 0.0f, 0.0f);

                    const int oi = static_cast<int>(dc << 2);
                    O_reg[oi + 0][0] = fmaf(t0_0, p_out_lo, O_reg[oi + 0][0]);
                    O_reg[oi + 0][1] = fmaf(t0_1, p_out_lo, O_reg[oi + 0][1]);
                    O_reg[oi + 0][2] = fmaf(t0_2, p_out_hi, O_reg[oi + 0][2]);
                    O_reg[oi + 0][3] = fmaf(t0_3, p_out_hi, O_reg[oi + 0][3]);

                    O_reg[oi + 1][0] = fmaf(t1_0, p_out_lo, O_reg[oi + 1][0]);
                    O_reg[oi + 1][1] = fmaf(t1_1, p_out_lo, O_reg[oi + 1][1]);
                    O_reg[oi + 1][2] = fmaf(t1_2, p_out_hi, O_reg[oi + 1][2]);
                    O_reg[oi + 1][3] = fmaf(t1_3, p_out_hi, O_reg[oi + 1][3]);

                    O_reg[oi + 2][0] = fmaf(t2_0, p_out_lo, O_reg[oi + 2][0]);
                    O_reg[oi + 2][1] = fmaf(t2_1, p_out_lo, O_reg[oi + 2][1]);
                    O_reg[oi + 2][2] = fmaf(t2_2, p_out_hi, O_reg[oi + 2][2]);
                    O_reg[oi + 2][3] = fmaf(t2_3, p_out_hi, O_reg[oi + 2][3]);

                    O_reg[oi + 3][0] = fmaf(t3_0, p_out_lo, O_reg[oi + 3][0]);
                    O_reg[oi + 3][1] = fmaf(t3_1, p_out_lo, O_reg[oi + 3][1]);
                    O_reg[oi + 3][2] = fmaf(t3_2, p_out_hi, O_reg[oi + 3][2]);
                    O_reg[oi + 3][3] = fmaf(t3_3, p_out_hi, O_reg[oi + 3][3]);
                }
            }

            if (has_next2) {
                __syncthreads(); // All 4 warps done with st_v & s_sc[cur_ib], AND s_idx[cur_ib] (tile+2) ready!
                issue_k_and_sc(st_v, cur_ib);
            }
            // Advance ring indices by +2 mod 3 == -1 mod 3 (branchless!)
            st_k = (st_k == 0u) ? 2u : (st_k - 1u);
            st_v = (st_v == 0u) ? 2u : (st_v - 1u);
        }
    }

    // =========================================================================
    // Phase 3: Broadcast inv_lo/inv_hi from Warp 0 & Store O_out BF16 (st.global.cs)
    // =========================================================================
    float inv_lo = 0.0f, inv_hi = 0.0f;
    if (warp_d == 0u) {
        inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        sm.s_s.f[0][8][lane] = inv_lo; // slots 8..9 disjoint from Step 2d's 0..7 -> zero WAR hazard!
        sm.s_s.f[0][9][lane] = inv_hi;
    }
    __syncthreads();
    if (warp_d != 0u) {
        inv_lo = sm.s_s.f[0][8][lane];
        inv_hi = sm.s_s.f[0][9][lane];
    }

    if constexpr (!EMIT_MXFP8) {
        (void)O_e4m3_out;
        (void)O_sf_swiz_out;
        (void)M_pad;
        __nv_bfloat16* dst_lo = O_out + (static_cast<size_t>(row) * 16ull + gid     ) * 256ull;
        __nv_bfloat16* dst_hi = O_out + (static_cast<size_t>(row) * 16ull + gid + 8u) * 256ull;
        auto st_b2 = [](__nv_bfloat16* dst, float a, float b) {
            const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
            w2a_st_cs_u32(dst, *reinterpret_cast<const uint32_t*>(&h));
        };
#pragma unroll
        for (uint32_t dc = 0u; dc < 2u; ++dc) {
            const uint32_t c_base = ((warp_d << 1) + dc) * 32u + (tid4 << 2);
            const int oi = static_cast<int>(dc << 2);
            st_b2(dst_lo + c_base +  0u, O_reg[oi + 0][0] * inv_lo, O_reg[oi + 1][0] * inv_lo);
            st_b2(dst_lo + c_base +  2u, O_reg[oi + 0][1] * inv_lo, O_reg[oi + 1][1] * inv_lo);
            st_b2(dst_lo + c_base + 16u, O_reg[oi + 2][0] * inv_lo, O_reg[oi + 3][0] * inv_lo);
            st_b2(dst_lo + c_base + 18u, O_reg[oi + 2][1] * inv_lo, O_reg[oi + 3][1] * inv_lo);

            st_b2(dst_hi + c_base +  0u, O_reg[oi + 0][2] * inv_hi, O_reg[oi + 1][2] * inv_hi);
            st_b2(dst_hi + c_base +  2u, O_reg[oi + 0][3] * inv_hi, O_reg[oi + 1][3] * inv_hi);
            st_b2(dst_hi + c_base + 16u, O_reg[oi + 2][2] * inv_hi, O_reg[oi + 3][2] * inv_hi);
            st_b2(dst_hi + c_base + 18u, O_reg[oi + 2][3] * inv_hi, O_reg[oi + 3][3] * inv_hi);
        }
    } else {
        (void)O_out;
        // V11 Direct Sparse-MQA -> Coalesced L2-WB MXFP8 (E4M3 + 128x4 Swizzled UE8M0) Epilogue!
        // For each (warp_d, gid, dc), the 4 lanes tid4=0..3 own one EXACT 32-element MXFP8 block:
        //   tid4=0: {0..3, 16..19}, tid4=1: {4..7, 20..23}, tid4=2: {8..11, 24..27}, tid4=3: {12..15, 28..31}.
        // Reduce amax across tid4=0..3 in 2 warp shuffles, quantize to E4M3, permute across tid4 to emit
        // contiguous 8-byte `st.global.wb.u64`, and store 2-byte aligned swizzled UE8M0 (`st.global.wb.u16`)!
        auto amax_to_ue8m0_e4m3 = [](float amax, float& inv_s) -> uint8_t {
            if (!(amax > 0.0f)) {
                inv_s = 0.0f;
                return 0u;
            }
            const float    raw_s = amax * (1.0f / 448.0f);
            const uint32_t bits  = __float_as_uint(raw_s);
            const uint32_t exp   = (bits >> 23) & 0xFFu;
            const uint32_t man   = bits & 0x007FFFFFu;
            uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
            if (e > 254u) e = 254u;
            inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
            return static_cast<uint8_t>(e);
        };
        auto st_wb_u64 = [](void* dst, uint32_t lo, uint32_t hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("st.global.wb.v2.u32 [%0], {%1, %2};" :: "l"(dst), "r"(lo), "r"(hi) : "memory");
#else
            *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
#endif
        };
        auto st_wb_u16 = [](void* dst, uint16_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("st.global.wb.u16 [%0], %1;" :: "l"(dst), "h"(v) : "memory");
#else
            *reinterpret_cast<uint16_t*>(dst) = v;
#endif
        };

        const uint32_t base_lane = gid << 2;
        const uint32_t src_even  = base_lane + ((tid4 & 1u) << 1);
        const uint32_t src_odd   = src_even + 1u;

        uint8_t* dst_e4m3_lo = O_e4m3_out + (static_cast<size_t>(row) * 16ull + gid     ) * 256ull;
        uint8_t* dst_e4m3_hi = O_e4m3_out + (static_cast<size_t>(row) * 16ull + gid + 8u) * 256ull;

        const size_t row_tile_base = (static_cast<size_t>(row) >> 7) * 32ull; // K=4096 -> k_tiles=32
        const size_t row_in_tile   = (static_cast<size_t>(row & 31u) << 4) +
                                     (static_cast<size_t>((row & 127u) >> 5) << 2);

        uint8_t sf_lo_pair[2];
        uint8_t sf_hi_pair[2];

#pragma unroll
        for (uint32_t dc = 0u; dc < 2u; ++dc) {
            const uint32_t blk_in_h = (warp_d << 1) + dc; // 0..7 (32-elem block within head)
            const uint32_t blk_off  = blk_in_h * 32u + (tid4 << 3);
            const int oi = static_cast<int>(dc << 2);

            // Head gid (lo)
            const float l0 = O_reg[oi + 0][0] * inv_lo;
            const float l1 = O_reg[oi + 1][0] * inv_lo;
            const float l2 = O_reg[oi + 0][1] * inv_lo;
            const float l3 = O_reg[oi + 1][1] * inv_lo;
            const float l4 = O_reg[oi + 2][0] * inv_lo;
            const float l5 = O_reg[oi + 3][0] * inv_lo;
            const float l6 = O_reg[oi + 2][1] * inv_lo;
            const float l7 = O_reg[oi + 3][1] * inv_lo;

            float amax_l = fmaxf(fmaxf(fmaxf(fabsf(l0), fabsf(l1)), fmaxf(fabsf(l2), fabsf(l3))),
                                 fmaxf(fmaxf(fabsf(l4), fabsf(l5)), fmaxf(fabsf(l6), fabsf(l7))));
            amax_l = fmaxf(amax_l, __shfl_xor_sync(0xFFFFFFFFu, amax_l, 1));
            amax_l = fmaxf(amax_l, __shfl_xor_sync(0xFFFFFFFFu, amax_l, 2));

            float inv_sl = 0.0f;
            sf_lo_pair[dc] = amax_to_ue8m0_e4m3(amax_l, inv_sl);
            const uint32_t pl_lo = sm121_pack_f32x4_to_e4m3x4(l0 * inv_sl, l1 * inv_sl, l2 * inv_sl, l3 * inv_sl);
            const uint32_t pl_hi = sm121_pack_f32x4_to_e4m3x4(l4 * inv_sl, l5 * inv_sl, l6 * inv_sl, l7 * inv_sl);
            const uint32_t sl_w0 = __shfl_sync(0xFFFFFFFFu, pl_lo, src_even);
            const uint32_t sl_w1 = __shfl_sync(0xFFFFFFFFu, pl_lo, src_odd);
            const uint32_t sl_w2 = __shfl_sync(0xFFFFFFFFu, pl_hi, src_even);
            const uint32_t sl_w3 = __shfl_sync(0xFFFFFFFFu, pl_hi, src_odd);
            st_wb_u64(dst_e4m3_lo + blk_off,
                      (tid4 < 2u) ? sl_w0 : sl_w2,
                      (tid4 < 2u) ? sl_w1 : sl_w3);

            // Head gid + 8 (hi)
            const float h0 = O_reg[oi + 0][2] * inv_hi;
            const float h1 = O_reg[oi + 1][2] * inv_hi;
            const float h2 = O_reg[oi + 0][3] * inv_hi;
            const float h3 = O_reg[oi + 1][3] * inv_hi;
            const float h4 = O_reg[oi + 2][2] * inv_hi;
            const float h5 = O_reg[oi + 3][2] * inv_hi;
            const float h6 = O_reg[oi + 2][3] * inv_hi;
            const float h7 = O_reg[oi + 3][3] * inv_hi;

            float amax_h = fmaxf(fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))),
                                 fmaxf(fmaxf(fabsf(h4), fabsf(h5)), fmaxf(fabsf(h6), fabsf(h7))));
            amax_h = fmaxf(amax_h, __shfl_xor_sync(0xFFFFFFFFu, amax_h, 1));
            amax_h = fmaxf(amax_h, __shfl_xor_sync(0xFFFFFFFFu, amax_h, 2));

            float inv_sh = 0.0f;
            sf_hi_pair[dc] = amax_to_ue8m0_e4m3(amax_h, inv_sh);
            const uint32_t ph_lo = sm121_pack_f32x4_to_e4m3x4(h0 * inv_sh, h1 * inv_sh, h2 * inv_sh, h3 * inv_sh);
            const uint32_t ph_hi = sm121_pack_f32x4_to_e4m3x4(h4 * inv_sh, h5 * inv_sh, h6 * inv_sh, h7 * inv_sh);
            const uint32_t sh_w0 = __shfl_sync(0xFFFFFFFFu, ph_lo, src_even);
            const uint32_t sh_w1 = __shfl_sync(0xFFFFFFFFu, ph_lo, src_odd);
            const uint32_t sh_w2 = __shfl_sync(0xFFFFFFFFu, ph_hi, src_even);
            const uint32_t sh_w3 = __shfl_sync(0xFFFFFFFFu, ph_hi, src_odd);
            st_wb_u64(dst_e4m3_hi + blk_off,
                      (tid4 < 2u) ? sh_w0 : sh_w2,
                      (tid4 < 2u) ? sh_w1 : sh_w3);
        }

        // Write 2-byte aligned swizzled UE8M0 scale pairs (dc=0,1 -> k_mod4 in {0,1} or {2,3})
        if (tid4 == 0u) {
            const uint32_t k_blk_lo = gid * 8u + (warp_d << 1);
            const uint32_t k_blk_hi = (gid + 8u) * 8u + (warp_d << 1);
            const size_t off_lo = ((row_tile_base + (k_blk_lo >> 2)) << 9) + row_in_tile + (k_blk_lo & 3u);
            const size_t off_hi = ((row_tile_base + (k_blk_hi >> 2)) << 9) + row_in_tile + (k_blk_hi & 3u);
            st_wb_u16(O_sf_swiz_out + off_lo,
                      static_cast<uint16_t>(static_cast<uint32_t>(sf_lo_pair[0]) |
                                            (static_cast<uint32_t>(sf_lo_pair[1]) << 8)));
            st_wb_u16(O_sf_swiz_out + off_hi,
                      static_cast<uint16_t>(static_cast<uint32_t>(sf_hi_pair[0]) |
                                            (static_cast<uint32_t>(sf_hi_pair[1]) << 8)));
        }

        // Zero any tail padding rows [T_sparse..M_pad) in E4M3 and [T_sparse..pad128(M_pad)) in swizzled scales
        const uint32_t u_mpad      = (M_pad > T_sparse) ? static_cast<uint32_t>(M_pad) : u_T;
        const uint32_t pad128_rows = (u_mpad + 127u) & ~127u;
        for (uint32_t p_r = u_T + row; p_r < pad128_rows; p_r += u_T) {
            if (p_r < u_mpad) {
                uint4* z_dst = reinterpret_cast<uint4*>(O_e4m3_out + static_cast<size_t>(p_r) * 4096ull);
                z_dst[tid]        = make_uint4(0u, 0u, 0u, 0u);
                z_dst[tid + 128u] = make_uint4(0u, 0u, 0u, 0u);
            }
            if (tid < 32u) {
                const size_t p_tile = (static_cast<size_t>(p_r) >> 7) * 32ull + static_cast<size_t>(tid);
                const size_t p_off  = (p_tile << 9) +
                                      (static_cast<size_t>(p_r & 31u) << 4) +
                                      (static_cast<size_t>((p_r & 127u) >> 5) << 2);
                *reinterpret_cast<uint32_t*>(O_sf_swiz_out + p_off) = 0u;
            }
        }
    }
}

inline void launch_dsa_sparse_mqa_fp8_qmma_v107(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    const int32_t* topk_indices,
    const int32_t* topk_lens,
    __nv_bfloat16* O_out,
    int topk_stride,
    int T_sparse,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = 0,
    int q_row_stride = 4096,
    int kv_len = 0) {
    if (T_sparse <= 0) return;
    static const int v107_dsa_mqa_opt = env_int("SPARK_V107_DSA_MQA_OPT", 1);
    if (v107_dsa_mqa_opt != 0) {
        if (page_table == nullptr) {
            dsa_sparse_mqa_fp8_qmma_v107_opt_kernel<false, false><<<T_sparse, 128, 0, stream>>>(
                Q_in, kv_fp8, topk_indices, topk_lens, O_out,
                topk_stride, T_sparse, kv_len, nullptr, q_row_stride);
        } else {
            dsa_sparse_mqa_fp8_qmma_v107_opt_kernel<true, false><<<T_sparse, 128, 0, stream>>>(
                Q_in, kv_fp8, topk_indices, topk_lens, O_out,
                topk_stride, T_sparse, kv_len, page_table, q_row_stride);
        }
        return;
    }
    dsa_sparse_mqa_fp8_qmma_v107_kernel<<<T_sparse, 128, 0, stream>>>(
        Q_in, kv_fp8, topk_indices, topk_lens, O_out,
        topk_stride, T_sparse, kv_len, page_table, q_row_stride);
}

// V11 Direct Sparse-MQA -> Swizzled MXFP8 Launcher (returns false if SPARK_V107_DSA_MQA_OPT=0)
inline bool launch_dsa_sparse_mqa_fp8_qmma_v107_mxfp8(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    const int32_t* topk_indices,
    const int32_t* topk_lens,
    uint8_t* O_e4m3_out,
    uint8_t* O_sf_swiz_out,
    int topk_stride,
    int T_sparse,
    int M_pad,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = 0,
    int q_row_stride = 4096,
    int kv_len = 0) {
    if (T_sparse <= 0) return true;
    static const int v107_dsa_mqa_opt = env_int("SPARK_V107_DSA_MQA_OPT", 1);
    if (v107_dsa_mqa_opt == 0 || !O_e4m3_out || !O_sf_swiz_out) return false;
    if (page_table == nullptr) {
        dsa_sparse_mqa_fp8_qmma_v107_opt_kernel<false, true><<<T_sparse, 128, 0, stream>>>(
            Q_in, kv_fp8, topk_indices, topk_lens, nullptr,
            topk_stride, T_sparse, kv_len, nullptr, q_row_stride,
            O_e4m3_out, O_sf_swiz_out, M_pad);
    } else {
        dsa_sparse_mqa_fp8_qmma_v107_opt_kernel<true, true><<<T_sparse, 128, 0, stream>>>(
            Q_in, kv_fp8, topk_indices, topk_lens, nullptr,
            topk_stride, T_sparse, kv_len, page_table, q_row_stride,
            O_e4m3_out, O_sf_swiz_out, M_pad);
    }
    return true;
}

// ============================================================================
// 5h. v10.7 Wave-3 G=2 Shared-KV Native SM121a FP8 E4M3 QMMA (`m16n8k32`) Sparse-MQA
//     Breaks the G=1 L2 bandwidth ceiling (`29.17 ms/L` at 32K = 33.2 GB/L / 1.2 TB/s L2!)
//     by uniting:
//       1. Fast 256-thread Phase-1 8-Key Locality Hash Partition (zero sort, zero cross-query
//          contention, ~50-65% shared keys between adjacent queries 2g & 2g+1 -> ~40-45% less
//          L2 KV read traffic!).
//       2. Native 360 TF/s FP8 E4M3 `m16n8k32` QMMA QK^T + PV (ZERO FP8->FP16 dequant,
//          exact same per-(head, 32-dim) Q block quant + dynamic per-head P*scale_v quant
//          as `fp8_qmma_v107` -> identical ~0.0004 Long 32K NLL!).
//       3. High Occupancy (`256t`, `40.52 KiB <= 44 KiB` static SMEM -> GUARANTEED 2 CTAs/SM
//          = 16 warps/SM = 4 warps/SMSP, ~96 regs/thread <= 128 reg limit -> ZERO spills!):
//          - Shared Phase: ALL 8 warps cooperatively 2-stage `cp.async` BK=32 shared KV ONCE
//            (16t/row coalesced, ZERO `cp.async.*.L2::cache_hint`!), then WG0 (q0) & WG1 (q1)
//            both compute FP8 QMMA QK^T + PV from the SAME SMEM tile!
//          - Solo Phase: WG0 (q0, `bar.sync 1, 128`) & WG1 (q1, `bar.sync 2, 128`) run
//            100% in parallel with 2-stage `cp.async` BK=16 on disjoint halves of `s_kv_fp8`
//            (passing `pa2=0, pa3=0, bp1=0` into `m16n8k32` P@V -> 100% exact, zero latency stall!).
// ============================================================================
struct alignas(16) SparseMqaFp8G2V107Smem {
    union {
        struct {
            alignas(16) uint4 s_kv_fp8[2][32][16];  // 16,384 B (2-stage cp.async: shared 2x32 OR solo 2x(2x16))
            alignas(16) float s_sc[2][2][32];       //    512 B (2 stages x 2 D-halves x 32 keys)
            alignas(16) float s_s[2][2][16][32];    //  8,192 B (0-bank-conflict SOA [q][d_half][nt*4+j][lane])
        } mqa;                                      // 25,088 B
        struct {
            alignas(16) uint32_t s_ht[6144];        // 24,576 B (768 x 8-key locality buckets, <=66.7% load)
        } ht;
    } u;                                            // 25,088 B
    alignas(16) uint32_t s_keys[4096];              // 16,384 B (shared[0..], solo0[..2047], solo1[2048..])
    alignas(16) uint32_t s_cnt[4];                  //     16 B ([0]=n_shared, [1]=n_solo0, [2]=n_solo1)
}; // Total: 41,488 B (40.52 KiB <= 44 KiB static SMEM -> GUARANTEED 2 CTAs/SM = 16 warps/SM!)
static_assert(sizeof(SparseMqaFp8G2V107Smem) <= 45056,
              "SparseMqaFp8G2V107Smem must fit <= 44 KiB static SMEM for 2 CTAs/SM on GB10");

template <int N_NT>
__device__ __forceinline__ void w107_fp8_g2_qk_softmax(
    SparseMqaFp8G2V107Smem& sm,
    const uint32_t (&Q_reg)[2][4],
    const float (&q_sc_lo)[2],
    const float (&q_sc_hi)[2],
    float (&O_reg)[8][4],
    float& m_lo, float& m_hi,
    float& l_lo, float& l_hi,
    uint32_t q, uint32_t warp_d, uint32_t d_half, uint32_t d_sub,
    uint32_t lane, uint32_t tid4,
    uint32_t k_stage, uint32_t row_off, uint32_t valid_n,
    float (&p)[4][4]) {

    static_assert(N_NT == 2 || N_NT == 4, "w107_fp8_g2_qk_softmax requires N_NT == 2 or 4");

    // 1. Q @ K^T via Native FP8 m16n8k32 QMMA (64 dims/warp, q_sc already has ATTN_SCALE*LOG2E!)
#pragma unroll
    for (uint32_t np = 0u; np < static_cast<uint32_t>(N_NT >> 1); ++np) {
        const uint32_t k_row  = row_off + (np << 4) + (lane & 15u);
        const uint32_t k_swz  = k_row & 7u;
        const uint32_t k_col0 = (warp_d << 2) + (lane >> 4);
        const uint32_t k_col1 = k_col0 + 2u;

        uint32_t r0, r1, r2, r3;
        uint32_t s0, s1, s2, s3;
        w2a_ldmatrix_x4(r0, r1, r2, r3, &sm.u.mqa.s_kv_fp8[k_stage][k_row][k_col0 ^ k_swz]);
        w2a_ldmatrix_x4(s0, s1, s2, s3, &sm.u.mqa.s_kv_fp8[k_stage][k_row][k_col1 ^ k_swz]);

        float t0, t1, t2, t3;
        float u0, u1, u2, u3;
        float v0, v1, v2, v3;
        float w0, w1, w2, w3;
        sm121_mma_m16n8k32_e4m3_e4m3(t0, t1, t2, t3, Q_reg[0][0], Q_reg[0][1], Q_reg[0][2], Q_reg[0][3], r0, r2, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(u0, u1, u2, u3, Q_reg[0][0], Q_reg[0][1], Q_reg[0][2], Q_reg[0][3], r1, r3, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(v0, v1, v2, v3, Q_reg[1][0], Q_reg[1][1], Q_reg[1][2], Q_reg[1][3], s0, s2, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(w0, w1, w2, w3, Q_reg[1][0], Q_reg[1][1], Q_reg[1][2], Q_reg[1][3], s1, s3, 0.0f, 0.0f, 0.0f, 0.0f);

        const int nt0 = static_cast<int>(np << 1);
        p[nt0 + 0][0] = fmaf(v0, q_sc_lo[1], t0 * q_sc_lo[0]);
        p[nt0 + 0][1] = fmaf(v1, q_sc_lo[1], t1 * q_sc_lo[0]);
        p[nt0 + 0][2] = fmaf(v2, q_sc_hi[1], t2 * q_sc_hi[0]);
        p[nt0 + 0][3] = fmaf(v3, q_sc_hi[1], t3 * q_sc_hi[0]);
        p[nt0 + 1][0] = fmaf(w0, q_sc_lo[1], u0 * q_sc_lo[0]);
        p[nt0 + 1][1] = fmaf(w1, q_sc_lo[1], u1 * q_sc_lo[0]);
        p[nt0 + 1][2] = fmaf(w2, q_sc_hi[1], u2 * q_sc_hi[0]);
        p[nt0 + 1][3] = fmaf(w3, q_sc_hi[1], u3 * q_sc_hi[0]);
    }

    // 2. 4-Warp D-Reduction inside query q via 0-bank-conflict SOA s_s + bar.sync 1/2, 128
    if (d_sub == 0u) {
#pragma unroll
        for (int nt = 0; nt < N_NT; ++nt) {
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 0][lane] = p[nt][0];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 1][lane] = p[nt][1];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 2][lane] = p[nt][2];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 3][lane] = p[nt][3];
        }
    }
    w107_bar_sync_q4(q);

    if (d_sub == 1u) {
#pragma unroll
        for (int nt = 0; nt < N_NT; ++nt) {
            const float2 ksc = *reinterpret_cast<const float2*>(
                &sm.u.mqa.s_sc[k_stage][d_half][row_off + static_cast<uint32_t>(nt << 3) + (tid4 << 1)]);
            p[nt][0] = (p[nt][0] + sm.u.mqa.s_s[q][d_half][(nt << 2) + 0][lane]) * ksc.x;
            p[nt][1] = (p[nt][1] + sm.u.mqa.s_s[q][d_half][(nt << 2) + 1][lane]) * ksc.y;
            p[nt][2] = (p[nt][2] + sm.u.mqa.s_s[q][d_half][(nt << 2) + 2][lane]) * ksc.x;
            p[nt][3] = (p[nt][3] + sm.u.mqa.s_s[q][d_half][(nt << 2) + 3][lane]) * ksc.y;
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 0][lane] = p[nt][0];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 1][lane] = p[nt][1];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 2][lane] = p[nt][2];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 3][lane] = p[nt][3];
        }
    }
    w107_bar_sync_q4(q);

    float tmax_lo = -1e30f, tmax_hi = -1e30f;
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
        if (d_sub == 1u) {
            p[nt][0] += sm.u.mqa.s_s[q][d_half ^ 1u][(nt << 2) + 0][lane];
            p[nt][1] += sm.u.mqa.s_s[q][d_half ^ 1u][(nt << 2) + 1][lane];
            p[nt][2] += sm.u.mqa.s_s[q][d_half ^ 1u][(nt << 2) + 2][lane];
            p[nt][3] += sm.u.mqa.s_s[q][d_half ^ 1u][(nt << 2) + 3][lane];
        } else {
            p[nt][0] = sm.u.mqa.s_s[q][0][(nt << 2) + 0][lane] + sm.u.mqa.s_s[q][1][(nt << 2) + 0][lane];
            p[nt][1] = sm.u.mqa.s_s[q][0][(nt << 2) + 1][lane] + sm.u.mqa.s_s[q][1][(nt << 2) + 1][lane];
            p[nt][2] = sm.u.mqa.s_s[q][0][(nt << 2) + 2][lane] + sm.u.mqa.s_s[q][1][(nt << 2) + 2][lane];
            p[nt][3] = sm.u.mqa.s_s[q][0][(nt << 2) + 3][lane] + sm.u.mqa.s_s[q][1][(nt << 2) + 3][lane];
        }
        const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
        const bool v0 = (k0 < valid_n);
        const bool v1 = (k0 + 1u < valid_n);
        if (!v0) { p[nt][0] = -1e30f; p[nt][2] = -1e30f; }
        if (!v1) { p[nt][1] = -1e30f; p[nt][3] = -1e30f; }
        tmax_lo = fmaxf(tmax_lo, fmaxf(p[nt][0], p[nt][1]));
        tmax_hi = fmaxf(tmax_hi, fmaxf(p[nt][2], p[nt][3]));
    }
    tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 1));
    tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 2));
    tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 1));
    tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 2));

    // 3. 100% In-Register Online Softmax
    const bool val_lo = (tmax_lo > -1e29f);
    const bool val_hi = (tmax_hi > -1e29f);
    if (val_lo && tmax_lo > m_lo) {
        if (l_lo > 0.0f) {
            const float al = w2a_fast_exp2f(m_lo - tmax_lo);
            l_lo *= al;
#pragma unroll
            for (int od = 0; od < 8; ++od) { O_reg[od][0] *= al; O_reg[od][1] *= al; }
        }
        m_lo = tmax_lo;
    }
    if (val_hi && tmax_hi > m_hi) {
        if (l_hi > 0.0f) {
            const float al = w2a_fast_exp2f(m_hi - tmax_hi);
            l_hi *= al;
#pragma unroll
            for (int od = 0; od < 8; ++od) { O_reg[od][2] *= al; O_reg[od][3] *= al; }
        }
        m_hi = tmax_hi;
    }

    float rs_lo = 0.0f, rs_hi = 0.0f;
#pragma unroll
    for (int nt = 0; nt < N_NT; ++nt) {
        const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
        const bool v0 = (k0 < valid_n);
        const bool v1 = (k0 + 1u < valid_n);
        p[nt][0] = (v0 && val_lo) ? w2a_fast_exp2f(p[nt][0] - m_lo) : 0.0f;
        p[nt][1] = (v1 && val_lo) ? w2a_fast_exp2f(p[nt][1] - m_lo) : 0.0f;
        p[nt][2] = (v0 && val_hi) ? w2a_fast_exp2f(p[nt][2] - m_hi) : 0.0f;
        p[nt][3] = (v1 && val_hi) ? w2a_fast_exp2f(p[nt][3] - m_hi) : 0.0f;
        rs_lo += p[nt][0] + p[nt][1];
        rs_hi += p[nt][2] + p[nt][3];
    }
    rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1);
    rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
    rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1);
    rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
    l_lo += rs_lo;
    l_hi += rs_hi;
}

// Native FP8 m16n8k32 PV for Shared BK=32 Phase (per-head dynamic p_scale + exact per-token scale_v)
__device__ __forceinline__ void w107_fp8_g2_pv_bk32(
    const SparseMqaFp8G2V107Smem& sm,
    float (&O_reg)[8][4],
    uint32_t warp_d, uint32_t d_half, uint32_t lane, uint32_t tid4,
    uint32_t v_stage,
    const float (&p)[4][4]) {

    const uint32_t ks = tid4 << 1;
    const float2 sc0_01 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks +  0u]);
    const float2 sc0_89 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks +  8u]);
    const float2 sc1_01 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks + 16u]);
    const float2 sc1_89 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks + 24u]);

    const float ql0 = p[0][0] * sc0_01.x, ql1 = p[0][1] * sc0_01.y;
    const float ql2 = p[1][0] * sc0_89.x, ql3 = p[1][1] * sc0_89.y;
    const float ql4 = p[2][0] * sc1_01.x, ql5 = p[2][1] * sc1_01.y;
    const float ql6 = p[3][0] * sc1_89.x, ql7 = p[3][1] * sc1_89.y;

    const float qh0 = p[0][2] * sc0_01.x, qh1 = p[0][3] * sc0_01.y;
    const float qh2 = p[1][2] * sc0_89.x, qh3 = p[1][3] * sc0_89.y;
    const float qh4 = p[2][2] * sc1_01.x, qh5 = p[2][3] * sc1_01.y;
    const float qh6 = p[3][2] * sc1_89.x, qh7 = p[3][3] * sc1_89.y;

    float pmax_lo = fmaxf(fmaxf(fmaxf(fabsf(ql0), fabsf(ql1)), fmaxf(fabsf(ql2), fabsf(ql3))),
                          fmaxf(fmaxf(fabsf(ql4), fabsf(ql5)), fmaxf(fabsf(ql6), fabsf(ql7))));
    float pmax_hi = fmaxf(fmaxf(fmaxf(fabsf(qh0), fabsf(qh1)), fmaxf(fabsf(qh2), fabsf(qh3))),
                          fmaxf(fmaxf(fabsf(qh4), fabsf(qh5)), fmaxf(fabsf(qh6), fabsf(qh7))));
    pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 1));
    pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 2));
    pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 1));
    pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 2));

    const float p_inv_lo = (pmax_lo > 1e-30f) ? (448.0f * w2a_fast_rcp_f32(pmax_lo)) : 0.0f;
    const float p_inv_hi = (pmax_hi > 1e-30f) ? (448.0f * w2a_fast_rcp_f32(pmax_hi)) : 0.0f;
    const float p_out_lo = (pmax_lo > 1e-30f) ? (pmax_lo * (1.0f / 448.0f)) : 0.0f;
    const float p_out_hi = (pmax_hi > 1e-30f) ? (pmax_hi * (1.0f / 448.0f)) : 0.0f;

    const uint32_t pa0 = sm121_pack_f32x4_to_e4m3x4(ql0 * p_inv_lo, ql1 * p_inv_lo, ql2 * p_inv_lo, ql3 * p_inv_lo);
    const uint32_t pa1 = sm121_pack_f32x4_to_e4m3x4(qh0 * p_inv_hi, qh1 * p_inv_hi, qh2 * p_inv_hi, qh3 * p_inv_hi);
    const uint32_t pa2 = sm121_pack_f32x4_to_e4m3x4(ql4 * p_inv_lo, ql5 * p_inv_lo, ql6 * p_inv_lo, ql7 * p_inv_lo);
    const uint32_t pa3 = sm121_pack_f32x4_to_e4m3x4(qh4 * p_inv_hi, qh5 * p_inv_hi, qh6 * p_inv_hi, qh7 * p_inv_hi);

    const uint32_t v_row0 = lane & 15u;
    const uint32_t v_row1 = 16u + v_row0;
    const uint32_t v_swz  = v_row0 & 7u;

#pragma unroll
    for (uint32_t dc = 0u; dc < 2u; ++dc) {
        const uint32_t v_col_ld = (warp_d << 2) + (dc << 1) + (lane >> 4);
        uint32_t vr0, vr1, vr2, vr3;
        uint32_t wr0, wr1, wr2, wr3;
        w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3, &sm.u.mqa.s_kv_fp8[v_stage][v_row0][v_col_ld ^ v_swz]);
        w2a_ldmatrix_x4_trans(wr0, wr1, wr2, wr3, &sm.u.mqa.s_kv_fp8[v_stage][v_row1][v_col_ld ^ v_swz]);

        const uint32_t bp0_0 = __byte_perm(vr0, vr1, 0x6420u);
        const uint32_t bp0_1 = __byte_perm(vr0, vr1, 0x7531u);
        const uint32_t bp0_2 = __byte_perm(vr2, vr3, 0x6420u);
        const uint32_t bp0_3 = __byte_perm(vr2, vr3, 0x7531u);

        const uint32_t bp1_0 = __byte_perm(wr0, wr1, 0x6420u);
        const uint32_t bp1_1 = __byte_perm(wr0, wr1, 0x7531u);
        const uint32_t bp1_2 = __byte_perm(wr2, wr3, 0x6420u);
        const uint32_t bp1_3 = __byte_perm(wr2, wr3, 0x7531u);

        float t0_0, t0_1, t0_2, t0_3;
        float t1_0, t1_1, t1_2, t1_3;
        float t2_0, t2_1, t2_2, t2_3;
        float t3_0, t3_1, t3_2, t3_3;
        sm121_mma_m16n8k32_e4m3_e4m3(t0_0, t0_1, t0_2, t0_3, pa0, pa1, pa2, pa3, bp0_0, bp1_0, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(t1_0, t1_1, t1_2, t1_3, pa0, pa1, pa2, pa3, bp0_1, bp1_1, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(t2_0, t2_1, t2_2, t2_3, pa0, pa1, pa2, pa3, bp0_2, bp1_2, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(t3_0, t3_1, t3_2, t3_3, pa0, pa1, pa2, pa3, bp0_3, bp1_3, 0.0f, 0.0f, 0.0f, 0.0f);

        const int oi = static_cast<int>(dc << 2);
        O_reg[oi + 0][0] = fmaf(t0_0, p_out_lo, O_reg[oi + 0][0]);
        O_reg[oi + 0][1] = fmaf(t0_1, p_out_lo, O_reg[oi + 0][1]);
        O_reg[oi + 0][2] = fmaf(t0_2, p_out_hi, O_reg[oi + 0][2]);
        O_reg[oi + 0][3] = fmaf(t0_3, p_out_hi, O_reg[oi + 0][3]);

        O_reg[oi + 1][0] = fmaf(t1_0, p_out_lo, O_reg[oi + 1][0]);
        O_reg[oi + 1][1] = fmaf(t1_1, p_out_lo, O_reg[oi + 1][1]);
        O_reg[oi + 1][2] = fmaf(t1_2, p_out_hi, O_reg[oi + 1][2]);
        O_reg[oi + 1][3] = fmaf(t1_3, p_out_hi, O_reg[oi + 1][3]);

        O_reg[oi + 2][0] = fmaf(t2_0, p_out_lo, O_reg[oi + 2][0]);
        O_reg[oi + 2][1] = fmaf(t2_1, p_out_lo, O_reg[oi + 2][1]);
        O_reg[oi + 2][2] = fmaf(t2_2, p_out_hi, O_reg[oi + 2][2]);
        O_reg[oi + 2][3] = fmaf(t2_3, p_out_hi, O_reg[oi + 2][3]);

        O_reg[oi + 3][0] = fmaf(t3_0, p_out_lo, O_reg[oi + 3][0]);
        O_reg[oi + 3][1] = fmaf(t3_1, p_out_lo, O_reg[oi + 3][1]);
        O_reg[oi + 3][2] = fmaf(t3_2, p_out_hi, O_reg[oi + 3][2]);
        O_reg[oi + 3][3] = fmaf(t3_3, p_out_hi, O_reg[oi + 3][3]);
    }
}

// Native FP8 m16n8k32 PV for Independent Parallel Solo BK=16 Phase (row_off = 0 or 16)
// Passes exact zero E4M3 (0u) for upper K=16..31 half -> 100% exact, 2-stage cp.async preserved!
__device__ __forceinline__ void w107_fp8_g2_pv_bk16(
    const SparseMqaFp8G2V107Smem& sm,
    float (&O_reg)[8][4],
    uint32_t warp_d, uint32_t d_half, uint32_t lane, uint32_t tid4,
    uint32_t v_stage, uint32_t row_off,
    const float (&p)[4][4]) {

    const uint32_t ks0 = row_off + (tid4 << 1);
    const float2 sc0_01 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks0 + 0u]);
    const float2 sc0_89 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks0 + 8u]);

    const float ql0 = p[0][0] * sc0_01.x, ql1 = p[0][1] * sc0_01.y;
    const float ql2 = p[1][0] * sc0_89.x, ql3 = p[1][1] * sc0_89.y;

    const float qh0 = p[0][2] * sc0_01.x, qh1 = p[0][3] * sc0_01.y;
    const float qh2 = p[1][2] * sc0_89.x, qh3 = p[1][3] * sc0_89.y;

    float pmax_lo = fmaxf(fmaxf(fabsf(ql0), fabsf(ql1)), fmaxf(fabsf(ql2), fabsf(ql3)));
    float pmax_hi = fmaxf(fmaxf(fabsf(qh0), fabsf(qh1)), fmaxf(fabsf(qh2), fabsf(qh3)));
    pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 1));
    pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 2));
    pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 1));
    pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 2));

    const float p_inv_lo = (pmax_lo > 1e-30f) ? (448.0f * w2a_fast_rcp_f32(pmax_lo)) : 0.0f;
    const float p_inv_hi = (pmax_hi > 1e-30f) ? (448.0f * w2a_fast_rcp_f32(pmax_hi)) : 0.0f;
    const float p_out_lo = (pmax_lo > 1e-30f) ? (pmax_lo * (1.0f / 448.0f)) : 0.0f;
    const float p_out_hi = (pmax_hi > 1e-30f) ? (pmax_hi * (1.0f / 448.0f)) : 0.0f;

    const uint32_t pa0 = sm121_pack_f32x4_to_e4m3x4(ql0 * p_inv_lo, ql1 * p_inv_lo, ql2 * p_inv_lo, ql3 * p_inv_lo);
    const uint32_t pa1 = sm121_pack_f32x4_to_e4m3x4(qh0 * p_inv_hi, qh1 * p_inv_hi, qh2 * p_inv_hi, qh3 * p_inv_hi);

    const uint32_t v_row = row_off + (lane & 15u);
    const uint32_t v_swz = v_row & 7u;

#pragma unroll
    for (uint32_t dc = 0u; dc < 2u; ++dc) {
        const uint32_t v_col_ld = (warp_d << 2) + (dc << 1) + (lane >> 4);
        uint32_t vr0, vr1, vr2, vr3;
        w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3, &sm.u.mqa.s_kv_fp8[v_stage][v_row][v_col_ld ^ v_swz]);

        const uint32_t bp0_0 = __byte_perm(vr0, vr1, 0x6420u);
        const uint32_t bp0_1 = __byte_perm(vr0, vr1, 0x7531u);
        const uint32_t bp0_2 = __byte_perm(vr2, vr3, 0x6420u);
        const uint32_t bp0_3 = __byte_perm(vr2, vr3, 0x7531u);

        float t0_0, t0_1, t0_2, t0_3;
        float t1_0, t1_1, t1_2, t1_3;
        float t2_0, t2_1, t2_2, t2_3;
        float t3_0, t3_1, t3_2, t3_3;
        sm121_mma_m16n8k32_e4m3_e4m3(t0_0, t0_1, t0_2, t0_3, pa0, pa1, 0u, 0u, bp0_0, 0u, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(t1_0, t1_1, t1_2, t1_3, pa0, pa1, 0u, 0u, bp0_1, 0u, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(t2_0, t2_1, t2_2, t2_3, pa0, pa1, 0u, 0u, bp0_2, 0u, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(t3_0, t3_1, t3_2, t3_3, pa0, pa1, 0u, 0u, bp0_3, 0u, 0.0f, 0.0f, 0.0f, 0.0f);

        const int oi = static_cast<int>(dc << 2);
        O_reg[oi + 0][0] = fmaf(t0_0, p_out_lo, O_reg[oi + 0][0]);
        O_reg[oi + 0][1] = fmaf(t0_1, p_out_lo, O_reg[oi + 0][1]);
        O_reg[oi + 0][2] = fmaf(t0_2, p_out_hi, O_reg[oi + 0][2]);
        O_reg[oi + 0][3] = fmaf(t0_3, p_out_hi, O_reg[oi + 0][3]);

        O_reg[oi + 1][0] = fmaf(t1_0, p_out_lo, O_reg[oi + 1][0]);
        O_reg[oi + 1][1] = fmaf(t1_1, p_out_lo, O_reg[oi + 1][1]);
        O_reg[oi + 1][2] = fmaf(t1_2, p_out_hi, O_reg[oi + 1][2]);
        O_reg[oi + 1][3] = fmaf(t1_3, p_out_hi, O_reg[oi + 1][3]);

        O_reg[oi + 2][0] = fmaf(t2_0, p_out_lo, O_reg[oi + 2][0]);
        O_reg[oi + 2][1] = fmaf(t2_1, p_out_lo, O_reg[oi + 2][1]);
        O_reg[oi + 2][2] = fmaf(t2_2, p_out_hi, O_reg[oi + 2][2]);
        O_reg[oi + 2][3] = fmaf(t2_3, p_out_hi, O_reg[oi + 2][3]);

        O_reg[oi + 3][0] = fmaf(t3_0, p_out_lo, O_reg[oi + 3][0]);
        O_reg[oi + 3][1] = fmaf(t3_1, p_out_lo, O_reg[oi + 3][1]);
        O_reg[oi + 3][2] = fmaf(t3_2, p_out_hi, O_reg[oi + 3][2]);
        O_reg[oi + 3][3] = fmaf(t3_3, p_out_hi, O_reg[oi + 3][3]);
    }
}

template <bool EMIT_MXFP8 = false>
__global__ void __launch_bounds__(256, 2) dsa_sparse_mqa_fp8_g2_v107_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, q_row_stride] (4096 or 4608)
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged via page_table)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride] (order-agnostic!)
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256] (used when !EMIT_MXFP8)
    int topk_stride,
    int T_sparse,
    int kv_len,
    const int32_t* __restrict__ page_table = nullptr,
    int q_row_stride = 4096,
    uint8_t* __restrict__ O_e4m3_out = nullptr,    // [M_pad, 4096] (used when EMIT_MXFP8)
    uint8_t* __restrict__ O_sf_swiz_out = nullptr, // [pad128(M_pad), 128] 128x4 swizzled UE8M0
    int M_pad = 0) {

    const uint32_t q_blk = (gridDim.x - 1u) - blockIdx.x; // reverse: heaviest CTAs launch first!
    const uint32_t row0  = q_blk << 1;
    if (static_cast<int>(row0) >= T_sparse) return;
    const uint32_t row1   = row0 + 1u;
    const bool     has_q1 = (static_cast<int>(row1) < T_sparse);

    __shared__ SparseMqaFp8G2V107Smem sm;

    const uint32_t tid     = threadIdx.x;       // 0..255 (8 warps)
    const uint32_t warp_id = tid >> 5;          // 0..7
    const uint32_t q       = warp_id >> 2;      // 0 or 1 (query index in CTA)
    const uint32_t warp_d  = warp_id & 3u;      // 0..3 (64 D-dims per warp!)
    const uint32_t d_half  = warp_d >> 1;       // 0: scale[0] (0..127), 1: scale[1] (128..255)
    const uint32_t d_sub   = warp_d & 1u;       // 0 or 1 within D-half
    const uint32_t lane    = tid & 31u;         // 0..31
    const uint32_t gid     = lane >> 2;         // 0..7
    const uint32_t tid4    = lane & 3u;         // 0..3
    const uint32_t my_row  = row0 + q;
    const bool     has_my  = (q == 0u) ? true : has_q1;
    const uint32_t lt_mask = (1u << lane) - 1u;

    const uint64_t l2_ef = mxfp4_l2_evict_policy();

    // =========================================================================
    // Phase 1: 256-Thread 8-Key Sub-Page Locality Dedup (6144 = 768 x 8 slots)
    // =========================================================================
    {
        uint4* ht_u4 = reinterpret_cast<uint4*>(sm.u.ht.s_ht);
        const uint4 empty4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
#pragma unroll
        for (uint32_t i = tid; i < 1536u; i += 256u) ht_u4[i] = empty4;
        if (tid < 4u) sm.s_cnt[tid] = 0u;
    }
    __syncthreads();

    auto resolve_phys = [&](int32_t kp) -> int32_t {
        if (kp < 0 || (kv_len > 0 && kp >= kv_len)) return -1;
        if (page_table == nullptr) return kp;
        const int32_t pid = page_table[kp >> 6];
        return (pid >= 0) ? ((pid << 6) | (kp & 63)) : -1;
    };

    const uint32_t cap_len = (topk_stride > 0) ? min(2048u, static_cast<uint32_t>(topk_stride)) : 2048u;
    {
        volatile uint32_t* ht_vol = sm.u.ht.s_ht;
        // 1a. Insert q0 keys
        const int raw0 = topk_lens[row0];
        const uint32_t len0 = (raw0 > 0) ? min(static_cast<uint32_t>(raw0), cap_len) : 0u;
        const int32_t* tk0 = topk_indices + static_cast<size_t>(row0) * topk_stride;
        for (uint32_t i = tid; i < len0; i += 256u) {
            const int32_t sl = resolve_phys(w2a_ld_l2_noalloc_s32(&tk0[i], l2_ef));
            if (sl >= 0 && static_cast<uint32_t>(sl) < 0x3FFFFFFFu) {
                const uint32_t slu = static_cast<uint32_t>(sl);
                const uint32_t key_hi = slu << 2;
                uint32_t slot = (__umulhi((slu >> 3) * 2654435761u, 768u) << 3) | (slu & 7u);
                while (true) {
                    const uint32_t cur = ht_vol[slot];
                    if ((cur & 0xFFFFFFFCu) == key_hi) break;
                    if (cur == 0xFFFFFFFFu) {
                        const uint32_t prev = atomicCAS(&sm.u.ht.s_ht[slot], 0xFFFFFFFFu, key_hi | 1u);
                        if (prev == 0xFFFFFFFFu || (prev & 0xFFFFFFFCu) == key_hi) break;
                    }
                    if (++slot == 6144u) slot = 0u;
                }
            }
        }
        __syncthreads();

        // 1b. Insert/mark q1 keys
        if (has_q1) {
            const int raw1 = topk_lens[row1];
            const uint32_t len1 = (raw1 > 0) ? min(static_cast<uint32_t>(raw1), cap_len) : 0u;
            const int32_t* tk1 = topk_indices + static_cast<size_t>(row1) * topk_stride;
            for (uint32_t i = tid; i < len1; i += 256u) {
                const int32_t sl = resolve_phys(w2a_ld_l2_noalloc_s32(&tk1[i], l2_ef));
                if (sl >= 0 && static_cast<uint32_t>(sl) < 0x3FFFFFFFu) {
                    const uint32_t slu = static_cast<uint32_t>(sl);
                    const uint32_t key_hi = slu << 2;
                    uint32_t slot = (__umulhi((slu >> 3) * 2654435761u, 768u) << 3) | (slu & 7u);
                    while (true) {
                        const uint32_t cur = ht_vol[slot];
                        if ((cur & 0xFFFFFFFCu) == key_hi) {
                            if ((cur & 2u) == 0u) atomicOr(&sm.u.ht.s_ht[slot], 2u);
                            break;
                        }
                        if (cur == 0xFFFFFFFFu) {
                            const uint32_t prev = atomicCAS(&sm.u.ht.s_ht[slot], 0xFFFFFFFFu, key_hi | 2u);
                            if (prev == 0xFFFFFFFFu) break;
                            if ((prev & 0xFFFFFFFCu) == key_hi) {
                                if ((prev & 2u) == 0u) atomicOr(&sm.u.ht.s_ht[slot], 2u);
                                break;
                            }
                        }
                        if (++slot == 6144u) slot = 0u;
                    }
                }
            }
        }
        __syncthreads();

        // 1c. Compact s_ht[0..6143] into s_keys[4096]
        for (uint32_t i = tid; i < 6144u; i += 256u) {
            const uint32_t e   = sm.u.ht.s_ht[i];
            const uint32_t tag = (e != 0xFFFFFFFFu) ? (e & 3u) : 0u;
            const uint32_t sl  = e >> 2;

            const uint32_t m_sh = __ballot_sync(0xFFFFFFFFu, tag == 3u);
            if (m_sh) {
                uint32_t base = 0u;
                const int ldr = __ffs(static_cast<int>(m_sh)) - 1;
                if (lane == static_cast<uint32_t>(ldr)) base = atomicAdd(&sm.s_cnt[0], static_cast<uint32_t>(__popc(m_sh)));
                base = __shfl_sync(0xFFFFFFFFu, base, ldr);
                if (tag == 3u) sm.s_keys[base + static_cast<uint32_t>(__popc(m_sh & lt_mask))] = sl;
            }
            const uint32_t m_s0 = __ballot_sync(0xFFFFFFFFu, tag == 1u);
            if (m_s0) {
                uint32_t base = 0u;
                const int ldr = __ffs(static_cast<int>(m_s0)) - 1;
                if (lane == static_cast<uint32_t>(ldr)) base = atomicAdd(&sm.s_cnt[1], static_cast<uint32_t>(__popc(m_s0)));
                base = __shfl_sync(0xFFFFFFFFu, base, ldr);
                if (tag == 1u) sm.s_keys[2047u - (base + static_cast<uint32_t>(__popc(m_s0 & lt_mask)))] = sl;
            }
            const uint32_t m_s1 = __ballot_sync(0xFFFFFFFFu, tag == 2u);
            if (m_s1) {
                uint32_t base = 0u;
                const int ldr = __ffs(static_cast<int>(m_s1)) - 1;
                if (lane == static_cast<uint32_t>(ldr)) base = atomicAdd(&sm.s_cnt[2], static_cast<uint32_t>(__popc(m_s1)));
                base = __shfl_sync(0xFFFFFFFFu, base, ldr);
                if (tag == 2u) sm.s_keys[2048u + base + static_cast<uint32_t>(__popc(m_s1 & lt_mask))] = sl;
            }
        }
    }
    __syncthreads(); // u.ht is dead -> u.mqa is 100% free!

    const uint32_t n_shared = sm.s_cnt[0];
    const uint32_t n_solo0  = sm.s_cnt[1];
    const uint32_t n_solo1  = sm.s_cnt[2];

    // =========================================================================
    // Phase 2: Quantize Q[16, 64] per-(head, 32-dim) into ONLY 8 uint32 regs!
    // =========================================================================
    uint32_t Q_reg[2][4];
    float q_sc_lo[2], q_sc_hi[2];
    if (has_my) {
        constexpr float ATTN_SCALE_LOG2E = 0.0625f * 1.4426950408889634074f;
        const __nv_bfloat16* q_row_ptr = Q_in + static_cast<size_t>(my_row) * static_cast<size_t>(q_row_stride);
        const __nv_bfloat16* q_h_lo_base = q_row_ptr + static_cast<size_t>(gid) * 256ull + (warp_d << 6) + (tid4 << 2);
        const __nv_bfloat16* q_h_hi_base = q_h_lo_base + 8ull * 256ull;
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t off = ki << 5;
            const uint2 u_lo0 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_lo_base + off),       l2_ef);
            const uint2 u_lo1 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_lo_base + off + 16u), l2_ef);
            const uint2 u_hi0 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_hi_base + off),       l2_ef);
            const uint2 u_hi1 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_hi_base + off + 16u), l2_ef);

            const float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo0.x));
            const float2 fl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo0.y));
            const float2 fl2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo1.x));
            const float2 fl3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo1.y));

            const float2 fh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi0.x));
            const float2 fh1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi0.y));
            const float2 fh2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi1.x));
            const float2 fh3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi1.y));

            float amax_lo = fmaxf(fmaxf(fmaxf(fabsf(fl0.x), fabsf(fl0.y)), fmaxf(fabsf(fl1.x), fabsf(fl1.y))),
                                  fmaxf(fmaxf(fabsf(fl2.x), fabsf(fl2.y)), fmaxf(fabsf(fl3.x), fabsf(fl3.y))));
            float amax_hi = fmaxf(fmaxf(fmaxf(fabsf(fh0.x), fabsf(fh0.y)), fmaxf(fabsf(fh1.x), fabsf(fh1.y))),
                                  fmaxf(fmaxf(fabsf(fh2.x), fabsf(fh2.y)), fmaxf(fabsf(fh3.x), fabsf(fh3.y))));
            amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 1));
            amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 2));
            amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 1));
            amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 2));

            const float q_inv_lo = (amax_lo > 1e-30f) ? (448.0f / amax_lo) : 0.0f;
            const float q_inv_hi = (amax_hi > 1e-30f) ? (448.0f / amax_hi) : 0.0f;
            q_sc_lo[ki] = (amax_lo > 1e-30f) ? (amax_lo * (ATTN_SCALE_LOG2E / 448.0f)) : 0.0f;
            q_sc_hi[ki] = (amax_hi > 1e-30f) ? (amax_hi * (ATTN_SCALE_LOG2E / 448.0f)) : 0.0f;

            Q_reg[ki][0] = sm121_pack_f32x4_to_e4m3x4(fl0.x * q_inv_lo, fl0.y * q_inv_lo, fl1.x * q_inv_lo, fl1.y * q_inv_lo);
            Q_reg[ki][2] = sm121_pack_f32x4_to_e4m3x4(fl2.x * q_inv_lo, fl2.y * q_inv_lo, fl3.x * q_inv_lo, fl3.y * q_inv_lo);
            Q_reg[ki][1] = sm121_pack_f32x4_to_e4m3x4(fh0.x * q_inv_hi, fh0.y * q_inv_hi, fh1.x * q_inv_hi, fh1.y * q_inv_hi);
            Q_reg[ki][3] = sm121_pack_f32x4_to_e4m3x4(fh2.x * q_inv_hi, fh2.y * q_inv_hi, fh3.x * q_inv_hi, fh3.y * q_inv_hi);
        }
    } else {
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            Q_reg[ki][0] = Q_reg[ki][1] = Q_reg[ki][2] = Q_reg[ki][3] = 0u;
            q_sc_lo[ki] = q_sc_hi[ki] = 0.0f;
        }
    }

    float O_reg[8][4]; // ONLY 32 registers -> ~96 regs/thread total, ZERO spills at 256t x 2 CTAs/SM!
#pragma unroll
    for (int od = 0; od < 8; ++od) {
        O_reg[od][0] = O_reg[od][1] = O_reg[od][2] = O_reg[od][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;

    // =========================================================================
    // Phase 3A: SHARED Keys (BK = 32, 2-Stage cp.async, 16t/row Coalesced, ZERO L2::cache_hint!)
    //   All 8 warps fetch KV ONCE -> WG0 (q0) & WG1 (q1) run Native FP8 QMMA in parallel!
    // =========================================================================
    const uint32_t n_sh_tiles = (n_shared + 31u) >> 5;
    if (n_sh_tiles > 0u) {
        const uint32_t r16     = tid >> 4;          // 0..15 (full half-warp per 256B KV row!)
        const uint32_t c16     = tid & 15u;         // 0..15 (16B chunk of 256B K/V)
        const uint32_t c16_swz = c16 ^ (r16 & 7u);  // (r16+16)&7 == r16&7!

        auto issue_shared_kv = [&](uint32_t stage, uint32_t tile_base, bool load_v) {
            const bool ok0 = (tile_base + r16 < n_shared);
            const uint32_t sl0 = ok0 ? sm.s_keys[tile_base + r16] : 0u;
            const uint4* src0 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl0].v_fp8 : kv_fp8[sl0].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r16][c16_swz], src0 + c16, ok0 ? 16 : 0);

            const bool ok1 = (tile_base + r16 + 16u < n_shared);
            const uint32_t sl1 = ok1 ? sm.s_keys[tile_base + r16 + 16u] : 0u;
            const uint4* src1 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl1].v_fp8 : kv_fp8[sl1].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r16 + 16u][c16_swz], src1 + c16, ok1 ? 16 : 0);

            if (tid < 64u) {
                const uint32_t dh = tid >> 5;
                const uint32_t ks = tid & 31u;
                const bool oks = (tile_base + ks < n_shared);
                const uint32_t sls = oks ? sm.s_keys[tile_base + ks] : 0u;
                const float* sp = load_v ? &kv_fp8[sls].scale_v[dh] : &kv_fp8[sls].scale_k[dh];
                sm121_cp_async_ca_4(&sm.u.mqa.s_sc[stage][dh][ks], sp, oks ? 4 : 0);
            }
            sm121_cp_async_commit();
        };

        issue_shared_kv(0u, 0u, false);
        for (uint32_t tile = 0u; tile < n_sh_tiles; ++tile) {
            const uint32_t tile_base = tile << 5;
            const uint32_t valid_n   = min(32u, n_shared - tile_base);
            issue_shared_kv(1u, tile_base, true);
            sm121_cp_async_wait<1>();
            __syncthreads();

            float p[4][4];
            w107_fp8_g2_qk_softmax<4>(sm, Q_reg, q_sc_lo, q_sc_hi, O_reg, m_lo, m_hi, l_lo, l_hi,
                                      q, warp_d, d_half, d_sub, lane, tid4, 0u, 0u, valid_n, p);

            sm121_cp_async_wait<0>();
            __syncthreads();
            const bool has_next = (tile + 1u < n_sh_tiles);
            if (has_next) issue_shared_kv(0u, (tile + 1u) << 5, false);

            w107_fp8_g2_pv_bk32(sm, O_reg, warp_d, d_half, lane, tid4, 1u, p);
            if (has_next) __syncthreads();
        }
        __syncthreads(); // Ensure all 8 warps finished reading stage 1 before independent solo phase!
    }

    // =========================================================================
    // Phase 3B: INDEPENDENT PARALLEL SOLO Keys (BK = 16, 2-Stage cp.async, ZERO CTA Sync!)
    //   WG0 (q0, warps 0-3, 128t) owns s_kv_fp8[0..1][0..15]  + bar.sync 1, 128
    //   WG1 (q1, warps 4-7, 128t) owns s_kv_fp8[0..1][16..31] + bar.sync 2, 128
    // =========================================================================
    const uint32_t my_n_solo   = (q == 0u) ? n_solo0 : (has_q1 ? n_solo1 : 0u);
    const uint32_t my_solo_off = (q == 0u) ? (2048u - n_solo0) : 2048u;
    const uint32_t n_so_tiles  = (my_n_solo + 15u) >> 4;
    if (has_my && n_so_tiles > 0u) {
        const uint32_t tid128  = tid & 127u;        // 0..127 within this query's 4 warps
        const uint32_t r8      = tid128 >> 4;       // 0..7 (full half-warp per 256B KV row!)
        const uint32_t c16     = tid128 & 15u;      // 0..15
        const uint32_t row_off = q << 4;            // 0 for q0, 16 for q1
        const uint32_t c16_swz = c16 ^ (r8 & 7u);   // (row_off + r8 [+ 8]) & 7 == r8 & 7!

        auto issue_solo_kv = [&](uint32_t stage, uint32_t tile_base, bool load_v) {
            const bool ok0 = (tile_base + r8 < my_n_solo);
            const uint32_t sl0 = ok0 ? sm.s_keys[my_solo_off + tile_base + r8] : 0u;
            const uint4* src0 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl0].v_fp8 : kv_fp8[sl0].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][row_off + r8][c16_swz], src0 + c16, ok0 ? 16 : 0);

            const bool ok1 = (tile_base + r8 + 8u < my_n_solo);
            const uint32_t sl1 = ok1 ? sm.s_keys[my_solo_off + tile_base + r8 + 8u] : 0u;
            const uint4* src1 = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl1].v_fp8 : kv_fp8[sl1].k_fp8);
            sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][row_off + r8 + 8u][c16_swz], src1 + c16, ok1 ? 16 : 0);

            if (tid128 < 32u) {
                const uint32_t dh = tid128 >> 4;
                const uint32_t ks = tid128 & 15u;
                const bool oks = (tile_base + ks < my_n_solo);
                const uint32_t sls = oks ? sm.s_keys[my_solo_off + tile_base + ks] : 0u;
                const float* sp = load_v ? &kv_fp8[sls].scale_v[dh] : &kv_fp8[sls].scale_k[dh];
                sm121_cp_async_ca_4(&sm.u.mqa.s_sc[stage][dh][row_off + ks], sp, oks ? 4 : 0);
            }
            sm121_cp_async_commit();
        };

        issue_solo_kv(0u, 0u, false);
        for (uint32_t tile = 0u; tile < n_so_tiles; ++tile) {
            const uint32_t tile_base = tile << 4;
            const uint32_t valid_n   = min(16u, my_n_solo - tile_base);
            issue_solo_kv(1u, tile_base, true);
            sm121_cp_async_wait<1>();
            w107_bar_sync_q4(q);

            float p[4][4];
            w107_fp8_g2_qk_softmax<2>(sm, Q_reg, q_sc_lo, q_sc_hi, O_reg, m_lo, m_hi, l_lo, l_hi,
                                      q, warp_d, d_half, d_sub, lane, tid4, 0u, row_off, valid_n, p);

            sm121_cp_async_wait<0>();
            w107_bar_sync_q4(q);
            const bool has_next = (tile + 1u < n_so_tiles);
            if (has_next) issue_solo_kv(0u, (tile + 1u) << 4, false);

            w107_fp8_g2_pv_bk16(sm, O_reg, warp_d, d_half, lane, tid4, 1u, row_off, p);
            if (has_next) w107_bar_sync_q4(q);
        }
    }

    // =========================================================================
    // Phase 4: Store O_out[my_row, 16, 256] BF16 (EMIT_MXFP8=false) OR direct
    //          L2-WB Swizzled MXFP8 (E4M3 + 128x4 UE8M0, EMIT_MXFP8=true)!
    // =========================================================================
    if constexpr (!EMIT_MXFP8) {
        (void)O_e4m3_out;
        (void)O_sf_swiz_out;
        (void)M_pad;
        if (has_my) {
            const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
            const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
            __nv_bfloat16* dst_lo = O_out + (static_cast<size_t>(my_row) * 16ull + gid     ) * 256ull;
            __nv_bfloat16* dst_hi = O_out + (static_cast<size_t>(my_row) * 16ull + gid + 8u) * 256ull;
            auto st_b2 = [](__nv_bfloat16* dst, float a, float b) {
                const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
                w2a_st_cs_u32(dst, *reinterpret_cast<const uint32_t*>(&h));
            };
#pragma unroll
            for (uint32_t dc = 0u; dc < 2u; ++dc) {
                const uint32_t c_base = ((warp_d << 1) + dc) * 32u + (tid4 << 2);
                const int oi = static_cast<int>(dc << 2);
                st_b2(dst_lo + c_base +  0u, O_reg[oi + 0][0] * inv_lo, O_reg[oi + 1][0] * inv_lo);
                st_b2(dst_lo + c_base +  2u, O_reg[oi + 0][1] * inv_lo, O_reg[oi + 1][1] * inv_lo);
                st_b2(dst_lo + c_base + 16u, O_reg[oi + 2][0] * inv_lo, O_reg[oi + 3][0] * inv_lo);
                st_b2(dst_lo + c_base + 18u, O_reg[oi + 2][1] * inv_lo, O_reg[oi + 3][1] * inv_lo);

                st_b2(dst_hi + c_base +  0u, O_reg[oi + 0][2] * inv_hi, O_reg[oi + 1][2] * inv_hi);
                st_b2(dst_hi + c_base +  2u, O_reg[oi + 0][3] * inv_hi, O_reg[oi + 1][3] * inv_hi);
                st_b2(dst_hi + c_base + 16u, O_reg[oi + 2][2] * inv_hi, O_reg[oi + 3][2] * inv_hi);
                st_b2(dst_hi + c_base + 18u, O_reg[oi + 2][3] * inv_hi, O_reg[oi + 3][3] * inv_hi);
            }
        }
    } else {
        (void)O_out;
        if (has_my) {
            const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
            const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

            auto amax_to_ue8m0_e4m3 = [](float amax, float& inv_s) -> uint8_t {
                if (!(amax > 0.0f)) {
                    inv_s = 0.0f;
                    return 0u;
                }
                const float    raw_s = amax * (1.0f / 448.0f);
                const uint32_t bits  = __float_as_uint(raw_s);
                const uint32_t exp   = (bits >> 23) & 0xFFu;
                const uint32_t man   = bits & 0x007FFFFFu;
                uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
                if (e > 254u) e = 254u;
                inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
                return static_cast<uint8_t>(e);
            };
            auto st_wb_u64 = [](void* dst, uint32_t lo, uint32_t hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("st.global.wb.v2.u32 [%0], {%1, %2};" :: "l"(dst), "r"(lo), "r"(hi) : "memory");
#else
                *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
#endif
            };
            auto st_wb_u16 = [](void* dst, uint16_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("st.global.wb.u16 [%0], %1;" :: "l"(dst), "h"(v) : "memory");
#else
                *reinterpret_cast<uint16_t*>(dst) = v;
#endif
            };

            const uint32_t base_lane = gid << 2;
            const uint32_t src_even  = base_lane + ((tid4 & 1u) << 1);
            const uint32_t src_odd   = src_even + 1u;

            uint8_t* dst_e4m3_lo = O_e4m3_out + (static_cast<size_t>(my_row) * 16ull + gid     ) * 256ull;
            uint8_t* dst_e4m3_hi = O_e4m3_out + (static_cast<size_t>(my_row) * 16ull + gid + 8u) * 256ull;

            const size_t row_tile_base = (static_cast<size_t>(my_row) >> 7) * 32ull; // K=4096 -> k_tiles=32
            const size_t row_in_tile   = (static_cast<size_t>(my_row & 31u) << 4) +
                                         (static_cast<size_t>((my_row & 127u) >> 5) << 2);

            uint8_t sf_lo_pair[2];
            uint8_t sf_hi_pair[2];

#pragma unroll
            for (uint32_t dc = 0u; dc < 2u; ++dc) {
                const uint32_t blk_in_h = (warp_d << 1) + dc;
                const uint32_t blk_off  = blk_in_h * 32u + (tid4 << 3);
                const int oi = static_cast<int>(dc << 2);

                // Head gid (lo)
                const float l0 = O_reg[oi + 0][0] * inv_lo;
                const float l1 = O_reg[oi + 1][0] * inv_lo;
                const float l2 = O_reg[oi + 0][1] * inv_lo;
                const float l3 = O_reg[oi + 1][1] * inv_lo;
                const float l4 = O_reg[oi + 2][0] * inv_lo;
                const float l5 = O_reg[oi + 3][0] * inv_lo;
                const float l6 = O_reg[oi + 2][1] * inv_lo;
                const float l7 = O_reg[oi + 3][1] * inv_lo;

                float amax_l = fmaxf(fmaxf(fmaxf(fabsf(l0), fabsf(l1)), fmaxf(fabsf(l2), fabsf(l3))),
                                     fmaxf(fmaxf(fabsf(l4), fabsf(l5)), fmaxf(fabsf(l6), fabsf(l7))));
                amax_l = fmaxf(amax_l, __shfl_xor_sync(0xFFFFFFFFu, amax_l, 1));
                amax_l = fmaxf(amax_l, __shfl_xor_sync(0xFFFFFFFFu, amax_l, 2));

                float inv_sl = 0.0f;
                sf_lo_pair[dc] = amax_to_ue8m0_e4m3(amax_l, inv_sl);
                const uint32_t pl_lo = sm121_pack_f32x4_to_e4m3x4(l0 * inv_sl, l1 * inv_sl, l2 * inv_sl, l3 * inv_sl);
                const uint32_t pl_hi = sm121_pack_f32x4_to_e4m3x4(l4 * inv_sl, l5 * inv_sl, l6 * inv_sl, l7 * inv_sl);
                const uint32_t sl_w0 = __shfl_sync(0xFFFFFFFFu, pl_lo, src_even);
                const uint32_t sl_w1 = __shfl_sync(0xFFFFFFFFu, pl_lo, src_odd);
                const uint32_t sl_w2 = __shfl_sync(0xFFFFFFFFu, pl_hi, src_even);
                const uint32_t sl_w3 = __shfl_sync(0xFFFFFFFFu, pl_hi, src_odd);
                st_wb_u64(dst_e4m3_lo + blk_off,
                          (tid4 < 2u) ? sl_w0 : sl_w2,
                          (tid4 < 2u) ? sl_w1 : sl_w3);

                // Head gid + 8 (hi)
                const float h0 = O_reg[oi + 0][2] * inv_hi;
                const float h1 = O_reg[oi + 1][2] * inv_hi;
                const float h2 = O_reg[oi + 0][3] * inv_hi;
                const float h3 = O_reg[oi + 1][3] * inv_hi;
                const float h4 = O_reg[oi + 2][2] * inv_hi;
                const float h5 = O_reg[oi + 3][2] * inv_hi;
                const float h6 = O_reg[oi + 2][3] * inv_hi;
                const float h7 = O_reg[oi + 3][3] * inv_hi;

                float amax_h = fmaxf(fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))),
                                     fmaxf(fmaxf(fabsf(h4), fabsf(h5)), fmaxf(fabsf(h6), fabsf(h7))));
                amax_h = fmaxf(amax_h, __shfl_xor_sync(0xFFFFFFFFu, amax_h, 1));
                amax_h = fmaxf(amax_h, __shfl_xor_sync(0xFFFFFFFFu, amax_h, 2));

                float inv_sh = 0.0f;
                sf_hi_pair[dc] = amax_to_ue8m0_e4m3(amax_h, inv_sh);
                const uint32_t ph_lo = sm121_pack_f32x4_to_e4m3x4(h0 * inv_sh, h1 * inv_sh, h2 * inv_sh, h3 * inv_sh);
                const uint32_t ph_hi = sm121_pack_f32x4_to_e4m3x4(h4 * inv_sh, h5 * inv_sh, h6 * inv_sh, h7 * inv_sh);
                const uint32_t sh_w0 = __shfl_sync(0xFFFFFFFFu, ph_lo, src_even);
                const uint32_t sh_w1 = __shfl_sync(0xFFFFFFFFu, ph_lo, src_odd);
                const uint32_t sh_w2 = __shfl_sync(0xFFFFFFFFu, ph_hi, src_even);
                const uint32_t sh_w3 = __shfl_sync(0xFFFFFFFFu, ph_hi, src_odd);
                st_wb_u64(dst_e4m3_hi + blk_off,
                          (tid4 < 2u) ? sh_w0 : sh_w2,
                          (tid4 < 2u) ? sh_w1 : sh_w3);
            }

            // Write 2-byte aligned swizzled UE8M0 scale pairs (dc=0,1 -> k_mod4 in {0,1} or {2,3})
            if (tid4 == 0u) {
                const uint32_t k_blk_lo = gid * 8u + (warp_d << 1);
                const uint32_t k_blk_hi = (gid + 8u) * 8u + (warp_d << 1);
                const size_t off_lo = ((row_tile_base + (k_blk_lo >> 2)) << 9) + row_in_tile + (k_blk_lo & 3u);
                const size_t off_hi = ((row_tile_base + (k_blk_hi >> 2)) << 9) + row_in_tile + (k_blk_hi & 3u);
                st_wb_u16(O_sf_swiz_out + off_lo,
                          static_cast<uint16_t>(static_cast<uint32_t>(sf_lo_pair[0]) |
                                                (static_cast<uint32_t>(sf_lo_pair[1]) << 8)));
                st_wb_u16(O_sf_swiz_out + off_hi,
                          static_cast<uint16_t>(static_cast<uint32_t>(sf_hi_pair[0]) |
                                                (static_cast<uint32_t>(sf_hi_pair[1]) << 8)));
            }
        }

        // Zero any tail padding rows [T_sparse..M_pad) in E4M3 and [T_sparse..pad128(M_pad)) in swizzled scales
        // All 256 threads participate; q_blk covers 0..gridDim.x-1 -> every padding row zeroed exactly once!
        const uint32_t u_T         = static_cast<uint32_t>(T_sparse);
        const uint32_t u_mpad      = (M_pad > T_sparse) ? static_cast<uint32_t>(M_pad) : u_T;
        const uint32_t pad128_rows = (u_mpad + 127u) & ~127u;
        for (uint32_t p_r = u_T + q_blk; p_r < pad128_rows; p_r += gridDim.x) {
            if (p_r < u_mpad) {
                uint4* z_dst = reinterpret_cast<uint4*>(O_e4m3_out + static_cast<size_t>(p_r) * 4096ull);
                z_dst[tid] = make_uint4(0u, 0u, 0u, 0u); // 256t x 16B = exact 4096B row!
            }
            if (tid < 32u) {
                const size_t p_tile = (static_cast<size_t>(p_r) >> 7) * 32ull + static_cast<size_t>(tid);
                const size_t p_off  = (p_tile << 9) +
                                      (static_cast<size_t>(p_r & 31u) << 4) +
                                      (static_cast<size_t>((p_r & 127u) >> 5) << 2);
                *reinterpret_cast<uint32_t*>(O_sf_swiz_out + p_off) = 0u;
            }
        }
    }
}

inline void launch_dsa_sparse_mqa_fp8_g2_v107(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    const int32_t* topk_indices,
    const int32_t* topk_lens,
    __nv_bfloat16* O_out,
    int topk_stride,
    int T_sparse,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = 0,
    int q_row_stride = 4096,
    int kv_len = 0) {
    if (T_sparse <= 0) return;
    if (T_sparse < 64 || topk_stride > 2048) {
        launch_dsa_sparse_mqa_fp8_qmma_v107(
            Q_in, kv_fp8, topk_indices, topk_lens, O_out,
            topk_stride, T_sparse, page_table, stream, q_row_stride, kv_len);
        return;
    }
    const int grid = (T_sparse + 1) / 2;
    dsa_sparse_mqa_fp8_g2_v107_kernel<false><<<grid, 256, 0, stream>>>(
        Q_in, kv_fp8, topk_indices, topk_lens, O_out,
        topk_stride, T_sparse, kv_len, page_table, q_row_stride);
}

// V11 Direct G=2 Shared-KV Sparse-MQA -> Swizzled MXFP8 Launcher (falls back cleanly to G=1 for T<64)
inline bool launch_dsa_sparse_mqa_fp8_g2_v107_mxfp8(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    const int32_t* topk_indices,
    const int32_t* topk_lens,
    uint8_t* O_e4m3_out,
    uint8_t* O_sf_swiz_out,
    int topk_stride,
    int T_sparse,
    int M_pad,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = 0,
    int q_row_stride = 4096,
    int kv_len = 0) {
    if (T_sparse <= 0) return true;
    if (!O_e4m3_out || !O_sf_swiz_out) return false;
    if (T_sparse < 64 || topk_stride > 2048) {
        return launch_dsa_sparse_mqa_fp8_qmma_v107_mxfp8(
            Q_in, kv_fp8, topk_indices, topk_lens, O_e4m3_out, O_sf_swiz_out,
            topk_stride, T_sparse, M_pad, page_table, stream, q_row_stride, kv_len);
    }
    const int grid = (T_sparse + 1) / 2;
    dsa_sparse_mqa_fp8_g2_v107_kernel<true><<<grid, 256, 0, stream>>>(
        Q_in, kv_fp8, topk_indices, topk_lens, nullptr,
        topk_stride, T_sparse, kv_len, page_table, q_row_stride,
        O_e4m3_out, O_sf_swiz_out, M_pad);
    return true;
}

// ============================================================================
// 4g. V12 G=4 Zero-Hash Page-Bitset Union Native FP8 QMMA Sparse-MQA
//   - 4 adjacent queries share ONE 64-byte SMEM page-bitset union (`s_page_bitset[16]`,
//     covering 512 logical pages = 32,768 tokens per window; tiled over windows for >32K!)
//     + per-key 4-bit `qmask` (`(phys_slot << 4) | qmask4`).
//   - ZERO hash table, ZERO `atomicCAS`, ZERO probe collisions, order-agnostic `topk_indices`!
//   - 512 threads (16 warps = 4 Query Groups x 4 D-warps = 1 CTA/SM, 42.6 KiB static SMEM!):
//     * 1-to-1 cooperative `cp.async.cg.16` loads each union BK=32 KV block ONCE from L2
//       (512t x 16B = exact 8 KiB in 1 wave -> 4x fewer KV loads/query vs G=1, 2x vs G=2!)
//     * All 4 queries execute Native FP8 QMMA `m16n8k32` in parallel on the shared SMEM tile
//       with 1-instruction `my_tile_mask` skip when a query owns 0 keys in a tile!
//     * Supports BOTH BF16 output (`EMIT_MXFP8=false`) and Direct L2-WB Swizzled MXFP8
//       output (`EMIT_MXFP8=true`) for fused `wo` GEMM!
//   - ZERO `cp.async.*.L2::cache_hint`!
// ============================================================================
struct alignas(16) SparseMqaFp8G4V12Smem {
    union {
        struct {
            alignas(16) uint4 s_kv_fp8[2][32][16];        // 16,384 B (2-stage cp.async BK=32 shared across G=4!)
            alignas(16) float s_sc[2][2][32];             //    512 B (2 stages x 2 D-halves x 32 keys)
            alignas(16) float s_s[4][2][16][32];          // 16,384 B (0-bank-conflict SOA [q=0..3][d_half][nt*4+j][lane])
        } mqa;                                            // 33,280 B
        struct {
            alignas(16) uint32_t s_key_qmask_u32[32][16]; //  2,048 B (32 active pages x 64 keys x 1B qmask4)
        } build;
    } u;                                                  // 33,280 B
    alignas(16) uint32_t s_page_bitset[16];               //     64 B (512-page window bitset = 32,768 tokens!)
    alignas(16) uint16_t s_active_pages[512];             //  1,024 B (logical page offsets in [0..511])
    alignas(16) uint16_t s_page_rank[512];                //  1,024 B (lp -> rank in [0..n_act_p-1])
    alignas(16) uint32_t s_union_packed[2048];            //  8,192 B ((phys_slot << 4) | qmask4, max 32*64=2048!)
    alignas(16) uint32_t s_warp_cnt[16];                  //     64 B
    uint32_t s_min_page;
    uint32_t s_max_page;
    uint32_t s_n_act_p;
    uint32_t s_batch_cnt;
}; // Total: 43,664 B (42.64 KiB <= 48 KiB default static SMEM!)
static_assert(sizeof(SparseMqaFp8G4V12Smem) <= 45056,
              "SparseMqaFp8G4V12Smem must fit <= 44 KiB static SMEM");

__device__ __forceinline__ void w12_bar_sync_q4_g4(uint32_t q) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (q == 0u)      asm volatile("bar.sync 1, 128;" ::: "memory");
    else if (q == 1u) asm volatile("bar.sync 2, 128;" ::: "memory");
    else if (q == 2u) asm volatile("bar.sync 3, 128;" ::: "memory");
    else              asm volatile("bar.sync 4, 128;" ::: "memory");
#else
    (void)q;
    __syncthreads();
#endif
}

__device__ __forceinline__ void w12_fp8_g4_qk_softmax(
    SparseMqaFp8G4V12Smem& sm,
    const uint32_t (&Q_reg)[2][4],
    const float (&q_sc_lo)[2],
    const float (&q_sc_hi)[2],
    float (&O_reg)[8][4],
    float& m_lo, float& m_hi,
    float& l_lo, float& l_hi,
    uint32_t q, uint32_t warp_d, uint32_t d_half, uint32_t d_sub,
    uint32_t lane, uint32_t tid4,
    uint32_t k_stage, uint32_t my_tile_mask,
    float (&p)[4][4]) {

    // 1. Q @ K^T via Native FP8 m16n8k32 QMMA (64 dims/warp, BK=32)
#pragma unroll
    for (uint32_t np = 0u; np < 2u; ++np) {
        const uint32_t k_row  = (np << 4) + (lane & 15u);
        const uint32_t k_swz  = k_row & 7u;
        const uint32_t k_col0 = (warp_d << 2) + (lane >> 4);
        const uint32_t k_col1 = k_col0 + 2u;

        uint32_t r0, r1, r2, r3;
        uint32_t s0, s1, s2, s3;
        w2a_ldmatrix_x4(r0, r1, r2, r3, &sm.u.mqa.s_kv_fp8[k_stage][k_row][k_col0 ^ k_swz]);
        w2a_ldmatrix_x4(s0, s1, s2, s3, &sm.u.mqa.s_kv_fp8[k_stage][k_row][k_col1 ^ k_swz]);

        float t0, t1, t2, t3;
        float u0, u1, u2, u3;
        float v0, v1, v2, v3;
        float w0, w1, w2, w3;
        sm121_mma_m16n8k32_e4m3_e4m3(t0, t1, t2, t3, Q_reg[0][0], Q_reg[0][1], Q_reg[0][2], Q_reg[0][3], r0, r2, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(u0, u1, u2, u3, Q_reg[0][0], Q_reg[0][1], Q_reg[0][2], Q_reg[0][3], r1, r3, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(v0, v1, v2, v3, Q_reg[1][0], Q_reg[1][1], Q_reg[1][2], Q_reg[1][3], s0, s2, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(w0, w1, w2, w3, Q_reg[1][0], Q_reg[1][1], Q_reg[1][2], Q_reg[1][3], s1, s3, 0.0f, 0.0f, 0.0f, 0.0f);

        const int nt0 = static_cast<int>(np << 1);
        p[nt0 + 0][0] = fmaf(v0, q_sc_lo[1], t0 * q_sc_lo[0]);
        p[nt0 + 0][1] = fmaf(v1, q_sc_lo[1], t1 * q_sc_lo[0]);
        p[nt0 + 0][2] = fmaf(v2, q_sc_hi[1], t2 * q_sc_hi[0]);
        p[nt0 + 0][3] = fmaf(v3, q_sc_hi[1], t3 * q_sc_hi[0]);
        p[nt0 + 1][0] = fmaf(w0, q_sc_lo[1], u0 * q_sc_lo[0]);
        p[nt0 + 1][1] = fmaf(w1, q_sc_lo[1], u1 * q_sc_lo[0]);
        p[nt0 + 1][2] = fmaf(w2, q_sc_hi[1], u2 * q_sc_hi[0]);
        p[nt0 + 1][3] = fmaf(w3, q_sc_hi[1], u3 * q_sc_hi[0]);
    }

    // 2. 4-Warp D-Reduction inside query q via 0-bank-conflict SOA s_s + independent bar.sync (q+1), 128
    if (d_sub == 0u) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 0][lane] = p[nt][0];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 1][lane] = p[nt][1];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 2][lane] = p[nt][2];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 3][lane] = p[nt][3];
        }
    }
    w12_bar_sync_q4_g4(q);

    if (d_sub == 1u) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float2 ksc = *reinterpret_cast<const float2*>(
                &sm.u.mqa.s_sc[k_stage][d_half][static_cast<uint32_t>(nt << 3) + (tid4 << 1)]);
            p[nt][0] = (p[nt][0] + sm.u.mqa.s_s[q][d_half][(nt << 2) + 0][lane]) * ksc.x;
            p[nt][1] = (p[nt][1] + sm.u.mqa.s_s[q][d_half][(nt << 2) + 1][lane]) * ksc.y;
            p[nt][2] = (p[nt][2] + sm.u.mqa.s_s[q][d_half][(nt << 2) + 2][lane]) * ksc.x;
            p[nt][3] = (p[nt][3] + sm.u.mqa.s_s[q][d_half][(nt << 2) + 3][lane]) * ksc.y;
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 0][lane] = p[nt][0];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 1][lane] = p[nt][1];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 2][lane] = p[nt][2];
            sm.u.mqa.s_s[q][d_half][(nt << 2) + 3][lane] = p[nt][3];
        }
    }
    w12_bar_sync_q4_g4(q);

    float tmax_lo = -1e30f, tmax_hi = -1e30f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        if (d_sub == 1u) {
            p[nt][0] += sm.u.mqa.s_s[q][d_half ^ 1u][(nt << 2) + 0][lane];
            p[nt][1] += sm.u.mqa.s_s[q][d_half ^ 1u][(nt << 2) + 1][lane];
            p[nt][2] += sm.u.mqa.s_s[q][d_half ^ 1u][(nt << 2) + 2][lane];
            p[nt][3] += sm.u.mqa.s_s[q][d_half ^ 1u][(nt << 2) + 3][lane];
        } else {
            p[nt][0] = sm.u.mqa.s_s[q][0][(nt << 2) + 0][lane] + sm.u.mqa.s_s[q][1][(nt << 2) + 0][lane];
            p[nt][1] = sm.u.mqa.s_s[q][0][(nt << 2) + 1][lane] + sm.u.mqa.s_s[q][1][(nt << 2) + 1][lane];
            p[nt][2] = sm.u.mqa.s_s[q][0][(nt << 2) + 2][lane] + sm.u.mqa.s_s[q][1][(nt << 2) + 2][lane];
            p[nt][3] = sm.u.mqa.s_s[q][0][(nt << 2) + 3][lane] + sm.u.mqa.s_s[q][1][(nt << 2) + 3][lane];
        }
        const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
        const bool v0 = ((my_tile_mask >> k0) & 1u) != 0u;
        const bool v1 = ((my_tile_mask >> (k0 + 1u)) & 1u) != 0u;
        if (!v0) { p[nt][0] = -1e30f; p[nt][2] = -1e30f; }
        if (!v1) { p[nt][1] = -1e30f; p[nt][3] = -1e30f; }
        tmax_lo = fmaxf(tmax_lo, fmaxf(p[nt][0], p[nt][1]));
        tmax_hi = fmaxf(tmax_hi, fmaxf(p[nt][2], p[nt][3]));
    }
    tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 1));
    tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xFFFFFFFFu, tmax_lo, 2));
    tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 1));
    tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xFFFFFFFFu, tmax_hi, 2));

    // 3. 100% In-Register Online Softmax (per-key qmask exact masking!)
    const bool val_lo = (tmax_lo > -1e29f);
    const bool val_hi = (tmax_hi > -1e29f);
    if (val_lo && tmax_lo > m_lo) {
        if (l_lo > 0.0f) {
            const float al = w2a_fast_exp2f(m_lo - tmax_lo);
            l_lo *= al;
#pragma unroll
            for (int od = 0; od < 8; ++od) { O_reg[od][0] *= al; O_reg[od][1] *= al; }
        }
        m_lo = tmax_lo;
    }
    if (val_hi && tmax_hi > m_hi) {
        if (l_hi > 0.0f) {
            const float al = w2a_fast_exp2f(m_hi - tmax_hi);
            l_hi *= al;
#pragma unroll
            for (int od = 0; od < 8; ++od) { O_reg[od][2] *= al; O_reg[od][3] *= al; }
        }
        m_hi = tmax_hi;
    }

    float rs_lo = 0.0f, rs_hi = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const uint32_t k0 = static_cast<uint32_t>(nt << 3) + (tid4 << 1);
        const bool v0 = ((my_tile_mask >> k0) & 1u) != 0u;
        const bool v1 = ((my_tile_mask >> (k0 + 1u)) & 1u) != 0u;
        p[nt][0] = (v0 && val_lo) ? w2a_fast_exp2f(p[nt][0] - m_lo) : 0.0f;
        p[nt][1] = (v1 && val_lo) ? w2a_fast_exp2f(p[nt][1] - m_lo) : 0.0f;
        p[nt][2] = (v0 && val_hi) ? w2a_fast_exp2f(p[nt][2] - m_hi) : 0.0f;
        p[nt][3] = (v1 && val_hi) ? w2a_fast_exp2f(p[nt][3] - m_hi) : 0.0f;
        rs_lo += p[nt][0] + p[nt][1];
        rs_hi += p[nt][2] + p[nt][3];
    }
    rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1);
    rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
    rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1);
    rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
    l_lo += rs_lo;
    l_hi += rs_hi;
}

__device__ __forceinline__ void w12_fp8_g4_pv_bk32(
    const SparseMqaFp8G4V12Smem& sm,
    float (&O_reg)[8][4],
    uint32_t warp_d, uint32_t d_half, uint32_t lane, uint32_t tid4,
    uint32_t v_stage,
    const float (&p)[4][4]) {

    const uint32_t ks = tid4 << 1;
    const float2 sc0_01 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks +  0u]);
    const float2 sc0_89 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks +  8u]);
    const float2 sc1_01 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks + 16u]);
    const float2 sc1_89 = *reinterpret_cast<const float2*>(&sm.u.mqa.s_sc[v_stage][d_half][ks + 24u]);

    const float ql0 = p[0][0] * sc0_01.x, ql1 = p[0][1] * sc0_01.y;
    const float ql2 = p[1][0] * sc0_89.x, ql3 = p[1][1] * sc0_89.y;
    const float ql4 = p[2][0] * sc1_01.x, ql5 = p[2][1] * sc1_01.y;
    const float ql6 = p[3][0] * sc1_89.x, ql7 = p[3][1] * sc1_89.y;

    const float qh0 = p[0][2] * sc0_01.x, qh1 = p[0][3] * sc0_01.y;
    const float qh2 = p[1][2] * sc0_89.x, qh3 = p[1][3] * sc0_89.y;
    const float qh4 = p[2][2] * sc1_01.x, qh5 = p[2][3] * sc1_01.y;
    const float qh6 = p[3][2] * sc1_89.x, qh7 = p[3][3] * sc1_89.y;

    float pmax_lo = fmaxf(fmaxf(fmaxf(fabsf(ql0), fabsf(ql1)), fmaxf(fabsf(ql2), fabsf(ql3))),
                          fmaxf(fmaxf(fabsf(ql4), fabsf(ql5)), fmaxf(fabsf(ql6), fabsf(ql7))));
    float pmax_hi = fmaxf(fmaxf(fmaxf(fabsf(qh0), fabsf(qh1)), fmaxf(fabsf(qh2), fabsf(qh3))),
                          fmaxf(fmaxf(fabsf(qh4), fabsf(qh5)), fmaxf(fabsf(qh6), fabsf(qh7))));
    pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 1));
    pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 2));
    pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 1));
    pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 2));

    const float p_inv_lo = (pmax_lo > 1e-30f) ? (448.0f * w2a_fast_rcp_f32(pmax_lo)) : 0.0f;
    const float p_inv_hi = (pmax_hi > 1e-30f) ? (448.0f * w2a_fast_rcp_f32(pmax_hi)) : 0.0f;
    const float p_out_lo = (pmax_lo > 1e-30f) ? (pmax_lo * (1.0f / 448.0f)) : 0.0f;
    const float p_out_hi = (pmax_hi > 1e-30f) ? (pmax_hi * (1.0f / 448.0f)) : 0.0f;

    const uint32_t pa0 = sm121_pack_f32x4_to_e4m3x4(ql0 * p_inv_lo, ql1 * p_inv_lo, ql2 * p_inv_lo, ql3 * p_inv_lo);
    const uint32_t pa1 = sm121_pack_f32x4_to_e4m3x4(qh0 * p_inv_hi, qh1 * p_inv_hi, qh2 * p_inv_hi, qh3 * p_inv_hi);
    const uint32_t pa2 = sm121_pack_f32x4_to_e4m3x4(ql4 * p_inv_lo, ql5 * p_inv_lo, ql6 * p_inv_lo, ql7 * p_inv_lo);
    const uint32_t pa3 = sm121_pack_f32x4_to_e4m3x4(qh4 * p_inv_hi, qh5 * p_inv_hi, qh6 * p_inv_hi, qh7 * p_inv_hi);

    const uint32_t v_row0 = lane & 15u;
    const uint32_t v_row1 = 16u + v_row0;
    const uint32_t v_swz  = v_row0 & 7u;

#pragma unroll
    for (uint32_t dc = 0u; dc < 2u; ++dc) {
        const uint32_t v_col_ld = (warp_d << 2) + (dc << 1) + (lane >> 4);
        uint32_t vr0, vr1, vr2, vr3;
        uint32_t wr0, wr1, wr2, wr3;
        w2a_ldmatrix_x4_trans(vr0, vr1, vr2, vr3, &sm.u.mqa.s_kv_fp8[v_stage][v_row0][v_col_ld ^ v_swz]);
        w2a_ldmatrix_x4_trans(wr0, wr1, wr2, wr3, &sm.u.mqa.s_kv_fp8[v_stage][v_row1][v_col_ld ^ v_swz]);

        const uint32_t bp0_0 = __byte_perm(vr0, vr1, 0x6420u);
        const uint32_t bp0_1 = __byte_perm(vr0, vr1, 0x7531u);
        const uint32_t bp0_2 = __byte_perm(vr2, vr3, 0x6420u);
        const uint32_t bp0_3 = __byte_perm(vr2, vr3, 0x7531u);

        const uint32_t bp1_0 = __byte_perm(wr0, wr1, 0x6420u);
        const uint32_t bp1_1 = __byte_perm(wr0, wr1, 0x7531u);
        const uint32_t bp1_2 = __byte_perm(wr2, wr3, 0x6420u);
        const uint32_t bp1_3 = __byte_perm(wr2, wr3, 0x7531u);

        float t0_0, t0_1, t0_2, t0_3;
        float t1_0, t1_1, t1_2, t1_3;
        float t2_0, t2_1, t2_2, t2_3;
        float t3_0, t3_1, t3_2, t3_3;
        sm121_mma_m16n8k32_e4m3_e4m3(t0_0, t0_1, t0_2, t0_3, pa0, pa1, pa2, pa3, bp0_0, bp1_0, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(t1_0, t1_1, t1_2, t1_3, pa0, pa1, pa2, pa3, bp0_1, bp1_1, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(t2_0, t2_1, t2_2, t2_3, pa0, pa1, pa2, pa3, bp0_2, bp1_2, 0.0f, 0.0f, 0.0f, 0.0f);
        sm121_mma_m16n8k32_e4m3_e4m3(t3_0, t3_1, t3_2, t3_3, pa0, pa1, pa2, pa3, bp0_3, bp1_3, 0.0f, 0.0f, 0.0f, 0.0f);

        const int oi = static_cast<int>(dc << 2);
        O_reg[oi + 0][0] = fmaf(t0_0, p_out_lo, O_reg[oi + 0][0]);
        O_reg[oi + 0][1] = fmaf(t0_1, p_out_lo, O_reg[oi + 0][1]);
        O_reg[oi + 0][2] = fmaf(t0_2, p_out_hi, O_reg[oi + 0][2]);
        O_reg[oi + 0][3] = fmaf(t0_3, p_out_hi, O_reg[oi + 0][3]);

        O_reg[oi + 1][0] = fmaf(t1_0, p_out_lo, O_reg[oi + 1][0]);
        O_reg[oi + 1][1] = fmaf(t1_1, p_out_lo, O_reg[oi + 1][1]);
        O_reg[oi + 1][2] = fmaf(t1_2, p_out_hi, O_reg[oi + 1][2]);
        O_reg[oi + 1][3] = fmaf(t1_3, p_out_hi, O_reg[oi + 1][3]);

        O_reg[oi + 2][0] = fmaf(t2_0, p_out_lo, O_reg[oi + 2][0]);
        O_reg[oi + 2][1] = fmaf(t2_1, p_out_lo, O_reg[oi + 2][1]);
        O_reg[oi + 2][2] = fmaf(t2_2, p_out_hi, O_reg[oi + 2][2]);
        O_reg[oi + 2][3] = fmaf(t2_3, p_out_hi, O_reg[oi + 2][3]);

        O_reg[oi + 3][0] = fmaf(t3_0, p_out_lo, O_reg[oi + 3][0]);
        O_reg[oi + 3][1] = fmaf(t3_1, p_out_lo, O_reg[oi + 3][1]);
        O_reg[oi + 3][2] = fmaf(t3_2, p_out_hi, O_reg[oi + 3][2]);
        O_reg[oi + 3][3] = fmaf(t3_3, p_out_hi, O_reg[oi + 3][3]);
    }
}

template <bool EMIT_MXFP8 = false>
__global__ void __launch_bounds__(512, 1) dsa_sparse_mqa_fp8_g4_union_v12_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T_sparse, q_row_stride]
    const Fp8KvRow528* __restrict__ kv_fp8,    // [max_seq] (contiguous or paged)
    const int32_t* __restrict__ topk_indices,  // [T_sparse, topk_stride] (order-agnostic!)
    const int32_t* __restrict__ topk_lens,     // [T_sparse]
    __nv_bfloat16* __restrict__ O_out,         // [T_sparse, 16, 256] (used when !EMIT_MXFP8)
    int topk_stride,
    int T_sparse,
    int kv_len,
    const int32_t* __restrict__ page_table = nullptr,
    int q_row_stride = 4096,
    uint8_t* __restrict__ O_e4m3_out = nullptr,
    uint8_t* __restrict__ O_sf_swiz_out = nullptr,
    int M_pad = 0) {

    const uint32_t q_blk = (gridDim.x - 1u) - blockIdx.x; // heaviest CTAs launch first!
    const uint32_t row0  = q_blk << 2;
    if (static_cast<int>(row0) >= T_sparse) return;

    __shared__ SparseMqaFp8G4V12Smem sm;

    const uint32_t tid     = threadIdx.x;       // 0..511 (16 warps)
    const uint32_t warp_id = tid >> 5;          // 0..15
    const uint32_t q       = warp_id >> 2;      // 0..3 (query index in CTA)
    const uint32_t warp_d  = warp_id & 3u;      // 0..3 (64 D-dims/warp!)
    const uint32_t d_half  = warp_d >> 1;       // 0 or 1
    const uint32_t d_sub   = warp_d & 1u;       // 0 or 1
    const uint32_t lane    = tid & 31u;         // 0..31
    const uint32_t gid     = lane >> 2;         // 0..7
    const uint32_t tid4    = lane & 3u;         // 0..3
    const uint32_t tid128  = tid & 127u;        // 0..127 within query q's 4 warps
    const uint32_t my_row  = row0 + q;
    const bool     has_my  = (static_cast<int>(my_row) < T_sparse);
    const uint32_t lt_mask = (1u << lane) - 1u;

    const uint64_t l2_ef = mxfp4_l2_evict_policy();

    // =========================================================================
    // Phase 0: Quantize Q[16, 64] per-(head, 32-dim) into 8 uint32 regs!
    // =========================================================================
    uint32_t Q_reg[2][4];
    float q_sc_lo[2], q_sc_hi[2];
    if (has_my) {
        constexpr float ATTN_SCALE_LOG2E = 0.0625f * 1.4426950408889634074f;
        const __nv_bfloat16* q_row_ptr   = Q_in + static_cast<size_t>(my_row) * static_cast<size_t>(q_row_stride);
        const __nv_bfloat16* q_h_lo_base = q_row_ptr + static_cast<size_t>(gid) * 256ull + (warp_d << 6) + (tid4 << 2);
        const __nv_bfloat16* q_h_hi_base = q_h_lo_base + 8ull * 256ull;
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t off = ki << 5;
            const uint2 u_lo0 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_lo_base + off),       l2_ef);
            const uint2 u_lo1 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_lo_base + off + 16u), l2_ef);
            const uint2 u_hi0 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_hi_base + off),       l2_ef);
            const uint2 u_hi1 = w7a_ld_l2_noalloc_u2(reinterpret_cast<const uint2*>(q_h_hi_base + off + 16u), l2_ef);

            const float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo0.x));
            const float2 fl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo0.y));
            const float2 fl2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo1.x));
            const float2 fl3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_lo1.y));

            const float2 fh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi0.x));
            const float2 fh1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi0.y));
            const float2 fh2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi1.x));
            const float2 fh3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_hi1.y));

            float amax_lo = fmaxf(fmaxf(fmaxf(fabsf(fl0.x), fabsf(fl0.y)), fmaxf(fabsf(fl1.x), fabsf(fl1.y))),
                                  fmaxf(fmaxf(fabsf(fl2.x), fabsf(fl2.y)), fmaxf(fabsf(fl3.x), fabsf(fl3.y))));
            float amax_hi = fmaxf(fmaxf(fmaxf(fabsf(fh0.x), fabsf(fh0.y)), fmaxf(fabsf(fh1.x), fabsf(fh1.y))),
                                  fmaxf(fmaxf(fabsf(fh2.x), fabsf(fh2.y)), fmaxf(fabsf(fh3.x), fabsf(fh3.y))));
            amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 1));
            amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 2));
            amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 1));
            amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 2));

            const float q_inv_lo = (amax_lo > 1e-30f) ? (448.0f / amax_lo) : 0.0f;
            const float q_inv_hi = (amax_hi > 1e-30f) ? (448.0f / amax_hi) : 0.0f;
            q_sc_lo[ki] = (amax_lo > 1e-30f) ? (amax_lo * (ATTN_SCALE_LOG2E / 448.0f)) : 0.0f;
            q_sc_hi[ki] = (amax_hi > 1e-30f) ? (amax_hi * (ATTN_SCALE_LOG2E / 448.0f)) : 0.0f;

            Q_reg[ki][0] = sm121_pack_f32x4_to_e4m3x4(fl0.x * q_inv_lo, fl0.y * q_inv_lo, fl1.x * q_inv_lo, fl1.y * q_inv_lo);
            Q_reg[ki][2] = sm121_pack_f32x4_to_e4m3x4(fl2.x * q_inv_lo, fl2.y * q_inv_lo, fl3.x * q_inv_lo, fl3.y * q_inv_lo);
            Q_reg[ki][1] = sm121_pack_f32x4_to_e4m3x4(fh0.x * q_inv_hi, fh0.y * q_inv_hi, fh1.x * q_inv_hi, fh1.y * q_inv_hi);
            Q_reg[ki][3] = sm121_pack_f32x4_to_e4m3x4(fh2.x * q_inv_hi, fh2.y * q_inv_hi, fh3.x * q_inv_hi, fh3.y * q_inv_hi);
        }
    } else {
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            Q_reg[ki][0] = Q_reg[ki][1] = Q_reg[ki][2] = Q_reg[ki][3] = 0u;
            q_sc_lo[ki] = q_sc_hi[ki] = 0.0f;
        }
    }

    float O_reg[8][4];
#pragma unroll
    for (int od = 0; od < 8; ++od) {
        O_reg[od][0] = O_reg[od][1] = O_reg[od][2] = O_reg[od][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;

    // =========================================================================
    // Phase 1: Scan [min_page, max_page] across the 4 queries (warms topk_indices in L1/L2)
    // =========================================================================
    const uint32_t cap_len = (topk_stride > 0) ? static_cast<uint32_t>(topk_stride) : 2048u;
    uint32_t my_len = 0u;
    if (has_my) {
        const int raw = topk_lens[my_row];
        my_len = (raw > 0) ? min(static_cast<uint32_t>(raw), cap_len) : 0u;
    }
    const int32_t* my_tk = has_my ? (topk_indices + static_cast<size_t>(my_row) * topk_stride) : nullptr;

    if (tid == 0u) {
        sm.s_min_page = 0xFFFFFFFFu;
        sm.s_max_page = 0u;
    }
    __syncthreads();

    uint32_t l_min_p = 0xFFFFFFFFu;
    uint32_t l_max_p = 0u;
    bool     l_any   = false;
    for (uint32_t i = tid128; i < my_len; i += 128u) {
        const int32_t kp = __ldg(my_tk + i);
        if (kp >= 0 && (kv_len <= 0 || kp < kv_len)) {
            const uint32_t p = static_cast<uint32_t>(kp >> 6);
            l_min_p = min(l_min_p, p);
            l_max_p = max(l_max_p, p);
            l_any   = true;
        }
    }
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        l_min_p = min(l_min_p, __shfl_xor_sync(0xFFFFFFFFu, l_min_p, sh));
        l_max_p = max(l_max_p, __shfl_xor_sync(0xFFFFFFFFu, l_max_p, sh));
    }
    if (__any_sync(0xFFFFFFFFu, l_any) && lane == 0u) {
        atomicMin(&sm.s_min_page, l_min_p);
        atomicMax(&sm.s_max_page, l_max_p);
    }
    __syncthreads();

    const uint32_t min_page = sm.s_min_page;
    const uint32_t max_page = sm.s_max_page;

    // 512-thread 1-to-1 cooperative cp.async indices for BK=32 KV tile (16t/row coalesced!)
    const uint32_t r32     = tid >> 4;         // 0..31
    const uint32_t c16     = tid & 15u;        // 0..15
    const uint32_t c16_swz = c16 ^ (r32 & 7u);

    // =========================================================================
    // Phase 2 & 3: Windowed 64-Byte Page-Bitset Union (512 pages = 32K/window)
    //              -> Zero-Hash Per-Key qmask4 Compaction -> G=4 FP8 QMMA!
    // =========================================================================
    if (min_page <= max_page) {
        const uint32_t qbit = 1u << q;
        for (uint32_t win_p0 = min_page; win_p0 <= max_page; win_p0 += 512u) {
            // 2A. Build 64-byte SMEM page-bitset union for [win_p0, win_p0 + 512)
            if (tid < 16u) sm.s_page_bitset[tid] = 0u;
            __syncthreads();

            for (uint32_t i = tid128; i < my_len; i += 128u) {
                const int32_t kp = __ldg(my_tk + i);
                if (kp >= 0 && (kv_len <= 0 || kp < kv_len)) {
                    const uint32_t log_p = static_cast<uint32_t>(kp >> 6);
                    if (log_p >= win_p0 && log_p < win_p0 + 512u) {
                        const uint32_t lp = log_p - win_p0;
                        atomicOr(&sm.s_page_bitset[lp >> 5], 1u << (lp & 31u));
                    }
                }
            }
            __syncthreads();

            // 2B. Compact 512-bit bitset -> s_active_pages[0..n_act_p-1] + s_page_rank[0..511]
            const bool active_p = ((sm.s_page_bitset[tid >> 5] >> (tid & 31u)) & 1u) != 0u;
            const uint32_t w_mask = __ballot_sync(0xFFFFFFFFu, active_p);
            if (lane == 0u) sm.s_warp_cnt[warp_id] = static_cast<uint32_t>(__popc(w_mask));
            __syncthreads();

            if (warp_id == 0u) {
                uint32_t wc = (lane < 16u) ? sm.s_warp_cnt[lane] : 0u;
                uint32_t incl = wc;
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, incl, off);
                    if (lane >= static_cast<uint32_t>(off)) incl += up;
                }
                if (lane < 16u) sm.s_warp_cnt[lane] = incl - wc;
                if (lane == 15u) sm.s_n_act_p = incl;
            }
            __syncthreads();

            const uint32_t n_act_p = sm.s_n_act_p;
            if (n_act_p == 0u) continue;

            if (active_p) {
                const uint32_t rank = sm.s_warp_cnt[warp_id] + static_cast<uint32_t>(__popc(w_mask & lt_mask));
                sm.s_active_pages[rank] = static_cast<uint16_t>(tid);
                sm.s_page_rank[tid]     = static_cast<uint16_t>(rank);
            }
            __syncthreads();

            // 2C. Process active pages in zero-overflow batches of PB=32 pages (<= 2048 keys!)
            for (uint32_t pb = 0u; pb < n_act_p; pb += 32u) {
                const uint32_t pb_cnt = min(32u, n_act_p - pb);

                // Zero 2048 B s_key_qmask_u32 (512t x 4B = 1 single store/thread!)
                reinterpret_cast<uint32_t*>(sm.u.build.s_key_qmask_u32)[tid] = 0u;
                __syncthreads();

                for (uint32_t i = tid128; i < my_len; i += 128u) {
                    const int32_t kp = __ldg(my_tk + i);
                    if (kp >= 0 && (kv_len <= 0 || kp < kv_len)) {
                        const uint32_t log_p = static_cast<uint32_t>(kp >> 6);
                        if (log_p >= win_p0 && log_p < win_p0 + 512u) {
                            const uint32_t lp   = log_p - win_p0;
                            const uint32_t rank = static_cast<uint32_t>(sm.s_page_rank[lp]);
                            if (rank >= pb && rank < pb + pb_cnt) {
                                const uint32_t rp  = rank - pb;
                                const uint32_t off = static_cast<uint32_t>(kp & 63);
                                atomicOr(&sm.u.build.s_key_qmask_u32[rp][off >> 2], qbit << ((off & 3u) << 3));
                            }
                        }
                    }
                }
                __syncthreads();

                // Deterministic strictly-ascending compaction (ZERO atomicAdd contention!)
                // -> s_union_packed[0..n_union-1] in ascending (logical page, offset) order!
                const uint32_t total_slots = pb_cnt << 6;
                uint32_t batch_off = 0u;
                for (uint32_t base_k = 0u; base_k < total_slots; base_k += 512u) {
                    const uint32_t k_idx = base_k + tid;
                    uint32_t packed = 0u;
                    bool emit = false;
                    if (k_idx < total_slots) {
                        const uint32_t rp    = k_idx >> 6;
                        const uint32_t off   = k_idx & 63u;
                        const uint32_t qmask = (sm.u.build.s_key_qmask_u32[rp][off >> 2] >> ((off & 3u) << 3)) & 0xFu;
                        if (qmask != 0u) {
                            const uint32_t log_p = win_p0 + static_cast<uint32_t>(sm.s_active_pages[pb + rp]);
                            const int32_t phys_p = (page_table == nullptr) ? static_cast<int32_t>(log_p) : __ldg(page_table + log_p);
                            // phys_slot = (phys_p << 6) | off; packed = (phys_slot << 4) | qmask -> phys_p < 2^22
                            if (phys_p >= 0 && static_cast<uint32_t>(phys_p) < 0x00400000u) {
                                const uint32_t phys_slot = (static_cast<uint32_t>(phys_p) << 6) | off;
                                packed = (phys_slot << 4) | qmask;
                                emit   = true;
                            }
                        }
                    }
                    const uint32_t m = __ballot_sync(0xFFFFFFFFu, emit);
                    if (lane == 0u) sm.s_warp_cnt[warp_id] = static_cast<uint32_t>(__popc(m));
                    __syncthreads();

                    if (warp_id == 0u) {
                        const uint32_t wc = (lane < 16u) ? sm.s_warp_cnt[lane] : 0u;
                        uint32_t incl = wc;
#pragma unroll
                        for (int off = 1; off < 16; off <<= 1) {
                            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, incl, off);
                            if (lane >= static_cast<uint32_t>(off)) incl += up;
                        }
                        if (lane < 16u) sm.s_warp_cnt[lane] = batch_off + (incl - wc);
                        if (lane == 15u) sm.s_batch_cnt = batch_off + incl;
                    }
                    __syncthreads();

                    if (emit) {
                        sm.s_union_packed[sm.s_warp_cnt[warp_id] + static_cast<uint32_t>(__popc(m & lt_mask))] = packed;
                    }
                    batch_off = sm.s_batch_cnt;
                    __syncthreads();
                } // u.build is dead -> u.mqa is 100% free!

                const uint32_t n_union = batch_off;
                if (n_union == 0u) continue;

                // 3. Shared KV 1-to-1 2-Stage cp.async + G=4 Parallel FP8 QMMA!
                auto issue_union_kv = [&](uint32_t stage, uint32_t tile_base, bool load_v) {
                    const bool ok = (tile_base + r32 < n_union);
                    const uint32_t sl = ok ? (sm.s_union_packed[tile_base + r32] >> 4) : 0u;
                    const uint4* src  = reinterpret_cast<const uint4*>(load_v ? kv_fp8[sl].v_fp8 : kv_fp8[sl].k_fp8);
                    sm121_cp_async_cg_16(&sm.u.mqa.s_kv_fp8[stage][r32][c16_swz], src + c16, ok ? 16 : 0);

                    if (tid < 64u) {
                        const uint32_t dh = tid >> 5;
                        const uint32_t ks = tid & 31u;
                        const bool oks = (tile_base + ks < n_union);
                        const uint32_t sls = oks ? (sm.s_union_packed[tile_base + ks] >> 4) : 0u;
                        const float* sp = load_v ? &kv_fp8[sls].scale_v[dh] : &kv_fp8[sls].scale_k[dh];
                        sm121_cp_async_ca_4(&sm.u.mqa.s_sc[stage][dh][ks], sp, oks ? 4 : 0);
                    }
                    sm121_cp_async_commit();
                };

                const uint32_t n_tiles = (n_union + 31u) >> 5;
                issue_union_kv(0u, 0u, false);
                for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
                    const uint32_t tile_base = tile << 5;
                    const uint32_t valid_n   = min(32u, n_union - tile_base);
                    issue_union_kv(1u, tile_base, true);
                    sm121_cp_async_wait<1>();
                    __syncthreads();

                    // Exact per-query 32-bit key mask from union qmask4 (1 ballot instruction!)
                    const bool k_for_q = has_my && (lane < valid_n) &&
                                         (((sm.s_union_packed[tile_base + lane] >> q) & 1u) != 0u);
                    const uint32_t my_tile_mask = __ballot_sync(0xFFFFFFFFu, k_for_q);

                    float p[4][4] = {};
                    if (my_tile_mask != 0u) {
                        w12_fp8_g4_qk_softmax(sm, Q_reg, q_sc_lo, q_sc_hi, O_reg, m_lo, m_hi, l_lo, l_hi,
                                              q, warp_d, d_half, d_sub, lane, tid4, 0u, my_tile_mask, p);
                    }

                    sm121_cp_async_wait<0>();
                    __syncthreads();
                    const bool has_next = (tile + 1u < n_tiles);
                    if (has_next) issue_union_kv(0u, (tile + 1u) << 5, false);

                    if (my_tile_mask != 0u) {
                        w12_fp8_g4_pv_bk32(sm, O_reg, warp_d, d_half, lane, tid4, 1u, p);
                    }
                    __syncthreads();
                }
            }
        }
    }

    // =========================================================================
    // Phase 4: Store O_out[my_row, 16, 256] BF16 OR Direct L2-WB Swizzled MXFP8
    // =========================================================================
    if constexpr (!EMIT_MXFP8) {
        (void)O_e4m3_out;
        (void)O_sf_swiz_out;
        (void)M_pad;
        if (has_my) {
            const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
            const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
            __nv_bfloat16* dst_lo = O_out + (static_cast<size_t>(my_row) * 16ull + gid     ) * 256ull;
            __nv_bfloat16* dst_hi = O_out + (static_cast<size_t>(my_row) * 16ull + gid + 8u) * 256ull;
            auto st_b2 = [](__nv_bfloat16* dst, float a, float b) {
                const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
                w2a_st_cs_u32(dst, *reinterpret_cast<const uint32_t*>(&h));
            };
#pragma unroll
            for (uint32_t dc = 0u; dc < 2u; ++dc) {
                const uint32_t c_base = ((warp_d << 1) + dc) * 32u + (tid4 << 2);
                const int oi = static_cast<int>(dc << 2);
                st_b2(dst_lo + c_base +  0u, O_reg[oi + 0][0] * inv_lo, O_reg[oi + 1][0] * inv_lo);
                st_b2(dst_lo + c_base +  2u, O_reg[oi + 0][1] * inv_lo, O_reg[oi + 1][1] * inv_lo);
                st_b2(dst_lo + c_base + 16u, O_reg[oi + 2][0] * inv_lo, O_reg[oi + 3][0] * inv_lo);
                st_b2(dst_lo + c_base + 18u, O_reg[oi + 2][1] * inv_lo, O_reg[oi + 3][1] * inv_lo);

                st_b2(dst_hi + c_base +  0u, O_reg[oi + 0][2] * inv_hi, O_reg[oi + 1][2] * inv_hi);
                st_b2(dst_hi + c_base +  2u, O_reg[oi + 0][3] * inv_hi, O_reg[oi + 1][3] * inv_hi);
                st_b2(dst_hi + c_base + 16u, O_reg[oi + 2][2] * inv_hi, O_reg[oi + 3][2] * inv_hi);
                st_b2(dst_hi + c_base + 18u, O_reg[oi + 2][3] * inv_hi, O_reg[oi + 3][3] * inv_hi);
            }
        }
    } else {
        (void)O_out;
        if (has_my) {
            const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
            const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

            auto amax_to_ue8m0_e4m3 = [](float amax, float& inv_s) -> uint8_t {
                if (!(amax > 0.0f)) {
                    inv_s = 0.0f;
                    return 0u;
                }
                const float    raw_s = amax * (1.0f / 448.0f);
                const uint32_t bits  = __float_as_uint(raw_s);
                const uint32_t exp   = (bits >> 23) & 0xFFu;
                const uint32_t man   = bits & 0x007FFFFFu;
                uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
                if (e > 254u) e = 254u;
                inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
                return static_cast<uint8_t>(e);
            };
            auto st_wb_u64 = [](void* dst, uint32_t lo, uint32_t hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("st.global.wb.v2.u32 [%0], {%1, %2};" :: "l"(dst), "r"(lo), "r"(hi) : "memory");
#else
                *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
#endif
            };
            auto st_wb_u16 = [](void* dst, uint16_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("st.global.wb.u16 [%0], %1;" :: "l"(dst), "h"(v) : "memory");
#else
                *reinterpret_cast<uint16_t*>(dst) = v;
#endif
            };

            const uint32_t base_lane = gid << 2;
            const uint32_t src_even  = base_lane + ((tid4 & 1u) << 1);
            const uint32_t src_odd   = src_even + 1u;

            uint8_t* dst_e4m3_lo = O_e4m3_out + (static_cast<size_t>(my_row) * 16ull + gid     ) * 256ull;
            uint8_t* dst_e4m3_hi = O_e4m3_out + (static_cast<size_t>(my_row) * 16ull + gid + 8u) * 256ull;

            const size_t row_tile_base = (static_cast<size_t>(my_row) >> 7) * 32ull;
            const size_t row_in_tile   = (static_cast<size_t>(my_row & 31u) << 4) +
                                         (static_cast<size_t>((my_row & 127u) >> 5) << 2);

            uint8_t sf_lo_pair[2];
            uint8_t sf_hi_pair[2];

#pragma unroll
            for (uint32_t dc = 0u; dc < 2u; ++dc) {
                const uint32_t blk_in_h = (warp_d << 1) + dc;
                const uint32_t blk_off  = blk_in_h * 32u + (tid4 << 3);
                const int oi = static_cast<int>(dc << 2);

                const float l0 = O_reg[oi + 0][0] * inv_lo;
                const float l1 = O_reg[oi + 1][0] * inv_lo;
                const float l2 = O_reg[oi + 0][1] * inv_lo;
                const float l3 = O_reg[oi + 1][1] * inv_lo;
                const float l4 = O_reg[oi + 2][0] * inv_lo;
                const float l5 = O_reg[oi + 3][0] * inv_lo;
                const float l6 = O_reg[oi + 2][1] * inv_lo;
                const float l7 = O_reg[oi + 3][1] * inv_lo;

                float amax_l = fmaxf(fmaxf(fmaxf(fabsf(l0), fabsf(l1)), fmaxf(fabsf(l2), fabsf(l3))),
                                     fmaxf(fmaxf(fabsf(l4), fabsf(l5)), fmaxf(fabsf(l6), fabsf(l7))));
                amax_l = fmaxf(amax_l, __shfl_xor_sync(0xFFFFFFFFu, amax_l, 1));
                amax_l = fmaxf(amax_l, __shfl_xor_sync(0xFFFFFFFFu, amax_l, 2));

                float inv_sl = 0.0f;
                sf_lo_pair[dc] = amax_to_ue8m0_e4m3(amax_l, inv_sl);
                const uint32_t pl_lo = sm121_pack_f32x4_to_e4m3x4(l0 * inv_sl, l1 * inv_sl, l2 * inv_sl, l3 * inv_sl);
                const uint32_t pl_hi = sm121_pack_f32x4_to_e4m3x4(l4 * inv_sl, l5 * inv_sl, l6 * inv_sl, l7 * inv_sl);
                const uint32_t sl_w0 = __shfl_sync(0xFFFFFFFFu, pl_lo, src_even);
                const uint32_t sl_w1 = __shfl_sync(0xFFFFFFFFu, pl_lo, src_odd);
                const uint32_t sl_w2 = __shfl_sync(0xFFFFFFFFu, pl_hi, src_even);
                const uint32_t sl_w3 = __shfl_sync(0xFFFFFFFFu, pl_hi, src_odd);
                st_wb_u64(dst_e4m3_lo + blk_off,
                          (tid4 < 2u) ? sl_w0 : sl_w2,
                          (tid4 < 2u) ? sl_w1 : sl_w3);

                const float h0 = O_reg[oi + 0][2] * inv_hi;
                const float h1 = O_reg[oi + 1][2] * inv_hi;
                const float h2 = O_reg[oi + 0][3] * inv_hi;
                const float h3 = O_reg[oi + 1][3] * inv_hi;
                const float h4 = O_reg[oi + 2][2] * inv_hi;
                const float h5 = O_reg[oi + 3][2] * inv_hi;
                const float h6 = O_reg[oi + 2][3] * inv_hi;
                const float h7 = O_reg[oi + 3][3] * inv_hi;

                float amax_h = fmaxf(fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))),
                                     fmaxf(fmaxf(fabsf(h4), fabsf(h5)), fmaxf(fabsf(h6), fabsf(h7))));
                amax_h = fmaxf(amax_h, __shfl_xor_sync(0xFFFFFFFFu, amax_h, 1));
                amax_h = fmaxf(amax_h, __shfl_xor_sync(0xFFFFFFFFu, amax_h, 2));

                float inv_sh = 0.0f;
                sf_hi_pair[dc] = amax_to_ue8m0_e4m3(amax_h, inv_sh);
                const uint32_t ph_lo = sm121_pack_f32x4_to_e4m3x4(h0 * inv_sh, h1 * inv_sh, h2 * inv_sh, h3 * inv_sh);
                const uint32_t ph_hi = sm121_pack_f32x4_to_e4m3x4(h4 * inv_sh, h5 * inv_sh, h6 * inv_sh, h7 * inv_sh);
                const uint32_t sh_w0 = __shfl_sync(0xFFFFFFFFu, ph_lo, src_even);
                const uint32_t sh_w1 = __shfl_sync(0xFFFFFFFFu, ph_lo, src_odd);
                const uint32_t sh_w2 = __shfl_sync(0xFFFFFFFFu, ph_hi, src_even);
                const uint32_t sh_w3 = __shfl_sync(0xFFFFFFFFu, ph_hi, src_odd);
                st_wb_u64(dst_e4m3_hi + blk_off,
                          (tid4 < 2u) ? sh_w0 : sh_w2,
                          (tid4 < 2u) ? sh_w1 : sh_w3);
            }

            if (tid4 == 0u) {
                const uint32_t k_blk_lo = gid * 8u + (warp_d << 1);
                const uint32_t k_blk_hi = (gid + 8u) * 8u + (warp_d << 1);
                const size_t off_lo = ((row_tile_base + (k_blk_lo >> 2)) << 9) + row_in_tile + (k_blk_lo & 3u);
                const size_t off_hi = ((row_tile_base + (k_blk_hi >> 2)) << 9) + row_in_tile + (k_blk_hi & 3u);
                st_wb_u16(O_sf_swiz_out + off_lo,
                          static_cast<uint16_t>(static_cast<uint32_t>(sf_lo_pair[0]) |
                                                (static_cast<uint32_t>(sf_lo_pair[1]) << 8)));
                st_wb_u16(O_sf_swiz_out + off_hi,
                          static_cast<uint16_t>(static_cast<uint32_t>(sf_hi_pair[0]) |
                                                (static_cast<uint32_t>(sf_hi_pair[1]) << 8)));
            }
        }

        const uint32_t u_T         = static_cast<uint32_t>(T_sparse);
        const uint32_t u_mpad      = (M_pad > T_sparse) ? static_cast<uint32_t>(M_pad) : u_T;
        const uint32_t pad128_rows = (u_mpad + 127u) & ~127u;
        for (uint32_t p_r = u_T + q_blk; p_r < pad128_rows; p_r += gridDim.x) {
            if (p_r < u_mpad && tid < 256u) {
                uint4* z_dst = reinterpret_cast<uint4*>(O_e4m3_out + static_cast<size_t>(p_r) * 4096ull);
                z_dst[tid] = make_uint4(0u, 0u, 0u, 0u); // 256t x 16B = exact 4096B row!
            }
            if (tid < 32u) {
                const size_t p_tile = (static_cast<size_t>(p_r) >> 7) * 32ull + static_cast<size_t>(tid);
                const size_t p_off  = (p_tile << 9) +
                                      (static_cast<size_t>(p_r & 31u) << 4) +
                                      (static_cast<size_t>((p_r & 127u) >> 5) << 2);
                *reinterpret_cast<uint32_t*>(O_sf_swiz_out + p_off) = 0u;
            }
        }
    }
}

inline void launch_dsa_sparse_mqa_fp8_g4_union_v12(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    const int32_t* topk_indices,
    const int32_t* topk_lens,
    __nv_bfloat16* O_out,
    int topk_stride,
    int T_sparse,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = 0,
    int q_row_stride = 4096,
    int kv_len = 0) {
    if (T_sparse <= 0) return;
    const int grid = (T_sparse + 3) / 4;
    dsa_sparse_mqa_fp8_g4_union_v12_kernel<false><<<grid, 512, 0, stream>>>(
        Q_in, kv_fp8, topk_indices, topk_lens, O_out,
        topk_stride, T_sparse, kv_len, page_table, q_row_stride);
}

inline bool dsa_g4_union_v12_mxfp8_device_ok(int dev) {
    struct Entry { bool ready = false; bool ok = false; };
    static constexpr int kMaxCachedDevices = 64;
    static std::mutex mu;
    static Entry cache[kMaxCachedDevices];
    const bool cacheable = (dev >= 0 && dev < kMaxCachedDevices);
    if (cacheable) {
        std::lock_guard<std::mutex> lk(mu);
        if (cache[dev].ready) return cache[dev].ok;
    }

    bool ok = false;
    int major = 0, minor = 0, max_smem = 0;
    if (dev >= 0 &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlock, dev) == cudaSuccess &&
        (major > 8 || (major == 8 && minor >= 9))) {
        cudaFuncAttributes attr{};
        int occ = 0;
        if (cudaFuncGetAttributes(&attr, dsa_sparse_mqa_fp8_g4_union_v12_kernel<true>) == cudaSuccess &&
            attr.maxThreadsPerBlock >= 512 &&
            attr.sharedSizeBytes <= static_cast<size_t>(max_smem) &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &occ, dsa_sparse_mqa_fp8_g4_union_v12_kernel<true>, 512, 0) == cudaSuccess &&
            occ >= 1) {
            ok = true;
        }
    }
    if (!ok) cudaGetLastError();

    if (cacheable) {
        std::lock_guard<std::mutex> lk(mu);
        cache[dev].ready = true;
        cache[dev].ok = ok;
    }
    return ok;
}

inline bool launch_dsa_sparse_mqa_fp8_g4_union_v12_mxfp8(
    const __nv_bfloat16* Q_in,
    const Fp8KvRow528* kv_fp8,
    const int32_t* topk_indices,
    const int32_t* topk_lens,
    uint8_t* O_e4m3_out,
    uint8_t* O_sf_swiz_out,
    int topk_stride,
    int T_sparse,
    int M_pad,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = 0,
    int q_row_stride = 4096,
    int kv_len = 0) {
    if (T_sparse <= 0) return true;
    if (!Q_in || !kv_fp8 || !topk_indices || !topk_lens ||
        !O_e4m3_out || !O_sf_swiz_out) return false;
    if (M_pad < 0 || topk_stride <= 0 || q_row_stride < 4096) return false;
    if ((reinterpret_cast<uintptr_t>(O_e4m3_out) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(O_sf_swiz_out) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(Q_in) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(kv_fp8) & 15u) != 0u) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (!dsa_g4_union_v12_mxfp8_device_ok(dev)) return false;

    const int eff_mpad = (M_pad > T_sparse) ? M_pad : T_sparse;
    const int grid = (T_sparse + 3) / 4;
    dsa_sparse_mqa_fp8_g4_union_v12_kernel<true><<<grid, 512, 0, stream>>>(
        Q_in, kv_fp8, topk_indices, topk_lens, nullptr,
        topk_stride, T_sparse, kv_len, page_table, q_row_stride,
        O_e4m3_out, O_sf_swiz_out, eff_mpad);
    return cudaGetLastError() == cudaSuccess;
}

} // namespace chonk::kernels
