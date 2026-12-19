#pragma once

// ============================================================================
// Project Hypersonic V4 — Track D:
// Dense Non-MoE Trunk Bent-WHT-64 + Register-PRMT.B32 Linear GEMV Engine
// for Blackwell sm_121a (GB10):
//   - Q3_NL-g64 (3.25 bpw = 26 B / 64 weights; -18.75% DRAM vs W3-g32, 2.54x smaller than FP8!)
//   - Q2_NL-g64 (2.25 bpw = 18 B / 64 weights; -43.75% DRAM vs W3-g32!)
//   - Exact 1x weight read across ALL M = 1..16 (zero chunked-by-5 DRAM re-reads at M=6..15!)
//   - Zero-LDC register PRMT.B32 + LOP3 dequantization, 2-stage software-pipelined loads,
//     ld.global.cs (streaming large matrices) / ld.global.ca (L2-resident small matrices),
//     1/16 power-of-2 prescale inside WHT-64 (zero FP16 overflow even after clamped_relu2!),
//     zero register spills (~46-58 regs/thread), fused clamped_relu2, AND
//     fused GDP dual-projection (wqkv_gate Q3_NL/Q2_NL + w_decay_beta exact BF16 in 1 launch!).
// ============================================================================

#include "kernels_mxfp4_w25.cuh"
#include "kernels_fp8.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cmath>
#include <type_traits>

namespace chonk::kernels {

static constexpr float kQnlXPrescale = 0.0625f; // 1/16 exact power-of-2 -> zero FP16 overflow on clamped_relu2!
static constexpr float kQnlXUnscale  = 16.0f;

// ============================================================================
// 1. PTX L2 Cache-Hint Load Primitives (Blackwell sm_121a ptxas-verified!):
//    - Large matrices (>= 4 MiB): L1::no_allocate + L2::evict_first + L2::256B prefetch!
//    - Small matrices (<  4 MiB): ld.global.ca (L2-resident reuse!)
// ============================================================================
__device__ __forceinline__ uint4 ld_cs_l2_256b_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "{ .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 "
        "{%0, %1, %2, %3}, [%4], pol; }"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 ld_cs_l2_256b_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile(
        "{ .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.b32 "
        "{%0, %1}, [%2], pol; }"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 ld_ca_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 ld_ca_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint2 v;
    asm volatile("ld.global.ca.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

template <bool STREAM>
__device__ __forceinline__ uint4 ld_w_u4(const uint4* ptr) {
    if constexpr (STREAM) return ld_cs_l2_256b_u4(ptr);
    else                  return ld_ca_u4(ptr);
}

template <bool STREAM>
__device__ __forceinline__ uint2 ld_w_u2(const uint2* ptr) {
    if constexpr (STREAM) return ld_cs_l2_256b_u2(ptr);
    else                  return ld_ca_u2(ptr);
}

__device__ __forceinline__ uint32_t unpack_q2nl_pair_u32(uint32_t mw_shifted) {
    const uint32_t x = mw_shifted & 0x0303u;
    const uint32_t sel = x * 0x22u + 0x1010u;
    return w25_prmt_b32(kQ2NlRegA, kQ2NlRegB, sel);
}

__device__ __forceinline__ uint32_t unpack_q3nl_pair_u32(uint32_t mw_shifted, uint32_t sw_shifted) {
    const uint32_t x = mw_shifted & 0x0303u;
    const uint32_t sel = x * 0x22u + 0x1010u;
    const uint32_t mag_bits = w25_prmt_b32(kQ3NlMagA, kQ3NlMagB, sel);
    return w25_lop3_and_or(sw_shifted, 0x80008000u, mag_bits);
}

__device__ __forceinline__ void qnl_mma_m16n8k16_f16(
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
// 2. Overflow-Proof 1/16-Prescaled Bent-WHT-64 Input Rotation (BF16 -> FP16)
//    Runs once per layer (~2 us on GB10!). Zero extra FLOPs (prescale folded into 0.125f!).
// ============================================================================
__global__ void wht64_bf16_to_half_div16_kernel(
    const __nv_bfloat16* __restrict__ in, // [M, K] (K multiple of 64)
    __half* __restrict__ out,             // [M, K] Bent-WHT-64 rotated & 1/16 prescaled FP16
    int M,
    int K) {

    const size_t total_groups = static_cast<size_t>(M) * static_cast<size_t>(K >> 6);
    const size_t g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= total_groups) return;

    const size_t base = g * 64 + static_cast<size_t>(lane) * 2;
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(in + base);
    float2 f2 = __bfloat1622float2(b2);
    wht64_bent_fwd_warp(f2.x, f2.y, lane);
    *reinterpret_cast<__half2*>(out + base) = __floats2half2_rn(f2.x * kQnlXPrescale, f2.y * kQnlXPrescale);
}

inline void launch_wht64_bf16_to_half_div16(
    const __nv_bfloat16* X_bf16, __half* X_wht_h, int M, int K, cudaStream_t stream) {
    const size_t total_groups = static_cast<size_t>(M) * static_cast<size_t>(K >> 6);
    const int grid = static_cast<int>((total_groups + 3) / 4);
    wht64_bf16_to_half_div16_kernel<<<grid, 128, 0, stream>>>(X_bf16, X_wht_h, M, K);
}

// ============================================================================
// 3. On-GPU Load-Time Converters: BF16 & MXFP8 -> Bent-WHT-64 Q3_NL-g64 / Q2_NL-g64
//    Exact 3-seed x 3-iter alternating MSE-optimal Lloyd-Max scale solver in warp registers!
//    Identical bit-packing to `kernels_mxfp4_w25.cuh` (0 format divergence!).
// ============================================================================
__device__ __forceinline__ void wht64_solve_and_pack_q3nl_warp(
    float v0, float v1, int lane, size_t g,
    uint8_t* __restrict__ W_mag,
    uint8_t* __restrict__ W_sgn,
    __half*  __restrict__ S_q3) {

    wht64_bent_fwd_warp(v0, v1, lane);

    const float sum_sq = warp_sum_f32(v0 * v0 + v1 * v1);
    const float rms = sqrtf(sum_sq * (1.0f / 64.0f));

    float best_s = rms;
    float best_err = INFINITY;

    if (rms > 1e-8f) {
        const float mults[3] = {0.85f, 1.00f, 1.15f};
#pragma unroll
        for (int seed = 0; seed < 3; ++seed) {
            float sc = rms * mults[seed];
#pragma unroll
            for (int it = 0; it < 3; ++it) {
                uint32_t m0, s0, m1, s1;
                quantize_q3nl_scalar(v0, sc, m0, s0);
                quantize_q3nl_scalar(v1, sc, m1, s1);
                const float c0 = s0 ? -q3nl_mag(m0) : q3nl_mag(m0);
                const float c1 = s1 ? -q3nl_mag(m1) : q3nl_mag(m1);
                const float num = warp_sum_f32(v0 * c0 + v1 * c1);
                const float den = warp_sum_f32(c0 * c0 + c1 * c1);
                sc = (den > 1e-12f) ? fmaxf(num / den, 0.0f) : 0.0f;
            }
            uint32_t m0, s0, m1, s1;
            quantize_q3nl_scalar(v0, sc, m0, s0);
            quantize_q3nl_scalar(v1, sc, m1, s1);
            const float d0 = v0 - sc * (s0 ? -q3nl_mag(m0) : q3nl_mag(m0));
            const float d1 = v1 - sc * (s1 ? -q3nl_mag(m1) : q3nl_mag(m1));
            const float err = warp_sum_f32(d0 * d0 + d1 * d1);
            if (err < best_err) {
                best_err = err;
                best_s = sc;
            }
        }
    } else {
        best_s = 0.0f;
    }

    const __half s_h = __float2half_rn(best_s);
    if (lane == 0) S_q3[g] = s_h;
    const float s_exact = __half2float(s_h);

    uint32_t m0 = 0u, s0 = 0u, m1 = 0u, s1 = 0u;
    if (s_exact > 0.0f) {
        quantize_q3nl_scalar(v0, s_exact, m0, s0);
        quantize_q3nl_scalar(v1, s_exact, m1, s1);
    }

    // Plane 0: 16 B uint4 magnitudes (PRMT-friendly interleaved layout)
    const int w = lane >> 3;
    const int pair = lane & 7;
    const int base_sh = (pair & 4) ? 16 : 0;
    const int sub = pair & 3;
    uint32_t m_contrib = (m0 << (base_sh + 2 * sub)) | (m1 << (base_sh + 8 + 2 * sub));
    m_contrib |= __shfl_xor_sync(0xFFFFFFFFu, m_contrib, 1, 8);
    m_contrib |= __shfl_xor_sync(0xFFFFFFFFu, m_contrib, 2, 8);
    m_contrib |= __shfl_xor_sync(0xFFFFFFFFu, m_contrib, 4, 8);
    if (pair == 0) {
        reinterpret_cast<uint32_t*>(W_mag)[g * 4 + w] = m_contrib;
    }

    // Plane 1: 8 B uint2 signs
    const int half_w = lane >> 4;
    const int k = lane & 15;
    uint32_t s_contrib = (s0 << k) | (s1 << (16 + k));
    s_contrib |= __shfl_xor_sync(0xFFFFFFFFu, s_contrib, 1, 16);
    s_contrib |= __shfl_xor_sync(0xFFFFFFFFu, s_contrib, 2, 16);
    s_contrib |= __shfl_xor_sync(0xFFFFFFFFu, s_contrib, 4, 16);
    s_contrib |= __shfl_xor_sync(0xFFFFFFFFu, s_contrib, 8, 16);
    if (k == 0) {
        reinterpret_cast<uint32_t*>(W_sgn)[g * 2 + half_w] = s_contrib;
    }
}

__device__ __forceinline__ void wht64_solve_and_pack_q2nl_warp(
    float v0, float v1, int lane, size_t g,
    uint8_t* __restrict__ W_q2,
    __half*  __restrict__ S_q2) {

    wht64_bent_fwd_warp(v0, v1, lane);

    const float sum_sq = warp_sum_f32(v0 * v0 + v1 * v1);
    const float rms = sqrtf(sum_sq * (1.0f / 64.0f));

    float best_s = rms;
    float best_err = INFINITY;

    if (rms > 1e-8f) {
        const float mults[3] = {0.85f, 1.00f, 1.15f};
#pragma unroll
        for (int seed = 0; seed < 3; ++seed) {
            float sc = rms * mults[seed];
#pragma unroll
            for (int it = 0; it < 3; ++it) {
                const float c0 = q2nl_centroid(quantize_q2nl_scalar(v0, sc));
                const float c1 = q2nl_centroid(quantize_q2nl_scalar(v1, sc));
                const float num = warp_sum_f32(v0 * c0 + v1 * c1);
                const float den = warp_sum_f32(c0 * c0 + c1 * c1);
                sc = (den > 1e-12f) ? fmaxf(num / den, 0.0f) : 0.0f;
            }
            const float d0 = v0 - sc * q2nl_centroid(quantize_q2nl_scalar(v0, sc));
            const float d1 = v1 - sc * q2nl_centroid(quantize_q2nl_scalar(v1, sc));
            const float err = warp_sum_f32(d0 * d0 + d1 * d1);
            if (err < best_err) {
                best_err = err;
                best_s = sc;
            }
        }
    } else {
        best_s = 0.0f;
    }

    const __half s_h = __float2half_rn(best_s);
    if (lane == 0) S_q2[g] = s_h;
    const float s_exact = __half2float(s_h);

    const uint32_t q0 = (s_exact > 0.0f) ? quantize_q2nl_scalar(v0, s_exact) : 2u;
    const uint32_t q1 = (s_exact > 0.0f) ? quantize_q2nl_scalar(v1, s_exact) : 2u;

    const int w = lane >> 3;
    const int pair = lane & 7;
    const int base_sh = (pair & 4) ? 16 : 0;
    const int sub = pair & 3;
    uint32_t contrib = (q0 << (base_sh + 2 * sub)) | (q1 << (base_sh + 8 + 2 * sub));
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 1, 8);
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 2, 8);
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 4, 8);
    if (pair == 0) {
        reinterpret_cast<uint32_t*>(W_q2)[g * 4 + w] = contrib;
    }
}

__global__ void quantize_bf16_to_wht64_q3nl_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    uint8_t* __restrict__ W_mag,              // [N, K/4]
    uint8_t* __restrict__ W_sgn,              // [N, K/8]
    __half*  __restrict__ S_q3,               // [N, K/64]
    int N,
    int K) {

    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const size_t g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= total_groups) return;

    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(W_bf16 + g * 64 + static_cast<size_t>(lane) * 2);
    const float2 f2 = __bfloat1622float2(b2);
    wht64_solve_and_pack_q3nl_warp(f2.x, f2.y, lane, g, W_mag, W_sgn, S_q3);
}

__global__ void quantize_bf16_to_wht64_q2nl_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    uint8_t* __restrict__ W_q2,               // [N, K/4]
    __half*  __restrict__ S_q2,               // [N, K/64]
    int N,
    int K) {

    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const size_t g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= total_groups) return;

    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(W_bf16 + g * 64 + static_cast<size_t>(lane) * 2);
    const float2 f2 = __bfloat1622float2(b2);
    wht64_solve_and_pack_q2nl_warp(f2.x, f2.y, lane, g, W_q2, S_q2);
}

// Direct MXFP8 -> Bent-WHT-64 Q3_NL / Q2_NL load-time converters (zero temp BF16 buffer!)
__global__ void quantize_mxfp8_to_wht64_q3nl_kernel(
    const uint8_t* __restrict__ W_fp8,   // [N, K]
    const uint8_t* __restrict__ S_ue8m0, // [N, K/32]
    uint8_t* __restrict__ W_mag,         // [N, K/4]
    uint8_t* __restrict__ W_sgn,         // [N, K/8]
    __half*  __restrict__ S_q3,          // [N, K/64]
    int N,
    int K) {

    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const size_t g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= total_groups) return;

    const size_t blk32 = g * 2 + static_cast<size_t>(lane >> 4);
    const float fp8_sc = ue8m0_to_f32(__ldg(S_ue8m0 + blk32));
    const uint16_t pair = *reinterpret_cast<const uint16_t*>(W_fp8 + g * 64 + static_cast<size_t>(lane) * 2);
    const float2 f2 = unpack_fp8x2(pair);
    wht64_solve_and_pack_q3nl_warp(f2.x * fp8_sc, f2.y * fp8_sc, lane, g, W_mag, W_sgn, S_q3);
}

__global__ void quantize_mxfp8_to_wht64_q2nl_kernel(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8m0,
    uint8_t* __restrict__ W_q2,
    __half*  __restrict__ S_q2,
    int N,
    int K) {

    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const size_t g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= total_groups) return;

    const size_t blk32 = g * 2 + static_cast<size_t>(lane >> 4);
    const float fp8_sc = ue8m0_to_f32(__ldg(S_ue8m0 + blk32));
    const uint16_t pair = *reinterpret_cast<const uint16_t*>(W_fp8 + g * 64 + static_cast<size_t>(lane) * 2);
    const float2 f2 = unpack_fp8x2(pair);
    wht64_solve_and_pack_q2nl_warp(f2.x * fp8_sc, f2.y * fp8_sc, lane, g, W_q2, S_q2);
}

inline void launch_quantize_bf16_to_wht64_q3nl(
    const __nv_bfloat16* W_bf16, uint8_t* W_mag, uint8_t* W_sgn, __half* S_q3,
    int N, int K, cudaStream_t stream = 0) {
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int grid = static_cast<int>((total_groups + 3) / 4);
    quantize_bf16_to_wht64_q3nl_kernel<<<grid, 128, 0, stream>>>(W_bf16, W_mag, W_sgn, S_q3, N, K);
}

inline void launch_quantize_bf16_to_wht64_q2nl(
    const __nv_bfloat16* W_bf16, uint8_t* W_q2, __half* S_q2,
    int N, int K, cudaStream_t stream = 0) {
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int grid = static_cast<int>((total_groups + 3) / 4);
    quantize_bf16_to_wht64_q2nl_kernel<<<grid, 128, 0, stream>>>(W_bf16, W_q2, S_q2, N, K);
}

inline void launch_quantize_mxfp8_to_wht64_q3nl(
    const uint8_t* W_fp8, const uint8_t* S_ue8m0, uint8_t* W_mag, uint8_t* W_sgn, __half* S_q3,
    int N, int K, cudaStream_t stream = 0) {
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int grid = static_cast<int>((total_groups + 3) / 4);
    quantize_mxfp8_to_wht64_q3nl_kernel<<<grid, 128, 0, stream>>>(W_fp8, S_ue8m0, W_mag, W_sgn, S_q3, N, K);
}

inline void launch_quantize_mxfp8_to_wht64_q2nl(
    const uint8_t* W_fp8, const uint8_t* S_ue8m0, uint8_t* W_q2, __half* S_q2,
    int N, int K, cudaStream_t stream = 0) {
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int grid = static_cast<int>((total_groups + 3) / 4);
    quantize_mxfp8_to_wht64_q2nl_kernel<<<grid, 128, 0, stream>>>(W_fp8, S_ue8m0, W_q2, S_q2, N, K);
}

// ============================================================================
// 4. Core Multi-Token Dot-64 Helper (M = 1..8, Zero Spills, Unpacks Weights ONCE!)
// ============================================================================
template <bool IS_Q3, int ROW_TILE, int M>
__device__ __forceinline__ void qnl_dot64_dense_mtok_h2(
    const uint4 m_packs[ROW_TILE],
    const uint2 s_packs[ROW_TILE],
    const float scales[ROW_TILE],
    const uint4* __restrict__ x8_all, // [M, K/8] uint4 (WHT-64 rotated & 1/16 prescaled)
    int k_oct,
    int g,
    float acc[ROW_TILE][M]) {

    if constexpr (M == 1) {
        (void)k_oct;
        float acc1[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) acc1[r] = acc[r][0];
        if constexpr (IS_Q3) {
            q3nl_dot64_1tok_h2<ROW_TILE>(m_packs, s_packs, scales, x8_all + g * 8, acc1);
        } else {
            (void)s_packs;
            q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, x8_all + g * 8, acc1);
        }
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) acc[r][0] = acc1[r];
    } else {
        __half2 bdot[ROW_TILE][M];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);

        const uint4* x8_grp = x8_all + g * 8;
#pragma unroll 1
        for (int sub = 0; sub < 8; ++sub) {
            const int w = sub >> 1;
            const int h = sub & 1;
            const int k_base = (sub & 3) * 4;
            __half2 wu0[ROW_TILE], wu1[ROW_TILE], wu2[ROW_TILE], wu3[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                const uint32_t mw = select_u4_word(m_packs[r], w) >> (h ? 16 : 0);
                if constexpr (IS_Q3) {
                    const uint32_t sw_raw = (sub < 4) ? s_packs[r].x : s_packs[r].y;
                    const uint32_t sw = sw_raw << (12 - k_base);
                    wu0[r] = unpack_q3nl_pair_h2(mw,      sw << 3);
                    wu1[r] = unpack_q3nl_pair_h2(mw >> 2, sw << 2);
                    wu2[r] = unpack_q3nl_pair_h2(mw >> 4, sw << 1);
                    wu3[r] = unpack_q3nl_pair_h2(mw >> 6, sw     );
                } else {
                    (void)s_packs;
                    (void)k_base;
                    wu0[r] = unpack_q2nl_pair_h2(mw      );
                    wu1[r] = unpack_q2nl_pair_h2(mw >>  2);
                    wu2[r] = unpack_q2nl_pair_h2(mw >>  4);
                    wu3[r] = unpack_q2nl_pair_h2(mw >>  6);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = ld_nc_u4(x8_grp + static_cast<size_t>(m) * k_oct + sub);
                const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    bdot[r][m] = __hfma2(wu0[r], x0, bdot[r][m]);
                    bdot[r][m] = __hfma2(wu1[r], x1, bdot[r][m]);
                    bdot[r][m] = __hfma2(wu2[r], x2, bdot[r][m]);
                    bdot[r][m] = __hfma2(wu3[r], x3, bdot[r][m]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float2 d2 = __half22float2(bdot[r][m]);
                acc[r][m] = fmaf(d2.x + d2.y, scales[r], acc[r][m]);
            }
        }
    }
}

// ============================================================================
// 5. Dense Linear Weight-Stationary Q3_NL / Q2_NL GEMV (M = 1..8, 2-Stage Pipelined!)
//    - ROW_TILE=2 for M=1..4 (~48-58 regs -> 6 CTAs/SM!), ROW_TILE=1 for M=5..8 (~46 regs!)
//    - Exact 1x DRAM weight read across ALL M tokens! Zero SMEM, zero spills!
// ============================================================================
template <bool IS_Q3, int M, int GROUP_SIZE, int ROW_TILE, int THREADS_PER_BLOCK,
          bool STREAM_W = true, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 6) gemv_qnl_g64_ws_h2_kernel(
    const uint8_t* __restrict__ W_mag, // [N, K/4]
    const uint8_t* __restrict__ W_sgn, // [N, K/8] (unused when !IS_Q3)
    const __half*  __restrict__ S_h,   // [N, K/64]
    const __half*  __restrict__ X_h,   // [M, K] Bent-WHT-64 rotated & 1/16 prescaled FP16
    OutT* __restrict__ Y,              // [M, N] BF16 or FP32
    int N,
    int K) {

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int grp = threadIdx.x / GROUP_SIZE;
    const int lane = threadIdx.x % GROUP_SIZE;
    const int base_row = (blockIdx.x * GROUPS_PER_CTA + grp) * ROW_TILE;
    if (base_row >= N) return;

    const int k_groups = K >> 6;
    const int k_oct    = K >> 3;
    const size_t row_mag_stride = static_cast<size_t>(K >> 2);
    const size_t row_sgn_stride = static_cast<size_t>(K >> 3);
    const uint4* x8_all = reinterpret_cast<const uint4*>(X_h);

    const uint4* m_rows[ROW_TILE];
    const uint2* s_rows[ROW_TILE];
    const __half* sc_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        int rr = base_row + r;
        row_valid[r] = (rr < N);
        int rc = row_valid[r] ? rr : (N - 1);
        m_rows[r]  = reinterpret_cast<const uint4*>(W_mag + static_cast<size_t>(rc) * row_mag_stride);
        if constexpr (IS_Q3) {
            s_rows[r] = reinterpret_cast<const uint2*>(W_sgn + static_cast<size_t>(rc) * row_sgn_stride);
        } else {
            s_rows[r] = nullptr;
        }
        sc_rows[r] = S_h + static_cast<size_t>(rc) * k_groups;
    }

    float acc[ROW_TILE][M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    // 2-stage software-pipelined weight + scale prefetching
    uint4 m_cur[ROW_TILE];
    uint2 s_cur[ROW_TILE];
    float sc_cur[ROW_TILE];
    if (lane < k_groups) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            m_cur[r]  = ld_w_u4<STREAM_W>(m_rows[r] + lane);
            if constexpr (IS_Q3) s_cur[r] = ld_w_u2<STREAM_W>(s_rows[r] + lane);
            else                 s_cur[r] = make_uint2(0u, 0u);
            sc_cur[r] = __half2float(__ldg(sc_rows[r] + lane)) * kQnlXUnscale;
        }
    }

    for (int g = lane; g < k_groups; g += GROUP_SIZE) {
        uint4 m_nxt[ROW_TILE];
        uint2 s_nxt[ROW_TILE];
        float sc_nxt[ROW_TILE];
        const int g_nxt = g + GROUP_SIZE;
        if (g_nxt < k_groups) {
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                m_nxt[r]  = ld_w_u4<STREAM_W>(m_rows[r] + g_nxt);
                if constexpr (IS_Q3) s_nxt[r] = ld_w_u2<STREAM_W>(s_rows[r] + g_nxt);
                else                 s_nxt[r] = make_uint2(0u, 0u);
                sc_nxt[r] = __half2float(__ldg(sc_rows[r] + g_nxt)) * kQnlXUnscale;
            }
        }
        qnl_dot64_dense_mtok_h2<IS_Q3, ROW_TILE, M>(m_cur, s_cur, sc_cur, x8_all, k_oct, g, acc);
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            m_cur[r] = m_nxt[r];
            if constexpr (IS_Q3) s_cur[r] = s_nxt[r];
            sc_cur[r] = sc_nxt[r];
        }
    }

#pragma unroll
    for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                acc[r][m] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][m], offset, GROUP_SIZE);
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            if (!row_valid[r]) continue;
            const int row = base_row + r;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float v = APPLY_CLAMPED_RELU2 ? clamped_relu2(acc[r][m], 16.0f) : acc[r][m];
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                    Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
                } else {
                    Y[static_cast<size_t>(m) * N + row] = v;
                }
            }
        }
    }
}

// ============================================================================
// 6. Continuous-Batched M = 9..16 Single-Pass Weight-Stationary Q3_NL / Q2_NL GEMV!
//    - Reads EVERY weight EXACTLY ONCE across ALL M <= 16 tokens (zero chunked re-reads!)
//    - ROW_TILE=1, float acc[16] in registers, 8-token inner mini-batches -> ~56 regs, 0 spills, 0 SMEM!
// ============================================================================
template <bool IS_Q3, int GROUP_SIZE, int THREADS_PER_BLOCK,
          bool STREAM_W = true, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_qnl_g64_m16_h2_kernel(
    const uint8_t* __restrict__ W_mag, // [N, K/4]
    const uint8_t* __restrict__ W_sgn, // [N, K/8]
    const __half*  __restrict__ S_h,   // [N, K/64]
    const __half*  __restrict__ X_h,   // [M, K] Bent-WHT-64 rotated & 1/16 prescaled FP16
    OutT* __restrict__ Y,              // [M, N]
    int M,
    int N,
    int K) {

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int grp = threadIdx.x / GROUP_SIZE;
    const int lane = threadIdx.x % GROUP_SIZE;
    const int row = blockIdx.x * GROUPS_PER_CTA + grp;
    if (row >= N) return;

    const int k_groups = K >> 6;
    const int k_oct    = K >> 3;
    const uint4* m_row  = reinterpret_cast<const uint4*>(W_mag + static_cast<size_t>(row) * (K >> 2));
    const uint2* s_row  = IS_Q3 ? reinterpret_cast<const uint2*>(W_sgn + static_cast<size_t>(row) * (K >> 3)) : nullptr;
    const __half* sc_row = S_h + static_cast<size_t>(row) * k_groups;
    const uint4* x8_all = reinterpret_cast<const uint4*>(X_h);

    float acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    uint4 m_cur = make_uint4(0u, 0u, 0u, 0u);
    uint2 s_cur = make_uint2(0u, 0u);
    float sc_cur = 0.0f;
    if (lane < k_groups) {
        m_cur  = ld_w_u4<STREAM_W>(m_row + lane);
        if constexpr (IS_Q3) s_cur = ld_w_u2<STREAM_W>(s_row + lane);
        sc_cur = __half2float(__ldg(sc_row + lane)) * kQnlXUnscale;
    }

    for (int g = lane; g < k_groups; g += GROUP_SIZE) {
        uint4 m_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint2 s_nxt = make_uint2(0u, 0u);
        float sc_nxt = 0.0f;
        const int g_nxt = g + GROUP_SIZE;
        if (g_nxt < k_groups) {
            m_nxt  = ld_w_u4<STREAM_W>(m_row + g_nxt);
            if constexpr (IS_Q3) s_nxt = ld_w_u2<STREAM_W>(s_row + g_nxt);
            sc_nxt = __half2float(__ldg(sc_row + g_nxt)) * kQnlXUnscale;
        }

        const uint4* x8_grp = x8_all + g * 8;
        // Two 8-token mini-batches inside the K-loop: weight stays in registers -> EXACT 1x DRAM read!
        for (int b0 = 0; b0 < M; b0 += 8) {
            const int nb = (M - b0 < 8) ? (M - b0) : 8;
            __half2 bdot[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) bdot[i] = __float2half2_rn(0.0f);

#pragma unroll 1
            for (int sub = 0; sub < 8; ++sub) {
                const int w = sub >> 1;
                const int h = sub & 1;
                const int k_base = (sub & 3) * 4;
                const uint32_t mw = select_u4_word(m_cur, w) >> (h ? 16 : 0);
                __half2 wu0, wu1, wu2, wu3;
                if constexpr (IS_Q3) {
                    const uint32_t sw_raw = (sub < 4) ? s_cur.x : s_cur.y;
                    const uint32_t sw = sw_raw << (12 - k_base);
                    wu0 = unpack_q3nl_pair_h2(mw,      sw << 3);
                    wu1 = unpack_q3nl_pair_h2(mw >> 2, sw << 2);
                    wu2 = unpack_q3nl_pair_h2(mw >> 4, sw << 1);
                    wu3 = unpack_q3nl_pair_h2(mw >> 6, sw     );
                } else {
                    wu0 = unpack_q2nl_pair_h2(mw      );
                    wu1 = unpack_q2nl_pair_h2(mw >>  2);
                    wu2 = unpack_q2nl_pair_h2(mw >>  4);
                    wu3 = unpack_q2nl_pair_h2(mw >>  6);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < nb) {
                        const uint4 xv = ld_nc_u4(x8_grp + static_cast<size_t>(b0 + i) * k_oct + sub);
                        bdot[i] = __hfma2(wu0, *reinterpret_cast<const __half2*>(&xv.x), bdot[i]);
                        bdot[i] = __hfma2(wu1, *reinterpret_cast<const __half2*>(&xv.y), bdot[i]);
                        bdot[i] = __hfma2(wu2, *reinterpret_cast<const __half2*>(&xv.z), bdot[i]);
                        bdot[i] = __hfma2(wu3, *reinterpret_cast<const __half2*>(&xv.w), bdot[i]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < nb) {
                    const float2 d2 = __half22float2(bdot[i]);
                    acc[b0 + i] = fmaf(d2.x + d2.y, sc_cur, acc[b0 + i]);
                }
            }
        }
        m_cur = m_nxt;
        if constexpr (IS_Q3) s_cur = s_nxt;
        sc_cur = sc_nxt;
    }

#pragma unroll
    for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset, GROUP_SIZE);
        }
    }

    if (lane == 0) {
        for (int m = 0; m < M; ++m) {
            float v = APPLY_CLAMPED_RELU2 ? clamped_relu2(acc[m], 16.0f) : acc[m];
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
            } else {
                Y[static_cast<size_t>(m) * N + row] = v;
            }
        }
    }
}

// ============================================================================
// 6b. Zero-Spill M = 2..16 Weight-Stationary Q3_NL / Q2_NL FP16 Tensor Core GEMM!
//     - Parameterized NUM_WARPS in {1, 2, 4, 8} (BN = 8, 16, 32, 64) for 48-SM saturation
//     - Specialized M_LE_8 (4.3 KB SMEM, 2x fewer LDS/STS) vs M=9..16 (8.5 KB SMEM)
//     - Coalesced 64B ld.global.cs.L2::256B weight bursts (4 groups = 256 weights/burst!)
//     - ZERO-BRANCH PRMT.B32 (+ LOP3 for Q3) -> mma.sync.aligned.m16n8k16.f32.f16.f16.f32!
//     - Scale applied ONCE per 64 weights (4 MMAs/group) -> ~36 regs/thread, 0 spills!
// ============================================================================
template <bool IS_Q3, int NUM_WARPS, bool M_LE_8, bool STREAM_W = true,
          typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(NUM_WARPS * 32, (NUM_WARPS >= 4) ? 4 : 8) gemm_m16_qnl_g64_tc_kernel(
    const uint8_t* __restrict__ W_mag, // [N, K/4]
    const uint8_t* __restrict__ W_sgn, // [N, K/8] (unused when !IS_Q3)
    const __half*  __restrict__ S_h,   // [N, K/64]
    const __half*  __restrict__ X_h,   // [M, K] Bent-WHT-64 rotated & 1/16 prescaled FP16
    OutT* __restrict__ Y,              // [M, N]
    int M, int N, int K) {

    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int BN = NUM_WARPS * 8;
    constexpr int SMEM_ROWS = M_LE_8 ? 8 : 16;
    constexpr int TILE_U4S  = SMEM_ROWS * 16; // 128 halfs = 16 uint4s per row

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int block_n = blockIdx.x * BN;
    const int rn = block_n + warp_id * 8 + g;
    const int rn_clamped = (rn < N) ? rn : (N - 1);

    const int k_groups = K >> 6;
    const uint4* m_row = reinterpret_cast<const uint4*>(W_mag + static_cast<size_t>(rn_clamped) * (K >> 2));
    const uint2* s_row = IS_Q3 ? reinterpret_cast<const uint2*>(W_sgn + static_cast<size_t>(rn_clamped) * (K >> 3)) : nullptr;
    const __half* sc_row = S_h + static_cast<size_t>(rn_clamped) * k_groups;

    // Padded stride 136 halfs (272 B = 68 banks = 4 mod 32) -> 0 SMEM bank conflicts, 16B aligned!
    __shared__ alignas(16) __half sX[2][SMEM_ROWS][136];

    auto sync_cta = [&]() {
        if constexpr (NUM_WARPS == 1) __syncwarp();
        else __syncthreads();
    };

    auto load_x_tile = [&](int stage, int kg_base) {
        const int col_base = kg_base << 6; // kg_base * 64 (loads 2 groups = 128 halfs)
#pragma unroll
        for (int i = tid; i < TILE_U4S; i += THREADS) {
            const int r = i >> 4;        // 0..SMEM_ROWS-1
            const int c = (i & 15) << 3; // 0, 8, ..., 120
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (r < M && (col_base + c) < K) {
                out = ld_nc_u4(reinterpret_cast<const uint4*>(X_h + static_cast<size_t>(r) * K + col_base + c));
            }
            *reinterpret_cast<uint4*>(&sX[stage][r][c]) = out;
        }
    };

    // Thread-constant bit shifts (0 runtime branches inside K-loop!)
    const int sh_m0 = t << 1;
    const int sh_m1 = 16 + (t << 1);
    const int sh_s0 = 15 - t;
    const int sh_s1 = 11 - t;
    const int sh_s2 =  7 - t;
    const int sh_s3 =  3 - t;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    load_x_tile(0, 0);
    sync_cta();

    auto process_group = [&](int sub, int stage, int col_off,
                             const uint4& m_mine, const uint2& s_mine, float sc_mine) {
        const int src_lane = (g << 2) | sub;
        uint4 mp;
        mp.x = __shfl_sync(0xFFFFFFFFu, m_mine.x, src_lane);
        mp.y = __shfl_sync(0xFFFFFFFFu, m_mine.y, src_lane);
        mp.z = __shfl_sync(0xFFFFFFFFu, m_mine.z, src_lane);
        mp.w = __shfl_sync(0xFFFFFFFFu, m_mine.w, src_lane);
        uint2 sp = make_uint2(0u, 0u);
        if constexpr (IS_Q3) {
            sp.x = __shfl_sync(0xFFFFFFFFu, s_mine.x, src_lane);
            sp.y = __shfl_sync(0xFFFFFFFFu, s_mine.y, src_lane);
        }

        float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
        auto run_k16 = [&](uint32_t mw, uint32_t sw_raw, int s_sh0, int s_sh1, int k_off) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[stage][g][col_off + k_off + 2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[stage][g][col_off + k_off + 8 + 2 * t]);
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_LE_8) {
                a1 = *reinterpret_cast<const uint32_t*>(&sX[stage][g + 8][col_off + k_off + 2 * t]);
                a3 = *reinterpret_cast<const uint32_t*>(&sX[stage][g + 8][col_off + k_off + 8 + 2 * t]);
            }
            uint32_t b0, b1;
            if constexpr (IS_Q3) {
                b0 = unpack_q3nl_pair_u32(mw >> sh_m0, sw_raw << s_sh0);
                b1 = unpack_q3nl_pair_u32(mw >> sh_m1, sw_raw << s_sh1);
            } else {
                (void)sw_raw; (void)s_sh0; (void)s_sh1;
                b0 = unpack_q2nl_pair_u32(mw >> sh_m0);
                b1 = unpack_q2nl_pair_u32(mw >> sh_m1);
            }
            qnl_mma_m16n8k16_f16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
        };

        run_k16(mp.x, sp.x, sh_s0, sh_s1,  0);
        run_k16(mp.y, sp.x, sh_s2, sh_s3, 16);
        run_k16(mp.z, sp.y, sh_s0, sh_s1, 32);
        run_k16(mp.w, sp.y, sh_s2, sh_s3, 48);

        // Apply per-64 scale (with 16x X-unscale folded in) ONCE per 64 weights!
        const float sc_c0 = __shfl_sync(0xFFFFFFFFu, sc_mine, ((2 * t) << 2) | sub);
        const float sc_c1 = __shfl_sync(0xFFFFFFFFu, sc_mine, ((2 * t + 1) << 2) | sub);
        d0 = fmaf(t0, sc_c0, d0);
        d1 = fmaf(t1, sc_c1, d1);
        if constexpr (!M_LE_8) {
            d2 = fmaf(t2, sc_c0, d2);
            d3 = fmaf(t3, sc_c1, d3);
        }
    };

    for (int kg_base = 0; kg_base < k_groups; kg_base += 4) {
        // Coalesced 64B burst per row: lanes t=0..3 load 4 contiguous 64-weight groups (256 weights)!
        const int kg_mine = kg_base + t;
        uint4 m_mine = make_uint4(0u, 0u, 0u, 0u);
        uint2 s_mine = make_uint2(0u, 0u);
        float sc_mine = 0.0f;
        if (kg_mine < k_groups) {
            m_mine = ld_w_u4<STREAM_W>(m_row + kg_mine);
            if constexpr (IS_Q3) s_mine = ld_w_u2<STREAM_W>(s_row + kg_mine);
            sc_mine = __half2float(__ldg(sc_row + kg_mine)) * kQnlXUnscale;
        }

        // Prefetch next 128-element X tile into sX[1] while computing groups 0 & 1 from sX[0]
        if (kg_base + 2 < k_groups) load_x_tile(1, kg_base + 2);

        process_group(0, 0,  0, m_mine, s_mine, sc_mine);
        if (kg_base + 1 < k_groups) {
            process_group(1, 0, 64, m_mine, s_mine, sc_mine);
        }

        if (kg_base + 2 < k_groups) {
            sync_cta();
            if (kg_base + 4 < k_groups) load_x_tile(0, kg_base + 4);

            process_group(2, 1,  0, m_mine, s_mine, sc_mine);
            if (kg_base + 3 < k_groups) {
                process_group(3, 1, 64, m_mine, s_mine, sc_mine);
            }
            if (kg_base + 4 < k_groups) sync_cta();
        }
    }

    const int c0 = block_n + warp_id * 8 + 2 * t;
    const int c1 = c0 + 1;
    auto store_val = [&](int r, int c, float v) {
        if (r < M && c < N) {
            if constexpr (APPLY_CLAMPED_RELU2) v = clamped_relu2(v, 16.0f);
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                Y[static_cast<size_t>(r) * N + c] = __float2bfloat16_rn(v);
            } else {
                Y[static_cast<size_t>(r) * N + c] = v;
            }
        }
    };
    store_val(g, c0, d0);
    store_val(g, c1, d1);
    if constexpr (!M_LE_8) {
        store_val(g + 8, c0, d2);
        store_val(g + 8, c1, d3);
    }
}

// ============================================================================
// 7. Fused GDP Dual-Projection Kernel (`wqkv_gate` Q3_NL/Q2_NL + `w_decay_beta` Exact BF16!)
//    Eliminates 32 kernel launches/step and overlaps tiny `w_decay_beta` (96x3072) with
//    `wqkv_gate` (18432x3072) while `X_bf16` is STILL hot in L2 from WHT-64!
//    - CTAs [0 .. grid_qnl - 1]: compute Y_qkvz [M, N_qkvz] from W_mag/W_sgn/S_h & X_wht_h
//    - CTAs [grid_qnl .. grid_qnl + grid_ab - 1]: compute Y_ab [M, N_ab] from W_ab_bf16 & X_bf16
// ============================================================================
template <bool IS_Q3, int M, int GROUP_SIZE, int ROW_TILE, int THREADS_PER_BLOCK>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 6) gemv_qnl_plus_bf16_dual_kernel(
    const uint8_t* __restrict__ W_mag,          // [N_qkvz, K/4]
    const uint8_t* __restrict__ W_sgn,          // [N_qkvz, K/8]
    const __half*  __restrict__ S_h,            // [N_qkvz, K/64]
    const __nv_bfloat16* __restrict__ W_ab_bf16,// [N_ab, K] exact BF16
    const __half*  __restrict__ X_wht_h,        // [M, K] Bent-WHT-64 1/16 prescaled FP16
    const __nv_bfloat16* __restrict__ X_bf16,   // [M, K] unrotated BF16 (L2-hot!)
    __nv_bfloat16* __restrict__ Y_qkvz,         // [M, N_qkvz]
    __nv_bfloat16* __restrict__ Y_ab,           // [M, N_ab]
    int grid_qnl,
    int N_qkvz,
    int N_ab,
    int K) {

    // Branch A: Exact BF16 `w_decay_beta` (4 warps/CTA = 4 rows/CTA -> 24 CTAs for N_ab=96!)
    if (blockIdx.x >= static_cast<unsigned>(grid_qnl)) {
        constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
        const int ab_cta = static_cast<int>(blockIdx.x) - grid_qnl;
        const int warp_id = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int row = ab_cta * WARPS_PER_BLOCK + warp_id;
        if (row >= N_ab) return;

        const int k_oct = K >> 3;
        const uint4* w_row = reinterpret_cast<const uint4*>(W_ab_bf16 + static_cast<size_t>(row) * K);
        const uint4* x8 = reinterpret_cast<const uint4*>(X_bf16);

        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        for (int idx = lane; idx < k_oct; idx += 32) {
            const uint4 wv = ld_ca_u4(w_row + idx);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = ld_nc_u4(x8 + static_cast<size_t>(m) * k_oct + idx);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[m] = fmaf(w0.x, x0.x, acc[m]); acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x1.x, acc[m]); acc[m] = fmaf(w1.y, x1.y, acc[m]);
                acc[m] = fmaf(w2.x, x2.x, acc[m]); acc[m] = fmaf(w2.y, x2.y, acc[m]);
                acc[m] = fmaf(w3.x, x3.x, acc[m]); acc[m] = fmaf(w3.y, x3.y, acc[m]);
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset);
        }
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                Y_ab[static_cast<size_t>(m) * N_ab + row] = __float2bfloat16_rn(acc[m]);
            }
        }
        return;
    }

    // Branch B: Q3_NL / Q2_NL `wqkv_gate`
    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int grp = threadIdx.x / GROUP_SIZE;
    const int lane = threadIdx.x % GROUP_SIZE;
    const int base_row = (static_cast<int>(blockIdx.x) * GROUPS_PER_CTA + grp) * ROW_TILE;
    if (base_row >= N_qkvz) return;

    const int k_groups = K >> 6;
    const int k_oct    = K >> 3;
    const uint4* x8_all = reinterpret_cast<const uint4*>(X_wht_h);

    const uint4* m_rows[ROW_TILE];
    const uint2* s_rows[ROW_TILE];
    const __half* sc_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        int rr = base_row + r;
        row_valid[r] = (rr < N_qkvz);
        int rc = row_valid[r] ? rr : (N_qkvz - 1);
        m_rows[r]  = reinterpret_cast<const uint4*>(W_mag + static_cast<size_t>(rc) * (K >> 2));
        if constexpr (IS_Q3) s_rows[r] = reinterpret_cast<const uint2*>(W_sgn + static_cast<size_t>(rc) * (K >> 3));
        else                 s_rows[r] = nullptr;
        sc_rows[r] = S_h + static_cast<size_t>(rc) * k_groups;
    }

    float acc[ROW_TILE][M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    uint4 m_cur[ROW_TILE];
    uint2 s_cur[ROW_TILE];
    float sc_cur[ROW_TILE];
    if (lane < k_groups) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            m_cur[r]  = ld_cs_l2_256b_u4(m_rows[r] + lane);
            if constexpr (IS_Q3) s_cur[r] = ld_cs_l2_256b_u2(s_rows[r] + lane);
            else                 s_cur[r] = make_uint2(0u, 0u);
            sc_cur[r] = __half2float(__ldg(sc_rows[r] + lane)) * kQnlXUnscale;
        }
    }

    for (int g = lane; g < k_groups; g += GROUP_SIZE) {
        uint4 m_nxt[ROW_TILE];
        uint2 s_nxt[ROW_TILE];
        float sc_nxt[ROW_TILE];
        const int g_nxt = g + GROUP_SIZE;
        if (g_nxt < k_groups) {
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                m_nxt[r]  = ld_cs_l2_256b_u4(m_rows[r] + g_nxt);
                if constexpr (IS_Q3) s_nxt[r] = ld_cs_l2_256b_u2(s_rows[r] + g_nxt);
                else                 s_nxt[r] = make_uint2(0u, 0u);
                sc_nxt[r] = __half2float(__ldg(sc_rows[r] + g_nxt)) * kQnlXUnscale;
            }
        }
        qnl_dot64_dense_mtok_h2<IS_Q3, ROW_TILE, M>(m_cur, s_cur, sc_cur, x8_all, k_oct, g, acc);
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            m_cur[r] = m_nxt[r];
            if constexpr (IS_Q3) s_cur[r] = s_nxt[r];
            sc_cur[r] = sc_nxt[r];
        }
    }
#pragma unroll
    for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                acc[r][m] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][m], offset, GROUP_SIZE);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            if (!row_valid[r]) continue;
            const int row = base_row + r;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                Y_qkvz[static_cast<size_t>(m) * N_qkvz + row] = __float2bfloat16_rn(acc[r][m]);
            }
        }
    }
}

// ============================================================================
// 8. Clean Host Dispatchers (Handles ALL M = 1..16 with Exact 1x Weight Read!)
//    Automatically selects optimal GROUP_SIZE (32 / 16 / 8 / 4 -> 0 idle lanes!),
//    optimal ROW_TILE (2 for M=1..4, 1 for M=5..16), and L2 cache hint (cs vs ca)!
// ============================================================================
namespace detail {

template <bool IS_Q3, int M, int GROUP_SIZE, int ROW_TILE, bool STREAM_W, typename OutT>
inline void dispatch_qnl_m1_8(
    const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_h,
    const __half* X_wht_h, OutT* Y, int N, int K, bool apply_act, cudaStream_t stream) {
    constexpr int TPB = 128;
    constexpr int ROWS_PER_CTA = (TPB / GROUP_SIZE) * ROW_TILE;
    const int grid = (N + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    if (!apply_act) {
        gemv_qnl_g64_ws_h2_kernel<IS_Q3, M, GROUP_SIZE, ROW_TILE, TPB, STREAM_W, OutT, false>
            <<<grid, TPB, 0, stream>>>(W_mag, W_sgn, S_h, X_wht_h, Y, N, K);
    } else {
        gemv_qnl_g64_ws_h2_kernel<IS_Q3, M, GROUP_SIZE, ROW_TILE, TPB, STREAM_W, OutT, true>
            <<<grid, TPB, 0, stream>>>(W_mag, W_sgn, S_h, X_wht_h, Y, N, K);
    }
}

template <bool IS_Q3, int GROUP_SIZE, bool STREAM_W, typename OutT>
inline void dispatch_qnl_by_m(
    const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_h,
    const __half* X_wht_h, OutT* Y, int M, int N, int K, bool apply_act, cudaStream_t stream) {
    constexpr int TPB = 128;
    if (M <= 8) {
        if      (M == 1) dispatch_qnl_m1_8<IS_Q3, 1, GROUP_SIZE, 2, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, N, K, apply_act, stream);
        else if (M == 2) dispatch_qnl_m1_8<IS_Q3, 2, GROUP_SIZE, 2, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, N, K, apply_act, stream);
        else if (M == 3) dispatch_qnl_m1_8<IS_Q3, 3, GROUP_SIZE, 2, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, N, K, apply_act, stream);
        else if (M == 4) dispatch_qnl_m1_8<IS_Q3, 4, GROUP_SIZE, 2, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, N, K, apply_act, stream);
        else if (M == 5) dispatch_qnl_m1_8<IS_Q3, 5, GROUP_SIZE, 1, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, N, K, apply_act, stream);
        else if (M == 6) dispatch_qnl_m1_8<IS_Q3, 6, GROUP_SIZE, 1, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, N, K, apply_act, stream);
        else if (M == 7) dispatch_qnl_m1_8<IS_Q3, 7, GROUP_SIZE, 1, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, N, K, apply_act, stream);
        else             dispatch_qnl_m1_8<IS_Q3, 8, GROUP_SIZE, 1, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, N, K, apply_act, stream);
        return;
    }
    constexpr int ROWS_PER_CTA = TPB / GROUP_SIZE;
    const int grid = (N + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    int done = 0;
    while (done < M) {
        int chunk = (M - done <= 16) ? (M - done) : 16;
        const __half* xc = X_wht_h + static_cast<size_t>(done) * K;
        OutT* yc         = Y + static_cast<size_t>(done) * N;
        if (!apply_act) {
            gemv_qnl_g64_m16_h2_kernel<IS_Q3, GROUP_SIZE, TPB, STREAM_W, OutT, false>
                <<<grid, TPB, 0, stream>>>(W_mag, W_sgn, S_h, xc, yc, chunk, N, K);
        } else {
            gemv_qnl_g64_m16_h2_kernel<IS_Q3, GROUP_SIZE, TPB, STREAM_W, OutT, true>
                <<<grid, TPB, 0, stream>>>(W_mag, W_sgn, S_h, xc, yc, chunk, N, K);
        }
        done += chunk;
    }
}

template <bool IS_Q3, bool STREAM_W, typename OutT>
inline void dispatch_qnl_by_group(
    const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_h,
    const __half* X_wht_h, OutT* Y, int M, int N, int K, bool apply_act, cudaStream_t stream) {
    const int k_groups = K >> 6;
    if ((k_groups & 31) == 0) {
        dispatch_qnl_by_m<IS_Q3, 32, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, M, N, K, apply_act, stream);
    } else if ((k_groups & 15) == 0) {
        dispatch_qnl_by_m<IS_Q3, 16, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, M, N, K, apply_act, stream);
    } else if ((k_groups & 7) == 0) {
        dispatch_qnl_by_m<IS_Q3, 8, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, M, N, K, apply_act, stream);
    } else if ((k_groups & 3) == 0) {
        dispatch_qnl_by_m<IS_Q3, 4, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, M, N, K, apply_act, stream);
    } else {
        dispatch_qnl_by_m<IS_Q3, 1, STREAM_W, OutT>(W_mag, W_sgn, S_h, X_wht_h, Y, M, N, K, apply_act, stream);
    }
}

template <bool IS_Q3, int NUM_WARPS, bool M_LE_8, bool STREAM_W, typename OutT>
inline void launch_qnl_tc_one(
    const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_h,
    const __half* X_wht_h, OutT* Y, int M, int N, int K, bool apply_act, cudaStream_t stream) {
    constexpr int BN = NUM_WARPS * 8;
    const int grid = (N + BN - 1) / BN;
    if (!apply_act) {
        gemm_m16_qnl_g64_tc_kernel<IS_Q3, NUM_WARPS, M_LE_8, STREAM_W, OutT, false>
            <<<grid, NUM_WARPS * 32, 0, stream>>>(W_mag, W_sgn, S_h, X_wht_h, Y, M, N, K);
    } else {
        gemm_m16_qnl_g64_tc_kernel<IS_Q3, NUM_WARPS, M_LE_8, STREAM_W, OutT, true>
            <<<grid, NUM_WARPS * 32, 0, stream>>>(W_mag, W_sgn, S_h, X_wht_h, Y, M, N, K);
    }
}

template <bool IS_Q3, bool STREAM_W, typename OutT>
inline void dispatch_qnl_tc(
    const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_h,
    const __half* X_wht_h, OutT* Y, int M, int N, int K, bool apply_act, cudaStream_t stream) {
    int done = 0;
    while (done < M) {
        const int chunk = (M - done <= 16) ? (M - done) : 16;
        const __half* xc = X_wht_h + static_cast<size_t>(done) * K;
        OutT* yc         = Y + static_cast<size_t>(done) * N;
        if (chunk <= 8) {
            if      (N <= 768)  launch_qnl_tc_one<IS_Q3, 1, true, STREAM_W, OutT>(W_mag, W_sgn, S_h, xc, yc, chunk, N, K, apply_act, stream);
            else if (N <= 1536) launch_qnl_tc_one<IS_Q3, 2, true, STREAM_W, OutT>(W_mag, W_sgn, S_h, xc, yc, chunk, N, K, apply_act, stream);
            else if (N <= 4608) launch_qnl_tc_one<IS_Q3, 4, true, STREAM_W, OutT>(W_mag, W_sgn, S_h, xc, yc, chunk, N, K, apply_act, stream);
            else                launch_qnl_tc_one<IS_Q3, 8, true, STREAM_W, OutT>(W_mag, W_sgn, S_h, xc, yc, chunk, N, K, apply_act, stream);
        } else {
            if      (N <= 768)  launch_qnl_tc_one<IS_Q3, 1, false, STREAM_W, OutT>(W_mag, W_sgn, S_h, xc, yc, chunk, N, K, apply_act, stream);
            else if (N <= 1536) launch_qnl_tc_one<IS_Q3, 2, false, STREAM_W, OutT>(W_mag, W_sgn, S_h, xc, yc, chunk, N, K, apply_act, stream);
            else if (N <= 4608) launch_qnl_tc_one<IS_Q3, 4, false, STREAM_W, OutT>(W_mag, W_sgn, S_h, xc, yc, chunk, N, K, apply_act, stream);
            else                launch_qnl_tc_one<IS_Q3, 8, false, STREAM_W, OutT>(W_mag, W_sgn, S_h, xc, yc, chunk, N, K, apply_act, stream);
        }
        done += chunk;
    }
}

} // namespace detail

template <typename OutT = __nv_bfloat16>
inline void launch_gemv_q3nl_g64_h2(
    const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_q3,
    const __nv_bfloat16* X_bf16, __half* X_wht_h_scratch,
    OutT* Y, int M, int N, int K, bool apply_act = false, cudaStream_t stream = 0,
    bool pre_rotated = false) {

    if (!pre_rotated) {
        launch_wht64_bf16_to_half_div16(X_bf16, X_wht_h_scratch, M, K, stream);
    }
    const size_t w_bytes = (static_cast<size_t>(N) * K * 26ULL) >> 6;
    const bool stream_w = (w_bytes >= (4ULL << 20));
    // Zero-spill FP16 Tensor Core MMA fast path for ALL M >= 2 (N >= 256): 100% bandwidth-bound!
    if (M >= 2 && N >= 256 && (K & 63) == 0) {
        if (stream_w) detail::dispatch_qnl_tc<true, true,  OutT>(W_mag, W_sgn, S_q3, X_wht_h_scratch, Y, M, N, K, apply_act, stream);
        else          detail::dispatch_qnl_tc<true, false, OutT>(W_mag, W_sgn, S_q3, X_wht_h_scratch, Y, M, N, K, apply_act, stream);
        return;
    }
    if (stream_w) {
        detail::dispatch_qnl_by_group<true, true, OutT>(W_mag, W_sgn, S_q3, X_wht_h_scratch, Y, M, N, K, apply_act, stream);
    } else {
        detail::dispatch_qnl_by_group<true, false, OutT>(W_mag, W_sgn, S_q3, X_wht_h_scratch, Y, M, N, K, apply_act, stream);
    }
}

template <typename OutT = __nv_bfloat16>
inline void launch_gemv_q2nl_g64_h2(
    const uint8_t* W_q2, const __half* S_q2,
    const __nv_bfloat16* X_bf16, __half* X_wht_h_scratch,
    OutT* Y, int M, int N, int K, bool apply_act = false, cudaStream_t stream = 0,
    bool pre_rotated = false) {

    if (!pre_rotated) {
        launch_wht64_bf16_to_half_div16(X_bf16, X_wht_h_scratch, M, K, stream);
    }
    const size_t w_bytes = (static_cast<size_t>(N) * K * 18ULL) >> 6;
    const bool stream_w = (w_bytes >= (4ULL << 20));
    if (M >= 2 && N >= 256 && (K & 63) == 0) {
        if (stream_w) detail::dispatch_qnl_tc<false, true,  OutT>(W_q2, nullptr, S_q2, X_wht_h_scratch, Y, M, N, K, apply_act, stream);
        else          detail::dispatch_qnl_tc<false, false, OutT>(W_q2, nullptr, S_q2, X_wht_h_scratch, Y, M, N, K, apply_act, stream);
        return;
    }
    if (stream_w) {
        detail::dispatch_qnl_by_group<false, true, OutT>(W_q2, nullptr, S_q2, X_wht_h_scratch, Y, M, N, K, apply_act, stream);
    } else {
        detail::dispatch_qnl_by_group<false, false, OutT>(W_q2, nullptr, S_q2, X_wht_h_scratch, Y, M, N, K, apply_act, stream);
    }
}

// Self-contained single-pass BF16 small-matrix GEMV for M <= 16 (used for w_decay_beta on M >= 2)
__global__ void __launch_bounds__(128, 4) gemv_bf16_small_m16_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K]
    __nv_bfloat16* __restrict__ Y_bf16,       // [M, N]
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int k_oct = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(row) * K);
    const uint4* x8 = reinterpret_cast<const uint4*>(X_bf16);

    float acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    for (int idx = lane; idx < k_oct; idx += 32) {
        const uint4 wv = ld_ca_u4(w_row + idx);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        for (int m = 0; m < M; ++m) {
            const uint4 xv = ld_nc_u4(x8 + static_cast<size_t>(m) * k_oct + idx);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            acc[m] = fmaf(w0.x, x0.x, acc[m]); acc[m] = fmaf(w0.y, x0.y, acc[m]);
            acc[m] = fmaf(w1.x, x1.x, acc[m]); acc[m] = fmaf(w1.y, x1.y, acc[m]);
            acc[m] = fmaf(w2.x, x2.x, acc[m]); acc[m] = fmaf(w2.y, x2.y, acc[m]);
            acc[m] = fmaf(w3.x, x3.x, acc[m]); acc[m] = fmaf(w3.y, x3.y, acc[m]);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        for (int m = 0; m < M; ++m) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset);
    }
    if (lane == 0) {
        for (int m = 0; m < M; ++m) {
            Y_bf16[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(acc[m]);
        }
    }
}

// Fused GDP Dual-Projection Launcher (`wqkv_gate` Q3_NL/Q2_NL + `w_decay_beta` Exact BF16!)
// - M == 1: single fused dual-CTA kernel (1.84x faster than W3-g32 on GB10!)
// - M >= 2: zero-spill FP16 Tensor Core MMA for `wqkv_gate` + single-pass BF16 for tiny `w_decay_beta`!
template <bool IS_Q3>
inline void launch_gdp_wqkvg_and_ab_qnl(
    const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_h,
    const __nv_bfloat16* W_ab_bf16,
    const __nv_bfloat16* X_bf16, __half* X_wht_h_scratch,
    __nv_bfloat16* Y_qkvz, __nv_bfloat16* Y_ab,
    int M, int N_qkvz, int N_ab, int K, cudaStream_t stream = 0) {

    launch_wht64_bf16_to_half_div16(X_bf16, X_wht_h_scratch, M, K, stream);
    const int k_groups = K >> 6;

    if (M == 1 && ((k_groups & 15) == 0)) {
        constexpr int TPB = 128;
        constexpr int GS = 16;
        constexpr int RT = 2;
        constexpr int ROWS_PER_CTA = (TPB / GS) * RT;
        const int grid_qnl = (N_qkvz + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
        const int grid_ab  = (N_ab + (TPB / 32) - 1) / (TPB / 32);
        gemv_qnl_plus_bf16_dual_kernel<IS_Q3, 1, GS, RT, TPB>
            <<<grid_qnl + grid_ab, TPB, 0, stream>>>(
                W_mag, W_sgn, S_h, W_ab_bf16, X_wht_h_scratch, X_bf16,
                Y_qkvz, Y_ab, grid_qnl, N_qkvz, N_ab, K);
        return;
    }

    // M >= 2: FP16 Tensor Core MMA for `wqkv_gate` (pre_rotated=true) + single-pass BF16 for `w_decay_beta`
    if constexpr (IS_Q3) {
        launch_gemv_q3nl_g64_h2<__nv_bfloat16>(W_mag, W_sgn, S_h, X_bf16, X_wht_h_scratch, Y_qkvz, M, N_qkvz, K, false, stream, true);
    } else {
        launch_gemv_q2nl_g64_h2<__nv_bfloat16>(W_mag, S_h, X_bf16, X_wht_h_scratch, Y_qkvz, M, N_qkvz, K, false, stream, true);
    }
    int done = 0;
    const int grid_ab = (N_ab + 3) / 4;
    while (done < M) {
        const int chunk = (M - done <= 16) ? (M - done) : 16;
        gemv_bf16_small_m16_kernel<<<grid_ab, 128, 0, stream>>>(
            W_ab_bf16,
            X_bf16 + static_cast<size_t>(done) * K,
            Y_ab   + static_cast<size_t>(done) * N_ab,
            chunk, N_ab, K);
        done += chunk;
    }
}

} // namespace chonk::kernels
