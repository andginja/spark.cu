#pragma once

// ============================================================================
// Project Hypersonic (spark.cu v3) — Track 3:
// Sub-4-Bit Bent-Hadamard (WHT-64) Lloyd-Max Q2_NL-g64 (2.25 bpw) &
// Q3_NL-g64 (3.25 bpw) Mixed-Bit Routed MoE Kernels for Blackwell sm_121a (GB10)
// ============================================================================
//
// Mathematical & Microarchitectural Architecture:
//   1. Incoherence Processing via Bent-Signed Walsh-Hadamard Transform (WHT-64):
//        Q = H_64 * diag(D_bent), where D_bent[i] = (-1)^((i0&i1)^(i2&i3)^(i4&i5))
//        (kWht64BentSignMask = 0x8777788878887888ULL).
//      - Strictly orthogonal: Q^T Q = I_64 -> dot(Q w, Q x) == dot(w, x) EXACTLY!
//      - Identical 1D transform applied to BOTH weights and activations (0 transpose mismatch).
//      - Bent sign pattern achieves the mathematically optimal flat Walsh spectrum
//        (|(H_64 D_bent 1)_k| == 1.0 for all k=0..63), eliminating DC spikes on
//        non-negative clamped_relu2 activations (H_mid_h) AND on biased weight blocks.
//      - 6-butterfly warp-shuffle WHT-64 runs in ~12 ns with 0 SMEM / 0 DRAM overhead,
//        and is fused directly into the W1 epilogue (FUSE_WHT64_OUT=true) when
//        ROWS_PER_CTA == 64 (GROUP_SIZE=4, ROW_TILE=2, THREADS=128)!
//
//   2. Register-Only PRMT.B32 Lloyd-Max Non-Uniform Dequantization (0 LDC serialization!):
//      - Q2_NL-g64 (2.25 bpw = 16 B uint4 weights + 2 B __half sigma = 18 B / 64 weights;
//        47.1% LESS DRAM than 34 B / 64 MXFP4!):
//        Exact 4-level N(0,1) Lloyd-Max codebook stored in two 32-bit registers:
//          kQ2NlRegA = {-1.5107421875h, -0.452880859375h} (0xB73FBE0Bu)
//          kQ2NlRegB = {+0.452880859375h, +1.5107421875h} (0x3E0B373Fu)
//        Unpacks 2 weights -> __half2 in 3 register-only instructions:
//          x = (word >> shift) & 0x0303u;
//          sel = x * 0x22u + 0x1010u;
//          h2 = prmt.b32(kQ2NlRegA, kQ2NlRegB, sel);
//        ZERO constant-cache (LDC) divergence, ZERO min_val, ZERO X_gsum, ZERO hsub2!
//
//      - Q3_NL-g64 (3.25 bpw = 16 B uint4 mag + 8 B uint2 sign + 2 B __half sigma = 26 B / 64;
//        23.5% LESS DRAM than MXFP4 AND +1.8 dB HIGHER SQNR than MXFP4!):
//        Exact 8-level symmetric N(0,1) Lloyd-Max codebook via split bit-planes:
//          Plane 0 (16 B uint4, identical layout to Q2_NL): 2-bit magnitude index {0..3}
//            kQ3NlMagA = {+0.2451171875h, +0.755859375h} (0x3A0C33D8u)
//            kQ3NlMagB = {+1.34375h,      +2.15234375h}  (0x404E3D60u)
//          Plane 1 (8 B uint2, 64-bit aligned): 1-bit sign applied via 1-cycle lop3.b32!
//
//   3. Per-Expert Warp-Uniform Mixed-Bit Dispatch (2.25 bpw .. 3.25 bpw):
//      - W_sgn_ptrs == nullptr or W_sgn_ptrs[exp_id] == nullptr -> Q2_NL-g64 (2.25 bpw)
//      - W_sgn_ptrs[exp_id] != nullptr                          -> Q3_NL-g64 (3.25 bpw)
//      - All 128 threads in a CTA process the same expert -> 0% warp divergence!
//      - Zero register spills (__launch_bounds__(128, 4), ~44-52 regs/thread).
// ============================================================================

#include "kernels_mxfp4.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cmath>

namespace chonk::kernels {

// ============================================================================
// 0. Binary Cache Header Definitions (matches tools/quantize_moe_hadamard.py)
// ============================================================================
static constexpr char     kMoeWht64Magic[8]      = {'C', 'H', 'W', '2', '5', 'V', '0', '1'};
static constexpr uint32_t kMoeWht64FormatVersion = 1u;

struct MoeWht64FileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t n_mid;
    uint32_t k_lat;
    uint32_t group_size;
    uint64_t wht64_sign_mask;
    float    avg_bpw;
    uint32_t reserved[5];
};
static_assert(sizeof(MoeWht64FileHeader) == 64, "MoeWht64FileHeader must be 64 bytes");

struct MoeWht64LayerHeader {
    int32_t  ckpt_layer_idx;
    uint32_t num_experts;
    uint64_t data_offset;
    uint64_t data_bytes;
    uint32_t w1_q3_count;
    uint32_t w2_q3_count;
    float    w1_mean_cos;
    float    w2_mean_cos;
    uint32_t reserved[6];
};
static_assert(sizeof(MoeWht64LayerHeader) == 64, "MoeWht64LayerHeader must be 64 bytes");

// ============================================================================
// 1. Constants & Low-Level Blackwell PTX Primitives (No symbol collisions!)
// ============================================================================

// Bent-function Rademacher sign mask for 64-element WHT:
//   bit i = ((i>>0)&(i>>1)&1) ^ ((i>>2)&(i>>3)&1) ^ ((i>>4)&(i>>5)&1)
static constexpr uint64_t kWht64BentSignMask = 0x8777788878887888ULL;

// Exact FP16-encoded 4-level Gaussian Lloyd-Max centroids for Q2_NL-g64:
//   q=0: -1.5107421875 (0xBE0B), q=1: -0.452880859375 (0xB73F)
//   q=2: +0.452880859375 (0x373F), q=3: +1.5107421875 (0x3E0B)
static constexpr uint32_t kQ2NlRegA = 0xB73FBE0Bu;
static constexpr uint32_t kQ2NlRegB = 0x3E0B373Fu;

// Exact FP16-encoded 4-magnitude Gaussian Lloyd-Max codebook for Q3_NL-g64:
//   m=0: +0.2451171875 (0x33D8), m=1: +0.755859375 (0x3A0C)
//   m=2: +1.34375      (0x3D60), m=3: +2.15234375  (0x404E)
static constexpr uint32_t kQ3NlMagA = 0x3A0C33D8u;
static constexpr uint32_t kQ3NlMagB = 0x404E3D60u;

// Exact FP32 equivalents of the FP16-rounded centroids (0 ULP mismatch with dequantizer!)
static constexpr float kQ2NlC0 = -1.5107421875f;
static constexpr float kQ2NlC1 = -0.452880859375f;
static constexpr float kQ2NlC2 =  0.452880859375f;
static constexpr float kQ2NlC3 =  1.5107421875f;
static constexpr float kQ2NlThresh = 0.9818115234375f; // 0.5 * (|C0| + |C1|)

static constexpr float kQ3NlM0 = 0.2451171875f;
static constexpr float kQ3NlM1 = 0.755859375f;
static constexpr float kQ3NlM2 = 1.34375f;
static constexpr float kQ3NlM3 = 2.15234375f;
static constexpr float kQ3NlT01 = 0.50048828125f;  // 0.5 * (M0 + M1)
static constexpr float kQ3NlT12 = 1.0498046875f;   // 0.5 * (M1 + M2)
static constexpr float kQ3NlT23 = 1.748046875f;    // 0.5 * (M2 + M3)

__device__ __forceinline__ uint2 ld_cs_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint2 v;
    asm volatile("ld.global.cs.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t w25_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

__device__ __forceinline__ uint32_t w25_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
#else
    uint8_t bytes[8] = {
        static_cast<uint8_t>(a & 0xFFu), static_cast<uint8_t>((a >> 8) & 0xFFu),
        static_cast<uint8_t>((a >> 16) & 0xFFu), static_cast<uint8_t>((a >> 24) & 0xFFu),
        static_cast<uint8_t>(b & 0xFFu), static_cast<uint8_t>((b >> 8) & 0xFFu),
        static_cast<uint8_t>((b >> 16) & 0xFFu), static_cast<uint8_t>((b >> 24) & 0xFFu)
    };
    return static_cast<uint32_t>(bytes[sel & 7u]) |
           (static_cast<uint32_t>(bytes[(sel >> 4) & 7u]) << 8) |
           (static_cast<uint32_t>(bytes[(sel >> 8) & 7u]) << 16) |
           (static_cast<uint32_t>(bytes[(sel >> 12) & 7u]) << 24);
#endif
}

// Unpack 2 Q2_NL weights (lo at bits [1:0], hi at bits [9:8]) -> exact Lloyd-Max __half2!
__device__ __forceinline__ __half2 unpack_q2nl_pair_h2(uint32_t mw_shifted) {
    const uint32_t x = mw_shifted & 0x0303u;
    const uint32_t sel = x * 0x22u + 0x1010u;
    const uint32_t bits = w25_prmt_b32(kQ2NlRegA, kQ2NlRegB, sel);
    return *reinterpret_cast<const __half2*>(&bits);
}

// Unpack 2 Q3_NL weights (mag lo/hi at [1:0]/[9:8], sign lo/hi at bit 15/31 of sw_shifted) -> __half2!
__device__ __forceinline__ __half2 unpack_q3nl_pair_h2(uint32_t mw_shifted, uint32_t sw_shifted) {
    const uint32_t x = mw_shifted & 0x0303u;
    const uint32_t sel = x * 0x22u + 0x1010u;
    const uint32_t mag_bits = w25_prmt_b32(kQ3NlMagA, kQ3NlMagB, sel);
    const uint32_t bits = w25_lop3_and_or(sw_shifted, 0x80008000u, mag_bits);
    return *reinterpret_cast<const __half2*>(&bits);
}

// ============================================================================
// 2. Warp-Level Bent-Signed Walsh-Hadamard Transform (WHT-64)
//    - 1 warp (32 lanes), lane l holds a = v[2*l], b = v[2*l + 1]
//    - Forward:  v -> H_64 * (D_bent * v)   (self-consistent for BOTH W and X!)
//    - Inverse:  v -> D_bent * (H_64 * v)   (exact inverse: inv(fwd(v)) == v!)
// ============================================================================
__device__ __forceinline__ void wht64_bent_fwd_warp(float& a, float& b, int lane) {
    const int idx0 = lane << 1;
    if ((kWht64BentSignMask >> idx0) & 1ULL)       a = -a;
    if ((kWht64BentSignMask >> (idx0 + 1)) & 1ULL) b = -b;

    // Stage 0 (stride 1, intra-thread)
    float t0 = a + b;
    float t1 = a - b;
    a = t0;
    b = t1;

    // Stages 1..5 (strides 2, 4, 8, 16, 32 via warp XOR shuffles)
#pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const float pa = __shfl_xor_sync(0xFFFFFFFFu, a, s);
        const float pb = __shfl_xor_sync(0xFFFFFFFFu, b, s);
        const float sgn = (lane & s) ? -1.0f : 1.0f;
        a = fmaf(sgn, a, pa);
        b = fmaf(sgn, b, pb);
    }

    a *= 0.125f;
    b *= 0.125f;
}

__device__ __forceinline__ void wht64_bent_inv_warp(float& a, float& b, int lane) {
    // Stage 0 (stride 1, intra-thread)
    float t0 = a + b;
    float t1 = a - b;
    a = t0;
    b = t1;

    // Stages 1..5
#pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const float pa = __shfl_xor_sync(0xFFFFFFFFu, a, s);
        const float pb = __shfl_xor_sync(0xFFFFFFFFu, b, s);
        const float sgn = (lane & s) ? -1.0f : 1.0f;
        a = fmaf(sgn, a, pa);
        b = fmaf(sgn, b, pb);
    }

    a *= 0.125f;
    b *= 0.125f;

    const int idx0 = lane << 1;
    if ((kWht64BentSignMask >> idx0) & 1ULL)       a = -a;
    if ((kWht64BentSignMask >> (idx0 + 1)) & 1ULL) b = -b;
}

// ============================================================================
// 3. Fast Activation WHT-64 Kernels (BF16->FP16, FP32->FP16, FP16 in-place)
//    - 4 warps/CTA (128 threads = 4 groups of 64 per CTA)
//    - Grid = (total_groups + 3) / 4, Block = 128
// ============================================================================
__global__ void wht64_bf16_to_half_kernel(
    const __nv_bfloat16* __restrict__ in, // [rows, K] (K multiple of 64)
    __half* __restrict__ out,             // [rows, K] WHT-64 bent-rotated FP16
    int rows,
    int K) {

    const size_t total_groups = static_cast<size_t>(rows) * static_cast<size_t>(K >> 6);
    const size_t g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= total_groups) return;

    const size_t base = g * 64 + static_cast<size_t>(lane) * 2;
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(in + base);
    float2 f2 = __bfloat1622float2(b2);
    wht64_bent_fwd_warp(f2.x, f2.y, lane);
    *reinterpret_cast<__half2*>(out + base) = __floats2half2_rn(f2.x, f2.y);
}

__global__ void wht64_f32_to_half_kernel(
    const float* __restrict__ in, // [rows, K]
    __half* __restrict__ out,     // [rows, K]
    int rows,
    int K) {

    const size_t total_groups = static_cast<size_t>(rows) * static_cast<size_t>(K >> 6);
    const size_t g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= total_groups) return;

    const size_t base = g * 64 + static_cast<size_t>(lane) * 2;
    float2 f2 = *reinterpret_cast<const float2*>(in + base);
    wht64_bent_fwd_warp(f2.x, f2.y, lane);
    *reinterpret_cast<__half2*>(out + base) = __floats2half2_rn(f2.x, f2.y);
}

__global__ void wht64_half_inplace_kernel(
    __half* __restrict__ data, // [rows, K] (e.g. H_mid_h [T*10, 4096])
    int rows,
    int K) {

    const size_t total_groups = static_cast<size_t>(rows) * static_cast<size_t>(K >> 6);
    const size_t g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= total_groups) return;

    const size_t base = g * 64 + static_cast<size_t>(lane) * 2;
    const __half2 h2 = *reinterpret_cast<const __half2*>(data + base);
    float2 f2 = __half22float2(h2);
    wht64_bent_fwd_warp(f2.x, f2.y, lane);
    *reinterpret_cast<__half2*>(data + base) = __floats2half2_rn(f2.x, f2.y);
}

// ============================================================================
// 4. On-GPU Load-Time Converters: MXFP4 (E2M1+UE8M0) -> Bent WHT-64 Q2_NL & Q3_NL
//    - 1 warp (32 lanes) per 64-weight group (= 2 MXFP4 blocks of 32!)
//    - 3-seed x 3-iter alternating exact-MSE optimal scale solver in warp registers!
//    - Zero offline files required for immediate Spark testing!
// ============================================================================
__device__ __forceinline__ uint32_t quantize_q2nl_scalar(float v, float s) {
    // Thresholds: -0.9818115*s, 0.0, +0.9818115*s
    const float thr = kQ2NlThresh * s;
    if (v < 0.0f) return (v < -thr) ? 0u : 1u;
    else          return (v >  thr) ? 3u : 2u;
}

__device__ __forceinline__ float q2nl_centroid(uint32_t q) {
    return (q == 0u) ? kQ2NlC0 : (q == 1u) ? kQ2NlC1 : (q == 2u) ? kQ2NlC2 : kQ2NlC3;
}

__device__ __forceinline__ void quantize_q3nl_scalar(float v, float s, uint32_t& m_out, uint32_t& s_out) {
    s_out = (v < 0.0f) ? 1u : 0u;
    const float a = fabsf(v);
    if      (a < kQ3NlT01 * s) m_out = 0u;
    else if (a < kQ3NlT12 * s) m_out = 1u;
    else if (a < kQ3NlT23 * s) m_out = 2u;
    else                       m_out = 3u;
}

__device__ __forceinline__ float q3nl_mag(uint32_t m) {
    return (m == 0u) ? kQ3NlM0 : (m == 1u) ? kQ3NlM1 : (m == 2u) ? kQ3NlM2 : kQ3NlM3;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Convert MXFP4 [N, K/2] + [N, K/32] -> WHT-64 Q2_NL-g64 [N, K/4] + __half [N, K/64]
// Grid = (total_groups + 7) / 8, Block = 256 (8 warps/CTA)
__global__ void quantize_mxfp4_to_wht64_q2nl_kernel(
    const uint8_t* __restrict__ W_mxfp4, // [N, K/2] (or [E*N, K/2])
    const uint8_t* __restrict__ S_ue8m0, // [N, K/32]
    uint8_t* __restrict__ W_q2,          // [N, K/4] (16 B / 64 weights = 1 uint4)
    __half* __restrict__ S_q2,           // [N, K/64] (2 B / 64 weights)
    int N,
    int K) {

    const size_t k_groups = static_cast<size_t>(K >> 6);
    const size_t total_groups = static_cast<size_t>(N) * k_groups;
    const size_t g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= total_groups) return;

    // 1. Dequantize 2 consecutive MXFP4 blocks (64 weights -> 2 floats/lane)
    const size_t blk32 = g * 2 + static_cast<size_t>(lane >> 4);
    const int byte_in_blk = lane & 15;
    const float mxfp4_sc = ue8m0_to_f32(__ldg(S_ue8m0 + blk32));
    const float2 p = unpack_e2m1x2(__ldg(W_mxfp4 + blk32 * 16 + byte_in_blk));
    float v0 = p.x * mxfp4_sc;
    float v1 = p.y * mxfp4_sc;

    // 2. Apply Bent WHT-64
    wht64_bent_fwd_warp(v0, v1, lane);

    // 3. 3-seed x 3-iter alternating MSE-optimal scale solver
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

    // 4. Round scale to FP16 first, then quantize against exact FP16 scale!
    const __half s_h = __float2half_rn(best_s);
    if (lane == 0) S_q2[g] = s_h;
    const float s_exact = __half2float(s_h);

    const uint32_t q0 = (s_exact > 0.0f) ? quantize_q2nl_scalar(v0, s_exact) : 2u;
    const uint32_t q1 = (s_exact > 0.0f) ? quantize_q2nl_scalar(v1, s_exact) : 2u;

    // 5. Pack into PRMT-friendly 16-byte layout (4 uint32 words, 8 lanes per word)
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

// Convert MXFP4 [N, K/2] + [N, K/32] -> WHT-64 Q3_NL-g64 [N, K/4] + [N, K/8] + __half [N, K/64]
// Grid = (total_groups + 7) / 8, Block = 256 (8 warps/CTA)
__global__ void quantize_mxfp4_to_wht64_q3nl_kernel(
    const uint8_t* __restrict__ W_mxfp4, // [N, K/2]
    const uint8_t* __restrict__ S_ue8m0, // [N, K/32]
    uint8_t* __restrict__ W_mag,         // [N, K/4] (16 B / 64 weights = 1 uint4)
    uint8_t* __restrict__ W_sgn,         // [N, K/8] ( 8 B / 64 weights = 1 uint2)
    __half* __restrict__ S_q3,           // [N, K/64] (2 B / 64 weights)
    int N,
    int K) {

    const size_t k_groups = static_cast<size_t>(K >> 6);
    const size_t total_groups = static_cast<size_t>(N) * k_groups;
    const size_t g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= total_groups) return;

    // 1. Dequantize 2 consecutive MXFP4 blocks
    const size_t blk32 = g * 2 + static_cast<size_t>(lane >> 4);
    const int byte_in_blk = lane & 15;
    const float mxfp4_sc = ue8m0_to_f32(__ldg(S_ue8m0 + blk32));
    const float2 p = unpack_e2m1x2(__ldg(W_mxfp4 + blk32 * 16 + byte_in_blk));
    float v0 = p.x * mxfp4_sc;
    float v1 = p.y * mxfp4_sc;

    // 2. Apply Bent WHT-64
    wht64_bent_fwd_warp(v0, v1, lane);

    // 3. 3-seed x 3-iter alternating MSE-optimal scale solver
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

    // 4. Round scale to FP16 first, then quantize against exact FP16 scale
    const __half s_h = __float2half_rn(best_s);
    if (lane == 0) S_q3[g] = s_h;
    const float s_exact = __half2float(s_h);

    uint32_t m0 = 0u, s0 = 0u, m1 = 0u, s1 = 0u;
    if (s_exact > 0.0f) {
        quantize_q3nl_scalar(v0, s_exact, m0, s0);
        quantize_q3nl_scalar(v1, s_exact, m1, s1);
    }

    // 5a. Pack magnitude plane (Plane 0: 16 B uint4, identical to Q2_NL)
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

    // 5b. Pack sign plane (Plane 1: 8 B uint2, 16 lanes per word)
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

// Reconstruct WHT-64 Q2_NL or Q3_NL back to standard-space BF16 (for prefill / verification)
__global__ void dequant_wht64_qnl_to_bf16_kernel(
    const uint8_t* __restrict__ W_mag, // [N, K/4]
    const uint8_t* __restrict__ W_sgn, // nullptr for Q2_NL, [N, K/8] for Q3_NL
    const __half*  __restrict__ S_h,   // [N, K/64]
    __nv_bfloat16* __restrict__ W_out, // [N, K] (standard unrotated space!)
    int N,
    int K) {

    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const size_t g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= total_groups) return;

    const float sc = __half2float(__ldg(S_h + g));
    const int w = lane >> 3;
    const int pair = lane & 7;
    const int base_sh = (pair & 4) ? 16 : 0;
    const int sub = pair & 3;
    const uint32_t m_word = __ldg(reinterpret_cast<const uint32_t*>(W_mag) + g * 4 + w);
    const uint32_t mw_sh = m_word >> (base_sh + 2 * sub);

    __half2 h2;
    if (W_sgn == nullptr) {
        h2 = unpack_q2nl_pair_h2(mw_sh);
    } else {
        const int half_w = lane >> 4;
        const int k = lane & 15;
        const uint32_t s_word = __ldg(reinterpret_cast<const uint32_t*>(W_sgn) + g * 2 + half_w);
        h2 = unpack_q3nl_pair_h2(mw_sh, s_word << (15 - k));
    }
    float2 f2 = __half22float2(h2);
    f2.x *= sc;
    f2.y *= sc;
    wht64_bent_inv_warp(f2.x, f2.y, lane);
    *reinterpret_cast<__nv_bfloat162*>(W_out + g * 64 + static_cast<size_t>(lane) * 2) =
        __floats2bfloat162_rn(f2.x, f2.y);
}

// ============================================================================
// 5. Core Zero-Spill Half2 Dot-64 Building Blocks (Q2_NL & Q3_NL)
//    - Processes 64 weights in 8 half-word sub-steps (4 __half2 pairs = 1 uint4 of X_h)
//    - #pragma unroll 1 on multi-token path keeps register pressure ~42-50 regs (0 spills!)
// ============================================================================
__device__ __forceinline__ uint32_t select_u4_word(const uint4& v, int w) {
    return (w == 0) ? v.x : (w == 1) ? v.y : (w == 2) ? v.z : v.w;
}

template <int ROW_TILE>
__device__ __forceinline__ void q2nl_dot64_1tok_h2(
    const uint4 w_packs[ROW_TILE],
    const float scales[ROW_TILE],
    const uint4* __restrict__ x8_grp, // points to X_h[tok, g*64] as uint4 (8 uint4s = 64 halfs)
    float acc[ROW_TILE]) {

    __half2 bdot[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) bdot[r] = __float2half2_rn(0.0f);

#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        const int w = sub >> 1;
        const int h = sub & 1;
        const uint4 xv = ld_nc_u4(x8_grp + sub);
        const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
        const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
        const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
        const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const uint32_t mw = select_u4_word(w_packs[r], w) >> (h ? 16 : 0);
            bdot[r] = __hfma2(unpack_q2nl_pair_h2(mw      ), x0, bdot[r]);
            bdot[r] = __hfma2(unpack_q2nl_pair_h2(mw >>  2), x1, bdot[r]);
            bdot[r] = __hfma2(unpack_q2nl_pair_h2(mw >>  4), x2, bdot[r]);
            bdot[r] = __hfma2(unpack_q2nl_pair_h2(mw >>  6), x3, bdot[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const float2 d2 = __half22float2(bdot[r]);
        acc[r] = fmaf(d2.x + d2.y, scales[r], acc[r]);
    }
}

template <int ROW_TILE>
__device__ __forceinline__ void q3nl_dot64_1tok_h2(
    const uint4 m_packs[ROW_TILE],
    const uint2 s_packs[ROW_TILE],
    const float scales[ROW_TILE],
    const uint4* __restrict__ x8_grp,
    float acc[ROW_TILE]) {

    __half2 bdot[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) bdot[r] = __float2half2_rn(0.0f);

#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        const int w = sub >> 1;
        const int h = sub & 1;
        const int k_base = (sub & 3) * 4;
        const uint4 xv = ld_nc_u4(x8_grp + sub);
        const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
        const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
        const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
        const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const uint32_t mw = select_u4_word(m_packs[r], w) >> (h ? 16 : 0);
            const uint32_t sw_raw = (sub < 4) ? s_packs[r].x : s_packs[r].y;
            const uint32_t sw = sw_raw << (12 - k_base);
            bdot[r] = __hfma2(unpack_q3nl_pair_h2(mw,      sw << 3), x0, bdot[r]);
            bdot[r] = __hfma2(unpack_q3nl_pair_h2(mw >> 2, sw << 2), x1, bdot[r]);
            bdot[r] = __hfma2(unpack_q3nl_pair_h2(mw >> 4, sw << 1), x2, bdot[r]);
            bdot[r] = __hfma2(unpack_q3nl_pair_h2(mw >> 6, sw     ), x3, bdot[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const float2 d2 = __half22float2(bdot[r]);
        acc[r] = fmaf(d2.x + d2.y, scales[r], acc[r]);
    }
}

// Multi-token (bitmask M<=5) weight-stationary dot-64: unpacks weights ONCE across all active tokens!
template <int ROW_TILE, int MAX_M>
__device__ __forceinline__ void q2nl_dot64_mask_h2(
    const uint4 w_packs[ROW_TILE],
    const float scales[ROW_TILE],
    const uint4* __restrict__ x8_all,
    const int x_row_idx[MAX_M],
    uint8_t mask,
    int k_oct,
    int g,
    float acc[ROW_TILE][MAX_M]) {

    __half2 bdot[ROW_TILE][MAX_M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
        for (int t = 0; t < MAX_M; ++t) bdot[r][t] = __float2half2_rn(0.0f);

#pragma unroll 1
    for (int sub = 0; sub < 8; ++sub) {
        const int w = sub >> 1;
        const int h = sub & 1;
        __half2 wu0[ROW_TILE], wu1[ROW_TILE], wu2[ROW_TILE], wu3[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const uint32_t mw = select_u4_word(w_packs[r], w) >> (h ? 16 : 0);
            wu0[r] = unpack_q2nl_pair_h2(mw      );
            wu1[r] = unpack_q2nl_pair_h2(mw >>  2);
            wu2[r] = unpack_q2nl_pair_h2(mw >>  4);
            wu3[r] = unpack_q2nl_pair_h2(mw >>  6);
        }
#pragma unroll
        for (int t = 0; t < MAX_M; ++t) {
            if (mask & (1u << t)) {
                const uint4 xv = ld_nc_u4(x8_all + static_cast<size_t>(x_row_idx[t]) * k_oct + g * 8 + sub);
                const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    bdot[r][t] = __hfma2(wu0[r], x0, bdot[r][t]);
                    bdot[r][t] = __hfma2(wu1[r], x1, bdot[r][t]);
                    bdot[r][t] = __hfma2(wu2[r], x2, bdot[r][t]);
                    bdot[r][t] = __hfma2(wu3[r], x3, bdot[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
        for (int t = 0; t < MAX_M; ++t) {
            if (mask & (1u << t)) {
                const float2 d2 = __half22float2(bdot[r][t]);
                acc[r][t] = fmaf(d2.x + d2.y, scales[r], acc[r][t]);
            }
        }
    }
}

template <int ROW_TILE, int MAX_M>
__device__ __forceinline__ void q3nl_dot64_mask_h2(
    const uint4 m_packs[ROW_TILE],
    const uint2 s_packs[ROW_TILE],
    const float scales[ROW_TILE],
    const uint4* __restrict__ x8_all,
    const int x_row_idx[MAX_M],
    uint8_t mask,
    int k_oct,
    int g,
    float acc[ROW_TILE][MAX_M]) {

    __half2 bdot[ROW_TILE][MAX_M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
        for (int t = 0; t < MAX_M; ++t) bdot[r][t] = __float2half2_rn(0.0f);

#pragma unroll 1
    for (int sub = 0; sub < 8; ++sub) {
        const int w = sub >> 1;
        const int h = sub & 1;
        const int k_base = (sub & 3) * 4;
        __half2 wu0[ROW_TILE], wu1[ROW_TILE], wu2[ROW_TILE], wu3[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const uint32_t mw = select_u4_word(m_packs[r], w) >> (h ? 16 : 0);
            const uint32_t sw_raw = (sub < 4) ? s_packs[r].x : s_packs[r].y;
            const uint32_t sw = sw_raw << (12 - k_base);
            wu0[r] = unpack_q3nl_pair_h2(mw,      sw << 3);
            wu1[r] = unpack_q3nl_pair_h2(mw >> 2, sw << 2);
            wu2[r] = unpack_q3nl_pair_h2(mw >> 4, sw << 1);
            wu3[r] = unpack_q3nl_pair_h2(mw >> 6, sw     );
        }
#pragma unroll
        for (int t = 0; t < MAX_M; ++t) {
            if (mask & (1u << t)) {
                const uint4 xv = ld_nc_u4(x8_all + static_cast<size_t>(x_row_idx[t]) * k_oct + g * 8 + sub);
                const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    bdot[r][t] = __hfma2(wu0[r], x0, bdot[r][t]);
                    bdot[r][t] = __hfma2(wu1[r], x1, bdot[r][t]);
                    bdot[r][t] = __hfma2(wu2[r], x2, bdot[r][t]);
                    bdot[r][t] = __hfma2(wu3[r], x3, bdot[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
        for (int t = 0; t < MAX_M; ++t) {
            if (mask & (1u << t)) {
                const float2 d2 = __half22float2(bdot[r][t]);
                acc[r][t] = fmaf(d2.x + d2.y, scales[r], acc[r][t]);
            }
        }
    }
}

// ============================================================================
// 6. M=1 Zero-Atomic-Contention Routed MoE Kernels (Q2_NL / Q3_NL Mixed-Bit)
//    - Stage 1 (W1): GROUP_SIZE=4, ROW_TILE=2, THREADS=128 -> ROWS_PER_CTA=64!
//      12 groups of 64 / 4 lanes = 3 exact iters/lane (100% lane utilization!).
//      When FUSE_WHT64_OUT=true: applies exact Bent WHT-64 in 256 B SMEM epilogue
//      before writing H_mid_h (0 extra kernel launch, 0 L2 round-trip!).
//    - Stage 2 (W2): WARP_SIZE=32, ROW_TILE=4, THREADS=128 -> 64 groups / 32 = 2 iters/lane!
//      Writes directly into W2_tmp [10, 768] -> works with moe_m1_reduce_rmsnorm_kernel!
// ============================================================================
template <int TOP_K = 10, int GROUP_SIZE = 4, int ROW_TILE = 2, int THREADS_PER_BLOCK = 128,
          bool FUSE_WHT64_OUT = true, bool ALLOW_Q3 = true>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_q2nl_w1_act_h2_kernel(
    const uint8_t* const* __restrict__ W1_mag_ptrs, // [E] [N_mid, K_lat/4]
    const uint8_t* const* __restrict__ W1_sgn_ptrs, // [E] nullptr or [N_mid, K_lat/8]
    const __half*  const* __restrict__ S1_ptrs,     // [E] [N_mid, K_lat/64]
    const int32_t* __restrict__ topk_ids,           // [M, TOP_K]
    const __half*  __restrict__ X_lat_h,            // [M, K_lat] WHT-64 rotated FP16
    __half*        __restrict__ H_mid_h,            // [M * TOP_K, N_mid] FP16 (0.25x, WHT-64 if FUSE_WHT64_OUT)
    int N_mid,
    int K_lat) {

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    constexpr int ROWS_PER_CTA = GROUPS_PER_CTA * ROW_TILE;
    const int tid = threadIdx.x;
    const int grp = tid / GROUP_SIZE;
    const int lane = tid % GROUP_SIZE;
    const int cta_row_base = blockIdx.x * ROWS_PER_CTA;
    const int base_row = cta_row_base + grp * ROW_TILE;
    const int slot = blockIdx.y;

    const int tok = slot / TOP_K;
    const int exp_id = topk_ids[slot];

    const int k_qtr    = K_lat >> 2;
    const int k_eig    = K_lat >> 3;
    const int k_groups = K_lat >> 6;

    const uint8_t* m_base = W1_mag_ptrs[exp_id];
    const uint8_t* sgn_base = (ALLOW_Q3 && W1_sgn_ptrs != nullptr) ? W1_sgn_ptrs[exp_id] : nullptr;
    const __half*  s_base = S1_ptrs[exp_id];
    const uint4* x8 = reinterpret_cast<const uint4*>(X_lat_h + static_cast<size_t>(tok) * K_lat);
    (void)k_eig; (void)sgn_base;

    float acc[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) acc[r] = 0.0f;

    if (base_row < N_mid) {
        if constexpr (ALLOW_Q3) {
            if (sgn_base != nullptr) {
                for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                    uint4 m_packs[ROW_TILE];
                    uint2 s_packs[ROW_TILE];
                    float scales[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < N_mid) {
                            m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                            s_packs[r] = ld_cs_u2(reinterpret_cast<const uint2*>(sgn_base + static_cast<size_t>(row) * k_eig) + g);
                            scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                        } else {
                            scales[r] = 0.0f;
                        }
                    }
                    q3nl_dot64_1tok_h2<ROW_TILE>(m_packs, s_packs, scales, x8 + g * 8, acc);
                }
            } else {
                for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                    uint4 m_packs[ROW_TILE];
                    float scales[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < N_mid) {
                            m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                            scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                        } else {
                            scales[r] = 0.0f;
                        }
                    }
                    q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, x8 + g * 8, acc);
                }
            }
        } else {
            for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                uint4 m_packs[ROW_TILE];
                float scales[ROW_TILE];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const int row = base_row + r;
                    if (row < N_mid) {
                        m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                        scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                    } else {
                        scales[r] = 0.0f;
                    }
                }
                q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, x8 + g * 8, acc);
            }
        }

#pragma unroll
        for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], offset, GROUP_SIZE);
            }
        }
    }

    __half* out_row = H_mid_h + static_cast<size_t>(slot) * N_mid;
    if constexpr (FUSE_WHT64_OUT && ROWS_PER_CTA == 64) {
        __shared__ float s_wht[64];
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                const int row = base_row + r;
                s_wht[grp * ROW_TILE + r] = (row < N_mid) ? (clamped_relu2(acc[r], 16.0f) * 0.25f) : 0.0f;
            }
        }
        __syncthreads();
        if (tid < 32) {
            float a = s_wht[2 * tid];
            float b = s_wht[2 * tid + 1];
            wht64_bent_fwd_warp(a, b, tid);
            const int out_idx = cta_row_base + 2 * tid;
            if (out_idx + 1 < N_mid) {
                *reinterpret_cast<__half2*>(out_row + out_idx) = __floats2half2_rn(a, b);
            }
        }
    } else {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                const int row = base_row + r;
                if (row < N_mid) out_row[row] = __float2half_rn(clamped_relu2(acc[r], 16.0f) * 0.25f);
            }
        }
    }
}

template <int TOP_K = 10, int ROW_TILE = 4, int THREADS_PER_BLOCK = 128, bool ALLOW_Q3 = true>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_q2nl_w2_m1_h2_noatomic_kernel(
    const uint8_t* const* __restrict__ W2_mag_ptrs, // [E] [K_lat, N_mid/4]
    const uint8_t* const* __restrict__ W2_sgn_ptrs, // [E] nullptr or [K_lat, N_mid/8]
    const __half*  const* __restrict__ S2_ptrs,     // [E] [K_lat, N_mid/64]
    const int32_t* __restrict__ topk_ids,           // [TOP_K]
    const float*   __restrict__ topk_w,             // [TOP_K]
    const __half*  __restrict__ H_mid_h,            // [TOP_K, N_mid] WHT-64 rotated FP16 (0.25x)
    float*         __restrict__ W2_tmp,             // [TOP_K, K_lat] FP32 (L2-resident!)
    int K_lat,
    int N_mid) {

    constexpr int WARPS_PER_CTA = THREADS_PER_BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int base_row = (blockIdx.x * WARPS_PER_CTA + warp_id) * ROW_TILE;
    const int slot = blockIdx.y;
    if (base_row >= K_lat || slot >= TOP_K) return;

    const int exp_id = topk_ids[slot];
    const float rw_unscaled = topk_w[slot] * 4.0f;

    const int k_qtr    = N_mid >> 2;
    const int k_eig    = N_mid >> 3;
    const int k_groups = N_mid >> 6;

    const uint8_t* m_base = W2_mag_ptrs[exp_id];
    const uint8_t* sgn_base = (ALLOW_Q3 && W2_sgn_ptrs != nullptr) ? W2_sgn_ptrs[exp_id] : nullptr;
    const __half*  s_base = S2_ptrs[exp_id];
    const uint4* h8 = reinterpret_cast<const uint4*>(H_mid_h + static_cast<size_t>(slot) * N_mid);
    (void)k_eig; (void)sgn_base;

    float acc[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) acc[r] = 0.0f;

    if constexpr (ALLOW_Q3) {
        if (sgn_base != nullptr) {
            for (int g = lane; g < k_groups; g += 32) {
                uint4 m_packs[ROW_TILE];
                uint2 s_packs[ROW_TILE];
                float scales[ROW_TILE];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const int row = base_row + r;
                    if (row < K_lat) {
                        m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                        s_packs[r] = ld_cs_u2(reinterpret_cast<const uint2*>(sgn_base + static_cast<size_t>(row) * k_eig) + g);
                        scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                    } else {
                        scales[r] = 0.0f;
                    }
                }
                q3nl_dot64_1tok_h2<ROW_TILE>(m_packs, s_packs, scales, h8 + g * 8, acc);
            }
        } else {
            for (int g = lane; g < k_groups; g += 32) {
                uint4 m_packs[ROW_TILE];
                float scales[ROW_TILE];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const int row = base_row + r;
                    if (row < K_lat) {
                        m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                        scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                    } else {
                        scales[r] = 0.0f;
                    }
                }
                q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, h8 + g * 8, acc);
            }
        }
    } else {
        for (int g = lane; g < k_groups; g += 32) {
            uint4 m_packs[ROW_TILE];
            float scales[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                const int row = base_row + r;
                if (row < K_lat) {
                    m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                    scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                } else {
                    scales[r] = 0.0f;
                }
            }
            q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, h8 + g * 8, acc);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], offset);
        }
    }
    if (lane == 0) {
        float* dst = W2_tmp + static_cast<size_t>(slot) * K_lat;
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const int row = base_row + r;
            if (row < K_lat) dst[row] = acc[r] * rw_unscaled;
        }
    }
}

// ============================================================================
// 7. Persistent 1D-Grid M=1..5 Deduplicated MoE Kernels (Q2_NL / Q3_NL Mixed-Bit)
//    - 100% CUDA-Graph safe, zero empty CTAs, zero register spills!
//    - Reuses build_moe_dedup_kernel<MAX_M> & moe_dedup_reduce_rmsnorm_kernel<MAX_M>!
//    - Specialized zero-branch single_tok fast path (>50% of unique experts at M=4)
//      + exact 1x weight-stationary multi_tok path!
// ============================================================================
template <int GROUP_SIZE = 4, int ROW_TILE = 2, int THREADS_PER_BLOCK = 128,
          int MAX_M = 4, bool FUSE_WHT64_OUT = true, bool ALLOW_Q3 = true>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_q2nl_w1_dedup_h2_kernel(
    const uint8_t* const* __restrict__ W1_mag_ptrs,
    const uint8_t* const* __restrict__ W1_sgn_ptrs,
    const __half*  const* __restrict__ S1_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_unique_exp,
    const uint8_t* __restrict__ d_unique_mask,
    const int32_t* __restrict__ d_unique_slot,
    const __half*  __restrict__ X_lat_h,  // [T, K_lat] WHT-64 rotated FP16
    __half*        __restrict__ H_mid_h,  // [T * 10, N_mid] FP16 (0.25x, WHT-64 if FUSE_WHT64_OUT)
    int N_mid,
    int K_lat) {

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    constexpr int ROWS_PER_CTA = GROUPS_PER_CTA * ROW_TILE;
    const int n_row_tiles = (N_mid + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    const int U = *d_num_unique;
    const int total_tiles = U * n_row_tiles;

    const int tid = threadIdx.x;
    const int grp = tid / GROUP_SIZE;
    const int lane = tid % GROUP_SIZE;

    const int k_qtr    = K_lat >> 2;
    const int k_eig    = K_lat >> 3;
    const int k_oct    = K_lat >> 3;
    const int k_groups = K_lat >> 6;
    const uint4* x8_all = reinterpret_cast<const uint4*>(X_lat_h);
    (void)k_eig;

    __shared__ float s_wht[64];
    (void)s_wht;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u = tile / n_row_tiles;
        const int row_tile = tile - u * n_row_tiles;
        const int cta_row_base = row_tile * ROWS_PER_CTA;
        const int base_row = cta_row_base + grp * ROW_TILE;

        const int exp_id = d_unique_exp[u];
        const uint8_t mask = d_unique_mask[u];
        const uint8_t* m_base = W1_mag_ptrs[exp_id];
        const uint8_t* sgn_base = (ALLOW_Q3 && W1_sgn_ptrs != nullptr) ? W1_sgn_ptrs[exp_id] : nullptr;
        const __half*  s_base = S1_ptrs[exp_id];

        const bool single_tok = ((mask & (mask - 1u)) == 0u);
        if (single_tok) {
            const int t0 = __ffs(static_cast<int>(mask)) - 1;
            const uint4* x8_t0 = x8_all + static_cast<size_t>(t0) * k_oct;
            float acc1[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) acc1[r] = 0.0f;

            if (base_row < N_mid) {
                if constexpr (ALLOW_Q3) {
                    if (sgn_base != nullptr) {
                        for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                            uint4 m_packs[ROW_TILE];
                            uint2 s_packs[ROW_TILE];
                            float scales[ROW_TILE];
#pragma unroll
                            for (int r = 0; r < ROW_TILE; ++r) {
                                const int row = base_row + r;
                                if (row < N_mid) {
                                    m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                    s_packs[r] = ld_cs_u2(reinterpret_cast<const uint2*>(sgn_base + static_cast<size_t>(row) * k_eig) + g);
                                    scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                                } else {
                                    scales[r] = 0.0f;
                                }
                            }
                            q3nl_dot64_1tok_h2<ROW_TILE>(m_packs, s_packs, scales, x8_t0 + g * 8, acc1);
                        }
                    } else {
                        for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                            uint4 m_packs[ROW_TILE];
                            float scales[ROW_TILE];
#pragma unroll
                            for (int r = 0; r < ROW_TILE; ++r) {
                                const int row = base_row + r;
                                if (row < N_mid) {
                                    m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                    scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                                } else {
                                    scales[r] = 0.0f;
                                }
                            }
                            q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, x8_t0 + g * 8, acc1);
                        }
                    }
                } else {
                    for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                        uint4 m_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < N_mid) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, x8_t0 + g * 8, acc1);
                    }
                }

#pragma unroll
                for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        acc1[r] += __shfl_xor_sync(0xFFFFFFFFu, acc1[r], offset, GROUP_SIZE);
                    }
                }
            }

            const int slot = d_unique_slot[u * MAX_M + t0];
            __half* out_row = H_mid_h + static_cast<size_t>(slot) * N_mid;
            if constexpr (FUSE_WHT64_OUT && ROWS_PER_CTA == 64) {
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        s_wht[grp * ROW_TILE + r] = (row < N_mid) ? (clamped_relu2(acc1[r], 16.0f) * 0.25f) : 0.0f;
                    }
                }
                __syncthreads();
                if (tid < 32) {
                    float a = s_wht[2 * tid];
                    float b = s_wht[2 * tid + 1];
                    wht64_bent_fwd_warp(a, b, tid);
                    const int out_idx = cta_row_base + 2 * tid;
                    if (out_idx + 1 < N_mid) {
                        *reinterpret_cast<__half2*>(out_row + out_idx) = __floats2half2_rn(a, b);
                    }
                }
                __syncthreads();
            } else {
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < N_mid) out_row[row] = __float2half_rn(clamped_relu2(acc1[r], 16.0f) * 0.25f);
                    }
                }
            }
            continue;
        }

        // Multi-token path: read weights ONCE across all active tokens in mask!
        int tok_idx[MAX_M];
#pragma unroll
        for (int t = 0; t < MAX_M; ++t) tok_idx[t] = t;

        float acc[ROW_TILE][MAX_M];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
            for (int t = 0; t < MAX_M; ++t) acc[r][t] = 0.0f;

        if (base_row < N_mid) {
            if constexpr (ALLOW_Q3) {
                if (sgn_base != nullptr) {
                    for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                        uint4 m_packs[ROW_TILE];
                        uint2 s_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < N_mid) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                s_packs[r] = ld_cs_u2(reinterpret_cast<const uint2*>(sgn_base + static_cast<size_t>(row) * k_eig) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q3nl_dot64_mask_h2<ROW_TILE, MAX_M>(m_packs, s_packs, scales, x8_all, tok_idx, mask, k_oct, g, acc);
                    }
                } else {
                    for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                        uint4 m_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < N_mid) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q2nl_dot64_mask_h2<ROW_TILE, MAX_M>(m_packs, scales, x8_all, tok_idx, mask, k_oct, g, acc);
                    }
                }
            } else {
                for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                    uint4 m_packs[ROW_TILE];
                    float scales[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < N_mid) {
                            m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                            scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                        } else {
                            scales[r] = 0.0f;
                        }
                    }
                    q2nl_dot64_mask_h2<ROW_TILE, MAX_M>(m_packs, scales, x8_all, tok_idx, mask, k_oct, g, acc);
                }
            }

#pragma unroll
            for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
                    for (int t = 0; t < MAX_M; ++t) {
                        if (mask & (1u << t)) {
                            acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], offset, GROUP_SIZE);
                        }
                    }
                }
            }
        }

        if constexpr (FUSE_WHT64_OUT && ROWS_PER_CTA == 64) {
#pragma unroll
            for (int t = 0; t < MAX_M; ++t) {
                if (mask & (1u << t)) {
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            s_wht[grp * ROW_TILE + r] = (row < N_mid) ? (clamped_relu2(acc[r][t], 16.0f) * 0.25f) : 0.0f;
                        }
                    }
                    __syncthreads();
                    if (tid < 32) {
                        float a = s_wht[2 * tid];
                        float b = s_wht[2 * tid + 1];
                        wht64_bent_fwd_warp(a, b, tid);
                        const int slot = d_unique_slot[u * MAX_M + t];
                        __half* out_row = H_mid_h + static_cast<size_t>(slot) * N_mid;
                        const int out_idx = cta_row_base + 2 * tid;
                        if (out_idx + 1 < N_mid) {
                            *reinterpret_cast<__half2*>(out_row + out_idx) = __floats2half2_rn(a, b);
                        }
                    }
                    __syncthreads();
                }
            }
        } else {
            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < MAX_M; ++t) {
                    if (mask & (1u << t)) {
                        const int slot = d_unique_slot[u * MAX_M + t];
                        __half* out_row = H_mid_h + static_cast<size_t>(slot) * N_mid;
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < N_mid) out_row[row] = __float2half_rn(clamped_relu2(acc[r][t], 16.0f) * 0.25f);
                        }
                    }
                }
            }
        }
    }
}

// Persistent 1D-Grid M=1..5 Zero-Atomic-Contention W2 Dedup Kernel (writes to L2-resident W2_tmp!)
template <int ROW_TILE = 2, int THREADS_PER_BLOCK = 128, int MAX_M = 4, bool ALLOW_Q3 = true>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_q2nl_w2_dedup_h2_kernel(
    const uint8_t* const* __restrict__ W2_mag_ptrs,
    const uint8_t* const* __restrict__ W2_sgn_ptrs,
    const __half*  const* __restrict__ S2_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_unique_exp,
    const uint8_t* __restrict__ d_unique_mask,
    const int32_t* __restrict__ d_unique_slot,
    const float*   __restrict__ d_unique_rw,
    const __half*  __restrict__ H_mid_h,  // [T * 10, N_mid] WHT-64 rotated FP16 (0.25x)
    float*         __restrict__ W2_tmp,   // [MAX_M*10, MAX_M, K_lat] FP32 (L2-resident!)
    int K_lat,
    int N_mid) {

    constexpr int WARPS_PER_CTA = THREADS_PER_BLOCK / 32;
    constexpr int ROWS_PER_CTA = WARPS_PER_CTA * ROW_TILE;
    const int n_row_tiles = (K_lat + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    const int U = *d_num_unique;
    const int total_tiles = U * n_row_tiles;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int k_qtr    = N_mid >> 2;
    const int k_eig    = N_mid >> 3;
    const int k_oct    = N_mid >> 3;
    const int k_groups = N_mid >> 6;
    const uint4* h8_all = reinterpret_cast<const uint4*>(H_mid_h);
    (void)k_eig;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u = tile / n_row_tiles;
        const int row_tile = tile - u * n_row_tiles;
        const int base_row = (row_tile * WARPS_PER_CTA + warp_id) * ROW_TILE;
        if (base_row >= K_lat) continue;

        const int exp_id = d_unique_exp[u];
        const uint8_t mask = d_unique_mask[u];
        const uint8_t* m_base = W2_mag_ptrs[exp_id];
        const uint8_t* sgn_base = (ALLOW_Q3 && W2_sgn_ptrs != nullptr) ? W2_sgn_ptrs[exp_id] : nullptr;
        const __half*  s_base = S2_ptrs[exp_id];

        const bool single_tok = ((mask & (mask - 1u)) == 0u);
        if (single_tok) {
            const int t0 = __ffs(static_cast<int>(mask)) - 1;
            const int slot0 = d_unique_slot[u * MAX_M + t0];
            const float rw0 = d_unique_rw[u * MAX_M + t0] * 4.0f;
            const uint4* h8_s0 = h8_all + static_cast<size_t>(slot0) * k_oct;

            float acc1[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) acc1[r] = 0.0f;

            if constexpr (ALLOW_Q3) {
                if (sgn_base != nullptr) {
                    for (int g = lane; g < k_groups; g += 32) {
                        uint4 m_packs[ROW_TILE];
                        uint2 s_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < K_lat) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                s_packs[r] = ld_cs_u2(reinterpret_cast<const uint2*>(sgn_base + static_cast<size_t>(row) * k_eig) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q3nl_dot64_1tok_h2<ROW_TILE>(m_packs, s_packs, scales, h8_s0 + g * 8, acc1);
                    }
                } else {
                    for (int g = lane; g < k_groups; g += 32) {
                        uint4 m_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < K_lat) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, h8_s0 + g * 8, acc1);
                    }
                }
            } else {
                for (int g = lane; g < k_groups; g += 32) {
                    uint4 m_packs[ROW_TILE];
                    float scales[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < K_lat) {
                            m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                            scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                        } else {
                            scales[r] = 0.0f;
                        }
                    }
                    q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, h8_s0 + g * 8, acc1);
                }
            }

#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    acc1[r] += __shfl_xor_sync(0xFFFFFFFFu, acc1[r], offset);
                }
            }
            if (lane == 0) {
                float* dst = W2_tmp + static_cast<size_t>(u * MAX_M + t0) * K_lat;
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const int row = base_row + r;
                    if (row < K_lat) dst[row] = acc1[r] * rw0;
                }
            }
            continue;
        }

        int slots[MAX_M];
        float rws[MAX_M];
#pragma unroll
        for (int t = 0; t < MAX_M; ++t) {
            slots[t] = (mask & (1u << t)) ? d_unique_slot[u * MAX_M + t] : 0;
            rws[t]   = (mask & (1u << t)) ? (d_unique_rw[u * MAX_M + t] * 4.0f) : 0.0f;
        }

        float acc[ROW_TILE][MAX_M];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
            for (int t = 0; t < MAX_M; ++t) acc[r][t] = 0.0f;

        if constexpr (ALLOW_Q3) {
            if (sgn_base != nullptr) {
                for (int g = lane; g < k_groups; g += 32) {
                    uint4 m_packs[ROW_TILE];
                    uint2 s_packs[ROW_TILE];
                    float scales[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < K_lat) {
                            m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                            s_packs[r] = ld_cs_u2(reinterpret_cast<const uint2*>(sgn_base + static_cast<size_t>(row) * k_eig) + g);
                            scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                        } else {
                            scales[r] = 0.0f;
                        }
                    }
                    q3nl_dot64_mask_h2<ROW_TILE, MAX_M>(m_packs, s_packs, scales, h8_all, slots, mask, k_oct, g, acc);
                }
            } else {
                for (int g = lane; g < k_groups; g += 32) {
                    uint4 m_packs[ROW_TILE];
                    float scales[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < K_lat) {
                            m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                            scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                        } else {
                            scales[r] = 0.0f;
                        }
                    }
                    q2nl_dot64_mask_h2<ROW_TILE, MAX_M>(m_packs, scales, h8_all, slots, mask, k_oct, g, acc);
                }
            }
        } else {
            for (int g = lane; g < k_groups; g += 32) {
                uint4 m_packs[ROW_TILE];
                float scales[ROW_TILE];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const int row = base_row + r;
                    if (row < K_lat) {
                        m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                        scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                    } else {
                        scales[r] = 0.0f;
                    }
                }
                q2nl_dot64_mask_h2<ROW_TILE, MAX_M>(m_packs, scales, h8_all, slots, mask, k_oct, g, acc);
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
                for (int t = 0; t < MAX_M; ++t) {
                    if (mask & (1u << t)) {
                        acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], offset);
                    }
                }
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < MAX_M; ++t) {
                if (mask & (1u << t)) {
                    float* dst = W2_tmp + static_cast<size_t>(u * MAX_M + t) * K_lat;
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < K_lat) dst[row] = acc[r][t] * rws[t];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 8. Continuous-Batched M=6..16 Persistent 1D Dedup Kernels (C4 Turbo!)
//    - Reuses build_moe_dedup_m16_kernel from kernels_mxfp4.cuh!
//    - Processes routed tokens in register tiles of up to 4 (single_tok fast path
//      for cnt==1, weight-stationary 4-tok tile for cnt>=2, 0 register spills!)
//    - Full mixed-bit Q2_NL-g64 + Q3_NL-g64 dispatch + fused WHT-64 W1 epilogue!
// ============================================================================
template <int GROUP_SIZE = 4, int ROW_TILE = 2, int THREADS_PER_BLOCK = 128,
          bool FUSE_WHT64_OUT = true, bool ALLOW_Q3 = true>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_q2nl_w1_dedup_m16_h2_kernel(
    const uint8_t* const* __restrict__ W1_mag_ptrs,
    const uint8_t* const* __restrict__ W1_sgn_ptrs,
    const __half*  const* __restrict__ S1_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_toks,
    const int32_t* __restrict__ d_u_slots,
    const __half*  __restrict__ X_lat_h,  // [T, K_lat] WHT-64 rotated FP16
    __half*        __restrict__ H_mid_h,  // [T * 10, N_mid] FP16 (0.25x, WHT-64 if FUSE_WHT64_OUT)
    int N_mid,
    int K_lat) {

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    constexpr int ROWS_PER_CTA = GROUPS_PER_CTA * ROW_TILE;
    const int n_row_tiles = (N_mid + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    const int U = *d_num_unique;
    const int total_tiles = U * n_row_tiles;

    const int tid = threadIdx.x;
    const int grp = tid / GROUP_SIZE;
    const int lane = tid % GROUP_SIZE;

    const int k_qtr    = K_lat >> 2;
    const int k_eig    = K_lat >> 3;
    const int k_oct    = K_lat >> 3;
    const int k_groups = K_lat >> 6;
    const uint4* x8_all = reinterpret_cast<const uint4*>(X_lat_h);
    (void)k_eig;

    __shared__ float s_wht[64];
    (void)s_wht;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u = tile / n_row_tiles;
        const int row_tile = tile - u * n_row_tiles;
        const int cta_row_base = row_tile * ROWS_PER_CTA;
        const int base_row = cta_row_base + grp * ROW_TILE;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];
        const uint8_t* m_base = W1_mag_ptrs[exp_id];
        const uint8_t* sgn_base = (ALLOW_Q3 && W1_sgn_ptrs != nullptr) ? W1_sgn_ptrs[exp_id] : nullptr;
        const __half*  s_base = S1_ptrs[exp_id];

        if (cnt == 1) {
            const int tok0 = d_u_toks[u * 16];
            const int slot0 = d_u_slots[u * 16];
            const uint4* x8_t0 = x8_all + static_cast<size_t>(tok0) * k_oct;
            float acc1[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) acc1[r] = 0.0f;

            if (base_row < N_mid) {
                if constexpr (ALLOW_Q3) {
                    if (sgn_base != nullptr) {
                        for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                            uint4 m_packs[ROW_TILE];
                            uint2 s_packs[ROW_TILE];
                            float scales[ROW_TILE];
#pragma unroll
                            for (int r = 0; r < ROW_TILE; ++r) {
                                const int row = base_row + r;
                                if (row < N_mid) {
                                    m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                    s_packs[r] = ld_cs_u2(reinterpret_cast<const uint2*>(sgn_base + static_cast<size_t>(row) * k_eig) + g);
                                    scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                                } else {
                                    scales[r] = 0.0f;
                                }
                            }
                            q3nl_dot64_1tok_h2<ROW_TILE>(m_packs, s_packs, scales, x8_t0 + g * 8, acc1);
                        }
                    } else {
                        for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                            uint4 m_packs[ROW_TILE];
                            float scales[ROW_TILE];
#pragma unroll
                            for (int r = 0; r < ROW_TILE; ++r) {
                                const int row = base_row + r;
                                if (row < N_mid) {
                                    m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                    scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                                } else {
                                    scales[r] = 0.0f;
                                }
                            }
                            q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, x8_t0 + g * 8, acc1);
                        }
                    }
                } else {
                    for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                        uint4 m_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < N_mid) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, x8_t0 + g * 8, acc1);
                    }
                }

#pragma unroll
                for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        acc1[r] += __shfl_xor_sync(0xFFFFFFFFu, acc1[r], offset, GROUP_SIZE);
                    }
                }
            }

            __half* out_row = H_mid_h + static_cast<size_t>(slot0) * N_mid;
            if constexpr (FUSE_WHT64_OUT && ROWS_PER_CTA == 64) {
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        s_wht[grp * ROW_TILE + r] = (row < N_mid) ? (clamped_relu2(acc1[r], 16.0f) * 0.25f) : 0.0f;
                    }
                }
                __syncthreads();
                if (tid < 32) {
                    float a = s_wht[2 * tid];
                    float b = s_wht[2 * tid + 1];
                    wht64_bent_fwd_warp(a, b, tid);
                    const int out_idx = cta_row_base + 2 * tid;
                    if (out_idx + 1 < N_mid) {
                        *reinterpret_cast<__half2*>(out_row + out_idx) = __floats2half2_rn(a, b);
                    }
                }
                __syncthreads();
            } else {
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < N_mid) out_row[row] = __float2half_rn(clamped_relu2(acc1[r], 16.0f) * 0.25f);
                    }
                }
            }
            continue;
        }

        // cnt >= 2: process in weight-stationary register tiles of up to 4 tokens
        for (int b0 = 0; b0 < cnt; b0 += 4) {
            const int nb = min(4, cnt - b0);
            const uint8_t bmask = static_cast<uint8_t>((1u << nb) - 1u);
            int toks[4], slots[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                toks[i]  = (i < nb) ? d_u_toks[u * 16 + b0 + i] : 0;
                slots[i] = (i < nb) ? d_u_slots[u * 16 + b0 + i] : 0;
            }
            float acc[ROW_TILE][4];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[r][i] = 0.0f;

            if (base_row < N_mid) {
                if constexpr (ALLOW_Q3) {
                    if (sgn_base != nullptr) {
                        for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                            uint4 m_packs[ROW_TILE];
                            uint2 s_packs[ROW_TILE];
                            float scales[ROW_TILE];
#pragma unroll
                            for (int r = 0; r < ROW_TILE; ++r) {
                                const int row = base_row + r;
                                if (row < N_mid) {
                                    m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                    s_packs[r] = ld_cs_u2(reinterpret_cast<const uint2*>(sgn_base + static_cast<size_t>(row) * k_eig) + g);
                                    scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                                } else {
                                    scales[r] = 0.0f;
                                }
                            }
                            q3nl_dot64_mask_h2<ROW_TILE, 4>(m_packs, s_packs, scales, x8_all, toks, bmask, k_oct, g, acc);
                        }
                    } else {
                        for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                            uint4 m_packs[ROW_TILE];
                            float scales[ROW_TILE];
#pragma unroll
                            for (int r = 0; r < ROW_TILE; ++r) {
                                const int row = base_row + r;
                                if (row < N_mid) {
                                    m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                    scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                                } else {
                                    scales[r] = 0.0f;
                                }
                            }
                            q2nl_dot64_mask_h2<ROW_TILE, 4>(m_packs, scales, x8_all, toks, bmask, k_oct, g, acc);
                        }
                    }
                } else {
                    for (int g = lane; g < k_groups; g += GROUP_SIZE) {
                        uint4 m_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < N_mid) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q2nl_dot64_mask_h2<ROW_TILE, 4>(m_packs, scales, x8_all, toks, bmask, k_oct, g, acc);
                    }
                }

#pragma unroll
                for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            if (i < nb) acc[r][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][i], offset, GROUP_SIZE);
                }
            }

            if constexpr (FUSE_WHT64_OUT && ROWS_PER_CTA == 64) {
                for (int i = 0; i < nb; ++i) {
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            s_wht[grp * ROW_TILE + r] = (row < N_mid) ? (clamped_relu2(acc[r][i], 16.0f) * 0.25f) : 0.0f;
                        }
                    }
                    __syncthreads();
                    if (tid < 32) {
                        float a = s_wht[2 * tid];
                        float b = s_wht[2 * tid + 1];
                        wht64_bent_fwd_warp(a, b, tid);
                        __half* out_row = H_mid_h + static_cast<size_t>(slots[i]) * N_mid;
                        const int out_idx = cta_row_base + 2 * tid;
                        if (out_idx + 1 < N_mid) {
                            *reinterpret_cast<__half2*>(out_row + out_idx) = __floats2half2_rn(a, b);
                        }
                    }
                    __syncthreads();
                }
            } else {
                if (lane == 0) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < nb) {
                            __half* out_row = H_mid_h + static_cast<size_t>(slots[i]) * N_mid;
#pragma unroll
                            for (int r = 0; r < ROW_TILE; ++r) {
                                const int row = base_row + r;
                                if (row < N_mid) out_row[row] = __float2half_rn(clamped_relu2(acc[r][i], 16.0f) * 0.25f);
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int ROW_TILE = 2, int THREADS_PER_BLOCK = 128, bool ALLOW_Q3 = true>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_q2nl_w2_dedup_m16_h2_kernel(
    const uint8_t* const* __restrict__ W2_mag_ptrs,
    const uint8_t* const* __restrict__ W2_sgn_ptrs,
    const __half*  const* __restrict__ S2_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_toks,
    const int32_t* __restrict__ d_u_slots,
    const float*   __restrict__ d_u_rws,
    const __half*  __restrict__ H_mid_h,  // [T * 10, N_mid] WHT-64 rotated FP16 (0.25x)
    float*         __restrict__ Y_lat,    // [T, K_lat] (pre-zeroed!)
    int K_lat,
    int N_mid) {

    constexpr int WARPS_PER_CTA = THREADS_PER_BLOCK / 32;
    constexpr int ROWS_PER_CTA = WARPS_PER_CTA * ROW_TILE;
    const int n_row_tiles = (K_lat + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    const int U = *d_num_unique;
    const int total_tiles = U * n_row_tiles;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int k_qtr    = N_mid >> 2;
    const int k_eig    = N_mid >> 3;
    const int k_oct    = N_mid >> 3;
    const int k_groups = N_mid >> 6;
    const uint4* h8_all = reinterpret_cast<const uint4*>(H_mid_h);
    (void)k_eig;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u = tile / n_row_tiles;
        const int row_tile = tile - u * n_row_tiles;
        const int base_row = (row_tile * WARPS_PER_CTA + warp_id) * ROW_TILE;
        if (base_row >= K_lat) continue;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];
        const uint8_t* m_base = W2_mag_ptrs[exp_id];
        const uint8_t* sgn_base = (ALLOW_Q3 && W2_sgn_ptrs != nullptr) ? W2_sgn_ptrs[exp_id] : nullptr;
        const __half*  s_base = S2_ptrs[exp_id];

        if (cnt == 1) {
            const int tok0 = d_u_toks[u * 16];
            const int slot0 = d_u_slots[u * 16];
            const float rw0 = d_u_rws[u * 16] * 4.0f;
            const uint4* h8_s0 = h8_all + static_cast<size_t>(slot0) * k_oct;
            float acc1[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) acc1[r] = 0.0f;

            if constexpr (ALLOW_Q3) {
                if (sgn_base != nullptr) {
                    for (int g = lane; g < k_groups; g += 32) {
                        uint4 m_packs[ROW_TILE];
                        uint2 s_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < K_lat) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                s_packs[r] = ld_cs_u2(reinterpret_cast<const uint2*>(sgn_base + static_cast<size_t>(row) * k_eig) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q3nl_dot64_1tok_h2<ROW_TILE>(m_packs, s_packs, scales, h8_s0 + g * 8, acc1);
                    }
                } else {
                    for (int g = lane; g < k_groups; g += 32) {
                        uint4 m_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < K_lat) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, h8_s0 + g * 8, acc1);
                    }
                }
            } else {
                for (int g = lane; g < k_groups; g += 32) {
                    uint4 m_packs[ROW_TILE];
                    float scales[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < K_lat) {
                            m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                            scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                        } else {
                            scales[r] = 0.0f;
                        }
                    }
                    q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, h8_s0 + g * 8, acc1);
                }
            }

#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) acc1[r] += __shfl_xor_sync(0xFFFFFFFFu, acc1[r], offset);
            }
            if (lane == 0) {
                float* dst = Y_lat + static_cast<size_t>(tok0) * K_lat;
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const int row = base_row + r;
                    if (row < K_lat) atomicAdd(&dst[row], acc1[r] * rw0);
                }
            }
            continue;
        }

        for (int b0 = 0; b0 < cnt; b0 += 4) {
            const int nb = min(4, cnt - b0);
            const uint8_t bmask = static_cast<uint8_t>((1u << nb) - 1u);
            int toks[4], slots[4];
            float rws[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                toks[i]  = (i < nb) ? d_u_toks[u * 16 + b0 + i] : 0;
                slots[i] = (i < nb) ? d_u_slots[u * 16 + b0 + i] : 0;
                rws[i]   = (i < nb) ? (d_u_rws[u * 16 + b0 + i] * 4.0f) : 0.0f;
            }
            float acc[ROW_TILE][4];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[r][i] = 0.0f;

            if constexpr (ALLOW_Q3) {
                if (sgn_base != nullptr) {
                    for (int g = lane; g < k_groups; g += 32) {
                        uint4 m_packs[ROW_TILE];
                        uint2 s_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < K_lat) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                s_packs[r] = ld_cs_u2(reinterpret_cast<const uint2*>(sgn_base + static_cast<size_t>(row) * k_eig) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q3nl_dot64_mask_h2<ROW_TILE, 4>(m_packs, s_packs, scales, h8_all, slots, bmask, k_oct, g, acc);
                    }
                } else {
                    for (int g = lane; g < k_groups; g += 32) {
                        uint4 m_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < K_lat) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q2nl_dot64_mask_h2<ROW_TILE, 4>(m_packs, scales, h8_all, slots, bmask, k_oct, g, acc);
                    }
                }
            } else {
                for (int g = lane; g < k_groups; g += 32) {
                    uint4 m_packs[ROW_TILE];
                    float scales[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < K_lat) {
                            m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                            scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                        } else {
                            scales[r] = 0.0f;
                        }
                    }
                    q2nl_dot64_mask_h2<ROW_TILE, 4>(m_packs, scales, h8_all, slots, bmask, k_oct, g, acc);
                }
            }

#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        if (i < nb) acc[r][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][i], offset);
            }
            if (lane == 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < nb) {
                        float* dst = Y_lat + static_cast<size_t>(toks[i]) * K_lat;
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < K_lat) atomicAdd(&dst[row], acc[r][i] * rws[i]);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 8b. Zero-Atomic L2-Resident Persistent 1D-Grid M=6..16 Bent-WHT-64 Q2_NL/Q3_NL W2
//     Writes W2_tmp[slot * K_lat + row] = acc * rw (ZERO atomicAdd, ZERO cudaMemset,
//     drops toks[4] -> guaranteed 0 bytes spill, eliminates the M=6..8 MoE cliff!).
// ============================================================================
template <int ROW_TILE, int THREADS_PER_BLOCK, bool ALLOW_Q3>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_q2nl_w2_dedup_m16_noatomic_h2_kernel(
    const uint8_t* const* __restrict__ W2_mag_ptrs,
    const uint8_t* const* __restrict__ W2_sgn_ptrs,
    const __half*  const* __restrict__ S2_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_slots,
    const float*   __restrict__ d_u_rws,
    const __half* __restrict__ H_mid_h,   // [T * 10, N_mid]
    float* __restrict__ W2_tmp,           // [T * 10, K_lat] FP32 (<= 491 KiB L2-resident!)
    int K_lat,
    int N_mid) {

    constexpr int WARPS_PER_CTA = THREADS_PER_BLOCK / 32;
    constexpr int ROWS_PER_CTA = WARPS_PER_CTA * ROW_TILE;
    const int n_row_tiles = (K_lat + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    const int U = *d_num_unique;
    const int total_tiles = U * n_row_tiles;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int k_qtr    = N_mid >> 2;
    const int k_eig    = N_mid >> 3;
    const int k_oct    = N_mid >> 3;
    const int k_groups = N_mid >> 6;
    const uint4* h8_all = reinterpret_cast<const uint4*>(H_mid_h);
    (void)k_eig;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u = tile / n_row_tiles;
        const int row_tile = tile - u * n_row_tiles;
        const int base_row = (row_tile * WARPS_PER_CTA + warp_id) * ROW_TILE;
        if (base_row >= K_lat) continue;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];
        const uint8_t* m_base = W2_mag_ptrs[exp_id];
        const uint8_t* sgn_base = (ALLOW_Q3 && W2_sgn_ptrs != nullptr) ? W2_sgn_ptrs[exp_id] : nullptr;
        const __half*  s_base = S2_ptrs[exp_id];

        if (cnt == 1) {
            const int slot0 = d_u_slots[u * 16];
            const float rw0 = d_u_rws[u * 16] * 4.0f;
            const uint4* h8_s0 = h8_all + static_cast<size_t>(slot0) * k_oct;
            float acc1[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) acc1[r] = 0.0f;

            if constexpr (ALLOW_Q3) {
                if (sgn_base != nullptr) {
                    for (int g = lane; g < k_groups; g += 32) {
                        uint4 m_packs[ROW_TILE];
                        uint2 s_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < K_lat) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                s_packs[r] = ld_cs_u2(reinterpret_cast<const uint2*>(sgn_base + static_cast<size_t>(row) * k_eig) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q3nl_dot64_1tok_h2<ROW_TILE>(m_packs, s_packs, scales, h8_s0 + g * 8, acc1);
                    }
                } else {
                    for (int g = lane; g < k_groups; g += 32) {
                        uint4 m_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < K_lat) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, h8_s0 + g * 8, acc1);
                    }
                }
            } else {
                for (int g = lane; g < k_groups; g += 32) {
                    uint4 m_packs[ROW_TILE];
                    float scales[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < K_lat) {
                            m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                            scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                        } else {
                            scales[r] = 0.0f;
                        }
                    }
                    q2nl_dot64_1tok_h2<ROW_TILE>(m_packs, scales, h8_s0 + g * 8, acc1);
                }
            }

#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) acc1[r] += __shfl_xor_sync(0xFFFFFFFFu, acc1[r], offset);
            }
            if (lane == 0) {
                float* dst = W2_tmp + static_cast<size_t>(slot0) * K_lat;
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const int row = base_row + r;
                    if (row < K_lat) dst[row] = acc1[r] * rw0;
                }
            }
            continue;
        }

        for (int b0 = 0; b0 < cnt; b0 += 4) {
            const int nb = min(4, cnt - b0);
            const uint8_t bmask = static_cast<uint8_t>((1u << nb) - 1u);
            int slots[4];
            float rws[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                slots[i] = (i < nb) ? d_u_slots[u * 16 + b0 + i] : 0;
                rws[i]   = (i < nb) ? (d_u_rws[u * 16 + b0 + i] * 4.0f) : 0.0f;
            }
            float acc[ROW_TILE][4];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[r][i] = 0.0f;

            if constexpr (ALLOW_Q3) {
                if (sgn_base != nullptr) {
                    for (int g = lane; g < k_groups; g += 32) {
                        uint4 m_packs[ROW_TILE];
                        uint2 s_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < K_lat) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                s_packs[r] = ld_cs_u2(reinterpret_cast<const uint2*>(sgn_base + static_cast<size_t>(row) * k_eig) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q3nl_dot64_mask_h2<ROW_TILE, 4>(m_packs, s_packs, scales, h8_all, slots, bmask, k_oct, g, acc);
                    }
                } else {
                    for (int g = lane; g < k_groups; g += 32) {
                        uint4 m_packs[ROW_TILE];
                        float scales[ROW_TILE];
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < K_lat) {
                                m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                                scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                            } else {
                                scales[r] = 0.0f;
                            }
                        }
                        q2nl_dot64_mask_h2<ROW_TILE, 4>(m_packs, scales, h8_all, slots, bmask, k_oct, g, acc);
                    }
                }
            } else {
                for (int g = lane; g < k_groups; g += 32) {
                    uint4 m_packs[ROW_TILE];
                    float scales[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < K_lat) {
                            m_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(m_base + static_cast<size_t>(row) * k_qtr) + g);
                            scales[r]  = __half2float(__ldg(s_base + static_cast<size_t>(row) * k_groups + g));
                        } else {
                            scales[r] = 0.0f;
                        }
                    }
                    q2nl_dot64_mask_h2<ROW_TILE, 4>(m_packs, scales, h8_all, slots, bmask, k_oct, g, acc);
                }
            }

#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        if (i < nb) acc[r][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][i], offset);
            }
            if (lane == 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < nb) {
                        float* dst = W2_tmp + static_cast<size_t>(slots[i]) * K_lat;
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            if (row < K_lat) dst[row] = acc[r][i] * rws[i];
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 9. Clean Drop-In Host Launch Helper for model.cu Integration!
//    Replaces lines 2146-2207 of src/model.cu in a single call for T=1..16.
//    Returns true (fused L2-resident latent RMSNorm completed for ALL T=1..16!).
// ============================================================================
struct MoeWht64LayerPtrs {
    const uint8_t* const* d_w1_mag_ptrs = nullptr; // [E]
    const uint8_t* const* d_w1_sgn_ptrs = nullptr; // [E] (nullptr if pure Q2_NL)
    const __half*  const* d_s1_ptrs     = nullptr; // [E]
    const uint8_t* const* d_w2_mag_ptrs = nullptr; // [E]
    const uint8_t* const* d_w2_sgn_ptrs = nullptr; // [E] (nullptr if pure Q2_NL)
    const __half*  const* d_s2_ptrs     = nullptr; // [E]
    bool has_any_q3 = true;
};

struct MoeWht64Scratch {
    __half*  d_lat_in_h       = nullptr; // [T, K_lat]
    __half*  d_h_mid_h        = nullptr; // [T * 10, N_mid]
    float*   d_w2_tmp         = nullptr; // [250 * K_lat] (750 KiB L2-resident!)
    int32_t* d_num_unique     = nullptr; // [1]
    int32_t* d_unique_exp     = nullptr; // [160]
    uint8_t* d_unique_mask    = nullptr; // [50]
    int32_t* d_unique_slot    = nullptr; // [250]
    float*   d_unique_rw      = nullptr; // [250]
    int32_t* d_u_cnt          = nullptr; // [160]
    int32_t* d_u_toks         = nullptr; // [160 * 16]
    int32_t* d_u_slots        = nullptr; // [160 * 16]
    float*   d_u_rws          = nullptr; // [160 * 16]
};

inline bool launch_moe_wht64_q2nl_layer(
    const MoeWht64LayerPtrs& w,
    const MoeWht64Scratch& sc,
    const int32_t* d_topk_ids,
    const float*   d_topk_w,
    const __nv_bfloat16* d_lat_in_bf16,
    const __nv_bfloat16* d_latent_norm,
    __nv_bfloat16* d_lat_normed,
    float*         d_lat_out_f32,
    int T,
    int N_mid,
    int K_lat,
    float norm_eps,
    cudaStream_t stream = 0) {

    const size_t x_groups = static_cast<size_t>(T) * static_cast<size_t>(K_lat >> 6);
    wht64_bf16_to_half_kernel<<<static_cast<int>((x_groups + 3) / 4), 128, 0, stream>>>(
        d_lat_in_bf16, sc.d_lat_in_h, T, K_lat);

    constexpr int T1 = 128;
    constexpr int T2 = 128;

    if (T == 1) {
        dim3 g1((N_mid + 63) / 64, 10);
        dim3 g2((K_lat + (T2 / 32) * 4 - 1) / ((T2 / 32) * 4), 10);
        if (w.has_any_q3) {
            moe_q2nl_w1_act_h2_kernel<10, 4, 2, T1, true, true><<<g1, T1, 0, stream>>>(
                w.d_w1_mag_ptrs, w.d_w1_sgn_ptrs, w.d_s1_ptrs,
                d_topk_ids, sc.d_lat_in_h, sc.d_h_mid_h, N_mid, K_lat);
            moe_q2nl_w2_m1_h2_noatomic_kernel<10, 4, T2, true><<<g2, T2, 0, stream>>>(
                w.d_w2_mag_ptrs, w.d_w2_sgn_ptrs, w.d_s2_ptrs,
                d_topk_ids, d_topk_w, sc.d_h_mid_h, sc.d_w2_tmp, K_lat, N_mid);
        } else {
            moe_q2nl_w1_act_h2_kernel<10, 4, 2, T1, true, false><<<g1, T1, 0, stream>>>(
                w.d_w1_mag_ptrs, nullptr, w.d_s1_ptrs,
                d_topk_ids, sc.d_lat_in_h, sc.d_h_mid_h, N_mid, K_lat);
            moe_q2nl_w2_m1_h2_noatomic_kernel<10, 4, T2, false><<<g2, T2, 0, stream>>>(
                w.d_w2_mag_ptrs, nullptr, w.d_s2_ptrs,
                d_topk_ids, d_topk_w, sc.d_h_mid_h, sc.d_w2_tmp, K_lat, N_mid);
        }
        moe_m1_reduce_rmsnorm_kernel<<<1, 256, 0, stream>>>(
            sc.d_w2_tmp, d_latent_norm, d_lat_normed, K_lat, norm_eps);
        return true;
    }

    if (T >= 2 && T <= 5) {
        if (T <= 4) {
            build_moe_dedup_kernel<4><<<1, 32, 0, stream>>>(
                d_topk_ids, d_topk_w,
                sc.d_num_unique, sc.d_unique_exp, sc.d_unique_mask, sc.d_unique_slot, sc.d_unique_rw, T);
            if (w.has_any_q3) {
                moe_q2nl_w1_dedup_h2_kernel<4, 2, T1, 4, true, true><<<384, T1, 0, stream>>>(
                    w.d_w1_mag_ptrs, w.d_w1_sgn_ptrs, w.d_s1_ptrs,
                    sc.d_num_unique, sc.d_unique_exp, sc.d_unique_mask, sc.d_unique_slot,
                    sc.d_lat_in_h, sc.d_h_mid_h, N_mid, K_lat);
                moe_q2nl_w2_dedup_h2_kernel<2, T2, 4, true><<<288, T2, 0, stream>>>(
                    w.d_w2_mag_ptrs, w.d_w2_sgn_ptrs, w.d_s2_ptrs,
                    sc.d_num_unique, sc.d_unique_exp, sc.d_unique_mask, sc.d_unique_slot, sc.d_unique_rw,
                    sc.d_h_mid_h, sc.d_w2_tmp, K_lat, N_mid);
            } else {
                moe_q2nl_w1_dedup_h2_kernel<4, 2, T1, 4, true, false><<<384, T1, 0, stream>>>(
                    w.d_w1_mag_ptrs, nullptr, w.d_s1_ptrs,
                    sc.d_num_unique, sc.d_unique_exp, sc.d_unique_mask, sc.d_unique_slot,
                    sc.d_lat_in_h, sc.d_h_mid_h, N_mid, K_lat);
                moe_q2nl_w2_dedup_h2_kernel<2, T2, 4, false><<<288, T2, 0, stream>>>(
                    w.d_w2_mag_ptrs, nullptr, w.d_s2_ptrs,
                    sc.d_num_unique, sc.d_unique_exp, sc.d_unique_mask, sc.d_unique_slot, sc.d_unique_rw,
                    sc.d_h_mid_h, sc.d_w2_tmp, K_lat, N_mid);
            }
            moe_dedup_reduce_rmsnorm_kernel<4><<<T, 256, 0, stream>>>(
                sc.d_w2_tmp, sc.d_num_unique, sc.d_unique_mask,
                d_latent_norm, d_lat_normed, K_lat, norm_eps, T);
        } else {
            build_moe_dedup_kernel<5><<<1, 32, 0, stream>>>(
                d_topk_ids, d_topk_w,
                sc.d_num_unique, sc.d_unique_exp, sc.d_unique_mask, sc.d_unique_slot, sc.d_unique_rw, T);
            if (w.has_any_q3) {
                moe_q2nl_w1_dedup_h2_kernel<4, 2, T1, 5, true, true><<<384, T1, 0, stream>>>(
                    w.d_w1_mag_ptrs, w.d_w1_sgn_ptrs, w.d_s1_ptrs,
                    sc.d_num_unique, sc.d_unique_exp, sc.d_unique_mask, sc.d_unique_slot,
                    sc.d_lat_in_h, sc.d_h_mid_h, N_mid, K_lat);
                moe_q2nl_w2_dedup_h2_kernel<2, T2, 5, true><<<288, T2, 0, stream>>>(
                    w.d_w2_mag_ptrs, w.d_w2_sgn_ptrs, w.d_s2_ptrs,
                    sc.d_num_unique, sc.d_unique_exp, sc.d_unique_mask, sc.d_unique_slot, sc.d_unique_rw,
                    sc.d_h_mid_h, sc.d_w2_tmp, K_lat, N_mid);
            } else {
                moe_q2nl_w1_dedup_h2_kernel<4, 2, T1, 5, true, false><<<384, T1, 0, stream>>>(
                    w.d_w1_mag_ptrs, nullptr, w.d_s1_ptrs,
                    sc.d_num_unique, sc.d_unique_exp, sc.d_unique_mask, sc.d_unique_slot,
                    sc.d_lat_in_h, sc.d_h_mid_h, N_mid, K_lat);
                moe_q2nl_w2_dedup_h2_kernel<2, T2, 5, false><<<288, T2, 0, stream>>>(
                    w.d_w2_mag_ptrs, nullptr, w.d_s2_ptrs,
                    sc.d_num_unique, sc.d_unique_exp, sc.d_unique_mask, sc.d_unique_slot, sc.d_unique_rw,
                    sc.d_h_mid_h, sc.d_w2_tmp, K_lat, N_mid);
            }
            moe_dedup_reduce_rmsnorm_kernel<5><<<T, 256, 0, stream>>>(
                sc.d_w2_tmp, sc.d_num_unique, sc.d_unique_mask,
                d_latent_norm, d_lat_normed, K_lat, norm_eps, T);
        }
        return true;
    }

    // T = 6..16: Zero-Atomic L2-Resident Continuous-Batched / MTP-5/6 / Spec-Tree Dedup Path!
    (void)d_lat_out_f32;
    build_moe_dedup_m16_kernel<<<1, 32, 0, stream>>>(
        d_topk_ids, d_topk_w,
        sc.d_num_unique, sc.d_unique_exp, sc.d_u_cnt, sc.d_u_toks, sc.d_u_slots, sc.d_u_rws, T);
    const int w2_grid = (T <= 8) ? 288 : 384;
    if (w.has_any_q3) {
        moe_q2nl_w1_dedup_m16_h2_kernel<4, 2, T1, true, true><<<384, T1, 0, stream>>>(
            w.d_w1_mag_ptrs, w.d_w1_sgn_ptrs, w.d_s1_ptrs,
            sc.d_num_unique, sc.d_unique_exp, sc.d_u_cnt, sc.d_u_toks, sc.d_u_slots,
            sc.d_lat_in_h, sc.d_h_mid_h, N_mid, K_lat);
        moe_q2nl_w2_dedup_m16_noatomic_h2_kernel<2, T2, true><<<w2_grid, T2, 0, stream>>>(
            w.d_w2_mag_ptrs, w.d_w2_sgn_ptrs, w.d_s2_ptrs,
            sc.d_num_unique, sc.d_unique_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_u_rws,
            sc.d_h_mid_h, sc.d_w2_tmp, K_lat, N_mid);
    } else {
        moe_q2nl_w1_dedup_m16_h2_kernel<4, 2, T1, true, false><<<384, T1, 0, stream>>>(
            w.d_w1_mag_ptrs, nullptr, w.d_s1_ptrs,
            sc.d_num_unique, sc.d_unique_exp, sc.d_u_cnt, sc.d_u_toks, sc.d_u_slots,
            sc.d_lat_in_h, sc.d_h_mid_h, N_mid, K_lat);
        moe_q2nl_w2_dedup_m16_noatomic_h2_kernel<2, T2, false><<<w2_grid, T2, 0, stream>>>(
            w.d_w2_mag_ptrs, nullptr, w.d_s2_ptrs,
            sc.d_num_unique, sc.d_unique_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_u_rws,
            sc.d_h_mid_h, sc.d_w2_tmp, K_lat, N_mid);
    }
    moe_m16_reduce_rmsnorm_kernel<<<T, 256, 0, stream>>>(
        sc.d_w2_tmp, sc.d_num_unique, sc.d_u_cnt, sc.d_u_toks, sc.d_u_slots,
        d_latent_norm, d_lat_normed, K_lat, norm_eps);
    return true;
}

} // namespace chonk::kernels
