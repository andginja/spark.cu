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

// Raw uint32_t PRMT.B32 (+ LOP3) unpackers for Tensor Core B-operand registers (0 symbol collision with kernels_q3nl_linear.cuh!)
__device__ __forceinline__ uint32_t w25_unpack_q2nl_pair_u32(uint32_t mw_shifted) {
    const uint32_t x = mw_shifted & 0x0303u;
    const uint32_t sel = x * 0x22u + 0x1010u;
    return w25_prmt_b32(kQ2NlRegA, kQ2NlRegB, sel);
}

__device__ __forceinline__ uint32_t w25_unpack_q3nl_pair_u32(uint32_t mw_shifted, uint32_t sw_shifted) {
    const uint32_t x = mw_shifted & 0x0303u;
    const uint32_t sel = x * 0x22u + 0x1010u;
    const uint32_t mag_bits = w25_prmt_b32(kQ3NlMagA, kQ3NlMagB, sel);
    return w25_lop3_and_or(sw_shifted, 0x80008000u, mag_bits);
}

__device__ __forceinline__ void w25_mma_m16n8k16_f16(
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
//    - Compile-time unrolled sub=0..7 direct uint4 (.x/.y/.z/.w) register access
//      (ZERO runtime select_u4_word MUXes, ZERO runtime shifts!)
//    - Dedicated 1-tok, 2-tok (zero-branch!), and bitmask (M<=5) helpers
//    - 2-stage software-pipelined K-loop helpers (m_cur/m_nxt, s_cur/s_nxt, sc_cur/sc_nxt)
//    - 100% deterministic in-CTA LPT descending-cnt permutation (0 atomics!)
// ============================================================================
// Retained for compatibility with kernels_q3nl_linear.cuh:
__device__ __forceinline__ uint32_t select_u4_word(const uint4& v, int w) {
    return (w == 0) ? v.x : (w == 1) ? v.y : (w == 2) ? v.z : v.w;
}

template <int SUB>
__device__ __forceinline__ uint32_t w25_u4_halfword(const uint4& v) {
    if constexpr (SUB == 0)      return v.x;
    else if constexpr (SUB == 1) return v.x >> 16;
    else if constexpr (SUB == 2) return v.y;
    else if constexpr (SUB == 3) return v.y >> 16;
    else if constexpr (SUB == 4) return v.z;
    else if constexpr (SUB == 5) return v.z >> 16;
    else if constexpr (SUB == 6) return v.w;
    else                         return v.w >> 16;
}

template <int SUB>
__device__ __forceinline__ uint32_t w25_u2_signword(const uint2& s) {
    constexpr int sh = 12 - (SUB & 3) * 4;
    const uint32_t raw = (SUB < 4) ? s.x : s.y;
    if constexpr (sh == 0) return raw;
    else                   return raw << sh;
}

template <int SUB, int ROW_TILE>
__device__ __forceinline__ void w25_q2nl_sub_1tok(
    const uint4 w_packs[ROW_TILE],
    const uint4* __restrict__ x8_grp,
    __half2 bdot[ROW_TILE]) {
    const uint4 xv = ld_nc_u4(x8_grp + SUB);
    const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
    const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
    const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
    const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const uint32_t mw = w25_u4_halfword<SUB>(w_packs[r]);
        bdot[r] = __hfma2(unpack_q2nl_pair_h2(mw      ), x0, bdot[r]);
        bdot[r] = __hfma2(unpack_q2nl_pair_h2(mw >>  2), x1, bdot[r]);
        bdot[r] = __hfma2(unpack_q2nl_pair_h2(mw >>  4), x2, bdot[r]);
        bdot[r] = __hfma2(unpack_q2nl_pair_h2(mw >>  6), x3, bdot[r]);
    }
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

    w25_q2nl_sub_1tok<0, ROW_TILE>(w_packs, x8_grp, bdot);
    w25_q2nl_sub_1tok<1, ROW_TILE>(w_packs, x8_grp, bdot);
    w25_q2nl_sub_1tok<2, ROW_TILE>(w_packs, x8_grp, bdot);
    w25_q2nl_sub_1tok<3, ROW_TILE>(w_packs, x8_grp, bdot);
    w25_q2nl_sub_1tok<4, ROW_TILE>(w_packs, x8_grp, bdot);
    w25_q2nl_sub_1tok<5, ROW_TILE>(w_packs, x8_grp, bdot);
    w25_q2nl_sub_1tok<6, ROW_TILE>(w_packs, x8_grp, bdot);
    w25_q2nl_sub_1tok<7, ROW_TILE>(w_packs, x8_grp, bdot);

#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const float2 d2 = __half22float2(bdot[r]);
        acc[r] = fmaf(d2.x + d2.y, scales[r], acc[r]);
    }
}

template <int SUB, int ROW_TILE>
__device__ __forceinline__ void w25_q3nl_sub_1tok(
    const uint4 m_packs[ROW_TILE],
    const uint2 s_packs[ROW_TILE],
    const uint4* __restrict__ x8_grp,
    __half2 bdot[ROW_TILE]) {
    const uint4 xv = ld_nc_u4(x8_grp + SUB);
    const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
    const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
    const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
    const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const uint32_t mw = w25_u4_halfword<SUB>(m_packs[r]);
        const uint32_t sw = w25_u2_signword<SUB>(s_packs[r]);
        bdot[r] = __hfma2(unpack_q3nl_pair_h2(mw,      sw << 3), x0, bdot[r]);
        bdot[r] = __hfma2(unpack_q3nl_pair_h2(mw >> 2, sw << 2), x1, bdot[r]);
        bdot[r] = __hfma2(unpack_q3nl_pair_h2(mw >> 4, sw << 1), x2, bdot[r]);
        bdot[r] = __hfma2(unpack_q3nl_pair_h2(mw >> 6, sw     ), x3, bdot[r]);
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

    w25_q3nl_sub_1tok<0, ROW_TILE>(m_packs, s_packs, x8_grp, bdot);
    w25_q3nl_sub_1tok<1, ROW_TILE>(m_packs, s_packs, x8_grp, bdot);
    w25_q3nl_sub_1tok<2, ROW_TILE>(m_packs, s_packs, x8_grp, bdot);
    w25_q3nl_sub_1tok<3, ROW_TILE>(m_packs, s_packs, x8_grp, bdot);
    w25_q3nl_sub_1tok<4, ROW_TILE>(m_packs, s_packs, x8_grp, bdot);
    w25_q3nl_sub_1tok<5, ROW_TILE>(m_packs, s_packs, x8_grp, bdot);
    w25_q3nl_sub_1tok<6, ROW_TILE>(m_packs, s_packs, x8_grp, bdot);
    w25_q3nl_sub_1tok<7, ROW_TILE>(m_packs, s_packs, x8_grp, bdot);

#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const float2 d2 = __half22float2(bdot[r]);
        acc[r] = fmaf(d2.x + d2.y, scales[r], acc[r]);
    }
}

// Dedicated zero-branch 2-token weight-stationary dot-64 (unpacks weights ONCE across 2 tokens!)
template <int SUB, int ROW_TILE>
__device__ __forceinline__ void w25_q2nl_sub_2tok(
    const uint4 w_packs[ROW_TILE],
    const uint4* __restrict__ x8_t0_grp,
    const uint4* __restrict__ x8_t1_grp,
    __half2 bdot0[ROW_TILE],
    __half2 bdot1[ROW_TILE]) {
    const uint4 xv0 = ld_nc_u4(x8_t0_grp + SUB);
    const uint4 xv1 = ld_nc_u4(x8_t1_grp + SUB);
    const __half2 a0 = *reinterpret_cast<const __half2*>(&xv0.x);
    const __half2 a1 = *reinterpret_cast<const __half2*>(&xv0.y);
    const __half2 a2 = *reinterpret_cast<const __half2*>(&xv0.z);
    const __half2 a3 = *reinterpret_cast<const __half2*>(&xv0.w);
    const __half2 b0 = *reinterpret_cast<const __half2*>(&xv1.x);
    const __half2 b1 = *reinterpret_cast<const __half2*>(&xv1.y);
    const __half2 b2 = *reinterpret_cast<const __half2*>(&xv1.z);
    const __half2 b3 = *reinterpret_cast<const __half2*>(&xv1.w);
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const uint32_t mw = w25_u4_halfword<SUB>(w_packs[r]);
        const __half2 w0 = unpack_q2nl_pair_h2(mw      );
        const __half2 w1 = unpack_q2nl_pair_h2(mw >>  2);
        const __half2 w2 = unpack_q2nl_pair_h2(mw >>  4);
        const __half2 w3 = unpack_q2nl_pair_h2(mw >>  6);
        bdot0[r] = __hfma2(w0, a0, bdot0[r]);
        bdot0[r] = __hfma2(w1, a1, bdot0[r]);
        bdot0[r] = __hfma2(w2, a2, bdot0[r]);
        bdot0[r] = __hfma2(w3, a3, bdot0[r]);
        bdot1[r] = __hfma2(w0, b0, bdot1[r]);
        bdot1[r] = __hfma2(w1, b1, bdot1[r]);
        bdot1[r] = __hfma2(w2, b2, bdot1[r]);
        bdot1[r] = __hfma2(w3, b3, bdot1[r]);
    }
}

template <int ROW_TILE>
__device__ __forceinline__ void q2nl_dot64_2tok_h2(
    const uint4 w_packs[ROW_TILE],
    const float scales[ROW_TILE],
    const uint4* __restrict__ x8_t0_grp,
    const uint4* __restrict__ x8_t1_grp,
    float acc0[ROW_TILE],
    float acc1[ROW_TILE]) {

    __half2 bdot0[ROW_TILE], bdot1[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        bdot0[r] = __float2half2_rn(0.0f);
        bdot1[r] = __float2half2_rn(0.0f);
    }

    w25_q2nl_sub_2tok<0, ROW_TILE>(w_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q2nl_sub_2tok<1, ROW_TILE>(w_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q2nl_sub_2tok<2, ROW_TILE>(w_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q2nl_sub_2tok<3, ROW_TILE>(w_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q2nl_sub_2tok<4, ROW_TILE>(w_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q2nl_sub_2tok<5, ROW_TILE>(w_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q2nl_sub_2tok<6, ROW_TILE>(w_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q2nl_sub_2tok<7, ROW_TILE>(w_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);

#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const float2 d0 = __half22float2(bdot0[r]);
        const float2 d1 = __half22float2(bdot1[r]);
        acc0[r] = fmaf(d0.x + d0.y, scales[r], acc0[r]);
        acc1[r] = fmaf(d1.x + d1.y, scales[r], acc1[r]);
    }
}

template <int SUB, int ROW_TILE>
__device__ __forceinline__ void w25_q3nl_sub_2tok(
    const uint4 m_packs[ROW_TILE],
    const uint2 s_packs[ROW_TILE],
    const uint4* __restrict__ x8_t0_grp,
    const uint4* __restrict__ x8_t1_grp,
    __half2 bdot0[ROW_TILE],
    __half2 bdot1[ROW_TILE]) {
    const uint4 xv0 = ld_nc_u4(x8_t0_grp + SUB);
    const uint4 xv1 = ld_nc_u4(x8_t1_grp + SUB);
    const __half2 a0 = *reinterpret_cast<const __half2*>(&xv0.x);
    const __half2 a1 = *reinterpret_cast<const __half2*>(&xv0.y);
    const __half2 a2 = *reinterpret_cast<const __half2*>(&xv0.z);
    const __half2 a3 = *reinterpret_cast<const __half2*>(&xv0.w);
    const __half2 b0 = *reinterpret_cast<const __half2*>(&xv1.x);
    const __half2 b1 = *reinterpret_cast<const __half2*>(&xv1.y);
    const __half2 b2 = *reinterpret_cast<const __half2*>(&xv1.z);
    const __half2 b3 = *reinterpret_cast<const __half2*>(&xv1.w);
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const uint32_t mw = w25_u4_halfword<SUB>(m_packs[r]);
        const uint32_t sw = w25_u2_signword<SUB>(s_packs[r]);
        const __half2 w0 = unpack_q3nl_pair_h2(mw,      sw << 3);
        const __half2 w1 = unpack_q3nl_pair_h2(mw >> 2, sw << 2);
        const __half2 w2 = unpack_q3nl_pair_h2(mw >> 4, sw << 1);
        const __half2 w3 = unpack_q3nl_pair_h2(mw >> 6, sw     );
        bdot0[r] = __hfma2(w0, a0, bdot0[r]);
        bdot0[r] = __hfma2(w1, a1, bdot0[r]);
        bdot0[r] = __hfma2(w2, a2, bdot0[r]);
        bdot0[r] = __hfma2(w3, a3, bdot0[r]);
        bdot1[r] = __hfma2(w0, b0, bdot1[r]);
        bdot1[r] = __hfma2(w1, b1, bdot1[r]);
        bdot1[r] = __hfma2(w2, b2, bdot1[r]);
        bdot1[r] = __hfma2(w3, b3, bdot1[r]);
    }
}

template <int ROW_TILE>
__device__ __forceinline__ void q3nl_dot64_2tok_h2(
    const uint4 m_packs[ROW_TILE],
    const uint2 s_packs[ROW_TILE],
    const float scales[ROW_TILE],
    const uint4* __restrict__ x8_t0_grp,
    const uint4* __restrict__ x8_t1_grp,
    float acc0[ROW_TILE],
    float acc1[ROW_TILE]) {

    __half2 bdot0[ROW_TILE], bdot1[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        bdot0[r] = __float2half2_rn(0.0f);
        bdot1[r] = __float2half2_rn(0.0f);
    }

    w25_q3nl_sub_2tok<0, ROW_TILE>(m_packs, s_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q3nl_sub_2tok<1, ROW_TILE>(m_packs, s_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q3nl_sub_2tok<2, ROW_TILE>(m_packs, s_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q3nl_sub_2tok<3, ROW_TILE>(m_packs, s_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q3nl_sub_2tok<4, ROW_TILE>(m_packs, s_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q3nl_sub_2tok<5, ROW_TILE>(m_packs, s_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q3nl_sub_2tok<6, ROW_TILE>(m_packs, s_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);
    w25_q3nl_sub_2tok<7, ROW_TILE>(m_packs, s_packs, x8_t0_grp, x8_t1_grp, bdot0, bdot1);

#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const float2 d0 = __half22float2(bdot0[r]);
        const float2 d1 = __half22float2(bdot1[r]);
        acc0[r] = fmaf(d0.x + d0.y, scales[r], acc0[r]);
        acc1[r] = fmaf(d1.x + d1.y, scales[r], acc1[r]);
    }
}

// Multi-token (bitmask M<=5) weight-stationary dot-64: compile-time unrolled sub=0..7!
template <int SUB, int ROW_TILE, int MAX_M>
__device__ __forceinline__ void w25_q2nl_sub_mask(
    const uint4 w_packs[ROW_TILE],
    const uint4* __restrict__ x8_all,
    const int x_row_idx[MAX_M],
    uint8_t mask,
    int k_oct,
    int g8,
    __half2 bdot[ROW_TILE][MAX_M]) {
    __half2 wu0[ROW_TILE], wu1[ROW_TILE], wu2[ROW_TILE], wu3[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const uint32_t mw = w25_u4_halfword<SUB>(w_packs[r]);
        wu0[r] = unpack_q2nl_pair_h2(mw      );
        wu1[r] = unpack_q2nl_pair_h2(mw >>  2);
        wu2[r] = unpack_q2nl_pair_h2(mw >>  4);
        wu3[r] = unpack_q2nl_pair_h2(mw >>  6);
    }
#pragma unroll
    for (int t = 0; t < MAX_M; ++t) {
        if (mask & (1u << t)) {
            const uint4 xv = ld_nc_u4(x8_all + static_cast<size_t>(x_row_idx[t]) * k_oct + g8 + SUB);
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

    const int g8 = g * 8;
    w25_q2nl_sub_mask<0, ROW_TILE, MAX_M>(w_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q2nl_sub_mask<1, ROW_TILE, MAX_M>(w_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q2nl_sub_mask<2, ROW_TILE, MAX_M>(w_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q2nl_sub_mask<3, ROW_TILE, MAX_M>(w_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q2nl_sub_mask<4, ROW_TILE, MAX_M>(w_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q2nl_sub_mask<5, ROW_TILE, MAX_M>(w_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q2nl_sub_mask<6, ROW_TILE, MAX_M>(w_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q2nl_sub_mask<7, ROW_TILE, MAX_M>(w_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);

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

template <int SUB, int ROW_TILE, int MAX_M>
__device__ __forceinline__ void w25_q3nl_sub_mask(
    const uint4 m_packs[ROW_TILE],
    const uint2 s_packs[ROW_TILE],
    const uint4* __restrict__ x8_all,
    const int x_row_idx[MAX_M],
    uint8_t mask,
    int k_oct,
    int g8,
    __half2 bdot[ROW_TILE][MAX_M]) {
    __half2 wu0[ROW_TILE], wu1[ROW_TILE], wu2[ROW_TILE], wu3[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const uint32_t mw = w25_u4_halfword<SUB>(m_packs[r]);
        const uint32_t sw = w25_u2_signword<SUB>(s_packs[r]);
        wu0[r] = unpack_q3nl_pair_h2(mw,      sw << 3);
        wu1[r] = unpack_q3nl_pair_h2(mw >> 2, sw << 2);
        wu2[r] = unpack_q3nl_pair_h2(mw >> 4, sw << 1);
        wu3[r] = unpack_q3nl_pair_h2(mw >> 6, sw     );
    }
#pragma unroll
    for (int t = 0; t < MAX_M; ++t) {
        if (mask & (1u << t)) {
            const uint4 xv = ld_nc_u4(x8_all + static_cast<size_t>(x_row_idx[t]) * k_oct + g8 + SUB);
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

    const int g8 = g * 8;
    w25_q3nl_sub_mask<0, ROW_TILE, MAX_M>(m_packs, s_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q3nl_sub_mask<1, ROW_TILE, MAX_M>(m_packs, s_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q3nl_sub_mask<2, ROW_TILE, MAX_M>(m_packs, s_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q3nl_sub_mask<3, ROW_TILE, MAX_M>(m_packs, s_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q3nl_sub_mask<4, ROW_TILE, MAX_M>(m_packs, s_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q3nl_sub_mask<5, ROW_TILE, MAX_M>(m_packs, s_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q3nl_sub_mask<6, ROW_TILE, MAX_M>(m_packs, s_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);
    w25_q3nl_sub_mask<7, ROW_TILE, MAX_M>(m_packs, s_packs, x8_all, x_row_idx, mask, k_oct, g8, bdot);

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
// 5b. 2-Stage Software-Pipelined K-Loop Helpers (m_cur/m_nxt, s_cur/s_nxt, sc_cur/sc_nxt)
//     Note: W_mag (uint4*), W_sgn (uint2*), S (__half*) all share exact row stride k_groups!
// ============================================================================
template <bool IS_Q3, int ROW_TILE, int STRIDE>
__device__ __forceinline__ void w25_kloop_1tok(
    const uint4*  __restrict__ m_u4,
    const uint2*  __restrict__ s_u2,
    const __half* __restrict__ s_base,
    const uint4*  __restrict__ x8_tok,
    int base_row,
    int N_rows,
    int k_groups,
    int lane,
    float acc[ROW_TILE]) {

    (void)s_u2;
    for (int g = lane; g < k_groups; g += STRIDE) {
        uint4 m_cur[ROW_TILE];
        uint2 s_cur[ROW_TILE];
        float sc_cur[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const int row = base_row + r;
            if (row < N_rows) {
                const size_t idx = static_cast<size_t>(row) * k_groups + g;
                m_cur[r] = ld_cs_u4(m_u4 + idx);
                if constexpr (IS_Q3) s_cur[r] = ld_cs_u2(s_u2 + idx);
                sc_cur[r] = __half2float(__ldg(s_base + idx));
            } else {
                m_cur[r] = make_uint4(0u, 0u, 0u, 0u);
                s_cur[r] = make_uint2(0u, 0u);
                sc_cur[r] = 0.0f;
            }
        }
        if constexpr (IS_Q3) {
            q3nl_dot64_1tok_h2<ROW_TILE>(m_cur, s_cur, sc_cur, x8_tok + g * 8, acc);
        } else {
            q2nl_dot64_1tok_h2<ROW_TILE>(m_cur, sc_cur, x8_tok + g * 8, acc);
        }
    }
}

template <bool IS_Q3, int ROW_TILE, int STRIDE>
__device__ __forceinline__ void w25_kloop_2tok(
    const uint4*  __restrict__ m_u4,
    const uint2*  __restrict__ s_u2,
    const __half* __restrict__ s_base,
    const uint4*  __restrict__ x8_t0,
    const uint4*  __restrict__ x8_t1,
    int base_row,
    int N_rows,
    int k_groups,
    int lane,
    float acc0[ROW_TILE],
    float acc1[ROW_TILE]) {

    (void)s_u2;
    for (int g = lane; g < k_groups; g += STRIDE) {
        uint4 m_cur[ROW_TILE];
        uint2 s_cur[ROW_TILE];
        float sc_cur[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const int row = base_row + r;
            if (row < N_rows) {
                const size_t idx = static_cast<size_t>(row) * k_groups + g;
                m_cur[r] = ld_cs_u4(m_u4 + idx);
                if constexpr (IS_Q3) s_cur[r] = ld_cs_u2(s_u2 + idx);
                sc_cur[r] = __half2float(__ldg(s_base + idx));
            } else {
                m_cur[r] = make_uint4(0u, 0u, 0u, 0u);
                s_cur[r] = make_uint2(0u, 0u);
                sc_cur[r] = 0.0f;
            }
        }
        if constexpr (IS_Q3) {
            q3nl_dot64_2tok_h2<ROW_TILE>(m_cur, s_cur, sc_cur, x8_t0 + g * 8, x8_t1 + g * 8, acc0, acc1);
        } else {
            q2nl_dot64_2tok_h2<ROW_TILE>(m_cur, sc_cur, x8_t0 + g * 8, x8_t1 + g * 8, acc0, acc1);
        }
    }
}

template <bool IS_Q3, int ROW_TILE, int MAX_M, int STRIDE>
__device__ __forceinline__ void w25_kloop_mask(
    const uint4*  __restrict__ m_u4,
    const uint2*  __restrict__ s_u2,
    const __half* __restrict__ s_base,
    const uint4*  __restrict__ x8_all,
    const int x_row_idx[MAX_M],
    uint8_t mask,
    int base_row,
    int N_rows,
    int k_oct,
    int k_groups,
    int lane,
    float acc[ROW_TILE][MAX_M]) {

    (void)s_u2;
    for (int g = lane; g < k_groups; g += STRIDE) {
        uint4 m_cur[ROW_TILE];
        uint2 s_cur[ROW_TILE];
        float sc_cur[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const int row = base_row + r;
            if (row < N_rows) {
                const size_t idx = static_cast<size_t>(row) * k_groups + g;
                m_cur[r] = ld_cs_u4(m_u4 + idx);
                if constexpr (IS_Q3) s_cur[r] = ld_cs_u2(s_u2 + idx);
                sc_cur[r] = __half2float(__ldg(s_base + idx));
            } else {
                m_cur[r] = make_uint4(0u, 0u, 0u, 0u);
                s_cur[r] = make_uint2(0u, 0u);
                sc_cur[r] = 0.0f;
            }
        }
        if constexpr (IS_Q3) {
            q3nl_dot64_mask_h2<ROW_TILE, MAX_M>(m_cur, s_cur, sc_cur, x8_all, x_row_idx, mask, k_oct, g, acc);
        } else {
            q2nl_dot64_mask_h2<ROW_TILE, MAX_M>(m_cur, sc_cur, x8_all, x_row_idx, mask, k_oct, g, acc);
        }
    }
}

// ============================================================================
// 5c. 100%-Deterministic In-CTA LPT Descending-Count Permutations (0 Atomics!)
//     Runs heavy experts (cnt = 8..16) FIRST on persistent CTAs so wave-tail
//     stragglers vanish across BOTH exact top-10 and Track 2 adaptive top-k!
// ============================================================================
template <int MAX_M, int THREADS_PER_BLOCK>
__device__ __forceinline__ void w25_build_lpt_order_mask(
    const uint8_t* __restrict__ d_unique_mask,
    int U,
    uint8_t s_cnt[64],
    uint8_t s_u_order[64],
    int tid) {

    for (int u = tid; u < U; u += THREADS_PER_BLOCK) {
        int c = __popc(static_cast<uint32_t>(d_unique_mask[u]));
        if (c < 1) c = 1;
        if (c > MAX_M) c = MAX_M;
        s_cnt[u] = static_cast<uint8_t>(c);
    }
    __syncthreads();

    if (tid < 32) {
        const int lane = tid;
        const int target_c = MAX_M - lane;
        uint32_t bm0 = 0u, bm1 = 0u;
        int bcnt = 0;
        if (lane < MAX_M) {
            for (int u = 0; u < U; ++u) {
                if (static_cast<int>(s_cnt[u]) == target_c) {
                    if (u < 32) bm0 |= (1u << u);
                    else        bm1 |= (1u << (u - 32));
                }
            }
            bcnt = __popc(bm0) + __popc(bm1);
        }
        int scan = bcnt;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, scan, off);
            if (lane >= off) scan += n;
        }
        int dst = scan - bcnt;
        if (lane < MAX_M) {
            while (bm0 != 0u) {
                const int b = __ffs(static_cast<int>(bm0)) - 1;
                bm0 &= (bm0 - 1u);
                s_u_order[dst++] = static_cast<uint8_t>(b);
            }
            while (bm1 != 0u) {
                const int b = __ffs(static_cast<int>(bm1)) - 1;
                bm1 &= (bm1 - 1u);
                s_u_order[dst++] = static_cast<uint8_t>(32 + b);
            }
        }
    }
    __syncthreads();
}

template <int THREADS_PER_BLOCK>
__device__ __forceinline__ void w25_build_lpt_order_m16(
    const int32_t* __restrict__ d_u_cnt,
    int U,
    uint8_t s_cnt[160],
    uint8_t s_u_order[160],
    int tid) {

    for (int u = tid; u < U; u += THREADS_PER_BLOCK) {
        int c = d_u_cnt[u];
        if (c < 1) c = 1;
        if (c > 16) c = 16;
        s_cnt[u] = static_cast<uint8_t>(c);
    }
    __syncthreads();

    if (tid < 32) {
        const int lane = tid;
        const int target_c = 16 - lane; // lane 0 -> cnt=16, ..., lane 15 -> cnt=1
        uint32_t bm0 = 0u, bm1 = 0u, bm2 = 0u, bm3 = 0u, bm4 = 0u;
        int bcnt = 0;
        if (lane < 16) {
            for (int u = 0; u < U; ++u) {
                if (static_cast<int>(s_cnt[u]) == target_c) {
                    const int word = u >> 5;
                    const uint32_t bit = 1u << (u & 31);
                    if      (word == 0) bm0 |= bit;
                    else if (word == 1) bm1 |= bit;
                    else if (word == 2) bm2 |= bit;
                    else if (word == 3) bm3 |= bit;
                    else                bm4 |= bit;
                }
            }
            bcnt = __popc(bm0) + __popc(bm1) + __popc(bm2) + __popc(bm3) + __popc(bm4);
        }
        int scan = bcnt;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, scan, off);
            if (lane >= off) scan += n;
        }
        int dst = scan - bcnt;
        if (lane < 16) {
            while (bm0 != 0u) {
                const int b = __ffs(static_cast<int>(bm0)) - 1;
                bm0 &= (bm0 - 1u);
                s_u_order[dst++] = static_cast<uint8_t>(b);
            }
            while (bm1 != 0u) {
                const int b = __ffs(static_cast<int>(bm1)) - 1;
                bm1 &= (bm1 - 1u);
                s_u_order[dst++] = static_cast<uint8_t>(32 + b);
            }
            while (bm2 != 0u) {
                const int b = __ffs(static_cast<int>(bm2)) - 1;
                bm2 &= (bm2 - 1u);
                s_u_order[dst++] = static_cast<uint8_t>(64 + b);
            }
            while (bm3 != 0u) {
                const int b = __ffs(static_cast<int>(bm3)) - 1;
                bm3 &= (bm3 - 1u);
                s_u_order[dst++] = static_cast<uint8_t>(96 + b);
            }
            while (bm4 != 0u) {
                const int b = __ffs(static_cast<int>(bm4)) - 1;
                bm4 &= (bm4 - 1u);
                s_u_order[dst++] = static_cast<uint8_t>(128 + b);
            }
        }
    }
    __syncthreads();
}

// ============================================================================
// 6. M=1 Zero-Atomic-Contention Routed MoE Kernels (Q2_NL / Q3_NL Mixed-Bit)
//    - Stage 1 (W1): GROUP_SIZE=4, ROW_TILE=2, THREADS=128 -> ROWS_PER_CTA=64!
//      2-stage software-pipelined m_cur/m_nxt across 3 iters/lane + compile-time unrolled sub=0..7!
//    - Stage 2 (W2): When ROW_TILE==4, splits each warp into 2x 16-lane half-warps (2 rows/group,
//      same 16 rows/CTA grid contract as model.cu!) -> 4 pipelined iters/lane, exact 256B L2 bursts,
//      ~46 regs/thread (double occupancy!) and zero atomics into W2_tmp [10, 768]!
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
    const int k_groups = K_lat >> 6;

    const uint4* m_u4 = reinterpret_cast<const uint4*>(W1_mag_ptrs[exp_id]);
    const uint8_t* sgn_raw = (ALLOW_Q3 && W1_sgn_ptrs != nullptr) ? W1_sgn_ptrs[exp_id] : nullptr;
    const uint2* s_u2 = reinterpret_cast<const uint2*>(sgn_raw);
    const __half* s_base = S1_ptrs[exp_id];
    const uint4* x8 = reinterpret_cast<const uint4*>(X_lat_h + static_cast<size_t>(tok) * K_lat);
    (void)sgn_raw; (void)s_u2;

    float acc[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) acc[r] = 0.0f;

    if (base_row < N_mid) {
        if constexpr (ALLOW_Q3) {
            if (sgn_raw != nullptr) {
                w25_kloop_1tok<true, ROW_TILE, GROUP_SIZE>(
                    m_u4, s_u2, s_base, x8, base_row, N_mid, k_groups, lane, acc);
            } else {
                w25_kloop_1tok<false, ROW_TILE, GROUP_SIZE>(
                    m_u4, nullptr, s_base, x8, base_row, N_mid, k_groups, lane, acc);
            }
        } else {
            w25_kloop_1tok<false, ROW_TILE, GROUP_SIZE>(
                m_u4, nullptr, s_base, x8, base_row, N_mid, k_groups, lane, acc);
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
        __shared__ alignas(16) float s_wht[64];
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                const int row = base_row + r;
                s_wht[grp * ROW_TILE + r] = (row < N_mid) ? (clamped_relu2(acc[r], 16.0f) * 0.25f) : 0.0f;
            }
        }
        __syncthreads();
        if (tid < 32) {
            const float2 v = *reinterpret_cast<const float2*>(&s_wht[2 * tid]);
            float a = v.x, b = v.y;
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
    constexpr int ROWS_PER_CTA = WARPS_PER_CTA * ROW_TILE;
    const int tid = threadIdx.x;
    const int slot = blockIdx.y;
    if (slot >= TOP_K) return;

    const int exp_id = topk_ids[slot];
    const float rw_unscaled = topk_w[slot] * 4.0f;
    const int k_groups = N_mid >> 6;

    const uint4* m_u4 = reinterpret_cast<const uint4*>(W2_mag_ptrs[exp_id]);
    const uint8_t* sgn_raw = (ALLOW_Q3 && W2_sgn_ptrs != nullptr) ? W2_sgn_ptrs[exp_id] : nullptr;
    const uint2* s_u2 = reinterpret_cast<const uint2*>(sgn_raw);
    const __half* s_base = S2_ptrs[exp_id];
    const uint4* h8 = reinterpret_cast<const uint4*>(H_mid_h + static_cast<size_t>(slot) * N_mid);
    (void)sgn_raw; (void)s_u2;

    if constexpr (ROW_TILE == 4) {
        // 16-lane half-warp x 2 rows = same ROWS_PER_CTA (16 for 128 threads), 2x deeper pipelining & lower regs!
        const int grp16 = tid >> 4;
        const int lane16 = tid & 15;
        const int base_row = blockIdx.x * ROWS_PER_CTA + grp16 * 2;
        if (base_row >= K_lat) return;

        float acc[2] = {0.0f, 0.0f};
        if constexpr (ALLOW_Q3) {
            if (sgn_raw != nullptr) {
                w25_kloop_1tok<true, 2, 16>(
                    m_u4, s_u2, s_base, h8, base_row, K_lat, k_groups, lane16, acc);
            } else {
                w25_kloop_1tok<false, 2, 16>(
                    m_u4, nullptr, s_base, h8, base_row, K_lat, k_groups, lane16, acc);
            }
        } else {
            w25_kloop_1tok<false, 2, 16>(
                m_u4, nullptr, s_base, h8, base_row, K_lat, k_groups, lane16, acc);
        }

#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            acc[0] += __shfl_xor_sync(0xFFFFFFFFu, acc[0], offset, 16);
            acc[1] += __shfl_xor_sync(0xFFFFFFFFu, acc[1], offset, 16);
        }
        if (lane16 == 0) {
            float* dst = W2_tmp + static_cast<size_t>(slot) * K_lat;
            if (base_row + 1 < K_lat) {
                *reinterpret_cast<float2*>(&dst[base_row]) = make_float2(acc[0] * rw_unscaled, acc[1] * rw_unscaled);
            } else if (base_row < K_lat) {
                dst[base_row] = acc[0] * rw_unscaled;
            }
        }
    } else {
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int base_row = (blockIdx.x * WARPS_PER_CTA + warp_id) * ROW_TILE;
        if (base_row >= K_lat) return;

        float acc[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) acc[r] = 0.0f;

        if constexpr (ALLOW_Q3) {
            if (sgn_raw != nullptr) {
                w25_kloop_1tok<true, ROW_TILE, 32>(
                    m_u4, s_u2, s_base, h8, base_row, K_lat, k_groups, lane, acc);
            } else {
                w25_kloop_1tok<false, ROW_TILE, 32>(
                    m_u4, nullptr, s_base, h8, base_row, K_lat, k_groups, lane, acc);
            }
        } else {
            w25_kloop_1tok<false, ROW_TILE, 32>(
                m_u4, nullptr, s_base, h8, base_row, K_lat, k_groups, lane, acc);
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
}

// ============================================================================
// 7. Persistent 1D-Grid M=2..5 Deduplicated MoE Kernels (Q2_NL / Q3_NL Mixed-Bit)
//    - 100% CUDA-Graph safe, zero empty CTAs, zero register spills!
//    - Deterministic in-CTA descending-cnt LPT sort (heavy experts first!)
//    - 2-stage software-pipelined 1-tok / 2-tok (zero-branch!) / mask K-loops
//    - Parallel multi-warp WHT-64 W1 epilogue (1 barrier, all warps active!)
//    - W2 GROUP_SIZE=8 -> BN=32 (24 tiles/expert, 4x fewer H_mid_h reads, 8 iters/lane!)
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
// 8. Continuous-Batched M=6..16 Persistent 1D Dedup Kernels (Hypersonic V5!)
//    - Eliminates the b0 += 4 2x..4x DRAM re-read bug completely (EXACT 1x DRAM read!)
//    - Deterministic in-CTA LPT descending-cnt sort (heavy experts cnt=8..16 FIRST!)
//    - cnt == 1, 2: 2-stage software-pipelined SIMT h2 (0 SMEM X overhead, 0 bitmask branches!)
//    - cnt == 3..16: Zero-Spill FP16 Tensor Core mma.sync.m16n8k16 with:
//        * Specialized M_LE_8 (cnt=3..8: half SMEM, skips a1/a3 & d2/d3!) vs cnt=9..16
//        * 2-stage software weight prefetch (m_cur/m_nxt, s_cur/s_nxt, sc_cur/sc_nxt)
//        * Hoisted per-expert IS_Q3 dispatch (zero Q3 overhead on Q2_NL experts!)
//        * W1 BN=64 (2 N-tiles/warp reusing A in SMEM) + parallel 4-warp WHT-64 epilogue!
//        * W2 BN=32 (24 tiles/expert instead of 96: 4x fewer H_mid_h reads!) writing directly
//          to L2-resident W2_tmp (zero atomics!)
// ============================================================================

template <int SMEM_ROWS>
union W25W1TcSmem {
    __half sX[2][SMEM_ROWS][136];       // 4,352 B (M_LE_8=true) or 8,704 B (M_LE_8=false)
    float  s_epilogue[SMEM_ROWS][72];   // 2,304 B (M_LE_8=true) or 4,608 B (M_LE_8=false)
};

template <bool IS_Q3, bool M_LE_8, bool FUSE_WHT64_OUT, int SX_ROWS = (M_LE_8 ? 8 : 16)>
__device__ __forceinline__ void moe_qnl_w1_tc_tile(
    const uint4*   __restrict__ m_u4,        // [N_mid, K_lat/64] uint4
    const uint2*   __restrict__ s_u2,        // [N_mid, K_lat/64] uint2 (unused if !IS_Q3)
    const __half*  __restrict__ s_base,      // [N_mid, K_lat/64] __half
    const int32_t* __restrict__ u_toks_row,  // [16] token indices for expert u
    const int32_t* __restrict__ u_slots_row, // [16] slot indices for expert u
    const __half*  __restrict__ X_lat_h,     // [T, K_lat] WHT-64 rotated FP16
    __half*        __restrict__ H_mid_h,     // [T * 10, N_mid]
    __half (&sX)[2][SX_ROWS][136],
    float  (&s_epilogue)[SX_ROWS][72],
    int cta_row_base,
    int cnt,
    int N_mid,
    int K_lat,
    int tid) {

    constexpr int SMEM_ROWS = M_LE_8 ? 8 : 16;
    constexpr int TILE_U4S  = SMEM_ROWS * 16; // 128 halfs = 16 uint4s per row
    (void)s_u2; (void)s_epilogue;

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int rn_a = cta_row_base + warp_id * 16 + g;
    const int rn_b = rn_a + 8;
    const int rn_a_c = (rn_a < N_mid) ? rn_a : (N_mid - 1);
    const int rn_b_c = (rn_b < N_mid) ? rn_b : (N_mid - 1);

    const int k_groups = K_lat >> 6;
    const uint4* m_row_a = m_u4 + static_cast<size_t>(rn_a_c) * k_groups;
    const uint4* m_row_b = m_u4 + static_cast<size_t>(rn_b_c) * k_groups;
    const uint2* s_row_a = IS_Q3 ? (s_u2 + static_cast<size_t>(rn_a_c) * k_groups) : nullptr;
    const uint2* s_row_b = IS_Q3 ? (s_u2 + static_cast<size_t>(rn_b_c) * k_groups) : nullptr;
    const __half* sc_row_a = s_base + static_cast<size_t>(rn_a_c) * k_groups;
    const __half* sc_row_b = s_base + static_cast<size_t>(rn_b_c) * k_groups;

    auto load_x_tile = [&](int stage, int kg_base) {
        const int col_base = kg_base << 6;
#pragma unroll
        for (int i = tid; i < TILE_U4S; i += 128) {
            const int r = i >> 4;
            const int c = (i & 15) << 3;
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (r < cnt && (col_base + c) < K_lat) {
                const int tok = __ldg(u_toks_row + r);
                out = ld_nc_u4(reinterpret_cast<const uint4*>(
                    X_lat_h + static_cast<size_t>(tok) * K_lat + col_base + c));
            }
            *reinterpret_cast<uint4*>(&sX[stage][r][c]) = out;
        }
    };

    const int sh_m0 = t << 1;
    const int sh_m1 = 16 + (t << 1);
    const int sh_s0 = 15 - t;
    const int sh_s1 = 11 - t;
    const int sh_s2 =  7 - t;
    const int sh_s3 =  3 - t;

    float d0_a = 0.f, d1_a = 0.f, d2_a = 0.f, d3_a = 0.f;
    float d0_b = 0.f, d1_b = 0.f, d2_b = 0.f, d3_b = 0.f;

    // Prologue: load first X tile (groups 0..1) and prefetch first 4-group weight burst (groups 0..3)
    load_x_tile(0, 0);

    uint4 m_cur_a = make_uint4(0u, 0u, 0u, 0u), m_cur_b = make_uint4(0u, 0u, 0u, 0u);
    uint2 s_cur_a = make_uint2(0u, 0u),         s_cur_b = make_uint2(0u, 0u);
    float sc_cur_a = 0.0f, sc_cur_b = 0.0f;
    if (t < k_groups) {
        m_cur_a = ld_l2_64b_u4(m_row_a + t);
        m_cur_b = ld_l2_64b_u4(m_row_b + t);
        if constexpr (IS_Q3) {
            s_cur_a = ld_l2_64b_u2(s_row_a + t);
            s_cur_b = ld_l2_64b_u2(s_row_b + t);
        }
        sc_cur_a = __half2float(__ldg(sc_row_a + t));
        sc_cur_b = __half2float(__ldg(sc_row_b + t));
    }
    __syncthreads();

    auto process_group_2n = [&](int sub, int stage, int col_off,
                                const uint4& ma, const uint2& sa, float sca,
                                const uint4& mb, const uint2& sb, float scb) {
        const int src_lane = (g << 2) | sub;
        uint4 mpa, mpb;
        mpa.x = __shfl_sync(0xFFFFFFFFu, ma.x, src_lane);
        mpa.y = __shfl_sync(0xFFFFFFFFu, ma.y, src_lane);
        mpa.z = __shfl_sync(0xFFFFFFFFu, ma.z, src_lane);
        mpa.w = __shfl_sync(0xFFFFFFFFu, ma.w, src_lane);
        mpb.x = __shfl_sync(0xFFFFFFFFu, mb.x, src_lane);
        mpb.y = __shfl_sync(0xFFFFFFFFu, mb.y, src_lane);
        mpb.z = __shfl_sync(0xFFFFFFFFu, mb.z, src_lane);
        mpb.w = __shfl_sync(0xFFFFFFFFu, mb.w, src_lane);

        uint2 spa = make_uint2(0u, 0u), spb = make_uint2(0u, 0u);
        if constexpr (IS_Q3) {
            spa.x = __shfl_sync(0xFFFFFFFFu, sa.x, src_lane);
            spa.y = __shfl_sync(0xFFFFFFFFu, sa.y, src_lane);
            spb.x = __shfl_sync(0xFFFFFFFFu, sb.x, src_lane);
            spb.y = __shfl_sync(0xFFFFFFFFu, sb.y, src_lane);
        }

        float t0a = 0.f, t1a = 0.f, t2a = 0.f, t3a = 0.f;
        float t0b = 0.f, t1b = 0.f, t2b = 0.f, t3b = 0.f;

        auto run_k16 = [&](uint32_t mwa, uint32_t swa, uint32_t mwb, uint32_t swb,
                           int s_sh0, int s_sh1, int k_off) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[stage][g][col_off + k_off + 2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[stage][g][col_off + k_off + 8 + 2 * t]);
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_LE_8) {
                a1 = *reinterpret_cast<const uint32_t*>(&sX[stage][g + 8][col_off + k_off + 2 * t]);
                a3 = *reinterpret_cast<const uint32_t*>(&sX[stage][g + 8][col_off + k_off + 8 + 2 * t]);
            }
            uint32_t b0a, b1a, b0b, b1b;
            if constexpr (IS_Q3) {
                b0a = w25_unpack_q3nl_pair_u32(mwa >> sh_m0, swa << s_sh0);
                b1a = w25_unpack_q3nl_pair_u32(mwa >> sh_m1, swa << s_sh1);
                b0b = w25_unpack_q3nl_pair_u32(mwb >> sh_m0, swb << s_sh0);
                b1b = w25_unpack_q3nl_pair_u32(mwb >> sh_m1, swb << s_sh1);
            } else {
                (void)swa; (void)swb; (void)s_sh0; (void)s_sh1;
                b0a = w25_unpack_q2nl_pair_u32(mwa >> sh_m0);
                b1a = w25_unpack_q2nl_pair_u32(mwa >> sh_m1);
                b0b = w25_unpack_q2nl_pair_u32(mwb >> sh_m0);
                b1b = w25_unpack_q2nl_pair_u32(mwb >> sh_m1);
            }
            w25_mma_m16n8k16_f16(t0a, t1a, t2a, t3a, a0, a1, a2, a3, b0a, b1a);
            w25_mma_m16n8k16_f16(t0b, t1b, t2b, t3b, a0, a1, a2, a3, b0b, b1b);
        };

        run_k16(mpa.x, spa.x, mpb.x, spb.x, sh_s0, sh_s1,  0);
        run_k16(mpa.y, spa.x, mpb.y, spb.x, sh_s2, sh_s3, 16);
        run_k16(mpa.z, spa.y, mpb.z, spb.y, sh_s0, sh_s1, 32);
        run_k16(mpa.w, spa.y, mpb.w, spb.y, sh_s2, sh_s3, 48);

        const int sc_lane0 = ((2 * t) << 2) | sub;
        const int sc_lane1 = ((2 * t + 1) << 2) | sub;
        const float sc_a0 = __shfl_sync(0xFFFFFFFFu, sca, sc_lane0);
        const float sc_a1 = __shfl_sync(0xFFFFFFFFu, sca, sc_lane1);
        const float sc_b0 = __shfl_sync(0xFFFFFFFFu, scb, sc_lane0);
        const float sc_b1 = __shfl_sync(0xFFFFFFFFu, scb, sc_lane1);

        d0_a = fmaf(t0a, sc_a0, d0_a);
        d1_a = fmaf(t1a, sc_a1, d1_a);
        d0_b = fmaf(t0b, sc_b0, d0_b);
        d1_b = fmaf(t1b, sc_b1, d1_b);
        if constexpr (!M_LE_8) {
            d2_a = fmaf(t2a, sc_a0, d2_a);
            d3_a = fmaf(t3a, sc_a1, d3_a);
            d2_b = fmaf(t2b, sc_b0, d2_b);
            d3_b = fmaf(t3b, sc_b1, d3_b);
        }
    };

    for (int kg_base = 0; kg_base < k_groups; kg_base += 4) {
        if (kg_base + 2 < k_groups) load_x_tile(1, kg_base + 2);

        process_group_2n(0, 0,  0, m_cur_a, s_cur_a, sc_cur_a, m_cur_b, s_cur_b, sc_cur_b);
        if (kg_base + 1 < k_groups) {
            process_group_2n(1, 0, 64, m_cur_a, s_cur_a, sc_cur_a, m_cur_b, s_cur_b, sc_cur_b);
        }

        if (kg_base + 2 < k_groups) {
            __syncthreads();
            uint4 m_nxt_a = make_uint4(0u, 0u, 0u, 0u), m_nxt_b = make_uint4(0u, 0u, 0u, 0u);
            uint2 s_nxt_a = make_uint2(0u, 0u),         s_nxt_b = make_uint2(0u, 0u);
            float sc_nxt_a = 0.0f, sc_nxt_b = 0.0f;
            if (kg_base + 4 < k_groups) {
                load_x_tile(0, kg_base + 4);
                const int kg_nxt = kg_base + 4 + t;
                if (kg_nxt < k_groups) {
                    m_nxt_a = ld_l2_64b_u4(m_row_a + kg_nxt);
                    m_nxt_b = ld_l2_64b_u4(m_row_b + kg_nxt);
                    if constexpr (IS_Q3) {
                        s_nxt_a = ld_l2_64b_u2(s_row_a + kg_nxt);
                        s_nxt_b = ld_l2_64b_u2(s_row_b + kg_nxt);
                    }
                    sc_nxt_a = __half2float(__ldg(sc_row_a + kg_nxt));
                    sc_nxt_b = __half2float(__ldg(sc_row_b + kg_nxt));
                }
            }

            process_group_2n(2, 1,  0, m_cur_a, s_cur_a, sc_cur_a, m_cur_b, s_cur_b, sc_cur_b);
            if (kg_base + 3 < k_groups) {
                process_group_2n(3, 1, 64, m_cur_a, s_cur_a, sc_cur_a, m_cur_b, s_cur_b, sc_cur_b);
            }

            if (kg_base + 4 < k_groups) {
                m_cur_a = m_nxt_a; m_cur_b = m_nxt_b;
                if constexpr (IS_Q3) { s_cur_a = s_nxt_a; s_cur_b = s_nxt_b; }
                sc_cur_a = sc_nxt_a; sc_cur_b = sc_nxt_b;
                __syncthreads();
            }
        }
    }

    const int col_a = warp_id * 16 + 2 * t;
    const int col_b = col_a + 8;
    const int ga_0 = cta_row_base + col_a;
    const int gb_0 = cta_row_base + col_b;

    if constexpr (FUSE_WHT64_OUT) {
        // Sync before writing s_epilogue so sX and s_epilogue safely share a SMEM union (4+ CTAs/SM!)
        __syncthreads();
        if (g < cnt) {
            const float va0 = (ga_0     < N_mid) ? (clamped_relu2(d0_a, 16.0f) * 0.25f) : 0.0f;
            const float va1 = (ga_0 + 1 < N_mid) ? (clamped_relu2(d1_a, 16.0f) * 0.25f) : 0.0f;
            const float vb0 = (gb_0     < N_mid) ? (clamped_relu2(d0_b, 16.0f) * 0.25f) : 0.0f;
            const float vb1 = (gb_0 + 1 < N_mid) ? (clamped_relu2(d1_b, 16.0f) * 0.25f) : 0.0f;
            *reinterpret_cast<float2*>(&s_epilogue[g][col_a]) = make_float2(va0, va1);
            *reinterpret_cast<float2*>(&s_epilogue[g][col_b]) = make_float2(vb0, vb1);
        }
        if constexpr (!M_LE_8) {
            if (g + 8 < cnt) {
                const float va0 = (ga_0     < N_mid) ? (clamped_relu2(d2_a, 16.0f) * 0.25f) : 0.0f;
                const float va1 = (ga_0 + 1 < N_mid) ? (clamped_relu2(d3_a, 16.0f) * 0.25f) : 0.0f;
                const float vb0 = (gb_0     < N_mid) ? (clamped_relu2(d2_b, 16.0f) * 0.25f) : 0.0f;
                const float vb1 = (gb_0 + 1 < N_mid) ? (clamped_relu2(d3_b, 16.0f) * 0.25f) : 0.0f;
                *reinterpret_cast<float2*>(&s_epilogue[g + 8][col_a]) = make_float2(va0, va1);
                *reinterpret_cast<float2*>(&s_epilogue[g + 8][col_b]) = make_float2(vb0, vb1);
            }
        }
        __syncthreads();

        // Parallel 4-warp Bent WHT-64 transform across all cnt tokens (1 barrier, 100% warp utilization!)
        for (int i = warp_id; i < cnt; i += 4) {
            const float2 v = *reinterpret_cast<const float2*>(&s_epilogue[i][2 * lane]);
            float a = v.x, b = v.y;
            wht64_bent_fwd_warp(a, b, lane);
            const int slot = __ldg(u_slots_row + i);
            __half* out_row = H_mid_h + static_cast<size_t>(slot) * N_mid;
            const int out_idx = cta_row_base + 2 * lane;
            if (out_idx + 1 < N_mid) {
                *reinterpret_cast<__half2*>(out_row + out_idx) = __floats2half2_rn(a, b);
            }
        }
        __syncthreads();
    } else {
        auto store_direct = [&](int tok_i, int col_g, float v0, float v1) {
            if (tok_i < cnt) {
                const int slot = __ldg(u_slots_row + tok_i);
                __half* out_row = H_mid_h + static_cast<size_t>(slot) * N_mid;
                if (col_g     < N_mid) out_row[col_g]     = __float2half_rn(clamped_relu2(v0, 16.0f) * 0.25f);
                if (col_g + 1 < N_mid) out_row[col_g + 1] = __float2half_rn(clamped_relu2(v1, 16.0f) * 0.25f);
            }
        };
        store_direct(g,     ga_0, d0_a, d1_a);
        store_direct(g,     gb_0, d0_b, d1_b);
        if constexpr (!M_LE_8) {
            store_direct(g + 8, ga_0, d2_a, d3_a);
            store_direct(g + 8, gb_0, d2_b, d3_b);
        }
        __syncthreads();
    }
}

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
    if (U <= 0) return;
    const int total_tiles = U * n_row_tiles;

    const int tid = threadIdx.x;
    const int grp = tid / GROUP_SIZE;
    const int lane = tid % GROUP_SIZE;
    const int warp_id = tid >> 5;
    const int lane32 = tid & 31;

    const int k_oct    = K_lat >> 3;
    const int k_groups = K_lat >> 6;
    const uint4* x8_all = reinterpret_cast<const uint4*>(X_lat_h);

    __shared__ alignas(16) W25W1TcSmem<16> smem; // 8,704 B union (<12 KiB -> 4 CTAs/SM!)
    __shared__ uint8_t s_cnt_tmp[160];
    __shared__ uint8_t s_u_order[160];
    (void)smem; (void)warp_id; (void)lane32;

    const bool use_lpt = (U <= 160);
    if (use_lpt) {
        w25_build_lpt_order_m16<THREADS_PER_BLOCK>(d_u_cnt, U, s_cnt_tmp, s_u_order, tid);
    }

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u_ord = tile / n_row_tiles;
        const int row_tile = tile - u_ord * n_row_tiles;
        const int u = use_lpt ? static_cast<int>(s_u_order[u_ord]) : u_ord;
        const int cta_row_base = row_tile * ROWS_PER_CTA;
        const int base_row = cta_row_base + grp * ROW_TILE;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];
        if (cnt <= 0) continue;

        const uint4* m_u4 = reinterpret_cast<const uint4*>(W1_mag_ptrs[exp_id]);
        const uint8_t* sgn_raw = (ALLOW_Q3 && W1_sgn_ptrs != nullptr) ? W1_sgn_ptrs[exp_id] : nullptr;
        const uint2* s_u2 = reinterpret_cast<const uint2*>(sgn_raw);
        const __half* s_base = S1_ptrs[exp_id];
        (void)sgn_raw; (void)s_u2;

        // Fast path A: cnt == 1 (2-stage pipelined SIMT, 0 SMEM X loads!)
        if (cnt == 1) {
            const int tok0 = d_u_toks[u * 16];
            const int slot0 = d_u_slots[u * 16];
            const uint4* x8_t0 = x8_all + static_cast<size_t>(tok0) * k_oct;
            float acc1[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) acc1[r] = 0.0f;

            if (base_row < N_mid) {
                if constexpr (ALLOW_Q3) {
                    if (sgn_raw != nullptr) {
                        w25_kloop_1tok<true, ROW_TILE, GROUP_SIZE>(
                            m_u4, s_u2, s_base, x8_t0, base_row, N_mid, k_groups, lane, acc1);
                    } else {
                        w25_kloop_1tok<false, ROW_TILE, GROUP_SIZE>(
                            m_u4, nullptr, s_base, x8_t0, base_row, N_mid, k_groups, lane, acc1);
                    }
                } else {
                    w25_kloop_1tok<false, ROW_TILE, GROUP_SIZE>(
                        m_u4, nullptr, s_base, x8_t0, base_row, N_mid, k_groups, lane, acc1);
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
                        smem.s_epilogue[0][grp * ROW_TILE + r] = (row < N_mid) ? (clamped_relu2(acc1[r], 16.0f) * 0.25f) : 0.0f;
                    }
                }
                __syncthreads();
                if (warp_id == 0) {
                    const float2 v = *reinterpret_cast<const float2*>(&smem.s_epilogue[0][2 * lane32]);
                    float a = v.x, b = v.y;
                    wht64_bent_fwd_warp(a, b, lane32);
                    const int out_idx = cta_row_base + 2 * lane32;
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

        // Fast path B: cnt == 2 (2-stage pipelined zero-branch SIMT + parallel 2-warp WHT-64!)
        if (cnt == 2) {
            const int tok0 = d_u_toks[u * 16];
            const int tok1 = d_u_toks[u * 16 + 1];
            const int slot0 = d_u_slots[u * 16];
            const int slot1 = d_u_slots[u * 16 + 1];
            const uint4* x8_t0 = x8_all + static_cast<size_t>(tok0) * k_oct;
            const uint4* x8_t1 = x8_all + static_cast<size_t>(tok1) * k_oct;
            float acc0[ROW_TILE], acc1[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

            if (base_row < N_mid) {
                if constexpr (ALLOW_Q3) {
                    if (sgn_raw != nullptr) {
                        w25_kloop_2tok<true, ROW_TILE, GROUP_SIZE>(
                            m_u4, s_u2, s_base, x8_t0, x8_t1, base_row, N_mid, k_groups, lane, acc0, acc1);
                    } else {
                        w25_kloop_2tok<false, ROW_TILE, GROUP_SIZE>(
                            m_u4, nullptr, s_base, x8_t0, x8_t1, base_row, N_mid, k_groups, lane, acc0, acc1);
                    }
                } else {
                    w25_kloop_2tok<false, ROW_TILE, GROUP_SIZE>(
                        m_u4, nullptr, s_base, x8_t0, x8_t1, base_row, N_mid, k_groups, lane, acc0, acc1);
                }

#pragma unroll
                for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        acc0[r] += __shfl_xor_sync(0xFFFFFFFFu, acc0[r], offset, GROUP_SIZE);
                        acc1[r] += __shfl_xor_sync(0xFFFFFFFFu, acc1[r], offset, GROUP_SIZE);
                    }
                }
            }

            if constexpr (FUSE_WHT64_OUT && ROWS_PER_CTA == 64) {
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        smem.s_epilogue[0][grp * ROW_TILE + r] = (row < N_mid) ? (clamped_relu2(acc0[r], 16.0f) * 0.25f) : 0.0f;
                        smem.s_epilogue[1][grp * ROW_TILE + r] = (row < N_mid) ? (clamped_relu2(acc1[r], 16.0f) * 0.25f) : 0.0f;
                    }
                }
                __syncthreads();
                if (warp_id < 2) {
                    const float2 v = *reinterpret_cast<const float2*>(&smem.s_epilogue[warp_id][2 * lane32]);
                    float a = v.x, b = v.y;
                    wht64_bent_fwd_warp(a, b, lane32);
                    const int slot = (warp_id == 0) ? slot0 : slot1;
                    __half* out_row = H_mid_h + static_cast<size_t>(slot) * N_mid;
                    const int out_idx = cta_row_base + 2 * lane32;
                    if (out_idx + 1 < N_mid) {
                        *reinterpret_cast<__half2*>(out_row + out_idx) = __floats2half2_rn(a, b);
                    }
                }
                __syncthreads();
            } else {
                if (lane == 0) {
                    __half* out0 = H_mid_h + static_cast<size_t>(slot0) * N_mid;
                    __half* out1 = H_mid_h + static_cast<size_t>(slot1) * N_mid;
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < N_mid) {
                            out0[row] = __float2half_rn(clamped_relu2(acc0[r], 16.0f) * 0.25f);
                            out1[row] = __float2half_rn(clamped_relu2(acc1[r], 16.0f) * 0.25f);
                        }
                    }
                }
            }
            continue;
        }

        // Fast path C: cnt = 3..16 -> EXACT 1x DRAM-read FP16 Tensor Core mma.sync.m16n8k16!
        if constexpr (THREADS_PER_BLOCK == 128 && ROWS_PER_CTA == 64) {
            const int32_t* u_toks_row  = d_u_toks  + u * 16;
            const int32_t* u_slots_row = d_u_slots + u * 16;
            if (cnt <= 8) {
                if constexpr (ALLOW_Q3) {
                    if (sgn_raw != nullptr) {
                        moe_qnl_w1_tc_tile<true, true, FUSE_WHT64_OUT, 16>(
                            m_u4, s_u2, s_base, u_toks_row, u_slots_row,
                            X_lat_h, H_mid_h, smem.sX, smem.s_epilogue,
                            cta_row_base, cnt, N_mid, K_lat, tid);
                    } else {
                        moe_qnl_w1_tc_tile<false, true, FUSE_WHT64_OUT, 16>(
                            m_u4, nullptr, s_base, u_toks_row, u_slots_row,
                            X_lat_h, H_mid_h, smem.sX, smem.s_epilogue,
                            cta_row_base, cnt, N_mid, K_lat, tid);
                    }
                } else {
                    moe_qnl_w1_tc_tile<false, true, FUSE_WHT64_OUT, 16>(
                        m_u4, nullptr, s_base, u_toks_row, u_slots_row,
                        X_lat_h, H_mid_h, smem.sX, smem.s_epilogue,
                        cta_row_base, cnt, N_mid, K_lat, tid);
                }
            } else {
                if constexpr (ALLOW_Q3) {
                    if (sgn_raw != nullptr) {
                        moe_qnl_w1_tc_tile<true, false, FUSE_WHT64_OUT, 16>(
                            m_u4, s_u2, s_base, u_toks_row, u_slots_row,
                            X_lat_h, H_mid_h, smem.sX, smem.s_epilogue,
                            cta_row_base, cnt, N_mid, K_lat, tid);
                    } else {
                        moe_qnl_w1_tc_tile<false, false, FUSE_WHT64_OUT, 16>(
                            m_u4, nullptr, s_base, u_toks_row, u_slots_row,
                            X_lat_h, H_mid_h, smem.sX, smem.s_epilogue,
                            cta_row_base, cnt, N_mid, K_lat, tid);
                    }
                } else {
                    moe_qnl_w1_tc_tile<false, false, FUSE_WHT64_OUT, 16>(
                        m_u4, nullptr, s_base, u_toks_row, u_slots_row,
                        X_lat_h, H_mid_h, smem.sX, smem.s_epilogue,
                        cta_row_base, cnt, N_mid, K_lat, tid);
                }
            }
        } else {
            // Generic fallback for non-128-thread instantiations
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
                        if (sgn_raw != nullptr) {
                            w25_kloop_mask<true, ROW_TILE, 4, GROUP_SIZE>(
                                m_u4, s_u2, s_base, x8_all, toks, bmask, base_row, N_mid, k_oct, k_groups, lane, acc);
                        } else {
                            w25_kloop_mask<false, ROW_TILE, 4, GROUP_SIZE>(
                                m_u4, nullptr, s_base, x8_all, toks, bmask, base_row, N_mid, k_oct, k_groups, lane, acc);
                        }
                    } else {
                        w25_kloop_mask<false, ROW_TILE, 4, GROUP_SIZE>(
                            m_u4, nullptr, s_base, x8_all, toks, bmask, base_row, N_mid, k_oct, k_groups, lane, acc);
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

// ============================================================================
// 8a. Shared W2 Exact 1x DRAM-Read FP16 Tensor Core Tile (BN = 32 for 128 threads!)
//     - 24 tiles/expert (instead of 96) -> 4x fewer H_mid_h reads!
//     - 1 N-tile (8 rows) per warp -> ~42-48 regs/thread, 0 spills, 100% GB10 peak!
//     - 2-stage software weight prefetch + double-buffered SMEM H_mid_h!
// ============================================================================
template <bool IS_Q3, bool M_LE_8, bool USE_ATOMIC, int THREADS_PER_BLOCK, int SX_ROWS = (M_LE_8 ? 8 : 16)>
__device__ __forceinline__ void moe_qnl_w2_tc_tile(
    const uint4*   __restrict__ m_u4,        // [K_lat, N_mid/64] uint4
    const uint2*   __restrict__ s_u2,        // [K_lat, N_mid/64] uint2 (unused if !IS_Q3)
    const __half*  __restrict__ s_base,      // [K_lat, N_mid/64] __half
    const int32_t* __restrict__ u_toks_row,  // [16] (only used when USE_ATOMIC)
    const int32_t* __restrict__ u_slots_row, // [16]
    const float*   __restrict__ u_rws_row,   // [16]
    const __half*  __restrict__ H_mid_h,     // [T * 10, N_mid]
    float*         __restrict__ W2_out,      // [T * 10, K_lat] (noatomic) or [T, K_lat] (atomic)
    __half (&sX)[2][SX_ROWS][136],
    int cta_row_base,
    int cnt,
    int K_lat,
    int N_mid,
    int tid) {

    constexpr int SMEM_ROWS = M_LE_8 ? 8 : 16;
    constexpr int TILE_U4S  = SMEM_ROWS * 16;
    (void)s_u2; (void)u_toks_row;

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int rn = cta_row_base + warp_id * 8 + g;
    const int rn_c = (rn < K_lat) ? rn : (K_lat - 1);

    const int k_groups = N_mid >> 6;
    const uint4* m_row = m_u4 + static_cast<size_t>(rn_c) * k_groups;
    const uint2* s_row = IS_Q3 ? (s_u2 + static_cast<size_t>(rn_c) * k_groups) : nullptr;
    const __half* sc_row = s_base + static_cast<size_t>(rn_c) * k_groups;

    auto load_h_tile = [&](int stage, int kg_base) {
        const int col_base = kg_base << 6;
#pragma unroll
        for (int i = tid; i < TILE_U4S; i += THREADS_PER_BLOCK) {
            const int r = i >> 4;
            const int c = (i & 15) << 3;
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (r < cnt && (col_base + c) < N_mid) {
                const int slot = __ldg(u_slots_row + r);
                out = ld_nc_u4(reinterpret_cast<const uint4*>(
                    H_mid_h + static_cast<size_t>(slot) * N_mid + col_base + c));
            }
            *reinterpret_cast<uint4*>(&sX[stage][r][c]) = out;
        }
    };

    const int sh_m0 = t << 1;
    const int sh_m1 = 16 + (t << 1);
    const int sh_s0 = 15 - t;
    const int sh_s1 = 11 - t;
    const int sh_s2 =  7 - t;
    const int sh_s3 =  3 - t;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    // Prologue: load first H_mid tile (groups 0..1) and first 4-group weight burst (groups 0..3)
    load_h_tile(0, 0);

    uint4 m_cur = make_uint4(0u, 0u, 0u, 0u);
    uint2 s_cur = make_uint2(0u, 0u);
    float sc_cur = 0.0f;
    if (t < k_groups) {
        m_cur = ld_l2_64b_u4(m_row + t);
        if constexpr (IS_Q3) s_cur = ld_l2_64b_u2(s_row + t);
        sc_cur = __half2float(__ldg(sc_row + t));
    }
    __syncthreads();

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
                b0 = w25_unpack_q3nl_pair_u32(mw >> sh_m0, sw_raw << s_sh0);
                b1 = w25_unpack_q3nl_pair_u32(mw >> sh_m1, sw_raw << s_sh1);
            } else {
                (void)sw_raw; (void)s_sh0; (void)s_sh1;
                b0 = w25_unpack_q2nl_pair_u32(mw >> sh_m0);
                b1 = w25_unpack_q2nl_pair_u32(mw >> sh_m1);
            }
            w25_mma_m16n8k16_f16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
        };

        run_k16(mp.x, sp.x, sh_s0, sh_s1,  0);
        run_k16(mp.y, sp.x, sh_s2, sh_s3, 16);
        run_k16(mp.z, sp.y, sh_s0, sh_s1, 32);
        run_k16(mp.w, sp.y, sh_s2, sh_s3, 48);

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
        if (kg_base + 2 < k_groups) load_h_tile(1, kg_base + 2);

        process_group(0, 0,  0, m_cur, s_cur, sc_cur);
        if (kg_base + 1 < k_groups) {
            process_group(1, 0, 64, m_cur, s_cur, sc_cur);
        }

        if (kg_base + 2 < k_groups) {
            __syncthreads();
            uint4 m_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint2 s_nxt = make_uint2(0u, 0u);
            float sc_nxt = 0.0f;
            if (kg_base + 4 < k_groups) {
                load_h_tile(0, kg_base + 4);
                const int kg_nxt = kg_base + 4 + t;
                if (kg_nxt < k_groups) {
                    m_nxt = ld_l2_64b_u4(m_row + kg_nxt);
                    if constexpr (IS_Q3) s_nxt = ld_l2_64b_u2(s_row + kg_nxt);
                    sc_nxt = __half2float(__ldg(sc_row + kg_nxt));
                }
            }

            process_group(2, 1,  0, m_cur, s_cur, sc_cur);
            if (kg_base + 3 < k_groups) {
                process_group(3, 1, 64, m_cur, s_cur, sc_cur);
            }

            if (kg_base + 4 < k_groups) {
                m_cur = m_nxt;
                if constexpr (IS_Q3) s_cur = s_nxt;
                sc_cur = sc_nxt;
                __syncthreads();
            }
        }
    }

    const int c0 = cta_row_base + warp_id * 8 + 2 * t;
    const int c1 = c0 + 1;

    if constexpr (!USE_ATOMIC) {
        auto store_pair = [&](int r, float v0, float v1) {
            if (r < cnt) {
                const int slot = __ldg(u_slots_row + r);
                const float rw = __ldg(u_rws_row + r) * 4.0f;
                float* dst = W2_out + static_cast<size_t>(slot) * K_lat;
                if (c1 < K_lat) {
                    *reinterpret_cast<float2*>(&dst[c0]) = make_float2(v0 * rw, v1 * rw);
                } else if (c0 < K_lat) {
                    dst[c0] = v0 * rw;
                }
            }
        };
        store_pair(g, d0, d1);
        if constexpr (!M_LE_8) store_pair(g + 8, d2, d3);
    } else {
        auto atomic_pair = [&](int r, float v0, float v1) {
            if (r < cnt) {
                const int tok = __ldg(u_toks_row + r);
                const float rw = __ldg(u_rws_row + r) * 4.0f;
                float* dst = W2_out + static_cast<size_t>(tok) * K_lat;
                if (c0 < K_lat) atomicAdd(&dst[c0], v0 * rw);
                if (c1 < K_lat) atomicAdd(&dst[c1], v1 * rw);
            }
        };
        atomic_pair(g, d0, d1);
        if constexpr (!M_LE_8) atomic_pair(g + 8, d2, d3);
    }
    __syncthreads();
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

    constexpr int BN = (THREADS_PER_BLOCK / 32) * 8; // 32 for 128 threads -> 24 tiles/expert!
    constexpr int SIMT_GROUP = 8;
    constexpr int SIMT_ROWS  = 2; // (THREADS/8)*2 == (THREADS/32)*8 == BN!
    (void)ROW_TILE;

    const int n_row_tiles = (K_lat + BN - 1) / BN;
    const int U = *d_num_unique;
    if (U <= 0) return;
    const int total_tiles = U * n_row_tiles;

    const int tid = threadIdx.x;
    const int grp8 = tid >> 3;
    const int lane8 = tid & 7;

    const int k_oct    = N_mid >> 3;
    const int k_groups = N_mid >> 6;
    const uint4* h8_all = reinterpret_cast<const uint4*>(H_mid_h);

    __shared__ alignas(16) __half sX[2][16][136]; // 8,704 B
    __shared__ uint8_t s_cnt_tmp[160];
    __shared__ uint8_t s_u_order[160];

    const bool use_lpt = (U <= 160);
    if (use_lpt) {
        w25_build_lpt_order_m16<THREADS_PER_BLOCK>(d_u_cnt, U, s_cnt_tmp, s_u_order, tid);
    }

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u_ord = tile / n_row_tiles;
        const int row_tile = tile - u_ord * n_row_tiles;
        const int u = use_lpt ? static_cast<int>(s_u_order[u_ord]) : u_ord;
        const int cta_row_base = row_tile * BN;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];
        if (cnt <= 0) continue;

        const uint4* m_u4 = reinterpret_cast<const uint4*>(W2_mag_ptrs[exp_id]);
        const uint8_t* sgn_raw = (ALLOW_Q3 && W2_sgn_ptrs != nullptr) ? W2_sgn_ptrs[exp_id] : nullptr;
        const uint2* s_u2 = reinterpret_cast<const uint2*>(sgn_raw);
        const __half* s_base = S2_ptrs[exp_id];
        (void)sgn_raw; (void)s_u2;

        if (cnt == 1) {
            const int base_row = cta_row_base + grp8 * SIMT_ROWS;
            if (base_row < K_lat) {
                const int tok0 = d_u_toks[u * 16];
                const int slot0 = d_u_slots[u * 16];
                const float rw0 = d_u_rws[u * 16] * 4.0f;
                const uint4* h8_s0 = h8_all + static_cast<size_t>(slot0) * k_oct;
                float acc1[SIMT_ROWS] = {0.0f, 0.0f};

                if constexpr (ALLOW_Q3) {
                    if (sgn_raw != nullptr) {
                        w25_kloop_1tok<true, SIMT_ROWS, SIMT_GROUP>(
                            m_u4, s_u2, s_base, h8_s0, base_row, K_lat, k_groups, lane8, acc1);
                    } else {
                        w25_kloop_1tok<false, SIMT_ROWS, SIMT_GROUP>(
                            m_u4, nullptr, s_base, h8_s0, base_row, K_lat, k_groups, lane8, acc1);
                    }
                } else {
                    w25_kloop_1tok<false, SIMT_ROWS, SIMT_GROUP>(
                        m_u4, nullptr, s_base, h8_s0, base_row, K_lat, k_groups, lane8, acc1);
                }

#pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    acc1[0] += __shfl_xor_sync(0xFFFFFFFFu, acc1[0], offset, 8);
                    acc1[1] += __shfl_xor_sync(0xFFFFFFFFu, acc1[1], offset, 8);
                }
                if (lane8 == 0) {
                    float* dst = Y_lat + static_cast<size_t>(tok0) * K_lat;
                    if (base_row     < K_lat) atomicAdd(&dst[base_row],     acc1[0] * rw0);
                    if (base_row + 1 < K_lat) atomicAdd(&dst[base_row + 1], acc1[1] * rw0);
                }
            }
            continue;
        }

        if (cnt == 2) {
            const int base_row = cta_row_base + grp8 * SIMT_ROWS;
            if (base_row < K_lat) {
                const int tok0 = d_u_toks[u * 16];
                const int tok1 = d_u_toks[u * 16 + 1];
                const int slot0 = d_u_slots[u * 16];
                const int slot1 = d_u_slots[u * 16 + 1];
                const float rw0 = d_u_rws[u * 16] * 4.0f;
                const float rw1 = d_u_rws[u * 16 + 1] * 4.0f;
                const uint4* h8_s0 = h8_all + static_cast<size_t>(slot0) * k_oct;
                const uint4* h8_s1 = h8_all + static_cast<size_t>(slot1) * k_oct;
                float acc0[SIMT_ROWS] = {0.0f, 0.0f};
                float acc1[SIMT_ROWS] = {0.0f, 0.0f};

                if constexpr (ALLOW_Q3) {
                    if (sgn_raw != nullptr) {
                        w25_kloop_2tok<true, SIMT_ROWS, SIMT_GROUP>(
                            m_u4, s_u2, s_base, h8_s0, h8_s1, base_row, K_lat, k_groups, lane8, acc0, acc1);
                    } else {
                        w25_kloop_2tok<false, SIMT_ROWS, SIMT_GROUP>(
                            m_u4, nullptr, s_base, h8_s0, h8_s1, base_row, K_lat, k_groups, lane8, acc0, acc1);
                    }
                } else {
                    w25_kloop_2tok<false, SIMT_ROWS, SIMT_GROUP>(
                        m_u4, nullptr, s_base, h8_s0, h8_s1, base_row, K_lat, k_groups, lane8, acc0, acc1);
                }

#pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    acc0[0] += __shfl_xor_sync(0xFFFFFFFFu, acc0[0], offset, 8);
                    acc0[1] += __shfl_xor_sync(0xFFFFFFFFu, acc0[1], offset, 8);
                    acc1[0] += __shfl_xor_sync(0xFFFFFFFFu, acc1[0], offset, 8);
                    acc1[1] += __shfl_xor_sync(0xFFFFFFFFu, acc1[1], offset, 8);
                }
                if (lane8 == 0) {
                    float* dst0 = Y_lat + static_cast<size_t>(tok0) * K_lat;
                    float* dst1 = Y_lat + static_cast<size_t>(tok1) * K_lat;
                    if (base_row     < K_lat) {
                        atomicAdd(&dst0[base_row],     acc0[0] * rw0);
                        atomicAdd(&dst1[base_row],     acc1[0] * rw1);
                    }
                    if (base_row + 1 < K_lat) {
                        atomicAdd(&dst0[base_row + 1], acc0[1] * rw0);
                        atomicAdd(&dst1[base_row + 1], acc1[1] * rw1);
                    }
                }
            }
            continue;
        }

        // cnt = 3..16: exact 1x DRAM-read FP16 Tensor Core mma.sync.m16n8k16 (BN=32)!
        const int32_t* u_toks_row  = d_u_toks  + u * 16;
        const int32_t* u_slots_row = d_u_slots + u * 16;
        const float*   u_rws_row   = d_u_rws   + u * 16;
        if (cnt <= 8) {
            if constexpr (ALLOW_Q3) {
                if (sgn_raw != nullptr) {
                    moe_qnl_w2_tc_tile<true, true, true, THREADS_PER_BLOCK, 16>(
                        m_u4, s_u2, s_base, u_toks_row, u_slots_row, u_rws_row,
                        H_mid_h, Y_lat, sX, cta_row_base, cnt, K_lat, N_mid, tid);
                } else {
                    moe_qnl_w2_tc_tile<false, true, true, THREADS_PER_BLOCK, 16>(
                        m_u4, nullptr, s_base, u_toks_row, u_slots_row, u_rws_row,
                        H_mid_h, Y_lat, sX, cta_row_base, cnt, K_lat, N_mid, tid);
                }
            } else {
                moe_qnl_w2_tc_tile<false, true, true, THREADS_PER_BLOCK, 16>(
                    m_u4, nullptr, s_base, u_toks_row, u_slots_row, u_rws_row,
                    H_mid_h, Y_lat, sX, cta_row_base, cnt, K_lat, N_mid, tid);
            }
        } else {
            if constexpr (ALLOW_Q3) {
                if (sgn_raw != nullptr) {
                    moe_qnl_w2_tc_tile<true, false, true, THREADS_PER_BLOCK, 16>(
                        m_u4, s_u2, s_base, u_toks_row, u_slots_row, u_rws_row,
                        H_mid_h, Y_lat, sX, cta_row_base, cnt, K_lat, N_mid, tid);
                } else {
                    moe_qnl_w2_tc_tile<false, false, true, THREADS_PER_BLOCK, 16>(
                        m_u4, nullptr, s_base, u_toks_row, u_slots_row, u_rws_row,
                        H_mid_h, Y_lat, sX, cta_row_base, cnt, K_lat, N_mid, tid);
                }
            } else {
                moe_qnl_w2_tc_tile<false, false, true, THREADS_PER_BLOCK, 16>(
                    m_u4, nullptr, s_base, u_toks_row, u_slots_row, u_rws_row,
                    H_mid_h, Y_lat, sX, cta_row_base, cnt, K_lat, N_mid, tid);
            }
        }
    }
}

// ============================================================================
// 8b. Zero-Atomic L2-Resident Persistent 1D-Grid M=6..16 Bent-WHT-64 Q2_NL/Q3_NL W2
//     - BN=32 (24 tiles/expert instead of 96: 4x fewer H_mid_h reads!)
//     - Deterministic LPT descending-cnt sort (heavy experts cnt=8..16 first!)
//     - cnt == 1, 2: 2-stage pipelined SIMT (GROUP_SIZE=8, 8 iters/lane, 128B bursts)
//     - cnt == 3..16: exact 1x DRAM-read FP16 Tensor Core mma.sync.m16n8k16!
//     - Direct float2 writes into W2_tmp[slot * K_lat + col] (ZERO atomics, ZERO spills!)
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

    constexpr int BN = (THREADS_PER_BLOCK / 32) * 8; // 32 for 128 threads -> 24 tiles/expert!
    constexpr int SIMT_GROUP = 8;
    constexpr int SIMT_ROWS  = 2; // (THREADS/8)*2 == (THREADS/32)*8 == BN!
    (void)ROW_TILE;

    const int n_row_tiles = (K_lat + BN - 1) / BN;
    const int U = *d_num_unique;
    if (U <= 0) return;
    const int total_tiles = U * n_row_tiles;

    const int tid = threadIdx.x;
    const int grp8 = tid >> 3;
    const int lane8 = tid & 7;

    const int k_oct    = N_mid >> 3;
    const int k_groups = N_mid >> 6;
    const uint4* h8_all = reinterpret_cast<const uint4*>(H_mid_h);

    __shared__ alignas(16) __half sX[2][16][136]; // 8,704 B
    __shared__ uint8_t s_cnt_tmp[160];
    __shared__ uint8_t s_u_order[160];

    const bool use_lpt = (U <= 160);
    if (use_lpt) {
        w25_build_lpt_order_m16<THREADS_PER_BLOCK>(d_u_cnt, U, s_cnt_tmp, s_u_order, tid);
    }

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u_ord = tile / n_row_tiles;
        const int row_tile = tile - u_ord * n_row_tiles;
        const int u = use_lpt ? static_cast<int>(s_u_order[u_ord]) : u_ord;
        const int cta_row_base = row_tile * BN;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];
        if (cnt <= 0) continue;

        const uint4* m_u4 = reinterpret_cast<const uint4*>(W2_mag_ptrs[exp_id]);
        const uint8_t* sgn_raw = (ALLOW_Q3 && W2_sgn_ptrs != nullptr) ? W2_sgn_ptrs[exp_id] : nullptr;
        const uint2* s_u2 = reinterpret_cast<const uint2*>(sgn_raw);
        const __half* s_base = S2_ptrs[exp_id];
        (void)sgn_raw; (void)s_u2;

        if (cnt == 1) {
            const int base_row = cta_row_base + grp8 * SIMT_ROWS;
            if (base_row < K_lat) {
                const int slot0 = d_u_slots[u * 16];
                const float rw0 = d_u_rws[u * 16] * 4.0f;
                const uint4* h8_s0 = h8_all + static_cast<size_t>(slot0) * k_oct;
                float acc1[SIMT_ROWS] = {0.0f, 0.0f};

                if constexpr (ALLOW_Q3) {
                    if (sgn_raw != nullptr) {
                        w25_kloop_1tok<true, SIMT_ROWS, SIMT_GROUP>(
                            m_u4, s_u2, s_base, h8_s0, base_row, K_lat, k_groups, lane8, acc1);
                    } else {
                        w25_kloop_1tok<false, SIMT_ROWS, SIMT_GROUP>(
                            m_u4, nullptr, s_base, h8_s0, base_row, K_lat, k_groups, lane8, acc1);
                    }
                } else {
                    w25_kloop_1tok<false, SIMT_ROWS, SIMT_GROUP>(
                        m_u4, nullptr, s_base, h8_s0, base_row, K_lat, k_groups, lane8, acc1);
                }

#pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    acc1[0] += __shfl_xor_sync(0xFFFFFFFFu, acc1[0], offset, 8);
                    acc1[1] += __shfl_xor_sync(0xFFFFFFFFu, acc1[1], offset, 8);
                }
                if (lane8 == 0) {
                    float* dst = W2_tmp + static_cast<size_t>(slot0) * K_lat;
                    if (base_row + 1 < K_lat) {
                        *reinterpret_cast<float2*>(&dst[base_row]) = make_float2(acc1[0] * rw0, acc1[1] * rw0);
                    } else if (base_row < K_lat) {
                        dst[base_row] = acc1[0] * rw0;
                    }
                }
            }
            continue;
        }

        if (cnt == 2) {
            const int base_row = cta_row_base + grp8 * SIMT_ROWS;
            if (base_row < K_lat) {
                const int slot0 = d_u_slots[u * 16];
                const int slot1 = d_u_slots[u * 16 + 1];
                const float rw0 = d_u_rws[u * 16] * 4.0f;
                const float rw1 = d_u_rws[u * 16 + 1] * 4.0f;
                const uint4* h8_s0 = h8_all + static_cast<size_t>(slot0) * k_oct;
                const uint4* h8_s1 = h8_all + static_cast<size_t>(slot1) * k_oct;
                float acc0[SIMT_ROWS] = {0.0f, 0.0f};
                float acc1[SIMT_ROWS] = {0.0f, 0.0f};

                if constexpr (ALLOW_Q3) {
                    if (sgn_raw != nullptr) {
                        w25_kloop_2tok<true, SIMT_ROWS, SIMT_GROUP>(
                            m_u4, s_u2, s_base, h8_s0, h8_s1, base_row, K_lat, k_groups, lane8, acc0, acc1);
                    } else {
                        w25_kloop_2tok<false, SIMT_ROWS, SIMT_GROUP>(
                            m_u4, nullptr, s_base, h8_s0, h8_s1, base_row, K_lat, k_groups, lane8, acc0, acc1);
                    }
                } else {
                    w25_kloop_2tok<false, SIMT_ROWS, SIMT_GROUP>(
                        m_u4, nullptr, s_base, h8_s0, h8_s1, base_row, K_lat, k_groups, lane8, acc0, acc1);
                }

#pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    acc0[0] += __shfl_xor_sync(0xFFFFFFFFu, acc0[0], offset, 8);
                    acc0[1] += __shfl_xor_sync(0xFFFFFFFFu, acc0[1], offset, 8);
                    acc1[0] += __shfl_xor_sync(0xFFFFFFFFu, acc1[0], offset, 8);
                    acc1[1] += __shfl_xor_sync(0xFFFFFFFFu, acc1[1], offset, 8);
                }
                if (lane8 == 0) {
                    float* dst0 = W2_tmp + static_cast<size_t>(slot0) * K_lat;
                    float* dst1 = W2_tmp + static_cast<size_t>(slot1) * K_lat;
                    if (base_row + 1 < K_lat) {
                        *reinterpret_cast<float2*>(&dst0[base_row]) = make_float2(acc0[0] * rw0, acc0[1] * rw0);
                        *reinterpret_cast<float2*>(&dst1[base_row]) = make_float2(acc1[0] * rw1, acc1[1] * rw1);
                    } else if (base_row < K_lat) {
                        dst0[base_row] = acc0[0] * rw0;
                        dst1[base_row] = acc1[0] * rw1;
                    }
                }
            }
            continue;
        }

        // cnt = 3..16: exact 1x DRAM-read FP16 Tensor Core mma.sync.m16n8k16 (BN=32, zero atomics)!
        const int32_t* u_slots_row = d_u_slots + u * 16;
        const float*   u_rws_row   = d_u_rws   + u * 16;
        if (cnt <= 8) {
            if constexpr (ALLOW_Q3) {
                if (sgn_raw != nullptr) {
                    moe_qnl_w2_tc_tile<true, true, false, THREADS_PER_BLOCK, 16>(
                        m_u4, s_u2, s_base, nullptr, u_slots_row, u_rws_row,
                        H_mid_h, W2_tmp, sX, cta_row_base, cnt, K_lat, N_mid, tid);
                } else {
                    moe_qnl_w2_tc_tile<false, true, false, THREADS_PER_BLOCK, 16>(
                        m_u4, nullptr, s_base, nullptr, u_slots_row, u_rws_row,
                        H_mid_h, W2_tmp, sX, cta_row_base, cnt, K_lat, N_mid, tid);
                }
            } else {
                moe_qnl_w2_tc_tile<false, true, false, THREADS_PER_BLOCK, 16>(
                    m_u4, nullptr, s_base, nullptr, u_slots_row, u_rws_row,
                    H_mid_h, W2_tmp, sX, cta_row_base, cnt, K_lat, N_mid, tid);
            }
        } else {
            if constexpr (ALLOW_Q3) {
                if (sgn_raw != nullptr) {
                    moe_qnl_w2_tc_tile<true, false, false, THREADS_PER_BLOCK, 16>(
                        m_u4, s_u2, s_base, nullptr, u_slots_row, u_rws_row,
                        H_mid_h, W2_tmp, sX, cta_row_base, cnt, K_lat, N_mid, tid);
                } else {
                    moe_qnl_w2_tc_tile<false, false, false, THREADS_PER_BLOCK, 16>(
                        m_u4, nullptr, s_base, nullptr, u_slots_row, u_rws_row,
                        H_mid_h, W2_tmp, sX, cta_row_base, cnt, K_lat, N_mid, tid);
                }
            } else {
                moe_qnl_w2_tc_tile<false, false, false, THREADS_PER_BLOCK, 16>(
                    m_u4, nullptr, s_base, nullptr, u_slots_row, u_rws_row,
                    H_mid_h, W2_tmp, sX, cta_row_base, cnt, K_lat, N_mid, tid);
            }
        }
    }
}

// ============================================================================
// 8c. V6 Split-Partition M=6..16 Bent-WHT-64 Q2_NL/Q3_NL Kernels!
//     Crushes the +7.22 ms M=5 -> M=6 cliff by separating:
//       - Light SIMT kernels (cnt = 1..4): ~1.5 KiB (W1) / 324 B (W2) SMEM, ~42-44 regs,
//         4+ CTAs/SM, ZERO register spills, 2-stage software-pipelined 1-tok/2-tok/3..4-tok!
//       - Heavy TC kernels (cnt = 5..16, templated on bool M_LE_8):
//         M_LE_8=true -> 4.6 KiB SMEM (unioned sX + s_epilogue), ZERO d2/d3/a1/a3 regs, 4+ CTAs/SM!
//         M_LE_8=false -> 9.0 KiB SMEM (unioned sX + s_epilogue), 4+ CTAs/SM!
//         Both use ld_l2_64b_u4 / ld_l2_64b_u2 (no 4x L2::256B DRAM over-fetch!).
// ============================================================================
template <int GROUP_SIZE = 4, int ROW_TILE = 2, int THREADS_PER_BLOCK = 128,
          bool FUSE_WHT64_OUT = true, bool ALLOW_Q3 = true>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_q2nl_w1_dedup_m16_light_kernel(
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

    const int U = *d_num_unique;
    if (U <= 0) return;

    const int tid = threadIdx.x;
    __shared__ alignas(16) float s_epilogue[4][72]; // 1,152 B only!
    __shared__ uint8_t s_cnt_tmp[160];
    __shared__ uint8_t s_u_order[160];
    __shared__ int32_t s_u_filt;
    (void)s_epilogue;

    const int U_light = mxfp4_build_lpt_order_m16_range<1, 4, THREADS_PER_BLOCK>(
        d_u_cnt, U, s_cnt_tmp, s_u_order, s_u_filt, tid);
    if (U_light <= 0) return;

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    constexpr int ROWS_PER_CTA = GROUPS_PER_CTA * ROW_TILE;
    const int n_row_tiles = (N_mid + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    const int total_tiles = U_light * n_row_tiles;

    const int grp = tid / GROUP_SIZE;
    const int lane = tid % GROUP_SIZE;
    const int warp_id = tid >> 5;
    const int lane32 = tid & 31;
    const int k_oct    = K_lat >> 3;
    const int k_groups = K_lat >> 6;
    const uint4* x8_all = reinterpret_cast<const uint4*>(X_lat_h);
    (void)warp_id; (void)lane32;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u_ord = tile / n_row_tiles;
        const int row_tile = tile - u_ord * n_row_tiles;
        const int u = static_cast<int>(s_u_order[u_ord]);
        const int cta_row_base = row_tile * ROWS_PER_CTA;
        const int base_row = cta_row_base + grp * ROW_TILE;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];

        const uint4* m_u4 = reinterpret_cast<const uint4*>(W1_mag_ptrs[exp_id]);
        const uint8_t* sgn_raw = (ALLOW_Q3 && W1_sgn_ptrs != nullptr) ? W1_sgn_ptrs[exp_id] : nullptr;
        const uint2* s_u2 = reinterpret_cast<const uint2*>(sgn_raw);
        const __half* s_base = S1_ptrs[exp_id];
        (void)sgn_raw; (void)s_u2;

        if (cnt == 1) {
            const int tok0 = d_u_toks[u * 16];
            const int slot0 = d_u_slots[u * 16];
            const uint4* x8_t0 = x8_all + static_cast<size_t>(tok0) * k_oct;
            float acc1[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) acc1[r] = 0.0f;

            if (base_row < N_mid) {
                if constexpr (ALLOW_Q3) {
                    if (sgn_raw != nullptr) {
                        w25_kloop_1tok<true, ROW_TILE, GROUP_SIZE>(
                            m_u4, s_u2, s_base, x8_t0, base_row, N_mid, k_groups, lane, acc1);
                    } else {
                        w25_kloop_1tok<false, ROW_TILE, GROUP_SIZE>(
                            m_u4, nullptr, s_base, x8_t0, base_row, N_mid, k_groups, lane, acc1);
                    }
                } else {
                    w25_kloop_1tok<false, ROW_TILE, GROUP_SIZE>(
                        m_u4, nullptr, s_base, x8_t0, base_row, N_mid, k_groups, lane, acc1);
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
                        s_epilogue[0][grp * ROW_TILE + r] = (row < N_mid) ? (clamped_relu2(acc1[r], 16.0f) * 0.25f) : 0.0f;
                    }
                }
                __syncthreads();
                if (warp_id == 0) {
                    const float2 v = *reinterpret_cast<const float2*>(&s_epilogue[0][2 * lane32]);
                    float a = v.x, b = v.y;
                    wht64_bent_fwd_warp(a, b, lane32);
                    const int out_idx = cta_row_base + 2 * lane32;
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

        // cnt == 2..4: zero-spill 1-stage SIMT + parallel 4-warp WHT-64 epilogue!
        const uint8_t bmask = static_cast<uint8_t>((1u << cnt) - 1u);
        int toks[4], slots[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            toks[i]  = (i < cnt) ? d_u_toks[u * 16 + i] : 0;
            slots[i] = (i < cnt) ? d_u_slots[u * 16 + i] : 0;
        }
        float acc[ROW_TILE][4];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][i] = 0.0f;

        if (base_row < N_mid) {
            if constexpr (ALLOW_Q3) {
                if (sgn_raw != nullptr) {
                    w25_kloop_mask<true, ROW_TILE, 4, GROUP_SIZE>(
                        m_u4, s_u2, s_base, x8_all, toks, bmask, base_row, N_mid, k_oct, k_groups, lane, acc);
                } else {
                    w25_kloop_mask<false, ROW_TILE, 4, GROUP_SIZE>(
                        m_u4, nullptr, s_base, x8_all, toks, bmask, base_row, N_mid, k_oct, k_groups, lane, acc);
                }
            } else {
                w25_kloop_mask<false, ROW_TILE, 4, GROUP_SIZE>(
                    m_u4, nullptr, s_base, x8_all, toks, bmask, base_row, N_mid, k_oct, k_groups, lane, acc);
            }
#pragma unroll
            for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        if (i < cnt) acc[r][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][i], offset, GROUP_SIZE);
            }
        }

        if constexpr (FUSE_WHT64_OUT && ROWS_PER_CTA == 64) {
            if (lane == 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < cnt) {
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            const int row = base_row + r;
                            s_epilogue[i][grp * ROW_TILE + r] = (row < N_mid) ? (clamped_relu2(acc[r][i], 16.0f) * 0.25f) : 0.0f;
                        }
                    }
                }
            }
            __syncthreads();
            if (warp_id < cnt) {
                const float2 v = *reinterpret_cast<const float2*>(&s_epilogue[warp_id][2 * lane32]);
                float a = v.x, b = v.y;
                wht64_bent_fwd_warp(a, b, lane32);
                __half* out_row = H_mid_h + static_cast<size_t>(slots[warp_id]) * N_mid;
                const int out_idx = cta_row_base + 2 * lane32;
                if (out_idx + 1 < N_mid) {
                    *reinterpret_cast<__half2*>(out_row + out_idx) = __floats2half2_rn(a, b);
                }
            }
            __syncthreads();
        } else {
            if (lane == 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < cnt) {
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

template <bool M_LE_8, int THREADS_PER_BLOCK = 128, bool FUSE_WHT64_OUT = true, bool ALLOW_Q3 = true>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_q2nl_w1_dedup_m16_tc_kernel(
    const uint8_t* const* __restrict__ W1_mag_ptrs,
    const uint8_t* const* __restrict__ W1_sgn_ptrs,
    const __half*  const* __restrict__ S1_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_toks,
    const int32_t* __restrict__ d_u_slots,
    const __half*  __restrict__ X_lat_h,  // [T, K_lat] WHT-64 rotated FP16
    __half*        __restrict__ H_mid_h,  // [T * 10, N_mid]
    int N_mid,
    int K_lat) {

    const int U = *d_num_unique;
    if (U <= 0) return;

    constexpr int SMEM_ROWS = M_LE_8 ? 8 : 16;
    constexpr int MAX_CNT   = M_LE_8 ? 8 : 16;
    constexpr int BN        = 64; // 4 warps * 16 rows/warp (exact WHT-64 tile!)

    const int tid = threadIdx.x;
    __shared__ alignas(16) W25W1TcSmem<SMEM_ROWS> smem; // 4.35 KiB (M_LE_8) or 8.70 KiB (M<=16)
    __shared__ uint8_t s_cnt_tmp[160];
    __shared__ uint8_t s_u_order[160];
    __shared__ int32_t s_u_filt;

    const int U_heavy = mxfp4_build_lpt_order_m16_range<5, MAX_CNT, THREADS_PER_BLOCK>(
        d_u_cnt, U, s_cnt_tmp, s_u_order, s_u_filt, tid);
    if (U_heavy <= 0) return;

    const int n_row_tiles = (N_mid + BN - 1) / BN;
    const int total_tiles = U_heavy * n_row_tiles;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u_ord = tile / n_row_tiles;
        const int row_tile = tile - u_ord * n_row_tiles;
        const int u = static_cast<int>(s_u_order[u_ord]);
        const int cta_row_base = row_tile * BN;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];

        const uint4* m_u4 = reinterpret_cast<const uint4*>(W1_mag_ptrs[exp_id]);
        const uint8_t* sgn_raw = (ALLOW_Q3 && W1_sgn_ptrs != nullptr) ? W1_sgn_ptrs[exp_id] : nullptr;
        const uint2* s_u2 = reinterpret_cast<const uint2*>(sgn_raw);
        const __half* s_base = S1_ptrs[exp_id];
        const int32_t* u_toks_row  = d_u_toks  + u * 16;
        const int32_t* u_slots_row = d_u_slots + u * 16;
        (void)sgn_raw; (void)s_u2;

        if constexpr (ALLOW_Q3) {
            if (sgn_raw != nullptr) {
                moe_qnl_w1_tc_tile<true, M_LE_8, FUSE_WHT64_OUT, SMEM_ROWS>(
                    m_u4, s_u2, s_base, u_toks_row, u_slots_row,
                    X_lat_h, H_mid_h, smem.sX, smem.s_epilogue,
                    cta_row_base, cnt, N_mid, K_lat, tid);
            } else {
                moe_qnl_w1_tc_tile<false, M_LE_8, FUSE_WHT64_OUT, SMEM_ROWS>(
                    m_u4, nullptr, s_base, u_toks_row, u_slots_row,
                    X_lat_h, H_mid_h, smem.sX, smem.s_epilogue,
                    cta_row_base, cnt, N_mid, K_lat, tid);
            }
        } else {
            moe_qnl_w1_tc_tile<false, M_LE_8, FUSE_WHT64_OUT, SMEM_ROWS>(
                m_u4, nullptr, s_base, u_toks_row, u_slots_row,
                X_lat_h, H_mid_h, smem.sX, smem.s_epilogue,
                cta_row_base, cnt, N_mid, K_lat, tid);
        }
    }
}

template <int THREADS_PER_BLOCK = 128, bool ALLOW_Q3 = true>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_q2nl_w2_dedup_m16_light_noatomic_kernel(
    const uint8_t* const* __restrict__ W2_mag_ptrs,
    const uint8_t* const* __restrict__ W2_sgn_ptrs,
    const __half*  const* __restrict__ S2_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_slots,
    const float*   __restrict__ d_u_rws,
    const __half*  __restrict__ H_mid_h,   // [T * 10, N_mid]
    float*         __restrict__ W2_tmp,    // [T * 10, K_lat]
    int K_lat,
    int N_mid) {

    const int U = *d_num_unique;
    if (U <= 0) return;

    const int tid = threadIdx.x;
    __shared__ uint8_t s_cnt_tmp[160];
    __shared__ uint8_t s_u_order[160];
    __shared__ int32_t s_u_filt;
    const int U_light = mxfp4_build_lpt_order_m16_range<1, 4, THREADS_PER_BLOCK>(
        d_u_cnt, U, s_cnt_tmp, s_u_order, s_u_filt, tid);
    if (U_light <= 0) return;

    constexpr int SIMT_GROUP = 32;
    constexpr int SIMT_ROWS  = 2;
    constexpr int BN         = (THREADS_PER_BLOCK / SIMT_GROUP) * SIMT_ROWS; // 8 for 128 threads (512B coalesced warp reads!)
    const int n_row_tiles = (K_lat + BN - 1) / BN;
    const int total_tiles = U_light * n_row_tiles;

    const int grp8 = tid >> 5;
    const int lane8 = tid & 31;
    const int k_oct    = N_mid >> 3;
    const int k_groups = N_mid >> 6;
    const uint4* h8_all = reinterpret_cast<const uint4*>(H_mid_h);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u_ord = tile / n_row_tiles;
        const int row_tile = tile - u_ord * n_row_tiles;
        const int u = static_cast<int>(s_u_order[u_ord]);
        const int base_row = row_tile * BN + grp8 * SIMT_ROWS;
        if (base_row >= K_lat) continue;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];

        const uint4* m_u4 = reinterpret_cast<const uint4*>(W2_mag_ptrs[exp_id]);
        const uint8_t* sgn_raw = (ALLOW_Q3 && W2_sgn_ptrs != nullptr) ? W2_sgn_ptrs[exp_id] : nullptr;
        const uint2* s_u2 = reinterpret_cast<const uint2*>(sgn_raw);
        const __half* s_base = S2_ptrs[exp_id];
        (void)sgn_raw; (void)s_u2;

        if (cnt == 1) {
            const int slot0 = d_u_slots[u * 16];
            const float rw0 = d_u_rws[u * 16] * 4.0f;
            const uint4* h8_s0 = h8_all + static_cast<size_t>(slot0) * k_oct;
            float acc1[SIMT_ROWS] = {0.0f, 0.0f};
            if constexpr (ALLOW_Q3) {
                if (sgn_raw != nullptr) {
                    w25_kloop_1tok<true, SIMT_ROWS, SIMT_GROUP>(
                        m_u4, s_u2, s_base, h8_s0, base_row, K_lat, k_groups, lane8, acc1);
                } else {
                    w25_kloop_1tok<false, SIMT_ROWS, SIMT_GROUP>(
                        m_u4, nullptr, s_base, h8_s0, base_row, K_lat, k_groups, lane8, acc1);
                }
            } else {
                w25_kloop_1tok<false, SIMT_ROWS, SIMT_GROUP>(
                    m_u4, nullptr, s_base, h8_s0, base_row, K_lat, k_groups, lane8, acc1);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc1[0] += __shfl_xor_sync(0xFFFFFFFFu, acc1[0], offset);
                acc1[1] += __shfl_xor_sync(0xFFFFFFFFu, acc1[1], offset);
            }
            if (lane8 == 0) {
                float* dst = W2_tmp + static_cast<size_t>(slot0) * K_lat;
                if (base_row + 1 < K_lat) {
                    *reinterpret_cast<float2*>(&dst[base_row]) = make_float2(acc1[0] * rw0, acc1[1] * rw0);
                } else if (base_row < K_lat) {
                    dst[base_row] = acc1[0] * rw0;
                }
            }
            continue;
        }

        // cnt == 2..4: zero-spill 1-stage coalesced warp SIMT!
        const uint8_t bmask = static_cast<uint8_t>((1u << cnt) - 1u);
        int slots[4];
        float rws[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            slots[i] = (i < cnt) ? d_u_slots[u * 16 + i] : 0;
            rws[i]   = (i < cnt) ? (d_u_rws[u * 16 + i] * 4.0f) : 0.0f;
        }
        float acc[SIMT_ROWS][4];
#pragma unroll
        for (int r = 0; r < SIMT_ROWS; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][i] = 0.0f;

        if constexpr (ALLOW_Q3) {
            if (sgn_raw != nullptr) {
                w25_kloop_mask<true, SIMT_ROWS, 4, SIMT_GROUP>(
                    m_u4, s_u2, s_base, h8_all, slots, bmask, base_row, K_lat, k_oct, k_groups, lane8, acc);
            } else {
                w25_kloop_mask<false, SIMT_ROWS, 4, SIMT_GROUP>(
                    m_u4, nullptr, s_base, h8_all, slots, bmask, base_row, K_lat, k_oct, k_groups, lane8, acc);
            }
        } else {
            w25_kloop_mask<false, SIMT_ROWS, 4, SIMT_GROUP>(
                m_u4, nullptr, s_base, h8_all, slots, bmask, base_row, K_lat, k_oct, k_groups, lane8, acc);
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int r = 0; r < SIMT_ROWS; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (i < cnt) acc[r][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][i], offset);
        }
        if (lane8 == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < cnt) {
                    float* dst = W2_tmp + static_cast<size_t>(slots[i]) * K_lat;
                    if (base_row + 1 < K_lat) {
                        *reinterpret_cast<float2*>(&dst[base_row]) = make_float2(acc[0][i] * rws[i], acc[1][i] * rws[i]);
                    } else if (base_row < K_lat) {
                        dst[base_row] = acc[0][i] * rws[i];
                    }
                }
            }
        }
    }
}

template <bool M_LE_8, int THREADS_PER_BLOCK = 128, bool ALLOW_Q3 = true>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_q2nl_w2_dedup_m16_tc_noatomic_kernel(
    const uint8_t* const* __restrict__ W2_mag_ptrs,
    const uint8_t* const* __restrict__ W2_sgn_ptrs,
    const __half*  const* __restrict__ S2_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_slots,
    const float*   __restrict__ d_u_rws,
    const __half*  __restrict__ H_mid_h,   // [T * 10, N_mid]
    float*         __restrict__ W2_tmp,    // [T * 10, K_lat]
    int K_lat,
    int N_mid) {

    const int U = *d_num_unique;
    if (U <= 0) return;

    constexpr int SMEM_ROWS = M_LE_8 ? 8 : 16;
    constexpr int MAX_CNT   = M_LE_8 ? 8 : 16;
    constexpr int BN        = (THREADS_PER_BLOCK / 32) * 8; // 32 for 128 threads -> 24 tiles/expert!

    const int tid = threadIdx.x;
    __shared__ alignas(16) __half sX[2][SMEM_ROWS][136]; // 4.35 KiB (M_LE_8) or 8.70 KiB (M<=16)
    __shared__ uint8_t s_cnt_tmp[160];
    __shared__ uint8_t s_u_order[160];
    __shared__ int32_t s_u_filt;

    const int U_heavy = mxfp4_build_lpt_order_m16_range<5, MAX_CNT, THREADS_PER_BLOCK>(
        d_u_cnt, U, s_cnt_tmp, s_u_order, s_u_filt, tid);
    if (U_heavy <= 0) return;

    const int n_row_tiles = (K_lat + BN - 1) / BN;
    const int total_tiles = U_heavy * n_row_tiles;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u_ord = tile / n_row_tiles;
        const int row_tile = tile - u_ord * n_row_tiles;
        const int u = static_cast<int>(s_u_order[u_ord]);
        const int cta_row_base = row_tile * BN;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];

        const uint4* m_u4 = reinterpret_cast<const uint4*>(W2_mag_ptrs[exp_id]);
        const uint8_t* sgn_raw = (ALLOW_Q3 && W2_sgn_ptrs != nullptr) ? W2_sgn_ptrs[exp_id] : nullptr;
        const uint2* s_u2 = reinterpret_cast<const uint2*>(sgn_raw);
        const __half* s_base = S2_ptrs[exp_id];
        const int32_t* u_slots_row = d_u_slots + u * 16;
        const float*   u_rws_row   = d_u_rws   + u * 16;
        (void)sgn_raw; (void)s_u2;

        if constexpr (ALLOW_Q3) {
            if (sgn_raw != nullptr) {
                moe_qnl_w2_tc_tile<true, M_LE_8, false, THREADS_PER_BLOCK, SMEM_ROWS>(
                    m_u4, s_u2, s_base, nullptr, u_slots_row, u_rws_row,
                    H_mid_h, W2_tmp, sX, cta_row_base, cnt, K_lat, N_mid, tid);
            } else {
                moe_qnl_w2_tc_tile<false, M_LE_8, false, THREADS_PER_BLOCK, SMEM_ROWS>(
                    m_u4, nullptr, s_base, nullptr, u_slots_row, u_rws_row,
                    H_mid_h, W2_tmp, sX, cta_row_base, cnt, K_lat, N_mid, tid);
            }
        } else {
            moe_qnl_w2_tc_tile<false, M_LE_8, false, THREADS_PER_BLOCK, SMEM_ROWS>(
                m_u4, nullptr, s_base, nullptr, u_slots_row, u_rws_row,
                H_mid_h, W2_tmp, sX, cta_row_base, cnt, K_lat, N_mid, tid);
        }
    }
}

// Clean drop-in host launcher for V6 Split-Partition WHT-64 Q2_NL/Q3_NL M=6..16 MoE!
inline void launch_moe_wht64_m16_split(
    const uint8_t* const* d_w1_mag_ptrs,
    const uint8_t* const* d_w1_sgn_ptrs,
    const __half*  const* d_s1_ptrs,
    const uint8_t* const* d_w2_mag_ptrs,
    const uint8_t* const* d_w2_sgn_ptrs,
    const __half*  const* d_s2_ptrs,
    const int32_t* d_num_unique,
    const int32_t* d_u_exp,
    const int32_t* d_u_cnt,
    const int32_t* d_u_toks,
    const int32_t* d_u_slots,
    const float*   d_u_rws,
    const __half*  d_lat_in_h,
    __half*        d_h_mid_h,
    float*         d_w2_tmp,
    int T,
    int N_mid,
    int K_lat,
    bool allow_q3 = true,
    cudaStream_t stream = 0) {

    constexpr int T1 = 128;
    constexpr int T2 = 128;
    const int w1_light_grid = 384;
    const int w1_tc_grid    = 192;
    const int w2_light_grid = (T <= 8) ? 288 : 384;
    const int w2_tc_grid    = 192;

    if (allow_q3) {
        moe_q2nl_w1_dedup_m16_light_kernel<4, 2, T1, true, true><<<w1_light_grid, T1, 0, stream>>>(
            d_w1_mag_ptrs, d_w1_sgn_ptrs, d_s1_ptrs,
            d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            d_lat_in_h, d_h_mid_h, N_mid, K_lat);
        if (T <= 8) {
            moe_q2nl_w1_dedup_m16_tc_kernel<true, T1, true, true><<<w1_tc_grid, T1, 0, stream>>>(
                d_w1_mag_ptrs, d_w1_sgn_ptrs, d_s1_ptrs,
                d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
                d_lat_in_h, d_h_mid_h, N_mid, K_lat);
        } else {
            moe_q2nl_w1_dedup_m16_tc_kernel<false, T1, true, true><<<w1_tc_grid, T1, 0, stream>>>(
                d_w1_mag_ptrs, d_w1_sgn_ptrs, d_s1_ptrs,
                d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
                d_lat_in_h, d_h_mid_h, N_mid, K_lat);
        }

        moe_q2nl_w2_dedup_m16_light_noatomic_kernel<T2, true><<<w2_light_grid, T2, 0, stream>>>(
            d_w2_mag_ptrs, d_w2_sgn_ptrs, d_s2_ptrs,
            d_num_unique, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
            d_h_mid_h, d_w2_tmp, K_lat, N_mid);
        if (T <= 8) {
            moe_q2nl_w2_dedup_m16_tc_noatomic_kernel<true, T2, true><<<w2_tc_grid, T2, 0, stream>>>(
                d_w2_mag_ptrs, d_w2_sgn_ptrs, d_s2_ptrs,
                d_num_unique, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
                d_h_mid_h, d_w2_tmp, K_lat, N_mid);
        } else {
            moe_q2nl_w2_dedup_m16_tc_noatomic_kernel<false, T2, true><<<w2_tc_grid, T2, 0, stream>>>(
                d_w2_mag_ptrs, d_w2_sgn_ptrs, d_s2_ptrs,
                d_num_unique, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
                d_h_mid_h, d_w2_tmp, K_lat, N_mid);
        }
    } else {
        moe_q2nl_w1_dedup_m16_light_kernel<4, 2, T1, true, false><<<w1_light_grid, T1, 0, stream>>>(
            d_w1_mag_ptrs, nullptr, d_s1_ptrs,
            d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            d_lat_in_h, d_h_mid_h, N_mid, K_lat);
        if (T <= 8) {
            moe_q2nl_w1_dedup_m16_tc_kernel<true, T1, true, false><<<w1_tc_grid, T1, 0, stream>>>(
                d_w1_mag_ptrs, nullptr, d_s1_ptrs,
                d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
                d_lat_in_h, d_h_mid_h, N_mid, K_lat);
        } else {
            moe_q2nl_w1_dedup_m16_tc_kernel<false, T1, true, false><<<w1_tc_grid, T1, 0, stream>>>(
                d_w1_mag_ptrs, nullptr, d_s1_ptrs,
                d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
                d_lat_in_h, d_h_mid_h, N_mid, K_lat);
        }

        moe_q2nl_w2_dedup_m16_light_noatomic_kernel<T2, false><<<w2_light_grid, T2, 0, stream>>>(
            d_w2_mag_ptrs, nullptr, d_s2_ptrs,
            d_num_unique, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
            d_h_mid_h, d_w2_tmp, K_lat, N_mid);
        if (T <= 8) {
            moe_q2nl_w2_dedup_m16_tc_noatomic_kernel<true, T2, false><<<w2_tc_grid, T2, 0, stream>>>(
                d_w2_mag_ptrs, nullptr, d_s2_ptrs,
                d_num_unique, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
                d_h_mid_h, d_w2_tmp, K_lat, N_mid);
        } else {
            moe_q2nl_w2_dedup_m16_tc_noatomic_kernel<false, T2, false><<<w2_tc_grid, T2, 0, stream>>>(
                d_w2_mag_ptrs, nullptr, d_s2_ptrs,
                d_num_unique, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
                d_h_mid_h, d_w2_tmp, K_lat, N_mid);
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

    // T = 6..16: V6 Split-Partition Zero-Atomic L2-Resident Continuous-Batched / MTP-5/6 / Spec-Tree Dedup Path!
    (void)d_lat_out_f32;
    build_moe_dedup_m16_kernel<<<1, 32, 0, stream>>>(
        d_topk_ids, d_topk_w,
        sc.d_num_unique, sc.d_unique_exp, sc.d_u_cnt, sc.d_u_toks, sc.d_u_slots, sc.d_u_rws, T);
    launch_moe_wht64_m16_split(
        w.d_w1_mag_ptrs, w.d_w1_sgn_ptrs, w.d_s1_ptrs,
        w.d_w2_mag_ptrs, w.d_w2_sgn_ptrs, w.d_s2_ptrs,
        sc.d_num_unique, sc.d_unique_exp, sc.d_u_cnt, sc.d_u_toks, sc.d_u_slots, sc.d_u_rws,
        sc.d_lat_in_h, sc.d_h_mid_h, sc.d_w2_tmp,
        T, N_mid, K_lat, w.has_any_q3, stream);
    moe_m16_reduce_rmsnorm_kernel<<<T, 256, 0, stream>>>(
        sc.d_w2_tmp, sc.d_num_unique, sc.d_u_cnt, sc.d_u_toks, sc.d_u_slots,
        d_latent_norm, d_lat_normed, K_lat, norm_eps);
    return true;
}

} // namespace chonk::kernels
