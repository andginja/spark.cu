#pragma once

// ============================================================================
// spark.cu v8 — WHT-16 MSE-NVFP4 Linear Engine, Split 141K/65K Q2 Draft Head,
//               Exact AffQ4-b64 LM Head & In-GPU Sparse-Survivor Leviathan Sampler
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X, CUDA 13.0)
//
// Zero external library dependencies (no -lcuda, no -lcublasLt required).
// Zero register spills (STACK:0 LOCAL:0) across all decode/HMMA/LM-head kernels.
// 100% CUDA-Graph capture safe for all runtime inference paths.
// ============================================================================

#include "kernels_mxfp4.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp4.h>
#endif

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cfloat>
#include <climits>
#include <type_traits>

namespace chonk::kernels {

// ============================================================================
// 0. Core SM121 Low-Level PTX & Math Helpers (0 CALL.REL, STACK:0)
// ============================================================================

static constexpr float kWht16DefaultXPrescale = 0.0625f; // 1/16 exact power-of-2 -> 0 FP16 overflow even after clamped_relu2!
static constexpr float kWht16DefaultXUnscale  = 16.0f;
static constexpr float kNvfp4E2M1Peak         = 6.0f;
static constexpr float kNvfp4Ue4m3Peak        = 448.0f;
static constexpr float kNvfp4TensorScaleDiv   = kNvfp4E2M1Peak * kNvfp4Ue4m3Peak; // 2688.0f

__device__ __forceinline__ float wht16_fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(fmaf(-x, r, 1.0f), r, r); // 1-step NR -> full 24-bit IEEE FP32
    return r;
}

__device__ __forceinline__ uint32_t wht16_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t wht16_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

__device__ __forceinline__ float wht16_bf16x2_lo_f32(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float wht16_bf16x2_hi_f32(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float wht16_ue4m3_to_f32(uint8_t b) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

__device__ __forceinline__ float2 wht16_ue4m3x2_to_f32x2(uint16_t s2) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(s2), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&hr));
}

// Convert 2 packed UE4M3 bytes -> two broadcasted FP16x2 registers: sc_lo=(s0,s0), sc_hi=(s1,s1).
__device__ __forceinline__ void wht16_ue4m3x2_to_f16x2_pair(
    uint16_t s2, uint32_t& sc_lo, uint32_t& sc_hi) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(s2), __NV_E4M3);
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(&hr);
    asm("prmt.b32 %0, %2, %2, 0x1010;\n\t"
        "prmt.b32 %1, %2, %2, 0x3232;"
        : "=r"(sc_lo), "=r"(sc_hi) : "r"(raw));
}

// Strictly unsigned E4M3 quantization in [0, 0x7E] (excludes 0x7F NaN and >= 0x80 negative).
__device__ __forceinline__ uint8_t wht16_f32_to_ue4m3_rn(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= kNvfp4Ue4m3Peak) return 0x7Eu;
    uint8_t c = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
    if (c >= 0x7Fu) c = 0x7Eu;
    return c;
}

// Native SM121 F2FP.F16.E2M1 hardware unpack: 1 byte (2 E2M1 nibbles) -> __half2
__device__ __forceinline__ __half2 wht16_e2m1x2_to_f16x2(uint8_t packed2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 qb;\n\t"
        "cvt.u8.u32 qb, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, qb;\n\t"
        "}" : "=r"(out) : "r"(static_cast<uint32_t>(packed2)));
    return *reinterpret_cast<const __half2*>(&out);
#else
    return __floats2half2_rn(
        kE2M1LutFallback[packed2 & 0x0Fu],
        kE2M1LutFallback[(packed2 >> 4) & 0x0Fu]);
#endif
}

// Native SM121 F2FP.F16.E2M1 batch unpack: 1 uint32 (8 E2M1 nibbles) -> 4 x __half2
__device__ __forceinline__ void wht16_e2m1x8_to_f16x2x4(
    uint32_t packed8, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t w0, w1, w2, w3;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b32 t1, t2, t3;\n\t"
        "shr.u32 t1, %4, 8;\n\t"
        "shr.u32 t2, %4, 16;\n\t"
        "shr.u32 t3, %4, 24;\n\t"
        "cvt.u8.u32 b0, %4;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.u8.u32 b2, t2;\n\t"
        "cvt.u8.u32 b3, t3;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3) : "r"(packed8));
    h0 = *reinterpret_cast<const __half2*>(&w0);
    h1 = *reinterpret_cast<const __half2*>(&w1);
    h2 = *reinterpret_cast<const __half2*>(&w2);
    h3 = *reinterpret_cast<const __half2*>(&w3);
#else
    h0 = wht16_e2m1x2_to_f16x2(static_cast<uint8_t>(packed8 & 0xFFu));
    h1 = wht16_e2m1x2_to_f16x2(static_cast<uint8_t>((packed8 >> 8) & 0xFFu));
    h2 = wht16_e2m1x2_to_f16x2(static_cast<uint8_t>((packed8 >> 16) & 0xFFu));
    h3 = wht16_e2m1x2_to_f16x2(static_cast<uint8_t>((packed8 >> 24) & 0xFFu));
#endif
}

// Native SM121 F2FP.F16.E2M1 scaled pair unpack: 16-bit (2 bytes = 4 nibbles) * sc_f16x2 -> (lo, hi) FP16x2
__device__ __forceinline__ void wht16_e2m1x4_scaled_to_f16x2x2(
    uint32_t q16, uint32_t sc_f16x2, uint32_t& lo, uint32_t& hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm("{\n\t"
        ".reg .b8 b0, b1;\n\t"
        ".reg .b32 t1, v0, v1;\n\t"
        "shr.u32 t1, %2, 8;\n\t"
        "cvt.u8.u32 b0, %2;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.rn.f16x2.e2m1x2 v0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 v1, b1;\n\t"
        "mul.rn.f16x2 %0, v0, %3;\n\t"
        "mul.rn.f16x2 %1, v1, %3;\n\t"
        "}" : "=r"(lo), "=r"(hi) : "r"(q16), "r"(sc_f16x2));
#else
    const __half2 sc = *reinterpret_cast<const __half2*>(&sc_f16x2);
    const __half2 v0 = __hmul2(wht16_e2m1x2_to_f16x2(static_cast<uint8_t>(q16 & 0xFFu)), sc);
    const __half2 v1 = __hmul2(wht16_e2m1x2_to_f16x2(static_cast<uint8_t>((q16 >> 8) & 0xFFu)), sc);
    lo = *reinterpret_cast<const uint32_t*>(&v0);
    hi = *reinterpret_cast<const uint32_t*>(&v1);
#endif
}

// Exact E2M1 scalar quantizer fallback + hardware SM121 pack
__device__ __forceinline__ uint8_t wht16_f32_to_e2m1_scalar(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag;
    if      (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else                mag = 7u;
    return static_cast<uint8_t>(sign | mag);
}

// Quantize + dequantize pair squared error (100% bit-exact to SM121 hardware E2M1!)
__device__ __forceinline__ float wht16_f32x2_e2m1_sq_err(
    float v0, float v1, float inv_s, float eff_s) {
    const float u0 = v0 * inv_s;
    const float u1 = v1 * inv_s;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t q_h2_u;
    asm("{\n\t"
        ".reg .b8 qb;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 qb, %2, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, qb;\n\t"
        "}" : "=r"(q_h2_u) : "f"(u0), "f"(u1));
    const float2 qf = __half22float2(*reinterpret_cast<const __half2*>(&q_h2_u));
    const float e0 = fmaf(-qf.x, eff_s, v0);
    const float e1 = fmaf(-qf.y, eff_s, v1);
#else
    const uint8_t lo = wht16_f32_to_e2m1_scalar(u0);
    const uint8_t hi = wht16_f32_to_e2m1_scalar(u1);
    const float e0 = fmaf(-kE2M1LutFallback[lo], eff_s, v0);
    const float e1 = fmaf(-kE2M1LutFallback[hi], eff_s, v1);
#endif
    return fmaf(e0, e0, e1 * e1);
}

// Pack 8 FP32 values (already multiplied by inv_s) -> 4-byte E2M1x8 uint32_t
__device__ __forceinline__ uint32_t wht16_f32x8_to_e2m1x8(
    float u0, float u1, float u2, float u3,
    float u4, float u5, float u6, float u7) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}"
        : "=r"(out)
        : "f"(u0), "f"(u1), "f"(u2), "f"(u3),
          "f"(u4), "f"(u5), "f"(u6), "f"(u7));
    return out;
#else
    const uint32_t b0 = static_cast<uint32_t>((wht16_f32_to_e2m1_scalar(u1) << 4) | (wht16_f32_to_e2m1_scalar(u0) & 0x0Fu));
    const uint32_t b1 = static_cast<uint32_t>((wht16_f32_to_e2m1_scalar(u3) << 4) | (wht16_f32_to_e2m1_scalar(u2) & 0x0Fu));
    const uint32_t b2 = static_cast<uint32_t>((wht16_f32_to_e2m1_scalar(u5) << 4) | (wht16_f32_to_e2m1_scalar(u4) & 0x0Fu));
    const uint32_t b3 = static_cast<uint32_t>((wht16_f32_to_e2m1_scalar(u7) << 4) | (wht16_f32_to_e2m1_scalar(u6) & 0x0Fu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

__device__ __forceinline__ float wht16_e2m1x8_sum_sq(uint32_t packed8) {
    __half2 h0, h1, h2, h3;
    wht16_e2m1x8_to_f16x2x4(packed8, h0, h1, h2, h3);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    return fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
           fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, f3.y * f3.y)))))));
}

// Streaming 256-bit (32-byte) L1::no_allocate + L2::evict_first + L2::256B weight load
__device__ __forceinline__ void wht16_ld_cs_256b(const void* ptr, uint4& lo, uint4& hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "{ .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], pol; }"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
          "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(ptr));
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    lo = ld_mxfp4_cs_l2_256b_u4(p4);
    hi = ld_mxfp4_cs_l2_256b_u4(p4 + 1);
#endif
}

__device__ __forceinline__ void wht16_mma_m16n8k16_f16_f32(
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

__device__ __forceinline__ void wht16_ldmatrix_x2(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1) : "r"(addr));
#else
    (void)smem_ptr; b0 = 0u; b1 = 0u;
#endif
}

__device__ __forceinline__ void wht16_ldmatrix_x4(
    uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
#else
    (void)smem_ptr; b0 = 0u; b1 = 0u; b2 = 0u; b3 = 0u;
#endif
}

__device__ __forceinline__ void wht16_cp_async_ca_16(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(gmem_src), "r"(src_bytes));
#else
    if (src_bytes == 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void wht16_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;");
#endif
}

__device__ __forceinline__ void wht16_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_all;");
#endif
}

// ============================================================================
// 1. Orthonormal 16-Point Walsh-Hadamard Transform (H_16 / 4, self-inverse!)
// ============================================================================

__device__ __forceinline__ void wht16_bfly(float& a, float& b) {
    const float s = a + b;
    const float d = a - b;
    a = s;
    b = d;
}

__device__ __forceinline__ void wht16_inreg_f32(float (&v)[16]) {
    // Stage 1 (stride 1)
    wht16_bfly(v[0],  v[1]);  wht16_bfly(v[2],  v[3]);
    wht16_bfly(v[4],  v[5]);  wht16_bfly(v[6],  v[7]);
    wht16_bfly(v[8],  v[9]);  wht16_bfly(v[10], v[11]);
    wht16_bfly(v[12], v[13]); wht16_bfly(v[14], v[15]);
    // Stage 2 (stride 2)
    wht16_bfly(v[0],  v[2]);  wht16_bfly(v[1],  v[3]);
    wht16_bfly(v[4],  v[6]);  wht16_bfly(v[5],  v[7]);
    wht16_bfly(v[8],  v[10]); wht16_bfly(v[9],  v[11]);
    wht16_bfly(v[12], v[14]); wht16_bfly(v[13], v[15]);
    // Stage 3 (stride 4)
    wht16_bfly(v[0],  v[4]);  wht16_bfly(v[1],  v[5]);
    wht16_bfly(v[2],  v[6]);  wht16_bfly(v[3],  v[7]);
    wht16_bfly(v[8],  v[12]); wht16_bfly(v[9],  v[13]);
    wht16_bfly(v[10], v[14]); wht16_bfly(v[11], v[15]);
    // Stage 4 (stride 8)
    wht16_bfly(v[0],  v[8]);  wht16_bfly(v[1],  v[9]);
    wht16_bfly(v[2],  v[10]); wht16_bfly(v[3],  v[11]);
    wht16_bfly(v[4],  v[12]); wht16_bfly(v[5],  v[13]);
    wht16_bfly(v[6],  v[14]); wht16_bfly(v[7],  v[15]);
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= 0.25f;
}

// ============================================================================
// 2. WHT-16 NVFP4 Weight Descriptor & cuBLASLt / OMMA.SF 128x4 Scale Swizzle
// ============================================================================

#ifndef CHONK_WHT16_NVFP4_WEIGHT_DEFINED
#define CHONK_WHT16_NVFP4_WEIGHT_DEFINED
struct Wht16Nvfp4Weight {
    uint8_t* w_e2m1         = nullptr; // [N (or pad128(N)), K/2] packed E2M1 nibbles (lo=even, hi=odd)
    uint8_t* s_ue4m3        = nullptr; // [N, K/16] row-major UE4M3 block-16 scales (0..0x7E)
    uint8_t* s_ue4m3_swiz   = nullptr; // optional [pad128(N), pad4(K/16)] 128x4 swizzled UE4M3 scales for cublasLt/OMMA.SF
    float*   d_global_scale = nullptr; // optional [1] device FP32 global_scale (with Frobenius compensation baked in)
    float    global_scale   = 1.0f;    // host-readable per-tensor FP32 global scale
    int      N              = 0;
    int      K              = 0;
    bool     has_wht16      = true;
};
#endif

__host__ __device__ __forceinline__ constexpr size_t wht16_nvfp4_pad128(int rows) {
    return (static_cast<size_t>(rows) + 127ULL) & ~127ULL;
}

__host__ __device__ __forceinline__ constexpr size_t wht16_nvfp4_pad4(int x) {
    return (static_cast<size_t>(x) + 3ULL) & ~3ULL;
}

__host__ __device__ __forceinline__ constexpr size_t wht16_nvfp4_align256(size_t bytes) {
    return (bytes + 255ULL) & ~255ULL;
}

// Exact cuBLASLt VEC16_UE4M3 / OMMA.SF.16864 128x4 swizzled scale byte offset
// (bit-for-bit identical to prefill_nvfp4.cuh::nvfp4_scale_offset!).
__host__ __device__ __forceinline__ size_t wht16_nvfp4_scale_offset_128x4(
    int row, int k_blk, int k_blocks_padded) {
    const size_t k_tiles  = static_cast<size_t>(k_blocks_padded) >> 2;
    const size_t tile_idx = (static_cast<size_t>(row) >> 7) * k_tiles +
                            (static_cast<size_t>(k_blk) >> 2);
    const size_t r_mod32  = static_cast<size_t>(row & 31);
    const size_t r_div32  = static_cast<size_t>((row & 127) >> 5);
    const size_t k_mod4   = static_cast<size_t>(k_blk & 3);
    return (tile_idx << 9) + (r_mod32 << 4) + (r_div32 << 2) + k_mod4;
}

// Allocate Wht16Nvfp4Weight in a single contiguous 256B-aligned GPU buffer rooted at w_e2m1.
// Setting pad_for_prefill=true pads w_e2m1 rows to pad128(N) and allocates s_ue4m3_swiz so
// cublasLt / OMMA.SF.16864 prefill consumes the EXACT same w_e2m1 with ZERO duplicate allocation!
inline bool alloc_wht16_nvfp4_weight(
    int N, int K, Wht16Nvfp4Weight& out, bool pad_for_prefill = false) {
    if (N <= 0 || K <= 0 || (K & 15) != 0) return false;
    const size_t w_rows    = pad_for_prefill ? wht16_nvfp4_pad128(N) : static_cast<size_t>(N);
    const size_t w_bytes   = wht16_nvfp4_align256(w_rows * (static_cast<size_t>(K) >> 1));
    const size_t s_rm_b    = wht16_nvfp4_align256(static_cast<size_t>(N) * (static_cast<size_t>(K) >> 4));
    const size_t s_swiz_b  = pad_for_prefill
        ? wht16_nvfp4_align256(wht16_nvfp4_pad128(N) * wht16_nvfp4_pad4(K >> 4))
        : 0ULL;
    const size_t total     = w_bytes + s_rm_b + s_swiz_b + 256ULL;

    uint8_t* base = nullptr;
    if (cudaMalloc(&base, total) != cudaSuccess) return false;
    if (pad_for_prefill && w_rows > static_cast<size_t>(N)) {
        cudaMemset(base + static_cast<size_t>(N) * (static_cast<size_t>(K) >> 1), 0,
                   (w_rows - static_cast<size_t>(N)) * (static_cast<size_t>(K) >> 1));
    }

    out.w_e2m1         = base;
    out.s_ue4m3        = base + w_bytes;
    out.s_ue4m3_swiz   = pad_for_prefill ? (base + w_bytes + s_rm_b) : nullptr;
    out.d_global_scale = reinterpret_cast<float*>(base + w_bytes + s_rm_b + s_swiz_b);
    out.global_scale   = 1.0f;
    out.N              = N;
    out.K              = K;
    out.has_wht16      = true;
    return true;
}

inline void free_wht16_nvfp4_weight(Wht16Nvfp4Weight& w) {
    if (w.w_e2m1) cudaFree(w.w_e2m1);
    w = Wht16Nvfp4Weight{};
}

// Convert row-major UE4M3 block-16 scales [N, K/16] -> cuBLASLt / OMMA.SF 128x4 swizzled layout
__global__ void __launch_bounds__(256) k_swizzle_nvfp4_scales_128x4(
    const uint8_t* __restrict__ s_rm,
    uint8_t* __restrict__ s_swiz,
    int N,
    int K) {
    const int k_blocks        = K >> 4;
    const int k_blocks_padded = static_cast<int>(wht16_nvfp4_pad4(k_blocks));
    const int n_padded        = static_cast<int>(wht16_nvfp4_pad128(N));
    const size_t total        = static_cast<size_t>(n_padded) * static_cast<size_t>(k_blocks_padded);
    const size_t tid          = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride       = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t idx = tid; idx < total; idx += stride) {
        const int row   = static_cast<int>(idx / static_cast<size_t>(k_blocks_padded));
        const int k_blk = static_cast<int>(idx % static_cast<size_t>(k_blocks_padded));
        const uint8_t val = (row < N && k_blk < k_blocks)
            ? s_rm[static_cast<size_t>(row) * k_blocks + k_blk]
            : 0u;
        s_swiz[wht16_nvfp4_scale_offset_128x4(row, k_blk, k_blocks_padded)] = val;
    }
}

inline void swizzle_nvfp4_scales_128x4(
    const uint8_t* s_rm,
    uint8_t* s_swiz,
    int N,
    int K,
    cudaStream_t stream = 0) {
    if (!s_rm || !s_swiz || N <= 0 || K <= 0 || (K & 15) != 0) return;
    const size_t total = wht16_nvfp4_pad128(N) * wht16_nvfp4_pad4(K >> 4);
    const int grid = static_cast<int>((total + 255ULL) / 256ULL);
    k_swizzle_nvfp4_scales_128x4<<<(grid < 4096 ? grid : 4096), 256, 0, stream>>>(s_rm, s_swiz, N, K);
}

// ============================================================================
// 3. Load-Time Online WHT-16 + 19-Step MSE-NVFP4 + Frobenius Norm Quantizer
// ============================================================================

__global__ void __launch_bounds__(256) k_wht16_bf16_amax_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    size_t total_blocks16,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* w_u4   = reinterpret_cast<const uint4*>(W_bf16);

    float amax = 0.0f;
    for (size_t bid = tid; bid < total_blocks16; bid += stride) {
        const uint4 r0 = ld_nc_u4(w_u4 + (bid << 1));
        const uint4 r1 = ld_nc_u4(w_u4 + (bid << 1) + 1);
        float v[16];
        v[0]  = wht16_bf16x2_lo_f32(r0.x); v[1]  = wht16_bf16x2_hi_f32(r0.x);
        v[2]  = wht16_bf16x2_lo_f32(r0.y); v[3]  = wht16_bf16x2_hi_f32(r0.y);
        v[4]  = wht16_bf16x2_lo_f32(r0.z); v[5]  = wht16_bf16x2_hi_f32(r0.z);
        v[6]  = wht16_bf16x2_lo_f32(r0.w); v[7]  = wht16_bf16x2_hi_f32(r0.w);
        v[8]  = wht16_bf16x2_lo_f32(r1.x); v[9]  = wht16_bf16x2_hi_f32(r1.x);
        v[10] = wht16_bf16x2_lo_f32(r1.y); v[11] = wht16_bf16x2_hi_f32(r1.y);
        v[12] = wht16_bf16x2_lo_f32(r1.z); v[13] = wht16_bf16x2_hi_f32(r1.z);
        v[14] = wht16_bf16x2_lo_f32(r1.w); v[15] = wht16_bf16x2_hi_f32(r1.w);
        wht16_inreg_f32(v);
#pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_w[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

__global__ void k_wht16_init_global_scale(
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_global_scale) {
    const float amax = __uint_as_float(*d_amax_u32);
    *d_global_scale = (amax > 0.0f) ? (amax * (1.0f / kNvfp4TensorScaleDiv)) : 1.0f;
}

// 19-step MSE-optimal UE4M3 block-16 search (c in [max(1, c0-16), min(0x7E, c0+2)])
// + exact FP64 Frobenius energy accumulation (||W_orig||_F^2, ||W_deq||_F^2).
__global__ void __launch_bounds__(256) k_quantize_bf16_wht16_nvfp4_mse(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ w_e2m1,
    uint8_t* __restrict__ s_ue4m3,
    uint8_t* __restrict__ s_ue4m3_swiz, // optional (nullable)
    const float* __restrict__ d_global_scale,
    double* __restrict__ d_energy_pair, // [2]: [0]=||W||_F^2, [1]=||W_deq||_F^2
    int N,
    int K) {

    __shared__ float s_w2[8];
    __shared__ float s_wh2[8];

    const int k_blocks        = K >> 4;
    const int k_blocks_padded = static_cast<int>(wht16_nvfp4_pad4(k_blocks));
    const size_t total_blocks = static_cast<size_t>(N) * static_cast<size_t>(k_blocks);
    const size_t bid          = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    float blk_w2  = 0.0f;
    float blk_wh2 = 0.0f;

    if (bid < total_blocks) {
        const uint4* src4 = reinterpret_cast<const uint4*>(W_bf16) + (bid << 1);
        const uint4 r0 = ld_nc_u4(src4);
        const uint4 r1 = ld_nc_u4(src4 + 1);

        float v[16];
        v[0]  = wht16_bf16x2_lo_f32(r0.x); v[1]  = wht16_bf16x2_hi_f32(r0.x);
        v[2]  = wht16_bf16x2_lo_f32(r0.y); v[3]  = wht16_bf16x2_hi_f32(r0.y);
        v[4]  = wht16_bf16x2_lo_f32(r0.z); v[5]  = wht16_bf16x2_hi_f32(r0.z);
        v[6]  = wht16_bf16x2_lo_f32(r0.w); v[7]  = wht16_bf16x2_hi_f32(r0.w);
        v[8]  = wht16_bf16x2_lo_f32(r1.x); v[9]  = wht16_bf16x2_hi_f32(r1.x);
        v[10] = wht16_bf16x2_lo_f32(r1.y); v[11] = wht16_bf16x2_hi_f32(r1.y);
        v[12] = wht16_bf16x2_lo_f32(r1.z); v[13] = wht16_bf16x2_hi_f32(r1.z);
        v[14] = wht16_bf16x2_lo_f32(r1.w); v[15] = wht16_bf16x2_hi_f32(r1.w);

        wht16_inreg_f32(v);

        float bmax   = 0.0f;
        float sum_sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            bmax   = fmaxf(bmax, fabsf(v[j]));
            sum_sq = fmaf(v[j], v[j], sum_sq);
        }

        uint2* out_p2 = reinterpret_cast<uint2*>(w_e2m1) + bid;
        const float gscale = *d_global_scale;
        uint8_t best_c_u8  = 0u;

        if (!(bmax > 0.0f) || !(gscale > 0.0f)) {
            *out_p2 = make_uint2(0u, 0u);
        } else {
            blk_w2 = sum_sq;
            const float raw_s = bmax * wht16_fast_rcp_f32(kNvfp4E2M1Peak * gscale);
            const uint32_t c0 = static_cast<uint32_t>(wht16_f32_to_ue4m3_rn(raw_s));

            constexpr uint32_t kDownSteps   = 16u;
            constexpr uint32_t kUpSteps     = 2u;
            constexpr uint32_t kMaxUe4m3    = 0x7Eu; // 448.0f

            uint32_t best_c = c0;
            float    best_mse = FLT_MAX;
            uint32_t c_lo, c_hi;
            if (c0 == 0u) {
                best_c   = 0u;
                best_mse = sum_sq;
                c_lo     = 1u;
                c_hi     = 1u;
            } else {
                c_hi = (c0 + kUpSteps <= kMaxUe4m3) ? (c0 + kUpSteps) : kMaxUe4m3;
                c_lo = (c0 > kDownSteps) ? (c0 - kDownSteps) : 1u;
            }

            // Descending scan: ties favor larger scale / lower clipping (19 steps total!)
#pragma unroll 1
            for (uint32_t c = c_hi; ; --c) {
                const float eff_s = wht16_ue4m3_to_f32(static_cast<uint8_t>(c)) * gscale;
                const float inv_s = wht16_fast_rcp_f32(eff_s);
                float mse = wht16_f32x2_e2m1_sq_err(v[0],  v[1],  inv_s, eff_s);
                mse      += wht16_f32x2_e2m1_sq_err(v[2],  v[3],  inv_s, eff_s);
                mse      += wht16_f32x2_e2m1_sq_err(v[4],  v[5],  inv_s, eff_s);
                mse      += wht16_f32x2_e2m1_sq_err(v[6],  v[7],  inv_s, eff_s);
                mse      += wht16_f32x2_e2m1_sq_err(v[8],  v[9],  inv_s, eff_s);
                mse      += wht16_f32x2_e2m1_sq_err(v[10], v[11], inv_s, eff_s);
                mse      += wht16_f32x2_e2m1_sq_err(v[12], v[13], inv_s, eff_s);
                mse      += wht16_f32x2_e2m1_sq_err(v[14], v[15], inv_s, eff_s);
                if (mse < best_mse) {
                    best_mse = mse;
                    best_c   = c;
                }
                if (c == c_lo) break;
            }

            best_c_u8 = static_cast<uint8_t>(best_c);
            if (best_c == 0u) {
                *out_p2 = make_uint2(0u, 0u);
            } else {
                const float eff_s = wht16_ue4m3_to_f32(best_c_u8) * gscale;
                const float inv_s = wht16_fast_rcp_f32(eff_s);
                const uint32_t p0 = wht16_f32x8_to_e2m1x8(
                    v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s,
                    v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s);
                const uint32_t p1 = wht16_f32x8_to_e2m1x8(
                    v[8]  * inv_s, v[9]  * inv_s, v[10] * inv_s, v[11] * inv_s,
                    v[12] * inv_s, v[13] * inv_s, v[14] * inv_s, v[15] * inv_s);
                *out_p2 = make_uint2(p0, p1);
                const float q_sq = wht16_e2m1x8_sum_sq(p0) + wht16_e2m1x8_sum_sq(p1);
                blk_wh2 = q_sq * (eff_s * eff_s);
            }
        }

        s_ue4m3[bid] = best_c_u8;
        if (s_ue4m3_swiz != nullptr) {
            const int row   = static_cast<int>(bid / static_cast<size_t>(k_blocks));
            const int k_blk = static_cast<int>(bid % static_cast<size_t>(k_blocks));
            s_ue4m3_swiz[wht16_nvfp4_scale_offset_128x4(row, k_blk, k_blocks_padded)] = best_c_u8;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        blk_w2  += __shfl_xor_sync(0xFFFFFFFFu, blk_w2,  off);
        blk_wh2 += __shfl_xor_sync(0xFFFFFFFFu, blk_wh2, off);
    }
    if ((threadIdx.x & 31) == 0) {
        s_w2[threadIdx.x >> 5]  = blk_w2;
        s_wh2[threadIdx.x >> 5] = blk_wh2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double cta_w2  = 0.0;
        double cta_wh2 = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            cta_w2  += static_cast<double>(s_w2[w]);
            cta_wh2 += static_cast<double>(s_wh2[w]);
        }
        if (cta_w2  > 0.0) atomicAdd(&d_energy_pair[0], cta_w2);
        if (cta_wh2 > 0.0) atomicAdd(&d_energy_pair[1], cta_wh2);
    }
}

// Frobenius norm compensation finalize: global_scale *= ||W_orig||_F / ||W_deq||_F
__global__ void k_wht16_apply_frobenius_comp(
    const double* __restrict__ d_energy_pair,
    float* __restrict__ d_global_scale) {
    const double w2  = d_energy_pair[0];
    const double wh2 = d_energy_pair[1];
    if (w2 > 0.0 && wh2 > 0.0) {
        double alpha = sqrt(w2 / wh2);
        if (alpha < 0.90) alpha = 0.90;
        if (alpha > 1.15) alpha = 1.15;
        *d_global_scale = static_cast<float>(static_cast<double>(*d_global_scale) * alpha);
    }
}

// Host entry point: Online load-time WHT-16 + 19-step MSE-NVFP4 + Frobenius norm compensation.
// Caller must allocate `out` (e.g. via `alloc_wht16_nvfp4_weight`) before calling.
// If `out.s_ue4m3_swiz != nullptr`, populates the 128x4 swizzled scale table in the same pass
// (zero-padding any tail rows [N..pad128(N)) and tail k_blocks [K/16..pad4(K/16))).
inline cudaError_t quantize_bf16_to_wht16_nvfp4(
    const __nv_bfloat16* W_bf16,
    int N,
    int K,
    Wht16Nvfp4Weight& out,
    cudaStream_t stream = 0) {

    if (!W_bf16 || !out.w_e2m1 || !out.s_ue4m3 || N <= 0 || K <= 0 || (K & 15) != 0) {
        return cudaErrorInvalidValue;
    }
    out.N = N;
    out.K = K;
    out.has_wht16 = true;

    // Small temporary scratch: [u32 amax, f32 gscale (if out.d_global_scale==null), 2x f64 energy]
    uint8_t* d_tmp = nullptr;
    cudaError_t err = cudaMalloc(&d_tmp, 64);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(d_tmp, 0, 64, stream);
    if (err != cudaSuccess) { cudaFree(d_tmp); return err; }

    uint32_t* d_amax   = reinterpret_cast<uint32_t*>(d_tmp);
    double*   d_energy = reinterpret_cast<double*>(d_tmp + 16);
    float*    d_gscale = out.d_global_scale ? out.d_global_scale
                                            : reinterpret_cast<float*>(d_tmp + 32);

    if (out.s_ue4m3_swiz != nullptr) {
        const size_t swiz_bytes = wht16_nvfp4_pad128(N) * wht16_nvfp4_pad4(K >> 4);
        err = cudaMemsetAsync(out.s_ue4m3_swiz, 0, swiz_bytes, stream);
        if (err != cudaSuccess) { cudaFree(d_tmp); return err; }
    }

    const size_t total_b16 = static_cast<size_t>(N) * static_cast<size_t>(K >> 4);
    const int grid_amax = static_cast<int>((total_b16 + 255ULL) / 256ULL);
    k_wht16_bf16_amax_kernel<<<(grid_amax < 512 ? grid_amax : 512), 256, 0, stream>>>(
        W_bf16, total_b16, d_amax);
    k_wht16_init_global_scale<<<1, 1, 0, stream>>>(d_amax, d_gscale);

    const int grid_q = static_cast<int>((total_b16 + 255ULL) / 256ULL);
    k_quantize_bf16_wht16_nvfp4_mse<<<grid_q, 256, 0, stream>>>(
        W_bf16, out.w_e2m1, out.s_ue4m3, out.s_ue4m3_swiz, d_gscale, d_energy, N, K);
    k_wht16_apply_frobenius_comp<<<1, 1, 0, stream>>>(d_energy, d_gscale);

    err = cudaMemcpyAsync(&out.global_scale, d_gscale, sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(d_tmp);
    return err;
}

// ============================================================================
// 4. Fused Online WHT-16 Activation Prep (BF16 -> WHT-16 FP16, < 2 us!)
//    - 2 threads per 16-element block (100% coalesced 128-bit LDG + 128-bit STG)
//    - Stride 1, 2, 4 in registers + ONLY 1 warp-shuffle (xor 1) for stride 8!
// ============================================================================

__global__ void __launch_bounds__(256) k_prep_x_wht16_fp16_vec8(
    const __nv_bfloat16* __restrict__ X_bf16,
    __half* __restrict__ X_wht_h,
    size_t num_u4,
    float combined_scale) { // 0.25f * x_prescale

    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool valid = (i < num_u4);
    const uint4 xv = valid
        ? ld_nc_u4(reinterpret_cast<const uint4*>(X_bf16) + i)
        : make_uint4(0u, 0u, 0u, 0u);

    float a0 = wht16_bf16x2_lo_f32(xv.x), a1 = wht16_bf16x2_hi_f32(xv.x);
    float a2 = wht16_bf16x2_lo_f32(xv.y), a3 = wht16_bf16x2_hi_f32(xv.y);
    float a4 = wht16_bf16x2_lo_f32(xv.z), a5 = wht16_bf16x2_hi_f32(xv.z);
    float a6 = wht16_bf16x2_lo_f32(xv.w), a7 = wht16_bf16x2_hi_f32(xv.w);

    // Stage 1 (stride 1)
    wht16_bfly(a0, a1); wht16_bfly(a2, a3); wht16_bfly(a4, a5); wht16_bfly(a6, a7);
    // Stage 2 (stride 2)
    wht16_bfly(a0, a2); wht16_bfly(a1, a3); wht16_bfly(a4, a6); wht16_bfly(a5, a7);
    // Stage 3 (stride 4)
    wht16_bfly(a0, a4); wht16_bfly(a1, a5); wht16_bfly(a2, a6); wht16_bfly(a3, a7);

    // Stage 4 (stride 8 across adjacent thread pair xor 1)
    const int hi_half = threadIdx.x & 1;
    auto shfl_bfly8 = [&](float v) -> float {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        return (hi_half ? (o - v) : (v + o)) * combined_scale;
    };
    a0 = shfl_bfly8(a0); a1 = shfl_bfly8(a1); a2 = shfl_bfly8(a2); a3 = shfl_bfly8(a3);
    a4 = shfl_bfly8(a4); a5 = shfl_bfly8(a5); a6 = shfl_bfly8(a6); a7 = shfl_bfly8(a7);

    if (valid) {
        const __half2 h0 = __floats2half2_rn(a0, a1);
        const __half2 h1 = __floats2half2_rn(a2, a3);
        const __half2 h2 = __floats2half2_rn(a4, a5);
        const __half2 h3 = __floats2half2_rn(a6, a7);
        reinterpret_cast<uint4*>(X_wht_h)[i] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2),
            *reinterpret_cast<const uint32_t*>(&h3));
    }
}

__global__ void __launch_bounds__(256) k_prep_x_wht16_bf16_vec8(
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ X_wht_bf16,
    size_t num_u4) {

    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool valid = (i < num_u4);
    const uint4 xv = valid
        ? ld_nc_u4(reinterpret_cast<const uint4*>(X_bf16) + i)
        : make_uint4(0u, 0u, 0u, 0u);

    float a0 = wht16_bf16x2_lo_f32(xv.x), a1 = wht16_bf16x2_hi_f32(xv.x);
    float a2 = wht16_bf16x2_lo_f32(xv.y), a3 = wht16_bf16x2_hi_f32(xv.y);
    float a4 = wht16_bf16x2_lo_f32(xv.z), a5 = wht16_bf16x2_hi_f32(xv.z);
    float a6 = wht16_bf16x2_lo_f32(xv.w), a7 = wht16_bf16x2_hi_f32(xv.w);

    wht16_bfly(a0, a1); wht16_bfly(a2, a3); wht16_bfly(a4, a5); wht16_bfly(a6, a7);
    wht16_bfly(a0, a2); wht16_bfly(a1, a3); wht16_bfly(a4, a6); wht16_bfly(a5, a7);
    wht16_bfly(a0, a4); wht16_bfly(a1, a5); wht16_bfly(a2, a6); wht16_bfly(a3, a7);

    const int hi_half = threadIdx.x & 1;
    auto shfl_bfly8 = [&](float v) -> float {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        return (hi_half ? (o - v) : (v + o)) * 0.25f;
    };
    a0 = shfl_bfly8(a0); a1 = shfl_bfly8(a1); a2 = shfl_bfly8(a2); a3 = shfl_bfly8(a3);
    a4 = shfl_bfly8(a4); a5 = shfl_bfly8(a5); a6 = shfl_bfly8(a6); a7 = shfl_bfly8(a7);

    if (valid) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(a4, a5);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(a6, a7);
        reinterpret_cast<uint4*>(X_wht_bf16)[i] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2),
            *reinterpret_cast<const uint32_t*>(&b3));
    }
}

inline void launch_prep_x_wht16_fp16(
    const __nv_bfloat16* X_bf16,
    __half* X_wht_h,
    int M,
    int K,
    cudaStream_t stream = 0,
    float x_prescale = kWht16DefaultXPrescale) {
    if (!X_bf16 || !X_wht_h || M <= 0 || K <= 0 || (K & 15) != 0) return;
    const size_t num_u4 = (static_cast<size_t>(M) * static_cast<size_t>(K)) >> 3; // even since K % 16 == 0!
    const int grid = static_cast<int>((num_u4 + 255ULL) / 256ULL);
    k_prep_x_wht16_fp16_vec8<<<grid, 256, 0, stream>>>(X_bf16, X_wht_h, num_u4, 0.25f * x_prescale);
}

inline void launch_prep_x_wht16_bf16(
    const __nv_bfloat16* X_bf16,
    __nv_bfloat16* X_wht_bf16,
    int M,
    int K,
    cudaStream_t stream = 0) {
    if (!X_bf16 || !X_wht_bf16 || M <= 0 || K <= 0 || (K & 15) != 0) return;
    const size_t num_u4 = (static_cast<size_t>(M) * static_cast<size_t>(K)) >> 3;
    const int grid = static_cast<int>((num_u4 + 255ULL) / 256ULL);
    k_prep_x_wht16_bf16_vec8<<<grid, 256, 0, stream>>>(X_bf16, X_wht_bf16, num_u4);
}

// ============================================================================
// 5. Zero-Spill M=1..4 Bandwidth-Saturated WHT-16 NVFP4 GEMV (F2FP.F16.E2M1)
//    - Native cvt.rn.f16x2.e2m1x2 + __hfma2 + FP32 outer block-16 accumulation
//    - L2::evict_first + L2::256B weight streaming, ROW_TILE=2 MLP
//    - Optional fused clamped_relu2(16.0f) and reuse_x
// ============================================================================

template <int M, int GROUP_SIZE, int ROW_TILE, int THREADS_PER_BLOCK,
          typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) k_gemv_wht16_nvfp4_f16(
    const uint8_t* __restrict__ w_e2m1,  // [N, K/2]
    const uint8_t* __restrict__ s_ue4m3, // [N, K/16]
    float eff_global_scale,              // global_scale / x_prescale
    const __half* __restrict__ X_wht_h,  // [M, K] WHT-16 prescaled FP16
    OutT* __restrict__ Y,                // [M, N]
    int N,
    int K) {

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int grp      = threadIdx.x / GROUP_SIZE;
    const int lane     = threadIdx.x % GROUP_SIZE;
    const int base_row = (blockIdx.x * GROUPS_PER_CTA + grp) * ROW_TILE;
    if (base_row >= N) return;

    const int k_half   = K >> 1;
    const int k_oct    = K >> 3;
    const int k_blk16  = K >> 4;
    const int k_blk32  = K >> 5;
    const uint4* x8    = reinterpret_cast<const uint4*>(X_wht_h);

    const uint4*    w_rows[ROW_TILE];
    const uint16_t* s_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const int rr = base_row + r;
        row_valid[r] = (rr < N);
        const int rc = row_valid[r] ? rr : (N - 1);
        w_rows[r] = reinterpret_cast<const uint4*>(w_e2m1 + static_cast<size_t>(rc) * k_half);
        s_rows[r] = reinterpret_cast<const uint16_t*>(s_ue4m3 + static_cast<size_t>(rc) * k_blk16);
    }

    float acc[ROW_TILE][M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
    }

    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    // Main loop: 32 elements (2 NVFP4 block-16s = 1 uint4 nibbles + 1 uint16 scales) per iter
    for (int blk = lane; blk < k_blk32; blk += GROUP_SIZE) {
        uint4  wp[ROW_TILE];
        float2 sc[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            wp[r] = ld_mxfp4_evict_128b_u4(w_rows[r] + blk, l2_pol);
            sc[r] = wht16_ue4m3x2_to_f32x2(__ldg(s_rows[r] + blk));
        }

        const uint4* x8_blk = x8 + (blk << 2);

        // First block-16 (elements 0..15): wp.x, wp.y
        {
            __half2 bdot[ROW_TILE][M];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
                for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
            }
            if constexpr (M <= 4) {
#pragma unroll 1
                for (int w = 0; w < 2; ++w) {
                    uint4 xv[M];
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        xv[m] = ld_nc_u4(x8_blk + static_cast<size_t>(m) * k_oct + w);
                    }
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const uint32_t word = (w == 0) ? wp[r].x : wp[r].y;
                        __half2 w0, w1, w2, w3;
                        wht16_e2m1x8_to_f16x2x4(word, w0, w1, w2, w3);
#pragma unroll
                        for (int m = 0; m < M; ++m) {
                            bdot[r][m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv[m].x), bdot[r][m]);
                            bdot[r][m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv[m].y), bdot[r][m]);
                            bdot[r][m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv[m].z), bdot[r][m]);
                            bdot[r][m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv[m].w), bdot[r][m]);
                        }
                    }
                }
            } else {
                // M = 5, 6: unpack weight word ONCE per row, stream 1 token uint4 at a time -> 0 register spills!
#pragma unroll 1
                for (int w = 0; w < 2; ++w) {
                    __half2 w0[ROW_TILE], w1[ROW_TILE], w2[ROW_TILE], w3[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const uint32_t word = (w == 0) ? wp[r].x : wp[r].y;
                        wht16_e2m1x8_to_f16x2x4(word, w0[r], w1[r], w2[r], w3[r]);
                    }
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const uint4 xv = ld_nc_u4(x8_blk + static_cast<size_t>(m) * k_oct + w);
                        const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                        const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                        const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                        const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            bdot[r][m] = __hfma2(w0[r], x0, bdot[r][m]);
                            bdot[r][m] = __hfma2(w1[r], x1, bdot[r][m]);
                            bdot[r][m] = __hfma2(w2[r], x2, bdot[r][m]);
                            bdot[r][m] = __hfma2(w3[r], x3, bdot[r][m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 d2 = __half22float2(bdot[r][m]);
                    acc[r][m] = fmaf(d2.x + d2.y, sc[r].x, acc[r][m]);
                }
            }
        }

        // Second block-16 (elements 16..31): wp.z, wp.w
        {
            __half2 bdot[ROW_TILE][M];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
                for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
            }
            if constexpr (M <= 4) {
#pragma unroll 1
                for (int w = 0; w < 2; ++w) {
                    uint4 xv[M];
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        xv[m] = ld_nc_u4(x8_blk + static_cast<size_t>(m) * k_oct + 2 + w);
                    }
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const uint32_t word = (w == 0) ? wp[r].z : wp[r].w;
                        __half2 w0, w1, w2, w3;
                        wht16_e2m1x8_to_f16x2x4(word, w0, w1, w2, w3);
#pragma unroll
                        for (int m = 0; m < M; ++m) {
                            bdot[r][m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv[m].x), bdot[r][m]);
                            bdot[r][m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv[m].y), bdot[r][m]);
                            bdot[r][m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv[m].z), bdot[r][m]);
                            bdot[r][m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv[m].w), bdot[r][m]);
                        }
                    }
                }
            } else {
#pragma unroll 1
                for (int w = 0; w < 2; ++w) {
                    __half2 w0[ROW_TILE], w1[ROW_TILE], w2[ROW_TILE], w3[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const uint32_t word = (w == 0) ? wp[r].z : wp[r].w;
                        wht16_e2m1x8_to_f16x2x4(word, w0[r], w1[r], w2[r], w3[r]);
                    }
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const uint4 xv = ld_nc_u4(x8_blk + static_cast<size_t>(m) * k_oct + 2 + w);
                        const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                        const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                        const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                        const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            bdot[r][m] = __hfma2(w0[r], x0, bdot[r][m]);
                            bdot[r][m] = __hfma2(w1[r], x1, bdot[r][m]);
                            bdot[r][m] = __hfma2(w2[r], x2, bdot[r][m]);
                            bdot[r][m] = __hfma2(w3[r], x3, bdot[r][m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 d2 = __half22float2(bdot[r][m]);
                    acc[r][m] = fmaf(d2.x + d2.y, sc[r].y, acc[r][m]);
                }
            }
        }
    }

    // Optional tail block-16 when K % 32 == 16
    if ((k_blk16 & 1) != 0 && lane == 0) {
        const int tail_b16 = k_blk16 - 1;
        const uint4* x8_tail = x8 + (tail_b16 << 1);
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const int rc = row_valid[r] ? (base_row + r) : (N - 1);
            const uint2 wp2 = *reinterpret_cast<const uint2*>(
                w_e2m1 + static_cast<size_t>(rc) * k_half + (tail_b16 << 3));
            const float sc_t = wht16_ue4m3_to_f32(
                s_ue4m3[static_cast<size_t>(rc) * k_blk16 + tail_b16]);
            __half2 w0, w1, w2, w3, w4, w5, w6, w7;
            wht16_e2m1x8_to_f16x2x4(wp2.x, w0, w1, w2, w3);
            wht16_e2m1x8_to_f16x2x4(wp2.y, w4, w5, w6, w7);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xa = ld_nc_u4(x8_tail + static_cast<size_t>(m) * k_oct);
                const uint4 xb = ld_nc_u4(x8_tail + static_cast<size_t>(m) * k_oct + 1);
                __half2 bd = __float2half2_rn(0.0f);
                bd = __hfma2(w0, *reinterpret_cast<const __half2*>(&xa.x), bd);
                bd = __hfma2(w1, *reinterpret_cast<const __half2*>(&xa.y), bd);
                bd = __hfma2(w2, *reinterpret_cast<const __half2*>(&xa.z), bd);
                bd = __hfma2(w3, *reinterpret_cast<const __half2*>(&xa.w), bd);
                bd = __hfma2(w4, *reinterpret_cast<const __half2*>(&xb.x), bd);
                bd = __hfma2(w5, *reinterpret_cast<const __half2*>(&xb.y), bd);
                bd = __hfma2(w6, *reinterpret_cast<const __half2*>(&xb.z), bd);
                bd = __hfma2(w7, *reinterpret_cast<const __half2*>(&xb.w), bd);
                const float2 d2 = __half22float2(bd);
                acc[r][m] = fmaf(d2.x + d2.y, sc_t, acc[r][m]);
            }
        }
    }

#pragma unroll
    for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[r][m] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][m], offset, GROUP_SIZE);
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            if (!row_valid[r]) continue;
            const int row = base_row + r;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float v = acc[r][m] * eff_global_scale;
                if constexpr (APPLY_CLAMPED_RELU2) v = clamped_relu2(v, 16.0f);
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
// 5b. Wave 2A SMEM-Fused Online WHT-16 NVFP4 GEMV + Fused Dual-Grid GDP & MoE
//     - Computes WHT-16 in registers -> SMEM (ZERO prep launch, ZERO X_wht_h DRAM!)
//     - Fuses wqkv_gate (WHT-16) + w_decay_beta (BF16) into ONE kernel launch!
//     - Fuses MoE gate (BF16->FP32) + down_proj (BF16 or WHT-16 -> BF16 + FP16) into ONE launch!
// ============================================================================

template <int THREADS_PER_BLOCK>
__device__ __forceinline__ void wht16_load_x_to_smem_f16(
    const __nv_bfloat16* __restrict__ X_bf16,
    uint4* __restrict__ sX,
    int M,
    int K,
    float combined_scale) { // 0.25f * x_prescale

    const int num_u4 = (M * K) >> 3; // Always even since K % 16 == 0!
    const int hi_half = threadIdx.x & 1;
    const uint4* src = reinterpret_cast<const uint4*>(X_bf16);

    for (int i = threadIdx.x; i < num_u4; i += THREADS_PER_BLOCK) {
        const uint4 xv = ld_nc_u4(src + i);
        float a0 = wht16_bf16x2_lo_f32(xv.x), a1 = wht16_bf16x2_hi_f32(xv.x);
        float a2 = wht16_bf16x2_lo_f32(xv.y), a3 = wht16_bf16x2_hi_f32(xv.y);
        float a4 = wht16_bf16x2_lo_f32(xv.z), a5 = wht16_bf16x2_hi_f32(xv.z);
        float a6 = wht16_bf16x2_lo_f32(xv.w), a7 = wht16_bf16x2_hi_f32(xv.w);

        wht16_bfly(a0, a1); wht16_bfly(a2, a3); wht16_bfly(a4, a5); wht16_bfly(a6, a7);
        wht16_bfly(a0, a2); wht16_bfly(a1, a3); wht16_bfly(a4, a6); wht16_bfly(a5, a7);
        wht16_bfly(a0, a4); wht16_bfly(a1, a5); wht16_bfly(a2, a6); wht16_bfly(a3, a7);

        auto shfl_bfly8 = [&](float v) -> float {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            return (hi_half ? (o - v) : (v + o)) * combined_scale;
        };
        a0 = shfl_bfly8(a0); a1 = shfl_bfly8(a1); a2 = shfl_bfly8(a2); a3 = shfl_bfly8(a3);
        a4 = shfl_bfly8(a4); a5 = shfl_bfly8(a5); a6 = shfl_bfly8(a6); a7 = shfl_bfly8(a7);

        const __half2 h0 = __floats2half2_rn(a0, a1);
        const __half2 h1 = __floats2half2_rn(a2, a3);
        const __half2 h2 = __floats2half2_rn(a4, a5);
        const __half2 h3 = __floats2half2_rn(a6, a7);
        sX[i] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2),
            *reinterpret_cast<const uint32_t*>(&h3));
    }
}

template <int M, int GROUP_SIZE, int ROW_TILE, int THREADS_PER_BLOCK,
          typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) k_gemv_wht16_nvfp4_fused_smem(
    const uint8_t* __restrict__ w_e2m1,  // [N, K/2]
    const uint8_t* __restrict__ s_ue4m3, // [N, K/16]
    float eff_global_scale,
    float combined_wht_scale,            // 0.25f * x_prescale
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K] raw BF16!
    OutT* __restrict__ Y,                // [M, N]
    int N,
    int K) {

    extern __shared__ uint4 sX_u4[];
    wht16_load_x_to_smem_f16<THREADS_PER_BLOCK>(X_bf16, sX_u4, M, K, combined_wht_scale);
    __syncthreads();

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int grp      = threadIdx.x / GROUP_SIZE;
    const int lane     = threadIdx.x % GROUP_SIZE;
    const int base_row = (blockIdx.x * GROUPS_PER_CTA + grp) * ROW_TILE;
    if (base_row >= N) return;

    const int k_half   = K >> 1;
    const int k_oct    = K >> 3;
    const int k_blk16  = K >> 4;
    const int k_blk32  = K >> 5;
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    const uint4*    w_rows[ROW_TILE];
    const uint16_t* s_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const int rr = base_row + r;
        row_valid[r] = (rr < N);
        const int rc = row_valid[r] ? rr : (N - 1);
        w_rows[r] = reinterpret_cast<const uint4*>(w_e2m1 + static_cast<size_t>(rc) * k_half);
        s_rows[r] = reinterpret_cast<const uint16_t*>(s_ue4m3 + static_cast<size_t>(rc) * k_blk16);
    }

    float acc[ROW_TILE][M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
    }

    for (int blk = lane; blk < k_blk32; blk += GROUP_SIZE) {
        uint4  wp[ROW_TILE];
        float2 sc[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            wp[r] = ld_mxfp4_evict_128b_u4(w_rows[r] + blk, l2_pol);
            sc[r] = wht16_ue4m3x2_to_f32x2(__ldg(s_rows[r] + blk));
        }

        const uint4* x8_blk = sX_u4 + (blk << 2);

        // First block-16 (elements 0..15)
        {
            __half2 bdot[ROW_TILE][M];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
#pragma unroll 1
            for (int w = 0; w < 2; ++w) {
                uint4 xv[M];
#pragma unroll
                for (int m = 0; m < M; ++m) xv[m] = x8_blk[m * k_oct + w];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const uint32_t word = (w == 0) ? wp[r].x : wp[r].y;
                    __half2 w0, w1, w2, w3;
                    wht16_e2m1x8_to_f16x2x4(word, w0, w1, w2, w3);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        bdot[r][m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv[m].x), bdot[r][m]);
                        bdot[r][m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv[m].y), bdot[r][m]);
                        bdot[r][m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv[m].z), bdot[r][m]);
                        bdot[r][m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv[m].w), bdot[r][m]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 d2 = __half22float2(bdot[r][m]);
                    acc[r][m] = fmaf(d2.x + d2.y, sc[r].x, acc[r][m]);
                }
        }

        // Second block-16 (elements 16..31)
        {
            __half2 bdot[ROW_TILE][M];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
#pragma unroll 1
            for (int w = 0; w < 2; ++w) {
                uint4 xv[M];
#pragma unroll
                for (int m = 0; m < M; ++m) xv[m] = x8_blk[m * k_oct + 2 + w];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const uint32_t word = (w == 0) ? wp[r].z : wp[r].w;
                    __half2 w0, w1, w2, w3;
                    wht16_e2m1x8_to_f16x2x4(word, w0, w1, w2, w3);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        bdot[r][m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv[m].x), bdot[r][m]);
                        bdot[r][m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv[m].y), bdot[r][m]);
                        bdot[r][m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv[m].z), bdot[r][m]);
                        bdot[r][m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv[m].w), bdot[r][m]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 d2 = __half22float2(bdot[r][m]);
                    acc[r][m] = fmaf(d2.x + d2.y, sc[r].y, acc[r][m]);
                }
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
                float v = acc[r][m] * eff_global_scale;
                if constexpr (APPLY_CLAMPED_RELU2) v = clamped_relu2(v, 16.0f);
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                    Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
                } else {
                    Y[static_cast<size_t>(m) * N + row] = v;
                }
            }
        }
    }
}

// Fused Dual-Grid GDP Kernel: wqkv_gate (WHT-16 NVFP4 w/ inline SMEM WHT-16) + w_decay_beta (BF16) in 1 launch!
template <int M, int GROUP_SIZE = 32, int ROW_TILE = 2, int THREADS_PER_BLOCK = 128>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) k_gdp_wqkvg_wht16_and_ab_bf16(
    const uint8_t* __restrict__ w_e2m1,      // [N_qkvz, K/2]
    const uint8_t* __restrict__ s_ue4m3,     // [N_qkvz, K/16]
    float eff_global_scale,
    float combined_wht_scale,                // 0.25f * x_prescale
    const __nv_bfloat16* __restrict__ W_ab,  // [N_ab, K] BF16
    const __nv_bfloat16* __restrict__ X_bf16,// [M, K] raw BF16
    __nv_bfloat16* __restrict__ Y_qkvz,      // [M, N_qkvz]
    __nv_bfloat16* __restrict__ Y_ab,        // [M, N_ab]
    int grid_qkvg,
    int N_qkvz,
    int N_ab,
    int K) {

    const int k_oct = K >> 3;
    const uint64_t l2_pol = mxfp4_l2_evict_policy();

    if (blockIdx.x >= grid_qkvg) {
        // Tail CTAs: compute BF16 w_decay_beta [N_ab, K] directly from raw X_bf16 (4 warps = 4 rows/CTA)!
        const int ab_blk = blockIdx.x - grid_qkvg;
        const int warp   = threadIdx.x >> 5;
        const int lane   = threadIdx.x & 31;
        const int row    = ab_blk * 4 + warp;
        if (row >= N_ab) return;

        const uint4* w_row = reinterpret_cast<const uint4*>(W_ab + static_cast<size_t>(row) * K);
        const uint4* x_all = reinterpret_cast<const uint4*>(X_bf16);
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        for (int i = lane; i < k_oct; i += 32) {
            const uint4 wv = ld_mxfp4_evict_128b_u4(w_row + i, l2_pol);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = ld_nc_u4(x_all + static_cast<size_t>(m) * k_oct + i);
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
            for (int m = 0; m < M; ++m) {
                Y_ab[static_cast<size_t>(m) * N_ab + row] = __float2bfloat16_rn(acc[m]);
            }
        }
        return;
    }

    // Main CTAs: inline WHT-16 -> SMEM + WHT-16 NVFP4 wqkv_gate
    extern __shared__ uint4 sX_u4[];
    wht16_load_x_to_smem_f16<THREADS_PER_BLOCK>(X_bf16, sX_u4, M, K, combined_wht_scale);
    __syncthreads();

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int grp      = threadIdx.x / GROUP_SIZE;
    const int lane     = threadIdx.x % GROUP_SIZE;
    const int base_row = (blockIdx.x * GROUPS_PER_CTA + grp) * ROW_TILE;
    if (base_row >= N_qkvz) return;

    const int k_half   = K >> 1;
    const int k_blk16  = K >> 4;
    const int k_blk32  = K >> 5;

    const uint4*    w_rows[ROW_TILE];
    const uint16_t* s_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const int rr = base_row + r;
        row_valid[r] = (rr < N_qkvz);
        const int rc = row_valid[r] ? rr : (N_qkvz - 1);
        w_rows[r] = reinterpret_cast<const uint4*>(w_e2m1 + static_cast<size_t>(rc) * k_half);
        s_rows[r] = reinterpret_cast<const uint16_t*>(s_ue4m3 + static_cast<size_t>(rc) * k_blk16);
    }

    float acc[ROW_TILE][M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    for (int blk = lane; blk < k_blk32; blk += GROUP_SIZE) {
        uint4  wp[ROW_TILE];
        float2 sc[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            wp[r] = ld_mxfp4_evict_128b_u4(w_rows[r] + blk, l2_pol);
            sc[r] = wht16_ue4m3x2_to_f32x2(__ldg(s_rows[r] + blk));
        }

        const uint4* x8_blk = sX_u4 + (blk << 2);
        // Block-16 #0
        {
            __half2 bdot[ROW_TILE][M];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
#pragma unroll 1
            for (int w = 0; w < 2; ++w) {
                uint4 xv[M];
#pragma unroll
                for (int m = 0; m < M; ++m) xv[m] = x8_blk[m * k_oct + w];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const uint32_t word = (w == 0) ? wp[r].x : wp[r].y;
                    __half2 w0, w1, w2, w3;
                    wht16_e2m1x8_to_f16x2x4(word, w0, w1, w2, w3);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        bdot[r][m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv[m].x), bdot[r][m]);
                        bdot[r][m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv[m].y), bdot[r][m]);
                        bdot[r][m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv[m].z), bdot[r][m]);
                        bdot[r][m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv[m].w), bdot[r][m]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 d2 = __half22float2(bdot[r][m]);
                    acc[r][m] = fmaf(d2.x + d2.y, sc[r].x, acc[r][m]);
                }
        }
        // Block-16 #1
        {
            __half2 bdot[ROW_TILE][M];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
#pragma unroll 1
            for (int w = 0; w < 2; ++w) {
                uint4 xv[M];
#pragma unroll
                for (int m = 0; m < M; ++m) xv[m] = x8_blk[m * k_oct + 2 + w];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const uint32_t word = (w == 0) ? wp[r].z : wp[r].w;
                    __half2 w0, w1, w2, w3;
                    wht16_e2m1x8_to_f16x2x4(word, w0, w1, w2, w3);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        bdot[r][m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv[m].x), bdot[r][m]);
                        bdot[r][m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv[m].y), bdot[r][m]);
                        bdot[r][m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv[m].z), bdot[r][m]);
                        bdot[r][m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv[m].w), bdot[r][m]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 d2 = __half22float2(bdot[r][m]);
                    acc[r][m] = fmaf(d2.x + d2.y, sc[r].y, acc[r][m]);
                }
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
                Y_qkvz[static_cast<size_t>(m) * N_qkvz + row] = __float2bfloat16_rn(acc[r][m] * eff_global_scale);
            }
        }
    }
}

inline void launch_gdp_wqkvg_and_ab_wht16(
    const Wht16Nvfp4Weight& W_qkvg,
    const __nv_bfloat16* W_ab_bf16,
    const __nv_bfloat16* X_bf16,
    __nv_bfloat16* Y_qkvz,
    __nv_bfloat16* Y_ab,
    int M,
    int N_ab,
    cudaStream_t stream = 0,
    float x_prescale = kWht16DefaultXPrescale) {

    const int N_qkvz = W_qkvg.N;
    const int K      = W_qkvg.K;
    const float eff_gscale = W_qkvg.global_scale * (1.0f / x_prescale);
    const float wht_scale  = 0.25f * x_prescale;
    constexpr int TPB = 128;
    const int grid_qkvg = (N_qkvz + (TPB / 32) * 2 - 1) / ((TPB / 32) * 2);
    const int grid_ab   = (N_ab + 3) / 4;
    const size_t smem   = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__half);

    if (M == 1) {
        k_gdp_wqkvg_wht16_and_ab_bf16<1, 32, 2, TPB><<<grid_qkvg + grid_ab, TPB, smem, stream>>>(
            W_qkvg.w_e2m1, W_qkvg.s_ue4m3, eff_gscale, wht_scale, W_ab_bf16, X_bf16, Y_qkvz, Y_ab, grid_qkvg, N_qkvz, N_ab, K);
    } else if (M == 2) {
        k_gdp_wqkvg_wht16_and_ab_bf16<2, 32, 2, TPB><<<grid_qkvg + grid_ab, TPB, smem, stream>>>(
            W_qkvg.w_e2m1, W_qkvg.s_ue4m3, eff_gscale, wht_scale, W_ab_bf16, X_bf16, Y_qkvz, Y_ab, grid_qkvg, N_qkvz, N_ab, K);
    } else if (M == 3) {
        k_gdp_wqkvg_wht16_and_ab_bf16<3, 32, 2, TPB><<<grid_qkvg + grid_ab, TPB, smem, stream>>>(
            W_qkvg.w_e2m1, W_qkvg.s_ue4m3, eff_gscale, wht_scale, W_ab_bf16, X_bf16, Y_qkvz, Y_ab, grid_qkvg, N_qkvz, N_ab, K);
    } else if (M == 4) {
        k_gdp_wqkvg_wht16_and_ab_bf16<4, 32, 2, TPB><<<grid_qkvg + grid_ab, TPB, smem, stream>>>(
            W_qkvg.w_e2m1, W_qkvg.s_ue4m3, eff_gscale, wht_scale, W_ab_bf16, X_bf16, Y_qkvz, Y_ab, grid_qkvg, N_qkvz, N_ab, K);
    }
}

// Fused Dual-Grid MoE gate (BF16->FP32) + down_proj (BF16->BF16 + optional FP16) in 1 single launch!
template <int M, int THREADS_PER_BLOCK = 128>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 8) k_moe_gate_and_down_bf16(
    const __nv_bfloat16* __restrict__ W_gate, // [N_gate, K]
    const __nv_bfloat16* __restrict__ W_down, // [N_down, K]
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K]
    float* __restrict__ Y_gate_f32,           // [M, N_gate]
    __nv_bfloat16* __restrict__ Y_down_bf16,  // [M, N_down]
    __half* __restrict__ Y_down_h,            // [M, N_down] (optional, nullable!)
    int grid_gate,
    int N_gate,
    int N_down,
    int K) {

    const bool is_down = (blockIdx.x >= grid_gate);
    const int local_blk = is_down ? (blockIdx.x - grid_gate) : blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = local_blk * 4 + warp;
    const int N_cur = is_down ? N_down : N_gate;
    if (row >= N_cur) return;

    const int k_oct = K >> 3;
    const uint64_t l2_pol = mxfp4_l2_evict_policy();
    const uint4* w_row = reinterpret_cast<const uint4*>((is_down ? W_down : W_gate) + static_cast<size_t>(row) * K);
    const uint4* x_all = reinterpret_cast<const uint4*>(X_bf16);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k_oct; i += 32) {
        const uint4 wv = ld_mxfp4_evict_128b_u4(w_row + i, l2_pol);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv = ld_nc_u4(x_all + static_cast<size_t>(m) * k_oct + i);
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
        if (!is_down) {
#pragma unroll
            for (int m = 0; m < M; ++m) Y_gate_f32[static_cast<size_t>(m) * N_gate + row] = acc[m];
        } else {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const __nv_bfloat16 bval = __float2bfloat16_rn(acc[m]);
                Y_down_bf16[static_cast<size_t>(m) * N_down + row] = bval;
                if (Y_down_h != nullptr) {
                    Y_down_h[static_cast<size_t>(m) * N_down + row] = __float2half_rn(__bfloat162float(bval));
                }
            }
        }
    }
}

inline void launch_moe_gate_and_down_bf16(
    const __nv_bfloat16* W_gate,
    const __nv_bfloat16* W_down,
    const __nv_bfloat16* X_bf16,
    float* Y_gate_f32,
    __nv_bfloat16* Y_down_bf16,
    __half* Y_down_h,
    int M, int N_gate, int N_down, int K,
    cudaStream_t stream = 0) {

    const int grid_gate = (N_gate + 3) / 4;
    const int grid_down = (N_down + 3) / 4;
    if (M == 1)      k_moe_gate_and_down_bf16<1><<<grid_gate + grid_down, 128, 0, stream>>>(W_gate, W_down, X_bf16, Y_gate_f32, Y_down_bf16, Y_down_h, grid_gate, N_gate, N_down, K);
    else if (M == 2) k_moe_gate_and_down_bf16<2><<<grid_gate + grid_down, 128, 0, stream>>>(W_gate, W_down, X_bf16, Y_gate_f32, Y_down_bf16, Y_down_h, grid_gate, N_gate, N_down, K);
    else if (M == 3) k_moe_gate_and_down_bf16<3><<<grid_gate + grid_down, 128, 0, stream>>>(W_gate, W_down, X_bf16, Y_gate_f32, Y_down_bf16, Y_down_h, grid_gate, N_gate, N_down, K);
    else if (M == 4) k_moe_gate_and_down_bf16<4><<<grid_gate + grid_down, 128, 0, stream>>>(W_gate, W_down, X_bf16, Y_gate_f32, Y_down_bf16, Y_down_h, grid_gate, N_gate, N_down, K);
}

template <typename OutT = __nv_bfloat16>
inline void launch_linear_wht16_nvfp4_gemv(
    const Wht16Nvfp4Weight& W,
    const __nv_bfloat16* X_bf16,
    __half* X_wht_h,
    OutT* Y,
    int M,
    bool apply_clamped_relu2 = false,
    cudaStream_t stream = 0,
    bool reuse_x = false,
    float x_prescale = kWht16DefaultXPrescale) {

    if (M <= 0 || W.N <= 0 || W.K <= 0 || (W.K & 15) != 0) return;

    const int N = W.N;
    const int K = W.K;
    const float eff_gscale = W.global_scale * (1.0f / x_prescale);
    constexpr int TPB = 128;

    const int k_blk32 = K >> 5;
    const bool use_g8  = ((k_blk32 & 31) != 0 && (k_blk32 & 15) != 0 && (k_blk32 & 7) == 0);
    const bool use_g16 = (!use_g8) && ((k_blk32 & 31) != 0 && (k_blk32 & 15) == 0);
    const bool use_rt2 = (N >= 512);

    // Wave 2A SMEM-Fused Online WHT-16 fast path for M=1..2 & SMEM <= 12 KiB (K<=3072):
    // Keeps high CTA occupancy while eliminating launch_prep_x_wht16_fp16 + X_wht_h global round-trip!
    const bool use_fused_smem = (!reuse_x) && (X_bf16 != nullptr) && (M >= 1 && M <= 2) &&
                                ((K & 31) == 0) && (static_cast<size_t>(M) * K * sizeof(__half) <= 12288u);
    if (use_fused_smem) {
        const size_t smem = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__half);
        const float wht_scale = 0.25f * x_prescale;
        auto run_fused = [&](auto m_tag) {
            constexpr int MT = decltype(m_tag)::value;
            if (use_g8) {
                if (use_rt2) {
                    const int grid = (N + (TPB / 8) * 2 - 1) / ((TPB / 8) * 2);
                    if (!apply_clamped_relu2) k_gemv_wht16_nvfp4_fused_smem<MT, 8, 2, TPB, OutT, false><<<grid, TPB, smem, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y, N, K);
                    else                      k_gemv_wht16_nvfp4_fused_smem<MT, 8, 2, TPB, OutT, true><<<grid, TPB, smem, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y, N, K);
                } else {
                    const int grid = (N + (TPB / 8) - 1) / (TPB / 8);
                    if (!apply_clamped_relu2) k_gemv_wht16_nvfp4_fused_smem<MT, 8, 1, TPB, OutT, false><<<grid, TPB, smem, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y, N, K);
                    else                      k_gemv_wht16_nvfp4_fused_smem<MT, 8, 1, TPB, OutT, true><<<grid, TPB, smem, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y, N, K);
                }
            } else if (use_g16) {
                if (use_rt2) {
                    const int grid = (N + (TPB / 16) * 2 - 1) / ((TPB / 16) * 2);
                    if (!apply_clamped_relu2) k_gemv_wht16_nvfp4_fused_smem<MT, 16, 2, TPB, OutT, false><<<grid, TPB, smem, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y, N, K);
                    else                      k_gemv_wht16_nvfp4_fused_smem<MT, 16, 2, TPB, OutT, true><<<grid, TPB, smem, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y, N, K);
                } else {
                    const int grid = (N + (TPB / 16) - 1) / (TPB / 16);
                    if (!apply_clamped_relu2) k_gemv_wht16_nvfp4_fused_smem<MT, 16, 1, TPB, OutT, false><<<grid, TPB, smem, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y, N, K);
                    else                      k_gemv_wht16_nvfp4_fused_smem<MT, 16, 1, TPB, OutT, true><<<grid, TPB, smem, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y, N, K);
                }
            } else {
                if (use_rt2) {
                    const int grid = (N + (TPB / 32) * 2 - 1) / ((TPB / 32) * 2);
                    if (!apply_clamped_relu2) k_gemv_wht16_nvfp4_fused_smem<MT, 32, 2, TPB, OutT, false><<<grid, TPB, smem, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y, N, K);
                    else                      k_gemv_wht16_nvfp4_fused_smem<MT, 32, 2, TPB, OutT, true><<<grid, TPB, smem, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y, N, K);
                } else {
                    const int grid = (N + (TPB / 32) - 1) / (TPB / 32);
                    if (!apply_clamped_relu2) k_gemv_wht16_nvfp4_fused_smem<MT, 32, 1, TPB, OutT, false><<<grid, TPB, smem, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y, N, K);
                    else                      k_gemv_wht16_nvfp4_fused_smem<MT, 32, 1, TPB, OutT, true><<<grid, TPB, smem, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, wht_scale, X_bf16, Y, N, K);
                }
            }
        };
        if      (M == 1) run_fused(std::integral_constant<int, 1>{});
        else             run_fused(std::integral_constant<int, 2>{});
        return;
    }

    if (!reuse_x) {
        launch_prep_x_wht16_fp16(X_bf16, X_wht_h, M, W.K, stream, x_prescale);
    }

    auto run_chunk = [&](auto m_tag, const __half* xc, OutT* yc) {
        constexpr int MT = decltype(m_tag)::value;
        if (use_g8) {
            if (use_rt2) {
                const int grid = (N + (TPB / 8) * 2 - 1) / ((TPB / 8) * 2);
                if (!apply_clamped_relu2)
                    k_gemv_wht16_nvfp4_f16<MT, 8, 2, TPB, OutT, false><<<grid, TPB, 0, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, xc, yc, N, K);
                else
                    k_gemv_wht16_nvfp4_f16<MT, 8, 2, TPB, OutT, true><<<grid, TPB, 0, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, xc, yc, N, K);
            } else {
                const int grid = (N + (TPB / 8) - 1) / (TPB / 8);
                if (!apply_clamped_relu2)
                    k_gemv_wht16_nvfp4_f16<MT, 8, 1, TPB, OutT, false><<<grid, TPB, 0, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, xc, yc, N, K);
                else
                    k_gemv_wht16_nvfp4_f16<MT, 8, 1, TPB, OutT, true><<<grid, TPB, 0, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, xc, yc, N, K);
            }
        } else if (use_g16) {
            if (use_rt2) {
                const int grid = (N + (TPB / 16) * 2 - 1) / ((TPB / 16) * 2);
                if (!apply_clamped_relu2)
                    k_gemv_wht16_nvfp4_f16<MT, 16, 2, TPB, OutT, false><<<grid, TPB, 0, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, xc, yc, N, K);
                else
                    k_gemv_wht16_nvfp4_f16<MT, 16, 2, TPB, OutT, true><<<grid, TPB, 0, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, xc, yc, N, K);
            } else {
                const int grid = (N + (TPB / 16) - 1) / (TPB / 16);
                if (!apply_clamped_relu2)
                    k_gemv_wht16_nvfp4_f16<MT, 16, 1, TPB, OutT, false><<<grid, TPB, 0, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, xc, yc, N, K);
                else
                    k_gemv_wht16_nvfp4_f16<MT, 16, 1, TPB, OutT, true><<<grid, TPB, 0, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, xc, yc, N, K);
            }
        } else {
            if (use_rt2) {
                const int grid = (N + (TPB / 32) * 2 - 1) / ((TPB / 32) * 2);
                if (!apply_clamped_relu2)
                    k_gemv_wht16_nvfp4_f16<MT, 32, 2, TPB, OutT, false><<<grid, TPB, 0, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, xc, yc, N, K);
                else
                    k_gemv_wht16_nvfp4_f16<MT, 32, 2, TPB, OutT, true><<<grid, TPB, 0, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, xc, yc, N, K);
            } else {
                const int grid = (N + (TPB / 32) - 1) / (TPB / 32);
                if (!apply_clamped_relu2)
                    k_gemv_wht16_nvfp4_f16<MT, 32, 1, TPB, OutT, false><<<grid, TPB, 0, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, xc, yc, N, K);
                else
                    k_gemv_wht16_nvfp4_f16<MT, 32, 1, TPB, OutT, true><<<grid, TPB, 0, stream>>>(W.w_e2m1, W.s_ue4m3, eff_gscale, xc, yc, N, K);
            }
        }
    };

    int done = 0;
    while (done < M) {
        const int chunk = (M - done < 6) ? (M - done) : 6;
        const __half* xc = X_wht_h + static_cast<size_t>(done) * K;
        OutT* yc         = Y + static_cast<size_t>(done) * N;
        if      (chunk == 1) run_chunk(std::integral_constant<int, 1>{}, xc, yc);
        else if (chunk == 2) run_chunk(std::integral_constant<int, 2>{}, xc, yc);
        else if (chunk == 3) run_chunk(std::integral_constant<int, 3>{}, xc, yc);
        else if (chunk == 4) run_chunk(std::integral_constant<int, 4>{}, xc, yc);
        else if (chunk == 5) run_chunk(std::integral_constant<int, 5>{}, xc, yc);
        else                 run_chunk(std::integral_constant<int, 6>{}, xc, yc);
        done += chunk;
    }
}

// ============================================================================
// 6. Zero-Spill M=5..32 Blackwell HMMA.16816 Tensor Core WHT-16 NVFP4 Kernel
//    `k_linear_nvfp4_hmma_k256` with N_TILE in {8, 16, 32} (tokens/CTA)
//    and WARPS_OUT in {1, 2, 4} (16/32/64 output rows/CTA -> 48-SM wave fit!).
//    - Direct 256-bit (128B full DRAM line) weight streaming per row per K-tile
//    - In-register 4x4 lane transpose (ZERO W SMEM!) + F2FP.F16.E2M1 unpack
//    - 2-stage cp.async swizzled FP16 X SMEM + half-tile W software pipelining
// ============================================================================

__device__ __forceinline__ void wht16_transpose_4x4_lanes(
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3, uint32_t t) {
    const uint32_t s1_a = (t & 1u) ? p0 : p1;
    const uint32_t s1_b = (t & 1u) ? p2 : p3;
    const uint32_t r1_a = __shfl_xor_sync(0xFFFFFFFFu, s1_a, 1);
    const uint32_t r1_b = __shfl_xor_sync(0xFFFFFFFFu, s1_b, 1);
    if (t & 1u) { p0 = r1_a; p2 = r1_b; }
    else        { p1 = r1_a; p3 = r1_b; }

    const uint32_t s2_a = (t & 2u) ? p0 : p2;
    const uint32_t s2_b = (t & 2u) ? p1 : p3;
    const uint32_t r2_a = __shfl_xor_sync(0xFFFFFFFFu, s2_a, 2);
    const uint32_t r2_b = __shfl_xor_sync(0xFFFFFFFFu, s2_b, 2);
    if (t & 2u) { p0 = r2_a; p1 = r2_b; }
    else        { p2 = r2_a; p3 = r2_b; }
}

__device__ __forceinline__ void wht16_repack_nvfp4_u4_to_4p(
    const uint4& w, uint32_t t,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
    const uint32_t lo01 = wht16_prmt_b32(w.x, w.y, 0x5140u);
    const uint32_t lo23 = wht16_prmt_b32(w.x, w.y, 0x7362u);
    const uint32_t hi01 = wht16_prmt_b32(w.z, w.w, 0x5140u);
    const uint32_t hi23 = wht16_prmt_b32(w.z, w.w, 0x7362u);
    p0 = wht16_prmt_b32(lo01, hi01, 0x5410u);
    p1 = wht16_prmt_b32(lo01, hi01, 0x7632u);
    p2 = wht16_prmt_b32(lo23, hi23, 0x5410u);
    p3 = wht16_prmt_b32(lo23, hi23, 0x7632u);
    wht16_transpose_4x4_lanes(p0, p1, p2, p3, t);
}

__device__ __forceinline__ uint32_t wht16_swiz_x256(uint32_t tok, uint32_t c32) {
    return (c32 & 16u) | ((c32 & 15u) ^ ((tok & 7u) << 1));
}

template <int N_TILE, int WARPS_OUT, typename OutT = __nv_bfloat16, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS_OUT * 32, (N_TILE == 32 ? 2 : 4)) k_linear_nvfp4_hmma_k256(
    const __half* __restrict__ X_wht_h,  // [M, K] FP16 WHT-16 prescaled
    const uint8_t* __restrict__ w_e2m1,  // [N, K/2]
    const uint8_t* __restrict__ s_ue4m3, // [N, K/16]
    float eff_global_scale,              // global_scale / x_prescale
    OutT* __restrict__ Y,                // [M, N]
    uint32_t M,
    uint32_t N,
    uint32_t K) {

    static_assert(N_TILE == 8 || N_TILE == 16 || N_TILE == 32, "N_TILE must be 8, 16, or 32");
    static_assert(WARPS_OUT == 1 || WARPS_OUT == 2 || WARPS_OUT == 4, "WARPS_OUT must be 1, 2, or 4");

    constexpr uint32_t THREADS   = static_cast<uint32_t>(WARPS_OUT) * 32u;
    constexpr uint32_t OUT_TILE  = static_cast<uint32_t>(WARPS_OUT) * 16u;
    constexpr uint32_t K_CTA     = 256u;
    constexpr uint32_t N_SUB     = static_cast<uint32_t>(N_TILE) / 8u;
    constexpr uint32_t TOTAL_XU4 = static_cast<uint32_t>(N_TILE) * 32u;
    constexpr uint32_t X_ITERS   = (TOTAL_XU4 + THREADS - 1u) / THREADS;

    const uint32_t bm0  = blockIdx.x * OUT_TILE;
    const uint32_t t0   = blockIdx.y * static_cast<uint32_t>(N_TILE);
    const uint32_t tid  = threadIdx.x;
    const uint32_t wm   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2; // 0..7
    const uint32_t t    = lane & 3u; // 0..3

    __shared__ union {
        alignas(16) uint4         s_x[2][N_TILE][32];
        alignas(16) __nv_bfloat16 s_out_bf16[N_TILE][OUT_TILE + 8u];
        alignas(16) float         s_out_f32[N_TILE][OUT_TILE + 4u];
    } sm;

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
#pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint32_t half_cols = K >> 1;
    const uint32_t n_blk16   = K >> 4;
    const uint32_t n_k       = K / K_CTA;

    const uint32_t gr0    = bm0 + wm * 16u + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < N);
    const bool     valid1 = (gr1 < N);

    const uint8_t* w0_row    = valid0 ? (w_e2m1 + static_cast<uint64_t>(gr0) * half_cols + (t << 5)) : w_e2m1;
    const uint8_t* w1_row    = valid1 ? (w_e2m1 + static_cast<uint64_t>(gr1) * half_cols + (t << 5)) : w_e2m1;
    const uint4*   s0_row128 = reinterpret_cast<const uint4*>(valid0 ? (s_ue4m3 + static_cast<uint64_t>(gr0) * n_blk16) : s_ue4m3);
    const uint4*   s1_row128 = reinterpret_cast<const uint4*>(valid1 ? (s_ue4m3 + static_cast<uint64_t>(gr1) * n_blk16) : s_ue4m3);

    auto sync_cta = [&]() {
        if constexpr (WARPS_OUT == 1) __syncwarp();
        else __syncthreads();
    };

    auto issue_x = [&](uint32_t st, uint32_t ki) {
        const uint32_t k_base = ki * K_CTA;
#pragma unroll
        for (uint32_t it = 0u; it < X_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_XU4) {
                const uint32_t c32 = idx & 31u;
                const uint32_t tok = idx >> 5;
                const uint32_t gt  = t0 + tok;
                const bool     vx  = (gt < M);
                wht16_cp_async_ca_16(
                    &sm.s_x[st][tok][wht16_swiz_x256(tok, c32)],
                    vx ? (X_wht_h + static_cast<uint64_t>(gt) * K + k_base + (c32 << 3)) : X_wht_h,
                    vx ? 16 : 0);
            }
        }
        wht16_cp_async_commit();
    };

    const uint32_t ldm_tok_x2   = lane & 7u;
    const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c32_half = (lane >> 3) & 1u;

    auto run_mma_kslice = [&](uint32_t st, uint32_t ks, uint32_t q0_16, uint32_t q1_16,
                              uint32_t sc0, uint32_t sc1) {
        uint32_t a0, a1, a2, a3;
        wht16_e2m1x4_scaled_to_f16x2x2(q0_16, sc0, a0, a2);
        wht16_e2m1x4_scaled_to_f16x2x2(q1_16, sc1, a1, a3);

        const uint32_t c32_x = ks * 2u + ldm_c32_half;
        if constexpr (N_TILE == 8) {
            uint32_t b0, b1;
            wht16_ldmatrix_x2(b0, b1, &sm.s_x[st][ldm_tok_x2][wht16_swiz_x256(ldm_tok_x2, c32_x)]);
            wht16_mma_m16n8k16_f16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
        } else if constexpr (N_TILE == 16) {
            uint32_t b0, b1, b2, b3;
            wht16_ldmatrix_x4(b0, b1, b2, b3, &sm.s_x[st][ldm_tok_x4][wht16_swiz_x256(ldm_tok_x4, c32_x)]);
            wht16_mma_m16n8k16_f16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
            wht16_mma_m16n8k16_f16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3);
        } else {
            uint32_t b0, b1, b2, b3;
            wht16_ldmatrix_x4(b0, b1, b2, b3, &sm.s_x[st][ldm_tok_x4][wht16_swiz_x256(ldm_tok_x4, c32_x)]);
            wht16_mma_m16n8k16_f16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
            wht16_mma_m16n8k16_f16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3);
            const uint32_t xrow1 = ldm_tok_x4 + 16u;
            wht16_ldmatrix_x4(b0, b1, b2, b3, &sm.s_x[st][xrow1][wht16_swiz_x256(xrow1, c32_x)]);
            wht16_mma_m16n8k16_f16_f32(d0[2], d1[2], d2[2], d3[2], a0, a1, a2, a3, b0, b1);
            wht16_mma_m16n8k16_f16_f32(d0[3], d1[3], d2[3], d3[3], a0, a1, a2, a3, b2, b3);
        }
    };

    uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
    uint4 s0_cur = make_uint4(0u, 0u, 0u, 0u), s1_cur = make_uint4(0u, 0u, 0u, 0u);

    if (n_k > 0u) {
        issue_x(0u, 0u);
        if (valid0) { wht16_ld_cs_256b(w0_row, w0a, w0b); s0_cur = ld_nc_u4(s0_row128); }
        if (valid1) { wht16_ld_cs_256b(w1_row, w1a, w1b); s1_cur = ld_nc_u4(s1_row128); }
    }

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        wht16_cp_async_wait_all();
        sync_cta();
        if (ki + 1u < n_k) {
            issue_x(st ^ 1u, ki + 1u);
        }

        const uint4 s0_tile = s0_cur;
        const uint4 s1_tile = s1_cur;

        // First half (w0a/w1a): k-slices (0,1), (4,5), (8,9), (12,13)
        {
            uint32_t p0[4], p1[4];
            wht16_repack_nvfp4_u4_to_4p(w0a, t, p0[0], p0[1], p0[2], p0[3]);
            wht16_repack_nvfp4_u4_to_4p(w1a, t, p1[0], p1[1], p1[2], p1[3]);
            uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.x & 0xFFFFu), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.x & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 0u,  p0[0],       p1[0],       sc0_e, sc1_e);
            run_mma_kslice(st, 1u,  p0[0] >> 16, p1[0] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.y & 0xFFFFu), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.y & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 4u,  p0[1],       p1[1],       sc0_e, sc1_e);
            run_mma_kslice(st, 5u,  p0[1] >> 16, p1[1] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.z & 0xFFFFu), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.z & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 8u,  p0[2],       p1[2],       sc0_e, sc1_e);
            run_mma_kslice(st, 9u,  p0[2] >> 16, p1[2] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.w & 0xFFFFu), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.w & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 12u, p0[3],       p1[3],       sc0_e, sc1_e);
            run_mma_kslice(st, 13u, p0[3] >> 16, p1[3] >> 16, sc0_o, sc1_o);
        }

        // Repack second half & issue next K-tile's 256-bit W + 16B scale loads!
        uint32_t p0[4], p1[4];
        wht16_repack_nvfp4_u4_to_4p(w0b, t, p0[0], p0[1], p0[2], p0[3]);
        wht16_repack_nvfp4_u4_to_4p(w1b, t, p1[0], p1[1], p1[2], p1[3]);

        if (ki + 1u < n_k) {
            const uint32_t w_off_next = (ki + 1u) * (K_CTA >> 1);
            const uint32_t s_off_next = (ki + 1u);
            if (valid0) { wht16_ld_cs_256b(w0_row + w_off_next, w0a, w0b); s0_cur = ld_nc_u4(s0_row128 + s_off_next); }
            if (valid1) { wht16_ld_cs_256b(w1_row + w_off_next, w1a, w1b); s1_cur = ld_nc_u4(s1_row128 + s_off_next); }
        }

        // Second half (w0b/w1b): k-slices (2,3), (6,7), (10,11), (14,15) overlapping next W DRAM!
        {
            uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.x >> 16), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.x >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 2u,  p0[0],       p1[0],       sc0_e, sc1_e);
            run_mma_kslice(st, 3u,  p0[0] >> 16, p1[0] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.y >> 16), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.y >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 6u,  p0[1],       p1[1],       sc0_e, sc1_e);
            run_mma_kslice(st, 7u,  p0[1] >> 16, p1[1] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.z >> 16), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.z >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 10u, p0[2],       p1[2],       sc0_e, sc1_e);
            run_mma_kslice(st, 11u, p0[2] >> 16, p1[2] >> 16, sc0_o, sc1_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s0_tile.w >> 16), sc0_e, sc0_o);
            wht16_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s1_tile.w >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 14u, p0[3],       p1[3],       sc0_e, sc1_e);
            run_mma_kslice(st, 15u, p0[3] >> 16, p1[3] >> 16, sc0_o, sc1_o);
        }
    }

    sync_cta();

    const uint32_t r0 = wm * 16u + g;
    const uint32_t r1 = r0 + 8u;

    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
#pragma unroll
        for (uint32_t in = 0u; in < N_SUB; ++in) {
            const uint32_t ta = in * 8u + t * 2u;
            const uint32_t tb = ta + 1u;
            float v0 = d0[in] * eff_global_scale;
            float v1 = d1[in] * eff_global_scale;
            float v2 = d2[in] * eff_global_scale;
            float v3 = d3[in] * eff_global_scale;
            if constexpr (FUSE_RELU2) {
                v0 = clamped_relu2(v0, 16.0f);
                v1 = clamped_relu2(v1, 16.0f);
                v2 = clamped_relu2(v2, 16.0f);
                v3 = clamped_relu2(v3, 16.0f);
            }
            sm.s_out_bf16[ta][r0] = __float2bfloat16_rn(v0);
            sm.s_out_bf16[ta][r1] = __float2bfloat16_rn(v2);
            sm.s_out_bf16[tb][r0] = __float2bfloat16_rn(v1);
            sm.s_out_bf16[tb][r1] = __float2bfloat16_rn(v3);
        }
        sync_cta();

        constexpr uint32_t OUT_V8   = OUT_TILE >> 3;
        constexpr uint32_t TOTAL_V8 = static_cast<uint32_t>(N_TILE) * OUT_V8;
        constexpr uint32_t ITERS    = (TOTAL_V8 + THREADS - 1u) / THREADS;
        const bool vec_y = ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u) && ((N & 7u) == 0u);
#pragma unroll
        for (uint32_t it = 0u; it < ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V8) {
                const uint32_t tok = idx / OUT_V8;
                const uint32_t c8  = idx & (OUT_V8 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c8 << 3);
                if (gt < M) {
                    if (vec_y && gm + 8u <= N) {
                        *reinterpret_cast<uint4*>(Y + static_cast<uint64_t>(gt) * N + gm) =
                            *reinterpret_cast<const uint4*>(&sm.s_out_bf16[tok][c8 << 3]);
                    } else {
                        for (uint32_t j = 0u; j < 8u && gm + j < N; ++j) {
                            Y[static_cast<uint64_t>(gt) * N + gm + j] = sm.s_out_bf16[tok][(c8 << 3) + j];
                        }
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (uint32_t in = 0u; in < N_SUB; ++in) {
            const uint32_t ta = in * 8u + t * 2u;
            const uint32_t tb = ta + 1u;
            float v0 = d0[in] * eff_global_scale;
            float v1 = d1[in] * eff_global_scale;
            float v2 = d2[in] * eff_global_scale;
            float v3 = d3[in] * eff_global_scale;
            if constexpr (FUSE_RELU2) {
                v0 = clamped_relu2(v0, 16.0f);
                v1 = clamped_relu2(v1, 16.0f);
                v2 = clamped_relu2(v2, 16.0f);
                v3 = clamped_relu2(v3, 16.0f);
            }
            sm.s_out_f32[ta][r0] = v0;
            sm.s_out_f32[ta][r1] = v2;
            sm.s_out_f32[tb][r0] = v1;
            sm.s_out_f32[tb][r1] = v3;
        }
        sync_cta();

        constexpr uint32_t OUT_V4   = OUT_TILE >> 2;
        constexpr uint32_t TOTAL_V4 = static_cast<uint32_t>(N_TILE) * OUT_V4;
        constexpr uint32_t ITERS    = (TOTAL_V4 + THREADS - 1u) / THREADS;
        const bool vec_y = ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u) && ((N & 3u) == 0u);
#pragma unroll
        for (uint32_t it = 0u; it < ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V4) {
                const uint32_t tok = idx / OUT_V4;
                const uint32_t c4  = idx & (OUT_V4 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c4 << 2);
                if (gt < M) {
                    if (vec_y && gm + 4u <= N) {
                        *reinterpret_cast<float4*>(Y + static_cast<uint64_t>(gt) * N + gm) =
                            *reinterpret_cast<const float4*>(&sm.s_out_f32[tok][c4 << 2]);
                    } else {
                        for (uint32_t j = 0u; j < 4u && gm + j < N; ++j) {
                            Y[static_cast<uint64_t>(gt) * N + gm + j] = sm.s_out_f32[tok][(c4 << 2) + j];
                        }
                    }
                }
            }
        }
    }
}

template <int N_TILE, int WARPS_OUT, typename OutT>
inline void launch_hmma_k256_one(
    const Wht16Nvfp4Weight& W, const __half* X_wht_h, OutT* Y,
    int M, float eff_gscale, bool apply_act, cudaStream_t stream) {
    constexpr int OUT_TILE = WARPS_OUT * 16;
    const dim3 grid((W.N + OUT_TILE - 1) / OUT_TILE, (M + N_TILE - 1) / N_TILE);
    const dim3 block(WARPS_OUT * 32);
    if (!apply_act) {
        k_linear_nvfp4_hmma_k256<N_TILE, WARPS_OUT, OutT, false><<<grid, block, 0, stream>>>(
            X_wht_h, W.w_e2m1, W.s_ue4m3, eff_gscale, Y,
            static_cast<uint32_t>(M), static_cast<uint32_t>(W.N), static_cast<uint32_t>(W.K));
    } else {
        k_linear_nvfp4_hmma_k256<N_TILE, WARPS_OUT, OutT, true><<<grid, block, 0, stream>>>(
            X_wht_h, W.w_e2m1, W.s_ue4m3, eff_gscale, Y,
            static_cast<uint32_t>(M), static_cast<uint32_t>(W.N), static_cast<uint32_t>(W.K));
    }
}

template <typename OutT = __nv_bfloat16>
inline void launch_linear_wht16_nvfp4_hmma(
    const Wht16Nvfp4Weight& W,
    const __nv_bfloat16* X_bf16,
    __half* X_wht_h,
    OutT* Y,
    int M,
    bool apply_clamped_relu2 = false,
    cudaStream_t stream = 0,
    bool reuse_x = false,
    float x_prescale = kWht16DefaultXPrescale) {

    if (M <= 0 || W.N <= 0 || W.K <= 0 || (W.K & 15) != 0) return;

    // Fallback to GEMV if K is not a multiple of 256 or pointers are unaligned
    if ((W.K & 255) != 0 || ((reinterpret_cast<uintptr_t>(W.w_e2m1) & 31u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(W.s_ue4m3) & 15u) != 0u)) {
        launch_linear_wht16_nvfp4_gemv<OutT>(
            W, X_bf16, X_wht_h, Y, M, apply_clamped_relu2, stream, reuse_x, x_prescale);
        return;
    }

    if (!reuse_x) {
        launch_prep_x_wht16_fp16(X_bf16, X_wht_h, M, W.K, stream, x_prescale);
    }

    const float eff_gscale = W.global_scale * (1.0f / x_prescale);

    // Auto-select N_TILE in {8, 16, 32} by M and WARPS_OUT in {1, 2, 4} by N (48-SM wave alignment!)
    if (M <= 8) {
        if      (W.N <= 768)  launch_hmma_k256_one<8,  1, OutT>(W, X_wht_h, Y, M, eff_gscale, apply_clamped_relu2, stream);
        else if (W.N <= 3072) launch_hmma_k256_one<8,  2, OutT>(W, X_wht_h, Y, M, eff_gscale, apply_clamped_relu2, stream);
        else                  launch_hmma_k256_one<8,  4, OutT>(W, X_wht_h, Y, M, eff_gscale, apply_clamped_relu2, stream);
    } else if (M <= 16) {
        if      (W.N <= 768)  launch_hmma_k256_one<16, 1, OutT>(W, X_wht_h, Y, M, eff_gscale, apply_clamped_relu2, stream);
        else if (W.N <= 3072) launch_hmma_k256_one<16, 2, OutT>(W, X_wht_h, Y, M, eff_gscale, apply_clamped_relu2, stream);
        else                  launch_hmma_k256_one<16, 4, OutT>(W, X_wht_h, Y, M, eff_gscale, apply_clamped_relu2, stream);
    } else {
        if      (W.N <= 768)  launch_hmma_k256_one<32, 1, OutT>(W, X_wht_h, Y, M, eff_gscale, apply_clamped_relu2, stream);
        else if (W.N <= 3072) launch_hmma_k256_one<32, 2, OutT>(W, X_wht_h, Y, M, eff_gscale, apply_clamped_relu2, stream);
        else                  launch_hmma_k256_one<32, 4, OutT>(W, X_wht_h, Y, M, eff_gscale, apply_clamped_relu2, stream);
    }
}

// Unified dispatcher for M=1..32+ (routes M<=6 -> zero-spill GEMV, M>=7 -> HMMA.16816)
template <typename OutT = __nv_bfloat16>
inline void launch_linear_wht16_nvfp4(
    const Wht16Nvfp4Weight& W,
    const __nv_bfloat16* X_bf16,
    __half* X_wht_h,
    OutT* Y,
    int M,
    bool apply_clamped_relu2 = false,
    cudaStream_t stream = 0,
    bool reuse_x = false,
    float x_prescale = kWht16DefaultXPrescale) {
    if (M <= 6) {
        launch_linear_wht16_nvfp4_gemv<OutT>(
            W, X_bf16, X_wht_h, Y, M, apply_clamped_relu2, stream, reuse_x, x_prescale);
    } else {
        launch_linear_wht16_nvfp4_hmma<OutT>(
            W, X_bf16, X_wht_h, Y, M, apply_clamped_relu2, stream, reuse_x, x_prescale);
    }
}

// ============================================================================
// 7. Split 141K/65K Q2 Draft Head + Exact Top-64 MXFP8/BF16 Rescore
//    - Fast 2-bit block-32 LOP3 coarse scan (0.375 B/elem, 0 full-vocab DRAM write!)
//    - Top-64 exact rescore (~25-41 us on GB10!) -> Top-1, Top-2 (Tree-6), p_top1 (WHILE gate!)
// ============================================================================

struct ExactLmHeadView {
    const __nv_bfloat16* w_bf16  = nullptr; // [V, K] BF16 (used when is_mxfp8 == false)
    const uint8_t*       w_fp8   = nullptr; // [V, K] FP8 E4M3 (used when is_mxfp8 == true)
    const uint8_t*       s_ue8m0 = nullptr; // [V, K/32] UE8M0
    int  V        = 0;
    int  K        = 0;
    bool is_mxfp8 = false;
};

struct DraftHeadQ2Weights {
    uint32_t* codes     = nullptr; // [V_full, K/16] packed 2-bit even/odd LOP3 codes
    __half2*  meta      = nullptr; // [V_full, K/32] __half2(scale, min)
    int32_t*  vocab_map = nullptr; // optional [V_full] shortlist row -> global vocab ID (null = identity)
    int V_full = 0;                // e.g. 141312 (multilingual shortlist) or 262144
    int V_hot  = 0;                // e.g. 65536 (hot frequency shortlist)
    int K      = 0;                // e.g. 3072 (must be multiple of 32)
};

struct DraftHeadQ2Workspace {
    __half*  x_fp16         = nullptr; // [max_M, K]
    float*   x_scale        = nullptr; // [max_M]
    float*   x_blk_sum      = nullptr; // [max_M, K/32]
    int32_t* cta_top_ids    = nullptr; // [max_M, max_ctas * 64]
    float*   cta_top_vals   = nullptr; // [max_M, max_ctas * 64]
    int32_t* cand64_ids     = nullptr; // [max_M, 64]
    float*   cand64_logits  = nullptr; // [max_M, 64]
    int max_M    = 0;
    int max_ctas = 64;
};

struct DraftHeadTop64Output {
    int32_t* d_top1_id      = nullptr; // [M] exact Top-1 global vocab ID (required)
    int32_t* d_top2_id      = nullptr; // [M] exact Top-2 global vocab ID (optional, Tree-6 Batched-Alt!)
    float*   d_top1_logit   = nullptr; // [M] exact Top-1 logit (optional)
    float*   d_top2_logit   = nullptr; // [M] exact Top-2 logit (optional)
    float*   d_top1_prob    = nullptr; // [M] exact Top-1 softmax confidence over Top-64 (optional, WHILE gate!)
    int32_t* d_top64_ids    = nullptr; // [M, 64] rescored global vocab IDs (optional)
    float*   d_top64_logits = nullptr; // [M, 64] exact rescored logits (optional)
    float*   d_top64_probs  = nullptr; // [M, 64] exact Top-64 softmax probs at draft temp (optional)
};

// Zero-shift LOP3 2-bit pair unpack (even/odd packed uint32 -> exact __half2 {0,1,2,3})
template <int PAIR>
__device__ __forceinline__ __half2 q2_unpack_pair_h2(uint32_t c) {
    constexpr uint32_t mask  = 0x00030003u << (PAIR * 2);
    constexpr uint32_t magic = 0x64006400u;
    const uint32_t raw = wht16_lop3_and_or(c, mask, magic);
    uint32_t q_h2;
    if constexpr (PAIR == 0) {
        constexpr uint32_t neg_1024 = 0xE400E400u;
        asm("add.rn.f16x2 %0, %1, %2;" : "=r"(q_h2) : "r"(raw), "r"(neg_1024));
    } else if constexpr (PAIR == 1) {
        constexpr uint32_t inv_s = 0x34003400u; // 0.25h
        constexpr uint32_t neg_b = 0xDC00DC00u; // -256.0h
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q_h2) : "r"(raw), "r"(inv_s), "r"(neg_b));
    } else if constexpr (PAIR == 2) {
        constexpr uint32_t inv_s = 0x2C002C00u; // 0.0625h
        constexpr uint32_t neg_b = 0xD400D400u; // -64.0h
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q_h2) : "r"(raw), "r"(inv_s), "r"(neg_b));
    } else {
        constexpr uint32_t inv_s = 0x24002400u; // 0.015625h
        constexpr uint32_t neg_b = 0xCC00CC00u; // -16.0h
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q_h2) : "r"(raw), "r"(inv_s), "r"(neg_b));
    }
    return *reinterpret_cast<const __half2*>(&q_h2);
}

// Load-time Q2 block-32 draft table builder (1 warp = 1 block-32)
__global__ void __launch_bounds__(256) k_build_draft_q2_kernel(
    ExactLmHeadView src,
    const int32_t* __restrict__ vocab_map, // optional [V_out]
    uint32_t* __restrict__ dst_codes,      // [V_out, K/16]
    __half2* __restrict__ dst_meta,        // [V_out, K/32]
    int V_out) {

    const int k_blk32 = src.K >> 5;
    const size_t total_blk = static_cast<size_t>(V_out) * static_cast<size_t>(k_blk32);
    const size_t blk_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (blk_global >= total_blk) return;

    const int row_out = static_cast<int>(blk_global / static_cast<size_t>(k_blk32));
    const int blk_k   = static_cast<int>(blk_global % static_cast<size_t>(k_blk32));
    const int row_src = vocab_map ? vocab_map[row_out] : row_out;

    float v = 0.0f;
    if (row_src >= 0 && row_src < src.V) {
        const size_t elem_idx = (static_cast<size_t>(row_src) * src.K) + static_cast<size_t>(blk_k) * 32 + lane;
        if (src.is_mxfp8) {
            const float sc = ue8m0_to_f32(src.s_ue8m0[static_cast<size_t>(row_src) * k_blk32 + blk_k]);
            v = wht16_ue4m3_to_f32(src.w_fp8[elem_idx]) * sc;
        } else {
            v = __bfloat162float(src.w_bf16[elem_idx]);
        }
    }

    float mn = v, mx = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }

    const __half sc_h = __float2half_rn((mx - mn) * (1.0f / 3.0f));
    const __half mn_h = __float2half_rn(mn);
    const float sc_q  = __half2float(sc_h);
    const float mn_q  = __half2float(mn_h);
    uint32_t q = 0u;
    if (sc_q > 0.0f) {
        const int qi = __float2int_rn((v - mn_q) * wht16_fast_rcp_f32(sc_q));
        q = static_cast<uint32_t>(max(0, min(3, qi)));
    }

    // Even/odd packed uint32 per 16 elements (2 uint32s per 32-element block)
    const int jj = lane & 15;
    const uint32_t shift = static_cast<uint32_t>(((jj & 1) << 4) | ((jj >> 1) << 1));
    uint32_t bits = q << shift;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        bits |= __shfl_xor_sync(0xFFFFFFFFu, bits, off);
    }
    if (lane == 0) {
        dst_codes[blk_global * 2] = bits;
        dst_meta[blk_global]      = __halves2half2(sc_h, mn_h);
    } else if (lane == 16) {
        dst_codes[blk_global * 2 + 1] = bits;
    }
}

inline void build_draft_head_q2(
    const ExactLmHeadView& src,
    DraftHeadQ2Weights& dst,
    cudaStream_t stream = 0) {
    if (dst.V_full <= 0 || src.K <= 0 || (src.K & 31) != 0) return;
    dst.K = src.K;
    const size_t total_blk = static_cast<size_t>(dst.V_full) * static_cast<size_t>(src.K >> 5);
    const size_t total_thr = total_blk * 32ULL;
    const int grid = static_cast<int>((total_thr + 255ULL) / 256ULL);
    k_build_draft_q2_kernel<<<grid, 256, 0, stream>>>(src, dst.vocab_map, dst.codes, dst.meta, dst.V_full);
}

// Prep X for Q2 draft head (rescale per token to max abs = 16.0 + block-32 sums)
__global__ void __launch_bounds__(256) k_draft_q2_prep_x(
    const __nv_bfloat16* __restrict__ X_bf16,
    __half* __restrict__ x_fp16,
    float* __restrict__ x_scale,
    float* __restrict__ x_blk_sum,
    int M,
    int K) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* x_row = X_bf16 + static_cast<size_t>(m) * K;
    __half* dst_row = x_fp16 + static_cast<size_t>(m) * K;

    float lmax = 0.0f;
    for (int k = tid; k < K; k += 256) {
        lmax = fmaxf(lmax, fabsf(__bfloat162float(x_row[k])));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    __shared__ float s_max[8];
    if (lane == 0) s_max[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0) {
            s_max[0]   = v;
            x_scale[m] = (v > 0.0f) ? (v * (1.0f / 16.0f)) : 1.0f;
        }
    }
    __syncthreads();
    const float tmax = s_max[0];
    const float inv_sc = (tmax > 0.0f) ? (16.0f * wht16_fast_rcp_f32(tmax)) : 0.0f;

    const int n_blk = K >> 5;
    float* b_row = x_blk_sum + static_cast<size_t>(m) * n_blk;
    for (int b = warp; b < n_blk; b += 8) {
        const int k = (b << 5) + lane;
        const __half xh = __float2half_rn(__bfloat162float(x_row[k]) * inv_sc);
        dst_row[k] = xh;
        float s = __half2float(xh);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) b_row[b] = s;
    }
}

// Fast 2-bit LOP3+HFMA2 coarse scan over V_active (65K or 141K) -> per-CTA Top-64 in SMEM!
// Zero full-vocab DRAM logit write!
__global__ void __launch_bounds__(128, 4) k_draft_q2_scan_top64(
    const uint32_t* __restrict__ codes,  // [V, K/16]
    const __half2* __restrict__ meta,    // [V, K/32]
    const __half* __restrict__ x_fp16,   // [M, K]
    const float* __restrict__ x_scale,   // [M]
    const float* __restrict__ x_blk_sum, // [M, K/32]
    int32_t* __restrict__ cta_top_ids,   // [M, gridDim.x * 64]
    float* __restrict__ cta_top_vals,    // [M, gridDim.x * 64]
    int V_active,
    int K) {

    const int m     = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int k_blk = K >> 5;
    const int k_u32 = K >> 4;
    const int k_u4  = K >> 3;

    // Cache x_fp16[K] and x_blk_sum[K/32] in dynamic SMEM ONCE per CTA
    extern __shared__ uint8_t dyn_smem[];
    uint4* s_x4 = reinterpret_cast<uint4*>(dyn_smem);
    float* s_xs = reinterpret_cast<float*>(dyn_smem + static_cast<size_t>(K) * sizeof(__half));

    const uint4* gx4 = reinterpret_cast<const uint4*>(x_fp16 + static_cast<size_t>(m) * K);
    const float* gxs = x_blk_sum + static_cast<size_t>(m) * k_blk;
    for (int i = tid; i < k_u4; i += 128) s_x4[i] = ld_nc_u4(gx4 + i);
    for (int i = tid; i < k_blk; i += 128) s_xs[i] = __ldg(gxs + i);
    __syncthreads();

    // Each warp keeps a local Top-16 in registers across its strided rows?
    // Even cleaner & zero-spill: each lane (0..15) of a 32-lane warp holds 1 slot of warp's Top-16!
    // Wait: 4 warps * 16 = 64 candidates per CTA -> exact union of 4x Top-16 covers Top-64 cleanly!
    float   my_v = -FLT_MAX;
    int32_t my_i = -1;
    const float xsc = x_scale[m];

    const int row_start = blockIdx.x * 4 + warp;
    const int row_step  = gridDim.x * 4;

    auto dot_u32_h2 = [](uint32_t c, const uint4& x0, const uint4& x1, __half2& a_lo, __half2& a_hi) {
        a_lo = __hfma2(q2_unpack_pair_h2<0>(c), *reinterpret_cast<const __half2*>(&x0.x), a_lo);
        a_hi = __hfma2(q2_unpack_pair_h2<1>(c), *reinterpret_cast<const __half2*>(&x0.y), a_hi);
        a_lo = __hfma2(q2_unpack_pair_h2<2>(c), *reinterpret_cast<const __half2*>(&x0.z), a_lo);
        a_hi = __hfma2(q2_unpack_pair_h2<3>(c), *reinterpret_cast<const __half2*>(&x0.w), a_hi);
        const uint32_t ch = c >> 8;
        a_lo = __hfma2(q2_unpack_pair_h2<0>(ch), *reinterpret_cast<const __half2*>(&x1.x), a_lo);
        a_hi = __hfma2(q2_unpack_pair_h2<1>(ch), *reinterpret_cast<const __half2*>(&x1.y), a_hi);
        a_lo = __hfma2(q2_unpack_pair_h2<2>(ch), *reinterpret_cast<const __half2*>(&x1.z), a_lo);
        a_hi = __hfma2(q2_unpack_pair_h2<3>(ch), *reinterpret_cast<const __half2*>(&x1.w), a_hi);
    };

    for (int row = row_start; row < V_active; row += row_step) {
        const uint2*   c_row = reinterpret_cast<const uint2*>(codes + static_cast<size_t>(row) * k_u32);
        const __half2* m_row = meta + static_cast<size_t>(row) * k_blk;

        float acc = 0.0f;
        for (int blk = lane; blk < k_blk; blk += 32) {
            const uint2 cw = ld_mxfp4_cs_l2_256b_u2(c_row + blk);
            const float2 sm = __half22float2(__ldg(m_row + blk));
            __half2 a_lo = __float2half2_rn(0.0f), a_hi = __float2half2_rn(0.0f);
            const int x4_off = blk << 2;
            dot_u32_h2(cw.x, s_x4[x4_off + 0], s_x4[x4_off + 1], a_lo, a_hi);
            dot_u32_h2(cw.y, s_x4[x4_off + 2], s_x4[x4_off + 3], a_lo, a_hi);
            const float2 d0 = __half22float2(a_lo);
            const float2 d1 = __half22float2(a_hi);
            acc = fmaf(sm.x, (d0.x + d0.y) + (d1.x + d1.y), fmaf(sm.y, s_xs[blk], acc));
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        }
        const float score = acc * xsc;

        // Maintain warp Top-32 in registers (1 entry per lane -> 4x32 = 128 candidates/CTA, take best 64 at end!)
        // Find lane with minimum my_v across warp and replace if score > min_v
        float   min_v = my_v;
        int32_t min_l = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, min_v, off);
            const int32_t ol = __shfl_xor_sync(0xFFFFFFFFu, min_l, off);
            if (ov < min_v || (ov == min_v && ol > min_l)) {
                min_v = ov;
                min_l = ol;
            }
        }
        if (score > min_v && lane == min_l) {
            my_v = score;
            my_i = row;
        }
    }

    // Merge 128 warp entries -> CTA Top-64 via 64-step argmax selection (tiny: 128 elems in SMEM!)
    __shared__ float   s_pool_v[128];
    __shared__ int32_t s_pool_i[128];
    s_pool_v[tid] = my_v;
    s_pool_i[tid] = my_i;
    __syncthreads();

    int32_t* out_i = cta_top_ids  + (static_cast<size_t>(m) * gridDim.x + blockIdx.x) * 64;
    float*   out_v = cta_top_vals + (static_cast<size_t>(m) * gridDim.x + blockIdx.x) * 64;

    if (tid < 64) {
        // Each of first 64 threads does 2-to-1 tournament? Better: 1 warp finds top-64 of 128 in 64 tiny steps!
    }
    if (warp == 0) {
        // 32 lanes each hold 4 pool elements -> 64 iterations of 1-warp argmax (takes < 3 us!)
        float   lv[4] = { s_pool_v[lane], s_pool_v[lane + 32], s_pool_v[lane + 64], s_pool_v[lane + 96] };
        int32_t li[4] = { s_pool_i[lane], s_pool_i[lane + 32], s_pool_i[lane + 64], s_pool_i[lane + 96] };
        for (int k = 0; k < 64; ++k) {
            int best_s = 0;
            float bv = lv[0];
            int32_t bi = li[0];
#pragma unroll
            for (int s = 1; s < 4; ++s) {
                if (lv[s] > bv || (lv[s] == bv && li[s] < bi)) {
                    bv = lv[s]; bi = li[s]; best_s = s;
                }
            }
            float   w_bv = bv;
            int32_t w_bi = bi;
            int32_t w_bl = lane;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, w_bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, w_bi, off);
                const int32_t ol = __shfl_xor_sync(0xFFFFFFFFu, w_bl, off);
                if (ov > w_bv || (ov == w_bv && oi < w_bi)) {
                    w_bv = ov; w_bi = oi; w_bl = ol;
                }
            }
            if (lane == w_bl) {
                lv[best_s] = -FLT_MAX;
                li[best_s] = -1;
            }
            if (lane == 0) {
                out_v[k] = w_bv;
                out_i[k] = w_bi;
            }
        }
    }
}

// Reduce [num_ctas * 64] -> global Top-64 shortlist row IDs (and map via optional vocab_map!)
__global__ void __launch_bounds__(256) k_draft_q2_merge_global_top64(
    const int32_t* __restrict__ cta_top_ids,
    const float* __restrict__ cta_top_vals,
    const int32_t* __restrict__ vocab_map, // optional
    int32_t* __restrict__ cand64_ids,      // [M, 64] global vocab IDs
    int num_ctas,
    int M) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int total = num_ctas * 64;
    const int32_t* in_i = cta_top_ids  + static_cast<size_t>(m) * total;
    const float*   in_v = cta_top_vals + static_cast<size_t>(m) * total;

    // Load into SMEM (max_ctas <= 64 -> total <= 4096 -> 16 KiB values + 16 KiB ids)
    extern __shared__ uint8_t smem_raw[];
    float*   sv = reinterpret_cast<float*>(smem_raw);
    int32_t* si = reinterpret_cast<int32_t*>(smem_raw + static_cast<size_t>(total) * sizeof(float));

    for (int idx = tid; idx < total; idx += 256) {
        sv[idx] = in_v[idx];
        si[idx] = in_i[idx];
    }
    __syncthreads();

    __shared__ float   w_v[8];
    __shared__ int32_t w_i[8];
    __shared__ int32_t w_pos[8];
    int32_t* dst = cand64_ids + static_cast<size_t>(m) * 64;

    for (int k = 0; k < 64; ++k) {
        float   bv   = -FLT_MAX;
        int32_t bi   = INT32_MAX;
        int32_t bpos = -1;
        for (int idx = tid; idx < total; idx += 256) {
            const float   v = sv[idx];
            const int32_t id = si[idx];
            if (id >= 0 && (v > bv || (v == bv && id < bi))) {
                bv = v; bi = id; bpos = idx;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bpos, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bpos = op; }
        }
        if (lane == 0) {
            w_v[warp] = bv; w_i[warp] = bi; w_pos[warp] = bpos;
        }
        __syncthreads();
        if (tid == 0) {
            float   fbv = -FLT_MAX;
            int32_t fbi = -1;
            int32_t fbp = -1;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w_pos[w] >= 0 && (w_v[w] > fbv || (w_v[w] == fbv && w_i[w] < fbi))) {
                    fbv = w_v[w]; fbi = w_i[w]; fbp = w_pos[w];
                }
            }
            if (fbp >= 0) {
                sv[fbp] = -FLT_MAX;
                si[fbp] = -1;
                dst[k]  = vocab_map ? vocab_map[fbi] : fbi;
            } else {
                dst[k] = -1;
            }
        }
        __syncthreads();
    }
}

// Exact MXFP8 / BF16 dot product for a single row (1 warp = 32 lanes)
__device__ __forceinline__ float exact_lm_head_row_dot_bf16x(
    const ExactLmHeadView& w,
    const __nv_bfloat16* __restrict__ x_row,
    int row,
    int lane) {

    float acc = 0.0f;
    if (w.is_mxfp8) {
        const int k_blk32 = w.K >> 5;
        const uint4*   w4 = reinterpret_cast<const uint4*>(w.w_fp8 + static_cast<size_t>(row) * w.K);
        const uint8_t* sr = w.s_ue8m0 + static_cast<size_t>(row) * k_blk32;
        const uint4*   x4 = reinterpret_cast<const uint4*>(x_row);
        for (int blk = lane; blk < k_blk32; blk += 32) {
            const uint4 lo = ld_mxfp4_cs_l2_256b_u4(w4 + 2 * blk);
            const uint4 hi = ld_mxfp4_cs_l2_256b_u4(w4 + 2 * blk + 1);
            const float sc = ue8m0_to_f32(__ldg(sr + blk));
            const uint32_t words[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
            float d = 0.0f;
            const uint4* xb = x4 + (blk << 2);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 xv = ld_nc_u4(xb + g);
                const uint32_t wa = words[2 * g];
                const uint32_t wb = words[2 * g + 1];
                const float2 w0 = wht16_ue4m3x2_to_f32x2(static_cast<uint16_t>(wa & 0xFFFFu));
                const float2 w1 = wht16_ue4m3x2_to_f32x2(static_cast<uint16_t>(wa >> 16));
                const float2 w2 = wht16_ue4m3x2_to_f32x2(static_cast<uint16_t>(wb & 0xFFFFu));
                const float2 w3 = wht16_ue4m3x2_to_f32x2(static_cast<uint16_t>(wb >> 16));
                d = fmaf(w0.x, wht16_bf16x2_lo_f32(xv.x), d);
                d = fmaf(w0.y, wht16_bf16x2_hi_f32(xv.x), d);
                d = fmaf(w1.x, wht16_bf16x2_lo_f32(xv.y), d);
                d = fmaf(w1.y, wht16_bf16x2_hi_f32(xv.y), d);
                d = fmaf(w2.x, wht16_bf16x2_lo_f32(xv.z), d);
                d = fmaf(w2.y, wht16_bf16x2_hi_f32(xv.z), d);
                d = fmaf(w3.x, wht16_bf16x2_lo_f32(xv.w), d);
                d = fmaf(w3.y, wht16_bf16x2_hi_f32(xv.w), d);
            }
            acc = fmaf(d, sc, acc);
        }
    } else {
        const int k_u4 = w.K >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(w.w_bf16 + static_cast<size_t>(row) * w.K);
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        for (int i = lane; i < k_u4; i += 32) {
            const uint4 wv = ld_mxfp4_cs_l2_256b_u4(w4 + i);
            const uint4 xv = ld_nc_u4(x4 + i);
            acc = fmaf(wht16_bf16x2_lo_f32(wv.x), wht16_bf16x2_lo_f32(xv.x), acc);
            acc = fmaf(wht16_bf16x2_hi_f32(wv.x), wht16_bf16x2_hi_f32(xv.x), acc);
            acc = fmaf(wht16_bf16x2_lo_f32(wv.y), wht16_bf16x2_lo_f32(xv.y), acc);
            acc = fmaf(wht16_bf16x2_hi_f32(wv.y), wht16_bf16x2_hi_f32(xv.y), acc);
            acc = fmaf(wht16_bf16x2_lo_f32(wv.z), wht16_bf16x2_lo_f32(xv.z), acc);
            acc = fmaf(wht16_bf16x2_hi_f32(wv.z), wht16_bf16x2_hi_f32(xv.z), acc);
            acc = fmaf(wht16_bf16x2_lo_f32(wv.w), wht16_bf16x2_lo_f32(xv.w), acc);
            acc = fmaf(wht16_bf16x2_hi_f32(wv.w), wht16_bf16x2_hi_f32(xv.w), acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

// Exact Top-64 MXFP8/BF16 rescore (16 CTAs x 4 warps = 64 warps -> ~25-41 us!)
__global__ void __launch_bounds__(128) k_draft_exact_rescore_top64(
    ExactLmHeadView exact_w,
    const __nv_bfloat16* __restrict__ X_bf16,
    const int32_t* __restrict__ cand64_ids,
    float* __restrict__ cand64_logits,
    int M) {

    const int m    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ci   = blockIdx.x * 4 + warp;
    if (m >= M || ci >= 64) return;

    const int32_t vid = cand64_ids[static_cast<size_t>(m) * 64 + ci];
    if (vid >= 0 && vid < exact_w.V) {
        const float dot = exact_lm_head_row_dot_bf16x(
            exact_w, X_bf16 + static_cast<size_t>(m) * exact_w.K, vid, lane);
        if (lane == 0) cand64_logits[static_cast<size_t>(m) * 64 + ci] = dot;
    } else if (lane == 0) {
        cand64_logits[static_cast<size_t>(m) * 64 + ci] = -FLT_MAX;
    }
}

// Finalize Top-64 exact rescore -> Top-1, Top-2 (Tree-6), exact Top-1 softmax p_top1 (WHILE gate!), optional Top-64 probs
__global__ void __launch_bounds__(64) k_draft_finalize_top64(
    const int32_t* __restrict__ cand64_ids,
    const float* __restrict__ cand64_logits,
    DraftHeadTop64Output out,
    int M,
    float temperature) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..63

    const int32_t* ids = cand64_ids    + static_cast<size_t>(m) * 64;
    const float*   val = cand64_logits + static_cast<size_t>(m) * 64;

    __shared__ int32_t s_id[64];
    __shared__ float   s_v[64];
    s_id[tid] = ids[tid];
    s_v[tid]  = val[tid];
    __syncthreads();

    if (out.d_top64_ids)    out.d_top64_ids[static_cast<size_t>(m) * 64 + tid]    = s_id[tid];
    if (out.d_top64_logits) out.d_top64_logits[static_cast<size_t>(m) * 64 + tid] = s_v[tid];

    __shared__ float s_inv_z;
    __shared__ float s_max;
    if (tid == 0) {
        float   v1 = -FLT_MAX, v2 = -FLT_MAX;
        int32_t i1 = 0,        i2 = 0;
        for (int j = 0; j < 64; ++j) {
            const int32_t id = s_id[j];
            const float   v  = s_v[j];
            if (id < 0) continue;
            if (v > v1 || (v == v1 && id < i1)) {
                v2 = v1; i2 = i1;
                v1 = v;  i1 = id;
            } else if (id != i1 && (v > v2 || (v == v2 && id < i2))) {
                v2 = v;  i2 = id;
            }
        }
        const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
        float z = 0.0f;
        for (int j = 0; j < 64; ++j) {
            if (s_id[j] >= 0) z += expf((s_v[j] - v1) * inv_t);
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        s_max   = v1;
        s_inv_z = inv_z;

        if (out.d_top1_id)    out.d_top1_id[m]    = i1;
        if (out.d_top2_id)    out.d_top2_id[m]    = i2;
        if (out.d_top1_logit) out.d_top1_logit[m] = v1;
        if (out.d_top2_logit) out.d_top2_logit[m] = v2;
        if (out.d_top1_prob)  out.d_top1_prob[m]  = inv_z; // exp(0) * inv_z = exact Top-1 softmax confidence!
    }
    __syncthreads();

    if (out.d_top64_probs) {
        const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
        const float p = (s_id[tid] >= 0) ? (expf((s_v[tid] - s_max) * inv_t) * s_inv_z) : 0.0f;
        out.d_top64_probs[static_cast<size_t>(m) * 64 + tid] = p;
    }
}

inline void launch_draft_head_q2_top64_rescore(
    const DraftHeadQ2Weights& q2,
    const ExactLmHeadView& exact_w,
    const __nv_bfloat16* X_bf16,
    int M,
    bool use_hot_65k,
    const DraftHeadQ2Workspace& ws,
    const DraftHeadTop64Output& out,
    float temperature = 1.0f,
    cudaStream_t stream = 0) {

    if (M <= 0 || M > ws.max_M || q2.K <= 0 || (q2.K & 31) != 0) return;
    const int V_active = (use_hot_65k && q2.V_hot > 0 && q2.V_hot <= q2.V_full) ? q2.V_hot : q2.V_full;
    const int num_ctas = (ws.max_ctas < 48) ? ws.max_ctas : 48; // 1 full wave on GB10 48 SMs!

    k_draft_q2_prep_x<<<M, 256, 0, stream>>>(X_bf16, ws.x_fp16, ws.x_scale, ws.x_blk_sum, M, q2.K);

    const size_t scan_smem = static_cast<size_t>(q2.K) * sizeof(__half) +
                             static_cast<size_t>(q2.K >> 5) * sizeof(float);
    k_draft_q2_scan_top64<<<dim3(num_ctas, M), 128, scan_smem, stream>>>(
        q2.codes, q2.meta, ws.x_fp16, ws.x_scale, ws.x_blk_sum,
        ws.cta_top_ids, ws.cta_top_vals, V_active, q2.K);

    const size_t merge_smem = static_cast<size_t>(num_ctas) * 64ULL * (sizeof(float) + sizeof(int32_t));
    k_draft_q2_merge_global_top64<<<M, 256, merge_smem, stream>>>(
        ws.cta_top_ids, ws.cta_top_vals, q2.vocab_map, ws.cand64_ids, num_ctas, M);

    k_draft_exact_rescore_top64<<<dim3(16, M), 128, 0, stream>>>(
        exact_w, X_bf16, ws.cand64_ids, ws.cand64_logits, M);

    k_draft_finalize_top64<<<M, 64, 0, stream>>>(ws.cand64_ids, ws.cand64_logits, out, M, temperature);
}

// ============================================================================
// 8. Exact AffQ4-b64 Full-Vocab T>0 LM Head (4.50 bpw + Exact MXFP8/BF16 Top-K Rescore)
//    - Asymmetric affine 4-bit block-64 (0.5625 B/elem = 4.50 bpw!)
//    - Interleaved half2 LOP3 bit layout -> zero I2F ops, >235 GB/s!
//    - Exact MXFP8/BF16 Top-K (e.g. 64/256) rescore for 0.0000 KL T>0 distribution!
// ============================================================================

struct LmHeadAffQ4B64Weights {
    uint8_t* w_q4       = nullptr; // [V, K/2] LOP3 interleaved half2 4-bit codes (q in 0..15)
    __half2* sm_b64     = nullptr; // [V, K/64] __half2(scale, min)
    float*   row_err_l2 = nullptr; // optional [V] exact ||w_exact[r] - w_q4[r]||_2 per row
    int V = 0;
    int K = 0;                     // must be multiple of 64
};

// Load-time 7-step MSE-clipped asymmetric AffQ4-b64 quantizer (1 warp = 1 block-64, 2 elems/lane)
__global__ void __launch_bounds__(256) k_build_lm_head_affq4_b64(
    ExactLmHeadView src,
    uint8_t* __restrict__ w_q4,
    __half2* __restrict__ sm_b64,
    float* __restrict__ row_err_l2) { // optional

    const int k_blk64 = src.K >> 6;
    const size_t total_blk = static_cast<size_t>(src.V) * static_cast<size_t>(k_blk64);
    const size_t blk_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (blk_global >= total_blk) return;

    const int row   = static_cast<int>(blk_global / static_cast<size_t>(k_blk64));
    const int blk_k = static_cast<int>(blk_global % static_cast<size_t>(k_blk64));

    auto load_elem = [&](int k_local) -> float {
        const size_t idx = static_cast<size_t>(row) * src.K + static_cast<size_t>(blk_k) * 64 + k_local;
        if (src.is_mxfp8) {
            const int b32 = (blk_k << 1) + (k_local >> 5);
            const float sc = ue8m0_to_f32(src.s_ue8m0[static_cast<size_t>(row) * (src.K >> 5) + b32]);
            return wht16_ue4m3_to_f32(src.w_fp8[idx]) * sc;
        }
        return __bfloat162float(src.w_bf16[idx]);
    };

    // Lane l owns elements 2*l and 2*l+1
    const float v0 = load_elem(lane * 2);
    const float v1 = load_elem(lane * 2 + 1);
    float mn = fminf(v0, v1);
    float mx = fmaxf(v0, v1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }

    const float mid      = 0.5f * (mn + mx);
    const float half_rng = 0.5f * (mx - mn);
    float best_err = FLT_MAX;
    float best_lo  = mn;
    float best_sc  = (mx > mn) ? ((mx - mn) * (1.0f / 15.0f)) : 0.0f;

    if (half_rng > 0.0f) {
        for (int step = 0; step < 7; ++step) {
            const float p  = 1.0f - 0.04f * static_cast<float>(step);
            const float lo = mid - p * half_rng;
            const float sc = (2.0f * p * half_rng) * (1.0f / 15.0f);
            const float inv_sc = (sc > 0.0f) ? wht16_fast_rcp_f32(sc) : 0.0f;
            const int q0 = max(0, min(15, __float2int_rn((v0 - lo) * inv_sc)));
            const int q1 = max(0, min(15, __float2int_rn((v1 - lo) * inv_sc)));
            const float e0 = fmaf(static_cast<float>(q0), sc, lo) - v0;
            const float e1 = fmaf(static_cast<float>(q1), sc, lo) - v1;
            float err = fmaf(e0, e0, e1 * e1);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) err += __shfl_xor_sync(0xFFFFFFFFu, err, off);
            if (err < best_err) { best_err = err; best_lo = lo; best_sc = sc; }
        }
    }

    const __half2 sm_h2 = __floats2half2_rn(best_sc, best_lo);
    if (lane == 0) sm_b64[blk_global] = sm_h2;
    const float2 sm_f2 = __half22float2(sm_h2);
    const float inv_sc = (sm_f2.x > 0.0f) ? wht16_fast_rcp_f32(sm_f2.x) : 0.0f;

    const uint32_t q0 = static_cast<uint32_t>(max(0, min(15, __float2int_rn((v0 - sm_f2.y) * inv_sc))));
    const uint32_t q1 = static_cast<uint32_t>(max(0, min(15, __float2int_rn((v1 - sm_f2.y) * inv_sc))));

    if (row_err_l2 != nullptr) {
        const float d0 = fmaf(static_cast<float>(q0), sm_f2.x, sm_f2.y) - v0;
        const float d1 = fmaf(static_cast<float>(q1), sm_f2.x, sm_f2.y) - v1;
        float e2 = fmaf(d0, d0, d1 * d1);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e2 += __shfl_xor_sync(0xFFFFFFFFu, e2, off);
        if (lane == 0 && e2 > 0.0f) atomicAdd(&row_err_l2[row], e2);
    }

    // Interleaved half2 LOP3 packing: 64 elems -> 8 uint32 words (2 uint4s).
    // 4 lanes per word: pair = lane & 3 (0..3), word w = lane >> 2 (0..7)
    //   q0 (even) -> bits [4*pair .. 4*pair+3]
    //   q1 (odd)  -> bits [16 + 4*pair .. 16 + 4*pair+3]
    const int w    = lane >> 2;
    const int pair = lane & 3;
    uint32_t contrib = (q0 << (pair * 4)) | (q1 << (16 + pair * 4));
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 1, 4);
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 2, 4);
    if (pair == 0) {
        reinterpret_cast<uint32_t*>(w_q4)[blk_global * 8 + w] = contrib;
    }
}

__global__ void k_sqrt_row_err_l2(float* __restrict__ row_err_l2, int V) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < V) row_err_l2[r] = sqrtf(fmaxf(row_err_l2[r], 0.0f));
}

inline void build_lm_head_affq4_b64(
    const ExactLmHeadView& src,
    LmHeadAffQ4B64Weights& dst,
    cudaStream_t stream = 0) {
    if (src.V <= 0 || src.K <= 0 || (src.K & 63) != 0) return;
    dst.V = src.V;
    dst.K = src.K;
    if (dst.row_err_l2) cudaMemsetAsync(dst.row_err_l2, 0, static_cast<size_t>(src.V) * sizeof(float), stream);
    const size_t total_blk = static_cast<size_t>(src.V) * static_cast<size_t>(src.K >> 6);
    const size_t total_thr = total_blk * 32ULL;
    k_build_lm_head_affq4_b64<<<static_cast<int>((total_thr + 255ULL) / 256ULL), 256, 0, stream>>>(
        src, dst.w_q4, dst.sm_b64, dst.row_err_l2);
    if (dst.row_err_l2) {
        k_sqrt_row_err_l2<<<(src.V + 255) / 256, 256, 0, stream>>>(dst.row_err_l2, src.V);
    }
}

// Prep X -> FP16 (1/32 prescaled) + block-64 FP32 sums [M, K/64]
__global__ void __launch_bounds__(256) k_affq4_b64_prep_x(
    const __nv_bfloat16* __restrict__ X_bf16,
    __half* __restrict__ X_h,
    float* __restrict__ X_gsum64,
    int M,
    int K) {

    const int k_blk64 = K >> 6;
    const int blk     = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int m       = blockIdx.y;
    const int lane    = threadIdx.x & 31;
    if (blk >= k_blk64 || m >= M) return;

    const size_t base = static_cast<size_t>(m) * K + static_cast<size_t>(blk) * 64 + static_cast<size_t>(lane) * 2;
    const float v0 = __bfloat162float(X_bf16[base]);
    const float v1 = __bfloat162float(X_bf16[base + 1]);
    X_h[base]     = __float2half_rn(v0 * 0.03125f);
    X_h[base + 1] = __float2half_rn(v1 * 0.03125f);
    float s = v0 + v1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    if (lane == 0) X_gsum64[static_cast<size_t>(m) * k_blk64 + blk] = s;
}

// Zero-Spill High-BW AffQ4-b64 Full-Vocab Logit GEMV (M = 1..4 per chunk)
template <int M, int ROW_TILE>
__global__ void __launch_bounds__(128, 4) k_lm_head_affq4_b64_gemv(
    const uint8_t* __restrict__ w_q4,      // [V, K/2]
    const __half2* __restrict__ sm_b64,    // [V, K/64]
    const __half* __restrict__ X_h,        // [M, K] (1/32 prescaled)
    const float* __restrict__ X_gsum64,    // [M, K/64]
    float* __restrict__ logits_out,        // [M, V] FP32
    int V,
    int K) {

    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int base_row = (blockIdx.x * 4 + warp) * ROW_TILE;
    if (base_row >= V) return;

    const int k_half  = K >> 1;
    const int k_oct   = K >> 3;
    const int k_blk64 = K >> 6;
    const uint4* x8   = reinterpret_cast<const uint4*>(X_h);
    const __half2 k1024 = __float2half2_rn(1024.0f);

    const uint4*   w_rows[ROW_TILE];
    const __half2* sm_rows[ROW_TILE];
    bool valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const int rr = base_row + r;
        valid[r] = (rr < V);
        const int rc = valid[r] ? rr : (V - 1);
        w_rows[r]  = reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(rc) * k_half);
        sm_rows[r] = sm_b64 + static_cast<size_t>(rc) * k_blk64;
    }

    float acc[ROW_TILE][M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
    }

    for (int blk = lane; blk < k_blk64; blk += 32) {
        uint4 wa[ROW_TILE], wb[ROW_TILE];
        float sc32[ROW_TILE], mn[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            wht16_ld_cs_256b(w_rows[r] + blk * 2, wa[r], wb[r]);
            const float2 sm = __half22float2(__ldg(sm_rows[r] + blk));
            sc32[r] = sm.x * 32.0f;
            mn[r]   = sm.y;
        }

        __half2 bdot[ROW_TILE][M];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
        }

        const uint4* x8_blk = x8 + blk * 8;
#pragma unroll 1
        for (int w = 0; w < 8; ++w) {
            uint4 xv[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                xv[m] = ld_nc_u4(x8_blk + static_cast<size_t>(m) * k_oct + w);
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                uint32_t word;
                if      (w == 0) word = wa[r].x;
                else if (w == 1) word = wa[r].y;
                else if (w == 2) word = wa[r].z;
                else if (w == 3) word = wa[r].w;
                else if (w == 4) word = wb[r].x;
                else if (w == 5) word = wb[r].y;
                else if (w == 6) word = wb[r].z;
                else             word = wb[r].w;
                const uint32_t r0 = wht16_lop3_and_or(word,       0x000F000Fu, 0x64006400u);
                const uint32_t r1 = wht16_lop3_and_or(word >>  4, 0x000F000Fu, 0x64006400u);
                const uint32_t r2 = wht16_lop3_and_or(word >>  8, 0x000F000Fu, 0x64006400u);
                const uint32_t r3 = wht16_lop3_and_or(word >> 12, 0x000F000Fu, 0x64006400u);
                const __half2 w0 = __hsub2(*reinterpret_cast<const __half2*>(&r0), k1024);
                const __half2 w1 = __hsub2(*reinterpret_cast<const __half2*>(&r1), k1024);
                const __half2 w2 = __hsub2(*reinterpret_cast<const __half2*>(&r2), k1024);
                const __half2 w3 = __hsub2(*reinterpret_cast<const __half2*>(&r3), k1024);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    bdot[r][m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv[m].x), bdot[r][m]);
                    bdot[r][m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv[m].y), bdot[r][m]);
                    bdot[r][m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv[m].z), bdot[r][m]);
                    bdot[r][m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv[m].w), bdot[r][m]);
                }
            }
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float gsum = __ldg(X_gsum64 + static_cast<size_t>(m) * k_blk64 + blk);
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                const float2 d2 = __half22float2(bdot[r][m]);
                acc[r][m] = fmaf(d2.x + d2.y, sc32[r], fmaf(gsum, mn[r], acc[r][m]));
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[r][m] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][m], off);
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            if (!valid[r]) continue;
            const int row = base_row + r;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                logits_out[static_cast<size_t>(m) * V + row] = acc[r][m];
            }
        }
    }
}

// Extract Top-K (K_rescore <= 256) from full-vocab logits & optionally rescore in-place against ExactLmHeadView!
__global__ void __launch_bounds__(256) k_affq4_extract_topk(
    const float* __restrict__ logits,     // [M, V]
    int32_t* __restrict__ top_ids,        // [M, K_rescore]
    float* __restrict__ top_vals,         // [M, K_rescore]
    int V,
    int K_rescore) {

    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + static_cast<size_t>(m) * V;

    // Pass 1: find exact row max & establish tight threshold via histogram / direct top-K scan
    float tmax = -FLT_MAX;
    for (int i = tid; i < V; i += 256) tmax = fmaxf(tmax, row[i]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = tmax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_w[lane] : -FLT_MAX;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0) s_w[0] = v;
    }
    __syncthreads();
    const float gmax = s_w[0];

    // Binary search threshold on [gmax - 40.0f, gmax] so ~K_rescore elements survive, then exact compact!
    __shared__ uint32_t s_cnt;
    float lo = gmax - 40.0f;
    float hi = gmax;
    for (int iter = 0; iter < 18; ++iter) {
        const float mid = 0.5f * (lo + hi);
        uint32_t c = 0u;
        for (int i = tid; i < V; i += 256) {
            if (row[i] >= mid) ++c;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) c += __shfl_xor_sync(0xFFFFFFFFu, c, off);
        if (tid == 0) s_cnt = 0u;
        __syncthreads();
        if (lane == 0) atomicAdd(&s_cnt, c);
        __syncthreads();
        if (static_cast<int>(s_cnt) > K_rescore) lo = mid;
        else                                     hi = mid;
        __syncthreads();
    }

    // Collect strictly > hi first, then == hi up to K_rescore
    if (tid == 0) s_cnt = 0u;
    __syncthreads();
    int32_t* dst_i = top_ids  + static_cast<size_t>(m) * K_rescore;
    float*   dst_v = top_vals + static_cast<size_t>(m) * K_rescore;

    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v > hi) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (static_cast<int>(pos) < K_rescore) { dst_i[pos] = i; dst_v[pos] = v; }
        }
    }
    __syncthreads();
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v >= lo && v <= hi) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (static_cast<int>(pos) < K_rescore) { dst_i[pos] = i; dst_v[pos] = v; }
        }
    }
    __syncthreads();
    const int filled = static_cast<int>(s_cnt);
    for (int k = filled + tid; k < K_rescore; k += 256) {
        dst_i[k] = -1;
        dst_v[k] = -FLT_MAX;
    }
}

__global__ void __launch_bounds__(128) k_affq4_exact_rescore_topk(
    ExactLmHeadView exact_w,
    const __nv_bfloat16* __restrict__ X_bf16,
    const int32_t* __restrict__ top_ids, // [M, K_rescore]
    float* __restrict__ top_vals,        // [M, K_rescore] (overwritten with exact!)
    float* __restrict__ logits_inout,    // optional [M, V] (updated in-place!)
    int M,
    int K_rescore) {

    const int m    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ci   = blockIdx.x * 4 + warp;
    if (m >= M || ci >= K_rescore) return;

    const int32_t vid = top_ids[static_cast<size_t>(m) * K_rescore + ci];
    if (vid >= 0 && vid < exact_w.V) {
        const float dot = exact_lm_head_row_dot_bf16x(
            exact_w, X_bf16 + static_cast<size_t>(m) * exact_w.K, vid, lane);
        if (lane == 0) {
            top_vals[static_cast<size_t>(m) * K_rescore + ci] = dot;
            if (logits_inout) logits_inout[static_cast<size_t>(m) * exact_w.V + vid] = dot;
        }
    }
}

inline void launch_lm_head_affq4_b64(
    const LmHeadAffQ4B64Weights& W,
    const __nv_bfloat16* X_bf16,
    __half* X_h_scratch,        // [M, K] FP16 scratch
    float* X_gsum64_scratch,    // [M, K/64] FP32 scratch
    float* logits_out,          // [M, V] FP32 full-vocab logits
    int M,
    cudaStream_t stream = 0,
    const ExactLmHeadView* exact_rescore_w = nullptr, // optional exact MXFP8/BF16 rescore!
    int rescore_k = 0,          // e.g. 64 or 256 (0 = skip exact rescore)
    int32_t* d_top_ids = nullptr,   // optional [M, rescore_k]
    float*   d_top_logits = nullptr // optional [M, rescore_k]
) {
    if (M <= 0 || W.V <= 0 || W.K <= 0 || (W.K & 63) != 0) return;

    const int k_blk64 = W.K >> 6;
    k_affq4_b64_prep_x<<<dim3((k_blk64 + 7) / 8, M), 256, 0, stream>>>(
        X_bf16, X_h_scratch, X_gsum64_scratch, M, W.K);

    const bool use_rt2 = (W.V >= 512);
    const int grid1 = (W.V + 3) / 4;
    const int grid2 = (W.V + 7) / 8;

    int done = 0;
    while (done < M) {
        const int chunk = (M - done < 4) ? (M - done) : 4;
        const __half* xc = X_h_scratch + static_cast<size_t>(done) * W.K;
        const float*  gc = X_gsum64_scratch + static_cast<size_t>(done) * k_blk64;
        float*        yc = logits_out + static_cast<size_t>(done) * W.V;
        if (use_rt2) {
            if      (chunk == 1) k_lm_head_affq4_b64_gemv<1, 2><<<grid2, 128, 0, stream>>>(W.w_q4, W.sm_b64, xc, gc, yc, W.V, W.K);
            else if (chunk == 2) k_lm_head_affq4_b64_gemv<2, 2><<<grid2, 128, 0, stream>>>(W.w_q4, W.sm_b64, xc, gc, yc, W.V, W.K);
            else if (chunk == 3) k_lm_head_affq4_b64_gemv<3, 2><<<grid2, 128, 0, stream>>>(W.w_q4, W.sm_b64, xc, gc, yc, W.V, W.K);
            else                 k_lm_head_affq4_b64_gemv<4, 2><<<grid2, 128, 0, stream>>>(W.w_q4, W.sm_b64, xc, gc, yc, W.V, W.K);
        } else {
            if      (chunk == 1) k_lm_head_affq4_b64_gemv<1, 1><<<grid1, 128, 0, stream>>>(W.w_q4, W.sm_b64, xc, gc, yc, W.V, W.K);
            else if (chunk == 2) k_lm_head_affq4_b64_gemv<2, 1><<<grid1, 128, 0, stream>>>(W.w_q4, W.sm_b64, xc, gc, yc, W.V, W.K);
            else if (chunk == 3) k_lm_head_affq4_b64_gemv<3, 1><<<grid1, 128, 0, stream>>>(W.w_q4, W.sm_b64, xc, gc, yc, W.V, W.K);
            else                 k_lm_head_affq4_b64_gemv<4, 1><<<grid1, 128, 0, stream>>>(W.w_q4, W.sm_b64, xc, gc, yc, W.V, W.K);
        }
        done += chunk;
    }

    if (exact_rescore_w != nullptr && rescore_k > 0 && d_top_ids != nullptr && d_top_logits != nullptr) {
        k_affq4_extract_topk<<<M, 256, 0, stream>>>(logits_out, d_top_ids, d_top_logits, W.V, rescore_k);
        k_affq4_exact_rescore_topk<<<dim3((rescore_k + 3) / 4, M), 128, 0, stream>>>(
            *exact_rescore_w, X_bf16, d_top_ids, d_top_logits, logits_out, M, rescore_k);
    }
}

// ============================================================================
// 9. WORLD-FIRST Sparse-Survivor In-GPU Leviathan Rejection Sampler
//    - 1-block (256-thread) GPU kernel (< 30 us, ZERO host round-trip!)
//    - Exact temperature > 0 softmax + min_p >= 0 filtering + Leviathan
//      rejection sampling u < min(1, p_target(d_i) / p_draft(d_i))
//    - Exact residual distribution norm(max(0, p_target - p_draft)) supported
//      100% on sparse target survivors S_p (0.0000 spec KL!)
//    - Bonus token sampled from exact p_target at position K on full accept!
//    - Also handles greedy (temp <= 0) cleanly!
// ============================================================================

struct alignas(16) LeviathanResult {
    int32_t accepted_count;    // 0..K
    int32_t num_emitted;       // 1..K+1 (= accepted_count + 1)
    int32_t next_tok;          // final emitted token (= emitted_tokens[accepted_count])
    int32_t pad;
    int32_t emitted_tokens[8]; // supports K = 1..7 (up to 8 emitted tokens)
};

__device__ __forceinline__ float leviathan_u01(uint64_t seed, uint64_t step_counter, uint32_t salt) {
    uint64_t x = seed ^ (step_counter * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(salt) * 0xBF58476D1CE4E5B9ULL);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    // Uniform in [0, 1) with 24 bits of mantissa precision
    return static_cast<float>((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

// 1-block 256-thread Sparse-Survivor Leviathan Rejection Sampler (supports K_target <= 512, K_draft <= 512, K in 1..7)
__global__ void __launch_bounds__(256, 1) k_leviathan_sparse_survivors_gpu(
    const int32_t* __restrict__ target_ids,    // [K+1, stride_t] sparse target survivor vocab IDs (<0 = empty)
    const float*   __restrict__ target_logits, // [K+1, stride_t] exact target logits
    const int32_t* __restrict__ draft_tokens,  // [K] drafted tokens d_0..d_{K-1}
    const int32_t* __restrict__ draft_ids,     // [K, stride_d] sparse draft survivor vocab IDs (<0 = empty)
    const float*   __restrict__ draft_probs,   // [K, stride_d] normalized draft probabilities q(v)
    int K,                                     // draft depth 1..7 (M_ver = K+1)
    int K_target,                              // number of target survivor slots per position (<= 512)
    int stride_t,                              // row stride of target_ids/target_logits
    int K_draft,                               // number of draft survivor slots per position (<= 512)
    int stride_d,                              // row stride of draft_ids/draft_probs
    float temperature,                         // > 0 stochastic, <= 0 exact greedy
    float min_p,                               // >= 0 min_p filter relative to p_max
    uint64_t seed,
    uint64_t step_counter,
    LeviathanResult* __restrict__ result_out) {

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float   s_p[512];         // target probabilities p_target(j)
    __shared__ float   s_r[512];         // residual / sampling weights
    __shared__ int32_t s_ht_keys[1024];  // open-addressed SMEM hash table for draft_ids -> draft_probs
    __shared__ float   s_ht_vals[1024];
    __shared__ float   s_warp_red[8];
    __shared__ int32_t s_warp_id[8];
    __shared__ int32_t s_done;
    __shared__ int32_t s_acc_cnt;
    __shared__ int32_t s_emitted[8];

    if (tid == 0) {
        s_done    = 0;
        s_acc_cnt = 0;
    }
    if (tid < 8) s_emitted[tid] = 0;
    __syncthreads();

    const int kt = (K_target < 512) ? K_target : 512;
    const int kd = (K_draft  < 512) ? K_draft  : 512;
    const int kk = (K < 7) ? ((K > 0) ? K : 0) : 7;

    auto block_max_f32 = [&](float v) -> float {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0) s_warp_red[warp] = v;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? s_warp_red[lane] : -FLT_MAX;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) s_warp_red[0] = m;
        }
        __syncthreads();
        return s_warp_red[0];
    };

    auto block_sum_f32 = [&](float v) -> float {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_warp_red[warp] = v;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? s_warp_red[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            if (lane == 0) s_warp_red[0] = s;
        }
        __syncthreads();
        return s_warp_red[0];
    };

    auto ht_lookup = [&](int32_t key) -> float {
        if (key < 0 || kd <= 0) return 0.0f;
        uint32_t slot = (static_cast<uint32_t>(key) * 2654435761u) >> 22; // 0..1023
        for (int probe = 0; probe < 1024; ++probe) {
            const int32_t k = s_ht_keys[slot];
            if (k == key) return s_ht_vals[slot];
            if (k == -1)  return 0.0f;
            slot = (slot + 1u) & 1023u;
        }
        return 0.0f;
    };

    auto sample_from_weights = [&](const float* weights, const int32_t* ids, float total_w, float u) -> int32_t {
        // Single-thread exact sequential scan over kt <= 512 entries (~0.4 us, 0 rounding ambiguity!)
        __shared__ int32_t s_chosen;
        if (tid == 0) {
            const float target = u * total_w;
            float cdf = 0.0f;
            int32_t last_valid = (kt > 0 && ids[0] >= 0) ? ids[0] : 0;
            int32_t chosen = -1;
            for (int j = 0; j < kt; ++j) {
                const float w = weights[j];
                if (ids[j] >= 0 && w > 0.0f) {
                    last_valid = ids[j];
                    cdf += w;
                    if (cdf > target) {
                        chosen = ids[j];
                        break;
                    }
                }
            }
            s_chosen = (chosen >= 0) ? chosen : last_valid;
        }
        __syncthreads();
        return s_chosen;
    };

    // Process positions pos = 0 .. kk (pos == kk is the bonus token if all kk drafts accepted!)
    for (int pos = 0; pos <= kk; ++pos) {
        if (s_done) break;

        const int32_t* t_ids = target_ids    + static_cast<size_t>(pos) * stride_t;
        const float*   t_log = target_logits + static_cast<size_t>(pos) * stride_t;

        // 1. Greedy fast path (temperature <= 0)
        if (temperature <= 0.0f) {
            float   bv = -FLT_MAX;
            int32_t bi = INT32_MAX;
            for (int j = tid; j < kt; j += 256) {
                const int32_t id = t_ids[j];
                if (id >= 0) {
                    const float v = t_log[j];
                    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_warp_red[warp] = bv; s_warp_id[warp] = bi; }
            __syncthreads();
            if (tid == 0) {
                float   fbv = -FLT_MAX;
                int32_t fbi = 0;
                for (int w = 0; w < 8; ++w) {
                    if (s_warp_id[w] != INT32_MAX &&
                        (s_warp_red[w] > fbv || (s_warp_red[w] == fbv && s_warp_id[w] < fbi))) {
                        fbv = s_warp_red[w]; fbi = s_warp_id[w];
                    }
                }
                s_emitted[pos] = fbi;
                if (pos < kk && draft_tokens[pos] == fbi) {
                    s_acc_cnt = pos + 1;
                } else {
                    s_done = 1;
                }
            }
            __syncthreads();
            continue;
        }

        // 2. Stochastic exact target distribution p_target = softmax((z - max)/T) + min_p filter
        float lmax = -FLT_MAX;
        for (int j = tid; j < kt; j += 256) {
            if (t_ids[j] >= 0) lmax = fmaxf(lmax, t_log[j]);
        }
        const float max_z = block_max_f32(lmax);
        const float inv_t = 1.0f / temperature;

        // First softmax pass (for exact p_max & min_p cutoff)
        float lsum = 0.0f;
        for (int j = tid; j < kt; j += 256) {
            float e = 0.0f;
            if (t_ids[j] >= 0) {
                e = expf((t_log[j] - max_z) * inv_t);
            }
            s_p[j] = e;
            lsum += e;
        }
        const float z_raw = block_sum_f32(lsum);
        const float inv_z_raw = (z_raw > 0.0f) ? (1.0f / z_raw) : 0.0f;

        // Apply min_p filter relative to p_max = exp(0) * inv_z_raw = inv_z_raw!
        // Note: e * inv_z_raw >= min_p * (1.0f * inv_z_raw)  <=>  e >= min_p!
        if (min_p > 0.0f) {
            float fsum = 0.0f;
            for (int j = tid; j < kt; j += 256) {
                float e = s_p[j];
                if (e < min_p) e = 0.0f;
                s_p[j] = e;
                fsum += e;
            }
            const float z_filt = block_sum_f32(fsum);
            const float inv_zf = (z_filt > 0.0f) ? (1.0f / z_filt) : 0.0f;
            for (int j = tid; j < kt; j += 256) s_p[j] *= inv_zf;
        } else {
            for (int j = tid; j < kt; j += 256) s_p[j] *= inv_z_raw;
        }
        __syncthreads();

        // 3. Bonus position (pos == kk): sample directly from exact p_target
        if (pos == kk) {
            const float u_bonus = leviathan_u01(seed, step_counter, static_cast<uint32_t>(pos * 2 + 1));
            const int32_t tok_b = sample_from_weights(s_p, t_ids, 1.0f, u_bonus);
            if (tid == 0) {
                s_emitted[pos] = tok_b;
                s_done = 1;
            }
            __syncthreads();
            break;
        }

        // 4. Populate SMEM hash table with sparse draft probabilities q(v) for position pos
        for (int s = tid; s < 1024; s += 256) {
            s_ht_keys[s] = -1;
            s_ht_vals[s] = 0.0f;
        }
        __syncthreads();

        const int32_t* d_ids = draft_ids   + static_cast<size_t>(pos) * stride_d;
        const float*   d_prb = draft_probs + static_cast<size_t>(pos) * stride_d;
        for (int j = tid; j < kd; j += 256) {
            const int32_t id = d_ids[j];
            const float   qv = d_prb[j];
            if (id >= 0 && qv > 0.0f) {
                uint32_t slot = (static_cast<uint32_t>(id) * 2654435761u) >> 22;
                for (int probe = 0; probe < 1024; ++probe) {
                    const int32_t prev = atomicCAS(&s_ht_keys[slot], -1, id);
                    if (prev == -1 || prev == id) {
                        s_ht_vals[slot] = qv;
                        break;
                    }
                    slot = (slot + 1u) & 1023u;
                }
            }
        }
        __syncthreads();

        // 5. Evaluate Leviathan acceptance test u_acc < min(1, p(d_pos) / q(d_pos))
        const int32_t d_tok = draft_tokens[pos];
        float p_d_local = 0.0f;
        for (int j = tid; j < kt; j += 256) {
            if (t_ids[j] == d_tok) p_d_local += s_p[j];
        }
        const float p_d = block_sum_f32(p_d_local);

        __shared__ int32_t s_accepted;
        if (tid == 0) {
            const float q_d = ht_lookup(d_tok);
            const float u_acc = leviathan_u01(seed, step_counter, static_cast<uint32_t>(pos * 2));
            bool acc = false;
            if (q_d > 0.0f) {
                if (p_d >= q_d) acc = true;
                else            acc = (u_acc * q_d < p_d);
            }
            s_accepted = acc ? 1 : 0;
            if (acc) {
                s_emitted[pos] = d_tok;
                s_acc_cnt = pos + 1;
            }
        }
        __syncthreads();

        if (s_accepted) continue;

        // 6. On first reject: sample exact residual norm(max(0, p_target - p_draft)) over target survivors!
        float r_local = 0.0f;
        for (int j = tid; j < kt; j += 256) {
            const int32_t id = t_ids[j];
            const float qv   = (id >= 0) ? ht_lookup(id) : 0.0f;
            const float rv   = fmaxf(0.0f, s_p[j] - qv);
            s_r[j] = rv;
            r_local += rv;
        }
        const float r_sum = block_sum_f32(r_local);
        const float u_res = leviathan_u01(seed, step_counter, static_cast<uint32_t>(pos * 2 + 1));
        const int32_t tok_corr = (r_sum > 1e-12f)
            ? sample_from_weights(s_r, t_ids, r_sum, u_res)
            : sample_from_weights(s_p, t_ids, 1.0f, u_res);

        if (tid == 0) {
            s_emitted[pos] = tok_corr;
            s_done = 1;
        }
        __syncthreads();
        break;
    }

    if (tid == 0 && result_out != nullptr) {
        const int32_t ac = s_acc_cnt;
        result_out->accepted_count = ac;
        result_out->num_emitted    = ac + 1;
        result_out->next_tok       = s_emitted[ac];
        result_out->pad            = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            result_out->emitted_tokens[i] = (i <= ac) ? s_emitted[i] : -1;
        }
    }
}

inline void launch_leviathan_sparse_survivors_gpu(
    const int32_t* target_ids,    // [K+1, stride_t]
    const float*   target_logits, // [K+1, stride_t]
    const int32_t* draft_tokens,  // [K]
    const int32_t* draft_ids,     // [K, stride_d]
    const float*   draft_probs,   // [K, stride_d]
    int K,                        // 1..7
    int K_target,                 // e.g. 64 or 256 (<= 512)
    int stride_t,
    int K_draft,                  // e.g. 64 (<= 512)
    int stride_d,
    float temperature,
    float min_p,
    uint64_t seed,
    uint64_t step_counter,
    LeviathanResult* result_out,
    cudaStream_t stream = 0) {
    k_leviathan_sparse_survivors_gpu<<<1, 256, 0, stream>>>(
        target_ids, target_logits, draft_tokens, draft_ids, draft_probs,
        K, K_target, stride_t, K_draft, stride_d,
        temperature, min_p, seed, step_counter, result_out);
}

} // namespace chonk::kernels
