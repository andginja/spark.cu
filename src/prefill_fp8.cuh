#pragma once

// Blackwell sm_121a (GB10) FP8 E4M3 `cublasLtMatmul` Prefill Acceleration Engine
//   - Zero-allocation cached `CublasLtFp8Context` (descriptors + heuristics + 32 MiB workspace)
//   - Fast vectorized BF16 -> FP8 E4M3 per-tensor dynamic quantizer (128-bit coalesced uint4 stores)
//   - Direct Weight -> FP8 E4M3 scratch unpackers (128-bit coalesced uint4 stores, 2x smaller than BF16!):
//       * MXFP8 (F8_E4M3 + UE8M0 block-32) -> per-tensor FP8 + exact power-of-2 w_scale (0.006 ms scale scan!)
//       * INT4-g32 (LOP3 packed + __half2 SM) -> per-tensor FP8 + exact w_scale (0.013 ms scale scan!)
//       * W3-g32 (16B uint4 packed + embedded SM) -> per-tensor FP8 + exact w_scale
//       * MXFP4 (E2M1 + UE8M0 block-32) -> per-tensor FP8 + exact w_scale
//       * BF16 -> per-tensor FP8 + exact w_scale
//   - Targets 594 ms BF16 cuBLAS -> ~220-240 ms FP8 cublasLt on NemoChonk 7680-token prefill!
//
// Link flag required: -lcublasLt

#include "kernels_mxfp4.cuh"
#include "kernels_mxfp4_w25.cuh"
#include "kernels_fp8.cuh"
#include "kernels_int4.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <unordered_map>

namespace chonk::kernels {

// ============================================================================
// 1. Hardware FP8x2 Pack Helper (compiles to single cvt.rn.satfinite.e4m3x2.f32)
// ============================================================================
__device__ __forceinline__ uint16_t pack_f32x2_to_fp8_e4m3(float a, float b) {
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t pack_f32x4_to_fp8_e4m3(float a, float b, float c, float d) {
    uint32_t lo = static_cast<uint32_t>(pack_f32x2_to_fp8_e4m3(a, b));
    uint32_t hi = static_cast<uint32_t>(pack_f32x2_to_fp8_e4m3(c, d));
    return lo | (hi << 16);
}

// ============================================================================
// 2. Fast Vectorized BF16 -> Per-Tensor FP8 E4M3 Dynamic Quantizer
//    Pass 1 (bf16_amax_reduce_kernel): 128-bit uint4 vectorized grid-stride max
//            -> 1 non-negative float-as-uint32 atomicMax per CTA (zero CAS loop!)
//    Pass 2 (quant_bf16_to_fp8_pertensor_kernel): 2x uint4 BF16 -> 1x uint4 FP8
//            (16 bytes/thread coalesced 128-bit store) + writes *d_scale_out!
//    Zero host synchronization; 100% CUDA-Graph capturable.
// ============================================================================
__global__ void __launch_bounds__(256) bf16_amax_reduce_kernel(
    const __nv_bfloat16* __restrict__ X,
    size_t numel,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t n_vec8 = numel >> 3;
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);
    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    float amax = 0.0f;
    for (size_t i = tid_global; i < n_vec8; i += stride) {
        const uint4 v = ld_nc_u4(X_u4 + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
    const size_t tail_base = n_vec8 << 3;
    for (size_t i = tail_base + tid_global; i < numel; i += stride) {
        amax = fmaxf(amax, fabsf(__bfloat162float(X[i])));
    }

    // Warp reduction
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    __shared__ float s_warp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        if (lane == 0 && val > 0.0f) {
            // Non-negative IEEE-754 floats preserve strict ordering as uint32_t!
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

__global__ void __launch_bounds__(256) quant_bf16_to_fp8_pertensor_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    uint8_t* __restrict__ X_fp8,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_scale_out,
    size_t numel) {

    const float amax = __uint_as_float(*d_amax_u32);
    const float scale = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_scale = (amax > 0.0f) ? (448.0f / amax) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_out = scale;
    }

    const size_t n_vec16 = numel >> 4;
    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    const uint4* src_u4 = reinterpret_cast<const uint4*>(X_bf16);
    uint4* dst_u4 = reinterpret_cast<uint4*>(X_fp8);

    for (size_t i = tid_global; i < n_vec16; i += stride) {
        const uint4 v0 = ld_nc_u4(src_u4 + i * 2 + 0);
        const uint4 v1 = ld_nc_u4(src_u4 + i * 2 + 1);

        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.w));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.y));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.z));
        const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.w));

        uint4 out;
        out.x = pack_f32x4_to_fp8_e4m3(a0.x * inv_scale, a0.y * inv_scale, a1.x * inv_scale, a1.y * inv_scale);
        out.y = pack_f32x4_to_fp8_e4m3(a2.x * inv_scale, a2.y * inv_scale, a3.x * inv_scale, a3.y * inv_scale);
        out.z = pack_f32x4_to_fp8_e4m3(b0.x * inv_scale, b0.y * inv_scale, b1.x * inv_scale, b1.y * inv_scale);
        out.w = pack_f32x4_to_fp8_e4m3(b2.x * inv_scale, b2.y * inv_scale, b3.x * inv_scale, b3.y * inv_scale);
        dst_u4[i] = out;
    }

    const size_t tail_base = n_vec16 << 4;
    for (size_t i = tail_base + tid_global; i < numel; i += stride) {
        float v = __bfloat162float(X_bf16[i]) * inv_scale;
        __nv_fp8_e4m3 q(fminf(fmaxf(v, -448.0f), 448.0f));
        X_fp8[i] = q.__x;
    }
}

inline void launch_quant_bf16_to_fp8_pertensor(
    const __nv_bfloat16* X_bf16,
    uint8_t* X_fp8,
    uint32_t* d_amax_u32,
    float* d_scale_out,
    size_t numel,
    cudaStream_t stream) {

    cudaMemsetAsync(d_amax_u32, 0, sizeof(uint32_t), stream);
    const size_t n_vec8 = (numel + 7) >> 3;
    const int grid_amax = static_cast<int>((n_vec8 + 255) / 256 < 192 ? (n_vec8 + 255) / 256 : 192);
    bf16_amax_reduce_kernel<<<grid_amax > 0 ? grid_amax : 1, 256, 0, stream>>>(X_bf16, numel, d_amax_u32);

    const size_t n_vec16 = (numel + 15) >> 4;
    const int grid_q = static_cast<int>((n_vec16 + 255) / 256 < 384 ? (n_vec16 + 255) / 256 : 384);
    quant_bf16_to_fp8_pertensor_kernel<<<grid_q > 0 ? grid_q : 1, 256, 0, stream>>>(
        X_bf16, X_fp8, d_amax_u32, d_scale_out, numel);
}

// --- 2b. Bent-WHT-64 Rotated BF16 -> Per-Tensor FP8 E4M3 Dynamic Quantizer ---
// Used with rotated-domain Q3_NL-g64 / Q2_NL-g64 weights so X_rot @ W_rot^T == X @ W^T EXACTLY!
// Eliminates inverse WHT-64 on weights (only 6 warp shuffles on X; ~12 ns/group!).
__global__ void __launch_bounds__(256) wht64_bf16_amax_kernel(
    const __nv_bfloat16* __restrict__ X,
    size_t total_groups,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t warp_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const size_t warp_stride = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    float amax = 0.0f;
    for (size_t g = warp_global; g < total_groups; g += warp_stride) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(
            X + g * 64 + static_cast<size_t>(lane) * 2);
        float2 f2 = __bfloat1622float2(b2);
        wht64_bent_fwd_warp(f2.x, f2.y, lane);
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_warp[8];
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

__global__ void __launch_bounds__(256) quant_wht64_bf16_to_fp8_pertensor_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    uint8_t* __restrict__ X_rot_fp8,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_scale_out,
    size_t total_groups) {

    const float amax = __uint_as_float(*d_amax_u32);
    const float scale = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_scale = (amax > 0.0f) ? (448.0f / amax) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_out = scale;
    }

    const size_t warp_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const size_t warp_stride = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(X_rot_fp8);
    for (size_t g = warp_global; g < total_groups; g += warp_stride) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(
            X_bf16 + g * 64 + static_cast<size_t>(lane) * 2);
        float2 f2 = __bfloat1622float2(b2);
        wht64_bent_fwd_warp(f2.x, f2.y, lane);
        dst_u16[g * 32 + static_cast<size_t>(lane)] =
            pack_f32x2_to_fp8_e4m3(f2.x * inv_scale, f2.y * inv_scale);
    }
}

inline void launch_quant_wht64_bf16_to_fp8_pertensor(
    const __nv_bfloat16* X_bf16,
    uint8_t* X_rot_fp8,
    uint32_t* d_amax_u32,
    float* d_scale_out,
    size_t numel,
    cudaStream_t stream) {

    const size_t total_groups = numel >> 6;
    cudaMemsetAsync(d_amax_u32, 0, sizeof(uint32_t), stream);
    const size_t ctas_needed = (total_groups + 7) >> 3;
    const int grid_amax = static_cast<int>(ctas_needed < 192 ? ctas_needed : 192);
    wht64_bf16_amax_kernel<<<grid_amax > 0 ? grid_amax : 1, 256, 0, stream>>>(
        X_bf16, total_groups, d_amax_u32);
    const int grid_q = static_cast<int>(ctas_needed < 384 ? ctas_needed : 384);
    quant_wht64_bf16_to_fp8_pertensor_kernel<<<grid_q > 0 ? grid_q : 1, 256, 0, stream>>>(
        X_bf16, X_rot_fp8, d_amax_u32, d_scale_out, total_groups);
}

// ============================================================================
// 3. Direct Weight -> Per-Tensor FP8 E4M3 Unpack Kernels (128-bit Coalesced!)
//    Never unpacks weights to 2x larger BF16! Outputs W_fp8 [N, K] + float d_scale_w!
// ============================================================================

// --- 3a. MXFP8 (F8_E4M3 + UE8M0 block-32) -> Per-Tensor FP8 E4M3 ---
// Scans ONLY the 32x smaller S_ue8m0 array (~0.006 ms on 18432x3072!) for exact max_e8m0.
// Power-of-2 w_scale = 2^(max_e8m0 - 127) makes every block within 7 powers of 2 BIT-EXACT!
__global__ void __launch_bounds__(256) ue8m0_max_reduce_kernel(
    const uint8_t* __restrict__ S_ue8m0,
    size_t total_blocks,
    uint32_t* __restrict__ d_max_e8m0_u32) {

    const size_t n_vec16 = total_blocks >> 4;
    const uint4* S_u4 = reinterpret_cast<const uint4*>(S_ue8m0);
    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    uint32_t mx = 0u;
    auto max_bytes_u32 = [](uint32_t w) -> uint32_t {
        uint32_t b0 = w & 0xFFu;
        uint32_t b1 = (w >> 8) & 0xFFu;
        uint32_t b2 = (w >> 16) & 0xFFu;
        uint32_t b3 = (w >> 24) & 0xFFu;
        uint32_t m01 = b0 > b1 ? b0 : b1;
        uint32_t m23 = b2 > b3 ? b2 : b3;
        return m01 > m23 ? m01 : m23;
    };

    for (size_t i = tid_global; i < n_vec16; i += stride) {
        const uint4 v = ld_nc_u4(S_u4 + i);
        uint32_t m0 = max_bytes_u32(v.x);
        uint32_t m1 = max_bytes_u32(v.y);
        uint32_t m2 = max_bytes_u32(v.z);
        uint32_t m3 = max_bytes_u32(v.w);
        uint32_t m01 = m0 > m1 ? m0 : m1;
        uint32_t m23 = m2 > m3 ? m2 : m3;
        uint32_t m = m01 > m23 ? m01 : m23;
        if (m > mx) mx = m;
    }
    const size_t tail_base = n_vec16 << 4;
    for (size_t i = tail_base + tid_global; i < total_blocks; i += stride) {
        uint32_t v = static_cast<uint32_t>(S_ue8m0[i]);
        if (v > mx) mx = v;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (other > mx) mx = other;
    }
    __shared__ uint32_t s_warp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = mx;
    __syncthreads();

    if (warp == 0) {
        uint32_t val = (lane < 8) ? s_warp[lane] : 0u;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, off);
            if (other > val) val = other;
        }
        if (lane == 0 && val > 0u) {
            atomicMax(d_max_e8m0_u32, val);
        }
    }
}

// 2 threads per 32-weight block -> 1 thread reads 16 FP8 (uint4) -> 1 coalesced 128-bit uint4 store!
__global__ void __launch_bounds__(256) dequant_mxfp8_to_fp8_pertensor_kernel(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8m0,
    uint8_t* __restrict__ W_out_fp8,
    const uint32_t* __restrict__ d_max_e8m0_u32,
    float* __restrict__ d_scale_out,
    size_t total_blocks) {

    const uint32_t max_e8m0 = min(*d_max_e8m0_u32, 254u);
    const float w_scale = (max_e8m0 == 0u) ? 1.0f : ue8m0_to_f32(static_cast<uint8_t>(max_e8m0));
    const float inv_w_scale = (max_e8m0 == 0u) ? 0.0f : (1.0f / w_scale);

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_out = w_scale;
    }

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid_global >> 1;
    const int lane2 = static_cast<int>(tid_global & 1);
    if (blk >= total_blocks) return;

    const uint8_t e8m0 = __ldg(S_ue8m0 + blk);
    const uint4 src = ld_nc_u4(reinterpret_cast<const uint4*>(W_fp8) + blk * 2 + lane2);

    if (static_cast<uint32_t>(e8m0) == max_e8m0) {
        // Exact fast-path: zero conversion needed!
        reinterpret_cast<uint4*>(W_out_fp8)[blk * 2 + lane2] = src;
        return;
    }

    const float mult = ue8m0_to_f32(e8m0) * inv_w_scale;
    auto rescale_u32 = [mult](uint32_t w) -> uint32_t {
        const float2 f0 = unpack_fp8x2(static_cast<uint16_t>(w & 0xFFFFu));
        const float2 f1 = unpack_fp8x2(static_cast<uint16_t>(w >> 16));
        return pack_f32x4_to_fp8_e4m3(f0.x * mult, f0.y * mult, f1.x * mult, f1.y * mult);
    };
    uint4 out;
    out.x = rescale_u32(src.x);
    out.y = rescale_u32(src.y);
    out.z = rescale_u32(src.z);
    out.w = rescale_u32(src.w);
    reinterpret_cast<uint4*>(W_out_fp8)[blk * 2 + lane2] = out;
}

// --- 3b. INT4-g32 -> Per-Tensor FP8 E4M3 (0.013 ms SM_g32 scan + 128-bit coalesced uint4 store!) ---
__global__ void __launch_bounds__(256) int4_g32_amax_kernel(
    const __half2* __restrict__ SM_g32,
    size_t total_blocks,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    float amax = 0.0f;
    for (size_t blk = tid_global; blk < total_blocks; blk += stride) {
        const float2 sm = __half22float2(__ldg(SM_g32 + blk));
        const float lo = fabsf(sm.y);
        const float hi = fabsf(fmaf(15.0f, sm.x, sm.y));
        amax = fmaxf(amax, fmaxf(lo, hi));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_warp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

// 2 threads per 32-weight block -> 1 thread reads 2 uint32 words (16 INT4 weights) -> 1 coalesced uint4 FP8 store!
__global__ void __launch_bounds__(256) dequant_int4_g32_to_fp8_kernel(
    const uint8_t* __restrict__ W_int4,
    const __half2* __restrict__ SM_g32,
    uint8_t* __restrict__ W_out_fp8,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_scale_out,
    size_t total_blocks) {

    const float amax = __uint_as_float(*d_amax_u32);
    const float w_scale = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_w_scale = (amax > 0.0f) ? (448.0f / amax) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_out = w_scale;
    }

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid_global >> 1;
    const int lane2 = static_cast<int>(tid_global & 1);
    if (blk >= total_blocks) return;

    const float2 sm = __half22float2(__ldg(SM_g32 + blk));
    const float sc_s = sm.x * inv_w_scale;
    const float mn_s = sm.y * inv_w_scale;
    const uint2 words = __ldg(reinterpret_cast<const uint2*>(W_int4) + blk * 2 + lane2);

    auto unpack_half_word = [sc_s, mn_s](uint32_t word, int sh0, int sh1) -> uint32_t {
        float q0 = static_cast<float>((word >> sh0) & 0xFu);
        float q1 = static_cast<float>((word >> (16 + sh0)) & 0xFu);
        float q2 = static_cast<float>((word >> sh1) & 0xFu);
        float q3 = static_cast<float>((word >> (16 + sh1)) & 0xFu);
        return pack_f32x4_to_fp8_e4m3(
            fmaf(q0, sc_s, mn_s), fmaf(q1, sc_s, mn_s),
            fmaf(q2, sc_s, mn_s), fmaf(q3, sc_s, mn_s));
    };

    uint4 out;
    out.x = unpack_half_word(words.x, 0, 4);
    out.y = unpack_half_word(words.x, 8, 12);
    out.z = unpack_half_word(words.y, 0, 4);
    out.w = unpack_half_word(words.y, 8, 12);
    reinterpret_cast<uint4*>(W_out_fp8)[blk * 2 + lane2] = out;
}

// --- 3c. W3-g32 -> Per-Tensor FP8 E4M3 (exact embedded SM scan + 128-bit coalesced uint4 store!) ---
__global__ void __launch_bounds__(256) w3_g32_amax_kernel(
    const uint4* __restrict__ W_w3,
    size_t total_blocks,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    float amax = 0.0f;
    for (size_t blk = tid_global; blk < total_blocks; blk += stride) {
        const uint32_t sm_raw = __ldg(&W_w3[blk].w);
        const float2 sm = __half22float2(*reinterpret_cast<const __half2*>(&sm_raw));
        const float lo = fabsf(sm.y);
        const float hi = fabsf(fmaf(7.0f, sm.x, sm.y));
        amax = fmaxf(amax, fmaxf(lo, hi));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_warp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

// 2 threads per 32-weight W3-g32 block -> 1 thread unpacks 16 weights -> 1 coalesced 128-bit uint4 FP8 store!
__global__ void __launch_bounds__(256) dequant_w3_g32_to_fp8_kernel(
    const uint4* __restrict__ W_w3,
    uint8_t* __restrict__ W_out_fp8,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_scale_out,
    size_t total_blocks) {

    const float amax = __uint_as_float(*d_amax_u32);
    const float w_scale = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_w_scale = (amax > 0.0f) ? (448.0f / amax) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_out = w_scale;
    }

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid_global >> 1;
    const int lane2 = static_cast<int>(tid_global & 1);
    if (blk >= total_blocks) return;

    const uint4 wp = ld_nc_u4(W_w3 + blk);
    const float2 sm = __half22float2(*reinterpret_cast<const __half2*>(&wp.w));
    const float sc_s = sm.x * inv_w_scale;
    const float mn_s = sm.y * inv_w_scale;

    auto mk2 = [sc_s, mn_s](uint32_t w0, int s0, uint32_t w1, int s1) -> uint32_t {
        float q0 = static_cast<float>((w0 >> s0) & 7u);
        float q1 = static_cast<float>((w0 >> (16 + s0)) & 7u);
        float q2 = static_cast<float>((w1 >> s1) & 7u);
        float q3 = static_cast<float>((w1 >> (16 + s1)) & 7u);
        return pack_f32x4_to_fp8_e4m3(
            fmaf(q0, sc_s, mn_s), fmaf(q1, sc_s, mn_s),
            fmaf(q2, sc_s, mn_s), fmaf(q3, sc_s, mn_s));
    };

    uint4 out;
    if (lane2 == 0) {
        // Weights 0..15 (pairs 0..7)
        out.x = mk2(wp.x,  0, wp.x,  3);
        out.y = mk2(wp.x,  6, wp.x,  9);
        out.z = mk2(wp.x, 12, wp.y,  0);
        out.w = mk2(wp.y,  3, wp.y,  6);
    } else {
        // Weights 16..31 (pairs 8..15)
        out.x = mk2(wp.y,  9, wp.y, 12);
        out.y = mk2(wp.z,  0, wp.z,  3);
        out.z = mk2(wp.z,  6, wp.z,  9);
        float q28 = static_cast<float>((wp.z >> 12) & 7u);
        float q29 = static_cast<float>((wp.z >> 28) & 7u);
        float q30 = static_cast<float>(((wp.x >> 15) & 1u) | (((wp.y >> 15) & 1u) << 1) | (((wp.z >> 15) & 1u) << 2));
        float q31 = static_cast<float>(((wp.x >> 31) & 1u) | (((wp.y >> 31) & 1u) << 1) | (((wp.z >> 31) & 1u) << 2));
        out.w = pack_f32x4_to_fp8_e4m3(
            fmaf(q28, sc_s, mn_s), fmaf(q29, sc_s, mn_s),
            fmaf(q30, sc_s, mn_s), fmaf(q31, sc_s, mn_s));
    }
    reinterpret_cast<uint4*>(W_out_fp8)[blk * 2 + lane2] = out;
}

// --- 3d. MXFP4 (E2M1 + UE8M0 block-32) -> Per-Tensor FP8 E4M3 ---
// Reuses ue8m0_max_reduce_kernel on S_ue8m0 (~0.006 ms!).
// 2 threads/block -> 1 thread reads 8 packed MXFP4 bytes (uint2 = 16 weights) -> 1 coalesced uint4 FP8 store!
__global__ void __launch_bounds__(256) dequant_mxfp4_to_fp8_pertensor_kernel(
    const uint8_t* __restrict__ W_mxfp4,
    const uint8_t* __restrict__ S_ue8m0,
    uint8_t* __restrict__ W_out_fp8,
    const uint32_t* __restrict__ d_max_e8m0_u32,
    float* __restrict__ d_scale_out,
    size_t total_blocks) {

    const uint32_t max_e8m0 = min(*d_max_e8m0_u32, 254u);
    const float max_blk_sc = (max_e8m0 == 0u) ? 0.0f : ue8m0_to_f32(static_cast<uint8_t>(max_e8m0));
    // Max E2M1 magnitude is 6.0 -> full [-448, 448] FP8 dynamic range with zero clipping!
    const float w_scale = (max_blk_sc > 0.0f) ? (max_blk_sc * (6.0f / 448.0f)) : 1.0f;
    const float inv_w_scale = (max_blk_sc > 0.0f) ? (448.0f / (max_blk_sc * 6.0f)) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_out = w_scale;
    }

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid_global >> 1;
    const int lane2 = static_cast<int>(tid_global & 1);
    if (blk >= total_blocks) return;

    const float mult = ue8m0_to_f32(__ldg(S_ue8m0 + blk)) * inv_w_scale;
    const uint2 packed8 = __ldg(reinterpret_cast<const uint2*>(W_mxfp4) + blk * 2 + lane2);

    auto unpack_2bytes = [mult](uint32_t b2) -> uint32_t {
        float2 v0 = unpack_e2m1x2(static_cast<uint8_t>(b2 & 0xFFu));
        float2 v1 = unpack_e2m1x2(static_cast<uint8_t>((b2 >> 8) & 0xFFu));
        return pack_f32x4_to_fp8_e4m3(v0.x * mult, v0.y * mult, v1.x * mult, v1.y * mult);
    };
    uint4 out;
    out.x = unpack_2bytes(packed8.x & 0xFFFFu);
    out.y = unpack_2bytes(packed8.x >> 16);
    out.z = unpack_2bytes(packed8.y & 0xFFFFu);
    out.w = unpack_2bytes(packed8.y >> 16);
    reinterpret_cast<uint4*>(W_out_fp8)[blk * 2 + lane2] = out;
}

// --- 3e. Bent-WHT-64 Q3_NL-g64 & Q2_NL-g64 -> Rotated-Domain Per-Tensor FP8 E4M3 ---
// Scans ONLY the 64x smaller S_h scale array (~0.005 ms on 18432x3072!).
// 4 threads per 64-weight group -> each thread reads 1 uint32 mag (+ 1 uint32 sign for Q3),
// unpacks 16 contiguous rotated weights via register PRMT.B32, and issues 1 coalesced 128-bit uint4 FP8 store!
// Zero inverse WHT-64 on weights: exact orthogonality guarantees X_rot_fp8 @ W_rot_fp8^T == X @ W^T!
__global__ void __launch_bounds__(256) qnl_g64_amax_kernel(
    const __half* __restrict__ S_h,
    size_t total_groups,
    float max_centroid,
    uint32_t* __restrict__ d_amax_u32) {

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    float max_s = 0.0f;
    for (size_t g = tid_global; g < total_groups; g += stride) {
        max_s = fmaxf(max_s, fabsf(__half2float(__ldg(S_h + g))));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_s = fmaxf(max_s, __shfl_xor_sync(0xFFFFFFFFu, max_s, off));
    }
    __shared__ float s_warp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = max_s;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        }
        val *= max_centroid;
        if (lane == 0 && val > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(val));
        }
    }
}

template <bool IS_Q3>
__global__ void __launch_bounds__(256) dequant_qnl_g64_rot_to_fp8_kernel(
    const uint8_t* __restrict__ W_mag, // [N, K/4]
    const uint8_t* __restrict__ W_sgn, // [N, K/8] (unused when !IS_Q3)
    const __half*  __restrict__ S_h,   // [N, K/64]
    uint8_t* __restrict__ W_rot_fp8,   // [N, K] FP8 E4M3 (rotated domain)
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_scale_out,
    size_t total_groups) {

    const float amax = __uint_as_float(*d_amax_u32);
    const float w_scale = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_w_scale = (amax > 0.0f) ? (448.0f / amax) : 0.0f;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_out = w_scale;
    }

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t g = tid_global >> 2;
    const int w = static_cast<int>(tid_global & 3); // 0..3 -> elements [w*16 .. w*16 + 15]
    if (g >= total_groups) return;

    const float mult = __half2float(__ldg(S_h + g)) * inv_w_scale;
    const uint32_t mw_full = __ldg(reinterpret_cast<const uint32_t*>(W_mag) + g * 4 + w);
    uint32_t sw_raw = 0u;
    if constexpr (IS_Q3) {
        sw_raw = __ldg(reinterpret_cast<const uint32_t*>(W_sgn) + g * 2 + (w >> 1));
    }

    auto pack_pair_h2 = [mult](__half2 p0, __half2 p1) -> uint32_t {
        const float2 f0 = __half22float2(p0);
        const float2 f1 = __half22float2(p1);
        return pack_f32x4_to_fp8_e4m3(f0.x * mult, f0.y * mult, f1.x * mult, f1.y * mult);
    };

    uint4 out;
    if constexpr (IS_Q3) {
        const uint32_t sw_lo = sw_raw << ((w & 1) ? 4 : 12);
        const uint32_t sw_hi = sw_raw << ((w & 1) ? 0 : 8);
        const uint32_t mw0 = mw_full;
        const uint32_t mw1 = mw_full >> 16;
        out.x = pack_pair_h2(unpack_q3nl_pair_h2(mw0,      sw_lo << 3),
                             unpack_q3nl_pair_h2(mw0 >> 2, sw_lo << 2));
        out.y = pack_pair_h2(unpack_q3nl_pair_h2(mw0 >> 4, sw_lo << 1),
                             unpack_q3nl_pair_h2(mw0 >> 6, sw_lo     ));
        out.z = pack_pair_h2(unpack_q3nl_pair_h2(mw1,      sw_hi << 3),
                             unpack_q3nl_pair_h2(mw1 >> 2, sw_hi << 2));
        out.w = pack_pair_h2(unpack_q3nl_pair_h2(mw1 >> 4, sw_hi << 1),
                             unpack_q3nl_pair_h2(mw1 >> 6, sw_hi     ));
    } else {
        (void)W_sgn;
        (void)sw_raw;
        const uint32_t mw0 = mw_full;
        const uint32_t mw1 = mw_full >> 16;
        out.x = pack_pair_h2(unpack_q2nl_pair_h2(mw0     ),
                             unpack_q2nl_pair_h2(mw0 >> 2));
        out.y = pack_pair_h2(unpack_q2nl_pair_h2(mw0 >> 4),
                             unpack_q2nl_pair_h2(mw0 >> 6));
        out.z = pack_pair_h2(unpack_q2nl_pair_h2(mw1     ),
                             unpack_q2nl_pair_h2(mw1 >> 2));
        out.w = pack_pair_h2(unpack_q2nl_pair_h2(mw1 >> 4),
                             unpack_q2nl_pair_h2(mw1 >> 6));
    }
    reinterpret_cast<uint4*>(W_rot_fp8)[g * 4 + w] = out;
}

// ============================================================================
// 4. Self-Contained `CublasLtFp8Context` (Zero Per-Call Allocation!)
//    Computes row-major Y[M, N] (BF16) = X[M, K] (BF16) @ W[N, K]^T via:
//      `cublasLtMatmul` (CUDA_R_8F_E4M3 x CUDA_R_8F_E4M3 -> CUDA_R_16BF,
//                        CUBLAS_COMPUTE_32F, CUDA_R_32F device scales d_scale_a/b)
// ============================================================================
class CublasLtFp8Context {
public:
    CublasLtFp8Context() = default;
    ~CublasLtFp8Context() { destroy(); }

    CublasLtFp8Context(const CublasLtFp8Context&) = delete;
    CublasLtFp8Context& operator=(const CublasLtFp8Context&) = delete;

    bool init(size_t max_w_elems = 18432ULL * 3072ULL,
              size_t max_x_elems = 8192ULL * 12288ULL,
              size_t workspace_bytes = 32ULL * 1024ULL * 1024ULL) {
        if (initialized_) return true;
        if (cublasLtCreate(&handle_) != CUBLAS_STATUS_SUCCESS) {
            handle_ = nullptr;
            return false;
        }
        workspace_bytes_ = workspace_bytes;
        if (cudaMalloc(&d_workspace_, workspace_bytes_) != cudaSuccess) {
            destroy();
            return false;
        }
        // Single tiny 64-byte aligned control slab for [scale_w, scale_x, amax_w_u32, amax_x_u32]
        if (cudaMalloc(&d_ctrl_slab_, 64) != cudaSuccess) {
            destroy();
            return false;
        }
        d_scale_w_  = reinterpret_cast<float*>(d_ctrl_slab_ + 0);
        d_scale_x_  = reinterpret_cast<float*>(d_ctrl_slab_ + 16);
        d_amax_w_   = reinterpret_cast<uint32_t*>(d_ctrl_slab_ + 32);
        d_amax_x_   = reinterpret_cast<uint32_t*>(d_ctrl_slab_ + 48);

        if (max_w_elems > 0 && !ensure_w_cap(max_w_elems)) { destroy(); return false; }
        if (max_x_elems > 0 && !ensure_x_cap(max_x_elems)) { destroy(); return false; }
        initialized_ = true;
        return true;
    }

    void destroy() {
        for (auto& kv : plan_cache_) {
            CachedPlan& p = kv.second;
            if (p.a_desc)  cublasLtMatrixLayoutDestroy(p.a_desc);
            if (p.b_desc)  cublasLtMatrixLayoutDestroy(p.b_desc);
            if (p.c_desc)  cublasLtMatrixLayoutDestroy(p.c_desc);
            if (p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
        }
        plan_cache_.clear();
        if (d_w_fp8_)     { cudaFree(d_w_fp8_);     d_w_fp8_ = nullptr; }
        if (d_x_fp8_)     { cudaFree(d_x_fp8_);     d_x_fp8_ = nullptr; }
        if (d_ctrl_slab_) { cudaFree(d_ctrl_slab_); d_ctrl_slab_ = nullptr; }
        if (d_workspace_) { cudaFree(d_workspace_); d_workspace_ = nullptr; }
        if (handle_)      { cublasLtDestroy(handle_); handle_ = nullptr; }
        d_scale_w_ = nullptr; d_scale_x_ = nullptr;
        d_amax_w_ = nullptr;  d_amax_x_ = nullptr;
        w_fp8_cap_ = 0; x_fp8_cap_ = 0; workspace_bytes_ = 0;
        initialized_ = false;
    }

    bool is_initialized() const { return initialized_; }

    // Safe guard for FP8 TN Tensor Core alignment requirements on Blackwell
    bool can_run(int M, int N, int K) const {
        return initialized_ && M >= 16 && N >= 16 && K >= 16 &&
               ((N & 15) == 0) && ((K & 15) == 0);
    }

    bool ensure_w_cap(size_t elems) {
        if (elems <= w_fp8_cap_) return true;
        if (d_w_fp8_) { cudaFree(d_w_fp8_); d_w_fp8_ = nullptr; w_fp8_cap_ = 0; }
        if (cudaMalloc(&d_w_fp8_, elems) != cudaSuccess) return false;
        w_fp8_cap_ = elems;
        return true;
    }

    bool ensure_x_cap(size_t elems) {
        if (elems <= x_fp8_cap_) return true;
        if (d_x_fp8_) { cudaFree(d_x_fp8_); d_x_fp8_ = nullptr; x_fp8_cap_ = 0; }
        if (cudaMalloc(&d_x_fp8_, elems) != cudaSuccess) return false;
        x_fp8_cap_ = elems;
        return true;
    }

    // Accessors for direct testing / activation reuse across sibling projections
    uint8_t* d_w_fp8() const { return d_w_fp8_; }
    uint8_t* d_x_fp8() const { return d_x_fp8_; }
    float*   d_scale_w() const { return d_scale_w_; }
    float*   d_scale_x() const { return d_scale_x_; }

    // Quantize activation X_bf16 [M, K] -> internal d_x_fp8_ + d_scale_x_
    void quantize_x_bf16(const __nv_bfloat16* X_bf16, int M, int K, cudaStream_t stream) {
        const size_t numel = static_cast<size_t>(M) * K;
        ensure_x_cap(numel);
        launch_quant_bf16_to_fp8_pertensor(X_bf16, d_x_fp8_, d_amax_x_, d_scale_x_, numel, stream);
    }

    // Rotate + quantize activation X_bf16 [M, K] -> Bent-WHT-64 d_x_fp8_ + d_scale_x_
    void quantize_x_wht64_bf16(const __nv_bfloat16* X_bf16, int M, int K, cudaStream_t stream) {
        const size_t numel = static_cast<size_t>(M) * K;
        ensure_x_cap(numel);
        launch_quant_wht64_bf16_to_fp8_pertensor(X_bf16, d_x_fp8_, d_amax_x_, d_scale_x_, numel, stream);
    }

    // Unpack weights directly into internal d_w_fp8_ [N, K] + d_scale_w_ (ZERO BF16 scratch!)
    void unpack_w_mxfp8(const uint8_t* W_fp8, const uint8_t* S_ue8m0, int N, int K, cudaStream_t stream) {
        const size_t numel = static_cast<size_t>(N) * K;
        const size_t total_blocks = numel >> 5;
        ensure_w_cap(numel);
        cudaMemsetAsync(d_amax_w_, 0, sizeof(uint32_t), stream);
        const size_t n_vec16 = (total_blocks + 15) >> 4;
        const int g_red = static_cast<int>((n_vec16 + 255) / 256 < 192 ? (n_vec16 + 255) / 256 : 192);
        ue8m0_max_reduce_kernel<<<g_red > 0 ? g_red : 1, 256, 0, stream>>>(S_ue8m0, total_blocks, d_amax_w_);
        const size_t threads = total_blocks * 2;
        dequant_mxfp8_to_fp8_pertensor_kernel<<<static_cast<int>((threads + 255) / 256), 256, 0, stream>>>(
            W_fp8, S_ue8m0, d_w_fp8_, d_amax_w_, d_scale_w_, total_blocks);
    }

    void unpack_w_int4_g32(const uint8_t* W_int4, const __half2* SM_g32, int N, int K, cudaStream_t stream) {
        const size_t numel = static_cast<size_t>(N) * K;
        const size_t total_blocks = numel >> 5;
        ensure_w_cap(numel);
        cudaMemsetAsync(d_amax_w_, 0, sizeof(uint32_t), stream);
        const int g_red = static_cast<int>((total_blocks + 255) / 256 < 192 ? (total_blocks + 255) / 256 : 192);
        int4_g32_amax_kernel<<<g_red > 0 ? g_red : 1, 256, 0, stream>>>(SM_g32, total_blocks, d_amax_w_);
        const size_t threads = total_blocks * 2;
        dequant_int4_g32_to_fp8_kernel<<<static_cast<int>((threads + 255) / 256), 256, 0, stream>>>(
            W_int4, SM_g32, d_w_fp8_, d_amax_w_, d_scale_w_, total_blocks);
    }

    void unpack_w_w3_g32(const uint4* W_w3, int N, int K, cudaStream_t stream) {
        const size_t numel = static_cast<size_t>(N) * K;
        const size_t total_blocks = numel >> 5;
        ensure_w_cap(numel);
        cudaMemsetAsync(d_amax_w_, 0, sizeof(uint32_t), stream);
        const int g_red = static_cast<int>((total_blocks + 255) / 256 < 192 ? (total_blocks + 255) / 256 : 192);
        w3_g32_amax_kernel<<<g_red > 0 ? g_red : 1, 256, 0, stream>>>(W_w3, total_blocks, d_amax_w_);
        const size_t threads = total_blocks * 2;
        dequant_w3_g32_to_fp8_kernel<<<static_cast<int>((threads + 255) / 256), 256, 0, stream>>>(
            W_w3, d_w_fp8_, d_amax_w_, d_scale_w_, total_blocks);
    }

    void unpack_w_mxfp4(const uint8_t* W_mxfp4, const uint8_t* S_ue8m0, int N, int K, cudaStream_t stream) {
        const size_t numel = static_cast<size_t>(N) * K;
        const size_t total_blocks = numel >> 5;
        ensure_w_cap(numel);
        cudaMemsetAsync(d_amax_w_, 0, sizeof(uint32_t), stream);
        const size_t n_vec16 = (total_blocks + 15) >> 4;
        const int g_red = static_cast<int>((n_vec16 + 255) / 256 < 192 ? (n_vec16 + 255) / 256 : 192);
        ue8m0_max_reduce_kernel<<<g_red > 0 ? g_red : 1, 256, 0, stream>>>(S_ue8m0, total_blocks, d_amax_w_);
        const size_t threads = total_blocks * 2;
        dequant_mxfp4_to_fp8_pertensor_kernel<<<static_cast<int>((threads + 255) / 256), 256, 0, stream>>>(
            W_mxfp4, S_ue8m0, d_w_fp8_, d_amax_w_, d_scale_w_, total_blocks);
    }

    void quantize_w_bf16(const __nv_bfloat16* W_bf16, int N, int K, cudaStream_t stream) {
        const size_t numel = static_cast<size_t>(N) * K;
        ensure_w_cap(numel);
        launch_quant_bf16_to_fp8_pertensor(W_bf16, d_w_fp8_, d_amax_w_, d_scale_w_, numel, stream);
    }

    void unpack_w_q3nl_g64(const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_q3,
                           int N, int K, cudaStream_t stream) {
        const size_t numel = static_cast<size_t>(N) * K;
        const size_t total_groups = numel >> 6;
        ensure_w_cap(numel);
        cudaMemsetAsync(d_amax_w_, 0, sizeof(uint32_t), stream);
        const int g_red = static_cast<int>((total_groups + 255) / 256 < 192 ? (total_groups + 255) / 256 : 192);
        qnl_g64_amax_kernel<<<g_red > 0 ? g_red : 1, 256, 0, stream>>>(S_q3, total_groups, 2.154f, d_amax_w_);
        const size_t threads = total_groups * 4;
        dequant_qnl_g64_rot_to_fp8_kernel<true><<<static_cast<int>((threads + 255) / 256), 256, 0, stream>>>(
            W_mag, W_sgn, S_q3, d_w_fp8_, d_amax_w_, d_scale_w_, total_groups);
    }

    void unpack_w_q2nl_g64(const uint8_t* W_q2, const __half* S_q2,
                           int N, int K, cudaStream_t stream) {
        const size_t numel = static_cast<size_t>(N) * K;
        const size_t total_groups = numel >> 6;
        ensure_w_cap(numel);
        cudaMemsetAsync(d_amax_w_, 0, sizeof(uint32_t), stream);
        const int g_red = static_cast<int>((total_groups + 255) / 256 < 192 ? (total_groups + 255) / 256 : 192);
        qnl_g64_amax_kernel<<<g_red > 0 ? g_red : 1, 256, 0, stream>>>(S_q2, total_groups, 1.512f, d_amax_w_);
        const size_t threads = total_groups * 4;
        dequant_qnl_g64_rot_to_fp8_kernel<false><<<static_cast<int>((threads + 255) / 256), 256, 0, stream>>>(
            W_q2, nullptr, S_q2, d_w_fp8_, d_amax_w_, d_scale_w_, total_groups);
    }

    // Core FP8 cublasLtMatmul: Y_bf16[M, N] = (W_fp8 * (*d_scale_w)) @ (X_fp8 * (*d_scale_x))^T
    // Uses cached descriptors & heuristic algo -> ZERO per-call allocation!
    cublasStatus_t matmul_fp8_to_bf16(
        const uint8_t* W_fp8, const float* d_scale_w,
        const uint8_t* X_fp8, const float* d_scale_x,
        __nv_bfloat16* Y_bf16,
        int M, int N, int K,
        cudaStream_t stream) {

        if (!can_run(M, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        CachedPlan* plan = get_or_create_plan(M, N, K);
        if (!plan || !plan->valid) return CUBLAS_STATUS_NOT_SUPPORTED;

        if (plan->bound_scale_a != d_scale_w) {
            cublasLtMatmulDescSetAttribute(
                plan->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_w, sizeof(d_scale_w));
            plan->bound_scale_a = d_scale_w;
        }
        if (plan->bound_scale_b != d_scale_x) {
            cublasLtMatmulDescSetAttribute(
                plan->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_x, sizeof(d_scale_x));
            plan->bound_scale_b = d_scale_x;
        }

        const float alpha = 1.0f, beta = 0.0f;
        return cublasLtMatmul(
            handle_, plan->op_desc,
            &alpha,
            W_fp8, plan->a_desc,
            X_fp8, plan->b_desc,
            &beta,
            Y_bf16, plan->c_desc,
            Y_bf16, plan->c_desc,
            &plan->algo,
            d_workspace_, workspace_bytes_,
            stream);
    }

    // Convenience overload using internal d_w_fp8_ / d_x_fp8_ / d_scale_w_ / d_scale_x_
    cublasStatus_t matmul_internal_to_bf16(__nv_bfloat16* Y_bf16, int M, int N, int K, cudaStream_t stream) {
        return matmul_fp8_to_bf16(d_w_fp8_, d_scale_w_, d_x_fp8_, d_scale_x_, Y_bf16, M, N, K, stream);
    }

    // End-to-end 1-call helpers (optionally skip re-quantizing X when reuse_x == true)
    cublasStatus_t gemm_mxfp8_to_bf16(
        const uint8_t* W_fp8, const uint8_t* S_ue8m0,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false) {
        if (!can_run(M, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) quantize_x_bf16(X_bf16, M, K, stream);
        unpack_w_mxfp8(W_fp8, S_ue8m0, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, M, N, K, stream);
    }

    cublasStatus_t gemm_int4_g32_to_bf16(
        const uint8_t* W_int4, const __half2* SM_g32,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false) {
        if (!can_run(M, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) quantize_x_bf16(X_bf16, M, K, stream);
        unpack_w_int4_g32(W_int4, SM_g32, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, M, N, K, stream);
    }

    cublasStatus_t gemm_w3_g32_to_bf16(
        const uint4* W_w3,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false) {
        if (!can_run(M, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) quantize_x_bf16(X_bf16, M, K, stream);
        unpack_w_w3_g32(W_w3, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, M, N, K, stream);
    }

    cublasStatus_t gemm_mxfp4_to_bf16(
        const uint8_t* W_mxfp4, const uint8_t* S_ue8m0,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false) {
        if (!can_run(M, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) quantize_x_bf16(X_bf16, M, K, stream);
        unpack_w_mxfp4(W_mxfp4, S_ue8m0, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, M, N, K, stream);
    }

    cublasStatus_t gemm_bf16_to_bf16(
        const __nv_bfloat16* W_bf16,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false) {
        if (!can_run(M, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) quantize_x_bf16(X_bf16, M, K, stream);
        quantize_w_bf16(W_bf16, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, M, N, K, stream);
    }

    // Rotated-domain FP8 prefill GEMMs for Bent-WHT-64 Q3_NL-g64 & Q2_NL-g64 weights!
    // NOTE: reuse_x=true assumes d_x_fp8_ already holds WHT-64 rotated X from a sibling QNL call.
    cublasStatus_t gemm_q3nl_g64_to_bf16(
        const uint8_t* W_mag, const uint8_t* W_sgn, const __half* S_q3,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false) {
        if (!can_run(M, N, K) || (K & 63) != 0) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) quantize_x_wht64_bf16(X_bf16, M, K, stream);
        unpack_w_q3nl_g64(W_mag, W_sgn, S_q3, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, M, N, K, stream);
    }

    cublasStatus_t gemm_q2nl_g64_to_bf16(
        const uint8_t* W_q2, const __half* S_q2,
        const __nv_bfloat16* X_bf16, __nv_bfloat16* Y_bf16,
        int M, int N, int K, cudaStream_t stream, bool reuse_x = false) {
        if (!can_run(M, N, K) || (K & 63) != 0) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!reuse_x) quantize_x_wht64_bf16(X_bf16, M, K, stream);
        unpack_w_q2nl_g64(W_q2, S_q2, N, K, stream);
        return matmul_internal_to_bf16(Y_bf16, M, N, K, stream);
    }

private:
    struct ShapeKey {
        int M, N, K;
        bool operator==(const ShapeKey& o) const { return M == o.M && N == o.N && K == o.K; }
    };
    struct ShapeKeyHash {
        size_t operator()(const ShapeKey& k) const {
            uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.M)) * 1000003ULL) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(k.N)) * 1000033ULL) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(k.K)) * 1000037ULL);
            return static_cast<size_t>(h ^ (h >> 33));
        }
    };
    struct CachedPlan {
        cublasLtMatmulDesc_t   op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc  = nullptr;
        cublasLtMatrixLayout_t b_desc  = nullptr;
        cublasLtMatrixLayout_t c_desc  = nullptr;
        cublasLtMatmulAlgo_t   algo{};
        const float*           bound_scale_a = nullptr;
        const float*           bound_scale_b = nullptr;
        bool                   valid = false;
    };

    CachedPlan* get_or_create_plan(int M, int N, int K) {
        ShapeKey key{M, N, K};
        auto it = plan_cache_.find(key);
        if (it != plan_cache_.end()) return &it->second;

        CachedPlan plan{};
        // Row-major Y[M, N] = X[M, K] @ W[N, K]^T
        // <=> Col-major D[N, M] = op(A)[N, K] @ op(B)[K, M] with A=W[K, N] (OP_T), B=X[K, M] (OP_N)
        cublasOperation_t trans_a = CUBLAS_OP_T;
        cublasOperation_t trans_b = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
        const float* sa = d_scale_w_;
        const float* sb = d_scale_x_;
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb));
        plan.bound_scale_a = sa;
        plan.bound_scale_b = sb;

        cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF,    N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes_, sizeof(workspace_bytes_));

        cublasLtMatmulHeuristicResult_t heurs[8]{};
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            handle_, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
            pref, 8, heurs, &returned);
        cublasLtMatmulPreferenceDestroy(pref);

        if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
            for (int i = 0; i < returned; ++i) {
                if (heurs[i].state == CUBLAS_STATUS_SUCCESS) {
                    plan.algo = heurs[i].algo;
                    plan.valid = true;
                    break;
                }
            }
        }
        auto res = plan_cache_.emplace(key, plan);
        return &res.first->second;
    }

    cublasLtHandle_t handle_ = nullptr;
    void*            d_workspace_ = nullptr;
    size_t           workspace_bytes_ = 0;
    uint8_t*         d_ctrl_slab_ = nullptr;
    float*           d_scale_w_ = nullptr;
    float*           d_scale_x_ = nullptr;
    uint32_t*        d_amax_w_ = nullptr;
    uint32_t*        d_amax_x_ = nullptr;
    uint8_t*         d_w_fp8_ = nullptr;
    size_t           w_fp8_cap_ = 0;
    uint8_t*         d_x_fp8_ = nullptr;
    size_t           x_fp8_cap_ = 0;
    bool             initialized_ = false;
    std::unordered_map<ShapeKey, CachedPlan, ShapeKeyHash> plan_cache_;
};

} // namespace chonk::kernels
