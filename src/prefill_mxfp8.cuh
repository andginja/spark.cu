#pragma once

// Blackwell sm_121a / sm_120a (GB10) Native MXFP8 (W8A8) `cublasLtMatmul` Prefill Engine
//   - CUDA 13.0 native `CUDA_R_8F_E4M3` + `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`
//   - Exact 128 x 4 swizzled UE8M0 block-32 scale layout (100% bit-exact on GB10, 171-178 TF/s!)
//   - Host-mode alpha = 1.0f, beta = 0.0f (no global scale needed, CUDA-Graph safe)
//   - Zero-allocation cached `CublasLtMxfp8Context` (descriptors + M-bucket autotuned heuristics
//     + boost-clock-settled median-of-3 selection + 32 MiB workspace)
//   - Coalesced support kernels (zero extra memset for M_pad > M, zero spills):
//       1. `swizzle_mxfp8_wsf_kernel`               : 100% sector-coalesced row-major W_sf -> 128x4 swiz
//                                                     (+ `mxfp8_preswizzle_wsf_alloc` load-time pre-swizzle!)
//       2. `quant_bf16_to_mxfp8_swiz_kernel<bool>`  : 100% coalesced BF16 -> E4M3 + swizzled UE8M0,
//                                                     with optional fused `clamped_relu2` in registers!
//       3. `layernorm_bf16_to_mxfp8_swiz_1pass_kernel` + 2-pass fallback:
//                                                     Single-pass fused LayerNorm -> E4M3 + swizzled UE8M0
//       4. `rmsnorm_bf16_to_mxfp8_swiz_1pass_kernel` + 2-pass fallback:
//                                                     Single-pass fused RMSNorm -> E4M3 + swizzled UE8M0 (K=768/1536/2048/3072/4096!)
//   - 100% asynchronous, stream-isolated (dual-stream & CUDA-Graph safe)
//
// Link flag required: -lcublasLt

#include "kernels_mxfp4.cuh"
#include "mxfp8_chunk.hpp"
#include "tune_cache_lt.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

namespace chonk {

// ============================================================================
// 1. MXFP8 Geometry & Exact 128x4 Swizzled UE8M0 Block-32 Scale Layout
//    cuBLASLt `VEC32_UE8M0` packs 128 rows x 4 K-blocks (128 K elements) into
//    each contiguous 512-byte tile:
//      tile_idx = (row / 128) * (pad4(K / 32) / 4) + (k_blk / 4)
//      offset   = tile_idx * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + (k_blk % 4)
// ============================================================================
static constexpr int    kMxfp8DefaultMaxM      = 32768;
static constexpr int    kMxfp8DefaultMaxN      = 18432;
static constexpr int    kMxfp8DefaultMaxK      = 12288;
static constexpr size_t kMxfp8DefaultWorkspace = 32ULL * 1024ULL * 1024ULL;

__host__ __device__ __forceinline__ constexpr size_t mxfp8_pad128(int rows) {
    return (static_cast<size_t>(rows) + 127ULL) & ~127ULL;
}

__host__ __device__ __forceinline__ constexpr size_t mxfp8_pad4(int x) {
    return (static_cast<size_t>(x) + 3ULL) & ~3ULL;
}

__host__ __device__ __forceinline__ constexpr size_t mxfp8_scale_bytes(int rows, int K) {
    return mxfp8_pad128(rows) * mxfp8_pad4(K >> 5);
}

__host__ __device__ __forceinline__ constexpr size_t mxfp8_wsf_swiz_bytes(int N, int K) {
    return (N > 0 && K > 0) ? mxfp8_scale_bytes(N, K) : 0ULL;
}

__host__ __device__ __forceinline__ size_t mxfp8_scale_offset(
    int row, int k_blk, int k_blocks_padded) {
    const size_t k_tiles  = static_cast<size_t>(k_blocks_padded) >> 2;
    const size_t tile_idx = (static_cast<size_t>(row) >> 7) * k_tiles +
                            (static_cast<size_t>(k_blk) >> 2);
    const size_t r_mod32  = static_cast<size_t>(row & 31);
    const size_t r_div32  = static_cast<size_t>((row & 127) >> 5);
    const size_t k_mod4   = static_cast<size_t>(k_blk & 3);
    return (tile_idx << 9) + (r_mod32 << 4) + (r_div32 << 2) + k_mod4;
}

// ============================================================================
// 2. Internal SM121a Device Math Primitives (Zero Collisions, Zero Spills)
// ============================================================================
namespace detail_mxfp8 {

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float clamped_relu2_fast(float x, float clamp_val, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float v = x;
    if (clamp_val > 0.0f) {
        float th;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(x * inv_clamp));
#else
        th = tanhf(x * inv_clamp);
#endif
        v = clamp_val * th;
    }
    return v * v;
}

// Bit-exact power-of-2 ceil UE8M0 exponent matching `kernels_prefill_v8.cuh::amax_to_ue8m0_div448`
__device__ __forceinline__ uint8_t amax_to_ue8m0_div448(float amax, float& inv_out) {
    const float    raw_s = amax * (1.0f / 448.0f);
    const uint32_t bits  = __float_as_uint(raw_s);
    const uint32_t exp   = (bits >> 23) & 0xFFu;
    const uint32_t man   = bits & 0x007FFFFFu;
    uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
    if (e > 254u) e = 254u;
    inv_out = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    return static_cast<uint8_t>(e);
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u32) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_u32));
#else
    __nv_fp8_e4m3 lo, hi;
    lo.__x = static_cast<uint8_t>(packed & 0xFFu);
    hi.__x = static_cast<uint8_t>(packed >> 8);
    return make_float2(static_cast<float>(lo), static_cast<float>(hi));
#endif
}

template <int NWARPS>
__device__ __forceinline__ float block_sum_f32(float v, float* s_red) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < NWARPS) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wv += __shfl_xor_sync(0xFFFFFFFFu, wv, off);
        }
        if (lane == 0) s_red[0] = wv;
    }
    __syncthreads();
    return s_red[0];
}

} // namespace detail_mxfp8

// ============================================================================
// 3. Sector-Coalesced Row-Major `W_sf [N, K/32]` -> 128x4 Swizzled UE8M0
//    128 threads = 1 full 512-byte tile (128 rows x 4 k_blks):
//      local = (r_mod32 << 2) | r_div32 -> every warp writes 128 contiguous bytes!
//    Automatically zeroes all padded rows [N..pad128(N)) and padded k_blks.
// ============================================================================
__global__ void __launch_bounds__(256, 6) swizzle_mxfp8_wsf_kernel(
    const uint8_t* __restrict__ src_w_sf,
    uint8_t* __restrict__ dst_w_sf_swiz,
    int N,
    int K) {

    const int k_blocks        = K >> 5;
    const int k_blocks_padded = static_cast<int>(mxfp8_pad4(k_blocks));
    const int k_tiles         = k_blocks_padded >> 2;
    const int row_tiles       = static_cast<int>(mxfp8_pad128(N) >> 7);
    const size_t num_tiles    = static_cast<size_t>(row_tiles) * static_cast<size_t>(k_tiles);

    const size_t tile_idx = (static_cast<size_t>(blockIdx.x) << 1) +
                            static_cast<size_t>(threadIdx.x >> 7);
    if (tile_idx >= num_tiles) return;

    const int local    = threadIdx.x & 127;
    const int r_mod32  = local >> 2; // 0..31
    const int r_div32  = local & 3;  // 0..3
    const int row_tile = static_cast<int>(tile_idx / static_cast<size_t>(k_tiles));
    const int k_tile   = static_cast<int>(tile_idx - static_cast<size_t>(row_tile) * static_cast<size_t>(k_tiles));
    const int row      = (row_tile << 7) + (r_div32 << 5) + r_mod32;
    const int k_blk0   = k_tile << 2;

    uint32_t packed = 0u;
    if (row < N) {
        const size_t base = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                            static_cast<size_t>(k_blk0);
        if (k_blk0 + 4 <= k_blocks &&
            ((k_blocks & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(src_w_sf) & 3u) == 0u)) {
            packed = __ldg(reinterpret_cast<const uint32_t*>(src_w_sf + base));
        } else {
            const uint32_t b0 = (k_blk0 + 0 < k_blocks) ? static_cast<uint32_t>(__ldg(src_w_sf + base + 0)) : 0u;
            const uint32_t b1 = (k_blk0 + 1 < k_blocks) ? static_cast<uint32_t>(__ldg(src_w_sf + base + 1)) : 0u;
            const uint32_t b2 = (k_blk0 + 2 < k_blocks) ? static_cast<uint32_t>(__ldg(src_w_sf + base + 2)) : 0u;
            const uint32_t b3 = (k_blk0 + 3 < k_blocks) ? static_cast<uint32_t>(__ldg(src_w_sf + base + 3)) : 0u;
            packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }

    // Offset = (tile_idx << 9) + (r_mod32 << 4) + (r_div32 << 2) == ((tile_idx << 7) + local) * 4
    reinterpret_cast<uint32_t*>(dst_w_sf_swiz)[(tile_idx << 7) + static_cast<size_t>(local)] = packed;
}

inline void launch_swizzle_mxfp8_wsf(
    const uint8_t* src_w_sf,
    uint8_t* dst_w_sf_swiz,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const size_t k_tiles   = mxfp8_pad4(K >> 5) >> 2;
    const size_t row_tiles = mxfp8_pad128(N) >> 7;
    const size_t num_tiles = row_tiles * k_tiles;
    const int grid         = static_cast<int>((num_tiles + 1ULL) >> 1);
    swizzle_mxfp8_wsf_kernel<<<grid > 0 ? grid : 1, 256, 0, stream>>>(
        src_w_sf, dst_w_sf_swiz, N, K);
}

// Allocate and pre-swizzle [pad128(N), pad4(K/32)] 128x4 UE8M0 weight scales ONCE at model load.
// Eliminates per-GEMM `launch_swizzle_mxfp8_wsf` launches during prefill (~236/chunk).
// Caller owns the returned device pointer (free via `cudaFree`). Returns nullptr on error.
inline uint8_t* mxfp8_preswizzle_wsf_alloc(
    const uint8_t* w_sf_raw,
    int N,
    int K,
    cudaStream_t stream = nullptr) {
    if (!w_sf_raw || N <= 0 || K <= 0 || ((K & 31) != 0)) return nullptr;
    const size_t bytes = mxfp8_wsf_swiz_bytes(N, K);
    uint8_t* dst = nullptr;
    if (cudaMalloc(&dst, bytes) != cudaSuccess) return nullptr;
    launch_swizzle_mxfp8_wsf(w_sf_raw, dst, N, K, stream);
    return dst;
}

// ============================================================================
// 4. Coalesced BF16 -> MXFP8 (E4M3 + 128x4 Swizzled UE8M0) + Optional Fused
//    `clamped_relu2` in Registers!
//    - 4 consecutive threads = 1 block of 32 elements (8 BF16 = 1x uint4/thread):
//        * 100% coalesced 128B streaming reads (L1::no_allocate + L2::evict_first)
//        * 100% coalesced 128B E4M3 writes (uint2/thread)
//        * 16 consecutive threads = 4 consecutive k_blks -> 1 coalesced 32-bit
//          store directly into 128x4 swizzled `dst_x_sf`!
//    - Automatically zero-pads `dst_x_e4m3` rows [M..M_pad) AND `dst_x_sf`
//      padding [M..pad128(M_pad)) & [k_blocks..k_blocks_padded) -> ZERO memset!
// ============================================================================
template <bool APPLY_CLAMPED_RELU2>
__global__ void __launch_bounds__(256, 6) quant_bf16_to_mxfp8_swiz_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_x_e4m3,
    uint8_t* __restrict__ dst_x_sf,
    int M,
    int M_pad,
    int K,
    float clamp_scale,
    float inv_clamp) {

    const int k_blocks        = K >> 5;
    const int k_blocks_padded = static_cast<int>(mxfp8_pad4(k_blocks));
    const int rows_alloc      = static_cast<int>(mxfp8_pad128(M_pad));
    const size_t total_blks   = static_cast<size_t>(rows_alloc) * static_cast<size_t>(k_blocks_padded);
    const size_t total_thds   = total_blks << 2;

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid_global >= total_thds) return;

    const size_t blk   = tid_global >> 2;
    const int    lane4 = static_cast<int>(tid_global & 3ULL);

    int row, k_blk;
    if (total_blks <= 0x7FFFFFFFULL) {
        const uint32_t blk32 = static_cast<uint32_t>(blk);
        const uint32_t kp32  = static_cast<uint32_t>(k_blocks_padded);
        row   = static_cast<int>(blk32 / kp32);
        k_blk = static_cast<int>(blk32 - static_cast<uint32_t>(row) * kp32);
    } else {
        row   = static_cast<int>(blk / static_cast<size_t>(k_blocks_padded));
        k_blk = static_cast<int>(blk - static_cast<size_t>(row) * static_cast<size_t>(k_blocks_padded));
    }

    const bool valid = (row < M && k_blk < k_blocks);
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
    float amax = 0.0f;
    size_t u4_idx = 0ULL;

    if (valid) {
        const size_t data_blk = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                                static_cast<size_t>(k_blk);
        u4_idx = (data_blk << 2) + static_cast<size_t>(lane4);

        const uint64_t ev_pol = chonk::kernels::mxfp4_l2_evict_policy();
        const uint4 w = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(
            reinterpret_cast<const uint4*>(src_bf16) + u4_idx, ev_pol);

        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));

        v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
        v4 = f2.x; v5 = f2.y; v6 = f3.x; v7 = f3.y;

        if constexpr (APPLY_CLAMPED_RELU2) {
            v0 = detail_mxfp8::clamped_relu2_fast(v0, clamp_scale, inv_clamp);
            v1 = detail_mxfp8::clamped_relu2_fast(v1, clamp_scale, inv_clamp);
            v2 = detail_mxfp8::clamped_relu2_fast(v2, clamp_scale, inv_clamp);
            v3 = detail_mxfp8::clamped_relu2_fast(v3, clamp_scale, inv_clamp);
            v4 = detail_mxfp8::clamped_relu2_fast(v4, clamp_scale, inv_clamp);
            v5 = detail_mxfp8::clamped_relu2_fast(v5, clamp_scale, inv_clamp);
            v6 = detail_mxfp8::clamped_relu2_fast(v6, clamp_scale, inv_clamp);
            v7 = detail_mxfp8::clamped_relu2_fast(v7, clamp_scale, inv_clamp);
            amax = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                         fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
        } else {
            amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                         fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        }
    }

    // Warp-uniform 4-lane sub-warp reduction across the 32-element MXFP8 block
    // (total_thds is always a multiple of 2048 -> all 32 lanes active!)
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    uint8_t sf = 0u;
    if (valid) {
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            sf = detail_mxfp8::amax_to_ue8m0_div448(amax, inv_s);
        }
        reinterpret_cast<uint2*>(dst_x_e4m3)[u4_idx] = make_uint2(
            detail_mxfp8::f32x4_to_e4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s),
            detail_mxfp8::f32x4_to_e4m3x4(v4 * inv_s, v5 * inv_s, v6 * inv_s, v7 * inv_s));
    } else if (row < M_pad && k_blk < k_blocks) {
        const size_t data_blk = static_cast<size_t>(row) * static_cast<size_t>(k_blocks) +
                                static_cast<size_t>(k_blk);
        const size_t zero_idx = (data_blk << 2) + static_cast<size_t>(lane4);
        reinterpret_cast<uint2*>(dst_x_e4m3)[zero_idx] = make_uint2(0u, 0u);
    }

    // Coalesce 4 consecutive UE8M0 scale bytes (16 lanes = 4 k_blks of same row -> 4B aligned)
    const uint32_t sf_u = static_cast<uint32_t>(sf);
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xFFFFFFFFu, sf_u, 4) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xFFFFFFFFu, sf01, 8) << 16);
    if ((threadIdx.x & 15) == 0) {
        const size_t off = mxfp8_scale_offset(row, k_blk, k_blocks_padded);
        *reinterpret_cast<uint32_t*>(dst_x_sf + off) = sf03;
    }
}

template <bool APPLY_CLAMPED_RELU2>
inline void launch_quant_bf16_to_mxfp8_swiz(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_x_e4m3,
    uint8_t* dst_x_sf,
    int M,
    int M_pad,
    int K,
    float clamp_scale,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    const int eff_pad       = (M_pad >= M) ? M_pad : M;
    const size_t total_blks = mxfp8_pad128(eff_pad) * mxfp8_pad4(K >> 5);
    const size_t total_thds = total_blks << 2;
    const int grid          = static_cast<int>((total_thds + 255ULL) >> 8);
    const float inv_clamp   = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    quant_bf16_to_mxfp8_swiz_kernel<APPLY_CLAMPED_RELU2><<<grid > 0 ? grid : 1, 256, 0, stream>>>(
        src_bf16, dst_x_e4m3, dst_x_sf, M, eff_pad, K, clamp_scale, inv_clamp);
}

// ============================================================================
// 5. Single-Pass Fused LayerNorm -> MXFP8 (E4M3 + 128x4 Swizzled UE8M0)
//    - Fast path (`D = NWARPS * 256`: D=3072 -> 384t, D=2048 -> 256t, D=4096 -> 512t)
//      1 CTA per row over `pad128(M_pad)` rows:
//        * 100% coalesced uint4 loads & uint2 E4M3 stores
//        * 100% coalesced 32-bit swizzled UE8M0 scale stores
//        * Zero-pads rows [M..M_pad) data and [M..pad128(M_pad)) scales in 1 launch!
//    - General 2-pass fallback for any `K % 32 == 0`.
// ============================================================================
template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32) layernorm_bf16_to_mxfp8_swiz_1pass_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ ln_w,
    const __nv_bfloat16* __restrict__ ln_b,
    uint8_t* __restrict__ dst_x_e4m3,
    uint8_t* __restrict__ dst_x_sf,
    int M,
    int M_pad,
    float eps) {

    constexpr int VEC8     = NWARPS * 32;
    constexpr int D        = VEC8 * 8;
    constexpr int K_BLOCKS = D >> 5; // exact multiple of 4 since D % 256 == 0

    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (t >= M) {
        if (t < M_pad) {
            reinterpret_cast<uint2*>(dst_x_e4m3 + static_cast<size_t>(t) * D)[tid] = make_uint2(0u, 0u);
        }
        if ((tid & 15) == 0) {
            const size_t off = mxfp8_scale_offset(t, tid >> 2, K_BLOCKS);
            *reinterpret_cast<uint32_t*>(dst_x_sf + off) = 0u;
        }
        return;
    }

    const uint4 x4 = chonk::kernels::ld_nc_u4(
        reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * D) + tid);
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.w));

    __shared__ float s_red_m[NWARPS];
    __shared__ float s_red_v[NWARPS];
    const float inv_D = detail_mxfp8::fast_rcp_f32(static_cast<float>(D));
    const float sum   = ((a0.x + a0.y) + (a1.x + a1.y)) + ((a2.x + a2.y) + (a3.x + a3.y));
    const float mean  = detail_mxfp8::block_sum_f32<NWARPS>(sum, s_red_m) * inv_D;

    const float d0 = a0.x - mean, d1 = a0.y - mean;
    const float d2 = a1.x - mean, d3 = a1.y - mean;
    const float d4 = a2.x - mean, d5 = a2.y - mean;
    const float d6 = a3.x - mean, d7 = a3.y - mean;
    const float var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                          fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    const float inv_std = rsqrtf(detail_mxfp8::block_sum_f32<NWARPS>(var_sum, s_red_v) * inv_D + eps);

    float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
    float w4 = 1.0f, w5 = 1.0f, w6 = 1.0f, w7 = 1.0f;
    if (ln_w) {
        const uint4 wv = chonk::kernels::ld_nc_u4(reinterpret_cast<const uint4*>(ln_w) + tid);
        const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 fw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        w0 = fw0.x; w1 = fw0.y; w2 = fw1.x; w3 = fw1.y;
        w4 = fw2.x; w5 = fw2.y; w6 = fw3.x; w7 = fw3.y;
    }
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    if (ln_b) {
        const uint4 bv = chonk::kernels::ld_nc_u4(reinterpret_cast<const uint4*>(ln_b) + tid);
        const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
        const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
        const float2 fb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
        const float2 fb3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
        b0 = fb0.x; b1 = fb0.y; b2 = fb1.x; b3 = fb1.y;
        b4 = fb2.x; b5 = fb2.y; b6 = fb3.x; b7 = fb3.y;
    }

    // Round through BF16 to match exact 2-step BF16 LayerNorm -> MXFP8
    const float2 y0 = __bfloat1622float2(__float22bfloat162_rn(make_float2(fmaf(d0 * inv_std, w0, b0), fmaf(d1 * inv_std, w1, b1))));
    const float2 y1 = __bfloat1622float2(__float22bfloat162_rn(make_float2(fmaf(d2 * inv_std, w2, b2), fmaf(d3 * inv_std, w3, b3))));
    const float2 y2 = __bfloat1622float2(__float22bfloat162_rn(make_float2(fmaf(d4 * inv_std, w4, b4), fmaf(d5 * inv_std, w5, b5))));
    const float2 y3 = __bfloat1622float2(__float22bfloat162_rn(make_float2(fmaf(d6 * inv_std, w6, b6), fmaf(d7 * inv_std, w7, b7))));

    float amax = fmaxf(fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y1.x), fabsf(y1.y))),
                       fmaxf(fmaxf(fabsf(y2.x), fabsf(y2.y)), fmaxf(fabsf(y3.x), fabsf(y3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    uint8_t sf  = 0u;
    float inv_s = 0.0f;
    if (amax > 0.0f) {
        sf = detail_mxfp8::amax_to_ue8m0_div448(amax, inv_s);
    }

    reinterpret_cast<uint2*>(dst_x_e4m3 + static_cast<size_t>(t) * D)[tid] = make_uint2(
        detail_mxfp8::f32x4_to_e4m3x4(y0.x * inv_s, y0.y * inv_s, y1.x * inv_s, y1.y * inv_s),
        detail_mxfp8::f32x4_to_e4m3x4(y2.x * inv_s, y2.y * inv_s, y3.x * inv_s, y3.y * inv_s));

    const uint32_t sf_u = static_cast<uint32_t>(sf);
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xFFFFFFFFu, sf_u, 4) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xFFFFFFFFu, sf01, 8) << 16);
    if ((tid & 15) == 0) {
        const size_t off = mxfp8_scale_offset(t, tid >> 2, K_BLOCKS);
        *reinterpret_cast<uint32_t*>(dst_x_sf + off) = sf03;
    }
}

__global__ void __launch_bounds__(256) layernorm_bf16_to_mxfp8_swiz_2pass_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ ln_w,
    const __nv_bfloat16* __restrict__ ln_b,
    uint8_t* __restrict__ dst_x_e4m3,
    uint8_t* __restrict__ dst_x_sf,
    int M,
    int M_pad,
    int K,
    float eps) {

    const int t               = static_cast<int>(blockIdx.x);
    const int tid             = static_cast<int>(threadIdx.x);
    const int warp            = tid >> 5;
    const int lane            = tid & 31;
    const int k_blocks        = K >> 5;
    const int k_blocks_padded = static_cast<int>(mxfp8_pad4(k_blocks));
    const int k_tiles         = k_blocks_padded >> 2;

    if (t >= M) {
        if (t < M_pad) {
            uint4* row_u4 = reinterpret_cast<uint4*>(dst_x_e4m3 + static_cast<size_t>(t) * K);
            const int n_u4 = K >> 4;
            for (int i = tid; i < n_u4; i += 256) {
                row_u4[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (int kt = tid; kt < k_tiles; kt += 256) {
            const size_t off = mxfp8_scale_offset(t, kt << 2, k_blocks_padded);
            *reinterpret_cast<uint32_t*>(dst_x_sf + off) = 0u;
        }
        return;
    }

    __shared__ float   s_red_m[8];
    __shared__ float   s_red_v[8];
    __shared__ uint8_t s_sf[8];

    const __nv_bfloat16* row_in = X + static_cast<size_t>(t) * K;
    const float inv_K = detail_mxfp8::fast_rcp_f32(static_cast<float>(K));

    float sum = 0.0f;
    for (int i = tid; i < K; i += 256) {
        sum += __bfloat162float(row_in[i]);
    }
    const float mean = detail_mxfp8::block_sum_f32<8>(sum, s_red_m) * inv_K;

    float var_sum = 0.0f;
    for (int i = tid; i < K; i += 256) {
        const float d = __bfloat162float(row_in[i]) - mean;
        var_sum += d * d;
    }
    const float inv_std = rsqrtf(detail_mxfp8::block_sum_f32<8>(var_sum, s_red_v) * inv_K + eps);

    uint8_t* row_out = dst_x_e4m3 + static_cast<size_t>(t) * K;
    for (int blk0 = 0; blk0 < k_blocks_padded; blk0 += 8) {
        const int blk = blk0 + warp;
        uint8_t sf = 0u;
        if (blk < k_blocks) {
            const int col = blk * 32 + lane;
            const float n  = (__bfloat162float(row_in[col]) - mean) * inv_std;
            const float gw = ln_w ? __bfloat162float(ln_w[col]) : 1.0f;
            const float gb = ln_b ? __bfloat162float(ln_b[col]) : 0.0f;
            const float yf = __bfloat162float(__float2bfloat16_rn(fmaf(n, gw, gb)));

            float amax = fabsf(yf);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            float inv_s = 0.0f;
            if (amax > 0.0f) {
                sf = detail_mxfp8::amax_to_ue8m0_div448(amax, inv_s);
            }
            uint16_t qpair;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(qpair) : "f"(yf * inv_s), "f"(0.0f));
            row_out[col] = static_cast<uint8_t>(qpair & 0xFFu);
        }
        if (lane == 0) s_sf[warp] = sf;
        __syncthreads();
        if (tid < 2) {
            const int kt = (blk0 >> 2) + tid;
            if (kt < k_tiles) {
                const int b = tid * 4;
                const uint32_t packed =
                    static_cast<uint32_t>(s_sf[b + 0]) |
                    (static_cast<uint32_t>(s_sf[b + 1]) << 8) |
                    (static_cast<uint32_t>(s_sf[b + 2]) << 16) |
                    (static_cast<uint32_t>(s_sf[b + 3]) << 24);
                const size_t off = mxfp8_scale_offset(t, kt << 2, k_blocks_padded);
                *reinterpret_cast<uint32_t*>(dst_x_sf + off) = packed;
            }
        }
        __syncthreads();
    }
}

inline void launch_layernorm_bf16_to_mxfp8_swiz(
    const __nv_bfloat16* X,
    const __nv_bfloat16* ln_w,
    const __nv_bfloat16* ln_b,
    uint8_t* dst_x_e4m3,
    uint8_t* dst_x_sf,
    int M,
    int M_pad,
    int K,
    float eps,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    const int eff_pad    = (M_pad >= M) ? M_pad : M;
    const int rows_alloc = static_cast<int>(mxfp8_pad128(eff_pad));
    if (K == 3072) {
        layernorm_bf16_to_mxfp8_swiz_1pass_kernel<12><<<rows_alloc, 384, 0, stream>>>(
            X, ln_w, ln_b, dst_x_e4m3, dst_x_sf, M, eff_pad, eps);
    } else if (K == 2048) {
        layernorm_bf16_to_mxfp8_swiz_1pass_kernel<8><<<rows_alloc, 256, 0, stream>>>(
            X, ln_w, ln_b, dst_x_e4m3, dst_x_sf, M, eff_pad, eps);
    } else if (K == 4096) {
        layernorm_bf16_to_mxfp8_swiz_1pass_kernel<16><<<rows_alloc, 512, 0, stream>>>(
            X, ln_w, ln_b, dst_x_e4m3, dst_x_sf, M, eff_pad, eps);
    } else {
        layernorm_bf16_to_mxfp8_swiz_2pass_kernel<<<rows_alloc, 256, 0, stream>>>(
            X, ln_w, ln_b, dst_x_e4m3, dst_x_sf, M, eff_pad, K, eps);
    }
}

// ============================================================================
// 5a-v11. Single-Pass Fused MXFP8 (Swizzled) -> LayerNorm -> MXFP8 (Swizzled)
//         Lets 8x trunk DSA layers skip writing BF16 `d_normed_` completely
//         (SPARK_V11_PF_DSA_DROP_NORM=1): `idx_wq_b` reads WideResid's already-
//         emitted `d_qmma_x_e4m3_` + `x_sf_swiz` at arbitrary `src_row_offset`
//         and writes into disjoint scratch (`d_idx_qin_`) with ZERO aliasing!
// ============================================================================
template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32) layernorm_mxfp8_to_mxfp8_swiz_1pass_kernel(
    const uint8_t* __restrict__ src_x_e4m3,
    const uint8_t* __restrict__ src_x_sf,
    const __nv_bfloat16* __restrict__ ln_w,
    const __nv_bfloat16* __restrict__ ln_b,
    uint8_t* __restrict__ dst_x_e4m3,
    uint8_t* __restrict__ dst_x_sf,
    int M,
    int M_pad,
    int src_row_offset,
    float eps) {

    constexpr int VEC8     = NWARPS * 32;
    constexpr int D        = VEC8 * 8;
    constexpr int K_BLOCKS = D >> 5; // exact multiple of 4 since D % 256 == 0

    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (t >= M) {
        if (t < M_pad) {
            reinterpret_cast<uint2*>(dst_x_e4m3 + static_cast<size_t>(t) * D)[tid] = make_uint2(0u, 0u);
        }
        if ((tid & 15) == 0) {
            const size_t off = mxfp8_scale_offset(t, tid >> 2, K_BLOCKS);
            *reinterpret_cast<uint32_t*>(dst_x_sf + off) = 0u;
        }
        return;
    }

    const int src_row = src_row_offset + t;
    const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(src_x_e4m3 + static_cast<size_t>(src_row) * D) + tid);
    const uint8_t src_sf_u8 = __ldg(src_x_sf + mxfp8_scale_offset(src_row, tid >> 2, K_BLOCKS));
    const float src_sc = __uint_as_float(static_cast<uint32_t>(src_sf_u8) << 23);

    const float2 f0 = detail_mxfp8::e4m3x2_to_f32x2(static_cast<uint16_t>(q2.x & 0xFFFFu));
    const float2 f1 = detail_mxfp8::e4m3x2_to_f32x2(static_cast<uint16_t>(q2.x >> 16));
    const float2 f2 = detail_mxfp8::e4m3x2_to_f32x2(static_cast<uint16_t>(q2.y & 0xFFFFu));
    const float2 f3 = detail_mxfp8::e4m3x2_to_f32x2(static_cast<uint16_t>(q2.y >> 16));

    const float x0 = f0.x * src_sc, x1 = f0.y * src_sc;
    const float x2 = f1.x * src_sc, x3 = f1.y * src_sc;
    const float x4 = f2.x * src_sc, x5 = f2.y * src_sc;
    const float x6 = f3.x * src_sc, x7 = f3.y * src_sc;

    __shared__ float s_red_m[NWARPS];
    __shared__ float s_red_v[NWARPS];
    const float inv_D = detail_mxfp8::fast_rcp_f32(static_cast<float>(D));
    const float sum   = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
    const float mean  = detail_mxfp8::block_sum_f32<NWARPS>(sum, s_red_m) * inv_D;

    const float d0 = x0 - mean, d1 = x1 - mean;
    const float d2 = x2 - mean, d3 = x3 - mean;
    const float d4 = x4 - mean, d5 = x5 - mean;
    const float d6 = x6 - mean, d7 = x7 - mean;
    const float var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                          fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    const float inv_std = rsqrtf(detail_mxfp8::block_sum_f32<NWARPS>(var_sum, s_red_v) * inv_D + eps);

    float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
    float w4 = 1.0f, w5 = 1.0f, w6 = 1.0f, w7 = 1.0f;
    if (ln_w) {
        const uint4 wv = chonk::kernels::ld_nc_u4(reinterpret_cast<const uint4*>(ln_w) + tid);
        const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 fw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        w0 = fw0.x; w1 = fw0.y; w2 = fw1.x; w3 = fw1.y;
        w4 = fw2.x; w5 = fw2.y; w6 = fw3.x; w7 = fw3.y;
    }
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    if (ln_b) {
        const uint4 bv = chonk::kernels::ld_nc_u4(reinterpret_cast<const uint4*>(ln_b) + tid);
        const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
        const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
        const float2 fb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
        const float2 fb3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
        b0 = fb0.x; b1 = fb0.y; b2 = fb1.x; b3 = fb1.y;
        b4 = fb2.x; b5 = fb2.y; b6 = fb3.x; b7 = fb3.y;
    }

    const float2 y0 = __bfloat1622float2(__float22bfloat162_rn(make_float2(fmaf(d0 * inv_std, w0, b0), fmaf(d1 * inv_std, w1, b1))));
    const float2 y1 = __bfloat1622float2(__float22bfloat162_rn(make_float2(fmaf(d2 * inv_std, w2, b2), fmaf(d3 * inv_std, w3, b3))));
    const float2 y2 = __bfloat1622float2(__float22bfloat162_rn(make_float2(fmaf(d4 * inv_std, w4, b4), fmaf(d5 * inv_std, w5, b5))));
    const float2 y3 = __bfloat1622float2(__float22bfloat162_rn(make_float2(fmaf(d6 * inv_std, w6, b6), fmaf(d7 * inv_std, w7, b7))));

    float amax = fmaxf(fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y1.x), fabsf(y1.y))),
                       fmaxf(fmaxf(fabsf(y2.x), fabsf(y2.y)), fmaxf(fabsf(y3.x), fabsf(y3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    uint8_t sf  = 0u;
    float inv_s = 0.0f;
    if (amax > 0.0f) {
        sf = detail_mxfp8::amax_to_ue8m0_div448(amax, inv_s);
    }

    reinterpret_cast<uint2*>(dst_x_e4m3 + static_cast<size_t>(t) * D)[tid] = make_uint2(
        detail_mxfp8::f32x4_to_e4m3x4(y0.x * inv_s, y0.y * inv_s, y1.x * inv_s, y1.y * inv_s),
        detail_mxfp8::f32x4_to_e4m3x4(y2.x * inv_s, y2.y * inv_s, y3.x * inv_s, y3.y * inv_s));

    const uint32_t sf_u = static_cast<uint32_t>(sf);
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xFFFFFFFFu, sf_u, 4) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xFFFFFFFFu, sf01, 8) << 16);
    if ((tid & 15) == 0) {
        const size_t off = mxfp8_scale_offset(t, tid >> 2, K_BLOCKS);
        *reinterpret_cast<uint32_t*>(dst_x_sf + off) = sf03;
    }
}

inline bool launch_layernorm_mxfp8_to_mxfp8_swiz(
    const uint8_t* src_x_e4m3,
    const uint8_t* src_x_sf,
    const __nv_bfloat16* ln_w,
    const __nv_bfloat16* ln_b,
    uint8_t* dst_x_e4m3,
    uint8_t* dst_x_sf,
    int M,
    int M_pad,
    int K,
    int src_row_offset,
    float eps,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0 || !src_x_e4m3 || !src_x_sf || !dst_x_e4m3 || !dst_x_sf) return false;
    const int eff_pad    = (M_pad >= M) ? M_pad : M;
    const int rows_alloc = static_cast<int>(mxfp8_pad128(eff_pad));
    if (K == 3072) {
        layernorm_mxfp8_to_mxfp8_swiz_1pass_kernel<12><<<rows_alloc, 384, 0, stream>>>(
            src_x_e4m3, src_x_sf, ln_w, ln_b, dst_x_e4m3, dst_x_sf, M, eff_pad, src_row_offset, eps);
        return true;
    }
    if (K == 2048) {
        layernorm_mxfp8_to_mxfp8_swiz_1pass_kernel<8><<<rows_alloc, 256, 0, stream>>>(
            src_x_e4m3, src_x_sf, ln_w, ln_b, dst_x_e4m3, dst_x_sf, M, eff_pad, src_row_offset, eps);
        return true;
    }
    if (K == 4096) {
        layernorm_mxfp8_to_mxfp8_swiz_1pass_kernel<16><<<rows_alloc, 512, 0, stream>>>(
            src_x_e4m3, src_x_sf, ln_w, ln_b, dst_x_e4m3, dst_x_sf, M, eff_pad, src_row_offset, eps);
        return true;
    }
    return false;
}

// ============================================================================
// 5b. Single-Pass Fused RMSNorm -> MXFP8 (E4M3 + 128x4 Swizzled UE8M0)
//     y = (x / sqrt(mean(x^2) + eps)) * norm_w  (BF16-rounded -> 0.0000 NLL drift)
//     - Fast 1-pass path (`D = NWARPS * 256`):
//         * K =  768 -> NWARPS =  3 ( 96t, MoE up_proj: 28L x 16384t, skips d_lat_normed_!)
//         * K = 1536 -> NWARPS =  6 (192t, GDP wo)
//         * K = 2048 -> NWARPS =  8 (256t)
//         * K = 3072 -> NWARPS = 12 (384t, trunk hidden dim)
//         * K = 4096 -> NWARPS = 16 (512t)
//       1 CTA per row over `pad128(M_pad)` rows:
//         * 100% coalesced uint4 loads & uint2 E4M3 stores
//         * 100% coalesced 32-bit swizzled UE8M0 scale stores
//         * Zero-pads rows [M..M_pad) data and [M..pad128(M_pad)) scales in 1 launch!
//     - General 2-pass fallback for any `K % 32 == 0`.
// ============================================================================
template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32) rmsnorm_bf16_to_mxfp8_swiz_1pass_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ norm_w,
    uint8_t* __restrict__ dst_x_e4m3,
    uint8_t* __restrict__ dst_x_sf,
    int M,
    int M_pad,
    float eps) {

    constexpr int VEC8     = NWARPS * 32;
    constexpr int D        = VEC8 * 8;
    constexpr int K_BLOCKS = D >> 5; // exact multiple of 4 since D % 256 == 0

    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (t >= M) {
        if (t < M_pad) {
            reinterpret_cast<uint2*>(dst_x_e4m3 + static_cast<size_t>(t) * D)[tid] = make_uint2(0u, 0u);
        }
        if ((tid & 15) == 0) {
            const size_t off = mxfp8_scale_offset(t, tid >> 2, K_BLOCKS);
            *reinterpret_cast<uint32_t*>(dst_x_sf + off) = 0u;
        }
        return;
    }

    const uint4 x4 = chonk::kernels::ld_nc_u4(
        reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * D) + tid);
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.w));

    __shared__ float s_red[NWARPS];
    const float sum_sq = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, fmaf(a1.y, a1.y,
                         fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a3.x, a3.x, a3.y * a3.y)))))));
    const float inv_rms = rsqrtf(
        detail_mxfp8::block_sum_f32<NWARPS>(sum_sq, s_red) / static_cast<float>(D) + eps);

    float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
    float w4 = 1.0f, w5 = 1.0f, w6 = 1.0f, w7 = 1.0f;
    if (norm_w) {
        const uint4 wv = chonk::kernels::ld_nc_u4(reinterpret_cast<const uint4*>(norm_w) + tid);
        const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 fw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        w0 = fw0.x; w1 = fw0.y; w2 = fw1.x; w3 = fw1.y;
        w4 = fw2.x; w5 = fw2.y; w6 = fw3.x; w7 = fw3.y;
    }

    // Round through BF16 to match exact 2-step rmsnorm_bf16_kernel -> MXFP8 (0.0000 NLL drift)
    const float2 y0 = __bfloat1622float2(__float22bfloat162_rn(make_float2(a0.x * inv_rms * w0, a0.y * inv_rms * w1)));
    const float2 y1 = __bfloat1622float2(__float22bfloat162_rn(make_float2(a1.x * inv_rms * w2, a1.y * inv_rms * w3)));
    const float2 y2 = __bfloat1622float2(__float22bfloat162_rn(make_float2(a2.x * inv_rms * w4, a2.y * inv_rms * w5)));
    const float2 y3 = __bfloat1622float2(__float22bfloat162_rn(make_float2(a3.x * inv_rms * w6, a3.y * inv_rms * w7)));

    float amax = fmaxf(fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y1.x), fabsf(y1.y))),
                       fmaxf(fmaxf(fabsf(y2.x), fabsf(y2.y)), fmaxf(fabsf(y3.x), fabsf(y3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    uint8_t sf  = 0u;
    float inv_s = 0.0f;
    if (amax > 0.0f) {
        sf = detail_mxfp8::amax_to_ue8m0_div448(amax, inv_s);
    }

    reinterpret_cast<uint2*>(dst_x_e4m3 + static_cast<size_t>(t) * D)[tid] = make_uint2(
        detail_mxfp8::f32x4_to_e4m3x4(y0.x * inv_s, y0.y * inv_s, y1.x * inv_s, y1.y * inv_s),
        detail_mxfp8::f32x4_to_e4m3x4(y2.x * inv_s, y2.y * inv_s, y3.x * inv_s, y3.y * inv_s));

    const uint32_t sf_u = static_cast<uint32_t>(sf);
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xFFFFFFFFu, sf_u, 4) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xFFFFFFFFu, sf01, 8) << 16);
    if ((tid & 15) == 0) {
        const size_t off = mxfp8_scale_offset(t, tid >> 2, K_BLOCKS);
        *reinterpret_cast<uint32_t*>(dst_x_sf + off) = sf03;
    }
}

__global__ void __launch_bounds__(256) rmsnorm_bf16_to_mxfp8_swiz_2pass_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ norm_w,
    uint8_t* __restrict__ dst_x_e4m3,
    uint8_t* __restrict__ dst_x_sf,
    int M,
    int M_pad,
    int K,
    float eps) {

    const int t               = static_cast<int>(blockIdx.x);
    const int tid             = static_cast<int>(threadIdx.x);
    const int warp            = tid >> 5;
    const int lane            = tid & 31;
    const int k_blocks        = K >> 5;
    const int k_blocks_padded = static_cast<int>(mxfp8_pad4(k_blocks));
    const int k_tiles         = k_blocks_padded >> 2;

    if (t >= M) {
        if (t < M_pad) {
            uint8_t* row_out = dst_x_e4m3 + static_cast<size_t>(t) * K;
            for (int i = tid; i < K; i += 256) {
                row_out[i] = 0u;
            }
        }
        for (int kt = tid; kt < k_tiles; kt += 256) {
            const size_t off = mxfp8_scale_offset(t, kt << 2, k_blocks_padded);
            *reinterpret_cast<uint32_t*>(dst_x_sf + off) = 0u;
        }
        return;
    }

    __shared__ float   s_red[8];
    __shared__ uint8_t s_sf[8];

    const __nv_bfloat16* row_in = X + static_cast<size_t>(t) * K;

    float sum_sq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        const float v = __bfloat162float(row_in[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float inv_rms = rsqrtf(
        detail_mxfp8::block_sum_f32<8>(sum_sq, s_red) / static_cast<float>(K) + eps);

    uint8_t* row_out = dst_x_e4m3 + static_cast<size_t>(t) * K;
    for (int blk0 = 0; blk0 < k_blocks_padded; blk0 += 8) {
        const int blk = blk0 + warp;
        uint8_t sf = 0u;
        if (blk < k_blocks) {
            const int col  = blk * 32 + lane;
            const float gw = norm_w ? __bfloat162float(norm_w[col]) : 1.0f;
            const float yf = __bfloat162float(__float2bfloat16_rn(
                __bfloat162float(row_in[col]) * inv_rms * gw));

            float amax = fabsf(yf);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            float inv_s = 0.0f;
            if (amax > 0.0f) {
                sf = detail_mxfp8::amax_to_ue8m0_div448(amax, inv_s);
            }
            uint16_t qpair;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(qpair) : "f"(yf * inv_s), "f"(0.0f));
            row_out[col] = static_cast<uint8_t>(qpair & 0xFFu);
        }
        if (lane == 0) s_sf[warp] = sf;
        __syncthreads();
        if (tid < 2) {
            const int kt = (blk0 >> 2) + tid;
            if (kt < k_tiles) {
                const int b = tid * 4;
                const uint32_t packed =
                    static_cast<uint32_t>(s_sf[b + 0]) |
                    (static_cast<uint32_t>(s_sf[b + 1]) << 8) |
                    (static_cast<uint32_t>(s_sf[b + 2]) << 16) |
                    (static_cast<uint32_t>(s_sf[b + 3]) << 24);
                const size_t off = mxfp8_scale_offset(t, kt << 2, k_blocks_padded);
                *reinterpret_cast<uint32_t*>(dst_x_sf + off) = packed;
            }
        }
        __syncthreads();
    }
}

inline void launch_rmsnorm_bf16_to_mxfp8_swiz(
    const __nv_bfloat16* X,
    const __nv_bfloat16* norm_w,
    uint8_t* dst_x_e4m3,
    uint8_t* dst_x_sf,
    int M,
    int M_pad,
    int K,
    float eps,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    const int eff_pad    = (M_pad >= M) ? M_pad : M;
    const int rows_alloc = static_cast<int>(mxfp8_pad128(eff_pad));
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(X) |
           reinterpret_cast<uintptr_t>(norm_w) |
           reinterpret_cast<uintptr_t>(dst_x_e4m3)) & 15u) == 0u);
    if (aligned16 && K == 768) {
        rmsnorm_bf16_to_mxfp8_swiz_1pass_kernel<3><<<rows_alloc, 96, 0, stream>>>(
            X, norm_w, dst_x_e4m3, dst_x_sf, M, eff_pad, eps);
    } else if (aligned16 && K == 1536) {
        rmsnorm_bf16_to_mxfp8_swiz_1pass_kernel<6><<<rows_alloc, 192, 0, stream>>>(
            X, norm_w, dst_x_e4m3, dst_x_sf, M, eff_pad, eps);
    } else if (aligned16 && K == 2048) {
        rmsnorm_bf16_to_mxfp8_swiz_1pass_kernel<8><<<rows_alloc, 256, 0, stream>>>(
            X, norm_w, dst_x_e4m3, dst_x_sf, M, eff_pad, eps);
    } else if (aligned16 && K == 3072) {
        rmsnorm_bf16_to_mxfp8_swiz_1pass_kernel<12><<<rows_alloc, 384, 0, stream>>>(
            X, norm_w, dst_x_e4m3, dst_x_sf, M, eff_pad, eps);
    } else if (aligned16 && K == 4096) {
        rmsnorm_bf16_to_mxfp8_swiz_1pass_kernel<16><<<rows_alloc, 512, 0, stream>>>(
            X, norm_w, dst_x_e4m3, dst_x_sf, M, eff_pad, eps);
    } else {
        rmsnorm_bf16_to_mxfp8_swiz_2pass_kernel<<<rows_alloc, 256, 0, stream>>>(
            X, norm_w, dst_x_e4m3, dst_x_sf, M, eff_pad, K, eps);
    }
}

// ============================================================================
// 6. Self-Contained `CublasLtMxfp8Context` (Zero Per-Call Allocation!)
//    Computes row-major Y_bf16[M_pad, N] = X_mxfp8[M_pad, K] @ W_mxfp8[N, K]^T
//    via Blackwell native CUDA 13.0 MXFP8 Tensor Cores:
//      `cublasLtMatmul` (CUDA_R_8F_E4M3 x CUDA_R_8F_E4M3 -> CUDA_R_16BF,
//                        CUBLAS_COMPUTE_32F, VEC32_UE8M0 block-32 scales,
//                        CUBLASLT_POINTER_MODE_HOST alpha = 1.0f, beta = 0.0f)
// ============================================================================
class CublasLtMxfp8Context {
public:
    CublasLtMxfp8Context() = default;
    ~CublasLtMxfp8Context() { destroy(); }

    CublasLtMxfp8Context(const CublasLtMxfp8Context&) = delete;
    CublasLtMxfp8Context& operator=(const CublasLtMxfp8Context&) = delete;

    bool init(int max_M = kMxfp8DefaultMaxM,
              int max_N = kMxfp8DefaultMaxN,
              int max_K = kMxfp8DefaultMaxK,
              size_t ws_bytes = kMxfp8DefaultWorkspace) {
        if (initialized_) return true;
        if (max_M <= 0 || max_N <= 0 || max_K <= 0) return false;

        if (cublasLtCreate(&handle_) != CUBLAS_STATUS_SUCCESS) {
            handle_ = nullptr;
            return false;
        }
        max_M_           = max_M;
        max_N_           = max_N;
        max_K_           = max_K;
        workspace_bytes_ = ws_bytes;

        if (cudaMalloc(&d_workspace_, workspace_bytes_) != cudaSuccess) {
            destroy();
            return false;
        }
        if (!ensure_w_sf_cap(max_N_, max_K_) || !ensure_x_sf_cap(max_M_, max_K_)) {
            destroy();
            return false;
        }
        for (int i = 0; i < 4; ++i) {
            if (cudaEventCreate(&autotune_ev_[i]) != cudaSuccess) {
                autotune_ev_[i] = nullptr;
            }
        }
        clocks_warmed_ = false;
        initialized_   = true;
        return true;
    }

    void destroy() {
        for (int i = 0; i < 4; ++i) {
            if (autotune_ev_[i]) {
                cudaEventDestroy(autotune_ev_[i]);
                autotune_ev_[i] = nullptr;
            }
        }
        clocks_warmed_ = false;
        for (auto& kv : plan_cache_) {
            CachedPlan& p = kv.second;
            if (p.a_desc)  cublasLtMatrixLayoutDestroy(p.a_desc);
            if (p.b_desc)  cublasLtMatrixLayoutDestroy(p.b_desc);
            if (p.c_desc)  cublasLtMatrixLayoutDestroy(p.c_desc);
            if (p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
        }
        plan_cache_.clear();
        algo_cache_.clear();
        if (d_w_sf_swiz_)       { cudaFree(d_w_sf_swiz_);       d_w_sf_swiz_ = nullptr; }
        if (d_x_sf_swiz_)       { cudaFree(d_x_sf_swiz_);       d_x_sf_swiz_ = nullptr; }
        if (d_x_e4m3_fallback_) { cudaFree(d_x_e4m3_fallback_); d_x_e4m3_fallback_ = nullptr; }
        if (d_workspace_)       { cudaFree(d_workspace_);       d_workspace_ = nullptr; }
        if (handle_)            { cublasLtDestroy(handle_);     handle_ = nullptr; }
        w_sf_cap_          = 0;
        x_sf_cap_          = 0;
        x_e4m3_fallback_cap_ = 0;
        workspace_bytes_   = 0;
        max_M_             = 0;
        max_N_             = 0;
        max_K_             = 0;
        initialized_       = false;
    }

    bool is_initialized() const { return initialized_; }

    bool can_run(int M, int N, int K) const {
        return initialized_ &&
               M >= 16 && N >= 16 && K >= 32 &&
               ((M & 15) == 0) && ((N & 15) == 0) && ((K & 31) == 0) &&
               M <= max_M_ && N <= max_N_ && K <= max_K_;
    }

    void set_autotune_enabled(bool en) { autotune_enabled_ = en; }
    bool autotune_enabled() const { return autotune_enabled_; }

    // Exposed so fused WideResid / external producers can write 128x4 swizzled X scales
    // directly into `d_x_sf_swiz_` and call `gemm_mxfp8_to_bf16(..., reuse_x = true)`.
    uint8_t* x_sf_swiz_buf() const { return d_x_sf_swiz_; }
    size_t   x_sf_swiz_cap() const { return x_sf_cap_; }
    bool     ensure_x_sf_capacity(int M, int K) { return ensure_x_sf_cap(M, K); }
    uint8_t* w_sf_swiz_buf() const { return d_w_sf_swiz_; }

    // ------------------------------------------------------------------------
    // Startup Boost-Clock-Settled Autotuning for All Key NemoChonk FP8 Shapes
    //   Pass existing engine scratch buffers (`scratch_x`, `scratch_y`, `scratch_w`)
    //   so ZERO extra VRAM is allocated! Any shape exceeding a supplied buffer
    //   capacity (or `max_prewarm_M` / `can_run`) is cleanly skipped.
    // ------------------------------------------------------------------------
    void prewarm_common_shapes(
        uint8_t* scratch_x,
        __nv_bfloat16* scratch_y,
        const uint8_t* scratch_w,
        cudaStream_t stream,
        size_t scratch_x_bytes = 0,
        size_t scratch_y_elems = 0,
        size_t scratch_w_bytes = 0,
        int max_prewarm_M = 32768) {
        if (!initialized_ || !autotune_enabled_) return;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess ||
            cap_st != cudaStreamCaptureStatusNone) {
            return;
        }

        // First entry is beefy (3072x4096 @ M=4096) so initial boost-clock ramp settles solidly!
        static constexpr struct { int N, K; } kNK[] = {
            { 3072,  4096}, // Shared w2 / DSA wo
            { 4096,  3072}, // Shared w1 (top-4 FP8) / DSA shared Q
            { 3072,  1536}, // GDP wo (24 * 64 = 1536)
            { 1536,  3072}, // 1536x3072 prefill tile shape
            {  768,  3072}, // MoE latent down
            { 3072,   768}, // MoE latent up
            { 4608,  3072}, // DSA fused QKV / wq_b
            {  512,  3072}, // DSA / indexer / latent
            {  128,  3072}, // V11 DSA idx_wk MXFP8 reuse_x
            {   16,  3072}, // V11 DSA idx_weights_proj (4->16 padded) MXFP8 reuse_x
            {12288,  3072}, // Dense w1
            { 3072, 12288}, // Dense w2
        };
        // V11 Boost-Locked Order: tune Large-M (8192/16384/32768/4096) shapes FIRST while GB10
        // is at settled peak boost clock before smaller buckets (1024..64) can let P-state droop!
        static constexpr int kMBuckets[] = {8192, 16384, 32768, 4096, 2048, 1024, 512, 256, 128};

        // Determine maximum needed scratch sizes if any caller pointer is null
        const int eff_max_m = (max_prewarm_M < max_M_) ? max_prewarm_M : max_M_;
        size_t need_x = 0, need_y = 0, need_w = 0;
        for (int mb : kMBuckets) {
            if (mb > eff_max_m) continue;
            for (const auto& nk : kNK) {
                if (!can_run(mb, nk.N, nk.K)) continue;
                const size_t xb = static_cast<size_t>(mb) * static_cast<size_t>(nk.K);
                const size_t ye = static_cast<size_t>(mb) * static_cast<size_t>(nk.N);
                const size_t wb = static_cast<size_t>(nk.N) * static_cast<size_t>(nk.K);
                if (xb > need_x) need_x = xb;
                if (ye > need_y) need_y = ye;
                if (wb > need_w) need_w = wb;
            }
        }
        if (need_x == 0 || need_y == 0 || need_w == 0) return;

        uint8_t*       tmp_x = nullptr;
        __nv_bfloat16* tmp_y = nullptr;
        uint8_t*       tmp_w = nullptr;

        uint8_t* x_ptr = scratch_x;
        size_t   x_cap = scratch_x_bytes;
        if (!x_ptr) {
            const size_t x_fallbacks[] = {
                need_x,
                32768ULL * 4096ULL,
                8192ULL  * 12288ULL,
                4096ULL  * 12288ULL,
            };
            for (size_t try_x : x_fallbacks) {
                if (try_x > need_x) try_x = need_x;
                if (try_x == 0) continue;
                if (cudaMalloc(&tmp_x, try_x) == cudaSuccess) {
                    x_ptr = tmp_x;
                    x_cap = try_x;
                    cudaMemsetAsync(tmp_x, 0x38, try_x, stream); // E4M3 +1.0
                    break;
                }
            }
            if (!x_ptr) return;
        }

        __nv_bfloat16* y_ptr = scratch_y;
        size_t         y_cap = scratch_y_elems;
        if (!y_ptr) {
            const size_t y_fallbacks[] = {
                need_y,
                32768ULL * 4608ULL,
                8192ULL  * 12288ULL,
                4096ULL  * 12288ULL,
            };
            for (size_t try_y : y_fallbacks) {
                if (try_y > need_y) try_y = need_y;
                if (try_y == 0) continue;
                if (cudaMalloc(&tmp_y, try_y * sizeof(__nv_bfloat16)) == cudaSuccess) {
                    y_ptr = tmp_y;
                    y_cap = try_y;
                    break;
                }
            }
            if (!y_ptr) {
                if (tmp_x) cudaFree(tmp_x);
                return;
            }
        }

        const uint8_t* w_ptr = scratch_w;
        size_t         w_cap = scratch_w_bytes;
        if (!w_ptr) {
            if (cudaMalloc(&tmp_w, need_w) != cudaSuccess) {
                if (tmp_x) cudaFree(tmp_x);
                if (tmp_y) cudaFree(tmp_y);
                return;
            }
            w_ptr = tmp_w;
            w_cap = need_w;
            cudaMemsetAsync(tmp_w, 0x38, need_w, stream); // E4M3 +1.0
        }

        // Fill scale scratch with UE8M0 0x7F (= 2^0 = 1.0f) so epilogue outputs stay finite
        cudaMemsetAsync(d_w_sf_swiz_, 0x7F, w_sf_cap_, stream);
        cudaMemsetAsync(d_x_sf_swiz_, 0x7F, x_sf_cap_, stream);
        if (scratch_x != nullptr) {
            const size_t fill_x = (x_cap > 0 && x_cap < need_x) ? x_cap : need_x;
            cudaMemsetAsync(scratch_x, 0x38, fill_x, stream);
        }

        // V12 Cold-W Ring (>= 48 MiB, up to 96 MiB): rotates W across >= 2-3 distinct offsets
        // exceeding GB10's 24 MiB L2 so DRAM streaming matches real multi-layer prefill! Freed right after prewarm.
        static constexpr size_t kColdRingTries[] = {
            96ULL * 1024ULL * 1024ULL,
            64ULL * 1024ULL * 1024ULL,
            48ULL * 1024ULL * 1024ULL,
        };
        uint8_t* tmp_w_ring   = nullptr;
        size_t   w_ring_bytes = 0;
        for (size_t try_b : kColdRingTries) {
            if (cudaMalloc(&tmp_w_ring, try_b) == cudaSuccess) {
                w_ring_bytes = try_b;
                cudaMemsetAsync(tmp_w_ring, 0x38, w_ring_bytes, stream); // E4M3 +1.0
                break;
            }
        }
        cold_w_ring_        = tmp_w_ring;
        cold_w_ring_bytes_  = w_ring_bytes;
        cold_w_ring_cursor_ = 0;

        for (int mb : kMBuckets) {
            if (mb > eff_max_m) continue;
            for (const auto& nk : kNK) {
                if (!can_run(mb, nk.N, nk.K)) continue;
                const size_t xb = static_cast<size_t>(mb) * static_cast<size_t>(nk.K);
                const size_t ye = static_cast<size_t>(mb) * static_cast<size_t>(nk.N);
                const size_t wb = static_cast<size_t>(nk.N) * static_cast<size_t>(nk.K);
                if (x_cap > 0 && xb > x_cap) continue;
                if (y_cap > 0 && ye > y_cap) continue;
                if (w_cap > 0 && wb > w_cap) continue;
                (void)get_or_create_plan(
                    mb, nk.N, nk.K, nk.N,
                    d_w_sf_swiz_, d_x_sf_swiz_,
                    w_ptr, x_ptr, y_ptr, stream,
                    /*out_f32=*/false, /*force_tune=*/true);
            }
        }
        // V11 Zero-Cold-Start: Prewarm exact DSA sparse-tail shapes (`T_sparse = T - 2048` when kv_pos == 0)
        // for T = 8192 (6144), T = 16384 (14336), and T = 32768 (30720) so Trial 1 hits plan_cache_ directly
        // even if cublasLtMatmulAlgoCheck rejects the power-of-2 bucket algo on non-power-of-2 M!
        static constexpr struct { int M, N, K; } kDsaSparseTailShapes[] = {
            { 6144, 512, 3072}, // DSA idx_wq_b at T=8192, kv_pos=0
            { 6144,  16, 3072}, // DSA idx_w    at T=8192, kv_pos=0
            {14336, 512, 3072}, // DSA idx_wq_b at T=16384, kv_pos=0
            {14336,  16, 3072}, // DSA idx_w    at T=16384, kv_pos=0
            {30720, 512, 3072}, // DSA idx_wq_b at T=32768, kv_pos=0
            {30720,  16, 3072}, // DSA idx_w    at T=32768, kv_pos=0
        };
        for (const auto& s : kDsaSparseTailShapes) {
            if (s.M > eff_max_m || !can_run(s.M, s.N, s.K)) continue;
            const size_t xb = static_cast<size_t>(s.M) * static_cast<size_t>(s.K);
            const size_t ye = static_cast<size_t>(s.M) * static_cast<size_t>(s.N);
            const size_t wb = static_cast<size_t>(s.N) * static_cast<size_t>(s.K);
            if (x_cap > 0 && xb > x_cap) continue;
            if (y_cap > 0 && ye > y_cap) continue;
            if (w_cap > 0 && wb > w_cap) continue;
            (void)get_or_create_plan(
                s.M, s.N, s.K, s.N,
                d_w_sf_swiz_, d_x_sf_swiz_,
                w_ptr, x_ptr, y_ptr, stream,
                /*out_f32=*/false, /*force_tune=*/true);
        }
        // Prewarm M=64 for ALL tiled-tail BF16-out shapes reachable at sub_M <= 64 (non-power-of-2 / chat-template prompts!):
        static constexpr struct { int N, K; } kTail64NK[] = {
            { 3072,  4096}, // Shared w2 / DSA wo 4K tile tail
            { 4096,  3072}, // Shared w1 tile_4k_reuse tail
            {  768,  3072}, // MoE down_proj router tile tail
            { 3072,   768}, // MoE up_proj L2 tile tail
            {  512,  3072}, // DSA idx_wq_b sparse tail
            {  128,  3072}, // DSA idx_wk tail
            {   16,  3072}, // DSA idx_w sparse tail
            { 3072,  1536}, // GDP wo tail
            { 4608,  3072}, // DSA fused QKV / wq_b tail
            {12288,  3072}, // Dense w1 tail
            { 3072, 12288}, // Dense w2 tail
        };
        if (64 <= eff_max_m) {
            for (const auto& nk : kTail64NK) {
                if (!can_run(64, nk.N, nk.K)) continue;
                const size_t xb = 64ULL * static_cast<size_t>(nk.K);
                const size_t ye = 64ULL * static_cast<size_t>(nk.N);
                const size_t wb = static_cast<size_t>(nk.N) * static_cast<size_t>(nk.K);
                if (x_cap > 0 && xb > x_cap) continue;
                if (y_cap > 0 && ye > y_cap) continue;
                if (w_cap > 0 && wb > w_cap) continue;
                (void)get_or_create_plan(
                    64, nk.N, nk.K, nk.N,
                    d_w_sf_swiz_, d_x_sf_swiz_,
                    w_ptr, x_ptr, y_ptr, stream,
                    /*out_f32=*/false, /*force_tune=*/true);
            }
        }
        // V10.7/V11: Also prewarm FP32-output MoE router plans (N=512, K=3072, kRouterTile=8192/4096/2048 + tails)
        static constexpr int kRouterF32MBuckets[] = {8192, 4096, 2048, 1024, 512, 256, 128, 64};
        for (int rmb : kRouterF32MBuckets) {
            if (rmb > eff_max_m || !can_run(rmb, 512, 3072)) continue;
            const size_t r_xb = static_cast<size_t>(rmb) * 3072ULL;
            const size_t r_ye = static_cast<size_t>(rmb) * 512ULL * 2ULL; // FP32 = 2x BF16 elements
            const size_t r_wb = 512ULL * 3072ULL;
            if (x_cap > 0 && r_xb > x_cap) continue;
            if (y_cap > 0 && r_ye > y_cap) continue;
            if (w_cap > 0 && r_wb > w_cap) continue;
            (void)get_or_create_plan(
                rmb, 512, 3072, 512,
                d_w_sf_swiz_, d_x_sf_swiz_,
                w_ptr, x_ptr, y_ptr, stream,
                /*out_f32=*/true, /*force_tune=*/true);
        }

        cold_w_ring_        = nullptr;
        cold_w_ring_bytes_  = 0;
        cold_w_ring_cursor_ = 0;
        lt_save_tune_cache();
        if (tmp_x || tmp_y || tmp_w || tmp_w_ring) {
            cudaStreamSynchronize(stream);
            if (tmp_x)      cudaFree(tmp_x);
            if (tmp_y)      cudaFree(tmp_y);
            if (tmp_w)      cudaFree(tmp_w);
            if (tmp_w_ring) cudaFree(tmp_w_ring);
        }
    }

    // Convenience overload allocating temporary scratch for up to `max_prewarm_M`
    void prewarm_common_shapes(cudaStream_t stream, int max_prewarm_M = 4096) {
        prewarm_common_shapes(nullptr, nullptr, nullptr, stream, 0, 0, 0, max_prewarm_M);
    }

    // ------------------------------------------------------------------------
    // Public GEMM Entry Points (Zero Per-Call Allocation!)
    //   All accept caller-provided `d_x_e4m3_buf` (e.g. `d_qmma_x_e4m3_`);
    //   if null (and !reuse_x), transparently falls back to lazy internal buffer.
    //   Optional `w_sf_preswiz != nullptr` passes load-time pre-swizzled 128x4
    //   UE8M0 weight scales directly to `cublasLtMatmul`, skipping
    //   `launch_swizzle_mxfp8_wsf` completely!
    // ------------------------------------------------------------------------
    cublasStatus_t gemm_mxfp8_to_bf16(
        const uint8_t* W_fp8,
        const uint8_t* W_sf_row,
        const __nv_bfloat16* X_bf16,
        uint8_t* d_x_e4m3_buf,
        __nv_bfloat16* Y_bf16,
        int M,
        int M_pad,
        int N,
        int K,
        cudaStream_t stream,
        bool reuse_x = false,
        const uint8_t* d_x_sf_swiz_ext = nullptr,
        const uint8_t* w_sf_preswiz = nullptr) {

        if (M <= 0 || !W_fp8 || (!W_sf_row && !w_sf_preswiz) || !Y_bf16) return CUBLAS_STATUS_INVALID_VALUE;
        const int chunk_m = mxfp8_chunk_m();
        if (!reuse_x && chunk_m > 0 && M > chunk_m) {
            if (!X_bf16) return CUBLAS_STATUS_INVALID_VALUE;
            for (int off = 0; off < M; off += chunk_m) {
                const int sub_M = std::min(chunk_m, M - off);
                const int sub_pad = (sub_M + 15) & ~15;
                if (!can_run(sub_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
            }
            for (int off = 0; off < M; off += chunk_m) {
                const int sub_M = std::min(chunk_m, M - off);
                const int sub_pad = (sub_M + 15) & ~15;
                cublasStatus_t st = gemm_mxfp8_to_bf16(
                    W_fp8, W_sf_row,
                    X_bf16 + static_cast<size_t>(off) * K, d_x_e4m3_buf,
                    Y_bf16 + static_cast<size_t>(off) * N,
                    sub_M, sub_pad, N, K, stream, false, nullptr, w_sf_preswiz);
                if (st != CUBLAS_STATUS_SUCCESS) return st;
            }
            return CUBLAS_STATUS_SUCCESS;
        }
        const int eff_pad = (M_pad >= M) ? M_pad : ((M + 15) & ~15);
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;

        uint8_t* x_e4m3 = d_x_e4m3_buf;
        if (!x_e4m3) {
            if (reuse_x && !d_x_e4m3_fallback_) return CUBLAS_STATUS_INVALID_VALUE;
            if (!ensure_x_e4m3_fallback(eff_pad, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            x_e4m3 = d_x_e4m3_fallback_;
        }

        const uint8_t* x_sf_ptr = nullptr;
        if (!reuse_x) {
            if (!X_bf16) return CUBLAS_STATUS_INVALID_VALUE;
            if (!ensure_x_sf_cap(eff_pad, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            launch_quant_bf16_to_mxfp8_swiz<false>(
                X_bf16, x_e4m3, d_x_sf_swiz_, M, eff_pad, K, 0.0f, stream);
            x_sf_ptr = d_x_sf_swiz_;
        } else {
            x_sf_ptr = (d_x_sf_swiz_ext != nullptr) ? d_x_sf_swiz_ext : d_x_sf_swiz_;
            if (!x_sf_ptr) return CUBLAS_STATUS_INVALID_VALUE;
        }

        const uint8_t* w_sf_ptr = w_sf_preswiz;
        if (!w_sf_ptr) {
            if (!ensure_w_sf_cap(N, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            launch_swizzle_mxfp8_wsf(W_sf_row, d_w_sf_swiz_, N, K, stream);
            w_sf_ptr = d_w_sf_swiz_;
        }
        return run_single_matmul(
            W_fp8, w_sf_ptr, x_e4m3, x_sf_ptr, Y_bf16, eff_pad, N, K, N, stream);
    }

    cublasStatus_t gemm_mxfp8_after_clamped_relu2_to_bf16(
        const uint8_t* W_fp8,
        const uint8_t* W_sf_row,
        const __nv_bfloat16* X_bf16,
        uint8_t* d_x_e4m3_buf,
        __nv_bfloat16* Y_bf16,
        int M,
        int M_pad,
        int N,
        int K,
        float clamp_scale,
        cudaStream_t stream,
        const uint8_t* w_sf_preswiz = nullptr) {

        if (M <= 0 || !W_fp8 || (!W_sf_row && !w_sf_preswiz) || !X_bf16 || !Y_bf16) return CUBLAS_STATUS_INVALID_VALUE;
        const int chunk_m = mxfp8_chunk_m();
        if (chunk_m > 0 && M > chunk_m) {
            for (int off = 0; off < M; off += chunk_m) {
                const int sub_M = std::min(chunk_m, M - off);
                const int sub_pad = (sub_M + 15) & ~15;
                if (!can_run(sub_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
            }
            for (int off = 0; off < M; off += chunk_m) {
                const int sub_M = std::min(chunk_m, M - off);
                const int sub_pad = (sub_M + 15) & ~15;
                cublasStatus_t st = gemm_mxfp8_after_clamped_relu2_to_bf16(
                    W_fp8, W_sf_row,
                    X_bf16 + static_cast<size_t>(off) * K, d_x_e4m3_buf,
                    Y_bf16 + static_cast<size_t>(off) * N,
                    sub_M, sub_pad, N, K, clamp_scale, stream, w_sf_preswiz);
                if (st != CUBLAS_STATUS_SUCCESS) return st;
            }
            return CUBLAS_STATUS_SUCCESS;
        }
        const int eff_pad = (M_pad >= M) ? M_pad : ((M + 15) & ~15);
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!ensure_x_sf_cap(eff_pad, K)) {
            return CUBLAS_STATUS_ALLOC_FAILED;
        }

        uint8_t* x_e4m3 = d_x_e4m3_buf;
        if (!x_e4m3) {
            if (!ensure_x_e4m3_fallback(eff_pad, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            x_e4m3 = d_x_e4m3_fallback_;
        }

        launch_quant_bf16_to_mxfp8_swiz<true>(
            X_bf16, x_e4m3, d_x_sf_swiz_, M, eff_pad, K, clamp_scale, stream);
        const uint8_t* w_sf_ptr = w_sf_preswiz;
        if (!w_sf_ptr) {
            if (!ensure_w_sf_cap(N, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            launch_swizzle_mxfp8_wsf(W_sf_row, d_w_sf_swiz_, N, K, stream);
            w_sf_ptr = d_w_sf_swiz_;
        }
        return run_single_matmul(
            W_fp8, w_sf_ptr, x_e4m3, d_x_sf_swiz_, Y_bf16, eff_pad, N, K, N, stream);
    }

    cublasStatus_t gemm_mxfp8_after_layernorm_to_bf16(
        const uint8_t* W_fp8,
        const uint8_t* W_sf_row,
        const __nv_bfloat16* X_bf16,
        const __nv_bfloat16* ln_w,
        const __nv_bfloat16* ln_b,
        float eps,
        uint8_t* d_x_e4m3_buf,
        __nv_bfloat16* Y_bf16,
        int M,
        int M_pad,
        int N,
        int K,
        cudaStream_t stream,
        const uint8_t* w_sf_preswiz = nullptr) {

        if (M <= 0 || !W_fp8 || (!W_sf_row && !w_sf_preswiz) || !X_bf16 || !Y_bf16) return CUBLAS_STATUS_INVALID_VALUE;
        const int chunk_m = mxfp8_chunk_m();
        if (chunk_m > 0 && M > chunk_m) {
            for (int off = 0; off < M; off += chunk_m) {
                const int sub_M = std::min(chunk_m, M - off);
                const int sub_pad = (sub_M + 15) & ~15;
                if (!can_run(sub_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
            }
            for (int off = 0; off < M; off += chunk_m) {
                const int sub_M = std::min(chunk_m, M - off);
                const int sub_pad = (sub_M + 15) & ~15;
                cublasStatus_t st = gemm_mxfp8_after_layernorm_to_bf16(
                    W_fp8, W_sf_row,
                    X_bf16 + static_cast<size_t>(off) * K, ln_w, ln_b, eps,
                    d_x_e4m3_buf, Y_bf16 + static_cast<size_t>(off) * N,
                    sub_M, sub_pad, N, K, stream, w_sf_preswiz);
                if (st != CUBLAS_STATUS_SUCCESS) return st;
            }
            return CUBLAS_STATUS_SUCCESS;
        }
        const int eff_pad = (M_pad >= M) ? M_pad : ((M + 15) & ~15);
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!ensure_x_sf_cap(eff_pad, K)) {
            return CUBLAS_STATUS_ALLOC_FAILED;
        }

        uint8_t* x_e4m3 = d_x_e4m3_buf;
        if (!x_e4m3) {
            if (!ensure_x_e4m3_fallback(eff_pad, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            x_e4m3 = d_x_e4m3_fallback_;
        }

        launch_layernorm_bf16_to_mxfp8_swiz(
            X_bf16, ln_w, ln_b, x_e4m3, d_x_sf_swiz_, M, eff_pad, K, eps, stream);
        const uint8_t* w_sf_ptr = w_sf_preswiz;
        if (!w_sf_ptr) {
            if (!ensure_w_sf_cap(N, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            launch_swizzle_mxfp8_wsf(W_sf_row, d_w_sf_swiz_, N, K, stream);
            w_sf_ptr = d_w_sf_swiz_;
        }
        return run_single_matmul(
            W_fp8, w_sf_ptr, x_e4m3, d_x_sf_swiz_, Y_bf16, eff_pad, N, K, N, stream);
    }

    // V11 Fused MXFP8-in -> LayerNorm -> MXFP8-out + Native cublasLtMatmul (disjoint dst_e4m3/dst_sf -> 0 aliasing!)
    cublasStatus_t gemm_mxfp8_after_layernorm_mxfp8_to_bf16(
        const uint8_t* W_fp8,
        const uint8_t* W_sf_row,
        const uint8_t* src_x_e4m3,
        const uint8_t* src_x_sf,
        int src_row_offset,
        const __nv_bfloat16* ln_w,
        const __nv_bfloat16* ln_b,
        float eps,
        uint8_t* dst_x_e4m3,
        uint8_t* dst_x_sf,
        __nv_bfloat16* Y_bf16,
        int M,
        int M_pad,
        int N,
        int K,
        cudaStream_t stream,
        const uint8_t* w_sf_preswiz = nullptr) {

        if (M <= 0 || !W_fp8 || (!W_sf_row && !w_sf_preswiz) || !src_x_e4m3 || !src_x_sf ||
            !dst_x_e4m3 || !dst_x_sf || !Y_bf16) {
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        const int eff_pad = (M_pad >= M) ? M_pad : ((M + 15) & ~15);
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!launch_layernorm_mxfp8_to_mxfp8_swiz(
                src_x_e4m3, src_x_sf, ln_w, ln_b, dst_x_e4m3, dst_x_sf,
                M, eff_pad, K, src_row_offset, eps, stream)) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        const uint8_t* w_sf_ptr = w_sf_preswiz;
        if (!w_sf_ptr) {
            if (!ensure_w_sf_cap(N, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            launch_swizzle_mxfp8_wsf(W_sf_row, d_w_sf_swiz_, N, K, stream);
            w_sf_ptr = d_w_sf_swiz_;
        }
        return run_single_matmul(
            W_fp8, w_sf_ptr, dst_x_e4m3, dst_x_sf, Y_bf16, eff_pad, N, K, N, stream);
    }

    // 1-Pass Fused RMSNorm -> 128x4 Swizzled MXFP8 + Native CUDA 13 cublasLtMatmul!
    // Eliminates 28 x (write + read) of `d_lat_normed_` BF16 on MoE `up_proj` (K=768).
    cublasStatus_t gemm_mxfp8_after_rmsnorm_to_bf16(
        const uint8_t* W_fp8,
        const uint8_t* W_sf_row,
        const __nv_bfloat16* X_bf16,
        const __nv_bfloat16* norm_w,
        float eps,
        uint8_t* d_x_e4m3_buf,
        __nv_bfloat16* Y_bf16,
        int M,
        int M_pad,
        int N,
        int K,
        cudaStream_t stream,
        const uint8_t* w_sf_preswiz = nullptr) {

        if (M <= 0 || !W_fp8 || (!W_sf_row && !w_sf_preswiz) || !X_bf16 || !Y_bf16) return CUBLAS_STATUS_INVALID_VALUE;
        const int chunk_m = mxfp8_chunk_m();
        if (chunk_m > 0 && M > chunk_m) {
            for (int off = 0; off < M; off += chunk_m) {
                const int sub_M = std::min(chunk_m, M - off);
                const int sub_pad = (sub_M + 15) & ~15;
                if (!can_run(sub_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
            }
            for (int off = 0; off < M; off += chunk_m) {
                const int sub_M = std::min(chunk_m, M - off);
                const int sub_pad = (sub_M + 15) & ~15;
                cublasStatus_t st = gemm_mxfp8_after_rmsnorm_to_bf16(
                    W_fp8, W_sf_row,
                    X_bf16 + static_cast<size_t>(off) * K, norm_w, eps,
                    d_x_e4m3_buf, Y_bf16 + static_cast<size_t>(off) * N,
                    sub_M, sub_pad, N, K, stream, w_sf_preswiz);
                if (st != CUBLAS_STATUS_SUCCESS) return st;
            }
            return CUBLAS_STATUS_SUCCESS;
        }
        const int eff_pad = (M_pad >= M) ? M_pad : ((M + 15) & ~15);
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!ensure_x_sf_cap(eff_pad, K)) {
            return CUBLAS_STATUS_ALLOC_FAILED;
        }

        uint8_t* x_e4m3 = d_x_e4m3_buf;
        if (!x_e4m3) {
            if (!ensure_x_e4m3_fallback(eff_pad, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            x_e4m3 = d_x_e4m3_fallback_;
        }

        launch_rmsnorm_bf16_to_mxfp8_swiz(
            X_bf16, norm_w, x_e4m3, d_x_sf_swiz_, M, eff_pad, K, eps, stream);
        const uint8_t* w_sf_ptr = w_sf_preswiz;
        if (!w_sf_ptr) {
            if (!ensure_w_sf_cap(N, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            launch_swizzle_mxfp8_wsf(W_sf_row, d_w_sf_swiz_, N, K, stream);
            w_sf_ptr = d_w_sf_swiz_;
        }
        return run_single_matmul(
            W_fp8, w_sf_ptr, x_e4m3, d_x_sf_swiz_, Y_bf16, eff_pad, N, K, N, stream);
    }

    // Direct matmul when caller already prepared E4M3 tensors and 128x4 swizzled UE8M0 scales
    cublasStatus_t matmul_mxfp8_swiz_to_bf16(
        const uint8_t* W_fp8,
        const uint8_t* W_sf_swiz,
        const uint8_t* X_e4m3,
        const uint8_t* X_sf_swiz,
        __nv_bfloat16* Y_bf16,
        int M_pad,
        int N,
        int K,
        cudaStream_t stream) {
        if (!can_run(M_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
        if (!W_fp8 || !W_sf_swiz || !X_e4m3 || !X_sf_swiz || !Y_bf16) {
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        return run_single_matmul(W_fp8, W_sf_swiz, X_e4m3, X_sf_swiz, Y_bf16, M_pad, N, K, N, stream, false);
    }

    // V10.7 Wide-Prefill MXFP8 -> FP32 output (for MoE router `gate.weight` [512, 3072], zero BF16 logit rounding!)
    cublasStatus_t gemm_mxfp8_to_f32(
        const uint8_t* W_fp8,
        const uint8_t* W_sf_row,
        const __nv_bfloat16* X_bf16,
        uint8_t* d_x_e4m3_buf,
        float* Y_f32,
        int M,
        int M_pad,
        int N,
        int K,
        cudaStream_t stream,
        bool reuse_x = false,
        const uint8_t* d_x_sf_swiz_ext = nullptr,
        const uint8_t* w_sf_preswiz = nullptr) {

        if (M <= 0 || !W_fp8 || (!W_sf_row && !w_sf_preswiz) || !Y_f32) return CUBLAS_STATUS_INVALID_VALUE;
        const int chunk_m = mxfp8_chunk_m();
        if (!reuse_x && chunk_m > 0 && M > chunk_m) {
            if (!X_bf16) return CUBLAS_STATUS_INVALID_VALUE;
            for (int off = 0; off < M; off += chunk_m) {
                const int sub_M = std::min(chunk_m, M - off);
                const int sub_pad = (sub_M + 15) & ~15;
                if (!can_run(sub_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;
            }
            for (int off = 0; off < M; off += chunk_m) {
                const int sub_M = std::min(chunk_m, M - off);
                const int sub_pad = (sub_M + 15) & ~15;
                cublasStatus_t st = gemm_mxfp8_to_f32(
                    W_fp8, W_sf_row,
                    X_bf16 + static_cast<size_t>(off) * K, d_x_e4m3_buf,
                    Y_f32 + static_cast<size_t>(off) * N,
                    sub_M, sub_pad, N, K, stream, false, nullptr, w_sf_preswiz);
                if (st != CUBLAS_STATUS_SUCCESS) return st;
            }
            return CUBLAS_STATUS_SUCCESS;
        }
        const int eff_pad = (M_pad >= M) ? M_pad : ((M + 15) & ~15);
        if (!can_run(eff_pad, N, K)) return CUBLAS_STATUS_NOT_SUPPORTED;

        uint8_t* x_e4m3 = d_x_e4m3_buf;
        if (!x_e4m3) {
            if (!ensure_x_e4m3_fallback(eff_pad, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            x_e4m3 = d_x_e4m3_fallback_;
        }

        const uint8_t* x_sf_ptr = nullptr;
        if (!reuse_x) {
            if (!X_bf16) return CUBLAS_STATUS_INVALID_VALUE;
            if (!ensure_x_sf_cap(eff_pad, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            launch_quant_bf16_to_mxfp8_swiz<false>(
                X_bf16, x_e4m3, d_x_sf_swiz_, M, eff_pad, K, 0.0f, stream);
            x_sf_ptr = d_x_sf_swiz_;
        } else {
            x_sf_ptr = (d_x_sf_swiz_ext != nullptr) ? d_x_sf_swiz_ext : d_x_sf_swiz_;
            if (!x_sf_ptr) return CUBLAS_STATUS_INVALID_VALUE;
        }

        const uint8_t* w_sf_ptr = w_sf_preswiz;
        if (!w_sf_ptr) {
            if (!ensure_w_sf_cap(N, K)) return CUBLAS_STATUS_ALLOC_FAILED;
            launch_swizzle_mxfp8_wsf(W_sf_row, d_w_sf_swiz_, N, K, stream);
            w_sf_ptr = d_w_sf_swiz_;
        }
        return run_single_matmul(
            W_fp8, w_sf_ptr, x_e4m3, x_sf_ptr, Y_f32, eff_pad, N, K, N, stream, true);
    }

private:
    static int m_bucket(int M) {
        if (M <= 64)    return 64;
        if (M <= 128)   return 128;
        if (M <= 256)   return 256;
        if (M <= 512)   return 512;
        if (M <= 1024)  return 1024;
        if (M <= 2048)  return 2048;
        if (M <= 4096)  return 4096;
        if (M <= 8192)  return 8192;
        if (M <= 16384) return 16384;
        if (M <= 32768) return 32768;
        return ((M + 4095) / 4096) * 4096;
    }

    struct ShapeKey {
        int M, N, K, ldc;
        bool out_f32 = false;
        bool operator==(const ShapeKey& o) const {
            return M == o.M && N == o.N && K == o.K && ldc == o.ldc && out_f32 == o.out_f32;
        }
    };
    struct ShapeKeyHash {
        size_t operator()(const ShapeKey& k) const {
            uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.M)) * 1000003ULL) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(k.N)) * 1000033ULL) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(k.K)) * 1000037ULL) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(k.ldc)) * 1000039ULL) ^
                         (k.out_f32 ? 0x9E3779B97F4A7C15ULL : 0ULL);
            return static_cast<size_t>(h ^ (h >> 33));
        }
    };
    struct CachedBucketAlgo {
        cublasLtMatmulAlgo_t algo{};
        size_t               workspace_size = 0;
        bool                 valid          = false;
    };
    struct CachedPlan {
        cublasLtMatmulDesc_t   op_desc           = nullptr;
        cublasLtMatrixLayout_t a_desc            = nullptr;
        cublasLtMatrixLayout_t b_desc            = nullptr;
        cublasLtMatrixLayout_t c_desc            = nullptr;
        cublasLtMatmulAlgo_t   algo{};
        const void*            bound_scale_a     = nullptr;
        const void*            bound_scale_b     = nullptr;
        bool                   valid             = false;
        bool                   tuned             = false;
        bool                   from_bucket_cache = false;
    };

    bool ensure_w_sf_cap(int N, int K) {
        const size_t need = mxfp8_scale_bytes(N, K);
        if (need <= w_sf_cap_) return true;
        if (d_w_sf_swiz_) { cudaFree(d_w_sf_swiz_); d_w_sf_swiz_ = nullptr; w_sf_cap_ = 0; }
        if (cudaMalloc(&d_w_sf_swiz_, need) != cudaSuccess) return false;
        w_sf_cap_ = need;
        for (auto& kv : plan_cache_) kv.second.bound_scale_a = nullptr;
        return true;
    }

    bool ensure_x_sf_cap(int M, int K) {
        const size_t need = mxfp8_scale_bytes(M, K);
        if (need <= x_sf_cap_) return true;
        if (d_x_sf_swiz_) { cudaFree(d_x_sf_swiz_); d_x_sf_swiz_ = nullptr; x_sf_cap_ = 0; }
        if (cudaMalloc(&d_x_sf_swiz_, need) != cudaSuccess) return false;
        x_sf_cap_ = need;
        for (auto& kv : plan_cache_) kv.second.bound_scale_b = nullptr;
        return true;
    }

    bool ensure_x_e4m3_fallback(int M, int K) {
        const size_t need = static_cast<size_t>(M) * static_cast<size_t>(K);
        if (need <= x_e4m3_fallback_cap_) return true;
        if (d_x_e4m3_fallback_) {
            cudaFree(d_x_e4m3_fallback_);
            d_x_e4m3_fallback_ = nullptr;
            x_e4m3_fallback_cap_ = 0;
        }
        if (cudaMalloc(&d_x_e4m3_fallback_, need) != cudaSuccess) return false;
        x_e4m3_fallback_cap_ = need;
        return true;
    }

    cublasStatus_t run_single_matmul(
        const uint8_t* W_fp8, const uint8_t* W_sf_swiz,
        const uint8_t* X_e4m3, const uint8_t* X_sf_swiz,
        void* Y_out,
        int M, int N, int K, int ldc,
        cudaStream_t stream,
        bool out_f32 = false) {

        const void* sa = static_cast<const void*>(W_sf_swiz);
        const void* sb = static_cast<const void*>(X_sf_swiz);
        CachedPlan* plan = get_or_create_plan(
            M, N, K, ldc, sa, sb, W_fp8, X_e4m3, Y_out, stream, out_f32);
        if (!plan || !plan->valid) return CUBLAS_STATUS_NOT_SUPPORTED;

        if (plan->bound_scale_a != sa) {
            cublasStatus_t st = cublasLtMatmulDescSetAttribute(
                plan->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa));
            if (st != CUBLAS_STATUS_SUCCESS) return st;
            plan->bound_scale_a = sa;
        }
        if (plan->bound_scale_b != sb) {
            cublasStatus_t st = cublasLtMatmulDescSetAttribute(
                plan->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb));
            if (st != CUBLAS_STATUS_SUCCESS) return st;
            plan->bound_scale_b = sb;
        }

        cublasStatus_t st = cublasLtMatmul(
            handle_, plan->op_desc,
            &alpha_,
            W_fp8,  plan->a_desc,
            X_e4m3, plan->b_desc,
            &beta_,
            Y_out, plan->c_desc,
            Y_out, plan->c_desc,
            &plan->algo,
            d_workspace_, workspace_bytes_,
            stream);

        // Clean fallback if a bucket-cached algo ever fails at runtime on an exact M
        if (st != CUBLAS_STATUS_SUCCESS && plan->from_bucket_cache) {
            plan->from_bucket_cache = false;
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &workspace_bytes_, sizeof(workspace_bytes_));
                const uint32_t red_mask =
                    CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                    &red_mask, sizeof(red_mask));
                cublasLtMatmulHeuristicResult_t heurs[16]{};
                int returned = 0;
                cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
                    handle_, plan->op_desc, plan->a_desc, plan->b_desc, plan->c_desc, plan->c_desc,
                    pref, 16, heurs, &returned);
                cublasLtMatmulPreferenceDestroy(pref);
                if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
                    for (int i = 0; i < returned; ++i) {
                        if (heurs[i].state == CUBLAS_STATUS_SUCCESS &&
                            heurs[i].workspaceSize <= workspace_bytes_) {
                            plan->algo = heurs[i].algo;
                            st = cublasLtMatmul(
                                handle_, plan->op_desc,
                                &alpha_,
                                W_fp8,  plan->a_desc,
                                X_e4m3, plan->b_desc,
                                &beta_,
                                Y_out, plan->c_desc,
                                Y_out, plan->c_desc,
                                &plan->algo,
                                d_workspace_, workspace_bytes_,
                                stream);
                            if (st == CUBLAS_STATUS_SUCCESS) break;
                        }
                    }
                }
            }
        }
        return st;
    }

    bool try_adopt_bucket_algo(CachedPlan& plan, const ShapeKey& bkey) {
        const int try_ms[4] = {bkey.M, bkey.M / 2, 4096, 2048};
        for (int i = 0; i < 4; ++i) {
            const int cand_m = try_ms[i];
            if (cand_m <= 0) continue;
            bool dup = false;
            for (int j = 0; j < i; ++j) {
                if (try_ms[j] == cand_m) { dup = true; break; }
            }
            if (dup) continue;
            ShapeKey ck = bkey;
            ck.M = cand_m;
            auto bit = algo_cache_.find(ck);
            if (bit == algo_cache_.end() || !bit->second.valid) continue;
            cublasLtMatmulHeuristicResult_t chk{};
            cublasStatus_t cs = cublasLtMatmulAlgoCheck(
                handle_, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                &bit->second.algo, &chk);
            if (cs == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS &&
                chk.workspaceSize <= workspace_bytes_) {
                plan.algo              = bit->second.algo;
                plan.valid             = true;
                plan.tuned             = true;
                plan.from_bucket_cache = true;
                return true;
            }
        }
        return false;
    }

    static bool mxfp8_algo_log_enabled() {
        static const bool en = []() {
            const char* e = std::getenv("SPARK_MXFP8_ALGO_LOG");
            return (e != nullptr) && (std::atoi(e) != 0);
        }();
        return en;
    }

    static void log_winning_algo(
        int M, int N, int K, int ldc, bool out_f32,
        const cublasLtMatmulAlgo_t& algo,
        int best_idx, int returned,
        float ratio_vs_h0, float best_ms) {
        int32_t  algo_id    = -1;
        uint32_t tile_id    = 0;
        uint32_t stages_id  = 0;
        int32_t  splitk     = 0;
        uint32_t cta_swiz   = 0;
        uint16_t cluster_id = 0;
        size_t   sz         = 0;
        (void)cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_ID,               &algo_id,    sizeof(algo_id),    &sz);
        (void)cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID,          &tile_id,    sizeof(tile_id),    &sz);
        (void)cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID,        &stages_id,  sizeof(stages_id),  &sz);
        (void)cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,       &splitk,     sizeof(splitk),     &sz);
        (void)cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,    &cta_swiz,   sizeof(cta_swiz),   &sz);
        (void)cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster_id, sizeof(cluster_id), &sz);
        const double flops  = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        const double tflops = (best_ms > 0.0f) ? (flops / (static_cast<double>(best_ms) * 1e9)) : 0.0;
        std::fprintf(
            stderr,
            "[MXFP8_ALGO] M=%d N=%d K=%d ldc=%d f32=%d | heur=%d/%d ID=%d TILE=%u STAGES=%u SPLITK=%d SWIZ=%u CLUSTER=%u | ratio_vs_h0=%.4f ms=%.4f TFLOPS=%.1f\n",
            M, N, K, ldc, out_f32 ? 1 : 0, best_idx, returned,
            static_cast<int>(algo_id), static_cast<unsigned>(tile_id), static_cast<unsigned>(stages_id),
            static_cast<int>(splitk), static_cast<unsigned>(cta_swiz), static_cast<unsigned>(cluster_id),
            static_cast<double>(ratio_vs_h0), static_cast<double>(best_ms), tflops);
    }

    CachedPlan* get_or_create_plan(
        int M, int N, int K, int ldc,
        const void* init_sa, const void* init_sb,
        const uint8_t* W_fp8, const uint8_t* X_e4m3, void* Y_out,
        cudaStream_t stream,
        bool out_f32 = false,
        bool force_tune = false) {

        const ShapeKey key{M, N, K, ldc, out_f32};
        const ShapeKey bkey{m_bucket(M), N, K, ldc, out_f32};
        auto it = plan_cache_.find(key);
        if (it != plan_cache_.end()) {
            if (it->second.valid &&
                (!it->second.tuned || (force_tune && it->second.from_bucket_cache)) &&
                autotune_enabled_) {
                if (force_tune || !try_adopt_bucket_algo(it->second, bkey)) {
                    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                        cap_st == cudaStreamCaptureStatusNone) {
                        autotune_plan(it->second, M, N, K, ldc, out_f32, init_sa, init_sb, W_fp8, X_e4m3, Y_out, stream);
                        if (it->second.valid && it->second.tuned) {
                            it->second.from_bucket_cache = false;
                            algo_cache_[bkey] = CachedBucketAlgo{it->second.algo, workspace_bytes_, true};
                        }
                    }
                }
            }
            return &it->second;
        }

        CachedPlan plan{};
        // Row-major Y[M, N] (stride ldc) = X[M, K] @ W[N, K]^T
        // <=> Col-major D[N, M] (ld = ldc) = op(A)[N, K] @ op(B)[K, M]
        //     with A = W[K, N] (OP_T), B = X[K, M] (OP_N), C/D = Y[N, M]
        cublasStatus_t st = cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }

        const cublasOperation_t trans_a         = CUBLAS_OP_T;
        const cublasOperation_t trans_b         = CUBLAS_OP_N;
        const cublasLtPointerMode_t ptr_mode    = CUBLASLT_POINTER_MODE_HOST;
        const cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        const void* sa                          = init_sa;
        const void* sb                          = init_sb;

        auto set_attr = [&](cublasLtMatmulDescAttributes_t attr, const void* val, size_t sz) {
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatmulDescSetAttribute(plan.op_desc, attr, val, sz);
            }
        };
        set_attr(CUBLASLT_MATMUL_DESC_TRANSA,          &trans_a,  sizeof(trans_a));
        set_attr(CUBLASLT_MATMUL_DESC_TRANSB,          &trans_b,  sizeof(trans_b));
        set_attr(CUBLASLT_MATMUL_DESC_POINTER_MODE,    &ptr_mode, sizeof(ptr_mode));
        set_attr(CUBLASLT_MATMUL_DESC_A_SCALE_MODE,    &smode,    sizeof(smode));
        set_attr(CUBLASLT_MATMUL_DESC_B_SCALE_MODE,    &smode,    sizeof(smode));
        set_attr(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa,       sizeof(sa));
        set_attr(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb,       sizeof(sb));
        plan.bound_scale_a = sa;
        plan.bound_scale_b = sb;

        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8F_E4M3, K, N, K);
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8F_E4M3, K, M, K);
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&plan.c_desc, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, ldc);

        if (st == CUBLAS_STATUS_SUCCESS && (force_tune || !try_adopt_bucket_algo(plan, bkey))) {
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &workspace_bytes_, sizeof(workspace_bytes_));
                const uint32_t red_mask =
                    CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                    &red_mask, sizeof(red_mask));

                cublasLtMatmulHeuristicResult_t heurs[64]{};
                int returned = 0;
                cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
                    handle_, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                    pref, 64, heurs, &returned);
                cublasLtMatmulPreferenceDestroy(pref);

                if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
                    int first_valid = -1;
                    for (int i = 0; i < returned; ++i) {
                        if (heurs[i].state == CUBLAS_STATUS_SUCCESS &&
                            heurs[i].workspaceSize <= workspace_bytes_) {
                            plan.algo   = heurs[i].algo;
                            plan.valid  = true;
                            first_valid = i;
                            break;
                        }
                    }
                    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                    if (plan.valid && autotune_enabled_ && returned > 1 &&
                        W_fp8 != nullptr && X_e4m3 != nullptr && Y_out != nullptr &&
                        cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                        cap_st == cudaStreamCaptureStatusNone) {
                        select_fastest_heuristic(
                            plan, M, N, K, ldc, out_f32, heurs, returned, W_fp8, X_e4m3, Y_out, stream);
                    } else if (plan.valid && (!autotune_enabled_ || returned <= 1)) {
                        plan.tuned = true;
                        if (mxfp8_algo_log_enabled() && first_valid >= 0) {
                            log_winning_algo(M, N, K, ldc, out_f32, plan.algo, first_valid, returned, 1.0f, 0.0f);
                        }
                    }
                    if (plan.valid && plan.tuned) {
                        algo_cache_[bkey] = CachedBucketAlgo{plan.algo, workspace_bytes_, true};
                    }
                }
            }
        }

        auto res = plan_cache_.emplace(key, plan);
        return &res.first->second;
    }

    void autotune_plan(
        CachedPlan& plan,
        int M, int N, int K, int ldc, bool out_f32,
        const void* sa, const void* sb,
        const uint8_t* W_fp8, const uint8_t* X_e4m3, void* Y_out,
        cudaStream_t stream) {
        if (!plan.valid || !W_fp8 || !X_e4m3 || !Y_out) return;
        if (plan.bound_scale_a != sa) {
            cublasLtMatmulDescSetAttribute(
                plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa));
            plan.bound_scale_a = sa;
        }
        if (plan.bound_scale_b != sb) {
            cublasLtMatmulDescSetAttribute(
                plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb));
            plan.bound_scale_b = sb;
        }
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return;
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &workspace_bytes_, sizeof(workspace_bytes_));
        const uint32_t red_mask =
            CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
            &red_mask, sizeof(red_mask));
        cublasLtMatmulHeuristicResult_t heurs[64]{};
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            handle_, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
            pref, 64, heurs, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs == CUBLAS_STATUS_SUCCESS && returned > 1) {
            select_fastest_heuristic(plan, M, N, K, ldc, out_f32, heurs, returned, W_fp8, X_e4m3, Y_out, stream);
        } else {
            plan.tuned = true;
        }
    }

    // Ramp GB10 out of P8 (208 MHz idle clock right after model load) to full settled boost clock
    // (~2171+ MHz) BEFORE timing ANY heuristic candidate so heurs[0] is never penalized mid-ramp!
    void warm_gpu_clocks_to_boost(
        CachedPlan& plan,
        const cublasLtMatmulAlgo_t& algo,
        const uint8_t* W_fp8, const uint8_t* X_e4m3, void* Y_out,
        cudaEvent_t* ev,
        cudaStream_t stream) {
        // Require >= 120 ms continuous burn-in + 2 consecutive flat rounds (within 1.5%)
        // so GB10 never exits early on an intermediate P2 clock plateau!
        auto measure_burst4 = [&]() -> float {
            cudaEventRecord(ev[0], stream);
            for (int r = 0; r < 4; ++r) {
                if (cublasLtMatmul(
                        handle_, plan.op_desc, &alpha_,
                        W_fp8, plan.a_desc, X_e4m3, plan.b_desc, &beta_,
                        Y_out, plan.c_desc, Y_out, plan.c_desc,
                        &algo, d_workspace_, workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS) {
                    return -1.0f;
                }
            }
            cudaEventRecord(ev[1], stream);
            if (cudaEventSynchronize(ev[1]) != cudaSuccess) return -1.0f;
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev[0], ev[1]);
            return ms;
        };
        float accum_ms = 0.0f;
        float prev_ms  = measure_burst4();
        if (prev_ms > 0.0f) accum_ms += prev_ms;
        int flat_streak = 0;
        for (int round = 0; round < 32 && prev_ms > 0.0f; ++round) {
            float curr_ms = measure_burst4();
            if (curr_ms <= 0.0f) break;
            accum_ms += curr_ms;
            if (accum_ms >= 120.0f && fabsf(curr_ms - prev_ms) <= 0.015f * curr_ms) {
                if (++flat_streak >= 2) break;
            } else {
                flat_streak = 0;
            }
            prev_ms = curr_ms;
        }
        clocks_warmed_ = true;
    }

    void select_fastest_heuristic(
        CachedPlan& plan,
        int M, int N, int K, int ldc, bool out_f32,
        const cublasLtMatmulHeuristicResult_t* heurs,
        int returned,
        const uint8_t* W_fp8, const uint8_t* X_e4m3, void* Y_out,
        cudaStream_t stream) {

        const TuneKey tune_key{"mxfp8", M, N, K, ldc, out_f32 ? 1 : 0, workspace_bytes_};
        if (const int known = lt_remembered_candidate(tune_key, heurs, returned); known >= 0) {
            plan.algo  = heurs[known].algo;
            plan.tuned = true;
            return;
        }

        cudaEvent_t local_ev[4] = {nullptr, nullptr, nullptr, nullptr};
        cudaEvent_t* ev = autotune_ev_;
        bool use_local = (autotune_ev_[0] == nullptr || autotune_ev_[1] == nullptr ||
                          autotune_ev_[2] == nullptr || autotune_ev_[3] == nullptr);
        if (use_local) {
            for (int e = 0; e < 4; ++e) {
                if (cudaEventCreate(&local_ev[e]) != cudaSuccess) {
                    for (int j = 0; j < e; ++j) cudaEventDestroy(local_ev[j]);
                    plan.tuned = true;
                    return;
                }
            }
            ev = local_ev;
        }

        const int limit = (returned < 64) ? returned : 64;
        int ref_idx = -1;
        for (int i = 0; i < limit; ++i) {
            if (heurs[i].state == CUBLAS_STATUS_SUCCESS &&
                heurs[i].workspaceSize <= workspace_bytes_) {
                ref_idx = i;
                break;
            }
        }
        if (ref_idx < 0) {
            if (use_local) {
                for (int e = 0; e < 4; ++e) cudaEventDestroy(local_ev[e]);
            }
            plan.tuned = true;
            return;
        }

        const size_t w_bytes      = static_cast<size_t>(N) * static_cast<size_t>(K);
        const size_t slot_stride  = (w_bytes + 255ULL) & ~255ULL;
        const size_t n_ring_slots =
            (slot_stride > 0 && cold_w_ring_ != nullptr && cold_w_ring_bytes_ >= 2ULL * slot_stride)
                ? (cold_w_ring_bytes_ / slot_stride)
                : 0ULL;
        auto next_w_cold = [&]() -> const uint8_t* {
            if (n_ring_slots < 2ULL) return W_fp8;
            const size_t slot = (cold_w_ring_cursor_++) % n_ring_slots;
            return cold_w_ring_ + slot * slot_stride;
        };

        if (!clocks_warmed_) {
            warm_gpu_clocks_to_boost(plan, heurs[ref_idx].algo, W_fp8, X_e4m3, Y_out, ev, stream);
        } else {
            // Short 4-launch boost keep-alive before screening candidate 0 so clocks never sag between shapes
            for (int w = 0; w < 4; ++w) {
                if (cublasLtMatmul(
                        handle_, plan.op_desc, &alpha_,
                        next_w_cold(), plan.a_desc, X_e4m3, plan.b_desc, &beta_,
                        Y_out, plan.c_desc, Y_out, plan.c_desc,
                        &heurs[ref_idx].algo, d_workspace_, workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS) {
                    break;
                }
            }
        }

        struct CandScore { float ratio; float cand_ms; int idx; };
        CandScore cands[64];
        int n_cands = 0;

        auto time_algo_burst_cold = [&](const cublasLtMatmulAlgo_t& algo, int n_warm, int n_rep) -> float {
            cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
            for (int w = 0; w < n_warm; ++w) {
                st = cublasLtMatmul(
                    handle_, plan.op_desc, &alpha_,
                    next_w_cold(), plan.a_desc, X_e4m3, plan.b_desc, &beta_,
                    Y_out, plan.c_desc, Y_out, plan.c_desc,
                    &algo, d_workspace_, workspace_bytes_, stream);
                if (st != CUBLAS_STATUS_SUCCESS) return -1.0f;
            }
            cudaEventRecord(ev[0], stream);
            for (int r = 0; r < n_rep; ++r) {
                st = cublasLtMatmul(
                    handle_, plan.op_desc, &alpha_,
                    next_w_cold(), plan.a_desc, X_e4m3, plan.b_desc, &beta_,
                    Y_out, plan.c_desc, Y_out, plan.c_desc,
                    &algo, d_workspace_, workspace_bytes_, stream);
                if (st != CUBLAS_STATUS_SUCCESS) return -1.0f;
            }
            cudaEventRecord(ev[1], stream);
            if (cudaEventSynchronize(ev[1]) != cudaSuccess) return -1.0f;
            float total_ms = 0.0f;
            cudaEventElapsedTime(&total_ms, ev[0], ev[1]);
            return (total_ms > 0.0f) ? (total_ms / static_cast<float>(n_rep)) : -1.0f;
        };

        // V12 Phase 1: Clock-Invariant Back-to-Back Screening (t_cand / t_ref in same ~5 ms window!)
        for (int i = 0; i < limit; ++i) {
            if (heurs[i].state != CUBLAS_STATUS_SUCCESS) continue;
            if (heurs[i].workspaceSize > workspace_bytes_) continue;

            if (i == ref_idx) {
                const float t_ref = time_algo_burst_cold(heurs[ref_idx].algo, 1, 3);
                if (t_ref > 0.0f) {
                    cands[n_cands++] = CandScore{1.0f, t_ref, i};
                }
                continue;
            }

            cublasStatus_t st = cublasLtMatmul(
                handle_, plan.op_desc, &alpha_,
                next_w_cold(), plan.a_desc, X_e4m3, plan.b_desc, &beta_,
                Y_out, plan.c_desc, Y_out, plan.c_desc,
                &heurs[i].algo, d_workspace_, workspace_bytes_, stream);
            if (st != CUBLAS_STATUS_SUCCESS) continue;

            cudaEventRecord(ev[0], stream);
            for (int r = 0; r < 3; ++r) {
                st = cublasLtMatmul(
                    handle_, plan.op_desc, &alpha_,
                    next_w_cold(), plan.a_desc, X_e4m3, plan.b_desc, &beta_,
                    Y_out, plan.c_desc, Y_out, plan.c_desc,
                    &heurs[i].algo, d_workspace_, workspace_bytes_, stream);
                if (st != CUBLAS_STATUS_SUCCESS) break;
            }
            if (st != CUBLAS_STATUS_SUCCESS) continue;
            cudaEventRecord(ev[1], stream);

            st = cublasLtMatmul(
                handle_, plan.op_desc, &alpha_,
                next_w_cold(), plan.a_desc, X_e4m3, plan.b_desc, &beta_,
                Y_out, plan.c_desc, Y_out, plan.c_desc,
                &heurs[ref_idx].algo, d_workspace_, workspace_bytes_, stream);
            if (st != CUBLAS_STATUS_SUCCESS) continue;

            cudaEventRecord(ev[2], stream);
            for (int r = 0; r < 3; ++r) {
                st = cublasLtMatmul(
                    handle_, plan.op_desc, &alpha_,
                    next_w_cold(), plan.a_desc, X_e4m3, plan.b_desc, &beta_,
                    Y_out, plan.c_desc, Y_out, plan.c_desc,
                    &heurs[ref_idx].algo, d_workspace_, workspace_bytes_, stream);
                if (st != CUBLAS_STATUS_SUCCESS) break;
            }
            if (st != CUBLAS_STATUS_SUCCESS) continue;
            cudaEventRecord(ev[3], stream);
            if (cudaEventSynchronize(ev[3]) != cudaSuccess) continue;

            float cand_tot = 0.0f, ref_tot = 0.0f;
            cudaEventElapsedTime(&cand_tot, ev[0], ev[1]);
            cudaEventElapsedTime(&ref_tot,  ev[2], ev[3]);
            if (cand_tot > 0.0f && ref_tot > 0.0f) {
                cands[n_cands++] = CandScore{cand_tot / ref_tot, cand_tot * (1.0f / 3.0f), i};
            }
        }

        // V12 Phase 2: Deterministic 2-Pass Alternating Top-8 Cold-W Verification (i=0..7 then 7..0)
        int   best_idx   = -1;
        float best_ms    = 0.0f;
        float best_ratio = 1.0f;
        if (n_cands == 1) {
            best_idx   = cands[0].idx;
            best_ms    = cands[0].cand_ms;
            best_ratio = cands[0].ratio;
        } else if (n_cands > 1) {
            for (int a = 0; a < n_cands; ++a) {
                for (int b = a + 1; b < n_cands; ++b) {
                    if (cands[b].ratio < cands[a].ratio ||
                        (cands[b].ratio == cands[a].ratio && cands[b].idx < cands[a].idx)) {
                        CandScore tmp = cands[a];
                        cands[a] = cands[b];
                        cands[b] = tmp;
                    }
                }
            }
            const int top_k = (n_cands < 8) ? n_cands : 8;
            float sum_ms[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int pass = 0; pass < 2; ++pass) {
                for (int k = 0; k < top_k; ++k) {
                    const int slot_k = (pass == 0) ? k : (top_k - 1 - k);
                    const float m = time_algo_burst_cold(heurs[cands[slot_k].idx].algo, 1, 5);
                    sum_ms[slot_k] += (m > 0.0f) ? m : 1e6f;
                }
            }
            int   best_slot = -1;
            int   ref_slot  = -1;
            float best_sum  = 1e30f;
            for (int k = 0; k < top_k; ++k) {
                if (cands[k].idx == ref_idx) ref_slot = k;
                if (best_slot < 0 || sum_ms[k] < best_sum * 0.995f ||
                    (sum_ms[k] <= best_sum * 1.005f && cands[k].idx < cands[best_slot].idx)) {
                    best_sum  = sum_ms[k];
                    best_slot = k;
                }
            }
            if (best_slot >= 0 && best_sum < 1e5f) {
                best_idx   = cands[best_slot].idx;
                best_ms    = best_sum * 0.5f;
                best_ratio = (ref_slot >= 0 && sum_ms[ref_slot] > 0.0f && sum_ms[ref_slot] < 1e5f)
                                 ? (best_sum / sum_ms[ref_slot])
                                 : cands[best_slot].ratio;
            }
        }
        if (use_local) {
            for (int e = 0; e < 4; ++e) cudaEventDestroy(local_ev[e]);
        }

        if (best_idx >= 0) {
            plan.algo = heurs[best_idx].algo;
            lt_remember(tune_key, plan.algo);
            if (mxfp8_algo_log_enabled()) {
                log_winning_algo(M, N, K, ldc, out_f32, plan.algo, best_idx, returned, best_ratio, best_ms);
            }
        }
        plan.tuned = true;
    }

    cublasLtHandle_t handle_              = nullptr;
    void*            d_workspace_         = nullptr;
    size_t           workspace_bytes_     = 0;
    uint8_t*         d_w_sf_swiz_         = nullptr;
    size_t           w_sf_cap_            = 0;
    uint8_t*         d_x_sf_swiz_         = nullptr;
    size_t           x_sf_cap_            = 0;
    uint8_t*         d_x_e4m3_fallback_   = nullptr;
    size_t           x_e4m3_fallback_cap_ = 0;
    const uint8_t*   cold_w_ring_         = nullptr;
    size_t           cold_w_ring_bytes_   = 0;
    size_t           cold_w_ring_cursor_  = 0;
    float            alpha_               = 1.0f;
    float            beta_                = 0.0f;
    int              max_M_               = 0;
    int              max_N_               = 0;
    int              max_K_               = 0;
    cudaEvent_t      autotune_ev_[4]      = {nullptr, nullptr, nullptr, nullptr};
    bool             clocks_warmed_       = false;
    bool             initialized_         = false;
    bool             autotune_enabled_    = true;
    std::unordered_map<ShapeKey, CachedPlan, ShapeKeyHash>       plan_cache_;
    std::unordered_map<ShapeKey, CachedBucketAlgo, ShapeKeyHash> algo_cache_;
};

} // namespace chonk
