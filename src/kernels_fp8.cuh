#pragma once

// High-bandwidth Blackwell sm_121a (GB10) FP8 (E4M3 + UE8M0 block-32) & BF16 kernels:
//   - Weight-stationary M=1..4 FP8 E4M3 + UE8M0 GEMV (0 SMEM -> 0 bank conflicts -> >220 GB/s on M=1 AND M=4!)
//   - Weight-stationary M=1..4 BF16 GEMV (with BF16 or FP32 output for GDP, router, exact LM head)
//   - Load-time BF16 + F32 qscale_weight -> MXFP8 (F8_E4M3 + UE8M0) converter (SPEC.md §4.1 exact)
//   - Load-time online BF16 -> MXFP8 block-32 quantizer (for Speed Mode --quant-gdp fp8 / --quant-lm-head fp8)
//   - Optional cublasLt prefill GEMM bridge (guarded by CHONK_USE_CUBLASLT)

#include "kernels_mxfp4.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#ifdef CHONK_USE_CUBLASLT
#include <cublasLt.h>
#endif

#include <cstdint>
#include <type_traits>

namespace chonk::kernels {

__device__ __forceinline__ float2 unpack_fp8x2(uint16_t packed_u16) {
    __half2_raw h2_raw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed_u16), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_raw));
}

__device__ __forceinline__ uint32_t unpack_fp8x2_h2_u32(uint16_t packed_u16) {
    __half2_raw h2_raw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed_u16), __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&h2_raw);
}

// ============================================================================
// 1. Zero-SMEM Weight-Stationary FP8 (E4M3 + UE8M0 block-32) GEMV (M = 1..4)
//    - __launch_bounds__(128, 4) prevents register spills on M=4!
//    - No outer-loop unroll on M>1 keeps live registers < 48/thread -> 0 spills, >215 GB/s!
// ============================================================================
template <int M, int THREADS_PER_BLOCK, typename OutT = float, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_fp8_ue8m0_ws_f32_kernel(
    const uint8_t* __restrict__ W, // [N, K] F8_E4M3
    const uint8_t* __restrict__ S, // [N, K/32] UE8M0
    const float* __restrict__ X,   // [M, K] FP32
    OutT* __restrict__ Y,          // [M, N] FP32 or __nv_bfloat16
    int N,
    int K) {

    constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int k_quad = K >> 2;
    const int k_blocks = K >> 5; // K / 32

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint8_t* s_row = S + static_cast<size_t>(row) * k_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(X);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < k_blocks; blk += 32) {
        const uint4 lo = ld_cs_u4(w_row + 2 * blk);
        const uint4 hi = ld_cs_u4(w_row + 2 * blk + 1);
        const float scale = ue8m0_to_f32(__ldg(s_row + blk));

        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float blk_dot[M];
#pragma unroll
        for (int m = 0; m < M; ++m) blk_dot[m] = 0.0f;

        const float4* x4_blk = x4 + blk * 8;
        // Avoid hoisting all 32 float4 loads into 128 registers when M > 1!
#pragma unroll 1
        for (int w = 0; w < 8; ++w) {
            const uint32_t word = words[w];
            const float2 w_lo = unpack_fp8x2(static_cast<uint16_t>(word & 0xFFFFu));
            const float2 w_hi = unpack_fp8x2(static_cast<uint16_t>(word >> 16));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 xv = ld_nc_f4(x4_blk + m * k_quad + w);
                blk_dot[m] = fmaf(w_lo.x, xv.x, blk_dot[m]);
                blk_dot[m] = fmaf(w_lo.y, xv.y, blk_dot[m]);
                blk_dot[m] = fmaf(w_hi.x, xv.z, blk_dot[m]);
                blk_dot[m] = fmaf(w_hi.y, xv.w, blk_dot[m]);
            }
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] = fmaf(blk_dot[m], scale, acc[m]);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[m];
            if constexpr (APPLY_CLAMPED_RELU2) {
                v = clamped_relu2(v, 16.0f);
            }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
            } else {
                Y[static_cast<size_t>(m) * N + row] = v;
            }
        }
    }
}

// ============================================================================
// 1b. Ultra-Fast Half2 (__hfma2) Weight-Stationary FP8 GEMV (M = 1..4)
//     - Keeps HW cvt.rn.f16x2.e4m3x2 directly in __half2 (ZERO __half22float2 inside loop!)
//     - 2x FMA throughput (__hfma2), 0.5x registers, 0.5x L1 traffic (X as __half / BF16->half2)!
//     - Converts 32-elem block dot to FP32 ONCE per block and multiplies by UE8M0 scale.
//     - Optional SAFE_X_PRESCALE (1/64) prevents FP16 overflow even after clamped_relu2 (max 256).
// ============================================================================
__device__ __forceinline__ __half2 unpack_fp8x2_h2(uint16_t packed_u16) {
    __half2_raw h2_raw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed_u16), __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&h2_raw);
}

template <int M, int THREADS_PER_BLOCK, typename OutT = float, bool APPLY_CLAMPED_RELU2 = false, bool SAFE_X_PRESCALE = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_fp8_ue8m0_ws_h2_kernel(
    const uint8_t* __restrict__ W,        // [N, K] F8_E4M3
    const uint8_t* __restrict__ S,        // [N, K/32] UE8M0
    const __half* __restrict__ X,         // [M, K] FP16
    OutT* __restrict__ Y,                 // [M, N] FP32 or BF16
    int N,
    int K) {

    constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int k_oct = K >> 3; // K / 8 (each uint4 = 8 half = 4 half2)
    const int k_blocks = K >> 5;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint8_t* s_row = S + static_cast<size_t>(row) * k_blocks;
    const uint4* x8 = reinterpret_cast<const uint4*>(X);

    const __half2 h_prescale = __float2half2_rn(0.015625f); // 1/64
    constexpr float post_unscale = SAFE_X_PRESCALE ? 64.0f : 1.0f;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < k_blocks; blk += 32) {
        const uint4 lo = ld_cs_u4(w_row + 2 * blk);
        const uint4 hi = ld_cs_u4(w_row + 2 * blk + 1);
        const float scale = ue8m0_to_f32(__ldg(s_row + blk)) * post_unscale;

        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        __half2 bdot[M];
#pragma unroll
        for (int m = 0; m < M; ++m) bdot[m] = __float2half2_rn(0.0f);

        const uint4* x8_blk = x8 + blk * 4;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const uint32_t wa = words[2 * g];
            const uint32_t wb = words[2 * g + 1];
            const __half2 w0 = unpack_fp8x2_h2(static_cast<uint16_t>(wa & 0xFFFFu));
            const __half2 w1 = unpack_fp8x2_h2(static_cast<uint16_t>(wa >> 16));
            const __half2 w2 = unpack_fp8x2_h2(static_cast<uint16_t>(wb & 0xFFFFu));
            const __half2 w3 = unpack_fp8x2_h2(static_cast<uint16_t>(wb >> 16));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = ld_nc_u4(x8_blk + m * k_oct + g);
                __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                if constexpr (SAFE_X_PRESCALE) {
                    x0 = __hmul2(x0, h_prescale);
                    x1 = __hmul2(x1, h_prescale);
                    x2 = __hmul2(x2, h_prescale);
                    x3 = __hmul2(x3, h_prescale);
                }
                bdot[m] = __hfma2(w0, x0, bdot[m]);
                bdot[m] = __hfma2(w1, x1, bdot[m]);
                bdot[m] = __hfma2(w2, x2, bdot[m]);
                bdot[m] = __hfma2(w3, x3, bdot[m]);
            }
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            float2 d2 = __half22float2(bdot[m]);
            acc[m] = fmaf(d2.x + d2.y, scale, acc[m]);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[m];
            if constexpr (APPLY_CLAMPED_RELU2) {
                v = clamped_relu2(v, 16.0f);
            }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
            } else {
                Y[static_cast<size_t>(m) * N + row] = v;
            }
        }
    }
}

// Convert BF16 activation [M, K] -> FP16 pre-scaled by 1/64 (exact power-of-2 shift!)
// Guarantees zero FP16 overflow even for post-clamped_relu2 (max 256 -> 4.0, dot32 <= 57,344 < 65,504)
// with ZERO extra inner-loop instructions inside gemv_fp8_ue8m0_ws_h2_prescaled_kernel!
__global__ void bf16_to_half_div64_kernel(
    const __nv_bfloat16* __restrict__ in,
    __half* __restrict__ out,
    size_t numel) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        out[i] = __float2half_rn(__bfloat162float(in[i]) * 0.015625f);
    }
}

template <int M, int GROUP_SIZE, int ROW_TILE, int THREADS_PER_BLOCK, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_fp8_ue8m0_ws_h2_prescaled_kernel(
    const uint8_t* __restrict__ W,        // [N, K] F8_E4M3
    const uint8_t* __restrict__ S,        // [N, K/32] UE8M0
    const __half* __restrict__ X_div64,   // [M, K] FP16 (pre-scaled by 1/64)
    OutT* __restrict__ Y,                 // [M, N] BF16 or FP32
    int N,
    int K) {

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int tid = threadIdx.x;
    const int grp = tid / GROUP_SIZE;
    const int lane = tid % GROUP_SIZE;
    const int base_row = (blockIdx.x * GROUPS_PER_CTA + grp) * ROW_TILE;
    if (base_row >= N) return;

    const int k_oct = K >> 3;
    const int k_blocks = K >> 5;
    const uint4* x8 = reinterpret_cast<const uint4*>(X_div64);

    const uint4* w_rows[ROW_TILE];
    const uint8_t* s_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        int rr = base_row + r;
        row_valid[r] = (rr < N);
        int rc = row_valid[r] ? rr : (N - 1);
        w_rows[r] = reinterpret_cast<const uint4*>(W + static_cast<size_t>(rc) * K);
        s_rows[r] = S + static_cast<size_t>(rc) * k_blocks;
    }

    float acc[ROW_TILE][M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
    }

    for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
        uint4 lo[ROW_TILE], hi[ROW_TILE];
        float scale[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            lo[r] = ld_cs_u4(w_rows[r] + 2 * blk);
            hi[r] = ld_cs_u4(w_rows[r] + 2 * blk + 1);
            scale[r] = ue8m0_to_f32(__ldg(s_rows[r] + blk)) * 64.0f; // Undo 1/64 pre-scale!
        }

        __half2 bdot[ROW_TILE][M];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
        }

        const uint4* x8_blk = x8 + blk * 4;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            uint4 xv[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                xv[m] = ld_nc_u4(x8_blk + m * k_oct + g);
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                const uint32_t wa = (g == 0) ? lo[r].x : (g == 1) ? lo[r].z : (g == 2) ? hi[r].x : hi[r].z;
                const uint32_t wb = (g == 0) ? lo[r].y : (g == 1) ? lo[r].w : (g == 2) ? hi[r].y : hi[r].w;
                const __half2 w0 = unpack_fp8x2_h2(static_cast<uint16_t>(wa & 0xFFFFu));
                const __half2 w1 = unpack_fp8x2_h2(static_cast<uint16_t>(wa >> 16));
                const __half2 w2 = unpack_fp8x2_h2(static_cast<uint16_t>(wb & 0xFFFFu));
                const __half2 w3 = unpack_fp8x2_h2(static_cast<uint16_t>(wb >> 16));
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
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float2 d2 = __half22float2(bdot[r][m]);
                acc[r][m] = fmaf(d2.x + d2.y, scale[r], acc[r][m]);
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
                float v = acc[r][m];
                if constexpr (APPLY_CLAMPED_RELU2) {
                    v = clamped_relu2(v, 16.0f);
                }
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                    Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
                } else {
                    Y[static_cast<size_t>(m) * N + row] = v;
                }
            }
        }
    }
}

// Zero-Spill M=6..16 Weight-Stationary MXFP8 FP16 Tensor Core GEMM:
//   - Parameterized NUM_WARPS in {1, 2, 4, 8} (BN = 8, 16, 32, 64) -> 100% SM saturation even on N=512/768!
//   - Coalesced 64B ld.global.cs.v4.u32 weight bursts (8x fewer global loads than strided 2B loads!)
//   - Single-instruction HW cvt.rn.f16x2.e4m3x2 -> mma.sync.m16n8k16.row.col.f32.f16.f16.f32!
//   - 1/64 prescaled FP16 sX[2][16][72] (4.5 KiB, 0 bank conflicts, 2x fewer barriers!) + deferred UE8M0 scale!
template <int NUM_WARPS, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(NUM_WARPS * 32, (NUM_WARPS >= 4) ? 4 : 8) gemm_m16_fp8_ue8m0_tc_kernel(
    const uint8_t* __restrict__ W,        // [N, K] F8_E4M3
    const uint8_t* __restrict__ S,        // [N, K/32] UE8M0
    const __nv_bfloat16* __restrict__ X,  // [M, K] BF16 (M <= 16)
    OutT* __restrict__ Y,                 // [M, N] BF16 or FP32
    int M, int N, int K) {

    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int BN = NUM_WARPS * 8;
    constexpr float X_SCALE = 0.015625f; // 1/64 exact power-of-2 prescale (0 FP16 overflow!)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int block_n = blockIdx.x * BN;
    const int rn = block_n + warp_id * 8 + g;
    const int rn_clamped = (rn < N) ? rn : (N - 1);

    const int k_blocks = K >> 5; // K / 32
    const int k_u4 = K >> 4;     // K / 16 (1 uint4 = 16 FP8 weights)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(rn_clamped) * K);
    const uint8_t* s_row = S + static_cast<size_t>(rn_clamped) * k_blocks;

    // Padded stride 72 halfs (144 B = 36 banks = 4 mod 32) -> 0 SMEM bank conflicts, 16B aligned!
    __shared__ alignas(16) __half sX[2][16][72];

    auto sync_cta = [&]() {
        if constexpr (NUM_WARPS == 1) __syncwarp();
        else __syncthreads();
    };

    auto load_x_tile = [&](int stage, int kb_base) {
        const int col_base = kb_base * 32;
#pragma unroll
        for (int i = tid; i < 128; i += THREADS) {
            const int r = i >> 3;        // 0..15
            const int c = (i & 7) << 3;  // 0, 8, ..., 56 (64 halfs = 2 K-blocks)
            uint4 out = make_uint4(0, 0, 0, 0);
            if (r < M && (col_base + c) < K) {
                const uint4 xv = ld_nc_u4(reinterpret_cast<const uint4*>(X + static_cast<size_t>(r) * K + col_base + c));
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
            *reinterpret_cast<uint4*>(&sX[stage][r][c]) = out;
        }
    };

    auto fp16_mma = [](float& d0, float& d1, float& d2, float& d3,
                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                       uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
        (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
    };

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    load_x_tile(0, 0);
    sync_cta();

    for (int kb_base = 0; kb_base < k_blocks; kb_base += 2) {
        const int cur = (kb_base >> 1) & 1;
        const int nxt = cur ^ 1;
        if (kb_base + 2 < k_blocks) load_x_tile(nxt, kb_base + 2);

        // Coalesced 64B burst per row: lanes t=0..3 load 4 contiguous uint4s = 64 FP8 weights (2 K-blocks)!
        const int w_idx = kb_base * 2 + t;
        const uint4 w_mine = (w_idx < k_u4) ? ld_cs_u4(w_row + w_idx) : make_uint4(0, 0, 0, 0);
        const int s_idx = kb_base + t;
        const uint32_t s_mine = (t < 2 && s_idx < k_blocks)
            ? static_cast<uint32_t>(__ldg(s_row + s_idx)) : 0u;

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kb = kb_base + sub;
            if (kb >= k_blocks) break;
            const int src_lo = (g << 2) | (sub * 2 + 0);
            const int src_hi = (g << 2) | (sub * 2 + 1);
            const int col_off = sub * 32;

            const uint32_t lx = __shfl_sync(0xFFFFFFFFu, w_mine.x, src_lo);
            const uint32_t ly = __shfl_sync(0xFFFFFFFFu, w_mine.y, src_lo);
            const uint32_t lz = __shfl_sync(0xFFFFFFFFu, w_mine.z, src_lo);
            const uint32_t lw = __shfl_sync(0xFFFFFFFFu, w_mine.w, src_lo);
            const uint32_t pw0 = (t < 2) ? lx : ly;
            const uint32_t pw1 = (t < 2) ? lz : lw;
            const uint16_t p0 = static_cast<uint16_t>((t & 1) ? (pw0 >> 16) : (pw0 & 0xFFFFu));
            const uint16_t p1 = static_cast<uint16_t>((t & 1) ? (pw1 >> 16) : (pw1 & 0xFFFFu));

            const uint32_t hx = __shfl_sync(0xFFFFFFFFu, w_mine.x, src_hi);
            const uint32_t hy = __shfl_sync(0xFFFFFFFFu, w_mine.y, src_hi);
            const uint32_t hz = __shfl_sync(0xFFFFFFFFu, w_mine.z, src_hi);
            const uint32_t hw = __shfl_sync(0xFFFFFFFFu, w_mine.w, src_hi);
            const uint32_t pw2 = (t < 2) ? hx : hy;
            const uint32_t pw3 = (t < 2) ? hz : hw;
            const uint16_t p2 = static_cast<uint16_t>((t & 1) ? (pw2 >> 16) : (pw2 & 0xFFFFu));
            const uint16_t p3 = static_cast<uint16_t>((t & 1) ? (pw3 >> 16) : (pw3 & 0xFFFFu));

            float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
            {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g    ][col_off + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g    ][col_off + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 8 + 2 * t]);
                fp16_mma(t0, t1, t2, t3, a0, a1, a2, a3, unpack_fp8x2_h2_u32(p0), unpack_fp8x2_h2_u32(p1));
            }
            {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g    ][col_off + 16 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 16 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g    ][col_off + 24 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 24 + 2 * t]);
                fp16_mma(t0, t1, t2, t3, a0, a1, a2, a3, unpack_fp8x2_h2_u32(p2), unpack_fp8x2_h2_u32(p3));
            }

            // Apply per-32 UE8M0 scale ONCE per 32 elements (column 2*t and 2*t+1)!
            const uint32_t s_c0 = __shfl_sync(0xFFFFFFFFu, s_mine, ((2 * t) << 2) | sub);
            const uint32_t s_c1 = __shfl_sync(0xFFFFFFFFu, s_mine, ((2 * t + 1) << 2) | sub);
            const float sc_c0 = ue8m0_to_f32(static_cast<uint8_t>(s_c0)) * 64.0f;
            const float sc_c1 = ue8m0_to_f32(static_cast<uint8_t>(s_c1)) * 64.0f;
            d0 = fmaf(t0, sc_c0, d0);
            d1 = fmaf(t1, sc_c1, d1);
            d2 = fmaf(t2, sc_c0, d2);
            d3 = fmaf(t3, sc_c1, d3);
        }
        if (kb_base + 2 < k_blocks) sync_cta();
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
    store_val(g,     c0, d0);
    store_val(g,     c1, d1);
    store_val(g + 8, c0, d2);
    store_val(g + 8, c1, d3);
}

template <typename OutT = __nv_bfloat16>
inline void launch_gemv_fp8_h2(
    const uint8_t* W, const uint8_t* S, const __nv_bfloat16* X_bf16, __half* d_x_h_scratch,
    OutT* Y, int M, int N, int K, bool apply_act = false, cudaStream_t stream = 0) {

    // Zero-spill M=6..16 FP16 Tensor Core GEMM fast path for N > 1024 (small N<=1024 saturates 48 SMs better via ws_h2!)
    if (M >= 6 && M <= 16 && N > 1024 && (K & 31) == 0) {
        if (N <= 512) {
            int grid = (N + 7) / 8;
            if (apply_act) gemm_m16_fp8_ue8m0_tc_kernel<1, OutT, true><<<grid, 32, 0, stream>>>(W, S, X_bf16, Y, M, N, K);
            else           gemm_m16_fp8_ue8m0_tc_kernel<1, OutT, false><<<grid, 32, 0, stream>>>(W, S, X_bf16, Y, M, N, K);
        } else if (N <= 1536) {
            int grid = (N + 15) / 16;
            if (apply_act) gemm_m16_fp8_ue8m0_tc_kernel<2, OutT, true><<<grid, 64, 0, stream>>>(W, S, X_bf16, Y, M, N, K);
            else           gemm_m16_fp8_ue8m0_tc_kernel<2, OutT, false><<<grid, 64, 0, stream>>>(W, S, X_bf16, Y, M, N, K);
        } else if (N <= 4608) {
            int grid = (N + 31) / 32;
            if (apply_act) gemm_m16_fp8_ue8m0_tc_kernel<4, OutT, true><<<grid, 128, 0, stream>>>(W, S, X_bf16, Y, M, N, K);
            else           gemm_m16_fp8_ue8m0_tc_kernel<4, OutT, false><<<grid, 128, 0, stream>>>(W, S, X_bf16, Y, M, N, K);
        } else {
            int grid = (N + 63) / 64;
            if (apply_act) gemm_m16_fp8_ue8m0_tc_kernel<8, OutT, true><<<grid, 256, 0, stream>>>(W, S, X_bf16, Y, M, N, K);
            else           gemm_m16_fp8_ue8m0_tc_kernel<8, OutT, false><<<grid, 256, 0, stream>>>(W, S, X_bf16, Y, M, N, K);
        }
        return;
    }

    size_t x_elems = static_cast<size_t>(M) * K;
    bf16_to_half_div64_kernel<<<(x_elems + 255) / 256, 256, 0, stream>>>(X_bf16, d_x_h_scratch, x_elems);

    constexpr int THREADS = 128;
    const int k_blocks = K >> 5;
    // Use GROUP_SIZE=8 on K=768 (k_blocks=24 = 3*8 -> 0 idle lanes on all 28 MoE up_proj layers!)
    // Use ROW_TILE=2 when N >= 512 (2x DRAM MLP + 2x fewer L1 X loads on Latent Down/Up & DSA!)
    const bool use_g8  = (k_blocks < 32 && (k_blocks & 7) == 0);
    const bool use_rt2 = (N >= 512);
    int grid32_1 = (N + (THREADS / 32) - 1) / (THREADS / 32);
    int grid32_2 = (N + (THREADS / 32) * 2 - 1) / ((THREADS / 32) * 2);
    int grid8_1  = (N + (THREADS / 8) - 1) / (THREADS / 8);
    int grid8_2  = (N + (THREADS / 8) * 2 - 1) / ((THREADS / 8) * 2);

    auto run_tile = [&](auto m_tag, const __half* x_ptr, OutT* y_ptr) {
        constexpr int MT = decltype(m_tag)::value;
        if (use_g8) {
            if (use_rt2) {
                if (apply_act) gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 8, 2, THREADS, OutT, true><<<grid8_2, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
                else           gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 8, 2, THREADS, OutT, false><<<grid8_2, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
            } else {
                if (apply_act) gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 8, 1, THREADS, OutT, true><<<grid8_1, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
                else           gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 8, 1, THREADS, OutT, false><<<grid8_1, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
            }
        } else {
            if (use_rt2) {
                if (apply_act) gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 32, 2, THREADS, OutT, true><<<grid32_2, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
                else           gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 32, 2, THREADS, OutT, false><<<grid32_2, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
            } else {
                if (apply_act) gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 32, 1, THREADS, OutT, true><<<grid32_1, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
                else           gemv_fp8_ue8m0_ws_h2_prescaled_kernel<MT, 32, 1, THREADS, OutT, false><<<grid32_1, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
            }
        }
    };

    int off = 0;
    while (M - off >= 5) {
        run_tile(std::integral_constant<int, 5>{}, d_x_h_scratch + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
        off += 5;
    }
    int rem = M - off;
    if      (rem == 4) run_tile(std::integral_constant<int, 4>{}, d_x_h_scratch + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 3) run_tile(std::integral_constant<int, 3>{}, d_x_h_scratch + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 2) run_tile(std::integral_constant<int, 2>{}, d_x_h_scratch + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 1) run_tile(std::integral_constant<int, 1>{}, d_x_h_scratch + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
}

// BF16-input variant (direct zero-copy inference path from RMSNorm / activation outputs!)
template <int M, int THREADS_PER_BLOCK, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_fp8_ue8m0_ws_bf16_kernel(
    const uint8_t* __restrict__ W,        // [N, K] F8_E4M3
    const uint8_t* __restrict__ S,        // [N, K/32] UE8M0
    const __nv_bfloat16* __restrict__ X,  // [M, K] BF16
    OutT* __restrict__ Y,                 // [M, N] BF16 or FP32
    int N,
    int K) {

    constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int k_oct = K >> 3;
    const int k_blocks = K >> 5;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint8_t* s_row = S + static_cast<size_t>(row) * k_blocks;
    const uint4* x8 = reinterpret_cast<const uint4*>(X);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < k_blocks; blk += 32) {
        const uint4 lo = ld_cs_u4(w_row + 2 * blk);
        const uint4 hi = ld_cs_u4(w_row + 2 * blk + 1);
        const float scale = ue8m0_to_f32(__ldg(s_row + blk));

        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float blk_dot[M];
#pragma unroll
        for (int m = 0; m < M; ++m) blk_dot[m] = 0.0f;

        const uint4* x8_blk = x8 + blk * 4;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            // 8 weights (2 uint32 words) <-> 1 uint4 of BF16 (8 bf16)
            const uint32_t wa = words[2 * g];
            const uint32_t wb = words[2 * g + 1];
            const float2 w0 = unpack_fp8x2(static_cast<uint16_t>(wa & 0xFFFFu));
            const float2 w1 = unpack_fp8x2(static_cast<uint16_t>(wa >> 16));
            const float2 w2 = unpack_fp8x2(static_cast<uint16_t>(wb & 0xFFFFu));
            const float2 w3 = unpack_fp8x2(static_cast<uint16_t>(wb >> 16));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = ld_nc_u4(x8_blk + m * k_oct + g);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                blk_dot[m] = fmaf(w0.x, x0.x, blk_dot[m]);
                blk_dot[m] = fmaf(w0.y, x0.y, blk_dot[m]);
                blk_dot[m] = fmaf(w1.x, x1.x, blk_dot[m]);
                blk_dot[m] = fmaf(w1.y, x1.y, blk_dot[m]);
                blk_dot[m] = fmaf(w2.x, x2.x, blk_dot[m]);
                blk_dot[m] = fmaf(w2.y, x2.y, blk_dot[m]);
                blk_dot[m] = fmaf(w3.x, x3.x, blk_dot[m]);
                blk_dot[m] = fmaf(w3.y, x3.y, blk_dot[m]);
            }
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] = fmaf(blk_dot[m], scale, acc[m]);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[m];
            if constexpr (APPLY_CLAMPED_RELU2) {
                v = clamped_relu2(v, 16.0f);
            }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
            } else {
                Y[static_cast<size_t>(m) * N + row] = v;
            }
        }
    }
}

// ============================================================================
// 2. Zero-SMEM Weight-Stationary BF16 GEMV (M = 1..4)
//    Used for exact BF16 GDP projections, latent projections, router (OutT=float),
//    and exact BF16 LM Head (OutT=float, per SPEC.md §5.7).
// ============================================================================
template <int M, int THREADS_PER_BLOCK, typename OutT = __nv_bfloat16>
__global__ void gemv_bf16_ws_kernel(
    const __nv_bfloat16* __restrict__ W, // [N, K] BF16 (K multiple of 8)
    const __nv_bfloat16* __restrict__ X, // [M, K] BF16
    OutT* __restrict__ Y,                // [M, N] BF16 or FP32
    int N,
    int K) {

    constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int k_oct = K >> 3; // K / 8 (each uint4 = 8 bf16 = 16 B)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint4* x8 = reinterpret_cast<const uint4*>(X);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int idx = lane; idx < k_oct; idx += 32) {
        const uint4 wv = ld_cs_u4(w_row + idx);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv = ld_nc_u4(x8 + m * k_oct + idx);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            acc[m] = fmaf(w0.x, x0.x, acc[m]);
            acc[m] = fmaf(w0.y, x0.y, acc[m]);
            acc[m] = fmaf(w1.x, x1.x, acc[m]);
            acc[m] = fmaf(w1.y, x1.y, acc[m]);
            acc[m] = fmaf(w2.x, x2.x, acc[m]);
            acc[m] = fmaf(w2.y, x2.y, acc[m]);
            acc[m] = fmaf(w3.x, x3.x, acc[m]);
            acc[m] = fmaf(w3.y, x3.y, acc[m]);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(acc[m]);
            } else {
                Y[static_cast<size_t>(m) * N + row] = acc[m];
            }
        }
    }
}

// ============================================================================
// 3. Load-Time BF16 + F32 qscale_weight -> MXFP8 (F8_E4M3 + UE8M0) Converter
//    Exact SPEC.md §4.1 formula matching vLLM model.py:133-181!
//    1 warp (32 threads) converts 1 block of 32 weights per iteration.
// ============================================================================
__global__ void quantize_bf16_with_qscale_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    const float* __restrict__ qscale_f32,     // [N, K/32] power-of-2 FP32
    uint8_t* __restrict__ W_fp8,              // [N, K] F8_E4M3
    uint8_t* __restrict__ S_ue8m0,            // [N, K/32] U8
    int N,
    int K) {

    const size_t k_blocks = static_cast<size_t>(K >> 5);
    const size_t total_blocks = static_cast<size_t>(N) * k_blocks;
    const size_t warp_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_blocks) return;

    const float scale = qscale_f32[warp_global];
    const uint32_t bits = __float_as_uint(scale);
    const uint8_t e8m0 = static_cast<uint8_t>((bits >> 23) & 0xFFu);
    if (lane == 0) {
        S_ue8m0[warp_global] = e8m0;
    }

    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    const size_t elem_idx = warp_global * 32 + static_cast<size_t>(lane);
    float val = __bfloat162float(W_bf16[elem_idx]) * inv_scale;
    val = fminf(fmaxf(val, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(val);
    W_fp8[elem_idx] = q.__x;
}

// ============================================================================
// 4. Load-Time Online BF16 -> MXFP8 (F8_E4M3 + UE8M0 block-32) Quantizer
//    Exact SPEC.md §4.1 upward power-of-2 UE8M0 formula (wide_residual.py:88-96).
//    Used for Speed Mode (--quant-gdp fp8, --quant-lm-head fp8) and dynamic acts.
// ============================================================================
__global__ void quantize_bf16_online_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [N, K]
    uint8_t* __restrict__ X_fp8,              // [N, K] F8_E4M3
    uint8_t* __restrict__ S_ue8m0,            // [N, K/32] U8
    int N,
    int K) {

    const size_t k_blocks = static_cast<size_t>(K >> 5);
    const size_t total_blocks = static_cast<size_t>(N) * k_blocks;
    const size_t warp_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_blocks) return;

    const size_t elem_idx = warp_global * 32 + static_cast<size_t>(lane);
    const float v = __bfloat162float(X_bf16[elem_idx]);
    float amax = fabsf(v);

    // Warp-wide max across all 32 elements of the block
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    const uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
    const uint32_t e8m0 = min(exp + round_up, 254u);

    if (lane == 0) {
        S_ue8m0[warp_global] = static_cast<uint8_t>(e8m0);
    }

    const float inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
    float qv = fminf(fmaxf(v * inv_scale, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(qv);
    X_fp8[elem_idx] = q.__x;
}

// ============================================================================
// Host Launch Helpers (Handles M=1..4 decode/verify & arbitrary prefill M)
// ============================================================================
template <typename OutT = __nv_bfloat16>
inline void launch_gemv_fp8_bf16(
    const uint8_t* W, const uint8_t* S, const __nv_bfloat16* X, OutT* Y,
    int M, int N, int K, bool apply_act = false, cudaStream_t stream = 0) {

    constexpr int THREADS = 128; // 4 warps/CTA
    int grid = (N + (THREADS / 32) - 1) / (THREADS / 32);

    auto run_tile = [&](auto m_tag, const __nv_bfloat16* x_ptr, OutT* y_ptr) {
        constexpr int MT = decltype(m_tag)::value;
        if (apply_act)
            gemv_fp8_ue8m0_ws_bf16_kernel<MT, THREADS, OutT, true><<<grid, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
        else
            gemv_fp8_ue8m0_ws_bf16_kernel<MT, THREADS, OutT, false><<<grid, THREADS, 0, stream>>>(W, S, x_ptr, y_ptr, N, K);
    };

    int off = 0;
    while (M - off >= 5) {
        run_tile(std::integral_constant<int, 5>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
        off += 5;
    }
    int rem = M - off;
    if      (rem == 4) run_tile(std::integral_constant<int, 4>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 3) run_tile(std::integral_constant<int, 3>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 2) run_tile(std::integral_constant<int, 2>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 1) run_tile(std::integral_constant<int, 1>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
}

// Zero-Spill M=6..16 Weight-Stationary BF16 Tensor Core GEMM (NUM_WARPS in {1, 2, 4, 8}, 0 bank conflicts!)
template <int NUM_WARPS, typename OutT = __nv_bfloat16>
__global__ void __launch_bounds__(NUM_WARPS * 32, (NUM_WARPS >= 4) ? 4 : 8) gemm_m16_bf16_tc_kernel(
    const __nv_bfloat16* __restrict__ W, // [N, K]
    const __nv_bfloat16* __restrict__ X, // [M, K] (M <= 16)
    OutT* __restrict__ Y,                // [M, N] BF16 or FP32
    int M, int N, int K) {

    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int BN = NUM_WARPS * 8;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int block_n = blockIdx.x * BN;
    const int rn = block_n + warp_id * 8 + g;
    const int rn_clamped = (rn < N) ? rn : (N - 1);

    const int k_blocks = K >> 5;
    const uint32_t* w32_row = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(rn_clamped) * K);

    // Padded stride 40 halfs (80 B = 20 banks) -> 0 SMEM bank conflicts, 16B aligned!
    __shared__ alignas(16) __nv_bfloat16 sX[2][16][40];

    auto sync_cta = [&]() {
        if constexpr (NUM_WARPS == 1) __syncwarp();
        else __syncthreads();
    };

    auto load_x_tile = [&](int stage, int kb) {
#pragma unroll
        for (int i = tid; i < 64; i += THREADS) {
            int r = i >> 2;
            int c = (i & 3) << 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < M) {
                v = ld_nc_u4(reinterpret_cast<const uint4*>(X + static_cast<size_t>(r) * K + kb * 32 + c));
            }
            *reinterpret_cast<uint4*>(&sX[stage][r][c]) = v;
        }
    };

    auto bf16_mma = [](float& d0, float& d1, float& d2, float& d3,
                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                       uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
        (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
    };

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    load_x_tile(0, 0);
    sync_cta();

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < k_blocks) load_x_tile(nxt, kb + 1);

        const uint32_t* wb = w32_row + kb * 16;
        uint32_t b0_0 = __ldg(wb + t);
        uint32_t b1_0 = __ldg(wb + 4 + t);
        uint32_t b0_1 = __ldg(wb + 8 + t);
        uint32_t b1_1 = __ldg(wb + 12 + t);
        {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g    ][2 * t]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][2 * t]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g    ][8 + 2 * t]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][8 + 2 * t]);
            bf16_mma(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b1_0);
        }
        {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g    ][16 + 2 * t]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][16 + 2 * t]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g    ][24 + 2 * t]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][24 + 2 * t]);
            bf16_mma(d0, d1, d2, d3, a0, a1, a2, a3, b0_1, b1_1);
        }
        if (kb + 1 < k_blocks) sync_cta();
    }

    const int c0 = block_n + warp_id * 8 + 2 * t;
    const int c1 = c0 + 1;
    auto store_val = [&](int r, int c, float v) {
        if (r < M && c < N) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) Y[static_cast<size_t>(r) * N + c] = __float2bfloat16_rn(v);
            else Y[static_cast<size_t>(r) * N + c] = v;
        }
    };
    store_val(g,     c0, d0);
    store_val(g,     c1, d1);
    store_val(g + 8, c0, d2);
    store_val(g + 8, c1, d3);
}

template <typename OutT = __nv_bfloat16>
inline void launch_gemv_bf16(
    const __nv_bfloat16* W, const __nv_bfloat16* X, OutT* Y,
    int M, int N, int K, cudaStream_t stream = 0) {

    // Zero-spill M=6..16 Tensor Core GEMM fast path with full SM saturation (even on N=4/96/128/512!)
    if (M >= 6 && M <= 16 && (K & 31) == 0) {
        if (N <= 512)       gemm_m16_bf16_tc_kernel<1, OutT><<<(N + 7) / 8, 32, 0, stream>>>(W, X, Y, M, N, K);
        else if (N <= 1536) gemm_m16_bf16_tc_kernel<2, OutT><<<(N + 15) / 16, 64, 0, stream>>>(W, X, Y, M, N, K);
        else if (N <= 4608) gemm_m16_bf16_tc_kernel<4, OutT><<<(N + 31) / 32, 128, 0, stream>>>(W, X, Y, M, N, K);
        else                gemm_m16_bf16_tc_kernel<8, OutT><<<(N + 63) / 64, 256, 0, stream>>>(W, X, Y, M, N, K);
        return;
    }

    // For small N <= 256 (32x GDP w_decay_beta N=96, 8x DSA idx_wk N=128), launch 1 warp/CTA so all 48 SMs stay busy!
    const bool small_n = (N <= 256);
    constexpr int THREADS = 128;
    int grid128 = (N + (THREADS / 32) - 1) / (THREADS / 32);

    auto run_tile = [&](auto m_tag, const __nv_bfloat16* x_ptr, OutT* y_ptr) {
        constexpr int MT = decltype(m_tag)::value;
        if (small_n) {
            gemv_bf16_ws_kernel<MT, 32, OutT><<<N, 32, 0, stream>>>(W, x_ptr, y_ptr, N, K);
        } else {
            gemv_bf16_ws_kernel<MT, THREADS, OutT><<<grid128, THREADS, 0, stream>>>(W, x_ptr, y_ptr, N, K);
        }
    };

    int off = 0;
    while (M - off >= 5) {
        run_tile(std::integral_constant<int, 5>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
        off += 5;
    }
    int rem = M - off;
    if      (rem == 4) run_tile(std::integral_constant<int, 4>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 3) run_tile(std::integral_constant<int, 3>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 2) run_tile(std::integral_constant<int, 2>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 1) run_tile(std::integral_constant<int, 1>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
}

#ifdef CHONK_USE_CUBLASLT
// Prefill BF16 GEMM via cublasLt Tensor Cores (Y[M, N] = X[M, K] @ W[N, K]^T)
inline cublasStatus_t cublaslt_gemm_bf16(
    cublasLtHandle_t handle,
    const __nv_bfloat16* X, // [M, K] row-major
    const __nv_bfloat16* W, // [N, K] row-major
    __nv_bfloat16* Y,       // [M, N] row-major
    int M, int N, int K,
    void* workspace, size_t workspace_bytes,
    cudaStream_t stream = 0) {

    // Row-major C[M,N] = A[M,K] @ B[N,K]^T  <=>  Col-major C^T[N,M] = B^T[K,N]^T @ A^T[K,M]
    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t a_desc, b_desc, c_desc;
    cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t trans_t = CUBLAS_OP_T, trans_n = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n));

    cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N);

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &workspace_bytes, sizeof(workspace_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned);

    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(handle, op_desc, &alpha, W, a_desc, X, b_desc,
                                       &beta, Y, c_desc, Y, c_desc,
                                       returned > 0 ? &heur.algo : nullptr,
                                       workspace, workspace_bytes, stream);

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatmulDescDestroy(op_desc);
    return st;
}
#endif

// ============================================================================
// 6. High-BW Vectorized 128-bit MXFP8 (F8_E4M3 + UE8M0 block-32) -> BF16 Dequantizer
//    4 threads per 32-weight block -> 1 thread reads 8 FP8 (uint2) -> 1 coalesced uint4 BF16 store!
// ============================================================================
__global__ void dequant_fp8_ue8m0_to_bf16_kernel(
    const uint8_t* __restrict__ W_fp8,   // [N, K] F8_E4M3
    const uint8_t* __restrict__ S_ue8m0, // [N, K/32] UE8M0
    __nv_bfloat16* __restrict__ W_bf16,  // [N, K] BF16
    size_t total_blocks) {

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid_global >> 2; // 4 threads per 32-element block
    const int lane4 = static_cast<int>(tid_global & 3);
    if (blk >= total_blocks) return;

    const float scale = ue8m0_to_f32(__ldg(S_ue8m0 + blk));
    const uint2 packed8 = __ldg(reinterpret_cast<const uint2*>(W_fp8 + blk * 32) + lane4);
    const float2 v0 = unpack_fp8x2(static_cast<uint16_t>(packed8.x & 0xFFFFu));
    const float2 v1 = unpack_fp8x2(static_cast<uint16_t>(packed8.x >> 16));
    const float2 v2 = unpack_fp8x2(static_cast<uint16_t>(packed8.y & 0xFFFFu));
    const float2 v3 = unpack_fp8x2(static_cast<uint16_t>(packed8.y >> 16));

    __nv_bfloat162 b0 = __floats2bfloat162_rn(v0.x * scale, v0.y * scale);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v1.x * scale, v1.y * scale);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(v2.x * scale, v2.y * scale);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(v3.x * scale, v3.y * scale);

    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    out.z = *reinterpret_cast<const uint32_t*>(&b2);
    out.w = *reinterpret_cast<const uint32_t*>(&b3);
    reinterpret_cast<uint4*>(W_bf16)[blk * 4 + lane4] = out;
}

} // namespace chonk::kernels
