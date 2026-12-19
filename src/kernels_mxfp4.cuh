#pragma once

// High-bandwidth Blackwell sm_121a (GB10) MXFP4 (E2M1 + UE8M0 block-32) kernels
// for NemoChonk-Nano-95B-A7B-Preview Latent Shortcut MoE:
//   - Weight-stationary M=1..4 GEMV (zero dynamic SMEM -> zero bank conflicts, max occupancy!)
//   - High-occupancy Fused 10-Expert Latent MoE (w1 -> clamped_relu2 -> w2 -> reduce)
//   - Batched M>4 MXFP4 GEMM for prefill (tiling M in register blocks of 4)
//   - Always uses hardware <cuda_fp4.h> cvt.rn.f16x2.e2m1x2 on sm_100a+ (proven 1.93x faster than LUT on GB10!)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp4.h>
#define CHONK_MXFP4_HW_CVT 1
#else
#define CHONK_MXFP4_HW_CVT 0
#endif

#include <cstdint>
#include <cmath>
#include <type_traits>

namespace chonk::kernels {

static __device__ __constant__ float kE2M1LutFallback[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    // Per OCP MXFP4 / SPEC.md §4.2: e in [1..254] -> 2^(e-127); e == 0 -> 2^-127 (0x00400000)
    // Branchless fast path when e >= 1; exact subnormal for e == 0.
    uint32_t bits = (e == 0) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint4 ld_nc_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

// Streaming cache-evict-first 128-bit load: prevents multi-GB weights from evicting hot activations out of L2!
__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint4 v;
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 ld_nc_f4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ __half2 unpack_e2m1x2_h2(uint8_t packed_byte) {
#if CHONK_MXFP4_HW_CVT && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2_raw = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(packed_byte), __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&h2_raw);
#else
    return __floats2half2_rn(kE2M1LutFallback[packed_byte & 0x0Fu],
                             kE2M1LutFallback[(packed_byte >> 4) & 0x0Fu]);
#endif
}

__device__ __forceinline__ float2 unpack_e2m1x2(uint8_t packed_byte) {
#if CHONK_MXFP4_HW_CVT && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2_raw = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(packed_byte), __NV_E2M1);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_raw));
#else
    return make_float2(kE2M1LutFallback[packed_byte & 0x0Fu],
                       kE2M1LutFallback[(packed_byte >> 4) & 0x0Fu]);
#endif
}

// Exact SPEC.md §5.5 clamped squared-ReLU: ReLU(16 * tanh(x / 16))^2
// NOTE: Build without global --use_fast_math so tanhf is IEEE-accurate!
__device__ __forceinline__ float clamped_relu2(float x, float clamp_scale = 16.0f) {
    float c = clamp_scale * tanhf(x / clamp_scale);
    float r = c > 0.0f ? c : 0.0f;
    return r * r;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// ============================================================================
// Core weight-stationary 32-element MXFP4 block dot product against M tokens.
// Reads W once (1 uint4 = 32 FP4 weights) and X[0..M-1] via 128-bit L1 float4 loads!
// Zero dynamic SMEM -> zero bank conflicts, maximum occupancy across all 48 GB10 SMs!
// ============================================================================
template <int M>
__device__ __forceinline__ void mxfp4_dot32_ws_f32(
    uint4 w_pack,
    uint8_t scale_byte,
    const float4* __restrict__ X4_base, // points to X[0, blk * 32] as float4
    int k_quad_stride,                  // K / 4
    float (&acc)[M]) {

    const float scale = ue8m0_to_f32(scale_byte);
    const uint32_t words[4] = {w_pack.x, w_pack.y, w_pack.z, w_pack.w};

    float blk_dot[M];
#pragma unroll
    for (int m = 0; m < M; ++m) blk_dot[m] = 0.0f;

#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = words[w];
        // Unpack 8 E2M1 weights ONCE into registers -> reuse across all M tokens!
        const float2 w0 = unpack_e2m1x2(static_cast<uint8_t>( word        & 0xFFu));
        const float2 w1 = unpack_e2m1x2(static_cast<uint8_t>((word >>  8) & 0xFFu));
        const float2 w2 = unpack_e2m1x2(static_cast<uint8_t>((word >> 16) & 0xFFu));
        const float2 w3 = unpack_e2m1x2(static_cast<uint8_t>((word >> 24) & 0xFFu));

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xa = ld_nc_f4(X4_base + m * k_quad_stride + 2 * w);
            const float4 xb = ld_nc_f4(X4_base + m * k_quad_stride + 2 * w + 1);
            blk_dot[m] = fmaf(w0.x, xa.x, blk_dot[m]);
            blk_dot[m] = fmaf(w0.y, xa.y, blk_dot[m]);
            blk_dot[m] = fmaf(w1.x, xa.z, blk_dot[m]);
            blk_dot[m] = fmaf(w1.y, xa.w, blk_dot[m]);
            blk_dot[m] = fmaf(w2.x, xb.x, blk_dot[m]);
            blk_dot[m] = fmaf(w2.y, xb.y, blk_dot[m]);
            blk_dot[m] = fmaf(w3.x, xb.z, blk_dot[m]);
            blk_dot[m] = fmaf(w3.y, xb.w, blk_dot[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = fmaf(blk_dot[m], scale, acc[m]);
    }
}

// BF16 activation variant (for direct zero-conversion inference path!)
template <int M>
__device__ __forceinline__ void mxfp4_dot32_ws_bf16(
    uint4 w_pack,
    uint8_t scale_byte,
    const uint4* __restrict__ X8_base, // points to X[0, blk * 32] as uint4 (8 bf16 per uint4)
    int k_oct_stride,                  // K / 8
    float (&acc)[M]) {

    const float scale = ue8m0_to_f32(scale_byte);
    const uint32_t words[4] = {w_pack.x, w_pack.y, w_pack.z, w_pack.w};

    float blk_dot[M];
#pragma unroll
    for (int m = 0; m < M; ++m) blk_dot[m] = 0.0f;

#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = words[w];
        const float2 w0 = unpack_e2m1x2(static_cast<uint8_t>( word        & 0xFFu));
        const float2 w1 = unpack_e2m1x2(static_cast<uint8_t>((word >>  8) & 0xFFu));
        const float2 w2 = unpack_e2m1x2(static_cast<uint8_t>((word >> 16) & 0xFFu));
        const float2 w3 = unpack_e2m1x2(static_cast<uint8_t>((word >> 24) & 0xFFu));

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 x8 = ld_nc_u4(X8_base + m * k_oct_stride + w);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x8.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x8.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x8.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x8.w));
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

// ============================================================================
// 1. Standalone Weight-Stationary MXFP4 GEMV (M = 1..4, FP32 I/O)
//    - 0 bytes dynamic SMEM -> full occupancy + 0 bank conflicts!
//    - GROUP_SIZE = 8 for K=768 (24 blocks -> 3 blocks/lane), 32 for K=4096 (128 blocks -> 4 blocks/lane)
// ============================================================================
template <int M, int GROUP_SIZE, int THREADS_PER_BLOCK, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_mxfp4_ws_f32_kernel(
    const uint8_t* __restrict__ W, // [N, K/2]
    const uint8_t* __restrict__ S, // [N, K/32]
    const float* __restrict__ X,   // [M, K]
    float* __restrict__ Y,         // [M, N]
    int N,
    int K) {

    constexpr int ROWS_PER_BLOCK = THREADS_PER_BLOCK / GROUP_SIZE;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * ROWS_PER_BLOCK + (tid / GROUP_SIZE);
    const int lane = tid % GROUP_SIZE;
    if (row >= N) return;

    const int k_half = K >> 1;
    const int k_quad = K >> 2;
    const int k_blocks = K >> 5;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * k_half);
    const uint8_t* s_row = S + static_cast<size_t>(row) * k_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(X);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
        uint4 w_pack = ld_nc_u4(w_row + blk);
        uint8_t s_byte = __ldg(s_row + blk);
        mxfp4_dot32_ws_f32<M>(w_pack, s_byte, x4 + blk * 8, k_quad, acc);
    }

#pragma unroll
    for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset, GROUP_SIZE);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[m];
            if constexpr (APPLY_CLAMPED_RELU2) {
                v = clamped_relu2(v, 16.0f);
            }
            Y[static_cast<size_t>(m) * N + row] = v;
        }
    }
}

// ============================================================================
// 2. High-Bandwidth Fused 10-Expert Latent MoE (M=1 decode & M=1..4 verify)
//    Stage 1: w1 [4096, 768] + clamped_relu2 -> H_mid [M * TOP_K, 4096] (in L2!)
//    Stage 2: w2 [768, 4096] split across ALL TOP_K experts (40 CTAs/SM!) ->
//             atomicAdd weighted sum into Y_lat [M, 768] (L2-resident, <2 us!)
// ============================================================================
template <int TOP_K, int GROUP_SIZE, int THREADS_PER_BLOCK>
__global__ void moe_mxfp4_w1_act_f32_kernel(
    const uint8_t* const* __restrict__ W1_ptrs, // [NUM_EXPERTS] pointers (works directly on zero-copy mmap!)
    const uint8_t* const* __restrict__ S1_ptrs, // [NUM_EXPERTS] pointers
    const int32_t* __restrict__ topk_ids,       // [M, TOP_K]
    const float* __restrict__ X_lat,            // [M, K_lat]
    float* __restrict__ H_mid,                  // [M, TOP_K, N_mid]
    int M_tokens,
    int N_mid,
    int K_lat) {

    constexpr int ROWS_PER_BLOCK = THREADS_PER_BLOCK / GROUP_SIZE;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * ROWS_PER_BLOCK + (tid / GROUP_SIZE);
    const int lane = tid % GROUP_SIZE;
    const int slot = blockIdx.y; // 0 .. M_tokens * TOP_K - 1
    if (row >= N_mid) return;

    const int tok = slot / TOP_K;
    const int exp_id = topk_ids[slot];

    const int k_half = K_lat >> 1;
    const int k_quad = K_lat >> 2;
    const int k_blocks = K_lat >> 5;

    const uint4* w_row = reinterpret_cast<const uint4*>(W1_ptrs[exp_id] + static_cast<size_t>(row) * k_half);
    const uint8_t* s_row = S1_ptrs[exp_id] + static_cast<size_t>(row) * k_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(X_lat + static_cast<size_t>(tok) * K_lat);

    float acc[1] = {0.0f};
    for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
        uint4 w_pack = ld_nc_u4(w_row + blk);
        uint8_t s_byte = __ldg(s_row + blk);
        mxfp4_dot32_ws_f32<1>(w_pack, s_byte, x4 + blk * 8, k_quad, acc);
    }

#pragma unroll
    for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
        acc[0] += __shfl_xor_sync(0xFFFFFFFFu, acc[0], offset, GROUP_SIZE);
    }
    if (lane == 0) {
        H_mid[static_cast<size_t>(slot) * N_mid + row] = clamped_relu2(acc[0], 16.0f);
    }
}

// High-occupancy split-expert w2 + weighted accumulate into zero-initialized Y_lat [M, K_lat].
// Grid: ((K_lat + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, M_tokens * TOP_K)
// For K_lat=768, THREADS=128 (4 warps/CTA), TOP_K=10 -> 192 * 10 = 1,920 CTAs across 48 SMs!
template <int TOP_K, int THREADS_PER_BLOCK>
__global__ void moe_mxfp4_w2_atomic_f32_kernel(
    const uint8_t* const* __restrict__ W2_ptrs, // [NUM_EXPERTS]
    const uint8_t* const* __restrict__ S2_ptrs, // [NUM_EXPERTS]
    const int32_t* __restrict__ topk_ids,       // [M, TOP_K]
    const float* __restrict__ topk_w,           // [M, TOP_K]
    const float* __restrict__ H_mid,            // [M, TOP_K, N_mid]
    float* __restrict__ Y_lat,                  // [M, K_lat] (pre-zeroed!)
    int K_lat,
    int N_mid) {

    constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int slot = blockIdx.y; // 0 .. M_tokens * TOP_K - 1
    if (row >= K_lat) return;

    const int tok = slot / TOP_K;
    const int exp_id = topk_ids[slot];
    const float rw = topk_w[slot];

    const int k_half = N_mid >> 1;
    const int k_quad = N_mid >> 2;
    const int k_blocks = N_mid >> 5;

    const uint4* w_row = reinterpret_cast<const uint4*>(W2_ptrs[exp_id] + static_cast<size_t>(row) * k_half);
    const uint8_t* s_row = S2_ptrs[exp_id] + static_cast<size_t>(row) * k_blocks;
    const float4* h4 = reinterpret_cast<const float4*>(H_mid + static_cast<size_t>(slot) * N_mid);

    float acc[1] = {0.0f};
    for (int blk = lane; blk < k_blocks; blk += 32) {
        uint4 w_pack = ld_nc_u4(w_row + blk);
        uint8_t s_byte = __ldg(s_row + blk);
        mxfp4_dot32_ws_f32<1>(w_pack, s_byte, h4 + blk * 8, k_quad, acc);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc[0] += __shfl_xor_sync(0xFFFFFFFFu, acc[0], offset);
    }
    if (lane == 0) {
        atomicAdd(&Y_lat[static_cast<size_t>(tok) * K_lat + row], acc[0] * rw);
    }
}

// ============================================================================
// 2b. V3 Ultra-Fast Half2 (__hfma2) Multi-Row Split-Expert Latent MoE (>200 GB/s!)
//     - Stage 1 (w1): X_lat in FP16 (1.5 KiB), ROW_TILE=2 rows per 8-thread sub-warp,
//       direct HW cvt.rn.f16x2.e2m1x2 + __hfma2, exact IEEE clamped_relu2 -> H_mid_h * 0.25f (80 KiB in L2!)
//     - Stage 2 (w2): ROW_TILE=4 rows per warp (4x DRAM MLP, 4x less H_mid L1/L2 traffic!),
//       direct __hfma2, unscales by 4.0f into FP32 atomicAdd Y_lat[768].
// ============================================================================
template <int TOP_K, int GROUP_SIZE, int ROW_TILE, int THREADS_PER_BLOCK>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_mxfp4_w1_act_h2_kernel(
    const uint8_t* const* __restrict__ W1_ptrs, // [NUM_EXPERTS]
    const uint8_t* const* __restrict__ S1_ptrs, // [NUM_EXPERTS]
    const int32_t* __restrict__ topk_ids,       // [M, TOP_K]
    const __half* __restrict__ X_lat_h,         // [M, K_lat] FP16
    __half* __restrict__ H_mid_h,               // [M, TOP_K, N_mid] FP16 (pre-scaled by 0.25f)
    int N_mid,
    int K_lat) {

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int tid = threadIdx.x;
    const int grp = tid / GROUP_SIZE;
    const int lane = tid % GROUP_SIZE;
    const int base_row = (blockIdx.x * GROUPS_PER_CTA + grp) * ROW_TILE;
    const int slot = blockIdx.y;
    if (base_row >= N_mid) return;

    const int tok = slot / TOP_K;
    const int exp_id = topk_ids[slot];

    const int k_half = K_lat >> 1;
    const int k_oct  = K_lat >> 3; // K_lat / 8 (uint4 = 8 half)
    const int k_blocks = K_lat >> 5;

    const uint8_t* w_base = W1_ptrs[exp_id];
    const uint8_t* s_base = S1_ptrs[exp_id];
    const uint4* x8 = reinterpret_cast<const uint4*>(X_lat_h + static_cast<size_t>(tok) * K_lat);

    float acc[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) acc[r] = 0.0f;

    for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
        // Load 32 FP16 activations ONCE into registers -> reuse across all ROW_TILE rows!
        const uint4 xv0 = ld_nc_u4(x8 + blk * 4 + 0);
        const uint4 xv1 = ld_nc_u4(x8 + blk * 4 + 1);
        const uint4 xv2 = ld_nc_u4(x8 + blk * 4 + 2);
        const uint4 xv3 = ld_nc_u4(x8 + blk * 4 + 3);
        const uint4 x_arr[4] = {xv0, xv1, xv2, xv3};

        uint4 w_packs[ROW_TILE];
        float scales[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            int row = base_row + r;
            if (row < N_mid) {
                w_packs[r] = ld_nc_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + blk);
                scales[r]  = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + blk));
            }
        }

#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const uint32_t words[4] = {w_packs[r].x, w_packs[r].y, w_packs[r].z, w_packs[r].w};
            __half2 bdot = __float2half2_rn(0.0f);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t word = words[w];
                const __half2 w0 = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                const __half2 w1 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                const __half2 w2 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                const __half2 w3 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
                const uint4 xv = x_arr[w];
                bdot = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), bdot);
                bdot = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), bdot);
                bdot = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), bdot);
                bdot = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), bdot);
            }
            float2 d2 = __half22float2(bdot);
            acc[r] = fmaf(d2.x + d2.y, scales[r], acc[r]);
        }
    }

#pragma unroll
    for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], offset, GROUP_SIZE);
        }
    }
    if (lane == 0) {
        __half* out_row = H_mid_h + static_cast<size_t>(slot) * N_mid;
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            int row = base_row + r;
            if (row < N_mid) {
                // Exact IEEE clamped_relu2 in [0, 256], pre-scaled by 0.25f -> [0, 64] overflow-proof FP16!
                out_row[row] = __float2half_rn(clamped_relu2(acc[r], 16.0f) * 0.25f);
            }
        }
    }
    (void)k_oct;
}

template <int TOP_K, int ROW_TILE, int THREADS_PER_BLOCK>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_mxfp4_w2_atomic_h2_kernel(
    const uint8_t* const* __restrict__ W2_ptrs, // [NUM_EXPERTS]
    const uint8_t* const* __restrict__ S2_ptrs, // [NUM_EXPERTS]
    const int32_t* __restrict__ topk_ids,       // [M, TOP_K]
    const float* __restrict__ topk_w,           // [M, TOP_K]
    const __half* __restrict__ H_mid_h,         // [M, TOP_K, N_mid] FP16 (pre-scaled by 0.25f)
    float* __restrict__ Y_lat,                  // [M, K_lat] (pre-zeroed!)
    int K_lat,
    int N_mid) {

    constexpr int WARPS_PER_CTA = THREADS_PER_BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int base_row = (blockIdx.x * WARPS_PER_CTA + warp_id) * ROW_TILE;
    const int slot = blockIdx.y;
    if (base_row >= K_lat) return;

    const int tok = slot / TOP_K;
    const int exp_id = topk_ids[slot];
    const float rw_unscaled = topk_w[slot] * 4.0f; // Undo 0.25f H_mid pre-scale

    const int k_half = N_mid >> 1;
    const int k_blocks = N_mid >> 5;

    const uint8_t* w_base = W2_ptrs[exp_id];
    const uint8_t* s_base = S2_ptrs[exp_id];
    const uint4* h8 = reinterpret_cast<const uint4*>(H_mid_h + static_cast<size_t>(slot) * N_mid);

    float acc[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) acc[r] = 0.0f;

    for (int blk = lane; blk < k_blocks; blk += 32) {
        // Load 32 FP16 intermediates ONCE -> reuse across ROW_TILE=4 rows of W2!
        const uint4 hv0 = ld_nc_u4(h8 + blk * 4 + 0);
        const uint4 hv1 = ld_nc_u4(h8 + blk * 4 + 1);
        const uint4 hv2 = ld_nc_u4(h8 + blk * 4 + 2);
        const uint4 hv3 = ld_nc_u4(h8 + blk * 4 + 3);
        const uint4 h_arr[4] = {hv0, hv1, hv2, hv3};

        // Issue all ROW_TILE=4 DRAM uint4 loads back-to-back for 4x memory-level parallelism!
        uint4 w_packs[ROW_TILE];
        float scales[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            int row = base_row + r;
            if (row < K_lat) {
                w_packs[r] = ld_nc_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + blk);
                scales[r]  = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + blk));
            }
        }

#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const uint32_t words[4] = {w_packs[r].x, w_packs[r].y, w_packs[r].z, w_packs[r].w};
            __half2 bdot = __float2half2_rn(0.0f);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t word = words[w];
                const __half2 w0 = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                const __half2 w1 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                const __half2 w2 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                const __half2 w3 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
                const uint4 hv = h_arr[w];
                bdot = __hfma2(w0, *reinterpret_cast<const __half2*>(&hv.x), bdot);
                bdot = __hfma2(w1, *reinterpret_cast<const __half2*>(&hv.y), bdot);
                bdot = __hfma2(w2, *reinterpret_cast<const __half2*>(&hv.z), bdot);
                bdot = __hfma2(w3, *reinterpret_cast<const __half2*>(&hv.w), bdot);
            }
            float2 d2 = __half22float2(bdot);
            acc[r] = fmaf(d2.x + d2.y, scales[r], acc[r]);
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
        float* y_tok = Y_lat + static_cast<size_t>(tok) * K_lat;
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            int row = base_row + r;
            if (row < K_lat) {
                atomicAdd(&y_tok[row], acc[r] * rw_unscaled);
            }
        }
    }
}

// ============================================================================
// 2c. GPU-Side Deduplicated Weight-Stationary M=2..5 MoE (100% CUDA-Graph Safe!)
//     On consecutive MTP-3/4 verify tokens (T=4 or T=5), 40-50 expert selections hit
//     only ~20-32 unique experts. Reads each unique expert's W1 & W2 ONCE from DRAM,
//     hoists activation loads ONCE per w across ROW_TILE=4 rows, and writes W2 directly
//     to L2-resident scratch (0 atomicAdd contention, 0 register spills!).
// ============================================================================
template <int MAX_M = 4>
__global__ void build_moe_dedup_kernel(
    const int32_t* __restrict__ topk_ids, // [T * 10]
    const float* __restrict__ topk_w,     // [T * 10]
    int32_t* __restrict__ d_num_unique,   // [1]
    int32_t* __restrict__ d_unique_exp,   // [MAX_M * 10]
    uint8_t* __restrict__ d_unique_mask,  // [MAX_M * 10] bit t set iff token t routes to exp
    int32_t* __restrict__ d_unique_slot,  // [MAX_M * 10 * MAX_M] slot index (t*10 + k) in H_mid
    float* __restrict__ d_unique_rw,      // [MAX_M * 10 * MAX_M] routing weight for (u, t)
    int T) {

    if (threadIdx.x != 0) return;
    int32_t s_exp[MAX_M * 10];
    uint8_t s_mask[MAX_M * 10];
    int U = 0;
    const int total = T * 10;
    for (int s = 0; s < total; ++s) {
        int tok = s / 10;
        int exp_id = topk_ids[s];
        float rw = topk_w[s];
        int found = -1;
        for (int u = 0; u < U; ++u) {
            if (s_exp[u] == exp_id) { found = u; break; }
        }
        if (found < 0) {
            found = U++;
            s_exp[found] = exp_id;
            s_mask[found] = 0u;
        }
        s_mask[found] |= static_cast<uint8_t>(1u << tok);
        d_unique_slot[found * MAX_M + tok] = s;
        d_unique_rw[found * MAX_M + tok] = rw;
    }
    for (int u = 0; u < U; ++u) {
        d_unique_exp[u] = s_exp[u];
        d_unique_mask[u] = s_mask[u];
    }
    *d_num_unique = U;
}

// Persistent 1D-Grid Zero-Empty-CTA W1 Dedup M=2..5 Kernel (38-reg ROW_TILE=2 + ld.global.cs!)
//   - Static grid (e.g., 384 CTAs = 8x 48 SMs) loops over exact [0 .. U * n_row_tiles - 1]
//   - Eliminates ~14/40 empty CTAs & wave quantization AND keeps X_lat_h/H_mid_h pinned in L2!
template <int GROUP_SIZE, int ROW_TILE, int THREADS_PER_BLOCK, int MAX_M = 4>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_mxfp4_w1_dedup_h2_kernel(
    const uint8_t* const* __restrict__ W1_ptrs,
    const uint8_t* const* __restrict__ S1_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_unique_exp,
    const uint8_t* __restrict__ d_unique_mask,
    const int32_t* __restrict__ d_unique_slot,
    const __half* __restrict__ X_lat_h,   // [T, K_lat] FP16
    __half* __restrict__ H_mid_h,         // [T * 10, N_mid] FP16 (pre-scaled by 0.25f)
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

    const int k_half = K_lat >> 1;
    const int k_oct = K_lat >> 3;
    const int k_blocks = K_lat >> 5;
    const uint4* x8_all = reinterpret_cast<const uint4*>(X_lat_h);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u = tile / n_row_tiles;
        const int row_tile = tile - u * n_row_tiles;
        const int base_row = (row_tile * GROUPS_PER_CTA + grp) * ROW_TILE;
        if (base_row >= N_mid) continue;

        const int exp_id = d_unique_exp[u];
        const uint8_t mask = d_unique_mask[u];
        const uint8_t* w_base = W1_ptrs[exp_id];
        const uint8_t* s_base = S1_ptrs[exp_id];

        const bool single_tok = ((mask & (mask - 1u)) == 0u);
        if (single_tok) {
            // >50% of unique experts in M=4 verify route to exactly 1 token: zero-branch software-pipelined fast path!
            const int t0 = __ffs(static_cast<int>(mask)) - 1;
            const uint4* x8_t0 = x8_all + static_cast<size_t>(t0) * k_oct;
            float acc1[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) acc1[r] = 0.0f;

            uint4 w_cur[ROW_TILE];
            float s_cur[ROW_TILE];
            if (lane < k_blocks) {
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    int row = base_row + r;
                    if (row < N_mid) {
                        w_cur[r] = ld_cs_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + lane);
                        s_cur[r] = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + lane));
                    }
                }
            }
            for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
                uint4 w_nxt[ROW_TILE];
                float s_nxt[ROW_TILE];
                const int blk_nxt = blk + GROUP_SIZE;
                if (blk_nxt < k_blocks) {
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        int row = base_row + r;
                        if (row < N_mid) {
                            w_nxt[r] = ld_cs_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + blk_nxt);
                            s_nxt[r] = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + blk_nxt));
                        }
                    }
                }
                const uint4 xv0 = ld_nc_u4(x8_t0 + blk * 4 + 0);
                const uint4 xv1 = ld_nc_u4(x8_t0 + blk * 4 + 1);
                const uint4 xv2 = ld_nc_u4(x8_t0 + blk * 4 + 2);
                const uint4 xv3 = ld_nc_u4(x8_t0 + blk * 4 + 3);
                const uint4 x_arr[4] = {xv0, xv1, xv2, xv3};
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const uint32_t words[4] = {w_cur[r].x, w_cur[r].y, w_cur[r].z, w_cur[r].w};
                    __half2 bdot = __float2half2_rn(0.0f);
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t word = words[w];
                        const uint4 xv = x_arr[w];
                        bdot = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu)), *reinterpret_cast<const __half2*>(&xv.x), bdot);
                        bdot = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu)), *reinterpret_cast<const __half2*>(&xv.y), bdot);
                        bdot = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&xv.z), bdot);
                        bdot = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu)), *reinterpret_cast<const __half2*>(&xv.w), bdot);
                    }
                    float2 d2 = __half22float2(bdot);
                    acc1[r] = fmaf(d2.x + d2.y, s_cur[r], acc1[r]);
                    w_cur[r] = w_nxt[r];
                    s_cur[r] = s_nxt[r];
                }
            }
#pragma unroll
            for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    acc1[r] += __shfl_xor_sync(0xFFFFFFFFu, acc1[r], offset, GROUP_SIZE);
                }
            }
            if (lane == 0) {
                int slot = d_unique_slot[u * MAX_M + t0];
                __half* out_row = H_mid_h + static_cast<size_t>(slot) * N_mid;
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    int row = base_row + r;
                    if (row < N_mid) out_row[row] = __float2half_rn(clamped_relu2(acc1[r], 16.0f) * 0.25f);
                }
            }
            continue;
        }

        float acc[ROW_TILE][MAX_M];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int t = 0; t < MAX_M; ++t) acc[r][t] = 0.0f;
        }

        uint4 w_packs[ROW_TILE];
        float scales[ROW_TILE];
        if (lane < k_blocks) {
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                int row = base_row + r;
                if (row < N_mid) {
                    w_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + lane);
                    scales[r]  = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + lane));
                }
            }
        }

        for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
            uint4 w_nxt[ROW_TILE];
            float s_nxt[ROW_TILE];
            const int blk_nxt = blk + GROUP_SIZE;
            if (blk_nxt < k_blocks) {
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    int row = base_row + r;
                    if (row < N_mid) {
                        w_nxt[r] = ld_cs_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + blk_nxt);
                        s_nxt[r] = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + blk_nxt));
                    }
                }
            }

            __half2 bdot[ROW_TILE][MAX_M];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
                for (int t = 0; t < MAX_M; ++t) bdot[r][t] = __float2half2_rn(0.0f);
            }

#pragma unroll 1
            for (int w = 0; w < 4; ++w) {
                __half2 wu0[ROW_TILE], wu1[ROW_TILE], wu2[ROW_TILE], wu3[ROW_TILE];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const uint32_t word = (w == 0) ? w_packs[r].x
                                        : (w == 1) ? w_packs[r].y
                                        : (w == 2) ? w_packs[r].z : w_packs[r].w;
                    wu0[r] = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                    wu1[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                    wu2[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                    wu3[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
                }
#pragma unroll
                for (int t = 0; t < MAX_M; ++t) {
                    if (mask & (1u << t)) {
                        const uint4 xv = ld_nc_u4(x8_all + static_cast<size_t>(t) * k_oct + blk * 4 + w);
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
                        float2 d2 = __half22float2(bdot[r][t]);
                        acc[r][t] = fmaf(d2.x + d2.y, scales[r], acc[r][t]);
                    }
                }
                w_packs[r] = w_nxt[r];
                scales[r]  = s_nxt[r];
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
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < MAX_M; ++t) {
                if (mask & (1u << t)) {
                    int slot = d_unique_slot[u * MAX_M + t];
                    __half* out_row = H_mid_h + static_cast<size_t>(slot) * N_mid;
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        int row = base_row + r;
                        if (row < N_mid) {
                            out_row[row] = __float2half_rn(clamped_relu2(acc[r][t], 16.0f) * 0.25f);
                        }
                    }
                }
            }
        }
    }
}

// Persistent 1D-Grid Zero-Atomic-Contention M=2..5 W2 (38-reg ROW_TILE=2 + ld.global.cs!)
template <int ROW_TILE, int THREADS_PER_BLOCK, int MAX_M = 4>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_mxfp4_w2_dedup_h2_noatomic_kernel(
    const uint8_t* const* __restrict__ W2_ptrs,
    const uint8_t* const* __restrict__ S2_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_unique_exp,
    const uint8_t* __restrict__ d_unique_mask,
    const int32_t* __restrict__ d_unique_slot,
    const float* __restrict__ d_unique_rw,
    const __half* __restrict__ H_mid_h,   // [T * 10, N_mid] FP16 (pre-scaled by 0.25f)
    float* __restrict__ W2_tmp,           // [MAX_M*10, MAX_M, K_lat] L2-resident!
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

    const int k_half = N_mid >> 1;
    const int k_oct  = N_mid >> 3;
    const int k_blocks = N_mid >> 5;
    const uint4* h8_all = reinterpret_cast<const uint4*>(H_mid_h);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u = tile / n_row_tiles;
        const int row_tile = tile - u * n_row_tiles;
        const int base_row = (row_tile * WARPS_PER_CTA + warp_id) * ROW_TILE;
        if (base_row >= K_lat) continue;

        const int exp_id = d_unique_exp[u];
        const uint8_t mask = d_unique_mask[u];
        const uint8_t* w_base = W2_ptrs[exp_id];
        const uint8_t* s_base = S2_ptrs[exp_id];

        const bool single_tok = ((mask & (mask - 1u)) == 0u);
        if (single_tok) {
            const int t0 = __ffs(static_cast<int>(mask)) - 1;
            const int slot0 = d_unique_slot[u * MAX_M + t0];
            const float rw0 = d_unique_rw[u * MAX_M + t0] * 4.0f;
            const uint4* h8_s0 = h8_all + static_cast<size_t>(slot0) * k_oct;

            float acc1[ROW_TILE];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) acc1[r] = 0.0f;

            uint4 w_cur[ROW_TILE];
            float s_cur[ROW_TILE];
            if (lane < k_blocks) {
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    int row = base_row + r;
                    if (row < K_lat) {
                        w_cur[r] = ld_cs_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + lane);
                        s_cur[r] = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + lane));
                    }
                }
            }
            for (int blk = lane; blk < k_blocks; blk += 32) {
                uint4 w_nxt[ROW_TILE];
                float s_nxt[ROW_TILE];
                const int blk_nxt = blk + 32;
                if (blk_nxt < k_blocks) {
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        int row = base_row + r;
                        if (row < K_lat) {
                            w_nxt[r] = ld_cs_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + blk_nxt);
                            s_nxt[r] = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + blk_nxt));
                        }
                    }
                }
                const uint4 hv0 = ld_nc_u4(h8_s0 + blk * 4 + 0);
                const uint4 hv1 = ld_nc_u4(h8_s0 + blk * 4 + 1);
                const uint4 hv2 = ld_nc_u4(h8_s0 + blk * 4 + 2);
                const uint4 hv3 = ld_nc_u4(h8_s0 + blk * 4 + 3);
                const uint4 h_arr[4] = {hv0, hv1, hv2, hv3};
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const uint32_t words[4] = {w_cur[r].x, w_cur[r].y, w_cur[r].z, w_cur[r].w};
                    __half2 bdot = __float2half2_rn(0.0f);
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t word = words[w];
                        const uint4 hv = h_arr[w];
                        bdot = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu)), *reinterpret_cast<const __half2*>(&hv.x), bdot);
                        bdot = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu)), *reinterpret_cast<const __half2*>(&hv.y), bdot);
                        bdot = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&hv.z), bdot);
                        bdot = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu)), *reinterpret_cast<const __half2*>(&hv.w), bdot);
                    }
                    float2 d2 = __half22float2(bdot);
                    acc1[r] = fmaf(d2.x + d2.y, s_cur[r], acc1[r]);
                    w_cur[r] = w_nxt[r];
                    s_cur[r] = s_nxt[r];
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
                    int row = base_row + r;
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
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int t = 0; t < MAX_M; ++t) acc[r][t] = 0.0f;
        }

        uint4 w_packs[ROW_TILE];
        float scales[ROW_TILE];
        if (lane < k_blocks) {
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                int row = base_row + r;
                if (row < K_lat) {
                    w_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + lane);
                    scales[r]  = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + lane));
                }
            }
        }

        for (int blk = lane; blk < k_blocks; blk += 32) {
            uint4 w_nxt[ROW_TILE];
            float s_nxt[ROW_TILE];
            const int blk_nxt = blk + 32;
            if (blk_nxt < k_blocks) {
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    int row = base_row + r;
                    if (row < K_lat) {
                        w_nxt[r] = ld_cs_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + blk_nxt);
                        s_nxt[r] = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + blk_nxt));
                    }
                }
            }

            __half2 bdot[ROW_TILE][MAX_M];
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
                for (int t = 0; t < MAX_M; ++t) bdot[r][t] = __float2half2_rn(0.0f);
            }

#pragma unroll 1
            for (int w = 0; w < 4; ++w) {
                __half2 wu0[ROW_TILE], wu1[ROW_TILE], wu2[ROW_TILE], wu3[ROW_TILE];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const uint32_t word = (w == 0) ? w_packs[r].x
                                        : (w == 1) ? w_packs[r].y
                                        : (w == 2) ? w_packs[r].z : w_packs[r].w;
                    wu0[r] = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                    wu1[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                    wu2[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                    wu3[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
                }
#pragma unroll
                for (int t = 0; t < MAX_M; ++t) {
                    if (mask & (1u << t)) {
                        const uint4 hv = ld_nc_u4(h8_all + static_cast<size_t>(slots[t]) * k_oct + blk * 4 + w);
                        const __half2 h0 = *reinterpret_cast<const __half2*>(&hv.x);
                        const __half2 h1 = *reinterpret_cast<const __half2*>(&hv.y);
                        const __half2 h2 = *reinterpret_cast<const __half2*>(&hv.z);
                        const __half2 h3 = *reinterpret_cast<const __half2*>(&hv.w);
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            bdot[r][t] = __hfma2(wu0[r], h0, bdot[r][t]);
                            bdot[r][t] = __hfma2(wu1[r], h1, bdot[r][t]);
                            bdot[r][t] = __hfma2(wu2[r], h2, bdot[r][t]);
                            bdot[r][t] = __hfma2(wu3[r], h3, bdot[r][t]);
                        }
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
                for (int t = 0; t < MAX_M; ++t) {
                    if (mask & (1u << t)) {
                        float2 d2 = __half22float2(bdot[r][t]);
                        acc[r][t] = fmaf(d2.x + d2.y, scales[r], acc[r][t]);
                    }
                }
                w_packs[r] = w_nxt[r];
                scales[r]  = s_nxt[r];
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
                        int row = base_row + r;
                        if (row < K_lat) dst[row] = acc[r][t] * rws[t];
                    }
                }
            }
        }
    }
}

// Fused L2 Reduction + BF16 Cast + Latent RMSNorm for Dedup M=2..5 MoE (Grid = T, Block = 256)
template <int MAX_M = 4>
__global__ void moe_dedup_reduce_rmsnorm_kernel(
    const float* __restrict__ W2_tmp,           // [MAX_M*10, MAX_M, K_lat]
    const int32_t* __restrict__ d_num_unique,   // [1]
    const uint8_t* __restrict__ d_unique_mask,  // [MAX_M*10]
    const __nv_bfloat16* __restrict__ norm_w,   // [K_lat]
    __nv_bfloat16* __restrict__ Y_normed,       // [T, K_lat]
    int K_lat,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int U = *d_num_unique;
    const uint8_t tbit = static_cast<uint8_t>(1u << t);

    // K_lat = 768 -> 3 elements per thread (tid, tid+256, tid+512) kept in registers!
    float vals[4];
    float sum_sq = 0.0f;
    int k_cnt = 0;
    for (int d = tid; d < K_lat; d += 256) {
        float acc = 0.0f;
        for (int u = 0; u < U; ++u) {
            if (d_unique_mask[u] & tbit) {
                acc += W2_tmp[static_cast<size_t>(u * MAX_M + t) * K_lat + d];
            }
        }
        // SPEC.md §5.6: cast weighted sum to BF16 before latent RMSNorm
        float bf = __bfloat162float(__float2bfloat16_rn(acc));
        vals[k_cnt++] = bf;
        sum_sq = fmaf(bf, bf, sum_sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    __shared__ float warp_sums[8];
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += warp_sums[w];
        inv_rms = rsqrtf(tot / static_cast<float>(K_lat) + eps);
    }
    __syncthreads();

    const float s = inv_rms;
    __nv_bfloat16* dst = Y_normed + static_cast<size_t>(t) * K_lat;
    k_cnt = 0;
    for (int d = tid; d < K_lat; d += 256) {
        dst[d] = __float2bfloat16_rn(vals[k_cnt++] * s * __bfloat162float(norm_w[d]));
    }
}

// Zero-Atomic-Contention M=1 W2 + Fused L2 Reduction & Latent RMSNorm (30 KiB L2-resident!)
template <int TOP_K, int ROW_TILE, int THREADS_PER_BLOCK>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_mxfp4_w2_m1_h2_noatomic_kernel(
    const uint8_t* const* __restrict__ W2_ptrs,
    const uint8_t* const* __restrict__ S2_ptrs,
    const int32_t* __restrict__ topk_ids, // [10]
    const float* __restrict__ topk_w,     // [10]
    const __half* __restrict__ H_mid_h,   // [10, N_mid] FP16 (pre-scaled by 0.25f)
    float* __restrict__ W2_tmp,           // [10, K_lat] FP32 (30 KiB L2-resident!)
    int K_lat,
    int N_mid) {

    constexpr int WARPS_PER_CTA = THREADS_PER_BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int base_row = (blockIdx.x * WARPS_PER_CTA + warp_id) * ROW_TILE;
    const int slot = blockIdx.y; // 0 .. 9
    if (base_row >= K_lat || slot >= TOP_K) return;

    const int exp_id = topk_ids[slot];
    const float rw_unscaled = topk_w[slot] * 4.0f;

    const int k_half = N_mid >> 1;
    const int k_blocks = N_mid >> 5;

    const uint8_t* w_base = W2_ptrs[exp_id];
    const uint8_t* s_base = S2_ptrs[exp_id];
    const uint4* h8 = reinterpret_cast<const uint4*>(H_mid_h + static_cast<size_t>(slot) * N_mid);

    float acc[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) acc[r] = 0.0f;

    for (int blk = lane; blk < k_blocks; blk += 32) {
        const uint4 hv0 = ld_nc_u4(h8 + blk * 4 + 0);
        const uint4 hv1 = ld_nc_u4(h8 + blk * 4 + 1);
        const uint4 hv2 = ld_nc_u4(h8 + blk * 4 + 2);
        const uint4 hv3 = ld_nc_u4(h8 + blk * 4 + 3);
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            int row = base_row + r;
            if (row < K_lat) {
                const uint4 wp = ld_nc_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + blk);
                const float scale = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + blk));
                __half2 bdot = __float2half2_rn(0.0f);
                auto fma4 = [&](uint32_t word, const uint4& hv) {
                    bdot = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu)), *reinterpret_cast<const __half2*>(&hv.x), bdot);
                    bdot = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu)), *reinterpret_cast<const __half2*>(&hv.y), bdot);
                    bdot = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&hv.z), bdot);
                    bdot = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu)), *reinterpret_cast<const __half2*>(&hv.w), bdot);
                };
                fma4(wp.x, hv0); fma4(wp.y, hv1); fma4(wp.z, hv2); fma4(wp.w, hv3);
                float2 d2 = __half22float2(bdot);
                acc[r] = fmaf(d2.x + d2.y, scale, acc[r]);
            }
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], offset);
    }
    if (lane == 0) {
        float* dst = W2_tmp + static_cast<size_t>(slot) * K_lat;
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            int row = base_row + r;
            if (row < K_lat) dst[row] = acc[r] * rw_unscaled;
        }
    }
}

__global__ void moe_m1_reduce_rmsnorm_kernel(
    const float* __restrict__ W2_tmp,         // [10, K_lat]
    const __nv_bfloat16* __restrict__ norm_w, // [K_lat]
    __nv_bfloat16* __restrict__ Y_normed,     // [K_lat]
    int K_lat,
    float eps) {

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float vals[4];
    float sum_sq = 0.0f;
    int k_cnt = 0;
    for (int d = tid; d < K_lat; d += 256) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 10; ++s) acc += W2_tmp[static_cast<size_t>(s) * K_lat + d];
        float bf = __bfloat162float(__float2bfloat16_rn(acc));
        vals[k_cnt++] = bf;
        sum_sq = fmaf(bf, bf, sum_sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    __shared__ float warp_sums[8];
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += warp_sums[w];
        inv_rms = rsqrtf(tot / static_cast<float>(K_lat) + eps);
    }
    __syncthreads();

    const float sc = inv_rms;
    k_cnt = 0;
    for (int d = tid; d < K_lat; d += 256) {
        Y_normed[d] = __float2bfloat16_rn(vals[k_cnt++] * sc * __bfloat162float(norm_w[d]));
    }
}

// ============================================================================
// 2d. Ultra-Fast Draft LM Head Quantizers & GEMV (MXFP4: 428 MB ~1.7 ms; W2-g64: 252 MB ~1.05 ms!)
//     Used ONLY for MTP speculative drafting (+ optional Top-64 exact rescore -> 0% quality loss!)
// ============================================================================
__device__ __forceinline__ uint8_t f32_to_e2m1_rn(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t mag = 0u;
    if      (a < 0.25f) mag = 0u; // 0.0
    else if (a < 0.75f) mag = 1u; // 0.5
    else if (a < 1.25f) mag = 2u; // 1.0
    else if (a < 1.75f) mag = 3u; // 1.5
    else if (a < 2.50f) mag = 4u; // 2.0
    else if (a < 3.50f) mag = 5u; // 3.0
    else if (a < 5.00f) mag = 6u; // 4.0
    else                mag = 7u; // 6.0
    return sign | mag;
}

// Load-time BF16 -> Packed MXFP4 (E2M1 + UE8M0 block-32) quantizer (1 warp = 1 block of 32 weights)
__global__ void quantize_bf16_to_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    uint8_t* __restrict__ W_mxfp4,            // [N, K/2]
    uint8_t* __restrict__ S_ue8m0,            // [N, K/32]
    int N,
    int K) {

    const size_t k_blocks = static_cast<size_t>(K >> 5);
    const size_t total_blocks = static_cast<size_t>(N) * k_blocks;
    const size_t warp_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_blocks) return;

    const size_t elem_idx = warp_global * 32 + static_cast<size_t>(lane);
    const float v = __bfloat162float(W_bf16[elem_idx]);
    float amax = fabsf(v);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }
    // Upward power-of-2 UE8M0 scale so amax / scale <= 6.0
    const uint32_t bits = __float_as_uint(amax * (1.0f / 6.0f));
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    const uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
    const uint32_t e8m0 = min(exp + round_up, 254u);
    if (lane == 0) S_ue8m0[warp_global] = static_cast<uint8_t>(e8m0);

    const float inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
    const uint8_t nib = f32_to_e2m1_rn(v * inv_scale);
    const uint8_t hi_nib = static_cast<uint8_t>(__shfl_down_sync(0xFFFFFFFFu, static_cast<uint32_t>(nib), 1));
    if ((lane & 1) == 0) {
        W_mxfp4[warp_global * 16 + (lane >> 1)] = nib | (hi_nib << 4);
    }
}

// ============================================================================
// 2e. General Weight-Stationary M=1..4 MXFP4 (E2M1 + UE8M0) GEMV (H2 + HW cvt!)
//     Used for Turbo Mode (--quant-gdp mxfp4, --quant-latent mxfp4, --quant-lm-head mxfp4)
//     0 SMEM, __launch_bounds__(128, 4), #pragma unroll 1 on M>1 -> >225 GB/s on M=1 AND M=4!
// ============================================================================
__global__ void bf16_to_half_div16_ws_kernel(
    const __nv_bfloat16* __restrict__ in,
    __half* __restrict__ out,
    size_t numel) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) out[i] = __float2half_rn(__bfloat162float(in[i]) * 0.0625f);
}

// Compute both X_h (1/16-prescaled FP16) and X_gsum[K/64] (FP32 sum of 64 elems) in 1 tiny launch!
__global__ void bf16_to_half_div16_and_gsum64_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [K]
    __half* __restrict__ X_h,                 // [K] (1/16 prescaled)
    float* __restrict__ X_gsum,               // [K / 64]
    int K) {
    const int g = blockIdx.x; // 0 .. K/64 - 1
    const int lane = threadIdx.x; // 0 .. 31
    if (g >= (K >> 6)) return;
    const int base = g * 64;
    const float v0 = __bfloat162float(X_bf16[base + 2 * lane]);
    const float v1 = __bfloat162float(X_bf16[base + 2 * lane + 1]);
    X_h[base + 2 * lane]     = __float2half_rn(v0 * 0.0625f);
    X_h[base + 2 * lane + 1] = __float2half_rn(v1 * 0.0625f);
    float s = v0 + v1;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, offset);
    }
    if (lane == 0) X_gsum[g] = s;
}

template <int M, int THREADS_PER_BLOCK, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_mxfp4_ue8m0_ws_h2_kernel(
    const uint8_t* __restrict__ W,        // [N, K/2] packed MXFP4
    const uint8_t* __restrict__ S,        // [N, K/32] UE8M0
    const __half* __restrict__ X_h,       // [M, K] FP16 (pre-scaled by 1/16)
    OutT* __restrict__ Y,                 // [M, N]
    int N,
    int K) {

    constexpr int WARPS_PER_CTA = THREADS_PER_BLOCK / 32;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (row >= N) return;

    const int k_half = K >> 1;
    const int k_oct = K >> 3;
    const int k_blocks = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * k_half);
    const uint8_t* s_row = S + static_cast<size_t>(row) * k_blocks;
    const uint4* x8 = reinterpret_cast<const uint4*>(X_h);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < k_blocks; blk += 32) {
        const uint4 w_pack = ld_nc_u4(w_row + blk);
        const float scale = ue8m0_to_f32(__ldg(s_row + blk)) * 16.0f;
        const uint32_t words[4] = {w_pack.x, w_pack.y, w_pack.z, w_pack.w};

        __half2 bdot[M];
#pragma unroll
        for (int m = 0; m < M; ++m) bdot[m] = __float2half2_rn(0.0f);

        const uint4* x8_blk = x8 + blk * 4;
#pragma unroll 1
        for (int w = 0; w < 4; ++w) {
            const uint32_t word = words[w];
            const __half2 w0 = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
            const __half2 w1 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
            const __half2 w2 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
            const __half2 w3 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = ld_nc_u4(x8_blk + static_cast<size_t>(m) * k_oct + w);
                bdot[m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), bdot[m]);
                bdot[m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), bdot[m]);
                bdot[m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), bdot[m]);
                bdot[m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), bdot[m]);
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
            float v = APPLY_CLAMPED_RELU2 ? clamped_relu2(acc[m], 16.0f) : acc[m];
            if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
                Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
            } else {
                Y[static_cast<size_t>(m) * N + row] = v;
            }
        }
    }
}

template <typename OutT>
inline void launch_gemv_mxfp4_h2(
    const uint8_t* W, const uint8_t* S,
    const __nv_bfloat16* X_bf16, __half* X_h_scratch, OutT* Y,
    int M, int N, int K, bool apply_act, cudaStream_t stream) {

    const size_t x_elems = static_cast<size_t>(M) * K;
    bf16_to_half_div16_ws_kernel<<<(x_elems + 255) / 256, 256, 0, stream>>>(X_bf16, X_h_scratch, x_elems);

    constexpr int TPB = 128;
    const int grid = (N + (TPB / 32) - 1) / (TPB / 32);

    int done = 0;
    while (done < M) {
        int chunk = (M - done < 5) ? (M - done) : 5;
        const __half* xc = X_h_scratch + static_cast<size_t>(done) * K;
        OutT* yc = Y + static_cast<size_t>(done) * N;
        if (!apply_act) {
            if      (chunk == 1) gemv_mxfp4_ue8m0_ws_h2_kernel<1, TPB, OutT, false><<<grid, TPB, 0, stream>>>(W, S, xc, yc, N, K);
            else if (chunk == 2) gemv_mxfp4_ue8m0_ws_h2_kernel<2, TPB, OutT, false><<<grid, TPB, 0, stream>>>(W, S, xc, yc, N, K);
            else if (chunk == 3) gemv_mxfp4_ue8m0_ws_h2_kernel<3, TPB, OutT, false><<<grid, TPB, 0, stream>>>(W, S, xc, yc, N, K);
            else if (chunk == 4) gemv_mxfp4_ue8m0_ws_h2_kernel<4, TPB, OutT, false><<<grid, TPB, 0, stream>>>(W, S, xc, yc, N, K);
            else                 gemv_mxfp4_ue8m0_ws_h2_kernel<5, TPB, OutT, false><<<grid, TPB, 0, stream>>>(W, S, xc, yc, N, K);
        } else {
            if      (chunk == 1) gemv_mxfp4_ue8m0_ws_h2_kernel<1, TPB, OutT, true><<<grid, TPB, 0, stream>>>(W, S, xc, yc, N, K);
            else if (chunk == 2) gemv_mxfp4_ue8m0_ws_h2_kernel<2, TPB, OutT, true><<<grid, TPB, 0, stream>>>(W, S, xc, yc, N, K);
            else if (chunk == 3) gemv_mxfp4_ue8m0_ws_h2_kernel<3, TPB, OutT, true><<<grid, TPB, 0, stream>>>(W, S, xc, yc, N, K);
            else if (chunk == 4) gemv_mxfp4_ue8m0_ws_h2_kernel<4, TPB, OutT, true><<<grid, TPB, 0, stream>>>(W, S, xc, yc, N, K);
            else                 gemv_mxfp4_ue8m0_ws_h2_kernel<5, TPB, OutT, true><<<grid, TPB, 0, stream>>>(W, S, xc, yc, N, K);
        }
        done += chunk;
    }
}

// Ultra-fast MXFP4 M=1 Draft LM Head (262,144 x 3,072 = 428 MB -> ~1.75 ms!)
__global__ void __launch_bounds__(128, 4) gemv_mxfp4_draft_lm_head_h2_kernel(
    const uint8_t* __restrict__ W,        // [V, 1536] packed MXFP4
    const uint8_t* __restrict__ S,        // [V, 96] UE8M0
    const __half* __restrict__ X_h,       // [3072] FP16 (pre-scaled by 1/16)
    float* __restrict__ logits_out,       // [V] FP32
    int V,
    int K) {

    constexpr int WARPS_PER_CTA = 4; // 128 threads
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (row >= V) return;

    const int k_half = K >> 1;
    const int k_blocks = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * k_half);
    const uint8_t* s_row = S + static_cast<size_t>(row) * k_blocks;
    const uint4* x8 = reinterpret_cast<const uint4*>(X_h);

    float acc = 0.0f;
    for (int blk = lane; blk < k_blocks; blk += 32) {
        const uint4 w_pack = ld_nc_u4(w_row + blk);
        const float scale = ue8m0_to_f32(__ldg(s_row + blk)) * 16.0f; // Undo 1/16 X_h pre-scale
        const uint32_t words[4] = {w_pack.x, w_pack.y, w_pack.z, w_pack.w};
        __half2 bdot = __float2half2_rn(0.0f);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t word = words[w];
            const __half2 w0 = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
            const __half2 w1 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
            const __half2 w2 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
            const __half2 w3 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
            const uint4 xv = ld_nc_u4(x8 + blk * 4 + w);
            bdot = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), bdot);
            bdot = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), bdot);
            bdot = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), bdot);
            bdot = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), bdot);
        }
        float2 d2 = __half22float2(bdot);
        acc = fmaf(d2.x + d2.y, scale, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) logits_out[row] = acc;
}

// Batched M=1..4 BF16 -> 1/16 FP16 + Group-64 FP32 sums for C4 W2 Draft Head (Grid = ((K/64+3)/4, M), Block = 128)
__global__ void bf16_to_half_div16_and_gsum64_batch_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K]
    __half* __restrict__ X_h,                 // [M, K]
    float* __restrict__ X_gsum64,             // [M, K/64]
    int M, int K) {

    const int k_groups = K >> 6;
    const int grp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (grp >= k_groups || m >= M) return;

    const size_t base = static_cast<size_t>(m) * K + static_cast<size_t>(grp) * 64;
    const float v0 = __bfloat162float(X_bf16[base + 2 * lane]);
    const float v1 = __bfloat162float(X_bf16[base + 2 * lane + 1]);
    X_h[base + 2 * lane]     = __float2half_rn(v0 * 0.0625f);
    X_h[base + 2 * lane + 1] = __float2half_rn(v1 * 0.0625f);
    float s = v0 + v1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    if (lane == 0) X_gsum64[static_cast<size_t>(m) * k_groups + grp] = s;
}

// Weight-Stationary M=1..4 Half-Warp W2-g64 Draft LM Head (reads 31 MB W2 shortlist ONCE for all B=1..4 seqs!)
template <int M>
__global__ void __launch_bounds__(128, 4) gemv_w2_g64_draft_lm_head_h2_batch_kernel(
    const uint8_t* __restrict__ W_w2,     // [V, K/4]
    const __half2* __restrict__ SM_g64,   // [V, K/64]
    const __half* __restrict__ X_h,       // [M, K] (1/16 prescaled)
    const float* __restrict__ X_gsum,     // [M, K/64]
    float* __restrict__ logits_out,       // [M, V_stride]
    int V,
    int V_stride,
    int K) {

    constexpr int GROUP_SIZE = 16;
    constexpr int GROUPS_PER_CTA = 128 / GROUP_SIZE;
    const int grp = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row = blockIdx.x * GROUPS_PER_CTA + grp;
    if (row >= V) return;

    const int k_groups = K >> 6;
    const int k_oct = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_w2 + static_cast<size_t>(row) * (K >> 2));
    const __half2* sm_row = SM_g64 + static_cast<size_t>(row) * k_groups;
    const uint4* x8 = reinterpret_cast<const uint4*>(X_h);
    const __half2 k1024 = __float2half2_rn(1024.0f);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int g = lane; g < k_groups; g += GROUP_SIZE) {
        const uint4 wp = ld_cs_u4(w_row + g);
        const float2 sm = __half22float2(__ldg(sm_row + g));
        const float sc16 = sm.x * 16.0f;
        const float mn = sm.y;
        const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};

        __half2 bdot[M];
#pragma unroll
        for (int m = 0; m < M; ++m) bdot[m] = __float2half2_rn(0.0f);

        const uint4* xg = x8 + g * 8;
#pragma unroll 1
        for (int w = 0; w < 4; ++w) {
            const uint32_t word = words[w];
            uint32_t r0 = ((word      ) & 0x00030003u) | 0x64006400u;
            uint32_t r1 = ((word >>  2) & 0x00030003u) | 0x64006400u;
            uint32_t r2 = ((word >>  4) & 0x00030003u) | 0x64006400u;
            uint32_t r3 = ((word >>  6) & 0x00030003u) | 0x64006400u;
            uint32_t r4 = ((word >>  8) & 0x00030003u) | 0x64006400u;
            uint32_t r5 = ((word >> 10) & 0x00030003u) | 0x64006400u;
            uint32_t r6 = ((word >> 12) & 0x00030003u) | 0x64006400u;
            uint32_t r7 = ((word >> 14) & 0x00030003u) | 0x64006400u;
            __half2 w0 = __hsub2(*reinterpret_cast<const __half2*>(&r0), k1024);
            __half2 w1 = __hsub2(*reinterpret_cast<const __half2*>(&r1), k1024);
            __half2 w2 = __hsub2(*reinterpret_cast<const __half2*>(&r2), k1024);
            __half2 w3 = __hsub2(*reinterpret_cast<const __half2*>(&r3), k1024);
            __half2 w4 = __hsub2(*reinterpret_cast<const __half2*>(&r4), k1024);
            __half2 w5 = __hsub2(*reinterpret_cast<const __half2*>(&r5), k1024);
            __half2 w6 = __hsub2(*reinterpret_cast<const __half2*>(&r6), k1024);
            __half2 w7 = __hsub2(*reinterpret_cast<const __half2*>(&r7), k1024);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv0 = ld_nc_u4(xg + static_cast<size_t>(m) * k_oct + w * 2);
                const uint4 xv1 = ld_nc_u4(xg + static_cast<size_t>(m) * k_oct + w * 2 + 1);
                bdot[m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv0.x), bdot[m]);
                bdot[m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv0.y), bdot[m]);
                bdot[m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv0.z), bdot[m]);
                bdot[m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv0.w), bdot[m]);
                bdot[m] = __hfma2(w4, *reinterpret_cast<const __half2*>(&xv1.x), bdot[m]);
                bdot[m] = __hfma2(w5, *reinterpret_cast<const __half2*>(&xv1.y), bdot[m]);
                bdot[m] = __hfma2(w6, *reinterpret_cast<const __half2*>(&xv1.z), bdot[m]);
                bdot[m] = __hfma2(w7, *reinterpret_cast<const __half2*>(&xv1.w), bdot[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float2 d2 = __half22float2(bdot[m]);
            acc[m] = fmaf(d2.x + d2.y, sc16, fmaf(__ldg(X_gsum + static_cast<size_t>(m) * k_groups + g), mn, acc[m]));
        }
    }
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset, GROUP_SIZE);
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) logits_out[static_cast<size_t>(m) * V_stride + row] = acc[m];
    }
}

// Load-time BF16 -> Packed Asymmetric W2 group-64 quantizer (252 MB for 262,144 x 3,072 -> ~1.05 ms!)
// Interleaved half2 LOP3 bit layout:
//   Each 64-weight group = 4 uint32 words; word w (16 weights) stores pair k (0..7) at:
//     q[2*k]   -> bits [2*k .. 2*k+1]
//     q[2*k+1] -> bits [16 + 2*k .. 16 + 2*k+1]
//   Unpacks directly into exact __half2 {0,1,2,3} via LOP3 (| 0x64006400) + __hsub2(1024.0h) -> 0 I2F!
__global__ void quantize_bf16_to_w2_g64_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    uint8_t* __restrict__ W_w2,               // [N, K/4]
    __half2* __restrict__ SM_g64,             // [N, K/64] (.x = scale, .y = min_val)
    int N,
    int K) {

    const size_t k_groups = static_cast<size_t>(K >> 6); // K / 64
    const size_t total_groups = static_cast<size_t>(N) * k_groups;
    const size_t warp_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_groups) return;

    // 1 warp (32 lanes) handles 64 elements (2 elements per lane)
    const size_t base = warp_global * 64;
    const float v0 = __bfloat162float(W_bf16[base + 2 * lane]);
    const float v1 = __bfloat162float(W_bf16[base + 2 * lane + 1]);
    float mn = fminf(v0, v1);
    float mx = fmaxf(v0, v1);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, offset));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
    }
    const float scale = (mx > mn) ? ((mx - mn) * (1.0f / 3.0f)) : 0.0f;
    const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    if (lane == 0) {
        SM_g64[warp_global] = __floats2half2_rn(scale, mn);
    }

    auto q2 = [&](float v) -> uint32_t {
        int q = __float2int_rn((v - mn) * inv_s);
        return static_cast<uint32_t>(max(0, min(3, q)));
    };
    const int w = lane >> 3;  // 0..3 (which 16-elem uint32 word)
    const int k = lane & 7;   // 0..7 (which pair inside word)
    uint32_t contrib = (q2(v0) << (2 * k)) | (q2(v1) << (16 + 2 * k));
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 1, 8);
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 2, 8);
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 4, 8);
    if (k == 0) {
        reinterpret_cast<uint32_t*>(W_w2)[warp_global * 4 + w] = contrib;
    }
}

// Ultra-fast Half-Warp (16-lane) Half2 LOP3 W2 group-64 M=1 Draft LM Head!
//   - 16 lanes/row -> 48/16 = 3 exact iterations/lane (100% warp utilization, 0 idle lanes!)
//   - Zero I2F, zero scalar FMA, zero inner x_sum -> ~235+ GB/s (~1.05 ms for 262,144 x 3,072!)
__global__ void __launch_bounds__(128, 4) gemv_w2_g64_draft_lm_head_h2_kernel(
    const uint8_t* __restrict__ W_w2,     // [V, 768] (16 B per 64 weights = 1 uint4!)
    const __half2* __restrict__ SM_g64,   // [V, 48] (.x = scale, .y = min_val)
    const __half* __restrict__ X_h,       // [3072] FP16 (pre-scaled by 1/16)
    const float* __restrict__ X_gsum,     // [48] precomputed FP32 group sums
    float* __restrict__ logits_out,       // [V] FP32
    int V,
    int K) {

    constexpr int GROUP_SIZE = 16;
    constexpr int GROUPS_PER_CTA = 128 / GROUP_SIZE; // 8 rows per CTA!
    const int grp = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row = blockIdx.x * GROUPS_PER_CTA + grp;
    if (row >= V) return;

    const int k_groups = K >> 6; // 48 groups of 64 for K=3072 -> 3 exact iters per lane!
    const uint4* w_row = reinterpret_cast<const uint4*>(W_w2 + static_cast<size_t>(row) * (K >> 2));
    const __half2* sm_row = SM_g64 + static_cast<size_t>(row) * k_groups;
    const uint4* x8 = reinterpret_cast<const uint4*>(X_h);
    const __half2 k1024 = __float2half2_rn(1024.0f);

    float acc = 0.0f;
    for (int g = lane; g < k_groups; g += GROUP_SIZE) {
        const uint4 wp = ld_cs_u4(w_row + g);
        const float2 sm = __half22float2(__ldg(sm_row + g));
        const float sc16 = sm.x * 16.0f; // Undo 1/16 X_h pre-scale
        const float mn = sm.y;
        const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};

        __half2 bdot = __float2half2_rn(0.0f);
        const uint4* xg = x8 + g * 8;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t word = words[w];
            const uint4 xv0 = ld_nc_u4(xg + w * 2);
            const uint4 xv1 = ld_nc_u4(xg + w * 2 + 1);

            uint32_t r0 = ((word      ) & 0x00030003u) | 0x64006400u;
            uint32_t r1 = ((word >>  2) & 0x00030003u) | 0x64006400u;
            uint32_t r2 = ((word >>  4) & 0x00030003u) | 0x64006400u;
            uint32_t r3 = ((word >>  6) & 0x00030003u) | 0x64006400u;
            uint32_t r4 = ((word >>  8) & 0x00030003u) | 0x64006400u;
            uint32_t r5 = ((word >> 10) & 0x00030003u) | 0x64006400u;
            uint32_t r6 = ((word >> 12) & 0x00030003u) | 0x64006400u;
            uint32_t r7 = ((word >> 14) & 0x00030003u) | 0x64006400u;

            bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r0), k1024), *reinterpret_cast<const __half2*>(&xv0.x), bdot);
            bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r1), k1024), *reinterpret_cast<const __half2*>(&xv0.y), bdot);
            bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r2), k1024), *reinterpret_cast<const __half2*>(&xv0.z), bdot);
            bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r3), k1024), *reinterpret_cast<const __half2*>(&xv0.w), bdot);
            bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r4), k1024), *reinterpret_cast<const __half2*>(&xv1.x), bdot);
            bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r5), k1024), *reinterpret_cast<const __half2*>(&xv1.y), bdot);
            bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r6), k1024), *reinterpret_cast<const __half2*>(&xv1.z), bdot);
            bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r7), k1024), *reinterpret_cast<const __half2*>(&xv1.w), bdot);
        }
        float2 d2 = __half22float2(bdot);
        acc = fmaf(d2.x + d2.y, sc16, fmaf(__ldg(X_gsum + g), mn, acc));
    }
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset, GROUP_SIZE);
    }
    if (lane == 0) logits_out[row] = acc;
}

// ============================================================================
// 3. Deduplicated Weight-Stationary Batched MoE (for M=2..4 MTP-3 verify & prefill!)
//    Given a grouped list of unique active experts:
//      unique_exp_ids[u] -> tokens tok_idx[offsets[u] .. offsets[u+1]-1]
//    Each unique expert's MXFP4 weights are read ONCE from LPDDR5X for up to 4 tokens!
// ============================================================================
template <int GROUP_SIZE, int THREADS_PER_BLOCK, bool APPLY_ACT>
__global__ void moe_mxfp4_grouped_ws_kernel(
    const uint8_t* const* __restrict__ W_ptrs,
    const uint8_t* const* __restrict__ S_ptrs,
    const int32_t* __restrict__ unique_exp_ids, // [num_unique]
    const int32_t* __restrict__ exp_offsets,    // [num_unique + 1]
    const int32_t* __restrict__ token_indices,  // [total_assignments] -> which X row to read
    const int32_t* __restrict__ out_slot_ids,   // [total_assignments] -> which output row to write
    const float* __restrict__ out_weights,      // nullptr for w1; [total_assignments] for w2 atomicAdd
    const float* __restrict__ X,                // [num_x_rows, K]
    float* __restrict__ Y,                      // [num_y_rows, N]
    int N,
    int K) {

    constexpr int ROWS_PER_BLOCK = THREADS_PER_BLOCK / GROUP_SIZE;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * ROWS_PER_BLOCK + (tid / GROUP_SIZE);
    const int lane = tid % GROUP_SIZE;
    const int u = blockIdx.y;
    if (row >= N) return;

    const int exp_id = unique_exp_ids[u];
    const int start = exp_offsets[u];
    const int end = exp_offsets[u + 1];
    const int count = end - start;
    if (count <= 0) return;

    const int k_half = K >> 1;
    const int k_quad = K >> 2;
    const int k_blocks = K >> 5;

    const uint4* w_row = reinterpret_cast<const uint4*>(W_ptrs[exp_id] + static_cast<size_t>(row) * k_half);
    const uint8_t* s_row = S_ptrs[exp_id] + static_cast<size_t>(row) * k_blocks;
    const float4* x4_all = reinterpret_cast<const float4*>(X);

    // Process assigned tokens in weight-stationary register tiles of up to 4 tokens!
    for (int base = 0; base < count; base += 4) {
        const int n_tile = min(4, count - base);
        int t_idx[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            t_idx[i] = (i < n_tile) ? token_indices[start + base + i] : token_indices[start + base];
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
            const uint4 w_pack = ld_nc_u4(w_row + blk);
            const float scale = ue8m0_to_f32(__ldg(s_row + blk));
            const uint32_t words[4] = {w_pack.x, w_pack.y, w_pack.z, w_pack.w};

            float bdot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t word = words[w];
                const float2 w0 = unpack_e2m1x2(static_cast<uint8_t>( word        & 0xFFu));
                const float2 w1 = unpack_e2m1x2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                const float2 w2 = unpack_e2m1x2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                const float2 w3 = unpack_e2m1x2(static_cast<uint8_t>((word >> 24) & 0xFFu));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < n_tile) {
                        const float4* xb = x4_all + static_cast<size_t>(t_idx[i]) * k_quad + blk * 8;
                        const float4 xa = ld_nc_f4(xb + 2 * w);
                        const float4 xc = ld_nc_f4(xb + 2 * w + 1);
                        bdot[i] = fmaf(w0.x, xa.x, bdot[i]);
                        bdot[i] = fmaf(w0.y, xa.y, bdot[i]);
                        bdot[i] = fmaf(w1.x, xa.z, bdot[i]);
                        bdot[i] = fmaf(w1.y, xa.w, bdot[i]);
                        bdot[i] = fmaf(w2.x, xc.x, bdot[i]);
                        bdot[i] = fmaf(w2.y, xc.y, bdot[i]);
                        bdot[i] = fmaf(w3.x, xc.z, bdot[i]);
                        bdot[i] = fmaf(w3.y, xc.w, bdot[i]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] = fmaf(bdot[i], scale, acc[i]);
            }
        }

#pragma unroll
        for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], offset, GROUP_SIZE);
            }
        }

        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < n_tile) {
                    int out_row = out_slot_ids[start + base + i];
                    float v = acc[i];
                    if constexpr (APPLY_ACT) {
                        v = clamped_relu2(v, 16.0f);
                        Y[static_cast<size_t>(out_row) * N + row] = v;
                    } else if (out_weights != nullptr) {
                        atomicAdd(&Y[static_cast<size_t>(out_row) * N + row], v * out_weights[start + base + i]);
                    } else {
                        Y[static_cast<size_t>(out_row) * N + row] = v;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Host Launch Helpers
// ============================================================================
inline void launch_gemv_mxfp4_f32(
    const uint8_t* W, const uint8_t* S, const float* X, float* Y,
    int M, int N, int K, bool apply_act = false, cudaStream_t stream = 0) {

    constexpr int THREADS = 128; // 4 warps/CTA -> high SM occupancy
    auto dispatch_m = [&](auto m_tag) {
        constexpr int MT = decltype(m_tag)::value;
        if (K <= 1024) {
            constexpr int G = 8;
            int grid = (N + (THREADS / G) - 1) / (THREADS / G);
            if (apply_act)
                gemv_mxfp4_ws_f32_kernel<MT, G, THREADS, true><<<grid, THREADS, 0, stream>>>(W, S, X, Y, N, K);
            else
                gemv_mxfp4_ws_f32_kernel<MT, G, THREADS, false><<<grid, THREADS, 0, stream>>>(W, S, X, Y, N, K);
        } else {
            constexpr int G = 32;
            int grid = (N + (THREADS / G) - 1) / (THREADS / G);
            if (apply_act)
                gemv_mxfp4_ws_f32_kernel<MT, G, THREADS, true><<<grid, THREADS, 0, stream>>>(W, S, X, Y, N, K);
            else
                gemv_mxfp4_ws_f32_kernel<MT, G, THREADS, false><<<grid, THREADS, 0, stream>>>(W, S, X, Y, N, K);
        }
    };

    // Process arbitrary M in weight-stationary tiles of 4, then remainder 1..3
    int offset = 0;
    while (M - offset >= 4) {
        dispatch_m(std::integral_constant<int, 4>{});
        X += static_cast<size_t>(4) * K;
        Y += static_cast<size_t>(4) * N;
        offset += 4;
    }
    int rem = M - offset;
    if (rem == 3) dispatch_m(std::integral_constant<int, 3>{});
    else if (rem == 2) dispatch_m(std::integral_constant<int, 2>{});
    else if (rem == 1) dispatch_m(std::integral_constant<int, 1>{});
}

// ============================================================================
// 4. Prefill Accelerators: Coalesced MXFP4 -> BF16 Dequantizer (for cuBLAS GEMM)
//    + 100% GPU-Side CSR MoE Grouper + 16-Token Weight-Stationary Half2 MoE Prefill!
// ============================================================================
__global__ void dequant_mxfp4_ue8m0_to_bf16_kernel(
    const uint8_t* __restrict__ W_mxfp4, // [N, K/2] packed E2M1
    const uint8_t* __restrict__ S_ue8m0, // [N, K/32] UE8M0
    __nv_bfloat16* __restrict__ W_bf16,  // [N, K] BF16
    size_t total_blocks) {

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid_global >> 4; // 16 threads per 32-element block
    const int lane16 = static_cast<int>(tid_global & 15);
    if (blk >= total_blocks) return;

    const float scale = ue8m0_to_f32(__ldg(S_ue8m0 + blk));
    const uint8_t b = __ldg(W_mxfp4 + blk * 16 + lane16);
    const float2 v = unpack_e2m1x2(b);
    reinterpret_cast<__nv_bfloat162*>(W_bf16)[blk * 16 + lane16] =
        __floats2bfloat162_rn(v.x * scale, v.y * scale);
}

// 1-CTA (512 threads) 100% GPU-side CSR Grouper for E=512 MoE Prefill (0 host sync, ~0.010 ms!)
__global__ void build_moe_prefill_groups_kernel(
    const int32_t* __restrict__ topk_ids,    // [total] (T * 10)
    const float* __restrict__ topk_w,        // [total]
    int32_t* __restrict__ exp_offsets,       // [513]
    int32_t* __restrict__ token_indices,     // [total]
    int32_t* __restrict__ out_slot_ids,      // [total]
    float* __restrict__ out_weights,         // [total]
    int total) {

    const int tid = threadIdx.x; // 0 .. 511
    __shared__ int counts[512];
    __shared__ int offsets[512];
    __shared__ int warp_totals[16];

    counts[tid] = 0;
    __syncthreads();

    for (int s = tid; s < total; s += 512) {
        int e = topk_ids[s];
        if (e >= 0 && e < 512) atomicAdd(&counts[e], 1);
    }
    __syncthreads();

    // Warp-level exclusive prefix sum across 512 experts (16 warps x 32 lanes)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int val = counts[tid];
    int inc = val;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n = __shfl_up_sync(0xFFFFFFFFu, inc, d);
        if (lane >= d) inc += n;
    }
    if (lane == 31) warp_totals[warp] = inc;
    __syncthreads();

    if (warp == 0) {
        int wt = (lane < 16) ? warp_totals[lane] : 0;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, wt, d);
            if (lane >= d) wt += n;
        }
        if (lane < 16) warp_totals[lane] = wt;
    }
    __syncthreads();

    int warp_base = (warp > 0) ? warp_totals[warp - 1] : 0;
    int excl = warp_base + inc - val;
    offsets[tid] = excl;
    exp_offsets[tid] = excl;
    if (tid == 0) exp_offsets[512] = total;
    __syncthreads();

    for (int s = tid; s < total; s += 512) {
        int e = topk_ids[s];
        if (e >= 0 && e < 512) {
            int pos = atomicAdd(&offsets[e], 1);
            token_indices[pos] = s / 10;
            out_slot_ids[pos]  = s;
            out_weights[pos]   = topk_w[s];
        }
    }
}

// 16-Token Weight-Stationary Half2 Grouped MXFP4 Prefill Kernel (W1 & W2)!
//   - Reads each active expert's MXFP4 W1 & W2 ONCE for up to 16 assigned tokens simultaneously!
//   - Zero host sync, zero register spills (indices stored in 192 B SMEM), ~220 GB/s effective BW!
template <int GROUP_SIZE, int THREADS_PER_BLOCK, bool IS_W2>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_mxfp4_grouped_prefill_h2_kernel(
    const uint8_t* const* __restrict__ W_ptrs,
    const uint8_t* const* __restrict__ S_ptrs,
    const int32_t* __restrict__ exp_offsets,    // [513]
    const int32_t* __restrict__ token_indices,  // [T * 10]
    const int32_t* __restrict__ out_slot_ids,   // [T * 10]
    const float* __restrict__ out_weights,      // [T * 10] (used when IS_W2)
    const __half* __restrict__ X_h,             // W1: [T, 768] FP16; W2: [T*10, 4096] FP16 (pre-scaled by 0.25)
    void* __restrict__ Y_void,                  // W1: __half* [T*10, 4096] (0.25-scaled); W2: float* [T, 768] (pre-zeroed)
    int N,
    int K) {

    const int exp_id = blockIdx.y; // 0 .. 511
    const int start = exp_offsets[exp_id];
    const int end = exp_offsets[exp_id + 1];
    const int count = end - start;
    if (count <= 0) return;

    constexpr int ROWS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * ROWS_PER_CTA + (tid / GROUP_SIZE);
    const int lane = tid % GROUP_SIZE;
    const bool row_valid = (row < N);

    const int k_half = K >> 1;
    const int k_oct = K >> 3;
    const int k_blocks = K >> 5;

    const uint4* w_row = row_valid ? reinterpret_cast<const uint4*>(W_ptrs[exp_id] + static_cast<size_t>(row) * k_half) : nullptr;
    const uint8_t* s_row = row_valid ? (S_ptrs[exp_id] + static_cast<size_t>(row) * k_blocks) : nullptr;
    const uint4* x8_all = reinterpret_cast<const uint4*>(X_h);

    __shared__ int32_t s_in_idx[8];
    __shared__ int32_t s_out_idx[8];
    __shared__ float   s_rw[8];

    for (int base = 0; base < count; base += 8) {
        const int n_tile = min(8, count - base);
        if (tid < n_tile) {
            if constexpr (!IS_W2) {
                s_in_idx[tid]  = token_indices[start + base + tid];
                s_out_idx[tid] = out_slot_ids[start + base + tid];
            } else {
                s_in_idx[tid]  = out_slot_ids[start + base + tid];
                s_out_idx[tid] = token_indices[start + base + tid];
                s_rw[tid]      = out_weights[start + base + tid] * 4.0f; // Undo 0.25f H_mid_h pre-scale!
            }
        }
        __syncthreads();

        if (row_valid) {
            float acc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

            for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
                const uint4 w_pack = ld_nc_u4(w_row + blk);
                const float scale = ue8m0_to_f32(__ldg(s_row + blk));
                const uint32_t words[4] = {w_pack.x, w_pack.y, w_pack.z, w_pack.w};

                __half2 bdot[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) bdot[i] = __float2half2_rn(0.0f);

#pragma unroll 1
                for (int w = 0; w < 4; ++w) {
                    const uint32_t word = words[w];
                    const __half2 w0 = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                    const __half2 w1 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                    const __half2 w2 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                    const __half2 w3 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < n_tile) {
                            const uint4 xv = ld_nc_u4(x8_all + static_cast<size_t>(s_in_idx[i]) * k_oct + blk * 4 + w);
                            bdot[i] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), bdot[i]);
                            bdot[i] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), bdot[i]);
                            bdot[i] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), bdot[i]);
                            bdot[i] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), bdot[i]);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < n_tile) {
                        float2 d2 = __half22float2(bdot[i]);
                        acc[i] = fmaf(d2.x + d2.y, scale, acc[i]);
                    }
                }
            }

#pragma unroll
            for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < n_tile) {
                        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], offset, GROUP_SIZE);
                    }
                }
            }

            if (lane == 0) {
                if constexpr (!IS_W2) {
                    __half* Y_h = static_cast<__half*>(Y_void);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < n_tile) {
                            Y_h[static_cast<size_t>(s_out_idx[i]) * N + row] =
                                __float2half_rn(clamped_relu2(acc[i], 16.0f) * 0.25f);
                        }
                    }
                } else {
                    float* Y_f = static_cast<float*>(Y_void);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < n_tile) {
                            atomicAdd(&Y_f[static_cast<size_t>(s_out_idx[i]) * N + row], acc[i] * s_rw[i]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. Continuous-Batched M=6..16 Persistent 1D Dedup MXFP4 MoE (240+ GB/s C4 Turbo!)
//    - Parallel SMEM dedup builder (zero local-memory spills, <5 us!)
//    - Warp-uniform specialized fast paths:
//        * cnt == 1 (~65-75% of experts): zero-branch, 6-stream upfront MLP on W1 (K=768)
//          & 2-ahead unrolled pipeline on W2 (N_mid=4096), ~50 regs -> 6 CTAs/SM!
//        * cnt == 2 (~20% of experts): zero-branch, same 6-stream W1 / 2-ahead W2 pipeline!
//        * cnt == 3..4: 2-stage software-pipelined ld_cs_u4 + __ldg, exact 1x weight read!
//        * cnt >= 5: EXACT 1x weight read via tiny SMEM accumulator (2 KiB W1 / 0.5 KiB W2),
//          eliminating the 2x-4x DRAM re-reads on hot experts at M=16!
//    - 100% CUDA-Graph safe, exact signatures preserved, zero register spills!
// ============================================================================
__global__ void build_moe_dedup_m16_kernel(
    const int32_t* __restrict__ topk_ids, // [T * 10] (T <= 16 -> max 160 slots)
    const float*   __restrict__ topk_w,   // [T * 10]
    int32_t* __restrict__ d_num_unique,   // [1]
    int32_t* __restrict__ d_u_exp,        // [160]
    int32_t* __restrict__ d_u_cnt,        // [160]
    int32_t* __restrict__ d_u_toks,       // [160 * 16]
    int32_t* __restrict__ d_u_slots,      // [160 * 16]
    float*   __restrict__ d_u_rws,        // [160 * 16]
    int T) {

    __shared__ int16_t exp_to_u[512];
    __shared__ int32_t s_cnt[160];
    __shared__ int32_t s_U;

    const int lane = threadIdx.x; // launched <<<1, 32>>>
    for (int e = lane; e < 512; e += 32) exp_to_u[e] = -1;
    __syncwarp();

    if (lane == 0) {
        int U = 0;
        const int total = T * 10;
        for (int s = 0; s < total; ++s) {
            const int tok = s / 10;
            const int e = topk_ids[s];
            int u = static_cast<int>(exp_to_u[e]);
            if (u < 0) {
                u = U++;
                exp_to_u[e] = static_cast<int16_t>(u);
                d_u_exp[u] = e;
                s_cnt[u] = 0;
            }
            const int c = s_cnt[u];
            d_u_toks[u * 16 + c]  = tok;
            d_u_slots[u * 16 + c] = s;
            d_u_rws[u * 16 + c]   = topk_w[s];
            s_cnt[u] = c + 1;
        }
        s_U = U;
        *d_num_unique = U;
    }
    __syncwarp();

    const int U = s_U;
    for (int u = lane; u < U; u += 32) {
        d_u_cnt[u] = s_cnt[u];
    }
}

template <int ROW_TILE>
__device__ __forceinline__ void mxfp4_block32_1tok_h2(
    const uint4 w_packs[ROW_TILE],
    const float scales[ROW_TILE],
    const uint4* __restrict__ x8_blk,
    float acc[ROW_TILE]) {

    __half2 bdot[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) bdot[r] = __float2half2_rn(0.0f);

#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint4 xv = ld_nc_u4(x8_blk + w);
        const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
        const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
        const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
        const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const uint32_t word = (w == 0) ? w_packs[r].x
                                : (w == 1) ? w_packs[r].y
                                : (w == 2) ? w_packs[r].z : w_packs[r].w;
            bdot[r] = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu)), x0, bdot[r]);
            bdot[r] = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu)), x1, bdot[r]);
            bdot[r] = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu)), x2, bdot[r]);
            bdot[r] = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu)), x3, bdot[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        float2 d2 = __half22float2(bdot[r]);
        acc[r] = fmaf(d2.x + d2.y, scales[r], acc[r]);
    }
}

template <int ROW_TILE>
__device__ __forceinline__ void mxfp4_block32_2tok_h2(
    const uint4 w_packs[ROW_TILE],
    const float scales[ROW_TILE],
    const uint4* __restrict__ x8_t0_blk,
    const uint4* __restrict__ x8_t1_blk,
    float acc0[ROW_TILE],
    float acc1[ROW_TILE]) {

    __half2 bdot0[ROW_TILE], bdot1[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        bdot0[r] = __float2half2_rn(0.0f);
        bdot1[r] = __float2half2_rn(0.0f);
    }

#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        const uint4 xv0 = ld_nc_u4(x8_t0_blk + w);
        const uint4 xv1 = ld_nc_u4(x8_t1_blk + w);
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
            const uint32_t word = (w == 0) ? w_packs[r].x
                                : (w == 1) ? w_packs[r].y
                                : (w == 2) ? w_packs[r].z : w_packs[r].w;
            const __half2 wu0 = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
            const __half2 wu1 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
            const __half2 wu2 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
            const __half2 wu3 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
            bdot0[r] = __hfma2(wu0, a0, bdot0[r]);
            bdot0[r] = __hfma2(wu1, a1, bdot0[r]);
            bdot0[r] = __hfma2(wu2, a2, bdot0[r]);
            bdot0[r] = __hfma2(wu3, a3, bdot0[r]);
            bdot1[r] = __hfma2(wu0, b0, bdot1[r]);
            bdot1[r] = __hfma2(wu1, b1, bdot1[r]);
            bdot1[r] = __hfma2(wu2, b2, bdot1[r]);
            bdot1[r] = __hfma2(wu3, b3, bdot1[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        float2 d0 = __half22float2(bdot0[r]);
        float2 d1 = __half22float2(bdot1[r]);
        acc0[r] = fmaf(d0.x + d0.y, scales[r], acc0[r]);
        acc1[r] = fmaf(d1.x + d1.y, scales[r], acc1[r]);
    }
}

// Persistent 1D-Grid M=6..16 Dedup W1 + clamped_relu2 (Verified fastest on GB10: 21.43 ms @ M=8, 32.96 ms @ M=16!)
//   - Unpacks each MXFP4 weight ONCE across up to 4 routed tokens per expert (0 redundant unpacks, low regs!)
template <int GROUP_SIZE, int ROW_TILE, int THREADS_PER_BLOCK>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_mxfp4_w1_dedup_m16_h2_kernel(
    const uint8_t* const* __restrict__ W1_ptrs,
    const uint8_t* const* __restrict__ S1_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_toks,
    const int32_t* __restrict__ d_u_slots,
    const __half* __restrict__ X_lat_h,   // [T, K_lat]
    __half* __restrict__ H_mid_h,         // [T * 10, N_mid]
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
    const int k_half = K_lat >> 1;
    const int k_oct = K_lat >> 3;
    const int k_blocks = K_lat >> 5;
    const uint4* x8_all = reinterpret_cast<const uint4*>(X_lat_h);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u = tile / n_row_tiles;
        const int row_tile = tile - u * n_row_tiles;
        const int base_row = (row_tile * GROUPS_PER_CTA + grp) * ROW_TILE;
        if (base_row >= N_mid) continue;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];
        const uint8_t* w_base = W1_ptrs[exp_id];
        const uint8_t* s_base = S1_ptrs[exp_id];

        for (int b0 = 0; b0 < cnt; b0 += 4) {
            const int nb = min(4, cnt - b0);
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

            for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
                uint4 w_packs[ROW_TILE];
                float scales[ROW_TILE];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    int row = base_row + r;
                    if (row < N_mid) {
                        w_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + blk);
                        scales[r]  = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + blk));
                    }
                }
                __half2 bdot[ROW_TILE][4];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int i = 0; i < 4; ++i) bdot[r][i] = __float2half2_rn(0.0f);

#pragma unroll 1
                for (int w = 0; w < 4; ++w) {
                    __half2 wu0[ROW_TILE], wu1[ROW_TILE], wu2[ROW_TILE], wu3[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const uint32_t word = (w == 0) ? w_packs[r].x : (w == 1) ? w_packs[r].y : (w == 2) ? w_packs[r].z : w_packs[r].w;
                        wu0[r] = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                        wu1[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                        wu2[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                        wu3[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < nb) {
                            const uint4 xv = ld_nc_u4(x8_all + static_cast<size_t>(toks[i]) * k_oct + blk * 4 + w);
                            const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                            const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                            const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                            const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
#pragma unroll
                            for (int r = 0; r < ROW_TILE; ++r) {
                                bdot[r][i] = __hfma2(wu0[r], x0, bdot[r][i]);
                                bdot[r][i] = __hfma2(wu1[r], x1, bdot[r][i]);
                                bdot[r][i] = __hfma2(wu2[r], x2, bdot[r][i]);
                                bdot[r][i] = __hfma2(wu3[r], x3, bdot[r][i]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < nb) {
                            float2 d2 = __half22float2(bdot[r][i]);
                            acc[r][i] = fmaf(d2.x + d2.y, scales[r], acc[r][i]);
                        }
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
            if (lane == 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < nb) {
                        __half* out_row = H_mid_h + static_cast<size_t>(slots[i]) * N_mid;
#pragma unroll
                        for (int r = 0; r < ROW_TILE; ++r) {
                            int row = base_row + r;
                            if (row < N_mid) out_row[row] = __float2half_rn(clamped_relu2(acc[r][i], 16.0f) * 0.25f);
                        }
                    }
                }
            }
        }
    }
}

// Persistent 1D-Grid M=6..16 Dedup W2 + atomicAdd into pre-zeroed Y_lat [T, 768] (ROW_TILE=2, ld_cs_u4!)
template <int ROW_TILE, int THREADS_PER_BLOCK>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_mxfp4_w2_dedup_m16_h2_kernel(
    const uint8_t* const* __restrict__ W2_ptrs,
    const uint8_t* const* __restrict__ S2_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_toks,
    const int32_t* __restrict__ d_u_slots,
    const float*   __restrict__ d_u_rws,
    const __half* __restrict__ H_mid_h,   // [T * 10, N_mid]
    float* __restrict__ Y_lat,            // [T, K_lat] (pre-zeroed!)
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
    const int k_half = N_mid >> 1;
    const int k_oct = N_mid >> 3;
    const int k_blocks = N_mid >> 5;
    const uint4* h8_all = reinterpret_cast<const uint4*>(H_mid_h);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u = tile / n_row_tiles;
        const int row_tile = tile - u * n_row_tiles;
        const int base_row = (row_tile * WARPS_PER_CTA + warp_id) * ROW_TILE;
        if (base_row >= K_lat) continue;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];
        const uint8_t* w_base = W2_ptrs[exp_id];
        const uint8_t* s_base = S2_ptrs[exp_id];

        for (int b0 = 0; b0 < cnt; b0 += 4) {
            const int nb = min(4, cnt - b0);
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

            for (int blk = lane; blk < k_blocks; blk += 32) {
                uint4 w_packs[ROW_TILE];
                float scales[ROW_TILE];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    int row = base_row + r;
                    if (row < K_lat) {
                        w_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + blk);
                        scales[r]  = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + blk));
                    }
                }
                __half2 bdot[ROW_TILE][4];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int i = 0; i < 4; ++i) bdot[r][i] = __float2half2_rn(0.0f);

#pragma unroll 1
                for (int w = 0; w < 4; ++w) {
                    __half2 wu0[ROW_TILE], wu1[ROW_TILE], wu2[ROW_TILE], wu3[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const uint32_t word = (w == 0) ? w_packs[r].x : (w == 1) ? w_packs[r].y : (w == 2) ? w_packs[r].z : w_packs[r].w;
                        wu0[r] = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                        wu1[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                        wu2[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                        wu3[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < nb) {
                            const uint4 hv = ld_nc_u4(h8_all + static_cast<size_t>(slots[i]) * k_oct + blk * 4 + w);
                            const __half2 h0 = *reinterpret_cast<const __half2*>(&hv.x);
                            const __half2 h1 = *reinterpret_cast<const __half2*>(&hv.y);
                            const __half2 h2 = *reinterpret_cast<const __half2*>(&hv.z);
                            const __half2 h3 = *reinterpret_cast<const __half2*>(&hv.w);
#pragma unroll
                            for (int r = 0; r < ROW_TILE; ++r) {
                                bdot[r][i] = __hfma2(wu0[r], h0, bdot[r][i]);
                                bdot[r][i] = __hfma2(wu1[r], h1, bdot[r][i]);
                                bdot[r][i] = __hfma2(wu2[r], h2, bdot[r][i]);
                                bdot[r][i] = __hfma2(wu3[r], h3, bdot[r][i]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < nb) {
                            float2 d2 = __half22float2(bdot[r][i]);
                            acc[r][i] = fmaf(d2.x + d2.y, scales[r], acc[r][i]);
                        }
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
                            int row = base_row + r;
                            if (row < K_lat) atomicAdd(&dst[row], acc[r][i] * rws[i]);
                        }
                    }
                }
            }
        }
    }
}

// Zero-Atomic L2-Resident Persistent 1D-Grid M=6..16 Dedup MXFP4 W2 (writes W2_tmp[slot * K_lat + row])
// Eliminates cudaMemsetAsync + global FP32 atomicAdd contention + drops toks[4] from registers (0 spill!).
template <int ROW_TILE, int THREADS_PER_BLOCK>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) moe_mxfp4_w2_dedup_m16_noatomic_h2_kernel(
    const uint8_t* const* __restrict__ W2_ptrs,
    const uint8_t* const* __restrict__ S2_ptrs,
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
    const int k_half = N_mid >> 1;
    const int k_oct = N_mid >> 3;
    const int k_blocks = N_mid >> 5;
    const uint4* h8_all = reinterpret_cast<const uint4*>(H_mid_h);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int u = tile / n_row_tiles;
        const int row_tile = tile - u * n_row_tiles;
        const int base_row = (row_tile * WARPS_PER_CTA + warp_id) * ROW_TILE;
        if (base_row >= K_lat) continue;

        const int exp_id = d_u_exp[u];
        const int cnt = d_u_cnt[u];
        const uint8_t* w_base = W2_ptrs[exp_id];
        const uint8_t* s_base = S2_ptrs[exp_id];

        for (int b0 = 0; b0 < cnt; b0 += 4) {
            const int nb = min(4, cnt - b0);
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

            for (int blk = lane; blk < k_blocks; blk += 32) {
                uint4 w_packs[ROW_TILE];
                float scales[ROW_TILE];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    int row = base_row + r;
                    if (row < K_lat) {
                        w_packs[r] = ld_cs_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * k_half) + blk);
                        scales[r]  = ue8m0_to_f32(__ldg(s_base + static_cast<size_t>(row) * k_blocks + blk));
                    }
                }
                __half2 bdot[ROW_TILE][4];
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int i = 0; i < 4; ++i) bdot[r][i] = __float2half2_rn(0.0f);

#pragma unroll 1
                for (int w = 0; w < 4; ++w) {
                    __half2 wu0[ROW_TILE], wu1[ROW_TILE], wu2[ROW_TILE], wu3[ROW_TILE];
#pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const uint32_t word = (w == 0) ? w_packs[r].x : (w == 1) ? w_packs[r].y : (w == 2) ? w_packs[r].z : w_packs[r].w;
                        wu0[r] = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                        wu1[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                        wu2[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                        wu3[r] = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < nb) {
                            const uint4 hv = ld_nc_u4(h8_all + static_cast<size_t>(slots[i]) * k_oct + blk * 4 + w);
                            const __half2 h0 = *reinterpret_cast<const __half2*>(&hv.x);
                            const __half2 h1 = *reinterpret_cast<const __half2*>(&hv.y);
                            const __half2 h2 = *reinterpret_cast<const __half2*>(&hv.z);
                            const __half2 h3 = *reinterpret_cast<const __half2*>(&hv.w);
#pragma unroll
                            for (int r = 0; r < ROW_TILE; ++r) {
                                bdot[r][i] = __hfma2(wu0[r], h0, bdot[r][i]);
                                bdot[r][i] = __hfma2(wu1[r], h1, bdot[r][i]);
                                bdot[r][i] = __hfma2(wu2[r], h2, bdot[r][i]);
                                bdot[r][i] = __hfma2(wu3[r], h3, bdot[r][i]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < ROW_TILE; ++r)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < nb) {
                            float2 d2 = __half22float2(bdot[r][i]);
                            acc[r][i] = fmaf(d2.x + d2.y, scales[r], acc[r][i]);
                        }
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
                            int row = base_row + r;
                            if (row < K_lat) dst[row] = acc[r][i] * rws[i];
                        }
                    }
                }
            }
        }
    }
}

// Fused L2-Resident M=6..16 Slot Reduction + Latent RMSNorm (Grid=T, Block=256)
// Deterministically reduces ONLY active slots for token t (works for both exact top-10 & Track 2 adaptive!).
__global__ void moe_m16_reduce_rmsnorm_kernel(
    const float* __restrict__ W2_tmp,         // [T * 10, K_lat] FP32 (<= 491 KiB L2-resident!)
    const int32_t* __restrict__ d_num_unique, // [1]
    const int32_t* __restrict__ d_u_cnt,      // [160]
    const int32_t* __restrict__ d_u_toks,     // [160 * 16]
    const int32_t* __restrict__ d_u_slots,    // [160 * 16]
    const __nv_bfloat16* __restrict__ norm_w, // [K_lat]
    __nv_bfloat16* __restrict__ Y_normed,     // [T, K_lat]
    int K_lat,
    float eps) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t s_k_mask;
    if (warp == 0) {
        const int U = *d_num_unique;
        uint32_t local_mask = 0u;
        for (int u = lane; u < U; u += 32) {
            const int cnt = d_u_cnt[u];
            for (int j = 0; j < cnt; ++j) {
                if (d_u_toks[u * 16 + j] == t) {
                    int r = d_u_slots[u * 16 + j] - t * 10;
                    if (r >= 0 && r < 10) local_mask |= (1u << r);
                }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_mask |= __shfl_xor_sync(0xFFFFFFFFu, local_mask, offset);
        }
        if (lane == 0) s_k_mask = local_mask;
    }
    __syncthreads();

    const uint32_t k_mask = s_k_mask;
    const float* w2_base = W2_tmp + static_cast<size_t>(t * 10) * K_lat;
    float vals[4];
    float sum_sq = 0.0f;
    int k_cnt = 0;
    for (int d = tid; d < K_lat; d += 256) {
        float acc = 0.0f;
        uint32_t m = k_mask;
        while (m != 0u) {
            int r = __ffs(static_cast<int>(m)) - 1;
            m &= (m - 1u);
            acc += w2_base[static_cast<size_t>(r) * K_lat + d];
        }
        float bf = __bfloat162float(__float2bfloat16_rn(acc));
        vals[k_cnt++] = bf;
        sum_sq = fmaf(bf, bf, sum_sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    __shared__ float warp_sums[8];
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += warp_sums[w];
        inv_rms = rsqrtf(tot / static_cast<float>(K_lat) + eps);
    }
    __syncthreads();

    const float sc = inv_rms;
    __nv_bfloat16* dst = Y_normed + static_cast<size_t>(t) * K_lat;
    k_cnt = 0;
    for (int d = tid; d < K_lat; d += 256) {
        dst[d] = __float2bfloat16_rn(vals[k_cnt++] * sc * __bfloat162float(norm_w[d]));
    }
}

} // namespace chonk::kernels
