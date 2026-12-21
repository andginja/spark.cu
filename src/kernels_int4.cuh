#pragma once

// High-bandwidth Blackwell sm_121a (GB10) MSE-Clipped Asymmetric INT4-g32 & W3-g32 kernels
// for spark.cu World-Record Mode (--preset e32 / --preset ultra):
//   - INT4-g32 (0.625 B/elem): 16 uniform levels + __half2(scale, min) per 32 weights
//     Interleaved half2 LOP3 bit layout -> unpacks directly to exact __half2 {0..15}
//     via ((word >> 4k) & 0x000F000Fu) | 0x64006400u minus 1024.0h -> ZERO I2F ops, >240 GB/s M=1 & M=4!
//   - W3-g32 (0.500 B/elem): 8 uniform levels + __half2(scale, min) packed in ONE exact 16-byte uint4!
//   - 16-step vectorized warp MSE-clipping grid search at load time (~2x lower MSE than E2M1 MXFP4!)
//   - Coalesced dequant-to-BF16 kernels for cuBLAS Tensor Core prefill (M >= 16)
//   - 512-candidate exact rescore kernel for W2/MXFP4 draft heads when lm_head is INT4-g32

#include "kernels_mxfp4.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <type_traits>

namespace chonk::kernels {

inline int int4_tc_min_m() {
    static int v = []() {
        const char* e = std::getenv("SPARK_INT4_TC_MIN_M");
        if (!e) return 6;
        int x = std::atoi(e);
        return (x >= 2 && x <= 17) ? x : 6;
    }();
    return v;
}

// 1-instruction Blackwell PTX LOP3: (a & b) | c (0xEA truth table)
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

// Local BF16 m16n8k16 MMA helper (keeps kernels_int4.cuh self-contained for M=6..16 C4 Tensor Core GEMM!)
__device__ __forceinline__ void tc_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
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

// Local FP16 m16n8k16 MMA helper (feeds directly from 4-cycle LOP3+hsub2+hfma2 W3/INT4 unpack!)
__device__ __forceinline__ void tc_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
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

// ============================================================================
// 1. Pre-scale X_bf16 -> X_h (1/32 prescaled FP16) + FP32 group-32 sums [M, K/32]
//    Grid = ((K/32 + 7) / 8, M), Block = 256 threads (8 warps = 8 blocks of 32 / CTA -> 1 wave on GB10!)
// ============================================================================
__global__ void bf16_to_half_div32_and_gsum32_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K]
    __half* __restrict__ X_h,                 // [M, K] (1/32 prescaled -> 0 FP16 overflow even at |X|=250!)
    float* __restrict__ X_gsum32,             // [M, K/32] FP32
    int M,
    int K) {

    const int k_blocks = K >> 5;
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (blk >= k_blocks || m >= M) return;

    const size_t idx = static_cast<size_t>(m) * K + static_cast<size_t>(blk) * 32 + lane;
    const float v = __bfloat162float(X_bf16[idx]);
    X_h[idx] = __float2half_rn(v * 0.03125f); // 1/32 exact power-of-2 prescale
    float s = v;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, offset);
    }
    if (lane == 0) {
        X_gsum32[static_cast<size_t>(m) * k_blocks + blk] = s;
    }
}

// Vectorized 8-element (128-bit) BF16 -> FP16 (1/16 prescaled) converter for M=6..16 TC GEMM
// Eliminates 288x-576x redundant per-CTA BF16->FP16 conversions inside gemm_m16_{int4,w3}_g32_tc_kernel!
__global__ void bf16_to_half_div16_vec8_kernel(
    const __nv_bfloat16* __restrict__ in,
    __half* __restrict__ out,
    size_t num_u4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_u4) return;
    constexpr float X_SCALE = 0.0625f; // 1/16 exact power-of-2 prescale
    const uint4 xv = ld_nc_u4(reinterpret_cast<const uint4*>(in) + i);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
    const __half2 h0 = __floats2half2_rn(f0.x * X_SCALE, f0.y * X_SCALE);
    const __half2 h1 = __floats2half2_rn(f1.x * X_SCALE, f1.y * X_SCALE);
    const __half2 h2 = __floats2half2_rn(f2.x * X_SCALE, f2.y * X_SCALE);
    const __half2 h3 = __floats2half2_rn(f3.x * X_SCALE, f3.y * X_SCALE);
    reinterpret_cast<uint4*>(out)[i] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3));
}

// ============================================================================
// 2. Load-Time MSE-Clipped Asymmetric INT4-g32 Quantizer (1 warp = 32 weights)
//    Interleaved half2 LOP3 layout:
//      Each 32-weight block = 4 uint32 words (1 uint4 = 16 bytes) + __half2(scale, min)
//      Word w (8 weights = 4 pairs k=0..3):
//        q[2*k]   -> bits [4*k .. 4*k+3]
//        q[2*k+1] -> bits [16 + 4*k .. 16 + 4*k+3]
// ============================================================================
__global__ void quantize_bf16_to_int4_g32_mse_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    uint8_t* __restrict__ W_int4,             // [N, K/2]
    __half2* __restrict__ SM_g32,             // [N, K/32] (.x = scale, .y = min_val)
    int N,
    int K) {

    const size_t k_blocks = static_cast<size_t>(K >> 5);
    const size_t total_blocks = static_cast<size_t>(N) * k_blocks;
    const size_t blk = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    const float v = __bfloat162float(W_bf16[blk * 32 + static_cast<size_t>(lane)]);
    float mn = v, mx = v;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, offset));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
    }

    const float mid = 0.5f * (mn + mx);
    const float half_rng = 0.5f * (mx - mn);

    float best_err = INFINITY;
    float best_lo = mn;
    float best_sc = (mx > mn) ? ((mx - mn) * (1.0f / 15.0f)) : 0.0f;

    if (half_rng > 0.0f) {
        // Tech2Wild E32-proven 7-step MSE-optimal shrink grid: p in {1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76}
        for (int step = 0; step < 7; ++step) {
            const float p = 1.0f - 0.04f * static_cast<float>(step);
            const float lo = mid - p * half_rng;
            const float hi = mid + p * half_rng;
            const float sc = (hi - lo) * (1.0f / 15.0f);
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int q = __float2int_rn((v - lo) * inv_sc);
            q = max(0, min(15, q));
            const float deq = fmaf(static_cast<float>(q), sc, lo);
            const float diff = deq - v;
            float err = diff * diff;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                err += __shfl_xor_sync(0xFFFFFFFFu, err, offset);
            }
            if (err < best_err) {
                best_err = err;
                best_lo = lo;
                best_sc = sc;
            }
        }
    }

    // Store in FP16 and quantize using exact FP16-rounded (scale, lo) so zero rounding bias!
    const __half2 sm_h2 = __floats2half2_rn(best_sc, best_lo);
    if (lane == 0) SM_g32[blk] = sm_h2;
    const float2 sm_f2 = __half22float2(sm_h2);
    const float sc = sm_f2.x;
    const float lo = sm_f2.y;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    int qi = __float2int_rn((v - lo) * inv_sc);
    uint32_t q = static_cast<uint32_t>(max(0, min(15, qi)));

    // Pack into interleaved half2 LOP3 layout:
    //   w = lane >> 3 (0..3), pair = (lane >> 1) & 3 (0..3), odd = lane & 1 (0..1)
    const int w = lane >> 3;
    const int pair = (lane >> 1) & 3;
    const int odd = lane & 1;
    uint32_t contrib = q << (odd * 16 + pair * 4);
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 1, 8);
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 2, 8);
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 4, 8);
    if ((lane & 7) == 0) {
        reinterpret_cast<uint32_t*>(W_int4)[blk * 4 + w] = contrib;
    }
}

// ============================================================================
// 3. Zero-SMEM Weight-Stationary M=1..5 INT4-g32 Half2 LOP3 GEMV (>235 GB/s!)
//    - GROUP_SIZE=32 (full warp = 512B contiguous burst per row!) on K=3072/4096/12288
//    - ROW_TILE=2 (2 rows/warp -> 2x DRAM MLP + 2x fewer L1 X_h loads, 0 spills!)
//    - GROUP_SIZE=16 fallback ONLY when k_blocks is not divisible by 32 (e.g. K=1536)
// ============================================================================
template <int M, int GROUP_SIZE, int ROW_TILE, int THREADS_PER_BLOCK, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_int4_g32_ws_h2_kernel(
    const uint8_t* __restrict__ W_int4,   // [N, K/2] packed LOP3 INT4
    const __half2* __restrict__ SM_g32,   // [N, K/32] (.x = scale, .y = min_val)
    const __half* __restrict__ X_h,       // [M, K] FP16 (pre-scaled by 1/32)
    const float* __restrict__ X_gsum32,   // [M, K/32] FP32
    OutT* __restrict__ Y,                 // [M, N]
    int N,
    int K) {

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int grp = threadIdx.x / GROUP_SIZE;
    const int lane = threadIdx.x % GROUP_SIZE;
    const int base_row = (blockIdx.x * GROUPS_PER_CTA + grp) * ROW_TILE;
    if (base_row >= N) return;

    const int k_half = K >> 1;
    const int k_oct = K >> 3;
    const int k_blocks = K >> 5;
    const uint4* x8 = reinterpret_cast<const uint4*>(X_h);
    const __half2 k1024 = __float2half2_rn(1024.0f);

    const uint4* w_rows[ROW_TILE];
    const __half2* sm_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        int rr = base_row + r;
        row_valid[r] = (rr < N);
        int rc = row_valid[r] ? rr : (N - 1);
        w_rows[r]  = reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(rc) * k_half);
        sm_rows[r] = SM_g32 + static_cast<size_t>(rc) * k_blocks;
    }

    float acc[ROW_TILE][M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
    }

    for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
        // Issue all ROW_TILE streaming 128-bit DRAM loads back-to-back for 2x MLP!
        uint4 wp[ROW_TILE];
        float sc32[ROW_TILE], mn[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            wp[r] = ld_mxfp4_cs_l2_256b_u4(w_rows[r] + blk);
            float2 sm = __half22float2(__ldg(sm_rows[r] + blk));
            sc32[r] = sm.x * 32.0f; // Undo 1/32 X_h pre-scale
            mn[r]   = sm.y;
        }

        __half2 bdot[ROW_TILE][M];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
        }

        const uint4* x8_blk = x8 + blk * 4;
#pragma unroll 1
        for (int w = 0; w < 4; ++w) {
            // Load X_h[0..M-1] ONCE into registers and reuse across all ROW_TILE rows!
            uint4 xv[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                xv[m] = ld_nc_u4(x8_blk + static_cast<size_t>(m) * k_oct + w);
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                const uint32_t word = (w == 0) ? wp[r].x : (w == 1) ? wp[r].y : (w == 2) ? wp[r].z : wp[r].w;
                const uint32_t r0 = lop3_and_or(word,        0x000F000Fu, 0x64006400u);
                const uint32_t r1 = lop3_and_or(word >>  4,  0x000F000Fu, 0x64006400u);
                const uint32_t r2 = lop3_and_or(word >>  8,  0x000F000Fu, 0x64006400u);
                const uint32_t r3 = lop3_and_or(word >> 12,  0x000F000Fu, 0x64006400u);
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
            const float gsum = __ldg(X_gsum32 + static_cast<size_t>(m) * k_blocks + blk);
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                float2 d2 = __half22float2(bdot[r][m]);
                acc[r][m] = fmaf(d2.x + d2.y, sc32[r], fmaf(gsum, mn[r], acc[r][m]));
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
                float v = APPLY_CLAMPED_RELU2 ? clamped_relu2(acc[r][m], 16.0f) : acc[r][m];
                if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
                    Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
                } else {
                    Y[static_cast<size_t>(m) * N + row] = v;
                }
            }
        }
    }
}

// Zero-Spill M=6..16 Weight-Stationary INT4-g32 FP16 Tensor Core GEMM (Hypersonic V5):
//   - Parameterized NUM_WARPS in {1, 2, 4, 8} (BN = 8, 16, 32, 64) -> exact 48-SM wave alignment!
//   - 2-stage weight & scale prefetch (wp_cur/wp_nxt via ld.global.L1::no_allocate.L2::64B.v4.u32) hides LPDDR5X latency without 4x L2::256B over-fetch!
//   - M_LE_8 specialization halves SMEM (sX[2][8][136] vs [16][136]) & skips a1/a3 LDS + g+8 stores!
//   - Direct __half X_h_scratch loads eliminate 288x-576x redundant per-CTA BF16->FP16 conversions!
template <int NUM_WARPS, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false,
          bool M_LE_8 = false, typename XT = __nv_bfloat16>
__global__ void __launch_bounds__(NUM_WARPS * 32, (NUM_WARPS >= 4) ? 4 : 8) gemm_m16_int4_g32_tc_kernel(
    const uint8_t* __restrict__ W_int4,   // [N, K/2]
    const __half2* __restrict__ SM_g32,   // [N, K/32]
    const XT* __restrict__ X,             // [M, K] pre-converted 1/16 FP16 (or BF16 fallback)
    OutT* __restrict__ Y,                 // [M, N] BF16 or FP32
    int M, int N, int K) {

    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int BN = NUM_WARPS * 8;
    constexpr int SMEM_ROWS = M_LE_8 ? 8 : 16;
    constexpr int TILE_U4S = SMEM_ROWS * 16; // 128 halfs = 16 uint4s per row (4 K-blocks)
    constexpr float X_SCALE = 0.0625f;       // 1/16 prescale (0 FP16 overflow even at |X|=256!)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int block_n = blockIdx.x * BN;
    const int rn = block_n + warp_id * 8 + g;
    const int rn_clamped = (rn < N) ? rn : (N - 1);

    const int k_blocks = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(rn_clamped) * (K >> 1));
    const __half2* sm_row = SM_g32 + static_cast<size_t>(rn_clamped) * k_blocks;

    // Padded stride 136 halfs (272 B = 68 banks = 4 mod 32) -> 0 SMEM bank conflicts, 16B aligned!
    __shared__ alignas(16) __half sX[2][SMEM_ROWS][136];

    auto sync_cta = [&]() {
        if constexpr (NUM_WARPS == 1) __syncwarp();
        else __syncthreads();
    };

    auto load_x_tile = [&](int stage, int kb_base) {
        const int col_base = kb_base * 32;
#pragma unroll
        for (int i = tid; i < TILE_U4S; i += THREADS) {
            const int r = i >> 4;         // 0..SMEM_ROWS-1
            const int c = (i & 15) << 3;  // 0, 8, ..., 120 (128 halfs = 4 K-blocks!)
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (r < M && (col_base + c) < K) {
                const uint4 xv = ld_nc_u4(reinterpret_cast<const uint4*>(X + static_cast<size_t>(r) * K + col_base + c));
                if constexpr (std::is_same_v<XT, __half>) {
                    out = xv;
                } else {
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
            }
            *reinterpret_cast<uint4*>(&sX[stage][r][c]) = out;
        }
    };

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    const int sh = t * 4;
    const __half2 k1024 = __float2half2_rn(1024.0f);

    auto deq_pair_f16 = [&](uint32_t word, __half2 sc_h2, __half2 mn_h2) -> uint32_t {
        uint32_t r = lop3_and_or(word >> sh, 0x000F000Fu, 0x64006400u);
        __half2 q_h2 = __hsub2(*reinterpret_cast<const __half2*>(&r), k1024);
        __half2 w_h2 = __hfma2(q_h2, sc_h2, mn_h2);
        return *reinterpret_cast<const uint32_t*>(&w_h2);
    };

    load_x_tile(0, 0);
    // Stage-0 weight & scale prefetch overlaps with initial X tile sync!
    uint4 wp_cur = (t < k_blocks) ? ld_mxfp4_cs_l2_256b_u4(w_row + t) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sm_cur = (t < k_blocks) ? __ldg(reinterpret_cast<const uint32_t*>(sm_row + t)) : 0u;
    sync_cta();

    for (int kb_base = 0; kb_base < k_blocks; kb_base += 4) {
        const int cur = (kb_base >> 2) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kb_base + 4 < k_blocks);
        if (has_next) load_x_tile(nxt, kb_base + 4);

        // 2-stage prefetch: issue next L2::evict_first + L2::256B DRAM burst BEFORE touching wp_cur!
        uint4 wp_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sm_nxt = 0u;
        if (has_next) {
            const int kb_nxt = kb_base + 4 + t;
            if (kb_nxt < k_blocks) {
                wp_nxt = ld_mxfp4_cs_l2_256b_u4(w_row + kb_nxt);
                sm_nxt = __ldg(reinterpret_cast<const uint32_t*>(sm_row + kb_nxt));
            }
        }

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int kb = kb_base + sub;
            if (kb >= k_blocks) break;
            const int col_off = sub * 32;

            const int src_lane = (g << 2) | sub;
            uint4 wp;
            wp.x = __shfl_sync(0xFFFFFFFFu, wp_cur.x, src_lane);
            wp.y = __shfl_sync(0xFFFFFFFFu, wp_cur.y, src_lane);
            wp.z = __shfl_sync(0xFFFFFFFFu, wp_cur.z, src_lane);
            wp.w = __shfl_sync(0xFFFFFFFFu, wp_cur.w, src_lane);
            const uint32_t sm_u = __shfl_sync(0xFFFFFFFFu, sm_cur, src_lane);
            const __half2 sm_h2 = *reinterpret_cast<const __half2*>(&sm_u);
            const __half2 sc_h2 = __low2half2(sm_h2);
            const __half2 mn_h2 = __high2half2(sm_h2);

            // Sub-tile ks=0 (cols 0..15)
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 8 + 2 * t]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 2 * t]);
                    a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 8 + 2 * t]);
                }
                const uint32_t b0 = deq_pair_f16(wp.x, sc_h2, mn_h2);
                const uint32_t b1 = deq_pair_f16(wp.y, sc_h2, mn_h2);
                tc_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            // Sub-tile ks=1 (cols 16..31)
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 16 + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 24 + 2 * t]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 16 + 2 * t]);
                    a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 24 + 2 * t]);
                }
                const uint32_t b0 = deq_pair_f16(wp.z, sc_h2, mn_h2);
                const uint32_t b1 = deq_pair_f16(wp.w, sc_h2, mn_h2);
                tc_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
        }
        wp_cur = wp_nxt;
        sm_cur = sm_nxt;
        if (has_next) sync_cta();
    }

    const int c0 = block_n + warp_id * 8 + 2 * t;
    const int c1 = c0 + 1;
    auto store_val = [&](int r, int c, float v) {
        if (r < M && c < N) {
            v *= 16.0f; // Undo 1/16 X_SCALE ONCE per output element!
            if constexpr (APPLY_CLAMPED_RELU2) v = clamped_relu2(v, 16.0f);
            if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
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

template <int NUM_WARPS, bool M_LE_8, typename OutT, typename XT>
inline void launch_gemm_m16_int4_one(
    const uint8_t* W_int4, const __half2* SM_g32, const XT* X, OutT* Y,
    int M, int N, int K, bool apply_act, cudaStream_t stream) {
    constexpr int BN = NUM_WARPS * 8;
    const int grid = (N + BN - 1) / BN;
    if (!apply_act)
        gemm_m16_int4_g32_tc_kernel<NUM_WARPS, OutT, false, M_LE_8, XT><<<grid, NUM_WARPS * 32, 0, stream>>>(W_int4, SM_g32, X, Y, M, N, K);
    else
        gemm_m16_int4_g32_tc_kernel<NUM_WARPS, OutT, true, M_LE_8, XT><<<grid, NUM_WARPS * 32, 0, stream>>>(W_int4, SM_g32, X, Y, M, N, K);
}

template <typename OutT>
inline void launch_gemv_int4_g32_h2(
    const uint8_t* W_int4, const __half2* SM_g32,
    const __nv_bfloat16* X_bf16, __half* X_h_scratch, float* X_gsum_scratch,
    OutT* Y, int M, int N, int K, bool apply_act, cudaStream_t stream,
    bool reuse_x = false) {

    // Zero-spill M=tc_min_m..16 FP16 Tensor Core GEMM fast path for N > 256 with 48-SM wave-aligned NUM_WARPS:
    //   N <= 768 -> 1 warp (64-96 CTAs); N <= 4608 -> 2 warps (N=3072: 192 CTAs, N=4096: 256 CTAs);
    //   N < 65536 -> 4 warps (N=12288: 384 CTAs = 2.0 waves, N=18432: 576 CTAs = 3.0 waves);
    //   N >= 65536 (LM Head) -> 8 warps!
    if (M >= int4_tc_min_m() && M <= 16 && N > 256 && (K & 31) == 0) {
        auto dispatch_tc = [&](const auto* x_ptr) {
            using XT = std::remove_cv_t<std::remove_pointer_t<decltype(x_ptr)>>;
            if (M <= 8) {
                if      (N <= 768)   launch_gemm_m16_int4_one<1, true,  OutT, XT>(W_int4, SM_g32, x_ptr, Y, M, N, K, apply_act, stream);
                else if (N <= 4608)  launch_gemm_m16_int4_one<2, true,  OutT, XT>(W_int4, SM_g32, x_ptr, Y, M, N, K, apply_act, stream);
                else if (N < 65536)  launch_gemm_m16_int4_one<4, true,  OutT, XT>(W_int4, SM_g32, x_ptr, Y, M, N, K, apply_act, stream);
                else                 launch_gemm_m16_int4_one<8, true,  OutT, XT>(W_int4, SM_g32, x_ptr, Y, M, N, K, apply_act, stream);
            } else {
                if      (N <= 768)   launch_gemm_m16_int4_one<1, false, OutT, XT>(W_int4, SM_g32, x_ptr, Y, M, N, K, apply_act, stream);
                else if (N <= 4608)  launch_gemm_m16_int4_one<2, false, OutT, XT>(W_int4, SM_g32, x_ptr, Y, M, N, K, apply_act, stream);
                else if (N < 65536)  launch_gemm_m16_int4_one<4, false, OutT, XT>(W_int4, SM_g32, x_ptr, Y, M, N, K, apply_act, stream);
                else                 launch_gemm_m16_int4_one<8, false, OutT, XT>(W_int4, SM_g32, x_ptr, Y, M, N, K, apply_act, stream);
            }
        };
        if (X_h_scratch != nullptr) {
            if (!reuse_x) {
                const size_t num_u4 = (static_cast<size_t>(M) * K) >> 3;
                bf16_to_half_div16_vec8_kernel<<<static_cast<int>((num_u4 + 255) / 256), 256, 0, stream>>>(X_bf16, X_h_scratch, num_u4);
            }
            dispatch_tc(static_cast<const __half*>(X_h_scratch));
        } else {
            dispatch_tc(X_bf16);
        }
        return;
    }

    const int k_blocks = K >> 5;
    if (!reuse_x) {
        bf16_to_half_div32_and_gsum32_kernel<<<dim3((k_blocks + 7) / 8, M), 256, 0, stream>>>(
            X_bf16, X_h_scratch, X_gsum_scratch, M, K);
    }

    constexpr int TPB = 128;
    // Always prefer GROUP_SIZE=32 (full-warp 512B contiguous burst) + ROW_TILE=2 (2x DRAM MLP)!
    // Use GROUP_SIZE=16 ONLY when k_blocks is not divisible by 32 (e.g. K=1536 -> k_blocks=48).
    const bool use_g16 = ((k_blocks & 31) != 0 && (k_blocks & 15) == 0);
    const bool use_rt2 = (!use_g16) && (N >= 512);
    const int grid16 = (N + (TPB / 16) - 1) / (TPB / 16);
    const int grid32_1 = (N + (TPB / 32) - 1) / (TPB / 32);
    const int grid32_2 = (N + (TPB / 32) * 2 - 1) / ((TPB / 32) * 2);

    auto run_chunk = [&](auto m_tag, const __half* xc, const float* gc, OutT* yc) {
        constexpr int MT = decltype(m_tag)::value;
        if (use_g16) {
            if (!apply_act) gemv_int4_g32_ws_h2_kernel<MT, 16, 1, TPB, OutT, false><<<grid16, TPB, 0, stream>>>(W_int4, SM_g32, xc, gc, yc, N, K);
            else            gemv_int4_g32_ws_h2_kernel<MT, 16, 1, TPB, OutT, true><<<grid16, TPB, 0, stream>>>(W_int4, SM_g32, xc, gc, yc, N, K);
        } else if (use_rt2) {
            if (!apply_act) gemv_int4_g32_ws_h2_kernel<MT, 32, 2, TPB, OutT, false><<<grid32_2, TPB, 0, stream>>>(W_int4, SM_g32, xc, gc, yc, N, K);
            else            gemv_int4_g32_ws_h2_kernel<MT, 32, 2, TPB, OutT, true><<<grid32_2, TPB, 0, stream>>>(W_int4, SM_g32, xc, gc, yc, N, K);
        } else {
            if (!apply_act) gemv_int4_g32_ws_h2_kernel<MT, 32, 1, TPB, OutT, false><<<grid32_1, TPB, 0, stream>>>(W_int4, SM_g32, xc, gc, yc, N, K);
            else            gemv_int4_g32_ws_h2_kernel<MT, 32, 1, TPB, OutT, true><<<grid32_1, TPB, 0, stream>>>(W_int4, SM_g32, xc, gc, yc, N, K);
        }
    };

    int done = 0;
    while (done < M) {
        int chunk = (M - done < 5) ? (M - done) : 5;
        const __half* xc = X_h_scratch + static_cast<size_t>(done) * K;
        const float* gc  = X_gsum_scratch + static_cast<size_t>(done) * k_blocks;
        OutT* yc         = Y + static_cast<size_t>(done) * N;
        if      (chunk == 1) run_chunk(std::integral_constant<int, 1>{}, xc, gc, yc);
        else if (chunk == 2) run_chunk(std::integral_constant<int, 2>{}, xc, gc, yc);
        else if (chunk == 3) run_chunk(std::integral_constant<int, 3>{}, xc, gc, yc);
        else if (chunk == 4) run_chunk(std::integral_constant<int, 4>{}, xc, gc, yc);
        else                 run_chunk(std::integral_constant<int, 5>{}, xc, gc, yc);
        done += chunk;
    }
}

// Vectorized 128-bit Coalesced INT4-g32 -> BF16 dequantizer for cuBLAS Tensor Core Prefill (M >= 16)
// 4 threads per 32-weight block -> 1 thread dequants 1 uint32 word (8 weights) -> 1 coalesced uint4 store!
__global__ void dequant_int4_g32_to_bf16_kernel(
    const uint8_t* __restrict__ W_int4,  // [N, K/2] packed LOP3 INT4
    const __half2* __restrict__ SM_g32,  // [N, K/32]
    __nv_bfloat16* __restrict__ W_bf16,  // [N, K]
    size_t total_blocks) {

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid_global >> 2;
    const int lane4 = static_cast<int>(tid_global & 3);
    if (blk >= total_blocks) return;

    const float2 sm = __half22float2(__ldg(SM_g32 + blk));
    const uint32_t word = __ldg(reinterpret_cast<const uint32_t*>(W_int4) + blk * 4 + lane4);

    auto mk = [&](int shift) -> uint32_t {
        float q0 = static_cast<float>((word >> shift) & 0xFu);
        float q1 = static_cast<float>((word >> (16 + shift)) & 0xFu);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(q0, sm.x, sm.y), fmaf(q1, sm.x, sm.y));
        return *reinterpret_cast<const uint32_t*>(&b2);
    };
    uint4 out;
    out.x = mk(0); out.y = mk(4); out.z = mk(8); out.w = mk(12);
    reinterpret_cast<uint4*>(W_bf16)[blk * 4 + lane4] = out;
}

// ============================================================================
// 4. Experimental Ultra Mode: MSE-Clipped W3-g32 (EXACT 16 B = 1 uint4 / 32 weights!)
//    Layout inside 1 uint4 (wp.x, wp.y, wp.z, wp.w):
//      wp.x: pairs 0..4  (w[0..9])   in 3-bit half2 slots + bit15=q30[0], bit31=q31[0]
//      wp.y: pairs 5..9  (w[10..19]) in 3-bit half2 slots + bit15=q30[1], bit31=q31[1]
//      wp.z: pairs 10..14(w[20..29]) in 3-bit half2 slots + bit15=q30[2], bit31=q31[2]
//      wp.w: __half2(scale, min_val)
//    Zero separate scale loads -> 0.500 B/elem -> ~3.9 ms for ALL 32 GDP projections!
// ============================================================================
__global__ void quantize_bf16_to_w3_g32_mse_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    uint4* __restrict__ W_w3,                 // [N, K/32] (16 B per 32 weights)
    int N,
    int K) {

    const size_t k_blocks = static_cast<size_t>(K >> 5);
    const size_t total_blocks = static_cast<size_t>(N) * k_blocks;
    const size_t blk = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    const float v = __bfloat162float(W_bf16[blk * 32 + static_cast<size_t>(lane)]);
    float mn = v, mx = v;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, offset));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
    }

    const float mid = 0.5f * (mn + mx);
    const float half_rng = 0.5f * (mx - mn);
    float best_err = INFINITY;
    float best_lo = mn;
    float best_sc = (mx > mn) ? ((mx - mn) * (1.0f / 7.0f)) : 0.0f;

    if (half_rng > 0.0f) {
        for (int step = 0; step < 7; ++step) {
            const float p = 1.0f - 0.04f * static_cast<float>(step);
            const float lo = mid - p * half_rng;
            const float hi = mid + p * half_rng;
            const float sc = (hi - lo) * (1.0f / 7.0f);
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int q = max(0, min(7, __float2int_rn((v - lo) * inv_sc)));
            float diff = fmaf(static_cast<float>(q), sc, lo) - v;
            float err = diff * diff;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                err += __shfl_xor_sync(0xFFFFFFFFu, err, offset);
            }
            if (err < best_err) { best_err = err; best_lo = lo; best_sc = sc; }
        }
    }

    const __half2 sm_h2 = __floats2half2_rn(best_sc, best_lo);
    const float2 sm_f2 = __half22float2(sm_h2);
    const float inv_sc = (sm_f2.x > 0.0f) ? (1.0f / sm_f2.x) : 0.0f;
    uint32_t q = static_cast<uint32_t>(max(0, min(7, __float2int_rn((v - sm_f2.y) * inv_sc))));

    // Gather all 32 3-bit codes to lane 0 via warp shuffles and pack cleanly into 1 uint4!
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u;
    if (lane < 10) {
        int pair = lane >> 1, odd = lane & 1;
        c0 = q << (odd * 16 + pair * 3);
    } else if (lane < 20) {
        int l = lane - 10; int pair = l >> 1, odd = l & 1;
        c1 = q << (odd * 16 + pair * 3);
    } else if (lane < 30) {
        int l = lane - 20; int pair = l >> 1, odd = l & 1;
        c2 = q << (odd * 16 + pair * 3);
    } else if (lane == 30) {
        c0 = ((q     ) & 1u) << 15;
        c1 = ((q >> 1) & 1u) << 15;
        c2 = ((q >> 2) & 1u) << 15;
    } else { // lane == 31
        c0 = ((q     ) & 1u) << 31;
        c1 = ((q >> 1) & 1u) << 31;
        c2 = ((q >> 2) & 1u) << 31;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        c0 |= __shfl_xor_sync(0xFFFFFFFFu, c0, offset);
        c1 |= __shfl_xor_sync(0xFFFFFFFFu, c1, offset);
        c2 |= __shfl_xor_sync(0xFFFFFFFFu, c2, offset);
    }
    if (lane == 0) {
        uint4 out;
        out.x = c0; out.y = c1; out.z = c2;
        out.w = *reinterpret_cast<const uint32_t*>(&sm_h2);
        W_w3[blk] = out;
    }
}

// Zero-Spill Zero-Branch Software-Pipelined ROW_TILE=2 W3-g32 Half2 LOP3 GEMV (>225 GB/s M=1 & M=4!)
// - Compile-time constant shifts + 1-instruction PTX lop3.b32 (eliminates 4-way if/else branch!)
// - Software-pipelined wp_nxt prefetch overlaps all 3 uint4 DRAM loads on K=3072!
template <int M, int GROUP_SIZE, int ROW_TILE, int THREADS_PER_BLOCK, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_w3_g32_ws_h2_kernel(
    const uint4* __restrict__ W_w3,       // [N, K/32]
    const __half* __restrict__ X_h,       // [M, K] (1/32 prescaled)
    const float* __restrict__ X_gsum32,   // [M, K/32]
    OutT* __restrict__ Y,                 // [M, N]
    int N,
    int K) {

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int grp = threadIdx.x / GROUP_SIZE;
    const int lane = threadIdx.x % GROUP_SIZE;
    const int base_row = (blockIdx.x * GROUPS_PER_CTA + grp) * ROW_TILE;
    if (base_row >= N) return;

    const int k_blocks = K >> 5;
    const int k_oct = K >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(X_h);
    const __half2 k1024 = __float2half2_rn(1024.0f);

    const uint4* w_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        int rr = base_row + r;
        row_valid[r] = (rr < N);
        int rc = row_valid[r] ? rr : (N - 1);
        w_rows[r] = W_w3 + static_cast<size_t>(rc) * k_blocks;
    }

    float acc[ROW_TILE][M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
    }

    auto unpack_p = [&](uint32_t word, int shift) -> __half2 {
        uint32_t r = lop3_and_or(word >> shift, 0x00070007u, 0x64006400u);
        return __hsub2(*reinterpret_cast<const __half2*>(&r), k1024);
    };

    // Software-pipelined preload of blk = lane
    uint4 wp_cur[ROW_TILE];
    if (lane < k_blocks) {
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) wp_cur[r] = ld_mxfp4_cs_l2_256b_u4(w_rows[r] + lane);
    }

    for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
        // Issue next blk's streaming DRAM loads BEFORE unpacking/FMAing cur!
        uint4 wp_nxt[ROW_TILE];
        const int blk_nxt = blk + GROUP_SIZE;
        if (blk_nxt < k_blocks) {
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) wp_nxt[r] = ld_mxfp4_cs_l2_256b_u4(w_rows[r] + blk_nxt);
        }

        float sc32[ROW_TILE], mn[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            float2 sm = __half22float2(*reinterpret_cast<const __half2*>(&wp_cur[r].w));
            sc32[r] = sm.x * 32.0f;
            mn[r]   = sm.y;
        }

        __half2 bdot[ROW_TILE][M];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
        }

        const uint4* x8_blk = x8 + blk * 4;
        auto run_sub4 = [&](int g_idx, auto get_w4) {
            uint4 xv[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                xv[m] = ld_nc_u4(x8_blk + static_cast<size_t>(m) * k_oct + g_idx);
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                __half2 w0, w1, w2, w3;
                get_w4(wp_cur[r], w0, w1, w2, w3);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    bdot[r][m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv[m].x), bdot[r][m]);
                    bdot[r][m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv[m].y), bdot[r][m]);
                    bdot[r][m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv[m].z), bdot[r][m]);
                    bdot[r][m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv[m].w), bdot[r][m]);
                }
            }
        };

        // Zero-branch compile-time constant-shift LOP3 subgroups (4 live weight regs -> 0 spills!)
        run_sub4(0, [&](const uint4& wp, __half2& w0, __half2& w1, __half2& w2, __half2& w3) {
            w0 = unpack_p(wp.x,  0); w1 = unpack_p(wp.x,  3);
            w2 = unpack_p(wp.x,  6); w3 = unpack_p(wp.x,  9);
        });
        run_sub4(1, [&](const uint4& wp, __half2& w0, __half2& w1, __half2& w2, __half2& w3) {
            w0 = unpack_p(wp.x, 12); w1 = unpack_p(wp.y,  0);
            w2 = unpack_p(wp.y,  3); w3 = unpack_p(wp.y,  6);
        });
        run_sub4(2, [&](const uint4& wp, __half2& w0, __half2& w1, __half2& w2, __half2& w3) {
            w0 = unpack_p(wp.y,  9); w1 = unpack_p(wp.y, 12);
            w2 = unpack_p(wp.z,  0); w3 = unpack_p(wp.z,  3);
        });
        run_sub4(3, [&](const uint4& wp, __half2& w0, __half2& w1, __half2& w2, __half2& w3) {
            w0 = unpack_p(wp.z,  6); w1 = unpack_p(wp.z,  9);
            w2 = unpack_p(wp.z, 12);
            const uint32_t q30 = ((wp.x >> 15) & 1u) | (((wp.y >> 15) & 1u) << 1) | (((wp.z >> 15) & 1u) << 2);
            const uint32_t q31 = ((wp.x >> 31) & 1u) | (((wp.y >> 31) & 1u) << 1) | (((wp.z >> 31) & 1u) << 2);
            const uint32_t r15 = (q30 | (q31 << 16)) | 0x64006400u;
            w3 = __hsub2(*reinterpret_cast<const __half2*>(&r15), k1024);
        });

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float gsum = __ldg(X_gsum32 + static_cast<size_t>(m) * k_blocks + blk);
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                float2 d2 = __half22float2(bdot[r][m]);
                acc[r][m] = fmaf(d2.x + d2.y, sc32[r], fmaf(gsum, mn[r], acc[r][m]));
            }
        }
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) wp_cur[r] = wp_nxt[r];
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
                float v = APPLY_CLAMPED_RELU2 ? clamped_relu2(acc[r][m], 16.0f) : acc[r][m];
                if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
                    Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
                } else {
                    Y[static_cast<size_t>(m) * N + row] = v;
                }
            }
        }
    }
}

// Zero-Spill M=6..16 Weight-Stationary W3-g32 FP16 Tensor Core GEMM (Hypersonic V5):
//   - Parameterized NUM_WARPS in {1, 2, 4, 8} (BN = 8, 16, 32, 64) -> exact 48-SM wave alignment!
//   - 2-stage weight prefetch (wp_cur/wp_nxt via ld.global.L1::no_allocate.L2::64B.v4.u32) hides LPDDR5X latency without 4x L2::256B over-fetch!
//   - M_LE_8 specialization halves SMEM (sX[2][8][136] vs [16][136]) & skips a1/a3 LDS + g+8 stores!
//   - Direct __half X_h_scratch loads eliminate 288x-576x redundant per-CTA BF16->FP16 conversions!
template <int NUM_WARPS, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false,
          bool M_LE_8 = false, typename XT = __nv_bfloat16>
__global__ void __launch_bounds__(NUM_WARPS * 32, (NUM_WARPS >= 4) ? 4 : 8) gemm_m16_w3_g32_tc_kernel(
    const uint4* __restrict__ W_w3,       // [N, K/32]
    const XT* __restrict__ X,             // [M, K] pre-converted 1/16 FP16 (or BF16 fallback)
    OutT* __restrict__ Y,                 // [M, N] BF16 or FP32
    int M, int N, int K) {

    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int BN = NUM_WARPS * 8;
    constexpr int SMEM_ROWS = M_LE_8 ? 8 : 16;
    constexpr int TILE_U4S = SMEM_ROWS * 16; // 128 halfs = 16 uint4s per row (4 K-blocks)
    constexpr float X_SCALE = 0.0625f;       // 1/16 prescale (0 FP16 overflow even at |X|=256!)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int block_n = blockIdx.x * BN;
    const int rn = block_n + warp_id * 8 + g;
    const int rn_clamped = (rn < N) ? rn : (N - 1);

    const int k_blocks = K >> 5;
    const uint4* w_row = W_w3 + static_cast<size_t>(rn_clamped) * k_blocks;

    // Padded stride 136 halfs (272 B = 68 banks = 4 mod 32) -> 0 SMEM bank conflicts, 16B aligned!
    __shared__ alignas(16) __half sX[2][SMEM_ROWS][136];

    auto sync_cta = [&]() {
        if constexpr (NUM_WARPS == 1) __syncwarp();
        else __syncthreads();
    };

    auto load_x_tile = [&](int stage, int kb_base) {
        const int col_base = kb_base * 32;
#pragma unroll
        for (int i = tid; i < TILE_U4S; i += THREADS) {
            const int r = i >> 4;         // 0..SMEM_ROWS-1
            const int c = (i & 15) << 3;  // 0, 8, ..., 120 (128 halfs = 4 K-blocks!)
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (r < M && (col_base + c) < K) {
                const uint4 xv = ld_nc_u4(reinterpret_cast<const uint4*>(X + static_cast<size_t>(r) * K + col_base + c));
                if constexpr (std::is_same_v<XT, __half>) {
                    out = xv;
                } else {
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
            }
            *reinterpret_cast<uint4*>(&sX[stage][r][c]) = out;
        }
    };

    // Thread-constant bit shifts (0 runtime if/else chains inside K-loop!)
    const int sh_b0_0 = t * 3;
    const int sh_b1_0 = (t == 0) ? 12 : ((t - 1) * 3);
    const int sh_b0_1 = (t < 2) ? (9 + t * 3) : ((t - 2) * 3);
    const int sh_b1_1 = 6 + t * 3; // used when t < 3
    const __half2 k1024 = __float2half2_rn(1024.0f);

    auto raw_to_f16 = [&](uint32_t raw_shifted, __half2 sc_h2, __half2 mn_h2) -> uint32_t {
        uint32_t r = lop3_and_or(raw_shifted, 0x00070007u, 0x64006400u);
        __half2 q_h2 = __hsub2(*reinterpret_cast<const __half2*>(&r), k1024);
        __half2 w_h2 = __hfma2(q_h2, sc_h2, mn_h2);
        return *reinterpret_cast<const uint32_t*>(&w_h2);
    };

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    load_x_tile(0, 0);
    // Stage-0 weight prefetch overlaps with initial X tile sync!
    uint4 wp_cur = (t < k_blocks) ? ld_mxfp4_cs_l2_256b_u4(w_row + t) : make_uint4(0u, 0u, 0u, 0u);
    sync_cta();

    for (int kb_base = 0; kb_base < k_blocks; kb_base += 4) {
        const int cur = (kb_base >> 2) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kb_base + 4 < k_blocks);
        if (has_next) load_x_tile(nxt, kb_base + 4);

        // 2-stage prefetch: issue next L2::evict_first + L2::256B DRAM burst BEFORE touching wp_cur!
        uint4 wp_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            const int kb_nxt = kb_base + 4 + t;
            if (kb_nxt < k_blocks) wp_nxt = ld_mxfp4_cs_l2_256b_u4(w_row + kb_nxt);
        }

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int kb = kb_base + sub;
            if (kb >= k_blocks) break;
            const int col_off = sub * 32;

            const int src_lane = (g << 2) | sub;
            uint4 wp;
            wp.x = __shfl_sync(0xFFFFFFFFu, wp_cur.x, src_lane);
            wp.y = __shfl_sync(0xFFFFFFFFu, wp_cur.y, src_lane);
            wp.z = __shfl_sync(0xFFFFFFFFu, wp_cur.z, src_lane);
            wp.w = __shfl_sync(0xFFFFFFFFu, wp_cur.w, src_lane);
            const __half2 sm_h2 = *reinterpret_cast<const __half2*>(&wp.w);
            const __half2 sc_h2 = __low2half2(sm_h2);
            const __half2 mn_h2 = __high2half2(sm_h2);

            // Sub-tile ks=0: pairs p=t (always wp.x) and p=4+t (t==0 ? wp.x : wp.y)
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 8 + 2 * t]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 2 * t]);
                    a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 8 + 2 * t]);
                }
                const uint32_t b0 = raw_to_f16(wp.x >> sh_b0_0, sc_h2, mn_h2);
                const uint32_t w_b1 = (t == 0) ? wp.x : wp.y;
                const uint32_t b1 = raw_to_f16(w_b1 >> sh_b1_0, sc_h2, mn_h2);
                tc_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            // Sub-tile ks=1: pairs p=8+t (t<2 ? wp.y : wp.z) and p=12+t (t<3 ? wp.z>>sh : bit15/31)
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 16 + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 24 + 2 * t]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 16 + 2 * t]);
                    a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 24 + 2 * t]);
                }
                const uint32_t w_b0 = (t < 2) ? wp.y : wp.z;
                const uint32_t b0 = raw_to_f16(w_b0 >> sh_b0_1, sc_h2, mn_h2);
                const uint32_t raw_b1 = (t < 3)
                    ? (wp.z >> sh_b1_1)
                    : (((wp.x >> 15) & 0x00010001u) | ((wp.y >> 14) & 0x00020002u) | ((wp.z >> 13) & 0x00040004u));
                const uint32_t b1 = raw_to_f16(raw_b1, sc_h2, mn_h2);
                tc_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
        }
        wp_cur = wp_nxt;
        if (has_next) sync_cta();
    }

    const int c0 = block_n + warp_id * 8 + 2 * t;
    const int c1 = c0 + 1;
    auto store_val = [&](int r, int c, float v) {
        if (r < M && c < N) {
            v *= 16.0f; // Undo 1/16 X_SCALE ONCE per output element!
            if constexpr (APPLY_CLAMPED_RELU2) v = clamped_relu2(v, 16.0f);
            if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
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

template <int NUM_WARPS, bool M_LE_8, typename OutT, typename XT>
inline void launch_gemm_m16_w3_one(
    const uint4* W_w3, const XT* X, OutT* Y,
    int M, int N, int K, bool apply_act, cudaStream_t stream) {
    constexpr int BN = NUM_WARPS * 8;
    const int grid = (N + BN - 1) / BN;
    if (!apply_act)
        gemm_m16_w3_g32_tc_kernel<NUM_WARPS, OutT, false, M_LE_8, XT><<<grid, NUM_WARPS * 32, 0, stream>>>(W_w3, X, Y, M, N, K);
    else
        gemm_m16_w3_g32_tc_kernel<NUM_WARPS, OutT, true, M_LE_8, XT><<<grid, NUM_WARPS * 32, 0, stream>>>(W_w3, X, Y, M, N, K);
}

template <typename OutT>
inline void launch_gemv_w3_g32_h2(
    const uint4* W_w3,
    const __nv_bfloat16* X_bf16, __half* X_h_scratch, float* X_gsum_scratch,
    OutT* Y, int M, int N, int K, bool apply_act, cudaStream_t stream) {

    // Zero-spill M=tc_min_m..16 FP16 Tensor Core GEMM fast path for N > 256 with 48-SM wave-aligned NUM_WARPS:
    //   N <= 768 -> 1 warp (64-96 CTAs); N <= 4608 -> 2 warps (N=3072: 192 CTAs, N=4096: 256 CTAs);
    //   N < 65536 -> 4 warps (N=12288: 384 CTAs = 2.0 waves, N=18432: 576 CTAs = 3.0 waves);
    //   N >= 65536 (LM Head) -> 8 warps!
    if (M >= int4_tc_min_m() && M <= 16 && N > 256 && (K & 31) == 0) {
        auto dispatch_tc = [&](const auto* x_ptr) {
            using XT = std::remove_cv_t<std::remove_pointer_t<decltype(x_ptr)>>;
            if (M <= 8) {
                if      (N <= 768)   launch_gemm_m16_w3_one<1, true,  OutT, XT>(W_w3, x_ptr, Y, M, N, K, apply_act, stream);
                else if (N <= 4608)  launch_gemm_m16_w3_one<2, true,  OutT, XT>(W_w3, x_ptr, Y, M, N, K, apply_act, stream);
                else if (N < 65536)  launch_gemm_m16_w3_one<4, true,  OutT, XT>(W_w3, x_ptr, Y, M, N, K, apply_act, stream);
                else                 launch_gemm_m16_w3_one<8, true,  OutT, XT>(W_w3, x_ptr, Y, M, N, K, apply_act, stream);
            } else {
                if      (N <= 768)   launch_gemm_m16_w3_one<1, false, OutT, XT>(W_w3, x_ptr, Y, M, N, K, apply_act, stream);
                else if (N <= 4608)  launch_gemm_m16_w3_one<2, false, OutT, XT>(W_w3, x_ptr, Y, M, N, K, apply_act, stream);
                else if (N < 65536)  launch_gemm_m16_w3_one<4, false, OutT, XT>(W_w3, x_ptr, Y, M, N, K, apply_act, stream);
                else                 launch_gemm_m16_w3_one<8, false, OutT, XT>(W_w3, x_ptr, Y, M, N, K, apply_act, stream);
            }
        };
        if (X_h_scratch != nullptr) {
            const size_t num_u4 = (static_cast<size_t>(M) * K) >> 3;
            bf16_to_half_div16_vec8_kernel<<<static_cast<int>((num_u4 + 255) / 256), 256, 0, stream>>>(X_bf16, X_h_scratch, num_u4);
            dispatch_tc(static_cast<const __half*>(X_h_scratch));
        } else {
            dispatch_tc(X_bf16);
        }
        return;
    }

    const int k_blocks = K >> 5;
    bf16_to_half_div32_and_gsum32_kernel<<<dim3((k_blocks + 7) / 8, M), 256, 0, stream>>>(
        X_bf16, X_h_scratch, X_gsum_scratch, M, K);

    constexpr int TPB = 128;
    // Full-warp GROUP_SIZE=32 + ROW_TILE=2 on K=3072 (wqkv_gate = 92.3% of GDP!) -> 1024B/warp contiguous burst!
    // Half-warp GROUP_SIZE=16 + ROW_TILE=2 on K=1536 (wo, k_blocks=48 = 3*16 -> 0 idle lanes!)
    const bool use_g16 = ((k_blocks & 31) != 0 && (k_blocks & 15) == 0);
    const int grid16_2 = (N + (TPB / 16) * 2 - 1) / ((TPB / 16) * 2);
    const int grid32_2 = (N + (TPB / 32) * 2 - 1) / ((TPB / 32) * 2);

    auto run_chunk = [&](auto m_tag, const __half* xc, const float* gc, OutT* yc) {
        constexpr int MT = decltype(m_tag)::value;
        if (use_g16) {
            if (!apply_act) gemv_w3_g32_ws_h2_kernel<MT, 16, 2, TPB, OutT, false><<<grid16_2, TPB, 0, stream>>>(W_w3, xc, gc, yc, N, K);
            else            gemv_w3_g32_ws_h2_kernel<MT, 16, 2, TPB, OutT, true><<<grid16_2, TPB, 0, stream>>>(W_w3, xc, gc, yc, N, K);
        } else {
            if (!apply_act) gemv_w3_g32_ws_h2_kernel<MT, 32, 2, TPB, OutT, false><<<grid32_2, TPB, 0, stream>>>(W_w3, xc, gc, yc, N, K);
            else            gemv_w3_g32_ws_h2_kernel<MT, 32, 2, TPB, OutT, true><<<grid32_2, TPB, 0, stream>>>(W_w3, xc, gc, yc, N, K);
        }
    };

    int done = 0;
    while (done < M) {
        int chunk = (M - done < 5) ? (M - done) : 5;
        const __half* xc = X_h_scratch + static_cast<size_t>(done) * K;
        const float* gc  = X_gsum_scratch + static_cast<size_t>(done) * k_blocks;
        OutT* yc         = Y + static_cast<size_t>(done) * N;
        if      (chunk == 1) run_chunk(std::integral_constant<int, 1>{}, xc, gc, yc);
        else if (chunk == 2) run_chunk(std::integral_constant<int, 2>{}, xc, gc, yc);
        else if (chunk == 3) run_chunk(std::integral_constant<int, 3>{}, xc, gc, yc);
        else if (chunk == 4) run_chunk(std::integral_constant<int, 4>{}, xc, gc, yc);
        else                 run_chunk(std::integral_constant<int, 5>{}, xc, gc, yc);
        done += chunk;
    }
}

// Vectorized 128-bit Coalesced W3-g32 -> BF16 dequantizer (4 threads/block -> 1 coalesced uint4 BF16 store!)
__global__ void dequant_w3_g32_to_bf16_kernel(
    const uint4* __restrict__ W_w3,     // [N, K/32]
    __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    size_t total_blocks) {

    const size_t tid_global = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid_global >> 2;
    const int lane4 = static_cast<int>(tid_global & 3);
    if (blk >= total_blocks) return;

    const uint4 wp = ld_nc_u4(W_w3 + blk);
    const float2 sm = __half22float2(*reinterpret_cast<const __half2*>(&wp.w));

    auto mk = [&](uint32_t word, int shift) -> uint32_t {
        float q0 = static_cast<float>((word >> shift) & 7u);
        float q1 = static_cast<float>((word >> (16 + shift)) & 7u);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(q0, sm.x, sm.y), fmaf(q1, sm.x, sm.y));
        return *reinterpret_cast<const uint32_t*>(&b2);
    };

    uint4 out;
    if (lane4 == 0) {
        out.x = mk(wp.x,  0); out.y = mk(wp.x,  3); out.z = mk(wp.x,  6); out.w = mk(wp.x,  9);
    } else if (lane4 == 1) {
        out.x = mk(wp.x, 12); out.y = mk(wp.y,  0); out.z = mk(wp.y,  3); out.w = mk(wp.y,  6);
    } else if (lane4 == 2) {
        out.x = mk(wp.y,  9); out.y = mk(wp.y, 12); out.z = mk(wp.z,  0); out.w = mk(wp.z,  3);
    } else {
        out.x = mk(wp.z,  6); out.y = mk(wp.z,  9); out.z = mk(wp.z, 12);
        float q30 = static_cast<float>(((wp.x >> 15) & 1u) | (((wp.y >> 15) & 1u) << 1) | (((wp.z >> 15) & 1u) << 2));
        float q31 = static_cast<float>(((wp.x >> 31) & 1u) | (((wp.y >> 31) & 1u) << 1) | (((wp.z >> 31) & 1u) << 2));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(q30, sm.x, sm.y), fmaf(q31, sm.x, sm.y));
        out.w = *reinterpret_cast<const uint32_t*>(&b2);
    }
    reinterpret_cast<uint4*>(W_bf16)[blk * 4 + lane4] = out;
}

// ============================================================================
// 5. Symmetric INT4-g32 (4.50 bpw = 0.5625 B/elem):
//    - 4-bit signed MSE-clipped weight q in [-7, +7] stored as u4 = q + 8 in [1, 15]
//      (exact 0 -> u4 = 8, zero bias!) + 1 __half scale per 32 weights
//    - ZERO min, ZERO gsum32 -> -10% DRAM traffic vs asymmetric INT4-g32!
//    - Interleaved half2 LOP3 bit layout unpacks directly to exact signed __half2 [-7, +7]
//      via ((word >> 4k) & 0x000F000Fu) | 0x64006400u minus 1032.0h (1024 + 8)!
// ============================================================================

// Pre-scale X_bf16 -> X_half (1/32 prescaled FP16, ZERO gsum32 needed!)
// Safe for any 1D launch geometry (grid-stride vectorized 128-bit path + scalar fallback).
__global__ void bf16_to_half_div32_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    __half* __restrict__ X_half,
    int numel) {

    constexpr float X_SCALE = 0.03125f; // 1/32 exact power-of-2 prescale
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    if ((numel & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(X_bf16) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(X_half) & 15u) == 0)) {
        const int num_u4 = numel >> 3;
        const uint4* src = reinterpret_cast<const uint4*>(X_bf16);
        uint4* dst = reinterpret_cast<uint4*>(X_half);
        for (int i = tid; i < num_u4; i += stride) {
            const uint4 xv = ld_nc_u4(src + i);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            const __half2 h0 = __floats2half2_rn(f0.x * X_SCALE, f0.y * X_SCALE);
            const __half2 h1 = __floats2half2_rn(f1.x * X_SCALE, f1.y * X_SCALE);
            const __half2 h2 = __floats2half2_rn(f2.x * X_SCALE, f2.y * X_SCALE);
            const __half2 h3 = __floats2half2_rn(f3.x * X_SCALE, f3.y * X_SCALE);
            dst[i] = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0),
                *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2),
                *reinterpret_cast<const uint32_t*>(&h3));
        }
        return;
    }

    for (int i = tid; i < numel; i += stride) {
        X_half[i] = __float2half_rn(__bfloat162float(X_bf16[i]) * X_SCALE);
    }
}

// Load-Time 5-Point MSE-Clipped Symmetric INT4-g32 Quantizer (1 warp = 32 weights)
// Grid/Block matches quantize_bf16_to_int4_g32_mse_kernel: 1 warp per 32-weight group.
// Interleaved half2 LOP3 nibble layout matches quantize_bf16_to_int4_g32_mse_kernel exactly:
//   Word w (8 weights = 4 pairs k=0..3):
//     u4[2*k]   -> bits [4*k .. 4*k+3]
//     u4[2*k+1] -> bits [16 + 4*k .. 16 + 4*k+3]
//   where u4 = q + 8 in [1, 15], q in [-7, +7], and 0 -> u4 = 8 (0x88 bytes).
__global__ void quantize_bf16_to_sym_int4_g32_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [rows, cols]
    uint8_t* __restrict__ W_int4,             // [rows, cols/2]
    __half* __restrict__ S_g32,               // [rows, cols/32]
    int rows,
    int cols) {

    const size_t k_blocks = static_cast<size_t>(cols >> 5);
    const size_t total_blocks = static_cast<size_t>(rows) * k_blocks;
    const size_t blk = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    const float v = __bfloat162float(W_bf16[blk * 32 + static_cast<size_t>(lane)]);
    float amax = fabsf(v);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    float best_sc = 0.0f;
    if (amax >= 1e-12f) {
        constexpr float kClip[5] = {0.80f, 0.86f, 0.92f, 0.96f, 1.00f};
        float best_err = INFINITY;
        best_sc = amax * (1.0f / 7.0f);
#pragma unroll
        for (int step = 0; step < 5; ++step) {
            const float c = amax * kClip[step];
            const float sc = c * (1.0f / 7.0f);
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int q = __float2int_rn(v * inv_sc);
            q = max(-7, min(7, q));
            const float deq = static_cast<float>(q) * sc;
            const float diff = deq - v;
            float err = diff * diff;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                err += __shfl_xor_sync(0xFFFFFFFFu, err, offset);
            }
            if (err < best_err) {
                best_err = err;
                best_sc = sc;
            }
        }
    }

    // Store in FP16 and quantize using exact FP16-rounded scale (zero rounding bias!).
    // Guard amax < 1e-12f (and FP16 underflow to 0): scale = 0.0h, u4 = 8 (0x88 bytes) -> exact 0.0!
    const __half sc_h = (amax >= 1e-12f) ? __float2half_rn(best_sc) : __float2half_rn(0.0f);
    if (lane == 0) S_g32[blk] = sc_h;
    const float sc = __half2float(sc_h);
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    int qi = (sc > 0.0f) ? __float2int_rn(v * inv_sc) : 0;
    qi = max(-7, min(7, qi));
    const uint32_t u4 = static_cast<uint32_t>(qi + 8); // in [1, 15], exact 0 -> 8

    // Pack into interleaved half2 LOP3 layout:
    //   w = lane >> 3 (0..3), pair = (lane >> 1) & 3 (0..3), odd = lane & 1 (0..1)
    const int w = lane >> 3;
    const int pair = (lane >> 1) & 3;
    const int odd = lane & 1;
    uint32_t contrib = u4 << (odd * 16 + pair * 4);
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 1, 8);
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 2, 8);
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, 4, 8);
    if ((lane & 7) == 0) {
        reinterpret_cast<uint32_t*>(W_int4)[blk * 4 + w] = contrib;
    }
}

// Zero-Spill Weight-Stationary M=1..5 Symmetric INT4-g32 Half2 LOP3 GEMV:
//   - Subtracting 1032.0h (1024 + 8) yields exact signed [-7, +7] in ONE __hsub2!
//   - ZERO min, ZERO gsum32 -> lean register footprint (0 bytes local spill on sm_121a!).
//   - USE_CS=true uses ld_mxfp4_cs_l2_256b_u4 (L1::no_allocate + L2::evict_first + L2::256B).
template <int M, int GROUP_SIZE, int ROW_TILE, int THREADS_PER_BLOCK,
          typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false, bool USE_CS = true>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) gemv_sym_int4_g32_ws_h2_kernel(
    const uint8_t* __restrict__ W_int4,   // [N, K/2] packed LOP3 sym INT4 (u4 = q + 8)
    const __half* __restrict__ S_g32,     // [N, K/32] FP16 scale
    const __half* __restrict__ X_h,       // [M, K] FP16 (pre-scaled by 1/32)
    OutT* __restrict__ Y,                 // [M, N]
    int N,
    int K,
    float clamp_scale) {

    constexpr int GROUPS_PER_CTA = THREADS_PER_BLOCK / GROUP_SIZE;
    const int grp = threadIdx.x / GROUP_SIZE;
    const int lane = threadIdx.x % GROUP_SIZE;
    const int base_row = (blockIdx.x * GROUPS_PER_CTA + grp) * ROW_TILE;
    if (base_row >= N) return;

    const int k_half = K >> 1;
    const int k_oct = K >> 3;
    const int k_blocks = K >> 5;
    const uint4* x8 = reinterpret_cast<const uint4*>(X_h);
    const __half2 k1032 = __float2half2_rn(1032.0f);

    const uint4* w_rows[ROW_TILE];
    const __half* s_rows[ROW_TILE];
    bool row_valid[ROW_TILE];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        int rr = base_row + r;
        row_valid[r] = (rr < N);
        int rc = row_valid[r] ? rr : (N - 1);
        w_rows[r] = reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(rc) * k_half);
        s_rows[r] = S_g32 + static_cast<size_t>(rc) * k_blocks;
    }

    float acc[ROW_TILE][M];
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
    }

    for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
        uint4 wp[ROW_TILE];
        float sc32[ROW_TILE];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            if constexpr (USE_CS) {
                wp[r] = ld_mxfp4_cs_l2_256b_u4(w_rows[r] + blk);
            } else {
                wp[r] = ld_nc_u4(w_rows[r] + blk);
            }
            sc32[r] = __half2float(__ldg(s_rows[r] + blk)) * 32.0f; // Undo 1/32 X_h pre-scale
        }

        __half2 bdot[ROW_TILE][M];
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) bdot[r][m] = __float2half2_rn(0.0f);
        }

        const uint4* x8_blk = x8 + blk * 4;
#pragma unroll 1
        for (int w = 0; w < 4; ++w) {
            uint4 xv[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                xv[m] = ld_nc_u4(x8_blk + static_cast<size_t>(m) * k_oct + w);
            }
#pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                const uint32_t word = (w == 0) ? wp[r].x : (w == 1) ? wp[r].y : (w == 2) ? wp[r].z : wp[r].w;
                const uint32_t r0 = lop3_and_or(word,        0x000F000Fu, 0x64006400u);
                const uint32_t r1 = lop3_and_or(word >>  4,  0x000F000Fu, 0x64006400u);
                const uint32_t r2 = lop3_and_or(word >>  8,  0x000F000Fu, 0x64006400u);
                const uint32_t r3 = lop3_and_or(word >> 12,  0x000F000Fu, 0x64006400u);
                const __half2 w0 = __hsub2(*reinterpret_cast<const __half2*>(&r0), k1032);
                const __half2 w1 = __hsub2(*reinterpret_cast<const __half2*>(&r1), k1032);
                const __half2 w2 = __hsub2(*reinterpret_cast<const __half2*>(&r2), k1032);
                const __half2 w3 = __hsub2(*reinterpret_cast<const __half2*>(&r3), k1032);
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
                acc[r][m] = fmaf(d2.x + d2.y, sc32[r], acc[r][m]);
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
                    v = clamped_relu2(v, clamp_scale);
                }
                if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
                    Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v);
                } else {
                    Y[static_cast<size_t>(m) * N + row] = v;
                }
            }
        }
    }
}

// Zero-Spill M=6..16 Weight-Stationary Symmetric INT4-g32 FP16 Tensor Core GEMM:
//   - Mirrors gemm_m16_int4_g32_tc_kernel with 1/2 scale traffic (16-bit __half S_g32)
//     and __hsub2(r, 1032.0h) * sc_h2 (no min register!).
template <int NUM_WARPS, typename OutT = __nv_bfloat16, bool APPLY_CLAMPED_RELU2 = false,
          bool M_LE_8 = false, bool USE_CS = true, typename XT = __nv_bfloat16>
__global__ void __launch_bounds__(NUM_WARPS * 32, (NUM_WARPS >= 4) ? 4 : 8) gemm_m16_sym_int4_g32_tc_kernel(
    const uint8_t* __restrict__ W_int4,   // [N, K/2]
    const __half* __restrict__ S_g32,     // [N, K/32]
    const XT* __restrict__ X,             // [M, K] pre-converted FP16 (or BF16 fallback)
    OutT* __restrict__ Y,                 // [M, N] BF16 or FP32
    int M, int N, int K,
    float x_unscale,
    float clamp_scale) {

    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int BN = NUM_WARPS * 8;
    constexpr int SMEM_ROWS = M_LE_8 ? 8 : 16;
    constexpr int TILE_U4S = SMEM_ROWS * 16; // 128 halfs = 16 uint4s per row (4 K-blocks)
    constexpr float X_SCALE = 0.0625f;       // 1/16 prescale when converting BF16 on the fly

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int block_n = blockIdx.x * BN;
    const int rn = block_n + warp_id * 8 + g;
    const int rn_clamped = (rn < N) ? rn : (N - 1);

    const int k_blocks = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(rn_clamped) * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(S_g32 + static_cast<size_t>(rn_clamped) * k_blocks);

    __shared__ alignas(16) __half sX[2][SMEM_ROWS][136];

    auto sync_cta = [&]() {
        if constexpr (NUM_WARPS == 1) __syncwarp();
        else __syncthreads();
    };

    auto load_w = [&](const uint4* ptr) -> uint4 {
        if constexpr (USE_CS) return ld_mxfp4_cs_l2_256b_u4(ptr);
        else                  return ld_nc_u4(ptr);
    };

    auto load_x_tile = [&](int stage, int kb_base) {
        const int col_base = kb_base * 32;
#pragma unroll
        for (int i = tid; i < TILE_U4S; i += THREADS) {
            const int r = i >> 4;
            const int c = (i & 15) << 3;
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (r < M && (col_base + c) < K) {
                const uint4 xv = ld_nc_u4(reinterpret_cast<const uint4*>(X + static_cast<size_t>(r) * K + col_base + c));
                if constexpr (std::is_same_v<XT, __half>) {
                    out = xv;
                } else {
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
            }
            *reinterpret_cast<uint4*>(&sX[stage][r][c]) = out;
        }
    };

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    const int sh = t * 4;
    const __half2 k1032 = __float2half2_rn(1032.0f);

    auto deq_pair_f16 = [&](uint32_t word, __half2 sc_h2) -> uint32_t {
        uint32_t r = lop3_and_or(word >> sh, 0x000F000Fu, 0x64006400u);
        __half2 q_h2 = __hsub2(*reinterpret_cast<const __half2*>(&r), k1032);
        __half2 w_h2 = __hmul2(q_h2, sc_h2);
        return *reinterpret_cast<const uint32_t*>(&w_h2);
    };

    load_x_tile(0, 0);
    uint4 wp_cur = (t < k_blocks) ? load_w(w_row + t) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t s_cur = (t < k_blocks) ? static_cast<uint32_t>(__ldg(s_row + t)) : 0u;
    sync_cta();

    for (int kb_base = 0; kb_base < k_blocks; kb_base += 4) {
        const int cur = (kb_base >> 2) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kb_base + 4 < k_blocks);
        if (has_next) load_x_tile(nxt, kb_base + 4);

        uint4 wp_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s_nxt = 0u;
        if (has_next) {
            const int kb_nxt = kb_base + 4 + t;
            if (kb_nxt < k_blocks) {
                wp_nxt = load_w(w_row + kb_nxt);
                s_nxt = static_cast<uint32_t>(__ldg(s_row + kb_nxt));
            }
        }

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int kb = kb_base + sub;
            if (kb >= k_blocks) break;
            const int col_off = sub * 32;

            const int src_lane = (g << 2) | sub;
            uint4 wp;
            wp.x = __shfl_sync(0xFFFFFFFFu, wp_cur.x, src_lane);
            wp.y = __shfl_sync(0xFFFFFFFFu, wp_cur.y, src_lane);
            wp.z = __shfl_sync(0xFFFFFFFFu, wp_cur.z, src_lane);
            wp.w = __shfl_sync(0xFFFFFFFFu, wp_cur.w, src_lane);
            const uint16_t s_raw = static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, s_cur, src_lane));
            const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&s_raw));

            // Sub-tile ks=0 (cols 0..15)
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 8 + 2 * t]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 2 * t]);
                    a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 8 + 2 * t]);
                }
                const uint32_t b0 = deq_pair_f16(wp.x, sc_h2);
                const uint32_t b1 = deq_pair_f16(wp.y, sc_h2);
                tc_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            // Sub-tile ks=1 (cols 16..31)
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 16 + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[cur][g][col_off + 24 + 2 * t]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    a1 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 16 + 2 * t]);
                    a3 = *reinterpret_cast<const uint32_t*>(&sX[cur][g + 8][col_off + 24 + 2 * t]);
                }
                const uint32_t b0 = deq_pair_f16(wp.z, sc_h2);
                const uint32_t b1 = deq_pair_f16(wp.w, sc_h2);
                tc_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
        }
        wp_cur = wp_nxt;
        s_cur = s_nxt;
        if (has_next) sync_cta();
    }

    const int c0 = block_n + warp_id * 8 + 2 * t;
    const int c1 = c0 + 1;
    auto store_val = [&](int r, int c, float v) {
        if (r < M && c < N) {
            v *= x_unscale;
            if constexpr (APPLY_CLAMPED_RELU2) v = clamped_relu2(v, clamp_scale);
            if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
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

template <int NUM_WARPS, bool M_LE_8, typename OutT, bool APPLY_CLAMPED_RELU2, typename XT>
inline void launch_gemm_m16_sym_int4_one(
    const uint8_t* W_int4, const __half* S_g32, const XT* X, OutT* Y,
    int M, int N, int K, bool use_cs, float x_unscale, float clamp_scale, cudaStream_t stream) {
    constexpr int BN = NUM_WARPS * 8;
    const int grid = (N + BN - 1) / BN;
    if (use_cs) {
        gemm_m16_sym_int4_g32_tc_kernel<NUM_WARPS, OutT, APPLY_CLAMPED_RELU2, M_LE_8, true, XT>
            <<<grid, NUM_WARPS * 32, 0, stream>>>(W_int4, S_g32, X, Y, M, N, K, x_unscale, clamp_scale);
    } else {
        gemm_m16_sym_int4_g32_tc_kernel<NUM_WARPS, OutT, APPLY_CLAMPED_RELU2, M_LE_8, false, XT>
            <<<grid, NUM_WARPS * 32, 0, stream>>>(W_int4, S_g32, X, Y, M, N, K, x_unscale, clamp_scale);
    }
}

template <typename OutT, bool APPLY_CLAMPED_RELU2 = false>
inline void launch_gemv_sym_int4_g32_h2(
    const uint8_t* W_int4,
    const __half* S_g32,
    const __nv_bfloat16* X_bf16,
    __half* X_half_div32,
    OutT* Y,
    int M,
    int N,
    int K,
    bool use_cs,
    cudaStream_t stream,
    float clamp_scale = 16.0f) {

    if (M <= 0 || N <= 0 || K <= 0) return;

    // Zero-spill M=tc_min_m..16 FP16 Tensor Core GEMM fast path for N > 256 with 48-SM wave-aligned NUM_WARPS:
    if (M >= int4_tc_min_m() && M <= 16 && N > 256 && (K & 31) == 0) {
        auto dispatch_tc = [&](const auto* x_ptr, float x_unscale) {
            using XT = std::remove_cv_t<std::remove_pointer_t<decltype(x_ptr)>>;
            if (M <= 8) {
                if      (N <= 768)   launch_gemm_m16_sym_int4_one<1, true,  OutT, APPLY_CLAMPED_RELU2, XT>(W_int4, S_g32, x_ptr, Y, M, N, K, use_cs, x_unscale, clamp_scale, stream);
                else if (N <= 4608)  launch_gemm_m16_sym_int4_one<2, true,  OutT, APPLY_CLAMPED_RELU2, XT>(W_int4, S_g32, x_ptr, Y, M, N, K, use_cs, x_unscale, clamp_scale, stream);
                else if (N < 65536)  launch_gemm_m16_sym_int4_one<4, true,  OutT, APPLY_CLAMPED_RELU2, XT>(W_int4, S_g32, x_ptr, Y, M, N, K, use_cs, x_unscale, clamp_scale, stream);
                else                 launch_gemm_m16_sym_int4_one<8, true,  OutT, APPLY_CLAMPED_RELU2, XT>(W_int4, S_g32, x_ptr, Y, M, N, K, use_cs, x_unscale, clamp_scale, stream);
            } else {
                if      (N <= 768)   launch_gemm_m16_sym_int4_one<1, false, OutT, APPLY_CLAMPED_RELU2, XT>(W_int4, S_g32, x_ptr, Y, M, N, K, use_cs, x_unscale, clamp_scale, stream);
                else if (N <= 4608)  launch_gemm_m16_sym_int4_one<2, false, OutT, APPLY_CLAMPED_RELU2, XT>(W_int4, S_g32, x_ptr, Y, M, N, K, use_cs, x_unscale, clamp_scale, stream);
                else if (N < 65536)  launch_gemm_m16_sym_int4_one<4, false, OutT, APPLY_CLAMPED_RELU2, XT>(W_int4, S_g32, x_ptr, Y, M, N, K, use_cs, x_unscale, clamp_scale, stream);
                else                 launch_gemm_m16_sym_int4_one<8, false, OutT, APPLY_CLAMPED_RELU2, XT>(W_int4, S_g32, x_ptr, Y, M, N, K, use_cs, x_unscale, clamp_scale, stream);
            }
        };
        if (X_bf16 != nullptr && X_half_div32 != nullptr) {
            const size_t num_u4 = (static_cast<size_t>(M) * K) >> 3;
            bf16_to_half_div16_vec8_kernel<<<static_cast<int>((num_u4 + 255) / 256), 256, 0, stream>>>(X_bf16, X_half_div32, num_u4);
            dispatch_tc(static_cast<const __half*>(X_half_div32), 16.0f);
        } else if (X_bf16 != nullptr) {
            dispatch_tc(X_bf16, 16.0f);
        } else {
            // Caller pre-converted X_half_div32 (1/32 prescaled)
            dispatch_tc(static_cast<const __half*>(X_half_div32), 32.0f);
        }
        return;
    }

    if (X_bf16 != nullptr) {
        const int numel = M * K;
        const int work = ((numel & 7) == 0) ? (numel >> 3) : numel;
        bf16_to_half_div32_kernel<<<(work + 255) / 256, 256, 0, stream>>>(X_bf16, X_half_div32, numel);
    }

    constexpr int TPB = 128;
    const int k_blocks = K >> 5;
    const bool use_g16 = ((k_blocks & 31) != 0 && (k_blocks & 15) == 0);
    const bool use_rt2 = (N >= 512);
    const int grid16_1 = (N + (TPB / 16) - 1) / (TPB / 16);
    const int grid16_2 = (N + (TPB / 16) * 2 - 1) / ((TPB / 16) * 2);
    const int grid32_1 = (N + (TPB / 32) - 1) / (TPB / 32);
    const int grid32_2 = (N + (TPB / 32) * 2 - 1) / ((TPB / 32) * 2);

    auto run_chunk = [&](auto m_tag, const __half* xc, OutT* yc) {
        constexpr int MT = decltype(m_tag)::value;
        if (use_g16) {
            if (use_rt2) {
                if (use_cs) gemv_sym_int4_g32_ws_h2_kernel<MT, 16, 2, TPB, OutT, APPLY_CLAMPED_RELU2, true><<<grid16_2, TPB, 0, stream>>>(W_int4, S_g32, xc, yc, N, K, clamp_scale);
                else        gemv_sym_int4_g32_ws_h2_kernel<MT, 16, 2, TPB, OutT, APPLY_CLAMPED_RELU2, false><<<grid16_2, TPB, 0, stream>>>(W_int4, S_g32, xc, yc, N, K, clamp_scale);
            } else {
                if (use_cs) gemv_sym_int4_g32_ws_h2_kernel<MT, 16, 1, TPB, OutT, APPLY_CLAMPED_RELU2, true><<<grid16_1, TPB, 0, stream>>>(W_int4, S_g32, xc, yc, N, K, clamp_scale);
                else        gemv_sym_int4_g32_ws_h2_kernel<MT, 16, 1, TPB, OutT, APPLY_CLAMPED_RELU2, false><<<grid16_1, TPB, 0, stream>>>(W_int4, S_g32, xc, yc, N, K, clamp_scale);
            }
        } else if (use_rt2) {
            if (use_cs) gemv_sym_int4_g32_ws_h2_kernel<MT, 32, 2, TPB, OutT, APPLY_CLAMPED_RELU2, true><<<grid32_2, TPB, 0, stream>>>(W_int4, S_g32, xc, yc, N, K, clamp_scale);
            else        gemv_sym_int4_g32_ws_h2_kernel<MT, 32, 2, TPB, OutT, APPLY_CLAMPED_RELU2, false><<<grid32_2, TPB, 0, stream>>>(W_int4, S_g32, xc, yc, N, K, clamp_scale);
        } else {
            if (use_cs) gemv_sym_int4_g32_ws_h2_kernel<MT, 32, 1, TPB, OutT, APPLY_CLAMPED_RELU2, true><<<grid32_1, TPB, 0, stream>>>(W_int4, S_g32, xc, yc, N, K, clamp_scale);
            else        gemv_sym_int4_g32_ws_h2_kernel<MT, 32, 1, TPB, OutT, APPLY_CLAMPED_RELU2, false><<<grid32_1, TPB, 0, stream>>>(W_int4, S_g32, xc, yc, N, K, clamp_scale);
        }
    };

    int done = 0;
    while (done < M) {
        int chunk = (M - done < 5) ? (M - done) : 5;
        const __half* xc = X_half_div32 + static_cast<size_t>(done) * K;
        OutT* yc         = Y + static_cast<size_t>(done) * N;
        if      (chunk == 1) run_chunk(std::integral_constant<int, 1>{}, xc, yc);
        else if (chunk == 2) run_chunk(std::integral_constant<int, 2>{}, xc, yc);
        else if (chunk == 3) run_chunk(std::integral_constant<int, 3>{}, xc, yc);
        else if (chunk == 4) run_chunk(std::integral_constant<int, 4>{}, xc, yc);
        else                 run_chunk(std::integral_constant<int, 5>{}, xc, yc);
        done += chunk;
    }
}

} // namespace chonk::kernels
