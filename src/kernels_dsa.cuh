#pragma once

// Single-kernel 8-layer Trunk (FP8 KV) + 1-layer MTP (BF16 KV) Sparse-MQA (DSA)
// + 4-head FP8 Lightning Indexer for sm_121a (GB10).
// Exact SPEC.md §4.3 & §5.4 math:
//   - 16 Q heads, 1 KV head, head_dim = 256, NoPE, scale = 1/sqrt(256) = 0.0625f
//   - Trunk KV cache: 528-byte fp8_ds_mla row ([K_fp8(256) | V_fp8(256) | sk0 | sk1 | sv0 | sv1])
//   - MTP KV cache: BF16 ([K(256) | V(256)])
//   - Indexer: 4 heads, dim = 128, topk = 2048, upward power-of-2 FP32 scales, c_w = 1/sqrt(512)

#include "kernels_fp8.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cmath>

namespace chonk::kernels {

// Exact 528-byte Trunk FP8 KV cache entry (SPEC.md §4.3)
struct alignas(16) Fp8KvRow528 {
    uint8_t k_fp8[256];
    uint8_t v_fp8[256];
    float scale_k[2]; // [0]: dims 0..127, [1]: dims 128..255
    float scale_v[2]; // [0]: dims 0..127, [1]: dims 128..255
};
static_assert(sizeof(Fp8KvRow528) == 528, "Fp8KvRow528 must be exactly 528 bytes");

// Paged KV Pool (PAGE_SIZE = 64 tokens): maps logical_pos [0..1M-1] -> physical pool slot
// Zero overhead when page_table == nullptr (contiguous fast path)!
static constexpr int kKvPageSize = 64;
__device__ __forceinline__ int kv_phys_pos(const int32_t* __restrict__ page_table, int logical_pos) {
    return (page_table == nullptr) ? logical_pos : ((page_table[logical_pos >> 6] << 6) | (logical_pos & 63));
}

// Exact SPEC.md §4.3 upward power-of-2 FP32 scale
__device__ __forceinline__ float dsa_upward_pow2_scale(float amax) {
    float scale_raw = amax * (1.0f / 448.0f);
    uint32_t bits = (__float_as_uint(scale_raw) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

// ============================================================================
// 1. Write KV Cache (Trunk FP8 528B/tok OR MTP BF16)
//    Grid = (T), Block = 128 threads (4 warps: warp 0=K0, warp 1=K1, warp 2=V0, warp 3=V1)
// ============================================================================
__global__ void dsa_kv_write_fp8_kernel(
    const __nv_bfloat16* __restrict__ K_in, // [T, 256]
    const __nv_bfloat16* __restrict__ V_in, // [T, 256]
    Fp8KvRow528* __restrict__ kv_cache,     // [pool_tokens]
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31

    // Each warp handles 128 elements (4 elements per lane)!
    const bool is_v = (warp >= 2);
    const int grp = warp & 1; // 0: [0..127], 1: [128..255]
    const __nv_bfloat16* src = (is_v ? V_in : K_in) + static_cast<size_t>(t) * 256 + grp * 128;

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    const int phys = kv_phys_pos(page_table, pos_start + t);
    Fp8KvRow528& row = kv_cache[phys];
    uint8_t* dst = (is_v ? row.v_fp8 : row.k_fp8) + grp * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qv = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 q(qv);
        dst[lane * 4 + i] = q.__x;
    }
    if (lane == 0) {
        if (is_v) row.scale_v[grp] = scale;
        else      row.scale_k[grp] = scale;
    }
}

__global__ void dsa_kv_write_bf16_kernel(
    const __nv_bfloat16* __restrict__ K_in, // [T, 256]
    const __nv_bfloat16* __restrict__ V_in, // [T, 256]
    __nv_bfloat16* __restrict__ K_cache,    // [pool_tokens, 256]
    __nv_bfloat16* __restrict__ V_cache,    // [pool_tokens, 256]
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T || tid >= 256) return;
    const int phys = kv_phys_pos(page_table, pos_start + t);
    K_cache[static_cast<size_t>(phys) * 256 + tid] = K_in[static_cast<size_t>(t) * 256 + tid];
    V_cache[static_cast<size_t>(phys) * 256 + tid] = V_in[static_cast<size_t>(t) * 256 + tid];
}

// ============================================================================
// 2. 4-Head FP8 Lightning Indexer: Pack Q/K + Compute Effective Head Weights
//    Grid = (T), Block = 160 threads (5 warps: warps 0..3 = Q heads 0..3, warp 4 = K)
// ============================================================================
__global__ void dsa_indexer_pack_qk_kernel(
    const __nv_bfloat16* __restrict__ q_idx_in,  // [T, 4, 128]
    const __nv_bfloat16* __restrict__ k_idx_in,  // [T, 128] (post k_norm LayerNorm)
    const __nv_bfloat16* __restrict__ w_idx_in,  // [T, 4]
    uint8_t* __restrict__ q_fp8_out,             // [T, 4, 128]
    float* __restrict__ w_tilde_out,             // [T, 4]
    uint8_t* __restrict__ k_cache_fp8,           // [pool_tokens, 128]
    float* __restrict__ k_cache_scale,           // [pool_tokens]
    int pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    constexpr float C_W = 0.04419417382415922f; // 1.0f / sqrtf(512.0f) (SPEC.md §5.4)
    const int t = blockIdx.x;
    if (t >= T) return;
    const int warp = threadIdx.x >> 5; // 0..4
    const int lane = threadIdx.x & 31; // 0..31

    const __nv_bfloat16* src = (warp < 4)
        ? (q_idx_in + (static_cast<size_t>(t) * 4 + warp) * 128)
        : (k_idx_in + static_cast<size_t>(t) * 128);

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    const int phys = kv_phys_pos(page_table, pos_start + t);

    uint8_t* dst = (warp < 4)
        ? (q_fp8_out + (static_cast<size_t>(t) * 4 + warp) * 128)
        : (k_cache_fp8 + static_cast<size_t>(phys) * 128);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qv = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 q(qv);
        dst[lane * 4 + i] = q.__x;
    }

    if (lane == 0) {
        if (warp < 4) {
            float w = __bfloat162float(w_idx_in[t * 4 + warp]);
            w_tilde_out[t * 4 + warp] = w * scale * C_W;
        } else {
            k_cache_scale[phys] = scale;
        }
    }
}

// ============================================================================
// 3. Lightning Indexer Causal Scoring (when seq_len > 2048)
//    Computes I(t, s) = s_k[s] * sum_{h=0..3} w_tilde[t, h] * ReLU(dot(q_fp8[t,h], k_fp8[s]))
//    Grid = (ceil(max_seq_len / 128), T), Block = 128 threads (1 thread per key position s!)
//    Caches q_fp8[t, 4, 128] (512 bytes) in SMEM, streams k_cache_fp8 via uint4!
// ============================================================================
__global__ void dsa_indexer_score_kernel(
    const uint8_t* __restrict__ q_fp8,       // [T, 4, 128]
    const float* __restrict__ w_tilde,       // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8, // [pool_tokens, 128]
    const float* __restrict__ k_cache_scale, // [pool_tokens]
    float* __restrict__ scores_out,          // [T, score_stride]
    int pos_start,
    int score_stride,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.y;
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos_t = pos_start + t;
    if (t >= T) return;

    __shared__ float sq[4][128];
    __shared__ float sw[4];

    // Cooperative unpack q_fp8[t, 4, 128] -> sq[4][128] FP32 (2 KiB SMEM)
    const uint8_t* q_tok = q_fp8 + static_cast<size_t>(t) * 512;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint16_t pair = static_cast<uint16_t>(q_tok[2 * i]) |
                        (static_cast<uint16_t>(q_tok[2 * i + 1]) << 8);
        float2 f2 = unpack_fp8x2(pair);
        int idx = 2 * i;
        sq[idx >> 7][idx & 127] = f2.x;
        sq[(idx + 1) >> 7][(idx + 1) & 127] = f2.y;
    }
    if (threadIdx.x < 4) {
        sw[threadIdx.x] = w_tilde[t * 4 + threadIdx.x];
    }
    __syncthreads();

    if (s >= score_stride) return;
    if (s > pos_t) {
        scores_out[static_cast<size_t>(t) * score_stride + s] = -INFINITY;
        return;
    }

    const int phys_s = kv_phys_pos(page_table, s);
    const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128);
    float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int blk = 0; blk < 8; ++blk) { // 8 x 16 bytes = 128 FP8 dims
        uint4 kv = ld_nc_u4(k_u4 + blk);
        uint32_t words[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 k0 = unpack_fp8x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
            float2 k1 = unpack_fp8x2(static_cast<uint16_t>(words[w] >> 16));
            int d = blk * 16 + w * 4;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                dots[h] = fmaf(sq[h][d + 0], k0.x, dots[h]);
                dots[h] = fmaf(sq[h][d + 1], k0.y, dots[h]);
                dots[h] = fmaf(sq[h][d + 2], k1.x, dots[h]);
                dots[h] = fmaf(sq[h][d + 3], k1.y, dots[h]);
            }
        }
    }

    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        total = fmaf(sw[h], fmaxf(0.0f, dots[h]), total);
    }
    scores_out[static_cast<size_t>(t) * score_stride + s] = total * k_cache_scale[phys_s];
}

// ============================================================================
// 4. Ultra-Fast SMEM-Resident Exact Top-2048 Causal Index Selector (1 CTA per query token t)
//    - Fast path: if seq_len <= 2048, writes 0..seq_len-1 directly!
//    - Long path (seq_len <= 8192): reads srow ONCE from DRAM into 32 KiB SMEM s_keys[8192],
//      runs 3-pass (11+11+10 bit = 32-bit exact!) parallel-scanned radix + warp-ballot emit!
//      6x less DRAM traffic & 32x fewer atomics than 4-pass global radix!
//    - Ultra-long path (seq_len > 8192): 3-pass (11+11+10 bit) global radix + warp-ballot emit!
// ============================================================================
__global__ void dsa_indexer_select_topk_kernel(
    const float* __restrict__ scores, // [T, score_stride] (unused when seq_len <= topk)
    int32_t* __restrict__ topk_out,   // [T, topk]
    int32_t* __restrict__ topk_len,   // [T] actual count = min(topk, pos_t + 1)
    int pos_start,
    int score_stride,
    int topk,
    int T) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += blockDim.x) {
            out_row[i] = i;
        }
        if (tid == 0) topk_len[t] = seq_len;
        return;
    }

    // 40.1 KiB static SMEM (< 48 KiB default limit -> 0 dynamic SMEM config needed!)
    __shared__ uint32_t s_keys[8192];
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t warp_sums[8];
    __shared__ uint32_t prefix_val;
    __shared__ int remaining;
    __shared__ int write_cnt;

    const float* srow = scores + static_cast<size_t>(t) * score_stride;
    const bool use_smem = (seq_len <= 8192);

    if (tid == 0) {
        prefix_val = 0u;
        remaining = topk;
    }
    // Zero 2048-bucket histogram for Pass 0
    for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
    __syncthreads();

    // Parallel descending scan of hist[2047..0] to find exact bucket containing `remaining`!
    auto scan_hist_select = [&](int shift) {
        // Thread tid owns 8 descending buckets: b = 2047 - (tid * 8 + i)
        const int b_hi = 2047 - tid * 8;
        uint32_t local_sum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) local_sum += hist[b_hi - i];

        // Inclusive warp prefix scan (Kogge-Stone, 5 steps)
        uint32_t w_incl = local_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) warp_sums[warp] = w_incl;
        __syncthreads();

        if (tid == 0) {
            uint32_t run = 0u;
            for (int w = 0; w < 8; ++w) {
                uint32_t v = warp_sums[w];
                warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();

        const uint32_t my_end = warp_sums[warp] + w_incl;
        const uint32_t my_beg = my_end - local_sum;
        const uint32_t rem_u = static_cast<uint32_t>(remaining);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_hi;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t c = hist[b_hi - i];
                if (rem_cur <= c) {
                    chosen = b_hi - i;
                    break;
                }
                rem_cur -= c;
            }
            remaining = static_cast<int>(rem_cur);
            prefix_val |= (static_cast<uint32_t>(chosen) << shift);
        }
        __syncthreads();
    };

    // Pass 0 (bits 31..21, 11-bit): fused with 1-time DRAM -> SMEM s_keys load!
    if (use_smem) {
        if ((score_stride & 3) == 0) {
            const int n_f4 = seq_len >> 2;
            const float4* srow_f4 = reinterpret_cast<const float4*>(srow);
            for (int i = tid; i < n_f4; i += 256) {
                float4 fv = srow_f4[i];
                uint32_t k0 = float_to_ordered_u32(fv.x);
                uint32_t k1 = float_to_ordered_u32(fv.y);
                uint32_t k2 = float_to_ordered_u32(fv.z);
                uint32_t k3 = float_to_ordered_u32(fv.w);
                s_keys[i * 4 + 0] = k0; atomicAdd(&hist[k0 >> 21], 1u);
                s_keys[i * 4 + 1] = k1; atomicAdd(&hist[k1 >> 21], 1u);
                s_keys[i * 4 + 2] = k2; atomicAdd(&hist[k2 >> 21], 1u);
                s_keys[i * 4 + 3] = k3; atomicAdd(&hist[k3 >> 21], 1u);
            }
            int rem_s = n_f4 * 4 + tid;
            if (rem_s < seq_len) {
                uint32_t k = float_to_ordered_u32(srow[rem_s]);
                s_keys[rem_s] = k;
                atomicAdd(&hist[k >> 21], 1u);
            }
        } else {
            for (int s = tid; s < seq_len; s += 256) {
                uint32_t k = float_to_ordered_u32(srow[s]);
                s_keys[s] = k;
                atomicAdd(&hist[k >> 21], 1u);
            }
        }
    } else {
        for (int s = tid; s < seq_len; s += 256) {
            uint32_t k = float_to_ordered_u32(srow[s]);
            atomicAdd(&hist[k >> 21], 1u);
        }
    }
    __syncthreads();
    scan_hist_select(21);

    // Pass 1 (bits 20..10, 11-bit) & Pass 2 (bits 9..0, 10-bit) -> 32-bit exact!
    const int shifts[2] = {10, 0};
    const uint32_t masks_so_far[2] = {0xFFE00000u, 0xFFFFFC00u};
    const uint32_t bucket_masks[2] = {0x7FFu, 0x3FFu};
    for (int p = 0; p < 2; ++p) {
        for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
        __syncthreads();
        const uint32_t cur_prefix = prefix_val;
        const uint32_t m_prev = masks_so_far[p];
        const int sh = shifts[p];
        const uint32_t bmask = bucket_masks[p];
        if (use_smem) {
            for (int s = tid; s < seq_len; s += 256) {
                uint32_t key = s_keys[s];
                if ((key & m_prev) == cur_prefix) atomicAdd(&hist[(key >> sh) & bmask], 1u);
            }
        } else {
            for (int s = tid; s < seq_len; s += 256) {
                uint32_t key = float_to_ordered_u32(srow[s]);
                if ((key & m_prev) == cur_prefix) atomicAdd(&hist[(key >> sh) & bmask], 1u);
            }
        }
        __syncthreads();
        scan_hist_select(sh);
    }

    const uint32_t thresh = prefix_val;
    if (tid == 0) write_cnt = 0;
    __syncthreads();

    // Warp-ballot emit (1 atomicAdd per warp instead of 32 -> 32x fewer atomics!)
    auto emit_pass = [&](bool emit_gt) {
        for (int base = 0; base < seq_len; base += 256) {
            if (!emit_gt) {
                int done_flag = (lane == 0 && *reinterpret_cast<const volatile int*>(&write_cnt) >= topk) ? 1 : 0;
                if (__shfl_sync(0xFFFFFFFFu, done_flag, 0) != 0) break;
            }
            const int s = base + tid;
            bool match = false;
            if (s < seq_len) {
                uint32_t key = use_smem ? s_keys[s] : float_to_ordered_u32(srow[s]);
                match = emit_gt ? (key > thresh) : (key == thresh);
            }
            uint32_t ballot = __ballot_sync(0xFFFFFFFFu, match);
            int wcnt = __popc(ballot);
            int wbase = 0;
            if (wcnt > 0) {
                if (lane == 0) wbase = atomicAdd(&write_cnt, wcnt);
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
                if (match) {
                    int rank = __popc(ballot & ((1u << lane) - 1u));
                    int idx = wbase + rank;
                    if (idx < topk) out_row[idx] = s;
                }
            }
        }
        __syncthreads();
    };

    emit_pass(true);
    emit_pass(false);
    if (tid == 0) topk_len[t] = topk;
}

// ============================================================================
// 5. Single-Kernel Sparse-MQA Attention (16 Q heads, 1 KV head, head_dim = 256, NoPE)
//    - Grid = (T), Block = 512 threads (16 warps -> 1 warp per Q head!)
//    - All 16 Q heads share ONE cooperative load of TILE_K=16 (K, V) pairs in SMEM ->
//      16x KV bandwidth reuse!
//    - Template FP8_KV=true for Trunk (Fp8KvRow528), false for MTP (BF16 K/V caches).
// ============================================================================
template <bool FP8_KV>
__global__ void dsa_sparse_mqa_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T, 16, 256]
    const Fp8KvRow528* __restrict__ kv_fp8,    // [pool_tokens] (if FP8_KV)
    const __nv_bfloat16* __restrict__ K_bf16,  // [pool_tokens, 256] (if !FP8_KV)
    const __nv_bfloat16* __restrict__ V_bf16,  // [pool_tokens, 256] (if !FP8_KV)
    const int32_t* __restrict__ topk_indices,  // [T, topk_stride]
    const int32_t* __restrict__ topk_lens,     // [T]
    __nv_bfloat16* __restrict__ O_out,         // [T, 16, 256]
    int topk_stride,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    constexpr int HEAD_DIM = 256;
    constexpr int TILE_K = 16;
    constexpr float ATTN_SCALE = 0.0625f; // 1.0f / sqrtf(256.0f)

    const int t = blockIdx.x;
    if (t >= T) return;

    const int tid = threadIdx.x; // 0..511
    const int h = tid >> 5;      // 0..15 (1 warp per Q head!)
    const int lane = tid & 31;   // 0..31 (8 dims per lane: 32 * 8 = 256)

    float q_reg[8];
    const __nv_bfloat16* q_ptr = Q_in + (static_cast<size_t>(t) * 16 + h) * HEAD_DIM;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = __bfloat162float(q_ptr[lane * 8 + i]) * ATTN_SCALE;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    __shared__ float sK[TILE_K][HEAD_DIM];
    __shared__ float sV[TILE_K][HEAD_DIM];

    const int n_keys = topk_lens[t];
    const int32_t* idx_row = topk_indices + static_cast<size_t>(t) * topk_stride;

    for (int base = 0; base < n_keys; base += TILE_K) {
        const int tile_n = min(TILE_K, n_keys - base);

        for (int idx = tid; idx < tile_n * HEAD_DIM; idx += 512) {
            const int k_slot = idx >> 8;
            const int d = idx & 255;
            const int kv_pos = kv_phys_pos(page_table, idx_row[base + k_slot]);
            if constexpr (FP8_KV) {
                const Fp8KvRow528& row = kv_fp8[kv_pos];
                const int grp = d >> 7;
                __nv_fp8_e4m3 fk, fv;
                fk.__x = row.k_fp8[d];
                fv.__x = row.v_fp8[d];
                sK[k_slot][d] = static_cast<float>(fk) * row.scale_k[grp];
                sV[k_slot][d] = static_cast<float>(fv) * row.scale_v[grp];
            } else {
                sK[k_slot][d] = __bfloat162float(K_bf16[static_cast<size_t>(kv_pos) * HEAD_DIM + d]);
                sV[k_slot][d] = __bfloat162float(V_bf16[static_cast<size_t>(kv_pos) * HEAD_DIM + d]);
            }
        }
        __syncthreads();

        for (int k_slot = 0; k_slot < tile_n; ++k_slot) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], sK[k_slot][lane * 8 + i], dot);
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);

            const float m_new = fmaxf(m_max, dot);
            const float alpha = expf(m_max - m_new);
            const float p = expf(dot - m_new);
            l_sum = l_sum * alpha + p;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, sV[k_slot][lane * 8 + i], acc[i] * alpha);
            m_max = m_new;
        }
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* o_ptr = O_out + (static_cast<size_t>(t) * 16 + h) * HEAD_DIM;
#pragma unroll
    for (int i = 0; i < 8; ++i) o_ptr[lane * 8 + i] = __float2bfloat16_rn(acc[i] * inv_l);
}

// ============================================================================
// 6. Zero-Recapture CUDA Graph Device-Pointer (`const int* d_pos_start`) Wrappers
//    Allows ONE captured CUDA Graph to execute at ANY kv_pos = 0..max_seq-1!
// ============================================================================
__global__ void dsa_kv_write_fp8_dpos_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    Fp8KvRow528* __restrict__ kv_cache,
    const int32_t* __restrict__ d_pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int pos_start = *d_pos_start;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const bool is_v = (warp >= 2);
    const int grp = warp & 1;
    const __nv_bfloat16* src = (is_v ? V_in : K_in) + static_cast<size_t>(t) * 256 + grp * 128;

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));

    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    const int phys = kv_phys_pos(page_table, pos_start + t);
    Fp8KvRow528& row = kv_cache[phys];
    uint8_t* dst = (is_v ? row.v_fp8 : row.k_fp8) + grp * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qv = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 q(qv);
        dst[lane * 4 + i] = q.__x;
    }
    if (lane == 0) {
        if (is_v) row.scale_v[grp] = scale;
        else      row.scale_k[grp] = scale;
    }
}

__global__ void dsa_kv_write_bf16_dpos_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    __nv_bfloat16* __restrict__ K_cache,
    __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ d_pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int pos_start = *d_pos_start;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T || tid >= 256) return;
    const int phys = kv_phys_pos(page_table, pos_start + t);
    K_cache[static_cast<size_t>(phys) * 256 + tid] = K_in[static_cast<size_t>(t) * 256 + tid];
    V_cache[static_cast<size_t>(phys) * 256 + tid] = V_in[static_cast<size_t>(t) * 256 + tid];
}

__global__ void dsa_indexer_pack_qk_dpos_kernel(
    const __nv_bfloat16* __restrict__ q_idx_in,
    const __nv_bfloat16* __restrict__ k_idx_in,
    const __nv_bfloat16* __restrict__ w_idx_in,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ w_tilde_out,
    uint8_t* __restrict__ k_cache_fp8,
    float* __restrict__ k_cache_scale,
    const int32_t* __restrict__ d_pos_start,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    constexpr float C_W = 0.04419417382415922f;
    const int pos_start = *d_pos_start;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const __nv_bfloat16* src = (warp < 4)
        ? (q_idx_in + (static_cast<size_t>(t) * 4 + warp) * 128)
        : (k_idx_in + static_cast<size_t>(t) * 128);

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));

    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    const int phys = kv_phys_pos(page_table, pos_start + t);

    uint8_t* dst = (warp < 4)
        ? (q_fp8_out + (static_cast<size_t>(t) * 4 + warp) * 128)
        : (k_cache_fp8 + static_cast<size_t>(phys) * 128);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qv = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 q(qv);
        dst[lane * 4 + i] = q.__x;
    }

    if (lane == 0) {
        if (warp < 4) {
            float w = __bfloat162float(w_idx_in[t * 4 + warp]);
            w_tilde_out[t * 4 + warp] = w * scale * C_W;
        } else {
            k_cache_scale[phys] = scale;
        }
    }
}

// Persistent static-grid (128, T) indexer scorer for CUDA Graphs:
// Instantly exits in 1 cycle when seq_len <= topk (2048); grid-stride loops for arbitrary long context!
__global__ void dsa_indexer_score_dpos_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_tilde,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_cache_scale,
    float* __restrict__ scores_out,
    const int32_t* __restrict__ d_pos_start,
    int score_stride,
    int topk,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.y;
    if (t >= T) return;
    const int pos_t = (*d_pos_start) + t;
    if (pos_t + 1 <= topk) return;

    __shared__ float sq[4][128];
    __shared__ float sw[4];

    const uint8_t* q_tok = q_fp8 + static_cast<size_t>(t) * 512;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint16_t pair = static_cast<uint16_t>(q_tok[2 * i]) |
                        (static_cast<uint16_t>(q_tok[2 * i + 1]) << 8);
        float2 f2 = unpack_fp8x2(pair);
        int idx = 2 * i;
        sq[idx >> 7][idx & 127] = f2.x;
        sq[(idx + 1) >> 7][(idx + 1) & 127] = f2.y;
    }
    if (threadIdx.x < 4) sw[threadIdx.x] = w_tilde[t * 4 + threadIdx.x];
    __syncthreads();

    const int stride = gridDim.x * blockDim.x;
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s <= pos_t; s += stride) {
        const int phys_s = kv_phys_pos(page_table, s);
        const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128);
        float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            uint4 kv = ld_nc_u4(k_u4 + blk);
            uint32_t words[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 k0 = unpack_fp8x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
                float2 k1 = unpack_fp8x2(static_cast<uint16_t>(words[w] >> 16));
                int d = blk * 16 + w * 4;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    dots[h] = fmaf(sq[h][d + 0], k0.x, dots[h]);
                    dots[h] = fmaf(sq[h][d + 1], k0.y, dots[h]);
                    dots[h] = fmaf(sq[h][d + 2], k1.x, dots[h]);
                    dots[h] = fmaf(sq[h][d + 3], k1.y, dots[h]);
                }
            }
        }
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) total = fmaf(sw[h], fmaxf(0.0f, dots[h]), total);
        scores_out[static_cast<size_t>(t) * score_stride + s] = total * k_cache_scale[phys_s];
    }
}

__global__ void dsa_indexer_select_topk_dpos_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    const int32_t* __restrict__ d_pos_start,
    int score_stride,
    int topk,
    int T) {

    const int pos_start = *d_pos_start;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += blockDim.x) out_row[i] = i;
        if (tid == 0) topk_len[t] = seq_len;
        return;
    }

    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_val;
    __shared__ int remaining;
    __shared__ int write_cnt;

    const float* srow = scores + static_cast<size_t>(t) * score_stride;
    if (tid == 0) { prefix_val = 0u; remaining = topk; }
    __syncthreads();

    uint32_t mask_so_far = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t cur_prefix = prefix_val;
        for (int s = tid; s < seq_len; s += blockDim.x) {
            uint32_t key = float_to_ordered_u32(srow[s]);
            if ((key & mask_so_far) == cur_prefix) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = remaining;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                int c = static_cast<int>(hist[b]);
                if (rem <= c) { chosen = b; break; }
                rem -= c;
            }
            remaining = rem;
            prefix_val = cur_prefix | (static_cast<uint32_t>(chosen) << shift);
        }
        __syncthreads();
        mask_so_far |= (0xFFu << shift);
    }

    const uint32_t thresh = prefix_val;
    __shared__ int warp_cnt[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) write_cnt = 0;
    __syncthreads();

    // Deterministic ascending-order compaction (0 atomicAdd contention, bit-exact across tree/seq!)
    for (int base = 0; base < seq_len; base += 256) {
        const int s = base + tid;
        const bool gt = (s < seq_len) && (float_to_ordered_u32(srow[s]) > thresh);
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, gt);
        const int lane_off = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) warp_cnt[warp] = __popc(ballot);
        __syncthreads();
        int warp_off = 0;
        for (int w = 0; w < warp; ++w) warp_off += warp_cnt[w];
        const int out_idx = write_cnt + warp_off + lane_off;
        if (gt && out_idx < topk) out_row[out_idx] = s;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += warp_cnt[w];
            write_cnt += tot;
        }
        __syncthreads();
    }

    for (int base = 0; base < seq_len && write_cnt < topk; base += 256) {
        const int s = base + tid;
        const bool eq = (s < seq_len) && (float_to_ordered_u32(srow[s]) == thresh);
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, eq);
        const int lane_off = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) warp_cnt[warp] = __popc(ballot);
        __syncthreads();
        int warp_off = 0;
        for (int w = 0; w < warp; ++w) warp_off += warp_cnt[w];
        const int out_idx = write_cnt + warp_off + lane_off;
        if (eq && out_idx < topk) out_row[out_idx] = s;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += warp_cnt[w];
            write_cnt += tot;
        }
        __syncthreads();
    }
    if (tid == 0) topk_len[t] = topk;
}

// ============================================================================
// 7. Continuous-Batched (B = 1..4) Paged FP8/BF16 DSA Kernels (100% CUDA-Graph Safe!)
//    Supports mixed per-slot kv_pos[b], per-slot page_table[slot[b]], and optional
//    per-slot d_valid_lens[b] (for variable-length padded MTP sync inside ONE static graph!).
// ============================================================================
__global__ void dsa_kv_write_fp8_paged_batch_kernel(
    const __nv_bfloat16* __restrict__ K_in,         // [B * T_seq, 256]
    const __nv_bfloat16* __restrict__ V_in,         // [B * T_seq, 256]
    Fp8KvRow528* __restrict__ kv_pool,              // [pool_tokens]
    const int32_t* __restrict__ d_batch_pos,        // [B]
    const int32_t* __restrict__ d_batch_slots,      // [B]
    const int32_t* __restrict__ d_page_tables,      // [MAX_SLOTS, max_pages]
    int max_pages_per_seq,
    int T_seq,
    const int32_t* __restrict__ d_valid_lens = nullptr) {

    const int idx = blockIdx.x;
    const int b = idx / T_seq;
    const int lt = idx - b * T_seq;
    if (d_valid_lens != nullptr && lt >= d_valid_lens[b]) return;

    const int slot = d_batch_slots[b];
    const int32_t* pt = d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq;
    const int phys = kv_phys_pos(pt, d_batch_pos[b] + lt);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool is_v = (warp >= 2);
    const int grp = warp & 1;
    const __nv_bfloat16* src = (is_v ? V_in : K_in) + static_cast<size_t>(idx) * 256 + grp * 128;

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    Fp8KvRow528& row = kv_pool[phys];
    uint8_t* dst = (is_v ? row.v_fp8 : row.k_fp8) + grp * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8_e4m3 q(fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f));
        dst[lane * 4 + i] = q.__x;
    }
    if (lane == 0) {
        if (is_v) row.scale_v[grp] = scale;
        else      row.scale_k[grp] = scale;
    }
}

__global__ void dsa_kv_write_bf16_paged_batch_kernel(
    const __nv_bfloat16* __restrict__ K_in,         // [B * T_seq, 256]
    const __nv_bfloat16* __restrict__ V_in,         // [B * T_seq, 256]
    __nv_bfloat16* __restrict__ K_pool,             // [pool_tokens, 256]
    __nv_bfloat16* __restrict__ V_pool,             // [pool_tokens, 256]
    const int32_t* __restrict__ d_batch_pos,        // [B]
    const int32_t* __restrict__ d_batch_slots,      // [B]
    const int32_t* __restrict__ d_page_tables,      // [MAX_SLOTS, max_pages]
    int max_pages_per_seq,
    int T_seq,
    const int32_t* __restrict__ d_valid_lens = nullptr) {

    const int idx = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid >= 256) return;
    const int b = idx / T_seq;
    const int lt = idx - b * T_seq;
    if (d_valid_lens != nullptr && lt >= d_valid_lens[b]) return;

    const int slot = d_batch_slots[b];
    const int32_t* pt = d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq;
    const int phys = kv_phys_pos(pt, d_batch_pos[b] + lt);
    K_pool[static_cast<size_t>(phys) * 256 + tid] = K_in[static_cast<size_t>(idx) * 256 + tid];
    V_pool[static_cast<size_t>(phys) * 256 + tid] = V_in[static_cast<size_t>(idx) * 256 + tid];
}

__global__ void dsa_indexer_pack_qk_paged_batch_kernel(
    const __nv_bfloat16* __restrict__ q_idx_in,
    const __nv_bfloat16* __restrict__ k_idx_in,
    const __nv_bfloat16* __restrict__ w_idx_in,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ w_tilde_out,
    uint8_t* __restrict__ k_pool_fp8,
    float* __restrict__ k_pool_scale,
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_page_tables,
    int max_pages_per_seq,
    int T_seq,
    const int32_t* __restrict__ d_valid_lens = nullptr) {

    constexpr float C_W = 0.04419417382415922f;
    const int idx = blockIdx.x;
    const int b = idx / T_seq;
    const int lt = idx - b * T_seq;
    if (d_valid_lens != nullptr && lt >= d_valid_lens[b]) return;

    const int slot = d_batch_slots[b];
    const int32_t* pt = d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq;
    const int phys = kv_phys_pos(pt, d_batch_pos[b] + lt);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* src = (warp < 4)
        ? (q_idx_in + (static_cast<size_t>(idx) * 4 + warp) * 128)
        : (k_idx_in + static_cast<size_t>(idx) * 128);

    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[lane * 4 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    const float scale = dsa_upward_pow2_scale(amax);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    uint8_t* dst = (warp < 4)
        ? (q_fp8_out + (static_cast<size_t>(idx) * 4 + warp) * 128)
        : (k_pool_fp8 + static_cast<size_t>(phys) * 128);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8_e4m3 q(fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f));
        dst[lane * 4 + i] = q.__x;
    }
    if (lane == 0) {
        if (warp < 4) w_tilde_out[idx * 4 + warp] = __bfloat162float(w_idx_in[idx * 4 + warp]) * scale * C_W;
        else          k_pool_scale[phys] = scale;
    }
}

__global__ void dsa_indexer_score_paged_batch_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_tilde,
    const uint8_t* __restrict__ k_pool_fp8,
    const float* __restrict__ k_pool_scale,
    float* __restrict__ scores_out,
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_page_tables,
    int max_pages_per_seq,
    int score_stride,
    int topk,
    int T_seq,
    const int32_t* __restrict__ d_valid_lens = nullptr) {

    const int idx = blockIdx.y;
    const int b = idx / T_seq;
    const int lt = idx - b * T_seq;
    if (d_valid_lens != nullptr && lt >= d_valid_lens[b]) return;
    const int pos_t = d_batch_pos[b] + lt;
    if (pos_t + 1 <= topk) return;

    const int slot = d_batch_slots[b];
    const int32_t* pt = d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq;

    __shared__ float sq[4][128];
    __shared__ float sw[4];

    const uint8_t* q_tok = q_fp8 + static_cast<size_t>(idx) * 512;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint16_t pair = static_cast<uint16_t>(q_tok[2 * i]) | (static_cast<uint16_t>(q_tok[2 * i + 1]) << 8);
        float2 f2 = unpack_fp8x2(pair);
        int p = 2 * i;
        sq[p >> 7][p & 127] = f2.x;
        sq[(p + 1) >> 7][(p + 1) & 127] = f2.y;
    }
    if (threadIdx.x < 4) sw[threadIdx.x] = w_tilde[idx * 4 + threadIdx.x];
    __syncthreads();

    const int stride = gridDim.x * blockDim.x;
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s <= pos_t; s += stride) {
        const int phys_s = kv_phys_pos(pt, s);
        const uint4* k_u4 = reinterpret_cast<const uint4*>(k_pool_fp8 + static_cast<size_t>(phys_s) * 128);
        float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            uint4 kv = ld_nc_u4(k_u4 + blk);
            uint32_t words[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 k0 = unpack_fp8x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
                float2 k1 = unpack_fp8x2(static_cast<uint16_t>(words[w] >> 16));
                int d = blk * 16 + w * 4;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    dots[h] = fmaf(sq[h][d + 0], k0.x, dots[h]);
                    dots[h] = fmaf(sq[h][d + 1], k0.y, dots[h]);
                    dots[h] = fmaf(sq[h][d + 2], k1.x, dots[h]);
                    dots[h] = fmaf(sq[h][d + 3], k1.y, dots[h]);
                }
            }
        }
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) total = fmaf(sw[h], fmaxf(0.0f, dots[h]), total);
        scores_out[static_cast<size_t>(idx) * score_stride + s] = total * k_pool_scale[phys_s];
    }
}

__global__ void dsa_indexer_select_topk_batch_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    const int32_t* __restrict__ d_batch_pos,
    int score_stride,
    int topk,
    int T_seq,
    const int32_t* __restrict__ d_valid_lens = nullptr) {

    const int idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int b = idx / T_seq;
    const int lt = idx - b * T_seq;
    if (d_valid_lens != nullptr && lt >= d_valid_lens[b]) {
        if (tid == 0) topk_len[idx] = 0;
        return;
    }

    const int seq_len = d_batch_pos[b] + lt + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(idx) * topk;
    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += blockDim.x) out_row[i] = i;
        if (tid == 0) topk_len[idx] = seq_len;
        return;
    }

    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_val;
    __shared__ int remaining;
    __shared__ int write_cnt;

    const float* srow = scores + static_cast<size_t>(idx) * score_stride;
    if (tid == 0) { prefix_val = 0u; remaining = topk; }
    __syncthreads();

    uint32_t mask_so_far = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t cur_prefix = prefix_val;
        for (int s = tid; s < seq_len; s += blockDim.x) {
            uint32_t key = float_to_ordered_u32(srow[s]);
            if ((key & mask_so_far) == cur_prefix) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int rem = remaining, chosen = 0;
            for (int bb = 255; bb >= 0; --bb) {
                int c = static_cast<int>(hist[bb]);
                if (rem <= c) { chosen = bb; break; }
                rem -= c;
            }
            remaining = rem;
            prefix_val = cur_prefix | (static_cast<uint32_t>(chosen) << shift);
        }
        __syncthreads();
        mask_so_far |= (0xFFu << shift);
    }

    const uint32_t thresh = prefix_val;
    if (tid == 0) write_cnt = 0;
    __syncthreads();
    for (int s = tid; s < seq_len; s += blockDim.x) {
        if (float_to_ordered_u32(srow[s]) > thresh) {
            int pos = atomicAdd(&write_cnt, 1);
            if (pos < topk) out_row[pos] = s;
        }
    }
    __syncthreads();
    for (int s = tid; s < seq_len; s += blockDim.x) {
        if (write_cnt >= topk) break;
        if (float_to_ordered_u32(srow[s]) == thresh) {
            int pos = atomicAdd(&write_cnt, 1);
            if (pos < topk) out_row[pos] = s;
        }
    }
    if (tid == 0) topk_len[idx] = topk;
}

template <bool FP8_KV>
__global__ void dsa_sparse_mqa_paged_batch_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [B * T_seq, 16, 256]
    const Fp8KvRow528* __restrict__ kv_fp8,    // [pool_tokens]
    const __nv_bfloat16* __restrict__ K_bf16,  // [pool_tokens, 256]
    const __nv_bfloat16* __restrict__ V_bf16,  // [pool_tokens, 256]
    const int32_t* __restrict__ topk_indices,  // [B * T_seq, topk_stride]
    const int32_t* __restrict__ topk_lens,     // [B * T_seq]
    const int32_t* __restrict__ d_batch_slots, // [B]
    const int32_t* __restrict__ d_page_tables, // [MAX_SLOTS, max_pages]
    int max_pages_per_seq,
    __nv_bfloat16* __restrict__ O_out,         // [B * T_seq, 16, 256]
    int topk_stride,
    int T_seq) {

    constexpr int HEAD_DIM = 256;
    constexpr int TILE_K = 16;
    constexpr float ATTN_SCALE = 0.0625f;

    const int idx = blockIdx.x;
    const int n_keys = topk_lens[idx];
    if (n_keys <= 0) return;

    const int b = idx / T_seq;
    const int slot = d_batch_slots[b];
    const int32_t* pt = d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq;

    const int tid = threadIdx.x; // 0..511
    const int h = tid >> 5;
    const int lane = tid & 31;

    float q_reg[8];
    const __nv_bfloat16* q_ptr = Q_in + (static_cast<size_t>(idx) * 16 + h) * HEAD_DIM;
#pragma unroll
    for (int i = 0; i < 8; ++i) q_reg[i] = __bfloat162float(q_ptr[lane * 8 + i]) * ATTN_SCALE;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    __shared__ float sK[TILE_K][HEAD_DIM];
    __shared__ float sV[TILE_K][HEAD_DIM];
    const int32_t* idx_row = topk_indices + static_cast<size_t>(idx) * topk_stride;

    for (int base = 0; base < n_keys; base += TILE_K) {
        const int tile_n = min(TILE_K, n_keys - base);
        for (int k = tid; k < tile_n * HEAD_DIM; k += 512) {
            const int k_slot = k >> 8;
            const int d = k & 255;
            const int phys = kv_phys_pos(pt, idx_row[base + k_slot]);
            if constexpr (FP8_KV) {
                const Fp8KvRow528& row = kv_fp8[phys];
                const int grp = d >> 7;
                __nv_fp8_e4m3 fk, fv;
                fk.__x = row.k_fp8[d];
                fv.__x = row.v_fp8[d];
                sK[k_slot][d] = static_cast<float>(fk) * row.scale_k[grp];
                sV[k_slot][d] = static_cast<float>(fv) * row.scale_v[grp];
            } else {
                sK[k_slot][d] = __bfloat162float(K_bf16[static_cast<size_t>(phys) * HEAD_DIM + d]);
                sV[k_slot][d] = __bfloat162float(V_bf16[static_cast<size_t>(phys) * HEAD_DIM + d]);
            }
        }
        __syncthreads();

        for (int k_slot = 0; k_slot < tile_n; ++k_slot) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], sK[k_slot][lane * 8 + i], dot);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            const float m_new = fmaxf(m_max, dot);
            const float alpha = expf(m_max - m_new);
            const float p = expf(dot - m_new);
            l_sum = l_sum * alpha + p;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, sV[k_slot][lane * 8 + i], acc[i] * alpha);
            m_max = m_new;
        }
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* o_ptr = O_out + (static_cast<size_t>(idx) * 16 + h) * HEAD_DIM;
#pragma unroll
    for (int i = 0; i < 8; ++i) o_ptr[lane * 8 + i] = __float2bfloat16_rn(acc[i] * inv_l);
}

// Paged Prefill Tensor Core Sparse-MQA (used when page_table is non-identity during multi-slot/prefix prefill!)
template <bool FP8_KV>
__global__ void __launch_bounds__(128) dsa_sparse_mqa_tc16_paged_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q_in,    // [T, 16, 256]
    const Fp8KvRow528* __restrict__ kv_fp8,    // [pool_tokens]
    const __nv_bfloat16* __restrict__ K_bf16,  // [pool_tokens, 256]
    const __nv_bfloat16* __restrict__ V_bf16,  // [pool_tokens, 256]
    const int32_t* __restrict__ topk_indices,  // [T, topk_stride]
    const int32_t* __restrict__ topk_lens,     // [T]
    const int32_t* __restrict__ page_table,    // [max_pages]
    __nv_bfloat16* __restrict__ O_out,         // [T, 16, 256]
    int topk_stride,
    int T) {

    constexpr int HEAD_DIM = 256;
    constexpr int KV_STRIDE = 264;
    constexpr int TILE_K = 32;
    constexpr float ATTN_SCALE = 0.0625f;

    const int qtok = blockIdx.x;
    if (qtok >= T) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ alignas(16) __nv_bfloat16 sQ[16][HEAD_DIM];
    __shared__ alignas(16) __nv_bfloat16 sKV[TILE_K][KV_STRIDE];
    __shared__ alignas(16) float         sS[16][TILE_K];
    __shared__ alignas(16) __nv_bfloat16 sP[16][TILE_K];
    __shared__ float sM[16], sL[16], sAlpha[16];
    __shared__ int32_t sIdx[TILE_K];

    auto pack2 = [](__nv_bfloat16 a, __nv_bfloat16 b) -> uint32_t {
        return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&a)) |
               (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&b)) << 16);
    };
    auto mma = [](float& d0, float& d1, float& d2, float& d3,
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

    const uint4* q_u4 = reinterpret_cast<const uint4*>(Q_in + static_cast<size_t>(qtok) * 16 * HEAD_DIM);
    for (int i = tid; i < (16 * HEAD_DIM) / 8; i += 128) {
        uint4 qv = ld_nc_u4(q_u4 + i);
        uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w}, ow[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw[w]));
            __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * ATTN_SCALE, f2.y * ATTN_SCALE);
            ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint4*>(&sQ[i >> 5][(i & 31) << 3]) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    if (tid < 16) { sM[tid] = -INFINITY; sL[tid] = 0.0f; }

    float accO[8][4];
#pragma unroll
    for (int in = 0; in < 8; ++in) accO[in][0] = accO[in][1] = accO[in][2] = accO[in][3] = 0.0f;

    const int n_keys = topk_lens[qtok];
    const int32_t* idx_row = topk_indices + static_cast<size_t>(qtok) * topk_stride;
    __syncthreads();

    auto load_kv_tile = [&](int tile_n, bool load_v) {
        if constexpr (FP8_KV) {
            for (int i = tid; i < TILE_K * (HEAD_DIM / 16); i += 128) {
                int ks = i >> 4, d = (i & 15) << 4;
                if (ks < tile_n) {
                    const Fp8KvRow528& row = kv_fp8[sIdx[ks]];
                    const float sc = load_v ? row.scale_v[d >> 7] : row.scale_k[d >> 7];
                    const uint4 pv = ld_nc_u4(reinterpret_cast<const uint4*>((load_v ? row.v_fp8 : row.k_fp8) + d));
                    const uint32_t words[4] = {pv.x, pv.y, pv.z, pv.w};
                    uint32_t out0[4], out1[4];
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        float2 f0 = unpack_fp8x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
                        float2 f1 = unpack_fp8x2(static_cast<uint16_t>(words[w] >> 16));
                        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
                        out0[2 * w + 0] = *reinterpret_cast<const uint32_t*>(&b0);
                        out0[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&b1);
                    }
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        float2 f0 = unpack_fp8x2(static_cast<uint16_t>(words[2 + w] & 0xFFFFu));
                        float2 f1 = unpack_fp8x2(static_cast<uint16_t>(words[2 + w] >> 16));
                        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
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
            for (int i = tid; i < TILE_K * (HEAD_DIM / 8); i += 128) {
                int ks = i >> 5, d = (i & 31) << 3;
                uint4 v = (ks < tile_n) ? ld_nc_u4(reinterpret_cast<const uint4*>(src_base + static_cast<size_t>(sIdx[ks]) * HEAD_DIM + d))
                                        : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sKV[ks][d]) = v;
            }
        }
    };

    for (int base = 0; base < n_keys; base += TILE_K) {
        const int tile_n = min(TILE_K, n_keys - base);
        if (tid < tile_n) sIdx[tid] = kv_phys_pos(page_table, idx_row[base + tid]);
        __syncthreads();

        load_kv_tile(tile_n, false);
        __syncthreads();
        {
            const int n0 = warp_id * 8;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
            for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[g    ][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + 8 + 2 * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[n0 + g][k0 + 8 + 2 * t]);
                mma(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            }
            int c0 = n0 + 2 * t;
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
            float m_old = sM[r], m_new = fmaxf(m_old, rmax);
            float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            float p = (lane < tile_n) ? expf(val - m_new) : 0.0f;
            float psum = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
            sP[r][lane] = __float2bfloat16_rn(p);
            if (lane == 0) { sM[r] = m_new; sL[r] = sL[r] * alpha + psum; sAlpha[r] = alpha; }
        }
        __syncthreads();

        {
            const float a_r0 = sAlpha[g], a_r1 = sAlpha[g + 8];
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
#pragma unroll
            for (int k0 = 0; k0 < TILE_K; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sP[g    ][k0 + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][k0 + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sP[g    ][k0 + 8 + 2 * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][k0 + 8 + 2 * t]);
#pragma unroll
                for (int in = 0; in < 8; ++in) {
                    int vc = v_base + in * 8 + g;
                    uint32_t b0 = pack2(sKV[k0 + 2 * t    ][vc], sKV[k0 + 2 * t + 1    ][vc]);
                    uint32_t b1 = pack2(sKV[k0 + 8 + 2 * t][vc], sKV[k0 + 8 + 2 * t + 1][vc]);
                    mma(accO[in][0], accO[in][1], accO[in][2], accO[in][3], a0, a1, a2, a3, b0, b1);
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
        o0[c0    ] = __float2bfloat16_rn(accO[in][0] * inv0);
        o0[c0 + 1] = __float2bfloat16_rn(accO[in][1] * inv0);
        o1[c0    ] = __float2bfloat16_rn(accO[in][2] * inv1);
        o1[c0 + 1] = __float2bfloat16_rn(accO[in][3] * inv1);
    }
}

// ============================================================================
// World-First Speculative Tree Verification for NoPE Sparse-DSA (0.0000 KL!)
//   `packed_anc_masks`: 8 bits per tree node t (t in 0..7); bit j == 1 iff node j
//   is an ancestor of node t (including t itself).
//   For 6-node tree (0->1->2->3, 0->4->5): packed_anc_masks = 0x000031110F070301ULL.
//   Since DSA is NoPE, dsa_sparse_mqa_kernel<FP8_KV> needs ZERO changes!
// ============================================================================
__global__ void dsa_indexer_score_tree_dpos_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_tilde,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_cache_scale,
    float* __restrict__ scores_out,
    const int32_t* __restrict__ d_pos_start,
    int score_stride,
    int topk,
    int T,
    uint64_t packed_anc_masks,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.y;
    if (t >= T) return;
    const int pos_start = *d_pos_start;
    const uint32_t mask_t = static_cast<uint32_t>((packed_anc_masks >> (t * 8)) & 0xFFu);
    if (pos_start + __popc(mask_t) <= topk) return;

    const int pos_t = pos_start + t;
    __shared__ float sq[4][128];
    __shared__ float sw[4];

    const uint8_t* q_tok = q_fp8 + static_cast<size_t>(t) * 512;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint16_t pair = static_cast<uint16_t>(q_tok[2 * i]) |
                        (static_cast<uint16_t>(q_tok[2 * i + 1]) << 8);
        float2 f2 = unpack_fp8x2(pair);
        int idx = 2 * i;
        sq[idx >> 7][idx & 127] = f2.x;
        sq[(idx + 1) >> 7][(idx + 1) & 127] = f2.y;
    }
    if (threadIdx.x < 4) sw[threadIdx.x] = w_tilde[t * 4 + threadIdx.x];
    __syncthreads();

    const int stride = gridDim.x * blockDim.x;
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s <= pos_t; s += stride) {
        if (s >= pos_start && !((mask_t >> (s - pos_start)) & 1u)) {
            scores_out[static_cast<size_t>(t) * score_stride + s] = -INFINITY;
            continue;
        }
        const int phys_s = kv_phys_pos(page_table, s);
        const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128);
        float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            uint4 kv = ld_nc_u4(k_u4 + blk);
            uint32_t words[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 k0 = unpack_fp8x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
                float2 k1 = unpack_fp8x2(static_cast<uint16_t>(words[w] >> 16));
                int d = blk * 16 + w * 4;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    dots[h] = fmaf(sq[h][d + 0], k0.x, dots[h]);
                    dots[h] = fmaf(sq[h][d + 1], k0.y, dots[h]);
                    dots[h] = fmaf(sq[h][d + 2], k1.x, dots[h]);
                    dots[h] = fmaf(sq[h][d + 3], k1.y, dots[h]);
                }
            }
        }
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) total = fmaf(sw[h], fmaxf(0.0f, dots[h]), total);
        scores_out[static_cast<size_t>(t) * score_stride + s] = total * k_cache_scale[phys_s];
    }
}

__global__ void dsa_indexer_select_topk_tree_dpos_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out,
    int32_t* __restrict__ topk_len,
    const int32_t* __restrict__ d_pos_start,
    int score_stride,
    int topk,
    int T,
    uint64_t packed_anc_masks) {

    const int pos_start = *d_pos_start;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const uint32_t mask_t = static_cast<uint32_t>((packed_anc_masks >> (t * 8)) & 0xFFu);
    const int valid_cnt = pos_start + __popc(mask_t);
    const int seq_len = pos_start + t + 1;
    int32_t* out_row = topk_out + static_cast<size_t>(t) * topk;

    if (valid_cnt <= topk) {
        for (int i = tid; i < pos_start; i += blockDim.x) out_row[i] = i;
        if (tid == 0) {
            int w = pos_start;
            uint32_t m = mask_t;
            while (m != 0u) {
                int bit = __ffs(static_cast<int>(m)) - 1;
                m &= (m - 1u);
                out_row[w++] = pos_start + bit;
            }
            topk_len[t] = valid_cnt;
        }
        return;
    }

    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_val;
    __shared__ int remaining;
    __shared__ int write_cnt;

    const float* srow = scores + static_cast<size_t>(t) * score_stride;
    if (tid == 0) { prefix_val = 0u; remaining = topk; }
    __syncthreads();

    uint32_t mask_so_far = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t cur_prefix = prefix_val;
        for (int s = tid; s < seq_len; s += blockDim.x) {
            if (s >= pos_start && !((mask_t >> (s - pos_start)) & 1u)) continue;
            uint32_t key = float_to_ordered_u32(srow[s]);
            if ((key & mask_so_far) == cur_prefix) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = remaining;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                int c = static_cast<int>(hist[b]);
                if (rem <= c) { chosen = b; break; }
                rem -= c;
            }
            remaining = rem;
            prefix_val = cur_prefix | (static_cast<uint32_t>(chosen) << shift);
        }
        __syncthreads();
        mask_so_far |= (0xFFu << shift);
    }

    const uint32_t thresh = prefix_val;
    __shared__ int warp_cnt[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) write_cnt = 0;
    __syncthreads();

    // Deterministic ascending-order compaction (matches dsa_indexer_select_topk_dpos_kernel bit-for-bit!)
    for (int base = 0; base < seq_len; base += 256) {
        const int s = base + tid;
        const bool valid = (s < seq_len) && !(s >= pos_start && !((mask_t >> (s - pos_start)) & 1u));
        const bool gt = valid && (float_to_ordered_u32(srow[s]) > thresh);
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, gt);
        const int lane_off = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) warp_cnt[warp] = __popc(ballot);
        __syncthreads();
        int warp_off = 0;
        for (int w = 0; w < warp; ++w) warp_off += warp_cnt[w];
        const int out_idx = write_cnt + warp_off + lane_off;
        if (gt && out_idx < topk) out_row[out_idx] = s;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += warp_cnt[w];
            write_cnt += tot;
        }
        __syncthreads();
    }

    for (int base = 0; base < seq_len && write_cnt < topk; base += 256) {
        const int s = base + tid;
        const bool valid = (s < seq_len) && !(s >= pos_start && !((mask_t >> (s - pos_start)) & 1u));
        const bool eq = valid && (float_to_ordered_u32(srow[s]) == thresh);
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, eq);
        const int lane_off = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) warp_cnt[warp] = __popc(ballot);
        __syncthreads();
        int warp_off = 0;
        for (int w = 0; w < warp; ++w) warp_off += warp_cnt[w];
        const int out_idx = write_cnt + warp_off + lane_off;
        if (eq && out_idx < topk) out_row[out_idx] = s;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += warp_cnt[w];
            write_cnt += tot;
        }
        __syncthreads();
    }
    if (tid == 0) topk_len[t] = topk;
}

// Post-Verify Alt-Branch KV + Indexer K Compaction (Grid = n_copy, Block = 256)
// Copies n_copy (1 or 2) rows from pos_start + src_off + j -> pos_start + dst_off + j
// (Requires dst_off + n_copy <= src_off so source & destination ranges are disjoint!).
template <bool FP8_KV>
__global__ void dsa_kv_compact_alt_kernel(
    Fp8KvRow528* __restrict__ kv_fp8,
    __nv_bfloat16* __restrict__ k_bf16,
    __nv_bfloat16* __restrict__ v_bf16,
    uint8_t* __restrict__ idx_k_fp8,
    float* __restrict__ idx_k_scale,
    int pos_start,
    int src_off,
    int dst_off,
    int n_copy,
    const int32_t* __restrict__ page_table = nullptr) {

    const int j = blockIdx.x;
    const int tid = threadIdx.x;
    if (j >= n_copy) return;

    const int phys_src = kv_phys_pos(page_table, pos_start + src_off + j);
    const int phys_dst = kv_phys_pos(page_table, pos_start + dst_off + j);

    if constexpr (FP8_KV) {
        static_assert(sizeof(Fp8KvRow528) == 528, "Fp8KvRow528 must be 528 bytes (132 uint32)");
        if (tid < 132) {
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(&kv_fp8[phys_src]);
            uint32_t* d32 = reinterpret_cast<uint32_t*>(&kv_fp8[phys_dst]);
            d32[tid] = s32[tid];
        }
    } else {
        if (tid < 256) {
            k_bf16[static_cast<size_t>(phys_dst) * 256 + tid] = k_bf16[static_cast<size_t>(phys_src) * 256 + tid];
            v_bf16[static_cast<size_t>(phys_dst) * 256 + tid] = v_bf16[static_cast<size_t>(phys_src) * 256 + tid];
        }
    }
    if (tid < 128) {
        idx_k_fp8[static_cast<size_t>(phys_dst) * 128 + tid] = idx_k_fp8[static_cast<size_t>(phys_src) * 128 + tid];
    }
    if (tid == 0) {
        idx_k_scale[phys_dst] = idx_k_scale[phys_src];
    }
}

} // namespace chonk::kernels
