#pragma once
// spark.cu — Native CUDA 13 Kernels for DFlash 2 Parallel Block-Diffusion Speculative Decoding
//
// Exact implementation of DFlash2DraftModel (5-layer bidirectional block-diffusion drafter):
//   - Target block-readout tap packing ([T, 5, D])
//   - CUDA-Graph-safe device-side context counter & block-ID helpers
//   - GroupedDynamicCausalConv (base_kernel [2, K=4, D] + kernel_projection [2*K*G, D], group_size=16)
//   - Per-head QK-RMSNorm + Qwen3 half-split RoPE (IEEE sincosf up to 1M ctx, no_rope_layers for L4)
//   - Non-causal GQA (24 Q heads, 8 KV heads, head_dim=128, sliding window 4096 on L0..L3, full on L4)
//   - Exact Top-64/128 -> Top-32 extraction from FP8 rescored logits (< 2 us) + 2-pass FP32 fallback
//   - GPU CandidateSelector (rank=256 bilinear pair scorer, CUDA-Graph-safe device T>=0 & seed)

#include "env_utils.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace chonk {

// ---------------------------------------------------------------------------
// 0. CUDA-Graph-Safe Device-Side Helpers for Fused [Ingest(T_sync) -> Draft(B) -> Verify(B)]
// ---------------------------------------------------------------------------
__global__ void dflash_advance_ctx_len_kernel(
    int32_t* __restrict__ d_ctx_len,
    int32_t delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && d_ctx_len != nullptr) {
        *d_ctx_len += delta;
    }
}

inline void launch_dflash_advance_ctx_len(
    int32_t* d_ctx_len,
    int32_t delta,
    cudaStream_t stream = nullptr) {
    if (d_ctx_len == nullptr || delta == 0) return;
    dflash_advance_ctx_len_kernel<<<1, 1, 0, stream>>>(d_ctx_len, delta);
}

// Populates block_ids[0] = *d_anchor_tok, block_ids[1..B-1] = mask_token_id on GPU (0 host sync!)
__global__ void dflash_init_block_ids_kernel(
    int32_t* __restrict__ block_ids,
    const int32_t* __restrict__ d_anchor_tok,
    int32_t mask_token_id,
    int B) {
    const int i = threadIdx.x;
    if (i >= B) return;
    block_ids[i] = (i == 0 && d_anchor_tok != nullptr) ? *d_anchor_tok : mask_token_id;
}

inline void launch_dflash_init_block_ids(
    int32_t* block_ids,
    const int32_t* d_anchor_tok,
    int32_t mask_token_id,
    int B,
    cudaStream_t stream = nullptr) {
    if (block_ids == nullptr || B <= 0) return;
    const int threads = (B <= 32) ? 32 : ((B + 31) & ~31);
    dflash_init_block_ids_kernel<<<1, threads, 0, stream>>>(
        block_ids, d_anchor_tok, mask_token_id, B);
}

// V11 Surgeon H: Pack top-4 distinct contextual DFlash2 draft runner-up IDs per verify row into
// AffQ4Cert Stage-0 seed buffer [B, 4]:
//   - Rows m = 0..B-2: up to 4 distinct valid IDs from top_i[m, 0..5] skipping verify_toks[m+1]
//   - Row  m = B-1 (bonus slot): [-1, -1, -1, -1]
__global__ void dflash_pack_affq4_seeds_kernel(
    const int32_t* __restrict__ top_i,       // [B-1, 32] descending draft candidates
    const int32_t* __restrict__ verify_toks, // optional [B]; skips verify_toks[m+1]
    int32_t*       __restrict__ seed_cands,  // [B, 4]
    int B) {
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= B) return;
    int32_t* dst = seed_cands + static_cast<size_t>(m) * 4;
    if (m >= B - 1) {
        dst[0] = -1; dst[1] = -1; dst[2] = -1; dst[3] = -1;
        return;
    }
    const int32_t* src = top_i + static_cast<size_t>(m) * 32;
    const int32_t skip_id = (verify_toks != nullptr) ? __ldg(verify_toks + m + 1) : -1;
    int out_k = 0;
    #pragma unroll
    for (int i = 0; i < 6 && out_k < 4; ++i) {
        const int32_t cid = __ldg(src + i);
        if (cid >= 0 && cid != skip_id) {
            bool dup = false;
            for (int p = 0; p < out_k; ++p) {
                if (dst[p] == cid) { dup = true; break; }
            }
            if (!dup) dst[out_k++] = cid;
        }
    }
    while (out_k < 4) dst[out_k++] = -1;
}

inline void launch_dflash_pack_affq4_seeds(
    const int32_t* d_top_i,
    const int32_t* d_verify_toks,
    int32_t* d_seed_cands,
    int B,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || d_top_i == nullptr || d_seed_cands == nullptr) return;
    const int blocks = (B + 31) >> 5;
    dflash_pack_affq4_seeds_kernel<<<blocks, 32, 0, stream>>>(
        d_top_i, d_verify_toks, d_seed_cands, B);
}

// ---------------------------------------------------------------------------
// 1. Target block-readout tap packer: src [T, D] -> dst [T, n_taps, D] slot `tap_slot`
// ---------------------------------------------------------------------------
__global__ void dflash_pack_tap_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int T, int D, int n_taps, int tap_slot) {

    const int vec_d = D >> 3;  // 8 BF16 per uint4 (D=3072 -> 384)
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || idx >= vec_d) return;

    const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(t) * D);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (static_cast<size_t>(t) * n_taps + tap_slot) * D);
    d4[idx] = s4[idx];
}

// ---------------------------------------------------------------------------
// 1b. V10.7 1-CTA-Per-Row Fused Ring-Staging Tap Packer (`<<<T, 384>>>`)
//     Writes row `r` directly to `(base_row + (*d_stage_off) + r)` in `d_dflash_taps_`
//     using 128-bit `uint4` loads/stores (384 threads x 8 BF16 = 3072 = 1 iter, 0 loops!).
//     Eliminates separate D2D staging copy in `step_mtp_dyn_morph_c1` (CUDA-Graph-safe!).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(384, 4) dflash_pack_tap_ring_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int T,
    int D,
    int n_taps,
    int tap_slot,
    int base_row = 0,
    const int32_t* __restrict__ d_stage_off = nullptr,
    int dst_cap = 0) {

    const int r = static_cast<int>(blockIdx.x);
    if (r >= T) return;

    const int dst_row = base_row + ((d_stage_off != nullptr) ? *d_stage_off : 0) + r;
    if (dst_row < 0 || (dst_cap > 0 && dst_row >= dst_cap)) return;

    const int vec_d = D >> 3;  // 8 BF16 per uint4 (D=3072 -> 384)
    const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(r) * D);
    uint4*       d4 = reinterpret_cast<uint4*>(dst + (static_cast<size_t>(dst_row) * n_taps + tap_slot) * D);

    if (vec_d == 384 && blockDim.x == 384) {
        d4[threadIdx.x] = s4[threadIdx.x];
    } else {
        for (int idx = static_cast<int>(threadIdx.x); idx < vec_d; idx += static_cast<int>(blockDim.x)) {
            d4[idx] = s4[idx];
        }
    }
}

inline void launch_dflash_pack_tap_ring_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    int T,
    int D,
    int n_taps,
    int tap_slot,
    int base_row = 0,
    const int32_t* d_stage_off = nullptr,
    int dst_cap = 0,
    cudaStream_t stream = nullptr) {
    if (src == nullptr || dst == nullptr || T <= 0 || D <= 0) return;
    dflash_pack_tap_ring_bf16_kernel<<<T, 384, 0, stream>>>(
        src, dst, T, D, n_taps, tap_slot, base_row, d_stage_off, dst_cap);
}

// ---------------------------------------------------------------------------
// 2. Vectorized Register-Cached RMSNorm (FP32 accum, BF16 out) for DFlash2 (D=3072, eps=1e-6)
//    100% compatible with BOTH <<<T, 256>>> and <<<T, 384>>> callers!
//    Uses 128-bit `uint4` (8 BF16) loads/stores and caches `x` in registers -> 0 re-reads!
// ---------------------------------------------------------------------------
__global__ void dflash_rmsnorm_bf16_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* out,
    int T, int D, float eps) {

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * D;
    __nv_bfloat16* orow = out + static_cast<size_t>(t) * D;

    const int tid   = static_cast<int>(threadIdx.x);
    const int bdim  = static_cast<int>(blockDim.x);
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int nwarp = bdim >> 5;
    __shared__ float s_warp[32];

    auto reduce_inv_rms = [&](float ss) -> float {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
        if (lane == 0) s_warp[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < nwarp) ? s_warp[lane] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) s_warp[0] = rsqrtf(v / static_cast<float>(D) + eps);
        }
        __syncthreads();
        return s_warp[0];
    };

    if ((D & 7) == 0) {
        const int vec_d = D >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        uint4*       o4 = reinterpret_cast<uint4*>(orow);

        auto sum_sq_u4 = [](const uint4& xv, float ss) -> float {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, ss));
            ss = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss));
            ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, ss));
            ss = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss));
            return ss;
        };
        auto scale_store_u4 = [](const uint4& xv, const uint4& wv, float inv_rms, uint4* dst) {
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(x2.x * inv_rms * w2.x, x2.y * inv_rms * w2.y);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(x3.x * inv_rms * w3.x, x3.y * inv_rms * w3.y);
            uint4 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&b0);
            ov.y = *reinterpret_cast<const uint32_t*>(&b1);
            ov.z = *reinterpret_cast<const uint32_t*>(&b2);
            ov.w = *reinterpret_cast<const uint32_t*>(&b3);
            *dst = ov;
        };

        if (vec_d <= 2 * bdim) {
            // Fast register-cached path: D=3072 with 256 or 384 threads -> 1-2 uint4/thread, ZERO x re-reads!
            uint4 rx0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 rx1 = make_uint4(0u, 0u, 0u, 0u);
            float ss = 0.0f;
            const bool has0 = (tid < vec_d);
            const bool has1 = (tid + bdim < vec_d);
            if (has0) { rx0 = x4[tid];        ss = sum_sq_u4(rx0, ss); }
            if (has1) { rx1 = x4[tid + bdim]; ss = sum_sq_u4(rx1, ss); }
            const float inv_rms = reduce_inv_rms(ss);
            if (has0) scale_store_u4(rx0, __ldg(w4 + tid),        inv_rms, o4 + tid);
            if (has1) scale_store_u4(rx1, __ldg(w4 + tid + bdim), inv_rms, o4 + tid + bdim);
        } else {
            float ss = 0.0f;
            for (int i = tid; i < vec_d; i += bdim) ss = sum_sq_u4(x4[i], ss);
            const float inv_rms = reduce_inv_rms(ss);
            for (int i = tid; i < vec_d; i += bdim) scale_store_u4(x4[i], __ldg(w4 + i), inv_rms, o4 + i);
        }
        return;
    }

    // Scalar fallback for non-multiple-of-8 D
    float ss = 0.0f;
    for (int d = tid; d < D; d += bdim) {
        float v = __bfloat162float(xr[d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = reduce_inv_rms(ss);
    for (int d = tid; d < D; d += bdim) {
        float v = __bfloat162float(xr[d]) * inv_rms * __bfloat162float(w[d]);
        orow[d] = __float2bfloat16(v);
    }
}

// ---------------------------------------------------------------------------
// 3. GroupedDynamicCausalConv (exact match to z-lab/dflash DFlash2DraftModel)
//    hidden: [B, D]
//    dyn   : [B, 2, K, G]   (from kernel_projection, G = D / group_size)
//    base  : [2, K, D]      (base_kernel)
//    side  : 0 (prepare) or 1 (finish)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) dflash_grouped_dynamic_conv_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    int B, int D, int K, int group_size, int side) {

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= B || c >= D) return;

    const int G = (group_size == 16) ? (D >> 4) : (D / group_size);
    const int g = (group_size == 16) ? (c >> 4) : (c / group_size);
    const int dyn_stride = 2 * K * G;
    const __nv_bfloat16* dyn_row = dyn + static_cast<size_t>(t) * dyn_stride + side * K * G;
    const __nv_bfloat16* base_side = base + static_cast<size_t>(side) * K * D;

    float acc = 0.0f;
    const int max_off = (t + 1 < K) ? (t + 1) : K;
    if (K == 4) {
        #pragma unroll
        for (int off = 0; off < 4; ++off) {
            if (off < max_off) {
                const float val = __bfloat162float(hidden[static_cast<size_t>(t - off) * D + c]);
                const float bk  = __bfloat162float(__ldg(base_side + static_cast<size_t>(off) * D + c));
                const float dk  = __bfloat162float(dyn_row[off * G + g]);
                acc = fmaf(bk + dk, val, acc);
            }
        }
    } else {
        for (int off = 0; off < max_off; ++off) {
            const float val = __bfloat162float(hidden[static_cast<size_t>(t - off) * D + c]);
            const float bk  = __bfloat162float(__ldg(base_side + static_cast<size_t>(off) * D + c));
            const float dk  = __bfloat162float(dyn_row[off * G + g]);
            acc = fmaf(bk + dk, val, acc);
        }
    }
    out[static_cast<size_t>(t) * D + c] = __float2bfloat16(acc);
}

// ---------------------------------------------------------------------------
// 3b. V10.7 Vectorized 1-CTA-Per-Row GroupedDynamicCausalConv (`<<<B, 384>>>`)
//     128-bit `uint4` (8 consecutive channels share 1 `dyn` group when group_size % 8 == 0!).
//     When `RESIDUAL_ADD == true`: fuses `side == 1` finish conv + `d_dflash_h_ += conv_out`
//     with exact BF16 intermediate rounding (eliminates 10 launches + 10 [B,D] round-trips!).
// ---------------------------------------------------------------------------
template <bool RESIDUAL_ADD>
__global__ void __launch_bounds__(384, 4) dflash_grouped_dynamic_conv_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    int B, int D, int K, int group_size, int side) {

    const int t = static_cast<int>(blockIdx.x);
    if (t >= B) return;

    const int vec_d = D >> 3; // 384 for D=3072
    const int G = (group_size == 16) ? (D >> 4) : (D / group_size);
    const int dyn_stride = 2 * K * G;
    const __nv_bfloat16* dyn_row = dyn + static_cast<size_t>(t) * dyn_stride + side * K * G;
    const __nv_bfloat16* base_side = base + static_cast<size_t>(side) * K * D;
    const int max_off = (t + 1 < K) ? (t + 1) : K;

    for (int idx = static_cast<int>(threadIdx.x); idx < vec_d; idx += static_cast<int>(blockDim.x)) {
        const int g = (group_size == 16) ? (idx >> 1) : ((idx << 3) / group_size);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        auto accum_off = [&](int off) {
            const float dk = __bfloat162float(dyn_row[off * G + g]);
            const uint4 hv = reinterpret_cast<const uint4*>(hidden + static_cast<size_t>(t - off) * D)[idx];
            const uint4 bv = __ldg(reinterpret_cast<const uint4*>(base_side + static_cast<size_t>(off) * D) + idx);
            const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
            const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
            const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
            const float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
            const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
            const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
            const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
            const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
            a0 = fmaf(b0.x + dk, h0.x, a0); a1 = fmaf(b0.y + dk, h0.y, a1);
            a2 = fmaf(b1.x + dk, h1.x, a2); a3 = fmaf(b1.y + dk, h1.y, a3);
            a4 = fmaf(b2.x + dk, h2.x, a4); a5 = fmaf(b2.y + dk, h2.y, a5);
            a6 = fmaf(b3.x + dk, h3.x, a6); a7 = fmaf(b3.y + dk, h3.y, a7);
        };

        if (K == 4) {
            #pragma unroll
            for (int off = 0; off < 4; ++off) {
                if (off < max_off) accum_off(off);
            }
        } else {
            for (int off = 0; off < max_off; ++off) accum_off(off);
        }

        __nv_bfloat162 c0 = __floats2bfloat162_rn(a0, a1);
        __nv_bfloat162 c1 = __floats2bfloat162_rn(a2, a3);
        __nv_bfloat162 c2 = __floats2bfloat162_rn(a4, a5);
        __nv_bfloat162 c3 = __floats2bfloat162_rn(a6, a7);

        uint4* o4 = reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * D) + idx;
        if constexpr (RESIDUAL_ADD) {
            const uint4 rv = *o4;
            const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
            const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
            const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z));
            const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w));
            const float2 f0 = __bfloat1622float2(c0);
            const float2 f1 = __bfloat1622float2(c1);
            const float2 f2 = __bfloat1622float2(c2);
            const float2 f3 = __bfloat1622float2(c3);
            c0 = __floats2bfloat162_rn(r0.x + f0.x, r0.y + f0.y);
            c1 = __floats2bfloat162_rn(r1.x + f1.x, r1.y + f1.y);
            c2 = __floats2bfloat162_rn(r2.x + f2.x, r2.y + f2.y);
            c3 = __floats2bfloat162_rn(r3.x + f3.x, r3.y + f3.y);
        }
        uint4 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&c0);
        ov.y = *reinterpret_cast<const uint32_t*>(&c1);
        ov.z = *reinterpret_cast<const uint32_t*>(&c2);
        ov.w = *reinterpret_cast<const uint32_t*>(&c3);
        *o4 = ov;
    }
}

inline void launch_dflash_grouped_dynamic_conv_vec8_bf16(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* dyn,
    const __nv_bfloat16* base,
    __nv_bfloat16* out,
    int B, int D, int K, int group_size, int side,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || D <= 0) return;
    if ((D & 7) == 0 && (group_size & 7) == 0) {
        dflash_grouped_dynamic_conv_vec8_bf16_kernel<false><<<B, 384, 0, stream>>>(
            hidden, dyn, base, out, B, D, K, group_size, side);
    } else {
        dflash_grouped_dynamic_conv_bf16_kernel<<<dim3((D + 255) / 256, B), 256, 0, stream>>>(
            hidden, dyn, base, out, B, D, K, group_size, side);
    }
}

__global__ void __launch_bounds__(256, 4) dflash_residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int total);

inline void launch_dflash_grouped_dynamic_conv_add_vec8_bf16(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* dyn,
    const __nv_bfloat16* base,
    __nv_bfloat16* residual_dst,
    __nv_bfloat16* scratch_fallback,
    int B, int D, int K, int group_size, int side,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || D <= 0) return;
    if ((D & 7) == 0 && (group_size & 7) == 0) {
        dflash_grouped_dynamic_conv_vec8_bf16_kernel<true><<<B, 384, 0, stream>>>(
            hidden, dyn, base, residual_dst, B, D, K, group_size, side);
    } else {
        dflash_grouped_dynamic_conv_bf16_kernel<<<dim3((D + 255) / 256, B), 256, 0, stream>>>(
            hidden, dyn, base, scratch_fallback, B, D, K, group_size, side);
        dflash_residual_add_bf16_kernel<<<(B * D + 255) / 256, 256, 0, stream>>>(
            residual_dst, scratch_fallback, B * D);
    }
}

// ---------------------------------------------------------------------------
// 4. Context KV: per-head RMSNorm + optional Qwen3 half-split RoPE + write KV cache
//    kv_in   : [N, 2 * KV_DIM] where KV_DIM = n_kv_heads * head_dim = 8 * 128 = 1024
//    k_norm  : [128]
//    k_cache : [cap, KV_DIM] (ring_size=4096 for sliding layers, 0 for linear full layer)
//    v_cache : [cap, KV_DIM]
//    Grid: dim3(n_kv_heads, N), Block: 128
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6) dflash_ctx_kv_norm_rope_store_kernel(
    const __nv_bfloat16* __restrict__ kv_in,
    const __nv_bfloat16* __restrict__ k_norm,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int N, int n_kv_heads, int head_dim,
    int pos_start_imm, const int32_t* __restrict__ d_pos_start,
    int ring_size, int cache_cap, int use_rope, float eps, float theta,
    int pos_delta = 0) {

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    // Block-uniform early exit only; d >= head_dim must still join every barrier/shuffle.
    if (h >= n_kv_heads || t >= N) return;

    const int kv_dim = n_kv_heads * head_dim;
    const int pos = (d_pos_start ? *d_pos_start : pos_start_imm) + pos_delta + t;
    if (pos < 0) return;
    const int slot = (ring_size > 0)
        ? (((ring_size & (ring_size - 1)) == 0) ? (pos & (ring_size - 1)) : (pos % ring_size))
        : pos;
    if (slot < 0 || slot >= cache_cap) return;

    const __nv_bfloat16* row = kv_in + static_cast<size_t>(t) * (2 * kv_dim);
    const bool valid_d = (d < head_dim);
    const float k_raw = valid_d ? __bfloat162float(row[h * head_dim + d]) : 0.0f;
    const __nv_bfloat16 v_raw = valid_d ? row[kv_dim + h * head_dim + d] : __float2bfloat16(0.0f);

    // RMSNorm across head_dim=128 (4 warps)
    float ss = k_raw * k_raw;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float s_w[4];
    __shared__ float s_k[128];
    __shared__ float2 s_sc[64];
    const int wid = d >> 5;
    const int lane = d & 31;
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float kn = valid_d ? (k_raw * s_w[0] * __bfloat162float(__ldg(k_norm + d))) : 0.0f;
    float k_final = kn;
    if (use_rope) {
        const int half = head_dim >> 1;
        if (valid_d) s_k[d] = kn;
        if (d < half) {
            const float freq = powf(theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
            float s, c;
            // Exact IEEE range reduction (safe up to pos = 1,048,576+)
            sincosf(static_cast<float>(pos) * freq, &s, &c);
            s_sc[d] = make_float2(s, c);
        }
        __syncthreads();
        if (valid_d) {
            const int i = (d < half) ? d : (d - half);
            const float2 sc = s_sc[i];
            if (d < half) {
                k_final = fmaf(kn, sc.y, -s_k[d + half] * sc.x);
            } else {
                k_final = fmaf(kn, sc.y,  s_k[i] * sc.x);
            }
        }
    }

    if (valid_d) {
        k_cache[static_cast<size_t>(slot) * kv_dim + h * head_dim + d] = __float2bfloat16(k_final);
        v_cache[static_cast<size_t>(slot) * kv_dim + h * head_dim + d] = v_raw;
    }
}

// ---------------------------------------------------------------------------
// 4b. Wave 1A FP8 E4M3 Context KV Store with Exact Per-(Token, Head) FP32 Scales
//     k_cache_fp8    : [cap, KV_DIM] signed E4M3
//     v_cache_fp8    : [cap, KV_DIM] signed E4M3
//     kv_scale_cache : [cap, n_kv_heads] float2 (.x = k_scale, .y = v_scale)
//     Grid: dim3(n_kv_heads, N), Block: 128
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6) dflash_ctx_kv_norm_rope_store_fp8_kernel(
    const __nv_bfloat16* __restrict__ kv_in,
    const __nv_bfloat16* __restrict__ k_norm,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float2* __restrict__ kv_scale_cache,
    int N, int n_kv_heads, int head_dim,
    int pos_start_imm, const int32_t* __restrict__ d_pos_start,
    int ring_size, int cache_cap, int use_rope, float eps, float theta,
    int pos_delta = 0) {

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_kv_heads || t >= N) return;

    const int kv_dim = n_kv_heads * head_dim;
    const int pos = (d_pos_start ? *d_pos_start : pos_start_imm) + pos_delta + t;
    if (pos < 0) return;
    const int slot = (ring_size > 0)
        ? (((ring_size & (ring_size - 1)) == 0) ? (pos & (ring_size - 1)) : (pos % ring_size))
        : pos;
    if (slot < 0 || slot >= cache_cap) return;

    const __nv_bfloat16* row = kv_in + static_cast<size_t>(t) * (2 * kv_dim);
    const bool valid_d = (d < head_dim);
    const float k_raw = valid_d ? __bfloat162float(row[h * head_dim + d]) : 0.0f;
    const float v_f   = valid_d ? __bfloat162float(row[kv_dim + h * head_dim + d]) : 0.0f;

    // RMSNorm across head_dim=128 (4 warps)
    float ss = k_raw * k_raw;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float s_w[4];
    __shared__ float s_k[128];
    __shared__ float2 s_sc[64];
    __shared__ float s_ka[4];
    __shared__ float s_va[4];
    const int wid = d >> 5;
    const int lane = d & 31;
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float kn = valid_d ? (k_raw * s_w[0] * __bfloat162float(__ldg(k_norm + d))) : 0.0f;
    float k_final = kn;
    if (use_rope) {
        const int half = head_dim >> 1;
        if (valid_d) s_k[d] = kn;
        if (d < half) {
            const float freq = powf(theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
            float s, c;
            sincosf(static_cast<float>(pos) * freq, &s, &c);
            s_sc[d] = make_float2(s, c);
        }
        __syncthreads();
        if (valid_d) {
            const int i = (d < half) ? d : (d - half);
            const float2 sc = s_sc[i];
            if (d < half) {
                k_final = fmaf(kn, sc.y, -s_k[d + half] * sc.x);
            } else {
                k_final = fmaf(kn, sc.y,  s_k[i] * sc.x);
            }
        }
    }

    // Per-(token, kv_head) exact FP32 amax reduction for K and V
    float k_am = valid_d ? fabsf(k_final) : 0.0f;
    float v_am = valid_d ? fabsf(v_f) : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        k_am = fmaxf(k_am, __shfl_down_sync(0xffffffffu, k_am, off));
        v_am = fmaxf(v_am, __shfl_down_sync(0xffffffffu, v_am, off));
    }
    if (lane == 0) {
        s_ka[wid] = k_am;
        s_va[wid] = v_am;
    }
    __syncthreads();
    if (wid == 0) {
        float ka = (lane < 4) ? s_ka[lane] : 0.0f;
        float va = (lane < 4) ? s_va[lane] : 0.0f;
        ka = fmaxf(ka, __shfl_down_sync(0xffffffffu, ka, 2));
        ka = fmaxf(ka, __shfl_down_sync(0xffffffffu, ka, 1));
        va = fmaxf(va, __shfl_down_sync(0xffffffffu, va, 2));
        va = fmaxf(va, __shfl_down_sync(0xffffffffu, va, 1));
        if (lane == 0) {
            const float k_sc = (ka > 1e-12f) ? (ka * (1.0f / 448.0f)) : 1.0f;
            const float v_sc = (va > 1e-12f) ? (va * (1.0f / 448.0f)) : 1.0f;
            s_ka[0] = (ka > 1e-12f) ? (448.0f / ka) : 0.0f;
            s_va[0] = (va > 1e-12f) ? (448.0f / va) : 0.0f;
            kv_scale_cache[static_cast<size_t>(slot) * n_kv_heads + h] = make_float2(k_sc, v_sc);
        }
    }
    __syncthreads();

    if (valid_d) {
        const float k_inv = s_ka[0];
        const float v_inv = s_va[0];
        const uint8_t k_q = static_cast<uint8_t>(__nv_cvt_float_to_fp8(k_final * k_inv, __NV_SATFINITE, __NV_E4M3));
        const uint8_t v_q = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v_f * v_inv, __NV_SATFINITE, __NV_E4M3));
        k_cache_fp8[static_cast<size_t>(slot) * kv_dim + h * head_dim + d] = k_q;
        v_cache_fp8[static_cast<size_t>(slot) * kv_dim + h * head_dim + d] = v_q;
    }
}

// ---------------------------------------------------------------------------
// 5. Noise QKV: per-head RMSNorm + optional Qwen3 half-split RoPE -> q_out, k_out, v_out
//    qkv_in: [B, q_dim + 2*kv_dim] (3072 + 1024 + 1024 = 5120)
//    Grid: dim3(n_q_heads + n_kv_heads, B), Block: 128
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6) dflash_noise_qkv_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start_imm, const int32_t* __restrict__ d_pos_start,
    int use_rope, float eps, float theta,
    int pos_delta = 0) {

    const int blk_h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    // Block-uniform early exit only; d >= head_dim must still join every barrier/shuffle.
    if (b >= B) return;

    const int q_dim = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int stride = q_dim + 2 * kv_dim;
    const int pos = (d_pos_start ? *d_pos_start : pos_start_imm) + pos_delta + b;

    const __nv_bfloat16* row = qkv_in + static_cast<size_t>(b) * stride;
    const bool is_q = (blk_h < n_q_heads);
    const int h = is_q ? blk_h : (blk_h - n_q_heads);
    const bool valid_d = (d < head_dim);

    const float raw = valid_d
        ? __bfloat162float(is_q ? row[h * head_dim + d] : row[q_dim + h * head_dim + d])
        : 0.0f;
    const __nv_bfloat16* norm_w = is_q ? q_norm : k_norm;

    float ss = raw * raw;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float s_w[4];
    __shared__ float s_x[128];
    __shared__ float2 s_sc[64];
    const int wid = d >> 5;
    const int lane = d & 31;
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float xn = valid_d ? (raw * s_w[0] * __bfloat162float(__ldg(norm_w + d))) : 0.0f;
    float x_final = xn;
    if (use_rope) {
        const int half = head_dim >> 1;
        if (valid_d) s_x[d] = xn;
        if (d < half) {
            const float freq = powf(theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
            float s, c;
            // Exact IEEE range reduction (safe up to pos = 1,048,576+)
            sincosf(static_cast<float>(pos) * freq, &s, &c);
            s_sc[d] = make_float2(s, c);
        }
        __syncthreads();
        if (valid_d) {
            const int i = (d < half) ? d : (d - half);
            const float2 sc = s_sc[i];
            if (d < half) {
                x_final = fmaf(xn, sc.y, -s_x[d + half] * sc.x);
            } else {
                x_final = fmaf(xn, sc.y,  s_x[i] * sc.x);
            }
        }
    }

    if (valid_d) {
        if (is_q) {
            q_out[static_cast<size_t>(b) * q_dim + h * head_dim + d] = __float2bfloat16(x_final);
        } else {
            k_out[static_cast<size_t>(b) * kv_dim + h * head_dim + d] = __float2bfloat16(x_final);
            v_out[static_cast<size_t>(b) * kv_dim + h * head_dim + d] = row[q_dim + kv_dim + h * head_dim + d];
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Non-Causal GQA Attention over [cached ctx_len] + [in-flight B noise tokens]
//    4 warps (128 threads) per (q_head, b) with 4-way split-KV + exact online-softmax merge!
//    V10.7 upgrades: branchless ctx/noise split loops, power-of-2 ring bitmask (0 int div!),
//    2-step software prefetch of K/V uint2 loads, hoisted cache_cap clamp!
//    Grid: dim3(n_q_heads, B), Block: 128
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4) dflash_gqa_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    __nv_bfloat16* __restrict__ out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int ctx_len_imm, const int32_t* __restrict__ d_ctx_len,
    int ring_size, int window,
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0,
    int ctx_start_imm = 0, const int32_t* __restrict__ d_ctx_start = nullptr) {

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= n_q_heads || b >= B) return;

    const int kvh = h / (n_q_heads / n_kv_heads);
    const int q_dim = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    int ctx_len = (d_ctx_len ? *d_ctx_len : ctx_len_imm) + ctx_delta;
    if (ctx_len < 0) ctx_len = 0;
    // Guard linear full-attention layer (ring_size == 0) against exceeding allocated cache_cap
    if (ring_size <= 0 && cache_cap > 0 && ctx_len > cache_cap) {
        ctx_len = cache_cap;
    }
    const float scale = rsqrtf(static_cast<float>(head_dim));

    // Exact sliding window visibility: query_pos = ctx_len + b; visible if (query_pos - key_pos < window)
    int kv_start = (d_ctx_start != nullptr) ? *d_ctx_start : ctx_start_imm;
    if (kv_start < 0) kv_start = 0;
    if (window > 0) {
        const int min_pos = (ctx_len + b) - window + 1;
        if (min_pos > kv_start) kv_start = min_pos;
    }
    // Never read stale overwritten slots from a ring buffer even if window == 0 or window > ring_size
    if (ring_size > 0) {
        const int ring_min = ctx_len - ring_size;
        if (ring_min > kv_start) kv_start = ring_min;
    }
    if (kv_start > ctx_len) kv_start = ctx_len;
    const int n_ctx = ctx_len - kv_start;
    const int n_noise = is_causal ? (b + 1) : B;

    const int wid = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int d0 = lane * 4;

    // Load Q[b, h, d0..d0+3] via coalesced 64-bit uint2 load
    const __nv_bfloat16* q_ptr = q + static_cast<size_t>(b) * q_dim + h * head_dim + d0;
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_ptr));
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
    const float q0 = q01.x * scale;
    const float q1 = q01.y * scale;
    const float q2 = q23.x * scale;
    const float q3 = q23.y * scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const size_t kvh_off = static_cast<size_t>(kvh) * head_dim + d0;
    const bool ring_pow2 = (ring_size > 0) && ((ring_size & (ring_size - 1)) == 0);
    const int  ring_mask = ring_size - 1;
    const bool ring_safe = (cache_cap <= 0 || ring_size <= cache_cap);

    auto attend_kv = [&](const uint2& kv, const uint2& vv) {
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));

        float dot = fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        const float new_max = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(dot - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        o0 = fmaf(o0, alpha, p * v01.x);
        o1 = fmaf(o1, alpha, p * v01.y);
        o2 = fmaf(o2, alpha, p * v23.x);
        o3 = fmaf(o3, alpha, p * v23.y);
        m_max = new_max;
    };

    // Loop 1: Branchless cached context KV with 2-step software prefetch & 0-div ring bitmask
    auto ctx_slot = [&](int idx) -> int {
        const int pos = kv_start + idx;
        if (ring_pow2) return pos & ring_mask;
        if (ring_size > 0) return pos % ring_size;
        return pos;
    };

    if (wid < n_ctx) {
        if (ring_safe) {
            int s_cur = ctx_slot(wid);
            size_t off_cur = static_cast<size_t>(s_cur) * kv_dim + kvh_off;
            uint2 kv_cur = __ldg(reinterpret_cast<const uint2*>(k_cache + off_cur));
            uint2 vv_cur = __ldg(reinterpret_cast<const uint2*>(v_cache + off_cur));
            for (int idx = wid; idx < n_ctx; idx += 4) {
                uint2 kv_nxt = make_uint2(0u, 0u), vv_nxt = make_uint2(0u, 0u);
                if (idx + 4 < n_ctx) {
                    const size_t off_nxt = static_cast<size_t>(ctx_slot(idx + 4)) * kv_dim + kvh_off;
                    kv_nxt = __ldg(reinterpret_cast<const uint2*>(k_cache + off_nxt));
                    vv_nxt = __ldg(reinterpret_cast<const uint2*>(v_cache + off_nxt));
                }
                attend_kv(kv_cur, vv_cur);
                kv_cur = kv_nxt;
                vv_cur = vv_nxt;
            }
        } else {
            for (int idx = wid; idx < n_ctx; idx += 4) {
                const int slot = ctx_slot(idx);
                if (slot < 0 || slot >= cache_cap) continue;
                const size_t cache_off = static_cast<size_t>(slot) * kv_dim + kvh_off;
                attend_kv(__ldg(reinterpret_cast<const uint2*>(k_cache + cache_off)),
                          __ldg(reinterpret_cast<const uint2*>(v_cache + cache_off)));
            }
        }
    }

    // Loop 2: Branchless in-flight noise KV tokens
    for (int j = wid; j < n_noise; j += 4) {
        const size_t noise_off = static_cast<size_t>(j) * kv_dim + kvh_off;
        attend_kv(__ldg(reinterpret_cast<const uint2*>(k_noise + noise_off)),
                  __ldg(reinterpret_cast<const uint2*>(v_noise + noise_off)));
    }

    // Merge 4 warps via shared memory
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0] = o0;
    s_o[wid][d0 + 1] = o1;
    s_o[wid][d0 + 2] = o2;
    s_o[wid][d0 + 3] = o3;
    __syncthreads();

    if (wid == 0) {
        const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - gm) : 0.0f;
        const float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - gm) : 0.0f;
        const float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - gm) : 0.0f;
        const float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - gm) : 0.0f;
        const float gl = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        const float inv_l = (gl > 0.0f) ? __frcp_rn(gl) : 0.0f;
        float r_out[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            r_out[k] = (s_o[0][d0 + k] * w0 + s_o[1][d0 + k] * w1 +
                        s_o[2][d0 + k] * w2 + s_o[3][d0 + k] * w3) * inv_l;
        }
        uint2 ov;
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(r_out[0], r_out[1]);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(r_out[2], r_out[3]);
        ov.x = *reinterpret_cast<const uint32_t*>(&b01);
        ov.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(out + static_cast<size_t>(b) * q_dim + h * head_dim + d0) = ov;
    }
}

// ---------------------------------------------------------------------------
// 6b. V10.7 / V12 3-Q-Head-Grouped 8-Warp GQA Attention
//     Supports ANY GQA ratio divisible by 3 (e.g. DFlash2 24Q/8KV ratio=3 AND
//     DFlash3-3L-Compact 24Q/4KV ratio=6!), head_dim=128, B <= 24, window=2048.
//     Grid: dim3(n_q_heads / 3, B), Block: 256 (8 warps/CTA).
//     Loads each K/V token ONCE and updates 3 Q-heads simultaneously in registers
//     (3x less KV cache bandwidth + 2x more KV split parallelism + 3-warp parallel epilogue!).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 3) dflash_gqa_attn_grouped3_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    __nv_bfloat16* __restrict__ out,
    int B, int n_q_heads, int n_kv_heads,
    int ctx_len_imm, const int32_t* __restrict__ d_ctx_len,
    int ring_size, int window,
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0,
    int ctx_start_imm = 0, const int32_t* __restrict__ d_ctx_start = nullptr) {

    const int qg  = static_cast<int>(blockIdx.x);
    const int b   = static_cast<int>(blockIdx.y);
    const int n_qg = n_q_heads / 3;
    if (qg >= n_qg || b >= B) return;

    constexpr int kHeadDim = 128;
    const int h_base    = qg * 3;
    const int ratio     = n_q_heads / n_kv_heads;
    const int kvh       = h_base / ratio;
    const int q_dim     = n_q_heads * kHeadDim;
    const int kv_dim    = n_kv_heads * kHeadDim;

    int ctx_len = (d_ctx_len ? *d_ctx_len : ctx_len_imm) + ctx_delta;
    if (ctx_len < 0) ctx_len = 0;
    if (ring_size <= 0 && cache_cap > 0 && ctx_len > cache_cap) ctx_len = cache_cap;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    int kv_start = (d_ctx_start != nullptr) ? *d_ctx_start : ctx_start_imm;
    if (kv_start < 0) kv_start = 0;
    if (window > 0) {
        const int min_pos = (ctx_len + b) - window + 1;
        if (min_pos > kv_start) kv_start = min_pos;
    }
    if (ring_size > 0) {
        const int ring_min = ctx_len - ring_size;
        if (ring_min > kv_start) kv_start = ring_min;
    }
    if (kv_start > ctx_len) kv_start = ctx_len;
    const int n_ctx   = ctx_len - kv_start;
    const int n_noise = is_causal ? (b + 1) : B;

    const int wid  = static_cast<int>(threadIdx.x) >> 5;  // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;  // 0..31
    const int d0   = lane << 2;

    float q0[3], q1[3], q2[3], q3[3];
    float m_max[3] = {-1e30f, -1e30f, -1e30f};
    float l_sum[3] = {0.0f, 0.0f, 0.0f};
    float o0[3] = {0.0f, 0.0f, 0.0f};
    float o1[3] = {0.0f, 0.0f, 0.0f};
    float o2[3] = {0.0f, 0.0f, 0.0f};
    float o3[3] = {0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const __nv_bfloat16* q_ptr = q + static_cast<size_t>(b) * q_dim + (h_base + g) * kHeadDim + d0;
        const uint2 qv   = __ldg(reinterpret_cast<const uint2*>(q_ptr));
        const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
        const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
        q0[g] = q01.x * scale;
        q1[g] = q01.y * scale;
        q2[g] = q23.x * scale;
        q3[g] = q23.y * scale;
    }

    const size_t kvh_off = static_cast<size_t>(kvh) * kHeadDim + d0;
    const bool ring_pow2 = (ring_size > 0) && ((ring_size & (ring_size - 1)) == 0);
    const int  ring_mask = ring_size - 1;
    const bool ring_safe = (cache_cap <= 0 || ring_size <= cache_cap);

    auto attend_kv3 = [&](const uint2& kv, const uint2& vv) {
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));

        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot = fmaf(q0[g], k01.x, fmaf(q1[g], k01.y, fmaf(q2[g], k23.x, q3[g] * k23.y)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            const float new_max = fmaxf(m_max[g], dot);
            const float alpha   = __expf(m_max[g] - new_max);
            const float p       = __expf(dot - new_max);
            l_sum[g] = fmaf(l_sum[g], alpha, p);
            o0[g]    = fmaf(o0[g], alpha, p * v01.x);
            o1[g]    = fmaf(o1[g], alpha, p * v01.y);
            o2[g]    = fmaf(o2[g], alpha, p * v23.x);
            o3[g]    = fmaf(o3[g], alpha, p * v23.y);
            m_max[g] = new_max;
        }
    };

    auto ctx_slot = [&](int idx) -> int {
        const int pos = kv_start + idx;
        if (ring_pow2) return pos & ring_mask;
        if (ring_size > 0) return pos % ring_size;
        return pos;
    };

    if (wid < n_ctx) {
        if (ring_safe) {
            size_t off_cur = static_cast<size_t>(ctx_slot(wid)) * kv_dim + kvh_off;
            uint2 kv_cur = __ldg(reinterpret_cast<const uint2*>(k_cache + off_cur));
            uint2 vv_cur = __ldg(reinterpret_cast<const uint2*>(v_cache + off_cur));
            for (int idx = wid; idx < n_ctx; idx += 8) {
                uint2 kv_nxt = make_uint2(0u, 0u), vv_nxt = make_uint2(0u, 0u);
                if (idx + 8 < n_ctx) {
                    const size_t off_nxt = static_cast<size_t>(ctx_slot(idx + 8)) * kv_dim + kvh_off;
                    kv_nxt = __ldg(reinterpret_cast<const uint2*>(k_cache + off_nxt));
                    vv_nxt = __ldg(reinterpret_cast<const uint2*>(v_cache + off_nxt));
                }
                attend_kv3(kv_cur, vv_cur);
                kv_cur = kv_nxt;
                vv_cur = vv_nxt;
            }
        } else {
            for (int idx = wid; idx < n_ctx; idx += 8) {
                const int slot = ctx_slot(idx);
                if (slot < 0 || slot >= cache_cap) continue;
                const size_t cache_off = static_cast<size_t>(slot) * kv_dim + kvh_off;
                attend_kv3(__ldg(reinterpret_cast<const uint2*>(k_cache + cache_off)),
                           __ldg(reinterpret_cast<const uint2*>(v_cache + cache_off)));
            }
        }
    }

    for (int j = wid; j < n_noise; j += 8) {
        const size_t noise_off = static_cast<size_t>(j) * kv_dim + kvh_off;
        attend_kv3(__ldg(reinterpret_cast<const uint2*>(k_noise + noise_off)),
                   __ldg(reinterpret_cast<const uint2*>(v_noise + noise_off)));
    }

    __shared__ float s_m[3][8];
    __shared__ float s_l[3][8];
    __shared__ float s_o[3][8][128];

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        if (lane == 0) {
            s_m[g][wid] = m_max[g];
            s_l[g][wid] = l_sum[g];
        }
        s_o[g][wid][d0 + 0] = o0[g];
        s_o[g][wid][d0 + 1] = o1[g];
        s_o[g][wid][d0 + 2] = o2[g];
        s_o[g][wid][d0 + 3] = o3[g];
    }
    __syncthreads();

    // 3 warps merge all 3 Q-heads in parallel!
    if (wid < 3) {
        const int g = wid;
        float gm = s_m[g][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_m[g][w]);

        float ww[8];
        float gl = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float sl = s_l[g][w];
            ww[w] = (sl > 0.0f) ? __expf(s_m[g][w] - gm) : 0.0f;
            gl = fmaf(sl, ww[w], gl);
        }
        const float inv_l = (gl > 0.0f) ? __frcp_rn(gl) : 0.0f;

        float r_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float w_s = ww[w];
            r_out[0] = fmaf(s_o[g][w][d0 + 0], w_s, r_out[0]);
            r_out[1] = fmaf(s_o[g][w][d0 + 1], w_s, r_out[1]);
            r_out[2] = fmaf(s_o[g][w][d0 + 2], w_s, r_out[2]);
            r_out[3] = fmaf(s_o[g][w][d0 + 3], w_s, r_out[3]);
        }
        uint2 ov;
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(r_out[0] * inv_l, r_out[1] * inv_l);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(r_out[2] * inv_l, r_out[3] * inv_l);
        ov.x = *reinterpret_cast<const uint32_t*>(&b01);
        ov.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(out + static_cast<size_t>(b) * q_dim + (h_base + g) * kHeadDim + d0) = ov;
    }
}

__device__ __forceinline__ void dflash_fp8x4_to_f32x4(
    uint32_t q4, float& f0, float& f1, float& f2, float& f3) {
    const __half2_raw h01 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(q4 & 0xFFFFu), __NV_E4M3);
    const __half2_raw h23 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(q4 >> 16), __NV_E4M3);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

// ---------------------------------------------------------------------------
// 6d. V11 Surgeon H: Shared-KV B<=16 BF16 & FP8 Split-K GQA Attention (head_dim=128)
//     - 16 warps (512 threads) per CTA: warp b (0..B-1) owns noise token b across Q_GRP Q-heads!
//     - Loads each cached/noise K/V tile ONCE into 8.2 KiB SMEM and shares across ALL B<=16
//       tokens AND Q_GRP Q-heads (64x less KV BW on q=16,kv=2; 16x less on q=24,kv=8!).
//     - Splits context KV across num_splits CTAs (fixed grid -> 100% CUDA-Graph safe, 48 CTAs on GB10!).
//     - Exact per-token sliding window (kv_start(b)) & causal/non-causal noise mask!
//     - Env toggle: SPARK_V11_DFLASH_SHARED_KV=1 (default 0; 1 enables shared-KV kernel).
// ---------------------------------------------------------------------------
inline bool dflash_shared_kv_enabled() {
    static const bool en = env_bool("SPARK_V11_DFLASH_SHARED_KV", false);
    return en;
}

static constexpr int kDFlashSkvMaxSlots        = 8192; // 8192 * 128 * 4B = 4.0 MiB L2-resident
static constexpr int kDFlashSkvDirectThresh    = 128;
static constexpr int kDFlashSkvMinKeysPerSplit = 64;

static __device__ float g_dflash_skv_o[kDFlashSkvMaxSlots * 128];
static __device__ float g_dflash_skv_m[kDFlashSkvMaxSlots];
static __device__ float g_dflash_skv_l[kDFlashSkvMaxSlots];

template <int Q_GRP, bool IS_FP8>
__global__ void __launch_bounds__(512, 2) dflash_gqa_attn_shared_kv_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache_bf16,
    const __nv_bfloat16* __restrict__ v_cache_bf16,
    const uint8_t*       __restrict__ k_cache_fp8,
    const uint8_t*       __restrict__ v_cache_fp8,
    const float2*        __restrict__ kv_scale_cache,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    __nv_bfloat16*       __restrict__ out,
    int B, int n_q_heads, int n_kv_heads,
    int ctx_len_imm, const int32_t* __restrict__ d_ctx_len,
    int ring_size, int window,
    int ctx_delta, int cache_cap, int is_causal,
    int num_splits,
    int ctx_start_imm = 0, const int32_t* __restrict__ d_ctx_start = nullptr) {

    constexpr int kHeadDim = 128;
    const int ratio           = n_q_heads / n_kv_heads;
    const int q_groups_per_kv = ratio / Q_GRP;
    const int qg_global       = static_cast<int>(blockIdx.x);
    const int split_id        = static_cast<int>(blockIdx.y);
    const int kvh             = qg_global / q_groups_per_kv;
    const int sub_g           = qg_global - kvh * q_groups_per_kv;
    const int h_base          = kvh * ratio + sub_g * Q_GRP;
    if (kvh >= n_kv_heads || split_id >= num_splits) return;

    int ctx_len = (d_ctx_len ? *d_ctx_len : ctx_len_imm) + ctx_delta;
    if (ctx_len < 0) ctx_len = 0;
    if (ring_size <= 0 && cache_cap > 0 && ctx_len > cache_cap) ctx_len = cache_cap;

    // Earliest cached KV position needed by ANY token b in 0..B-1 is b = 0
    int cta_kv_start = (d_ctx_start != nullptr) ? *d_ctx_start : ctx_start_imm;
    if (cta_kv_start < 0) cta_kv_start = 0;
    if (window > 0) {
        const int min_pos0 = ctx_len - window + 1;
        if (min_pos0 > cta_kv_start) cta_kv_start = min_pos0;
    }
    if (ring_size > 0) {
        const int ring_min = ctx_len - ring_size;
        if (ring_min > cta_kv_start) cta_kv_start = ring_min;
    }
    if (cta_kv_start > ctx_len) cta_kv_start = ctx_len;
    const int total_ctx = ctx_len - cta_kv_start;

    const bool direct_mode = (num_splits <= 1 || total_ctx <= kDFlashSkvDirectThresh);
    int k_beg = 0;
    int k_end = total_ctx;
    if (direct_mode) {
        if (split_id > 0) return;
    } else {
        const int active_splits = min(
            num_splits,
            max(1, (total_ctx + kDFlashSkvMinKeysPerSplit - 1) / kDFlashSkvMinKeysPerSplit));
        if (split_id >= active_splits) return;
        const int chunk = (total_ctx + active_splits - 1) / active_splits;
        k_beg = split_id * chunk;
        k_end = min(k_beg + chunk, total_ctx);
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int b    = tid >> 5;   // 0..15 (1 warp per noise token b)
    const int lane = tid & 31;   // 0..31 (4 dims per lane -> 128 dims)
    const int d0   = lane << 2;

    const int q_dim  = n_q_heads * kHeadDim;
    const int kv_dim = n_kv_heads * kHeadDim;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    // Exact per-token window start & noise length (warp-uniform!)
    int my_kv_start = cta_kv_start;
    if (window > 0) {
        const int min_pos_b = (ctx_len + b) - window + 1;
        if (min_pos_b > my_kv_start) my_kv_start = min_pos_b;
    }
    if (my_kv_start > ctx_len) my_kv_start = ctx_len;
    const int my_n_noise = is_causal ? (b + 1) : B;

    float q0[Q_GRP], q1[Q_GRP], q2[Q_GRP], q3[Q_GRP];
    float m_max[Q_GRP], l_sum[Q_GRP];
    float o0[Q_GRP], o1[Q_GRP], o2[Q_GRP], o3[Q_GRP];
    #pragma unroll
    for (int g = 0; g < Q_GRP; ++g) {
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
        o0[g] = 0.0f; o1[g] = 0.0f; o2[g] = 0.0f; o3[g] = 0.0f;
        if (b < B) {
            const __nv_bfloat16* qp = q + static_cast<size_t>(b) * q_dim + (h_base + g) * kHeadDim + d0;
            const uint2 qv   = __ldg(reinterpret_cast<const uint2*>(qp));
            const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
            const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
            q0[g] = q01.x * scale;
            q1[g] = q01.y * scale;
            q2[g] = q23.x * scale;
            q3[g] = q23.y * scale;
        } else {
            q0[g] = 0.0f; q1[g] = 0.0f; q2[g] = 0.0f; q3[g] = 0.0f;
        }
    }

    __shared__ alignas(16) uint4 s_k[16][16];
    __shared__ alignas(16) uint4 s_v[16][16];
    __shared__ float2            s_sc[IS_FP8 ? 16 : 1];
    __shared__ uint8_t           s_valid[16];

    if constexpr (!IS_FP8) {
        (void)k_cache_fp8;
        (void)v_cache_fp8;
        (void)kv_scale_cache;
        (void)s_sc;
    } else {
        (void)k_cache_bf16;
        (void)v_cache_bf16;
    }

    const bool ring_pow2 = (ring_size > 0) && ((ring_size & (ring_size - 1)) == 0);
    const int  ring_mask = ring_size - 1;
    const bool ring_safe = (cache_cap <= 0 || ring_size <= cache_cap);
    const size_t kvh_head_off = static_cast<size_t>(kvh) * kHeadDim;

    auto ctx_slot = [&](int pos) -> int {
        if (ring_pow2) return pos & ring_mask;
        if (ring_size > 0) return pos % ring_size;
        return pos;
    };

    auto attend_bf16_row = [&](int k) {
        const uint2 kv = reinterpret_cast<const uint2*>(s_k[k])[lane];
        const uint2 vv = reinterpret_cast<const uint2*>(s_v[k])[lane];
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
        #pragma unroll
        for (int g = 0; g < Q_GRP; ++g) {
            float dot = fmaf(q0[g], k01.x, fmaf(q1[g], k01.y, fmaf(q2[g], k23.x, q3[g] * k23.y)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            const float new_max = fmaxf(m_max[g], dot);
            const float alpha   = (l_sum[g] > 0.0f) ? __expf(m_max[g] - new_max) : 0.0f;
            const float p       = __expf(dot - new_max);
            l_sum[g] = fmaf(l_sum[g], alpha, p);
            o0[g]    = fmaf(o0[g], alpha, p * v01.x);
            o1[g]    = fmaf(o1[g], alpha, p * v01.y);
            o2[g]    = fmaf(o2[g], alpha, p * v23.x);
            o3[g]    = fmaf(o3[g], alpha, p * v23.y);
            m_max[g] = new_max;
        }
    };

    // Loop 1: Cooperative cached context KV tiles (TILE_K = 16)
    for (int base = k_beg; base < k_end; base += 16) {
        const int tile_n    = min(16, k_end - base);
        const int tile_pos0 = cta_kv_start + base;

        if constexpr (!IS_FP8) {
            if (tid < 256) {
                const int lt = tid >> 4;
                const int lc = tid & 15;
                if (lt < tile_n) {
                    const int slot = ctx_slot(tile_pos0 + lt);
                    const bool ok  = ring_safe || (slot >= 0 && slot < cache_cap);
                    if (lc == 0) s_valid[lt] = ok ? 1u : 0u;
                    if (ok) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            k_cache_bf16 + static_cast<size_t>(slot) * kv_dim + kvh_head_off);
                        s_k[lt][lc] = __ldg(src + lc);
                    }
                }
            } else {
                const int lt = (tid - 256) >> 4;
                const int lc = tid & 15;
                if (lt < tile_n) {
                    const int slot = ctx_slot(tile_pos0 + lt);
                    const bool ok  = ring_safe || (slot >= 0 && slot < cache_cap);
                    if (ok) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            v_cache_bf16 + static_cast<size_t>(slot) * kv_dim + kvh_head_off);
                        s_v[lt][lc] = __ldg(src + lc);
                    }
                }
            }
        } else {
            if (tid < 128) {
                const int lt = tid >> 3;
                const int lc = tid & 7;
                if (lt < tile_n) {
                    const int slot = ctx_slot(tile_pos0 + lt);
                    const bool ok  = ring_safe || (slot >= 0 && slot < cache_cap);
                    if (lc == 0) s_valid[lt] = ok ? 1u : 0u;
                    if (ok) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            k_cache_fp8 + static_cast<size_t>(slot) * kv_dim + kvh_head_off);
                        s_k[lt][lc] = __ldg(src + lc);
                    }
                }
            } else if (tid < 256) {
                const int lt = (tid - 128) >> 3;
                const int lc = tid & 7;
                if (lt < tile_n) {
                    const int slot = ctx_slot(tile_pos0 + lt);
                    const bool ok  = ring_safe || (slot >= 0 && slot < cache_cap);
                    if (ok) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            v_cache_fp8 + static_cast<size_t>(slot) * kv_dim + kvh_head_off);
                        s_v[lt][lc] = __ldg(src + lc);
                    }
                }
            } else if (tid < 272) {
                const int lt = tid - 256;
                if (lt < tile_n) {
                    const int slot = ctx_slot(tile_pos0 + lt);
                    const bool ok  = ring_safe || (slot >= 0 && slot < cache_cap);
                    s_sc[lt] = ok ? __ldg(kv_scale_cache + static_cast<size_t>(slot) * n_kv_heads + kvh)
                                  : make_float2(0.0f, 0.0f);
                }
            }
        }
        __syncthreads();

        if (b < B && (tile_pos0 + tile_n > my_kv_start)) {
            const int k_lo = (my_kv_start > tile_pos0) ? (my_kv_start - tile_pos0) : 0;
            for (int k = k_lo; k < tile_n; ++k) {
                if (ring_safe || s_valid[k]) {
                    if constexpr (!IS_FP8) {
                        attend_bf16_row(k);
                    } else {
                        const uint32_t kv = reinterpret_cast<const uint32_t*>(s_k[k])[lane];
                        const uint32_t vv = reinterpret_cast<const uint32_t*>(s_v[k])[lane];
                        const float2   sc = s_sc[k];
                        float k0, k1, k2, k3, v0, v1, v2, v3;
                        dflash_fp8x4_to_f32x4(kv, k0, k1, k2, k3);
                        dflash_fp8x4_to_f32x4(vv, v0, v1, v2, v3);
                        #pragma unroll
                        for (int g = 0; g < Q_GRP; ++g) {
                            float dot = fmaf(q0[g], k0, fmaf(q1[g], k1, fmaf(q2[g], k2, q3[g] * k3)));
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                dot += __shfl_xor_sync(0xffffffffu, dot, off);
                            }
                            dot *= sc.x;
                            const float new_max = fmaxf(m_max[g], dot);
                            const float alpha   = (l_sum[g] > 0.0f) ? __expf(m_max[g] - new_max) : 0.0f;
                            const float p       = __expf(dot - new_max);
                            const float pv      = p * sc.y;
                            l_sum[g] = fmaf(l_sum[g], alpha, p);
                            o0[g]    = fmaf(o0[g], alpha, pv * v0);
                            o1[g]    = fmaf(o1[g], alpha, pv * v1);
                            o2[g]    = fmaf(o2[g], alpha, pv * v2);
                            o3[g]    = fmaf(o3[g], alpha, pv * v3);
                            m_max[g] = new_max;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Loop 2: In-flight noise KV (B <= 16 -> single 16-row SMEM tile, owned by split_id == 0!)
    if (split_id == 0) {
        if (tid < 256) {
            const int lt = tid >> 4;
            const int lc = tid & 15;
            if (lt < B) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    k_noise + static_cast<size_t>(lt) * kv_dim + kvh_head_off);
                s_k[lt][lc] = __ldg(src + lc);
            }
        } else {
            const int lt = (tid - 256) >> 4;
            const int lc = tid & 15;
            if (lt < B) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    v_noise + static_cast<size_t>(lt) * kv_dim + kvh_head_off);
                s_v[lt][lc] = __ldg(src + lc);
            }
        }
        __syncthreads();

        if (b < B) {
            for (int j = 0; j < my_n_noise; ++j) {
                attend_bf16_row(j);
            }
        }
    }

    // Epilogue: direct write (short ctx / 1 split) OR Split-K partial store to L2 BSS workspace
    if (b < B) {
        if (direct_mode) {
            #pragma unroll
            for (int g = 0; g < Q_GRP; ++g) {
                const float inv_l = (l_sum[g] > 0.0f) ? __frcp_rn(l_sum[g]) : 0.0f;
                uint2 ov;
                const __nv_bfloat162 b01 = __floats2bfloat162_rn(o0[g] * inv_l, o1[g] * inv_l);
                const __nv_bfloat162 b23 = __floats2bfloat162_rn(o2[g] * inv_l, o3[g] * inv_l);
                ov.x = *reinterpret_cast<const uint32_t*>(&b01);
                ov.y = *reinterpret_cast<const uint32_t*>(&b23);
                *reinterpret_cast<uint2*>(out + static_cast<size_t>(b) * q_dim + (h_base + g) * kHeadDim + d0) = ov;
            }
        } else {
            #pragma unroll
            for (int g = 0; g < Q_GRP; ++g) {
                const int h = h_base + g;
                const size_t slot_idx = static_cast<size_t>((b * n_q_heads + h) * num_splits + split_id);
                reinterpret_cast<float4*>(g_dflash_skv_o + slot_idx * 128u)[lane] =
                    make_float4(o0[g], o1[g], o2[g], o3[g]);
                if (lane == 0) {
                    g_dflash_skv_m[slot_idx] = m_max[g];
                    g_dflash_skv_l[slot_idx] = l_sum[g];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(32, 16) dflash_gqa_attn_shared_kv_reduce_kernel(
    __nv_bfloat16* __restrict__ out,
    int B, int n_q_heads,
    int ctx_len_imm, const int32_t* __restrict__ d_ctx_len,
    int ring_size, int window,
    int ctx_delta, int cache_cap,
    int num_splits,
    int ctx_start_imm = 0, const int32_t* __restrict__ d_ctx_start = nullptr) {

    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (h >= n_q_heads || b >= B) return;

    int ctx_len = (d_ctx_len ? *d_ctx_len : ctx_len_imm) + ctx_delta;
    if (ctx_len < 0) ctx_len = 0;
    if (ring_size <= 0 && cache_cap > 0 && ctx_len > cache_cap) ctx_len = cache_cap;

    int cta_kv_start = (d_ctx_start != nullptr) ? *d_ctx_start : ctx_start_imm;
    if (cta_kv_start < 0) cta_kv_start = 0;
    if (window > 0) {
        const int min_pos0 = ctx_len - window + 1;
        if (min_pos0 > cta_kv_start) cta_kv_start = min_pos0;
    }
    if (ring_size > 0) {
        const int ring_min = ctx_len - ring_size;
        if (ring_min > cta_kv_start) cta_kv_start = ring_min;
    }
    if (cta_kv_start > ctx_len) cta_kv_start = ctx_len;
    const int total_ctx = ctx_len - cta_kv_start;
    if (num_splits <= 1 || total_ctx <= kDFlashSkvDirectThresh) return;

    const int active_splits = min(
        num_splits,
        max(1, (total_ctx + kDFlashSkvMinKeysPerSplit - 1) / kDFlashSkvMinKeysPerSplit));

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d0   = lane << 2;
    const size_t base = static_cast<size_t>((b * n_q_heads + h) * num_splits);

    float gm = -1e30f;
    for (int s = 0; s < active_splits; ++s) {
        const float sl = g_dflash_skv_l[base + s];
        if (sl > 0.0f) gm = fmaxf(gm, g_dflash_skv_m[base + s]);
    }

    float gl = 0.0f;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (int s = 0; s < active_splits; ++s) {
        const float sl = g_dflash_skv_l[base + s];
        if (sl > 0.0f) {
            const float w = __expf(g_dflash_skv_m[base + s] - gm);
            gl = fmaf(sl, w, gl);
            const float4 ov = reinterpret_cast<const float4*>(g_dflash_skv_o + (base + s) * 128u)[lane];
            r0 = fmaf(ov.x, w, r0);
            r1 = fmaf(ov.y, w, r1);
            r2 = fmaf(ov.z, w, r2);
            r3 = fmaf(ov.w, w, r3);
        }
    }
    const float inv_l = (gl > 0.0f) ? __frcp_rn(gl) : 0.0f;

    uint2 ov;
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(r0 * inv_l, r1 * inv_l);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(r2 * inv_l, r3 * inv_l);
    ov.x = *reinterpret_cast<const uint32_t*>(&b01);
    ov.y = *reinterpret_cast<const uint32_t*>(&b23);
    *reinterpret_cast<uint2*>(out + static_cast<size_t>(b) * (n_q_heads * 128) + h * 128 + d0) = ov;
}

template <bool IS_FP8>
inline bool launch_dflash_gqa_attn_shared_kv_impl(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache_bf16,
    const __nv_bfloat16* v_cache_bf16,
    const uint8_t*       k_cache_fp8,
    const uint8_t*       v_cache_fp8,
    const float2*        kv_scale_cache,
    const __nv_bfloat16* k_noise,
    const __nv_bfloat16* v_noise,
    __nv_bfloat16*       out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int ctx_len_imm, const int32_t* d_ctx_len,
    int ring_size, int window,
    int ctx_delta, int cache_cap, int is_causal,
    cudaStream_t stream,
    int ctx_start_imm = 0, const int32_t* d_ctx_start = nullptr) {

    if (B < 4 || B > 16 || head_dim != 128 || n_q_heads <= 0 || n_kv_heads <= 0 ||
        (n_q_heads % n_kv_heads) != 0) {
        return false;
    }
    const int ratio = n_q_heads / n_kv_heads;
    const int max_splits_ws = kDFlashSkvMaxSlots / (B * n_q_heads);
    if (max_splits_ws < 1) return false;

    auto run_qgrp = [&](auto qg_tag) -> bool {
        constexpr int QG = decltype(qg_tag)::value;
        const int total_q_groups = n_q_heads / QG;
        int num_splits = (48 + total_q_groups - 1) / total_q_groups;
        if (num_splits < 1) num_splits = 1;
        if (num_splits > max_splits_ws) num_splits = max_splits_ws;
        if (num_splits > 16) num_splits = 16;

        dflash_gqa_attn_shared_kv_kernel<QG, IS_FP8><<<dim3(total_q_groups, num_splits), 512, 0, stream>>>(
            q, k_cache_bf16, v_cache_bf16, k_cache_fp8, v_cache_fp8, kv_scale_cache,
            k_noise, v_noise, out,
            B, n_q_heads, n_kv_heads,
            ctx_len_imm, d_ctx_len, ring_size, window, ctx_delta, cache_cap, is_causal, num_splits,
            ctx_start_imm, d_ctx_start);

        if (num_splits > 1) {
            dflash_gqa_attn_shared_kv_reduce_kernel<<<dim3(n_q_heads, B), 32, 0, stream>>>(
                out, B, n_q_heads,
                ctx_len_imm, d_ctx_len, ring_size, window, ctx_delta, cache_cap, num_splits,
                ctx_start_imm, d_ctx_start);
        }
        return true;
    };

    if ((ratio & 3) == 0) return run_qgrp(std::integral_constant<int, 4>{});
    if ((ratio % 3) == 0) return run_qgrp(std::integral_constant<int, 3>{});
    if ((ratio & 1) == 0) return run_qgrp(std::integral_constant<int, 2>{});
    return run_qgrp(std::integral_constant<int, 1>{});
}

inline bool launch_dflash_gqa_attn_shared_kv_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const __nv_bfloat16* k_noise,
    const __nv_bfloat16* v_noise,
    __nv_bfloat16* out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int ctx_len_imm, const int32_t* d_ctx_len,
    int ring_size, int window,
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0,
    cudaStream_t stream = nullptr,
    int ctx_start_imm = 0, const int32_t* d_ctx_start = nullptr) {
    return launch_dflash_gqa_attn_shared_kv_impl<false>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, k_noise, v_noise, out,
        B, n_q_heads, n_kv_heads, head_dim,
        ctx_len_imm, d_ctx_len, ring_size, window, ctx_delta, cache_cap, is_causal, stream,
        ctx_start_imm, d_ctx_start);
}

inline bool launch_dflash_gqa_attn_shared_kv_fp8(
    const __nv_bfloat16* q,
    const uint8_t* k_cache_fp8,
    const uint8_t* v_cache_fp8,
    const float2* kv_scale_cache,
    const __nv_bfloat16* k_noise,
    const __nv_bfloat16* v_noise,
    __nv_bfloat16* out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int ctx_len_imm, const int32_t* d_ctx_len,
    int ring_size, int window,
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0,
    cudaStream_t stream = nullptr,
    int ctx_start_imm = 0, const int32_t* d_ctx_start = nullptr) {
    return launch_dflash_gqa_attn_shared_kv_impl<true>(
        q, nullptr, nullptr, k_cache_fp8, v_cache_fp8, kv_scale_cache, k_noise, v_noise, out,
        B, n_q_heads, n_kv_heads, head_dim,
        ctx_len_imm, d_ctx_len, ring_size, window, ctx_delta, cache_cap, is_causal, stream,
        ctx_start_imm, d_ctx_start);
}

inline void launch_dflash_gqa_attn_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const __nv_bfloat16* k_noise,
    const __nv_bfloat16* v_noise,
    __nv_bfloat16* out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int ctx_len_imm, const int32_t* d_ctx_len,
    int ring_size, int window,
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0,
    cudaStream_t stream = nullptr,
    int ctx_start_imm = 0, const int32_t* d_ctx_start = nullptr) {
    if (B <= 0 || n_q_heads <= 0 || n_kv_heads <= 0) return;
    if (dflash_shared_kv_enabled() &&
        launch_dflash_gqa_attn_shared_kv_bf16(
            q, k_cache, v_cache, k_noise, v_noise, out,
            B, n_q_heads, n_kv_heads, head_dim,
            ctx_len_imm, d_ctx_len, ring_size, window,
            ctx_delta, cache_cap, is_causal, stream,
            ctx_start_imm, d_ctx_start)) {
        return;
    }
    if (head_dim == 128 && (n_q_heads % n_kv_heads) == 0 && ((n_q_heads / n_kv_heads) % 3) == 0) {
        dflash_gqa_attn_grouped3_bf16_kernel<<<dim3(n_q_heads / 3, B), 256, 0, stream>>>(
            q, k_cache, v_cache, k_noise, v_noise, out,
            B, n_q_heads, n_kv_heads, ctx_len_imm, d_ctx_len,
            ring_size, window, ctx_delta, cache_cap, is_causal,
            ctx_start_imm, d_ctx_start);
    } else {
        dflash_gqa_attn_bf16_kernel<<<dim3(n_q_heads, B), 128, 0, stream>>>(
            q, k_cache, v_cache, k_noise, v_noise, out,
            B, n_q_heads, n_kv_heads, head_dim,
            ctx_len_imm, d_ctx_len, ring_size, window,
            ctx_delta, cache_cap, is_causal,
            ctx_start_imm, d_ctx_start);
    }
}

// ---------------------------------------------------------------------------
// 6c. Wave 1A FP8 E4M3 Cached-KV Non-Causal GQA Attention (2x less KV bandwidth!)
//     Uses exact per-(token, kv_head) FP32 scales (.x=k_scale, .y=v_scale);
//     in-flight noise KV remains exact BF16.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4) dflash_gqa_attn_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float2* __restrict__ kv_scale_cache,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    __nv_bfloat16* __restrict__ out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int ctx_len_imm, const int32_t* __restrict__ d_ctx_len,
    int ring_size, int window,
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0,
    int ctx_start_imm = 0, const int32_t* __restrict__ d_ctx_start = nullptr) {

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= n_q_heads || b >= B) return;

    const int kvh = h / (n_q_heads / n_kv_heads);
    const int q_dim = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    int ctx_len = (d_ctx_len ? *d_ctx_len : ctx_len_imm) + ctx_delta;
    if (ctx_len < 0) ctx_len = 0;
    if (ring_size <= 0 && cache_cap > 0 && ctx_len > cache_cap) ctx_len = cache_cap;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    int kv_start = (d_ctx_start != nullptr) ? *d_ctx_start : ctx_start_imm;
    if (kv_start < 0) kv_start = 0;
    if (window > 0) {
        const int min_pos = (ctx_len + b) - window + 1;
        if (min_pos > kv_start) kv_start = min_pos;
    }
    if (ring_size > 0) {
        const int ring_min = ctx_len - ring_size;
        if (ring_min > kv_start) kv_start = ring_min;
    }
    if (kv_start > ctx_len) kv_start = ctx_len;
    const int n_ctx = ctx_len - kv_start;
    const int n_noise = is_causal ? (b + 1) : B;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 4;

    const __nv_bfloat16* q_ptr = q + static_cast<size_t>(b) * q_dim + h * head_dim + d0;
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_ptr));
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
    const float q0 = q01.x * scale;
    const float q1 = q01.y * scale;
    const float q2 = q23.x * scale;
    const float q3 = q23.y * scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const size_t kvh_off = static_cast<size_t>(kvh) * head_dim + d0;
    const bool ring_pow2 = (ring_size > 0) && ((ring_size & (ring_size - 1)) == 0);
    const int  ring_mask = ring_size - 1;
    const bool ring_safe = (cache_cap <= 0 || ring_size <= cache_cap);

    auto attend_kv_fp8 = [&](uint32_t kv, uint32_t vv, float2 sc) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        dflash_fp8x4_to_f32x4(kv, k0, k1, k2, k3);
        dflash_fp8x4_to_f32x4(vv, v0, v1, v2, v3);
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= sc.x;
        const float new_max = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(dot - new_max);
        const float pv = p * sc.y;
        l_sum = fmaf(l_sum, alpha, p);
        o0 = fmaf(o0, alpha, pv * v0);
        o1 = fmaf(o1, alpha, pv * v1);
        o2 = fmaf(o2, alpha, pv * v2);
        o3 = fmaf(o3, alpha, pv * v3);
        m_max = new_max;
    };

    auto attend_kv_bf16 = [&](const uint2& kv, const uint2& vv) {
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
        float dot = fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float new_max = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(dot - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        o0 = fmaf(o0, alpha, p * v01.x);
        o1 = fmaf(o1, alpha, p * v01.y);
        o2 = fmaf(o2, alpha, p * v23.x);
        o3 = fmaf(o3, alpha, p * v23.y);
        m_max = new_max;
    };

    auto ctx_slot = [&](int idx) -> int {
        const int pos = kv_start + idx;
        if (ring_pow2) return pos & ring_mask;
        if (ring_size > 0) return pos % ring_size;
        return pos;
    };

    if (wid < n_ctx) {
        if (ring_safe) {
            int s_cur = ctx_slot(wid);
            size_t off_cur = static_cast<size_t>(s_cur) * kv_dim + kvh_off;
            uint32_t kv_cur = __ldg(reinterpret_cast<const uint32_t*>(k_cache_fp8 + off_cur));
            uint32_t vv_cur = __ldg(reinterpret_cast<const uint32_t*>(v_cache_fp8 + off_cur));
            float2   sc_cur = __ldg(kv_scale_cache + static_cast<size_t>(s_cur) * n_kv_heads + kvh);
            for (int idx = wid; idx < n_ctx; idx += 4) {
                uint32_t kv_nxt = 0u, vv_nxt = 0u;
                float2   sc_nxt = make_float2(1.0f, 1.0f);
                if (idx + 4 < n_ctx) {
                    const int s_nxt = ctx_slot(idx + 4);
                    const size_t off_nxt = static_cast<size_t>(s_nxt) * kv_dim + kvh_off;
                    kv_nxt = __ldg(reinterpret_cast<const uint32_t*>(k_cache_fp8 + off_nxt));
                    vv_nxt = __ldg(reinterpret_cast<const uint32_t*>(v_cache_fp8 + off_nxt));
                    sc_nxt = __ldg(kv_scale_cache + static_cast<size_t>(s_nxt) * n_kv_heads + kvh);
                }
                attend_kv_fp8(kv_cur, vv_cur, sc_cur);
                kv_cur = kv_nxt;
                vv_cur = vv_nxt;
                sc_cur = sc_nxt;
            }
        } else {
            for (int idx = wid; idx < n_ctx; idx += 4) {
                const int slot = ctx_slot(idx);
                if (slot < 0 || slot >= cache_cap) continue;
                const size_t cache_off = static_cast<size_t>(slot) * kv_dim + kvh_off;
                attend_kv_fp8(
                    __ldg(reinterpret_cast<const uint32_t*>(k_cache_fp8 + cache_off)),
                    __ldg(reinterpret_cast<const uint32_t*>(v_cache_fp8 + cache_off)),
                    __ldg(kv_scale_cache + static_cast<size_t>(slot) * n_kv_heads + kvh));
            }
        }
    }

    for (int j = wid; j < n_noise; j += 4) {
        const size_t noise_off = static_cast<size_t>(j) * kv_dim + kvh_off;
        attend_kv_bf16(__ldg(reinterpret_cast<const uint2*>(k_noise + noise_off)),
                       __ldg(reinterpret_cast<const uint2*>(v_noise + noise_off)));
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0] = o0;
    s_o[wid][d0 + 1] = o1;
    s_o[wid][d0 + 2] = o2;
    s_o[wid][d0 + 3] = o3;
    __syncthreads();

    if (wid == 0) {
        const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - gm) : 0.0f;
        const float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - gm) : 0.0f;
        const float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - gm) : 0.0f;
        const float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - gm) : 0.0f;
        const float gl = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        const float inv_l = (gl > 0.0f) ? __frcp_rn(gl) : 0.0f;
        float r_out[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            r_out[k] = (s_o[0][d0 + k] * w0 + s_o[1][d0 + k] * w1 +
                        s_o[2][d0 + k] * w2 + s_o[3][d0 + k] * w3) * inv_l;
        }
        uint2 ov;
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(r_out[0], r_out[1]);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(r_out[2], r_out[3]);
        ov.x = *reinterpret_cast<const uint32_t*>(&b01);
        ov.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(out + static_cast<size_t>(b) * q_dim + h * head_dim + d0) = ov;
    }
}

__global__ void __launch_bounds__(256, 3) dflash_gqa_attn_grouped3_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float2* __restrict__ kv_scale_cache,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    __nv_bfloat16* __restrict__ out,
    int B, int n_q_heads, int n_kv_heads,
    int ctx_len_imm, const int32_t* __restrict__ d_ctx_len,
    int ring_size, int window,
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0,
    int ctx_start_imm = 0, const int32_t* __restrict__ d_ctx_start = nullptr) {

    const int qg   = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int n_qg = n_q_heads / 3;
    if (qg >= n_qg || b >= B) return;

    constexpr int kHeadDim = 128;
    const int h_base    = qg * 3;
    const int ratio     = n_q_heads / n_kv_heads;
    const int kvh       = h_base / ratio;
    const int q_dim     = n_q_heads * kHeadDim;
    const int kv_dim    = n_kv_heads * kHeadDim;

    int ctx_len = (d_ctx_len ? *d_ctx_len : ctx_len_imm) + ctx_delta;
    if (ctx_len < 0) ctx_len = 0;
    if (ring_size <= 0 && cache_cap > 0 && ctx_len > cache_cap) ctx_len = cache_cap;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    int kv_start = (d_ctx_start != nullptr) ? *d_ctx_start : ctx_start_imm;
    if (kv_start < 0) kv_start = 0;
    if (window > 0) {
        const int min_pos = (ctx_len + b) - window + 1;
        if (min_pos > kv_start) kv_start = min_pos;
    }
    if (ring_size > 0) {
        const int ring_min = ctx_len - ring_size;
        if (ring_min > kv_start) kv_start = ring_min;
    }
    if (kv_start > ctx_len) kv_start = ctx_len;
    const int n_ctx   = ctx_len - kv_start;
    const int n_noise = is_causal ? (b + 1) : B;

    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d0   = lane << 2;

    float q0[3], q1[3], q2[3], q3[3];
    float m_max[3] = {-1e30f, -1e30f, -1e30f};
    float l_sum[3] = {0.0f, 0.0f, 0.0f};
    float o0[3] = {0.0f, 0.0f, 0.0f};
    float o1[3] = {0.0f, 0.0f, 0.0f};
    float o2[3] = {0.0f, 0.0f, 0.0f};
    float o3[3] = {0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const __nv_bfloat16* q_ptr = q + static_cast<size_t>(b) * q_dim + (h_base + g) * kHeadDim + d0;
        const uint2 qv   = __ldg(reinterpret_cast<const uint2*>(q_ptr));
        const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
        const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
        q0[g] = q01.x * scale;
        q1[g] = q01.y * scale;
        q2[g] = q23.x * scale;
        q3[g] = q23.y * scale;
    }

    const size_t kvh_off = static_cast<size_t>(kvh) * kHeadDim + d0;
    const bool ring_pow2 = (ring_size > 0) && ((ring_size & (ring_size - 1)) == 0);
    const int  ring_mask = ring_size - 1;
    const bool ring_safe = (cache_cap <= 0 || ring_size <= cache_cap);

    auto attend_kv3_fp8 = [&](uint32_t kv, uint32_t vv, float2 sc) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        dflash_fp8x4_to_f32x4(kv, k0, k1, k2, k3);
        dflash_fp8x4_to_f32x4(vv, v0, v1, v2, v3);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot = fmaf(q0[g], k0, fmaf(q1[g], k1, fmaf(q2[g], k2, q3[g] * k3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            dot *= sc.x;
            const float new_max = fmaxf(m_max[g], dot);
            const float alpha   = __expf(m_max[g] - new_max);
            const float p       = __expf(dot - new_max);
            const float pv      = p * sc.y;
            l_sum[g] = fmaf(l_sum[g], alpha, p);
            o0[g]    = fmaf(o0[g], alpha, pv * v0);
            o1[g]    = fmaf(o1[g], alpha, pv * v1);
            o2[g]    = fmaf(o2[g], alpha, pv * v2);
            o3[g]    = fmaf(o3[g], alpha, pv * v3);
            m_max[g] = new_max;
        }
    };

    auto attend_kv3_bf16 = [&](const uint2& kv, const uint2& vv) {
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot = fmaf(q0[g], k01.x, fmaf(q1[g], k01.y, fmaf(q2[g], k23.x, q3[g] * k23.y)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            const float new_max = fmaxf(m_max[g], dot);
            const float alpha   = __expf(m_max[g] - new_max);
            const float p       = __expf(dot - new_max);
            l_sum[g] = fmaf(l_sum[g], alpha, p);
            o0[g]    = fmaf(o0[g], alpha, p * v01.x);
            o1[g]    = fmaf(o1[g], alpha, p * v01.y);
            o2[g]    = fmaf(o2[g], alpha, p * v23.x);
            o3[g]    = fmaf(o3[g], alpha, p * v23.y);
            m_max[g] = new_max;
        }
    };

    auto ctx_slot = [&](int idx) -> int {
        const int pos = kv_start + idx;
        if (ring_pow2) return pos & ring_mask;
        if (ring_size > 0) return pos % ring_size;
        return pos;
    };

    if (wid < n_ctx) {
        if (ring_safe) {
            int s_cur = ctx_slot(wid);
            size_t off_cur = static_cast<size_t>(s_cur) * kv_dim + kvh_off;
            uint32_t kv_cur = __ldg(reinterpret_cast<const uint32_t*>(k_cache_fp8 + off_cur));
            uint32_t vv_cur = __ldg(reinterpret_cast<const uint32_t*>(v_cache_fp8 + off_cur));
            float2   sc_cur = __ldg(kv_scale_cache + static_cast<size_t>(s_cur) * n_kv_heads + kvh);
            for (int idx = wid; idx < n_ctx; idx += 8) {
                uint32_t kv_nxt = 0u, vv_nxt = 0u;
                float2   sc_nxt = make_float2(1.0f, 1.0f);
                if (idx + 8 < n_ctx) {
                    const int s_nxt = ctx_slot(idx + 8);
                    const size_t off_nxt = static_cast<size_t>(s_nxt) * kv_dim + kvh_off;
                    kv_nxt = __ldg(reinterpret_cast<const uint32_t*>(k_cache_fp8 + off_nxt));
                    vv_nxt = __ldg(reinterpret_cast<const uint32_t*>(v_cache_fp8 + off_nxt));
                    sc_nxt = __ldg(kv_scale_cache + static_cast<size_t>(s_nxt) * n_kv_heads + kvh);
                }
                attend_kv3_fp8(kv_cur, vv_cur, sc_cur);
                kv_cur = kv_nxt;
                vv_cur = vv_nxt;
                sc_cur = sc_nxt;
            }
        } else {
            for (int idx = wid; idx < n_ctx; idx += 8) {
                const int slot = ctx_slot(idx);
                if (slot < 0 || slot >= cache_cap) continue;
                const size_t cache_off = static_cast<size_t>(slot) * kv_dim + kvh_off;
                attend_kv3_fp8(
                    __ldg(reinterpret_cast<const uint32_t*>(k_cache_fp8 + cache_off)),
                    __ldg(reinterpret_cast<const uint32_t*>(v_cache_fp8 + cache_off)),
                    __ldg(kv_scale_cache + static_cast<size_t>(slot) * n_kv_heads + kvh));
            }
        }
    }

    for (int j = wid; j < n_noise; j += 8) {
        const size_t noise_off = static_cast<size_t>(j) * kv_dim + kvh_off;
        attend_kv3_bf16(__ldg(reinterpret_cast<const uint2*>(k_noise + noise_off)),
                        __ldg(reinterpret_cast<const uint2*>(v_noise + noise_off)));
    }

    __shared__ float s_m[3][8];
    __shared__ float s_l[3][8];
    __shared__ float s_o[3][8][128];

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        if (lane == 0) {
            s_m[g][wid] = m_max[g];
            s_l[g][wid] = l_sum[g];
        }
        s_o[g][wid][d0 + 0] = o0[g];
        s_o[g][wid][d0 + 1] = o1[g];
        s_o[g][wid][d0 + 2] = o2[g];
        s_o[g][wid][d0 + 3] = o3[g];
    }
    __syncthreads();

    if (wid < 3) {
        const int g = wid;
        float gm = s_m[g][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_m[g][w]);

        float ww[8];
        float gl = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float sl = s_l[g][w];
            ww[w] = (sl > 0.0f) ? __expf(s_m[g][w] - gm) : 0.0f;
            gl = fmaf(sl, ww[w], gl);
        }
        const float inv_l = (gl > 0.0f) ? __frcp_rn(gl) : 0.0f;

        float r_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float w_s = ww[w];
            r_out[0] = fmaf(s_o[g][w][d0 + 0], w_s, r_out[0]);
            r_out[1] = fmaf(s_o[g][w][d0 + 1], w_s, r_out[1]);
            r_out[2] = fmaf(s_o[g][w][d0 + 2], w_s, r_out[2]);
            r_out[3] = fmaf(s_o[g][w][d0 + 3], w_s, r_out[3]);
        }
        uint2 ov;
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(r_out[0] * inv_l, r_out[1] * inv_l);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(r_out[2] * inv_l, r_out[3] * inv_l);
        ov.x = *reinterpret_cast<const uint32_t*>(&b01);
        ov.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(out + static_cast<size_t>(b) * q_dim + (h_base + g) * kHeadDim + d0) = ov;
    }
}

inline void launch_dflash_gqa_attn_fp8(
    const __nv_bfloat16* q,
    const uint8_t* k_cache_fp8,
    const uint8_t* v_cache_fp8,
    const float2* kv_scale_cache,
    const __nv_bfloat16* k_noise,
    const __nv_bfloat16* v_noise,
    __nv_bfloat16* out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int ctx_len_imm, const int32_t* d_ctx_len,
    int ring_size, int window,
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0,
    cudaStream_t stream = nullptr,
    int ctx_start_imm = 0, const int32_t* d_ctx_start = nullptr) {
    if (B <= 0 || n_q_heads <= 0 || n_kv_heads <= 0) return;
    if (dflash_shared_kv_enabled() &&
        launch_dflash_gqa_attn_shared_kv_fp8(
            q, k_cache_fp8, v_cache_fp8, kv_scale_cache, k_noise, v_noise, out,
            B, n_q_heads, n_kv_heads, head_dim,
            ctx_len_imm, d_ctx_len, ring_size, window,
            ctx_delta, cache_cap, is_causal, stream,
            ctx_start_imm, d_ctx_start)) {
        return;
    }
    if (head_dim == 128 && (n_q_heads % n_kv_heads) == 0 && ((n_q_heads / n_kv_heads) % 3) == 0) {
        dflash_gqa_attn_grouped3_fp8_kernel<<<dim3(n_q_heads / 3, B), 256, 0, stream>>>(
            q, k_cache_fp8, v_cache_fp8, kv_scale_cache, k_noise, v_noise, out,
            B, n_q_heads, n_kv_heads, ctx_len_imm, d_ctx_len,
            ring_size, window, ctx_delta, cache_cap, is_causal,
            ctx_start_imm, d_ctx_start);
    } else {
        dflash_gqa_attn_fp8_kernel<<<dim3(n_q_heads, B), 128, 0, stream>>>(
            q, k_cache_fp8, v_cache_fp8, kv_scale_cache, k_noise, v_noise, out,
            B, n_q_heads, n_kv_heads, head_dim,
            ctx_len_imm, d_ctx_len, ring_size, window,
            ctx_delta, cache_cap, is_causal,
            ctx_start_imm, d_ctx_start);
    }
}

// ---------------------------------------------------------------------------
// 7. SiLU(gate) * up for fused wgu [B, 2 * I] -> mid [B, I]
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) dflash_silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ mid,
    int B, int I) {

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || i >= I) return;

    const float g = __bfloat162float(gu[static_cast<size_t>(b) * (2 * I) + i]);
    const float u = __bfloat162float(gu[static_cast<size_t>(b) * (2 * I) + I + i]);
    const float silu = g * __frcp_rn(1.0f + __expf(-g));
    mid[static_cast<size_t>(b) * I + i] = __float2bfloat16(silu * u);
}

__global__ void __launch_bounds__(256, 4) dflash_silu_mul_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ mid,
    int B, int I) {

    const int vec_i = I >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || idx >= vec_i) return;

    const __nv_bfloat16* gu_row = gu + static_cast<size_t>(b) * (2 * I);
    const uint4 gv = reinterpret_cast<const uint4*>(gu_row)[idx];
    const uint4 uv = reinterpret_cast<const uint4*>(gu_row + I)[idx];

    auto silu_mul_pair = [](uint32_t g32, uint32_t u32) -> uint32_t {
        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g32));
        const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u32));
        const float r0 = (gf.x * __frcp_rn(1.0f + __expf(-gf.x))) * uf.x;
        const float r1 = (gf.y * __frcp_rn(1.0f + __expf(-gf.y))) * uf.y;
        const __nv_bfloat162 out2 = __floats2bfloat162_rn(r0, r1);
        return *reinterpret_cast<const uint32_t*>(&out2);
    };

    uint4 ov;
    ov.x = silu_mul_pair(gv.x, uv.x);
    ov.y = silu_mul_pair(gv.y, uv.y);
    ov.z = silu_mul_pair(gv.z, uv.z);
    ov.w = silu_mul_pair(gv.w, uv.w);
    reinterpret_cast<uint4*>(mid + static_cast<size_t>(b) * I)[idx] = ov;
}

inline void launch_dflash_silu_mul_vec8_bf16(
    const __nv_bfloat16* gu,
    __nv_bfloat16* mid,
    int B, int I,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || I <= 0) return;
    if ((I & 7) == 0) {
        const int vec_i = I >> 3;
        dflash_silu_mul_vec8_bf16_kernel<<<dim3((vec_i + 255) / 256, B), 256, 0, stream>>>(gu, mid, B, I);
    } else {
        dflash_silu_mul_bf16_kernel<<<dim3((I + 255) / 256, B), 256, 0, stream>>>(gu, mid, B, I);
    }
}

// ---------------------------------------------------------------------------
// 8. Residual Add: dst[i] += src[i]
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) dflash_residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int total) {

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

// ---------------------------------------------------------------------------
// 9. Exact 2-Pass Top-32 Extraction from FP32 Logits [M, V] (with optional row_to_vocab remap)
//    Pass 1: dim3(32, M), Block 256 -> each block finds exact Top-32 in its chunk of V/32
//    Pass 2: dim3(1, M),  Block 256 -> merges 32*32 = 1024 candidates into exact global Top-32
// ---------------------------------------------------------------------------
__global__ void dflash_topk32_pass1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    int M, int V) {

    const int chunk = blockIdx.x;  // 0..31
    const int m = blockIdx.y;      // 0..M-1
    if (m >= M) return;

    const int chunk_sz = (V + 31) / 32;
    const int start = chunk * chunk_sz;
    const int end = (start + chunk_sz < V) ? (start + chunk_sz) : V;
    const float* row = logits + static_cast<size_t>(m) * V;

    // 100% exact block-local Top-32 via 32 parallel block-argmax sweeps
    // (each thread scans ~32 elements per sweep, skipping already-picked indices in smem mask!)
    __shared__ int32_t s_picked[32];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Preload this thread's slice into registers (max 34 elems since 262144/32/256 = 32!)
    float reg_v[36];
    int32_t reg_i[36];
    int n_loc = 0;
    for (int idx = start + threadIdx.x; idx < end; idx += blockDim.x) {
        reg_v[n_loc] = row[idx];
        reg_i[n_loc] = idx;
        ++n_loc;
    }

    for (int k = 0; k < 32; ++k) {
        float best_v = -1e30f;
        int32_t best_i = -1;
        for (int r = 0; r < n_loc; ++r) {
            if (reg_v[r] > best_v) {
                best_v = reg_v[r];
                best_i = reg_i[r];
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_wv[wid] = best_v; s_wi[wid] = best_i; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_wv[lane] : -1e30f;
            int32_t id = (lane < 8) ? s_wi[lane] : -1;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, off);
                int32_t oi = __shfl_down_sync(0xffffffffu, id, off);
                if (ov > v) { v = ov; id = oi; }
            }
            if (lane == 0) {
                s_picked[k] = id;
                part_vals[(static_cast<size_t>(m) * 32 + chunk) * 32 + k] = v;
                part_ids[(static_cast<size_t>(m) * 32 + chunk) * 32 + k] = id;
            }
        }
        __syncthreads();
        const int32_t win_id = s_picked[k];
        for (int r = 0; r < n_loc; ++r) {
            if (reg_i[r] == win_id) reg_v[r] = -1e30f;
        }
    }
}

__global__ void dflash_topk32_pass2_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    const int32_t* __restrict__ row_to_vocab,  // optional (null if full vocab)
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int M) {

    const int m = blockIdx.x;
    if (m >= M) return;

    const float* pv = part_vals + static_cast<size_t>(m) * 1024;
    const int32_t* pi = part_ids + static_cast<size_t>(m) * 1024;

    // 256 threads, 4 elements per thread = exact 1024 elements
    float reg_v[4];
    int32_t reg_i[4];
    for (int r = 0; r < 4; ++r) {
        int idx = threadIdx.x + r * 256;
        reg_v[r] = pv[idx];
        reg_i[r] = pi[idx];
    }

    __shared__ int32_t s_win;
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int k = 0; k < 32; ++k) {
        float best_v = -1e30f;
        int32_t best_i = -1;
        for (int r = 0; r < 4; ++r) {
            if (reg_v[r] > best_v) { best_v = reg_v[r]; best_i = reg_i[r]; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_wv[wid] = best_v; s_wi[wid] = best_i; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_wv[lane] : -1e30f;
            int32_t id = (lane < 8) ? s_wi[lane] : -1;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, off);
                int32_t oi = __shfl_down_sync(0xffffffffu, id, off);
                if (ov > v) { v = ov; id = oi; }
            }
            if (lane == 0) {
                s_win = id;
                out_vals[static_cast<size_t>(m) * 32 + k] = v;
                out_ids[static_cast<size_t>(m) * 32 + k] = (row_to_vocab && id >= 0) ? row_to_vocab[id] : id;
            }
        }
        __syncthreads();
        const int32_t win_id = s_win;
        for (int r = 0; r < 4; ++r) {
            if (reg_i[r] == win_id) reg_v[r] = -1e30f;
        }
    }
}

// ---------------------------------------------------------------------------
// 9b. Exact Top-K_cand -> Top-32 Extraction from FP8-Rescored Candidates (< 2 us!)
//     Takes exact FP8 rescored logits rescore_v[P, K_cand] and vocab IDs rescore_i[P, K_cand]
//     (K_cand <= 128, default 64; supports any K_cand >= 1 via streaming 32-elem warp merges)
//     and emits exact descending Top-32 (float descending, lower valid vocab ID tie-break)
//     directly in the [P, 32] layout expected by dflash_candidate_selector_kernel.
//     Grid: P blocks, Block: 64 threads (2 warps/CTA, 1 __syncthreads() total).
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool dflash_better_logit(
    float va, int32_t ia, float vb, int32_t ib) {
    if (va != vb) return va > vb;
    const uint32_t ua = (ia >= 0) ? static_cast<uint32_t>(ia) : 0xFFFFFFFFu;
    const uint32_t ub = (ib >= 0) ? static_cast<uint32_t>(ib) : 0xFFFFFFFFu;
    return ua < ub;
}

__device__ __forceinline__ void dflash_warp_bitonic_sort32_desc(
    float& v, int32_t& id, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool desc = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, stride);
            const bool is_low = ((lane & stride) == 0);
            const bool want_better = (is_low == desc);
            const bool take = want_better
                ? dflash_better_logit(ov, oi, v, id)
                : dflash_better_logit(v, id, ov, oi);
            if (take) {
                v = ov;
                id = oi;
            }
        }
    }
}

__device__ __forceinline__ void dflash_warp_bitonic_merge32_desc(
    float& v, int32_t& id, int lane) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, stride);
        const bool is_low = ((lane & stride) == 0);
        const bool take = is_low
            ? dflash_better_logit(ov, oi, v, id)
            : dflash_better_logit(v, id, ov, oi);
        if (take) {
            v = ov;
            id = oi;
        }
    }
}

__global__ void __launch_bounds__(64, 8) dflash_extract_top32_from_rescored_kernel(
    const float* __restrict__ rescore_v,    // [P, K_cand] exact FP8 rescored logits
    const int32_t* __restrict__ rescore_i,  // [P, K_cand] vocab IDs
    float* __restrict__ top_v,              // [P, 32] exact descending Top-32 logits
    int32_t* __restrict__ top_i,            // [P, 32] exact descending Top-32 vocab IDs
    int P,
    int K_cand = 64) {

    const int p = blockIdx.x;
    if (p >= P) return;

    const int wid = threadIdx.x >> 5;   // 0 or 1
    const int lane = threadIdx.x & 31;  // 0..31

    const float* rv = rescore_v + static_cast<size_t>(p) * K_cand;
    const int32_t* ri = rescore_i + static_cast<size_t>(p) * K_cand;

    // Initial 32-element sort per warp (warp 0: [0..31], warp 1: [32..63])
    const int idx0 = wid * 32 + lane;
    int32_t id = (idx0 < K_cand) ? ri[idx0] : -1;
    const float raw0 = (idx0 < K_cand) ? rv[idx0] : -INFINITY;
    float v = (id >= 0 && isfinite(raw0)) ? raw0 : -INFINITY;

    dflash_warp_bitonic_sort32_desc(v, id, lane);

    // Stream remaining chunks for K_cand > 64 (e.g. K_cand = 128 -> 1 extra iter, 0 syncthreads!)
    for (int base = 64 + wid * 32; base < K_cand; base += 64) {
        const int idx = base + lane;
        int32_t cid = (idx < K_cand) ? ri[idx] : -1;
        const float craw = (idx < K_cand) ? rv[idx] : -INFINITY;
        float cv = (cid >= 0 && isfinite(craw)) ? craw : -INFINITY;

        dflash_warp_bitonic_sort32_desc(cv, cid, lane);

        // Bitonic half-cleaner on [v (desc)] || [rev(cv) (asc)] keeps exact Top-32 in bitonic order
        const float rcv = __shfl_sync(0xFFFFFFFFu, cv, 31 - lane);
        const int32_t rci = __shfl_sync(0xFFFFFFFFu, cid, 31 - lane);
        if (dflash_better_logit(rcv, rci, v, id)) {
            v = rcv;
            id = rci;
        }
        dflash_warp_bitonic_merge32_desc(v, id, lane);
    }

    // Merge warp 1's sorted Top-32 into warp 0's sorted Top-32 (single __syncthreads()!)
    __shared__ float s_w1_v[32];
    __shared__ int32_t s_w1_i[32];
    if (wid == 1) {
        s_w1_v[lane] = v;
        s_w1_i[lane] = id;
    }
    __syncthreads();

    if (wid == 0) {
        const float r1v = s_w1_v[31 - lane];
        const int32_t r1i = s_w1_i[31 - lane];
        if (dflash_better_logit(r1v, r1i, v, id)) {
            v = r1v;
            id = r1i;
        }
        dflash_warp_bitonic_merge32_desc(v, id, lane);

        top_v[static_cast<size_t>(p) * 32 + lane] = v;
        top_i[static_cast<size_t>(p) * 32 + lane] = id;
    }
}

inline void launch_dflash_extract_top32_from_rescored(
    const float* rescore_v,
    const int32_t* rescore_i,
    float* top_v,
    int32_t* top_i,
    int P,
    int K_cand = 64,
    cudaStream_t stream = nullptr) {
    if (P <= 0 || K_cand <= 0) return;
    dflash_extract_top32_from_rescored_kernel<<<P, 64, 0, stream>>>(
        rescore_v, rescore_i, top_v, top_i, P, K_cand);
}

// ---------------------------------------------------------------------------
// 10. GPU CandidateSelector (rank=256 bilinear pair scorer, top_k=32, greedy & T>0!)
//     CUDA-Graph-safe for BOTH T=0 and T>0 via optional device pointers d_temp / d_seed
//     (or DFlashSampleParamsGpu, mirroring DraftSampleParamsGpu).
//     8 warps score 32 candidates in parallel (4 cands/warp, coalesced uint4 loads, ~3-4 us!).
//     unary           : [M, 32] FP32
//     cands           : [M, 32] INT32 (vocab IDs)
//     h_sel           : [M, 256] BF16 (hidden_projection(draft_hidden[1..B-1]))
//     pred_cb         : [V, 256] BF16 (predecessor_codebook)
//     succ_cb         : [V, 256] BF16 (successor_codebook)
//     out_toks        : [M] INT32 (optional; selected draft tokens for positions 1..B-1)
//     out_probs       : [M, 32] FP32 (optional; exact softmax(scores / temp) for lossless rejection sampling!)
//     d_temp          : [1] FP32 (optional; device temperature overrides `temperature` for CUDA Graphs)
//     d_seed          : [1] UINT64 (optional; device seed overrides `rng_seed` for CUDA Graphs)
//     verify_toks_out : [B=M+1] INT32 (optional; writes [0]=anchor_tok, [1..M]=selected drafts)
// ---------------------------------------------------------------------------
struct DFlashSampleParamsGpu {
    uint64_t seed        = 0ULL;
    float    temperature = 0.0f;
    uint32_t _pad        = 0u;
};
static_assert(sizeof(DFlashSampleParamsGpu) == 16, "DFlashSampleParamsGpu must be 16 bytes");

#ifndef CHONK_DFLASH_CONF_OUT_DEFINED
#define CHONK_DFLASH_CONF_OUT_DEFINED
struct DFlashConfOut {
    float   e_acc          = 0.0f; // Cumulative expected acceptance sum_{p=0}^{M-1} prod_{j<=p} q_j
    float   tail_surv      = 0.0f; // Survival probability at last drafted slot prod_{j=0}^{M-1} q_j
    float   mean_q         = 0.0f; // Mean calibrated per-slot acceptance probability
    float   e_acc_proj15   = 0.0f; // Geometric-tail projected expected acceptance up to M=15
    float   top1_probs[15] = {};   // Per-slot calibrated top-1 probabilities q_0..q_{M-1}, extrapolated M..14
    int32_t valid_len      = 0;    // Number of measured draft slots M (0..15)
};
static_assert(sizeof(DFlashConfOut) == 80, "DFlashConfOut must be 80 bytes");
#endif

// V11 Tree-DFlash2 per-slot top-1/top-2 confidence metadata exported from CandidateSelector
struct alignas(16) DFlashTreeSlotMeta {
    int32_t top1_id;     // primary chosen token at slot p
    int32_t top2_id;     // best runner-up candidate != top1_id (-1 if none)
    float   top1_prob;   // softmax probability of top1_id
    float   margin;      // s_scores[top1] - s_scores[top2] (+1e30f if no runner-up)
};
static_assert(sizeof(DFlashTreeSlotMeta) == 16, "DFlashTreeSlotMeta must be 16 bytes");

// V11 Tree-DFlash2 built-tree summary written by dflash_build_tree_v11_kernel
struct alignas(16) DFlashTreeBuildMeta {
    int32_t B_main;        // number of primary chain nodes (including root 0)
    int32_t n_forks;       // number of alt leaf forks appended at B_main .. B_main + n_forks - 1
    int32_t has_eagle_alt; // 1 if EAGLE-3 d0 alt leaf was added, else 0
    int32_t total_nodes;   // B = B_main + n_forks (<= 16)
};
static_assert(sizeof(DFlashTreeBuildMeta) == 16, "DFlashTreeBuildMeta must be 16 bytes");

__device__ __forceinline__ float dflash_xorshift_u01(uint64_t& state) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    uint64_t r = state * 2685821657736338717ULL;
    return static_cast<float>((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__global__ void __launch_bounds__(256, 2) dflash_candidate_selector_kernel(
    const float* __restrict__ unary,
    const int32_t* __restrict__ cands,
    const __nv_bfloat16* __restrict__ h_sel,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t anchor_tok_imm,
    const int32_t* __restrict__ d_anchor_tok,
    int32_t* __restrict__ out_toks,
    float* __restrict__ out_probs,
    int M, int rank, float temperature, uint64_t rng_seed,
    const float* __restrict__ d_temp = nullptr,
    const uint64_t* __restrict__ d_seed = nullptr,
    int32_t* __restrict__ verify_toks_out = nullptr,
    DFlashConfOut* __restrict__ out_conf = nullptr,
    DFlashTreeSlotMeta* __restrict__ out_slot_meta = nullptr) {

    const int r = threadIdx.x;  // 0..255
    const int wid = r >> 5;     // 0..7
    const int lane = r & 31;    // 0..31

    __shared__ int32_t s_pred;
    __shared__ alignas(16) float s_ph[512];
    __shared__ float s_w[8];
    __shared__ float s_scores[32];

    if (r == 0) {
        const int32_t anchor = d_anchor_tok ? *d_anchor_tok : anchor_tok_imm;
        s_pred = anchor;
        if (verify_toks_out != nullptr) verify_toks_out[0] = anchor;
    }
    __syncthreads();

    const float eff_temp = d_temp ? *d_temp : temperature;
    const uint64_t eff_seed = d_seed ? *d_seed : rng_seed;

    // SplitMix64 seed whitening so sequential seeds produce independent xorshift streams
    uint64_t rng = eff_seed + 0x9E3779B97F4A7C15ULL;
    rng = (rng ^ (rng >> 30)) * 0xBF58476D1CE4E5B9ULL;
    rng = (rng ^ (rng >> 27)) * 0x94D049BB133111EBULL;
    rng ^= (rng >> 31);
    if (rng == 0) rng = 0x123456789ABCDEFULL;

    // Wave 1A: Forward-looking calibrated confidence accumulators (r == 0 only, 0 extra syncs!)
    float conf_surv   = 1.0f;
    float conf_e_acc  = 0.0f;
    float conf_q_sum  = 0.0f;
    float conf_q_last = 0.0f;

    for (int p = 0; p < M; ++p) {
        const int32_t pred = s_pred;
        const int32_t* p_cands = cands + static_cast<size_t>(p) * 32;
        const float* p_unary = unary + static_cast<size_t>(p) * 32;

        if (rank <= 512) {
            const __nv_bfloat16* pred_row = (pred >= 0) ? (pred_cb + static_cast<size_t>(pred) * rank) : nullptr;
            const __nv_bfloat16* h_row = h_sel + static_cast<size_t>(p) * rank;
            for (int idx = r; idx < rank; idx += 256) {
                s_ph[idx] = pred_row
                    ? (__bfloat162float(__ldg(pred_row + idx)) * __bfloat162float(__ldg(h_row + idx)))
                    : 0.0f;
            }
            __syncthreads();

            // 8 warps score 32 candidates in parallel (4 candidates per warp, 0 cross-warp syncs per k)
            for (int k = wid; k < 32; k += 8) {
                const int32_t cid = p_cands[k];
                float sum = 0.0f;
                if (cid >= 0 && pred_row != nullptr) {
                    const __nv_bfloat16* succ_row = succ_cb + static_cast<size_t>(cid) * rank;
                    if (rank == 256) {
                        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ_row) + lane);
                        const float4 ph0 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 0];
                        const float4 ph1 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 1];
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
                        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
                        sum = fmaf(ph0.x, f0.x, sum);
                        sum = fmaf(ph0.y, f0.y, sum);
                        sum = fmaf(ph0.z, f1.x, sum);
                        sum = fmaf(ph0.w, f1.y, sum);
                        sum = fmaf(ph1.x, f2.x, sum);
                        sum = fmaf(ph1.y, f2.y, sum);
                        sum = fmaf(ph1.z, f3.x, sum);
                        sum = fmaf(ph1.w, f3.y, sum);
                    } else {
                        for (int idx = lane; idx < rank; idx += 32) {
                            sum = fmaf(s_ph[idx], __bfloat162float(__ldg(succ_row + idx)), sum);
                        }
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
                }
                if (lane == 0) {
                    const float u_val = p_unary[k];
                    s_scores[k] = (cid >= 0 && isfinite(u_val)) ? (u_val + sum) : -INFINITY;
                }
            }
            __syncthreads();
        } else {
            // Generic fallback for rank > 512
            for (int k = 0; k < 32; ++k) {
                const int32_t cid = p_cands[k];
                float prod = 0.0f;
                if (pred >= 0 && cid >= 0) {
                    const __nv_bfloat16* pred_row = pred_cb + static_cast<size_t>(pred) * rank;
                    const __nv_bfloat16* h_row = h_sel + static_cast<size_t>(p) * rank;
                    const __nv_bfloat16* succ_row = succ_cb + static_cast<size_t>(cid) * rank;
                    for (int idx = r; idx < rank; idx += 256) {
                        prod = fmaf(
                            __bfloat162float(__ldg(pred_row + idx)) * __bfloat162float(__ldg(h_row + idx)),
                            __bfloat162float(__ldg(succ_row + idx)),
                            prod);
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
                if (lane == 0) s_w[wid] = prod;
                __syncthreads();
                if (wid == 0) {
                    float v = (lane < 8) ? s_w[lane] : 0.0f;
                    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                    if (lane == 0) {
                        const float u_val = p_unary[k];
                        s_scores[k] = (cid >= 0 && isfinite(u_val)) ? (u_val + v) : -INFINITY;
                    }
                }
                __syncthreads();
            }
        }

        if (r == 0) {
            int chosen_k = 0;
            float q_p = 0.0f;
            float chosen_prob = 1.0f;
            if (eff_temp <= 0.0f) {
                float best = s_scores[0];
                int32_t best_id = p_cands[0];
                for (int k = 1; k < 32; ++k) {
                    const float sk = s_scores[k];
                    const int32_t idk = p_cands[k];
                    if (dflash_better_logit(sk, idk, best, best_id)) {
                        best = sk;
                        best_id = idk;
                        chosen_k = k;
                    }
                }
                float z = 0.0f;
                if (isfinite(best) && (out_conf != nullptr || out_probs != nullptr || (out_slot_meta != nullptr && p < 4))) {
                    for (int k = 0; k < 32; ++k) {
                        const float sk = s_scores[k];
                        if (isfinite(sk)) z += expf(sk - best);
                    }
                }
                if (out_conf != nullptr && isfinite(best)) {
                    q_p = (z > 0.0f) ? __frcp_rn(z) : 0.0f;
                }
                if (out_probs != nullptr) {
                    float* p_probs = out_probs + static_cast<size_t>(p) * 32;
                    if (isfinite(best) && z > 0.0f) {
                        const float inv_z = 1.0f / z;
                        for (int k = 0; k < 32; ++k) {
                            const float sk = s_scores[k];
                            p_probs[k] = isfinite(sk) ? (expf(sk - best) * inv_z) : 0.0f;
                        }
                    } else {
                        for (int k = 0; k < 32; ++k) p_probs[k] = (k == chosen_k) ? 1.0f : 0.0f;
                    }
                }
                if (out_slot_meta != nullptr && p < 4 && isfinite(best)) {
                    chosen_prob = (z > 0.0f) ? (1.0f / z) : 1.0f;
                }
            } else {
                float max_s = s_scores[0];
                int best_k = 0;
                int32_t best_id = p_cands[0];
                for (int k = 1; k < 32; ++k) {
                    const float sk = s_scores[k];
                    const int32_t idk = p_cands[k];
                    if (dflash_better_logit(sk, idk, max_s, best_id)) {
                        max_s = sk;
                        best_id = idk;
                        best_k = k;
                    }
                }
                const float inv_t = 1.0f / eff_temp;
                float sum = 0.0f;
                float probs[32];
                if (isfinite(max_s)) {
                    for (int k = 0; k < 32; ++k) {
                        const float sk = s_scores[k];
                        const float w = isfinite(sk) ? expf((sk - max_s) * inv_t) : 0.0f;
                        probs[k] = w;
                        sum += w;
                    }
                } else {
                    for (int k = 0; k < 32; ++k) probs[k] = (k == best_k) ? 1.0f : 0.0f;
                    sum = 1.0f;
                }
                const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                const float u = dflash_xorshift_u01(rng);
                float cdf = 0.0f;
                bool picked = false;
                int last_pos_k = best_k;
                float* p_probs = (out_probs != nullptr) ? (out_probs + static_cast<size_t>(p) * 32) : nullptr;
                for (int k = 0; k < 32; ++k) {
                    const float pk = (inv_sum > 0.0f) ? (probs[k] * inv_sum) : ((k == best_k) ? 1.0f : 0.0f);
                    if (p_probs != nullptr) p_probs[k] = pk;
                    if (pk > 0.0f) last_pos_k = k;
                    cdf += pk;
                    if (!picked && u < cdf) {
                        chosen_k = k;
                        chosen_prob = pk;
                        picked = true;
                    }
                }
                if (!picked) {
                    chosen_k = last_pos_k;
                    chosen_prob = (inv_sum > 0.0f) ? (probs[chosen_k] * inv_sum) : 1.0f;
                }
                if (out_conf != nullptr) {
                    const float p_chosen = (inv_sum > 0.0f) ? (probs[chosen_k] * inv_sum) : 1.0f;
                    const float p_best   = (inv_sum > 0.0f) ? (probs[best_k] * inv_sum) : 1.0f;
                    q_p = 0.5f * (p_chosen + p_best);
                }
            }
            if (out_conf != nullptr) {
                if (q_p < 0.0f) q_p = 0.0f;
                if (q_p > 1.0f) q_p = 1.0f;
                if (p < 15) out_conf->top1_probs[p] = q_p;
                conf_surv  *= q_p;
                conf_e_acc += conf_surv;
                conf_q_sum += q_p;
                conf_q_last = q_p;
            }
            const int32_t next_tok = p_cands[chosen_k];
            if (out_toks != nullptr) out_toks[p] = next_tok;
            if (verify_toks_out != nullptr) verify_toks_out[p + 1] = next_tok;
            if (out_slot_meta != nullptr && p < 4) {
                int top2_k = -1;
                float top2_s = -INFINITY;
                int32_t top2_id = -1;
                for (int k = 0; k < 32; ++k) {
                    if (k == chosen_k) continue;
                    const int32_t idk = p_cands[k];
                    const float sk = s_scores[k];
                    if (idk < 0 || idk == next_tok || !isfinite(sk)) continue;
                    if (top2_k < 0 || dflash_better_logit(sk, idk, top2_s, top2_id)) {
                        top2_k = k;
                        top2_s = sk;
                        top2_id = idk;
                    }
                }
                const float chosen_s = s_scores[chosen_k];
                const float margin = (top2_k >= 0 && isfinite(chosen_s)) ? (chosen_s - top2_s) : 1e30f;
                out_slot_meta[p] = DFlashTreeSlotMeta{next_tok, top2_id, chosen_prob, margin};
            }
            s_pred = next_tok;
        }
        __syncthreads();
    }

    if (r == 0 && out_conf != nullptr) {
        const float mean_q = (M > 0) ? (conf_q_sum / static_cast<float>(M)) : 0.0f;
        float q_ext = 0.5f * (mean_q + conf_q_last);
        if (q_ext > 0.92f) q_ext = 0.92f;
        if (q_ext < 0.0f)  q_ext = 0.0f;
        float e_proj = conf_e_acc;
        float s_ext  = conf_surv;
        for (int p = M; p < 15; ++p) {
            out_conf->top1_probs[p] = q_ext;
            s_ext  *= q_ext;
            e_proj += s_ext;
        }
        out_conf->e_acc        = conf_e_acc;
        out_conf->tail_surv    = conf_surv;
        out_conf->mean_q       = mean_q;
        out_conf->e_acc_proj15 = e_proj;
        out_conf->valid_len    = (M < 15) ? M : 15;
    }
}

inline void launch_dflash_candidate_selector(
    const float* unary,
    const int32_t* cands,
    const __nv_bfloat16* h_sel,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t anchor_tok_imm,
    const int32_t* d_anchor_tok,
    int32_t* out_toks,
    float* out_probs,
    int M, int rank,
    float temperature, uint64_t rng_seed,
    const float* d_temp = nullptr,
    const uint64_t* d_seed = nullptr,
    int32_t* verify_toks_out = nullptr,
    cudaStream_t stream = nullptr,
    DFlashConfOut* out_conf = nullptr,
    DFlashTreeSlotMeta* out_slot_meta = nullptr) {
    if (M <= 0) return;
    dflash_candidate_selector_kernel<<<1, 256, 0, stream>>>(
        unary, cands, h_sel, pred_cb, succ_cb,
        anchor_tok_imm, d_anchor_tok, out_toks, out_probs,
        M, rank, temperature, rng_seed,
        d_temp, d_seed, verify_toks_out, out_conf, out_slot_meta);
}

inline void launch_dflash_candidate_selector_params(
    const float* unary,
    const int32_t* cands,
    const __nv_bfloat16* h_sel,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t anchor_tok_imm,
    const int32_t* d_anchor_tok,
    int32_t* out_toks,
    float* out_probs,
    int M, int rank,
    const DFlashSampleParamsGpu* d_params,
    int32_t* verify_toks_out = nullptr,
    cudaStream_t stream = nullptr,
    DFlashConfOut* out_conf = nullptr,
    DFlashTreeSlotMeta* out_slot_meta = nullptr) {
    if (M <= 0) return;
    const float* d_temp = (d_params != nullptr) ? &d_params->temperature : nullptr;
    const uint64_t* d_seed = (d_params != nullptr) ? &d_params->seed : nullptr;
    dflash_candidate_selector_kernel<<<1, 256, 0, stream>>>(
        unary, cands, h_sel, pred_cb, succ_cb,
        anchor_tok_imm, d_anchor_tok, out_toks, out_probs,
        M, rank, 0.0f, 0ULL,
        d_temp, d_seed, verify_toks_out, out_conf, out_slot_meta);
}

// ---------------------------------------------------------------------------
// 11. V11 2-Branch / Multi-Fork Tree-DFlash2 GPU Builder (CUDA-Graph-Safe, <= 16 nodes!)
//     Fits inside ONE T<=16 trunk verify pass with ZERO extra DFlash2 forward passes:
//       - When all early slots p in {0,1,2} are confident (margin >= margin_thresh &&
//         top1_prob >= prob_thresh) and no distinct EAGLE-3 d0 alt exists: emits exact
//         linear chain of length B (*d_packed_parents = 0ULL).
//       - When uncertain at p in {0,1,2} (and/or EAGLE-3 d0 differs from primary[0]):
//         emits B_main = B - n_forks primary chain nodes [0..B_main-1] plus n_forks
//         alt leaf forks at [B_main..B-1] with parents in {0,1,2} (<= 3 distinct GDP
//         branch snapshots -> <= 35.5 KiB SMEM!).
// ---------------------------------------------------------------------------
__global__ void dflash_build_tree_v11_kernel(
    const int32_t* __restrict__ d_anchor_tok,        // [1] root token
    const int32_t* __restrict__ d_primary_toks,      // [B-1] primary DFlash2 draft chain
    const DFlashTreeSlotMeta* __restrict__ d_meta,   // [>=3] top1/top2/prob/margin for slots 0..2
    const int32_t* __restrict__ d_eagle_d0_opt,      // optional [1] EAGLE-3 d0 alt token
    int32_t* __restrict__ d_verify_toks_out,         // [B] output tree node tokens
    uint64_t* __restrict__ d_packed_parents_out,     // [1] 4-bit/node parent table (0ULL => chain)
    uint16_t* __restrict__ d_anc_masks_16_out,       // [16] 16-bit ancestor bitmask per node
    int8_t* __restrict__ d_node_parents_out,         // [16] -1 for root, parent idx 0..14 for t>=1
    DFlashTreeBuildMeta* __restrict__ d_build_meta,  // [1] summary {B_main, n_forks, has_eagle_alt, B}
    int B,
    float margin_thresh,
    float prob_thresh,
    int max_forks) {

    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const int eff_B = (B < 2) ? 2 : ((B > 16) ? 16 : B);
    const int M = eff_B - 1;
    int cap_forks = max_forks;
    if (cap_forks < 0) cap_forks = 0;
    if (cap_forks > 4) cap_forks = 4;
    if (cap_forks > eff_B - 2) cap_forks = eff_B - 2;

    int32_t fork_tok[4] = {-1, -1, -1, -1};
    int8_t  fork_par[4] = {-1, -1, -1, -1};
    int n_forks = 0;
    int has_eagle_alt = 0;

    auto add_fork = [&](int par, int32_t tok) -> bool {
        if (n_forks >= cap_forks || tok < 0 || par < 0 || par > 2) return false;
        // Ensure parent node `par` stays on the primary chain (par < eff_B - (n_forks + 1))
        if (par >= eff_B - (n_forks + 1)) return false;
        // Deduplicate against primary child of `par` (which is d_primary_toks[par]) and existing forks on `par`
        if (par < M && tok == d_primary_toks[par]) return false;
        for (int f = 0; f < n_forks; ++f) {
            if (fork_par[f] == static_cast<int8_t>(par) && fork_tok[f] == tok) return false;
        }
        fork_par[n_forks] = static_cast<int8_t>(par);
        fork_tok[n_forks] = tok;
        ++n_forks;
        return true;
    };

    // Priority order:
    //   1) Slot 0 top-2 when uncertain
    //   2) Slot 0 EAGLE-3 d0 alt-arm (shares parent 0 -> zero extra GDP branch snapshot!)
    //   3) Slot 1 top-2 when uncertain
    //   4) Slot 2 top-2 when uncertain
    if (d_meta != nullptr && M >= 1 && cap_forks > 0) {
        const DFlashTreeSlotMeta m0 = d_meta[0];
        if (m0.top2_id >= 0 && (m0.margin < margin_thresh || m0.top1_prob < prob_thresh)) {
            add_fork(0, m0.top2_id);
        }
    }
    if (d_eagle_d0_opt != nullptr && M >= 1 && cap_forks > 0) {
        const int32_t e0 = *d_eagle_d0_opt;
        if (add_fork(0, e0)) {
            has_eagle_alt = 1;
        }
    }
    if (d_meta != nullptr && M >= 2 && cap_forks > 0) {
        const DFlashTreeSlotMeta m1 = d_meta[1];
        if (m1.top2_id >= 0 && (m1.margin < margin_thresh || m1.top1_prob < prob_thresh)) {
            add_fork(1, m1.top2_id);
        }
    }
    if (d_meta != nullptr && M >= 3 && cap_forks > 0) {
        const DFlashTreeSlotMeta m2 = d_meta[2];
        if (m2.top2_id >= 0 && (m2.margin < margin_thresh || m2.top1_prob < prob_thresh)) {
            add_fork(2, m2.top2_id);
        }
    }

    const int B_main = eff_B - n_forks;
    const int32_t anchor = (d_anchor_tok != nullptr) ? *d_anchor_tok : 0;

    uint16_t anc[16];
    int8_t   par[16];
    for (int i = 0; i < 16; ++i) {
        anc[i] = 0u;
        par[i] = -1;
    }

    // Root node 0
    d_verify_toks_out[0] = anchor;
    par[0] = -1;
    anc[0] = 0x0001u;

    // Primary chain nodes 1 .. B_main - 1
    for (int i = 1; i < B_main; ++i) {
        d_verify_toks_out[i] = d_primary_toks[i - 1];
        par[i] = static_cast<int8_t>(i - 1);
        anc[i] = static_cast<uint16_t>(anc[i - 1] | (1u << i));
    }

    // Alt fork leaves B_main .. eff_B - 1
    for (int f = 0; f < n_forks; ++f) {
        const int node = B_main + f;
        const int p = static_cast<int>(fork_par[f]);
        d_verify_toks_out[node] = fork_tok[f];
        par[node] = static_cast<int8_t>(p);
        anc[node] = static_cast<uint16_t>(anc[p] | (1u << node));
    }

    uint64_t packed_parents = 0ULL;
    if (n_forks > 0) {
        packed_parents = 0xFULL; // root parent sentinel 0xF in nibble 0
        for (int i = 1; i < eff_B; ++i) {
            packed_parents |= (static_cast<uint64_t>(par[i]) & 0xFULL) << (i * 4);
        }
    }

    if (d_packed_parents_out != nullptr) *d_packed_parents_out = packed_parents;
    if (d_anc_masks_16_out != nullptr) {
        for (int i = 0; i < 16; ++i) d_anc_masks_16_out[i] = anc[i];
    }
    if (d_node_parents_out != nullptr) {
        for (int i = 0; i < 16; ++i) d_node_parents_out[i] = par[i];
    }
    if (d_build_meta != nullptr) {
        *d_build_meta = DFlashTreeBuildMeta{B_main, n_forks, has_eagle_alt, eff_B};
    }
}

inline void launch_dflash_build_tree_v11(
    const int32_t* d_anchor_tok,
    const int32_t* d_primary_toks,
    const DFlashTreeSlotMeta* d_meta,
    const int32_t* d_eagle_d0_opt,
    int32_t* d_verify_toks_out,
    uint64_t* d_packed_parents_out,
    uint16_t* d_anc_masks_16_out,
    int8_t* d_node_parents_out,
    DFlashTreeBuildMeta* d_build_meta,
    int B,
    float margin_thresh = 1.5f,
    float prob_thresh = 0.55f,
    int max_forks = 3,
    cudaStream_t stream = nullptr) {
    if (B <= 0) return;
    dflash_build_tree_v11_kernel<<<1, 32, 0, stream>>>(
        d_anchor_tok, d_primary_toks, d_meta, d_eagle_d0_opt,
        d_verify_toks_out, d_packed_parents_out, d_anc_masks_16_out,
        d_node_parents_out, d_build_meta,
        B, margin_thresh, prob_thresh, max_forks);
}

// ---------------------------------------------------------------------------
// 11b. V12 1-CTA 3-Stem CandidateSelector Beam-3 (`<<<1, 256>>>`, ~0.015 ms!)
//      Reads DFlash2's ALREADY-COMPUTED [M, 32] Top-32 unary logits + cands +
//      h_sel[M, rank=256] + pred_cb/succ_cb (+ optional EAGLE-3 d0/p0) with ZERO
//      extra DFlash2 forward passes, and emits 3 calibrated autoregressive stems:
//        - Stem 0 (fork_pos=0): Primary chain a0 -> a1 -> ... with exact softmax
//          probs q_0[p] (supports greedy T=0 and exact stochastic sampling T>0!).
//        - Stem 1 (fork_pos=0): Seeded at p=0 by eagle_d0 (when distinct from a0
//          and eagle_p0 > q_top2(0)) else top2(p=0), then autoregressively continued
//          via pred_cb[b_{p-1}] * h_sel[p] . succ_cb[cid] over [M, 32] candidates!
//        - Stem 2 (fork_pos=0 or 1): Dynamically selects on-GPU argmax(p_cand0_3rd,
//          q_0[0] * p_top2_at_1) -> either 3rd distinct candidate at p=0 (unused
//          eagle_d0 or top3(p=0)) OR fork_pos=1 seeded by top2(p=1 | a0), then
//          autoregressively continued via pred_cb!
//      Also supports pure unary fallback when pred_cb == nullptr!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) dflash_candidate_selector_beam3_v12_kernel(
    const float* __restrict__ unary,               // [M, 32] FP32
    const int32_t* __restrict__ cands,             // [M, 32] INT32 vocab IDs
    const __nv_bfloat16* __restrict__ h_sel,       // [M, rank] BF16 (nullable -> unary fallback)
    const __nv_bfloat16* __restrict__ pred_cb,     // [V, rank] BF16 (nullable -> unary fallback)
    const __nv_bfloat16* __restrict__ succ_cb,     // [V, rank] BF16 (nullable -> unary fallback)
    int32_t anchor_tok_imm,
    const int32_t* __restrict__ d_anchor_tok,      // optional [1]
    const int32_t* __restrict__ d_eagle_d0,        // optional [1] EAGLE-3 d0 alt token
    const float*   __restrict__ d_eagle_p0,        // optional [1] EAGLE-3 d0 calibrated prob
    int32_t* __restrict__ d_beam_toks,             // [3 * M] output drafted tokens (row stride M)
    float*   __restrict__ d_beam_surv,             // [3 * M] output calibrated step survivals
    int32_t* __restrict__ d_beam_fork_pos,         // [3] output fork depths ({0, 0, 0 or 1})
    int M,
    int rank,
    float temperature = 0.0f,
    uint64_t rng_seed = 0ULL,
    const float*    __restrict__ d_temp = nullptr,
    const uint64_t* __restrict__ d_seed = nullptr,
    int32_t*       __restrict__ out_primary_toks  = nullptr, // optional [M]
    float*         __restrict__ out_primary_probs = nullptr, // optional [M, 32]
    DFlashConfOut* __restrict__ out_conf          = nullptr) {

    const int r    = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = r >> 5;                        // 0..7
    const int lane = r & 31;                        // 0..31

    if (M <= 0) return;

    __shared__ int32_t s_pred;
    __shared__ alignas(16) float s_ph[512];
    __shared__ float s_w[8];
    __shared__ float s_scores[32];

    __shared__ int32_t s_a0;
    __shared__ float   s_q0_0;
    __shared__ int32_t s_t2_id;
    __shared__ float   s_q_t2;
    __shared__ int32_t s_t3_id;
    __shared__ float   s_q_t3;
    __shared__ int32_t s_t2_at1_id;
    __shared__ float   s_q_t2_at1;
    __shared__ int32_t s_b0;
    __shared__ int32_t s_eagle_used;
    __shared__ int32_t s_fork2;

    if (r == 0) {
        s_pred       = (d_anchor_tok != nullptr) ? *d_anchor_tok : anchor_tok_imm;
        s_a0         = -1;
        s_q0_0       = 0.0f;
        s_t2_id      = -1;
        s_q_t2       = 0.0f;
        s_t3_id      = -1;
        s_q_t3       = 0.0f;
        s_t2_at1_id  = -1;
        s_q_t2_at1   = 0.0f;
        s_b0         = -1;
        s_eagle_used = 0;
        s_fork2      = 0;
    }
    __syncthreads();

    const bool has_pair    = (pred_cb != nullptr && succ_cb != nullptr && h_sel != nullptr && rank > 0);
    const float eff_temp   = (d_temp != nullptr) ? *d_temp : temperature;
    const float eff_inv_t  = (eff_temp > 0.0f) ? (1.0f / eff_temp) : 1.0f;
    const uint64_t eff_seed = (d_seed != nullptr) ? *d_seed : rng_seed;

    uint64_t rng = eff_seed + 0x9E3779B97F4A7C15ULL;
    rng = (rng ^ (rng >> 30)) * 0xBF58476D1CE4E5B9ULL;
    rng = (rng ^ (rng >> 27)) * 0x94D049BB133111EBULL;
    rng ^= (rng >> 31);
    if (rng == 0) rng = 0x123456789ABCDEFULL;

    auto clamp01 = [](float x) -> float {
        if (!isfinite(x) || x < 0.0f) return 0.0f;
        return (x > 1.0f) ? 1.0f : x;
    };

    // Parallel 256-thread transition scorer for slot `p` conditioned on `pred`
    auto score_slot = [&](int p, int32_t pred) {
        const int32_t* p_cands = cands + static_cast<size_t>(p) * 32;
        const float*   p_unary = unary + static_cast<size_t>(p) * 32;

        if (!has_pair || pred < 0) {
            if (r < 32) {
                const int32_t cid = p_cands[r];
                const float u_val = p_unary[r];
                s_scores[r] = (cid >= 0 && isfinite(u_val)) ? u_val : -INFINITY;
            }
            __syncthreads();
            return;
        }

        if (rank <= 512) {
            const __nv_bfloat16* pred_row = pred_cb + static_cast<size_t>(pred) * rank;
            const __nv_bfloat16* h_row    = h_sel   + static_cast<size_t>(p) * rank;
            for (int idx = r; idx < rank; idx += 256) {
                s_ph[idx] = __bfloat162float(__ldg(pred_row + idx)) * __bfloat162float(__ldg(h_row + idx));
            }
            __syncthreads();

            for (int k = wid; k < 32; k += 8) {
                const int32_t cid = p_cands[k];
                float sum = 0.0f;
                if (cid >= 0) {
                    const __nv_bfloat16* succ_row = succ_cb + static_cast<size_t>(cid) * rank;
                    if (rank == 256) {
                        const uint4 sv   = __ldg(reinterpret_cast<const uint4*>(succ_row) + lane);
                        const float4 ph0 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 0];
                        const float4 ph1 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 1];
                        const float2 f0  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
                        const float2 f1  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
                        const float2 f2  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
                        const float2 f3  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
                        sum = fmaf(ph0.x, f0.x, sum);
                        sum = fmaf(ph0.y, f0.y, sum);
                        sum = fmaf(ph0.z, f1.x, sum);
                        sum = fmaf(ph0.w, f1.y, sum);
                        sum = fmaf(ph1.x, f2.x, sum);
                        sum = fmaf(ph1.y, f2.y, sum);
                        sum = fmaf(ph1.z, f3.x, sum);
                        sum = fmaf(ph1.w, f3.y, sum);
                    } else {
                        for (int idx = lane; idx < rank; idx += 32) {
                            sum = fmaf(s_ph[idx], __bfloat162float(__ldg(succ_row + idx)), sum);
                        }
                    }
                }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
                }
                if (lane == 0) {
                    const float u_val = p_unary[k];
                    s_scores[k] = (cid >= 0 && isfinite(u_val)) ? (u_val + sum) : -INFINITY;
                }
            }
            __syncthreads();
        } else {
            const __nv_bfloat16* pred_row = pred_cb + static_cast<size_t>(pred) * rank;
            const __nv_bfloat16* h_row    = h_sel   + static_cast<size_t>(p) * rank;
            for (int k = 0; k < 32; ++k) {
                const int32_t cid = p_cands[k];
                float prod = 0.0f;
                if (cid >= 0) {
                    const __nv_bfloat16* succ_row = succ_cb + static_cast<size_t>(cid) * rank;
                    for (int idx = r; idx < rank; idx += 256) {
                        prod = fmaf(
                            __bfloat162float(__ldg(pred_row + idx)) * __bfloat162float(__ldg(h_row + idx)),
                            __bfloat162float(__ldg(succ_row + idx)),
                            prod);
                    }
                }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
                for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
                if (lane == 0) s_w[wid] = prod;
                __syncthreads();
                if (wid == 0) {
                    float v = (lane < 8) ? s_w[lane] : 0.0f;
                    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                    if (lane == 0) {
                        const float u_val = p_unary[k];
                        s_scores[k] = (cid >= 0 && isfinite(u_val)) ? (u_val + v) : -INFINITY;
                    }
                }
                __syncthreads();
            }
        }
    };

    // -----------------------------------------------------------------------
    // PASS 1: Stem 0 (fork_pos = 0) — Primary chain a0 -> a1 -> ...
    // -----------------------------------------------------------------------
    float conf_surv   = 1.0f;
    float conf_e_acc  = 0.0f;
    float conf_q_sum  = 0.0f;
    float conf_q_last = 0.0f;

    for (int p = 0; p < M; ++p) {
        const int32_t pred = s_pred;
        score_slot(p, pred);

        if (r == 0) {
            const int32_t* p_cands = cands + static_cast<size_t>(p) * 32;
            int best_k = 0;
            float best_s = s_scores[0];
            int32_t best_id = p_cands[0];
            for (int k = 1; k < 32; ++k) {
                const float sk = s_scores[k];
                const int32_t idk = p_cands[k];
                if (dflash_better_logit(sk, idk, best_s, best_id)) {
                    best_s  = sk;
                    best_id = idk;
                    best_k  = k;
                }
            }

            float probs[32];
            float sum = 0.0f;
            if (isfinite(best_s)) {
                for (int k = 0; k < 32; ++k) {
                    const float sk = s_scores[k];
                    const float w  = isfinite(sk) ? expf((sk - best_s) * eff_inv_t) : 0.0f;
                    probs[k] = w;
                    sum += w;
                }
            } else {
                for (int k = 0; k < 32; ++k) probs[k] = (k == best_k) ? 1.0f : 0.0f;
                sum = 1.0f;
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int k = 0; k < 32; ++k) {
                probs[k] = (inv_sum > 0.0f) ? (probs[k] * inv_sum) : ((k == best_k) ? 1.0f : 0.0f);
            }
            if (out_primary_probs != nullptr) {
                float* dst_p = out_primary_probs + static_cast<size_t>(p) * 32;
                for (int k = 0; k < 32; ++k) dst_p[k] = probs[k];
            }

            int chosen_k = best_k;
            if (eff_temp > 0.0f) {
                const float u = dflash_xorshift_u01(rng);
                float cdf = 0.0f;
                bool picked = false;
                int last_pos_k = best_k;
                for (int k = 0; k < 32; ++k) {
                    if (probs[k] > 0.0f) last_pos_k = k;
                    cdf += probs[k];
                    if (!picked && u < cdf) {
                        chosen_k = k;
                        picked = true;
                    }
                }
                if (!picked) chosen_k = last_pos_k;
            }

            const int32_t next_tok = p_cands[chosen_k];
            const float q_chosen   = clamp01(probs[chosen_k]);
            d_beam_toks[p] = next_tok;
            d_beam_surv[p] = q_chosen;
            if (out_primary_toks != nullptr) out_primary_toks[p] = next_tok;

            if (out_conf != nullptr) {
                const float q_conf = (eff_temp > 0.0f)
                    ? clamp01(0.5f * (q_chosen + clamp01(probs[best_k])))
                    : q_chosen;
                if (p < 15) out_conf->top1_probs[p] = q_conf;
                conf_surv  *= q_conf;
                conf_e_acc += conf_surv;
                conf_q_sum += q_conf;
                conf_q_last = q_conf;
            }

            if (p == 0) {
                s_a0   = next_tok;
                s_q0_0 = q_chosen;
                int t2_k = -1;
                float t2_s = -INFINITY;
                int32_t t2_id = -1;
                for (int k = 0; k < 32; ++k) {
                    if (k == chosen_k) continue;
                    const int32_t idk = p_cands[k];
                    const float sk    = s_scores[k];
                    if (idk < 0 || idk == next_tok || !isfinite(sk)) continue;
                    if (t2_k < 0 || dflash_better_logit(sk, idk, t2_s, t2_id)) {
                        t2_k  = k;
                        t2_s  = sk;
                        t2_id = idk;
                    }
                }
                int t3_k = -1;
                float t3_s = -INFINITY;
                int32_t t3_id = -1;
                for (int k = 0; k < 32; ++k) {
                    if (k == chosen_k || k == t2_k) continue;
                    const int32_t idk = p_cands[k];
                    const float sk    = s_scores[k];
                    if (idk < 0 || idk == next_tok || idk == t2_id || !isfinite(sk)) continue;
                    if (t3_k < 0 || dflash_better_logit(sk, idk, t3_s, t3_id)) {
                        t3_k  = k;
                        t3_s  = sk;
                        t3_id = idk;
                    }
                }
                s_t2_id = t2_id;
                s_q_t2  = (t2_k >= 0) ? clamp01(probs[t2_k]) : 0.0f;
                s_t3_id = t3_id;
                s_q_t3  = (t3_k >= 0) ? clamp01(probs[t3_k]) : 0.0f;
            } else if (p == 1) {
                int t2_k = -1;
                float t2_s = -INFINITY;
                int32_t t2_id = -1;
                for (int k = 0; k < 32; ++k) {
                    if (k == chosen_k) continue;
                    const int32_t idk = p_cands[k];
                    const float sk    = s_scores[k];
                    if (idk < 0 || idk == next_tok || !isfinite(sk)) continue;
                    if (t2_k < 0 || dflash_better_logit(sk, idk, t2_s, t2_id)) {
                        t2_k  = k;
                        t2_s  = sk;
                        t2_id = idk;
                    }
                }
                s_t2_at1_id = t2_id;
                s_q_t2_at1  = (t2_k >= 0) ? clamp01(probs[t2_k]) : 0.0f;
            }
            s_pred = next_tok;
        }
        __syncthreads();
    }

    // -----------------------------------------------------------------------
    // PASS 2: Stem 1 (fork_pos = 0) — Seeded by top2(p=0) or EAGLE-3 d0
    // -----------------------------------------------------------------------
    if (r == 0) {
        const int32_t e_id = (d_eagle_d0 != nullptr) ? *d_eagle_d0 : -1;
        const float   e_p  = (d_eagle_p0 != nullptr) ? clamp01(*d_eagle_p0) : 0.0f;
        int32_t b0 = s_t2_id;
        float   p_b0 = s_q_t2;
        int32_t used_e = 0;
        if (e_id >= 0 && e_id != s_a0 && e_p > s_q_t2) {
            b0     = e_id;
            p_b0   = e_p;
            used_e = 1;
        } else if (e_id >= 0 && e_id == s_t2_id) {
            used_e = 1;
        }
        d_beam_toks[M + 0] = b0;
        d_beam_surv[M + 0] = p_b0;
        s_b0               = b0;
        s_eagle_used       = used_e;
        s_pred             = b0;
    }
    __syncthreads();

    for (int p = 1; p < M; ++p) {
        const int32_t pred = s_pred;
        if (pred < 0) {
            if (r == 0) {
                d_beam_toks[M + p] = -1;
                d_beam_surv[M + p] = 0.0f;
            }
            __syncthreads();
            continue;
        }
        score_slot(p, pred);
        if (r == 0) {
            const int32_t* p_cands = cands + static_cast<size_t>(p) * 32;
            float best_s = s_scores[0];
            int32_t best_id = p_cands[0];
            for (int k = 1; k < 32; ++k) {
                const float sk    = s_scores[k];
                const int32_t idk = p_cands[k];
                if (dflash_better_logit(sk, idk, best_s, best_id)) {
                    best_s  = sk;
                    best_id = idk;
                }
            }
            float q_best = 0.0f;
            if (isfinite(best_s)) {
                float z = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    const float sk = s_scores[k];
                    if (isfinite(sk)) z += expf((sk - best_s) * eff_inv_t);
                }
                q_best = (z > 0.0f) ? clamp01(1.0f / z) : 0.0f;
            }
            d_beam_toks[M + p] = best_id;
            d_beam_surv[M + p] = q_best;
            s_pred = best_id;
        }
        __syncthreads();
    }

    // -----------------------------------------------------------------------
    // PASS 3: Stem 2 (fork_pos = 0 or 1) — Dynamic argmax(p_cand0_3rd, q0[0]*p_top2_at_1)
    // -----------------------------------------------------------------------
    if (r == 0) {
        const int32_t e_id = (d_eagle_d0 != nullptr) ? *d_eagle_d0 : -1;
        const float   e_p  = (d_eagle_p0 != nullptr) ? clamp01(*d_eagle_p0) : 0.0f;

        int32_t cand0_3rd_id = -1;
        float   p_cand0_3rd  = 0.0f;
        if (s_t2_id >= 0 && s_t2_id != s_a0 && s_t2_id != s_b0) {
            cand0_3rd_id = s_t2_id;
            p_cand0_3rd  = s_q_t2;
        } else if (s_t3_id >= 0 && s_t3_id != s_a0 && s_t3_id != s_b0) {
            cand0_3rd_id = s_t3_id;
            p_cand0_3rd  = s_q_t3;
        }
        if (!s_eagle_used && e_id >= 0 && e_id != s_a0 && e_id != s_b0) {
            if (cand0_3rd_id < 0 || e_p > p_cand0_3rd) {
                cand0_3rd_id = e_id;
                p_cand0_3rd  = e_p;
            }
        }

        const float score_fork1 = (M >= 2 && s_t2_at1_id >= 0) ? (s_q0_0 * s_q_t2_at1) : -1.0f;
        if (M >= 2 && s_t2_at1_id >= 0 && (score_fork1 > p_cand0_3rd || cand0_3rd_id < 0)) {
            s_fork2 = 1;
            d_beam_toks[2 * M + 0] = s_a0;
            d_beam_surv[2 * M + 0] = s_q0_0;
            d_beam_toks[2 * M + 1] = s_t2_at1_id;
            d_beam_surv[2 * M + 1] = s_q_t2_at1;
            s_pred = s_t2_at1_id;
        } else {
            s_fork2 = 0;
            d_beam_toks[2 * M + 0] = cand0_3rd_id;
            d_beam_surv[2 * M + 0] = p_cand0_3rd;
            s_pred = cand0_3rd_id;
        }
        if (d_beam_fork_pos != nullptr) {
            d_beam_fork_pos[0] = 0;
            d_beam_fork_pos[1] = 0;
            d_beam_fork_pos[2] = s_fork2;
        }
    }
    __syncthreads();

    const int stem2_start = (s_fork2 == 1) ? 2 : 1;
    for (int p = stem2_start; p < M; ++p) {
        const int32_t pred = s_pred;
        if (pred < 0) {
            if (r == 0) {
                d_beam_toks[2 * M + p] = -1;
                d_beam_surv[2 * M + p] = 0.0f;
            }
            __syncthreads();
            continue;
        }
        score_slot(p, pred);
        if (r == 0) {
            const int32_t* p_cands = cands + static_cast<size_t>(p) * 32;
            float best_s = s_scores[0];
            int32_t best_id = p_cands[0];
            for (int k = 1; k < 32; ++k) {
                const float sk    = s_scores[k];
                const int32_t idk = p_cands[k];
                if (dflash_better_logit(sk, idk, best_s, best_id)) {
                    best_s  = sk;
                    best_id = idk;
                }
            }
            float q_best = 0.0f;
            if (isfinite(best_s)) {
                float z = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    const float sk = s_scores[k];
                    if (isfinite(sk)) z += expf((sk - best_s) * eff_inv_t);
                }
                q_best = (z > 0.0f) ? clamp01(1.0f / z) : 0.0f;
            }
            d_beam_toks[2 * M + p] = best_id;
            d_beam_surv[2 * M + p] = q_best;
            s_pred = best_id;
        }
        __syncthreads();
    }

    if (r == 0 && out_conf != nullptr) {
        const float mean_q = (M > 0) ? (conf_q_sum / static_cast<float>(M)) : 0.0f;
        float q_ext = 0.5f * (mean_q + conf_q_last);
        if (q_ext > 0.92f) q_ext = 0.92f;
        if (q_ext < 0.0f)  q_ext = 0.0f;
        float e_proj = conf_e_acc;
        float s_ext  = conf_surv;
        for (int p = M; p < 15; ++p) {
            out_conf->top1_probs[p] = q_ext;
            s_ext  *= q_ext;
            e_proj += s_ext;
        }
        out_conf->e_acc        = conf_e_acc;
        out_conf->tail_surv    = conf_surv;
        out_conf->mean_q       = mean_q;
        out_conf->e_acc_proj15 = e_proj;
        out_conf->valid_len    = (M < 15) ? M : 15;
    }
}

inline void launch_dflash_candidate_selector_beam3_v12(
    const float* unary,
    const int32_t* cands,
    const __nv_bfloat16* h_sel,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t anchor_tok_imm,
    const int32_t* d_anchor_tok,
    const int32_t* d_eagle_d0,
    const float* d_eagle_p0,
    int32_t* d_beam_toks,
    float* d_beam_surv,
    int32_t* d_beam_fork_pos,
    int M,
    int rank,
    float temperature = 0.0f,
    uint64_t rng_seed = 0ULL,
    const float* d_temp = nullptr,
    const uint64_t* d_seed = nullptr,
    int32_t* out_primary_toks = nullptr,
    float* out_primary_probs = nullptr,
    DFlashConfOut* out_conf = nullptr,
    cudaStream_t stream = nullptr) {
    if (M <= 0 || d_beam_toks == nullptr || d_beam_surv == nullptr) return;
    dflash_candidate_selector_beam3_v12_kernel<<<1, 256, 0, stream>>>(
        unary, cands, h_sel, pred_cb, succ_cb,
        anchor_tok_imm, d_anchor_tok, d_eagle_d0, d_eagle_p0,
        d_beam_toks, d_beam_surv, d_beam_fork_pos,
        M, rank, temperature, rng_seed, d_temp, d_seed,
        out_primary_toks, out_primary_probs, out_conf);
}

inline void launch_dflash_candidate_selector_beam3_v12_params(
    const float* unary,
    const int32_t* cands,
    const __nv_bfloat16* h_sel,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t anchor_tok_imm,
    const int32_t* d_anchor_tok,
    const int32_t* d_eagle_d0,
    const float* d_eagle_p0,
    int32_t* d_beam_toks,
    float* d_beam_surv,
    int32_t* d_beam_fork_pos,
    int M,
    int rank,
    const DFlashSampleParamsGpu* d_params,
    int32_t* out_primary_toks = nullptr,
    float* out_primary_probs = nullptr,
    DFlashConfOut* out_conf = nullptr,
    cudaStream_t stream = nullptr) {
    if (M <= 0 || d_beam_toks == nullptr || d_beam_surv == nullptr) return;
    const float* d_temp = (d_params != nullptr) ? &d_params->temperature : nullptr;
    const uint64_t* d_seed = (d_params != nullptr) ? &d_params->seed : nullptr;
    dflash_candidate_selector_beam3_v12_kernel<<<1, 256, 0, stream>>>(
        unary, cands, h_sel, pred_cb, succ_cb,
        anchor_tok_imm, d_anchor_tok, d_eagle_d0, d_eagle_p0,
        d_beam_toks, d_beam_surv, d_beam_fork_pos,
        M, rank, 0.0f, 0ULL, d_temp, d_seed,
        out_primary_toks, out_primary_probs, out_conf);
}

// ---------------------------------------------------------------------------
// 12. V12 DFlash3 EVICT Multi-Stem Tree Builder (`M in {8, 12, 16, 24}`, W = 1..3 stems!)
//     Builds an optimal expected-acceptance multi-stem tree (`b0 -> b1 -> b2`) in ONE
//     backbone pass from the W=2..3 Batched-Beam L2 Causal Refiner outputs:
//       - Greedily allocates M - 1 nodes across up to 3 beams by exact marginal EVICT
//         expected acceptance gain: `gain(w) = cum_surv(w) * p_surv(w, next_pos)`.
//       - Guarantees strict topological ordering (`0 <= parent[i] < i`), deduplicated
//         sibling tokens under every fork parent, and `packed_parents == 0ULL` fast path
//         whenever stem 0 wins all M - 1 slots (e.g. high-confidence Code / JSON!).
//       - Emits BOTH:
//           * `uint64_t packed_parents` (exact 4-bit/node for M <= 16 matching TreeWY-GDP!)
//           * `uint64_t packed_parents_5bit[2]` (exact 5-bit/node for ALL M <= 24:
//             word 0 = nodes 0..11 with 0x1F root sentinel, word 1 = nodes 12..23!)
//           * `uint32_t anc_masks_24[24]` (+ optional `uint16_t anc_masks_16[16]`)
//           * `int8_t node_parents[24]` and `int8_t node_depths[24]`
//     Grid: 1, Block: 32 (1 warp, < 2 us, 0 spills, 100% CUDA-Graph safe!).
// ---------------------------------------------------------------------------
static constexpr int kDFlash3MaxTreeNodes = 24;
static constexpr int kDFlash3MaxStems     = 3;

struct alignas(16) DFlash3MultiStemMeta {
    int32_t total_nodes;      // M in {8, 12, 16, 24} (clamped to [2, 24])
    int32_t n_stems;          // Number of active stems allocated >= 1 node (1..3)
    int32_t is_chain;         // 1 iff pure linear chain (packed_parents == 0ULL)
    int32_t max_depth;        // Deepest node depth in tree (<= M - 1)
    int32_t stem_lens[3];     // Nodes allocated to stem 0, 1, 2 (excluding root 0)
    int32_t stem_fork_nd[3];  // Parent tree node index where stem w forked (-1 for stem 0)
    float   expected_acc;     // Expected accepted tokens E[L] = 1 + sum_{n=1..M-1} surv(n)
    float   _pad;
};
static_assert(sizeof(DFlash3MultiStemMeta) == 48, "DFlash3MultiStemMeta must be 48 bytes");

__global__ void __launch_bounds__(32, 8) dflash3_build_multistem_tree_v12_kernel(
    const int32_t* __restrict__ d_anchor_tok,          // [1] root token at node 0
    const int32_t* __restrict__ d_beam_toks,           // [W, L_beam] drafted tokens per beam
    const float*   __restrict__ d_beam_surv,           // [W, L_beam] calibrated survival probs in [0, 1]
    const int32_t* __restrict__ d_beam_fork_pos,       // optional [W] fork depth on stem 0 (nullptr -> {0,0,1})
    const float*   __restrict__ d_beam_root_prior,     // optional [W] branch root prob override (nullptr -> use d_beam_surv)
    int32_t*       __restrict__ d_verify_toks_out,     // [M] output tree node tokens
    uint64_t*      __restrict__ d_packed_parents_out,  // [1] 4-bit/node packed_parents for M <= 16 (0ULL => chain)
    uint64_t*      __restrict__ d_packed_parents_5bit, // optional [2] 5-bit/node packed_parents for M <= 24
    uint32_t*      __restrict__ d_anc_masks_24_out,    // optional [24] 24-bit ancestor bitmask per node
    uint16_t*      __restrict__ d_anc_masks_16_out,    // optional [16] 16-bit ancestor bitmask (M <= 16 compat)
    int8_t*        __restrict__ d_node_parents_out,    // optional [24] parent index (-1 for root, 0..22)
    int8_t*        __restrict__ d_node_depths_out,     // optional [24] depth of each node (0..23)
    DFlash3MultiStemMeta* __restrict__ d_meta_out,     // optional [1] tree summary metadata
    int W,
    int L_beam,
    int M_imm,
    const int32_t* __restrict__ d_M_opt = nullptr,     // optional device M in {8, 12, 16, 24}
    int min_main_len = 2,
    float min_branch_gain = 0.08f) {

    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    int eff_M = (d_M_opt != nullptr) ? *d_M_opt : M_imm;
    if (eff_M < 2) eff_M = 2;
    if (eff_M > kDFlash3MaxTreeNodes) eff_M = kDFlash3MaxTreeNodes;

    int eff_W = W;
    if (eff_W < 1) eff_W = 1;
    if (eff_W > kDFlash3MaxStems) eff_W = kDFlash3MaxStems;

    const int eff_L = (L_beam < 1) ? 1 : ((L_beam > kDFlash3MaxTreeNodes - 1) ? (kDFlash3MaxTreeNodes - 1) : L_beam);
    const int eff_min_main = (min_main_len < 1) ? 1 : ((min_main_len > eff_M - 1) ? (eff_M - 1) : min_main_len);

    int32_t  node_tok[kDFlash3MaxTreeNodes];
    int8_t   node_par[kDFlash3MaxTreeNodes];
    int8_t   node_dep[kDFlash3MaxTreeNodes];
    uint32_t node_anc[kDFlash3MaxTreeNodes];
    float    node_surv[kDFlash3MaxTreeNodes];

    for (int i = 0; i < kDFlash3MaxTreeNodes; ++i) {
        node_tok[i]  = 0;
        node_par[i]  = -1;
        node_dep[i]  = 0;
        node_anc[i]  = 0u;
        node_surv[i] = 0.0f;
    }

    // Root node 0 = anchor token
    node_tok[0]  = (d_anchor_tok != nullptr) ? *d_anchor_tok : 0;
    node_par[0]  = -1;
    node_dep[0]  = 0;
    node_anc[0]  = 1u;
    node_surv[0] = 1.0f;

    // Track stem 0 node index at each depth `d` so secondary stems can fork from stem 0 at `fork_pos[w]`!
    int8_t main_node_at_depth[kDFlash3MaxTreeNodes];
    for (int i = 0; i < kDFlash3MaxTreeNodes; ++i) main_node_at_depth[i] = -1;
    main_node_at_depth[0] = 0;

    int   fork_pos[kDFlash3MaxStems]   = {0, 0, 1};
    int   next_pos[kDFlash3MaxStems]   = {0, 0, 1};
    int   last_node[kDFlash3MaxStems]  = {0, -1, -1};
    int   stem_len[kDFlash3MaxStems]   = {0, 0, 0};
    int   stem_fnd[kDFlash3MaxStems]   = {-1, -1, -1};
    float cum_surv[kDFlash3MaxStems]   = {1.0f, 0.0f, 0.0f};
    bool  stem_dead[kDFlash3MaxStems]  = {false, false, false};

    for (int w = 0; w < eff_W; ++w) {
        int fp = (d_beam_fork_pos != nullptr) ? d_beam_fork_pos[w] : ((w == 0) ? 0 : ((w == 1) ? 0 : 1));
        if (w == 0) fp = 0;
        if (fp < 0) fp = 0;
        if (fp >= eff_L) {
            stem_dead[w] = true;
            fp = eff_L - 1;
        }
        fork_pos[w] = fp;
        next_pos[w] = fp;
        if (w > 0 && fp == 0) {
            last_node[w] = 0;
            stem_fnd[w]  = 0;
            cum_surv[w]  = 1.0f;
        }
    }

    auto clamp01 = [](float x) -> float {
        if (!isfinite(x) || x < 0.0f) return 0.0f;
        return (x > 1.0f) ? 1.0f : x;
    };

    auto has_sibling_tok = [&](int par_node, int32_t tok, int n_cur) -> bool {
        for (int i = 1; i < n_cur; ++i) {
            if (static_cast<int>(node_par[i]) == par_node && node_tok[i] == tok) return true;
        }
        return false;
    };

    int n_nodes = 1;
    int max_dep = 0;
    float exp_acc = 1.0f;

    while (n_nodes < eff_M) {
        // Activate any secondary stem whose fork point on stem 0 now exists in the tree
        for (int w = 1; w < eff_W; ++w) {
            if (!stem_dead[w] && last_node[w] < 0) {
                const int fp = fork_pos[w];
                const int8_t fnd = main_node_at_depth[fp];
                if (fnd >= 0) {
                    last_node[w] = static_cast<int>(fnd);
                    stem_fnd[w]  = static_cast<int>(fnd);
                    cum_surv[w]  = node_surv[fnd];
                }
            }
        }

        int   best_w    = -1;
        float best_gain = -1.0f;
        int32_t best_tok = -1;

        for (int w = 0; w < eff_W; ++w) {
            if (stem_dead[w] || last_node[w] < 0 || next_pos[w] >= eff_L) continue;
            // Honor minimum primary stem length before opening secondary stems
            if (w > 0 && stem_len[0] < eff_min_main) continue;

            const int pos_w = next_pos[w];
            const int32_t cand_tok = d_beam_toks[static_cast<size_t>(w) * L_beam + pos_w];
            if (cand_tok < 0) {
                stem_dead[w] = true;
                continue;
            }
            // Deduplicate fork root token against existing children of the same parent
            if (stem_len[w] == 0 && w > 0 && has_sibling_tok(last_node[w], cand_tok, n_nodes)) {
                stem_dead[w] = true;
                continue;
            }

            float p_step = clamp01(d_beam_surv[static_cast<size_t>(w) * L_beam + pos_w]);
            if (w > 0 && stem_len[w] == 0 && d_beam_root_prior != nullptr) {
                p_step = clamp01(d_beam_root_prior[w]);
            }
            const float gain = cum_surv[w] * p_step;
            if (w > 0 && stem_len[w] == 0 && gain < min_branch_gain) {
                continue;
            }
            if (best_w < 0 || gain > best_gain) {
                best_w    = w;
                best_gain = gain;
                best_tok  = cand_tok;
            }
        }

        // Fallback: if all secondary stems were gated out and stem 0 still has tokens, take stem 0
        if (best_w < 0) {
            if (!stem_dead[0] && next_pos[0] < eff_L) {
                const int32_t t0 = d_beam_toks[next_pos[0]];
                if (t0 >= 0) {
                    best_w    = 0;
                    best_tok  = t0;
                    best_gain = cum_surv[0] * clamp01(d_beam_surv[next_pos[0]]);
                }
            }
        }
        if (best_w < 0) break;

        const int par = last_node[best_w];
        const int dep = static_cast<int>(node_dep[par]) + 1;
        node_tok[n_nodes]  = best_tok;
        node_par[n_nodes]  = static_cast<int8_t>(par);
        node_dep[n_nodes]  = static_cast<int8_t>(dep);
        node_anc[n_nodes]  = node_anc[par] | (1u << n_nodes);
        node_surv[n_nodes] = best_gain;

        if (dep > max_dep) max_dep = dep;
        exp_acc += best_gain;

        if (best_w == 0 && dep < kDFlash3MaxTreeNodes) {
            main_node_at_depth[dep] = static_cast<int8_t>(n_nodes);
        }
        last_node[best_w] = n_nodes;
        cum_surv[best_w]  = best_gain;
        next_pos[best_w] += 1;
        stem_len[best_w] += 1;
        ++n_nodes;
    }

    int n_active_stems = 0;
    for (int w = 0; w < eff_W; ++w) {
        if (stem_len[w] > 0) ++n_active_stems;
    }
    const bool is_chain = (n_active_stems <= 1);

    // Pack 4-bit/node packed_parents for M <= 16 (exact TreeWY-GDP / run_trunk_tree16_devmask format!)
    uint64_t packed4 = 0ULL;
    if (!is_chain) {
        packed4 = 0xFULL;
        const int n4 = (n_nodes < 16) ? n_nodes : 16;
        for (int i = 1; i < n4; ++i) {
            packed4 |= (static_cast<uint64_t>(node_par[i]) & 0xFULL) << (i * 4);
        }
    }

    // Pack 5-bit/node packed_parents across uint64_t[2] for ALL M <= 24 (12 nodes/word!)
    uint64_t packed5_lo = 0ULL;
    uint64_t packed5_hi = 0ULL;
    if (!is_chain) {
        packed5_lo = 0x1FULL; // root sentinel 0x1F in bits 0..4
        for (int i = 1; i < n_nodes; ++i) {
            const uint64_t pv = static_cast<uint64_t>(node_par[i]) & 0x1FULL;
            if (i < 12) {
                packed5_lo |= pv << (i * 5);
            } else {
                packed5_hi |= pv << ((i - 12) * 5);
            }
        }
    }

    if (d_verify_toks_out != nullptr) {
        for (int i = 0; i < n_nodes; ++i) d_verify_toks_out[i] = node_tok[i];
    }
    if (d_packed_parents_out != nullptr) *d_packed_parents_out = packed4;
    if (d_packed_parents_5bit != nullptr) {
        d_packed_parents_5bit[0] = packed5_lo;
        d_packed_parents_5bit[1] = packed5_hi;
    }
    if (d_anc_masks_24_out != nullptr) {
        for (int i = 0; i < kDFlash3MaxTreeNodes; ++i) d_anc_masks_24_out[i] = node_anc[i];
    }
    if (d_anc_masks_16_out != nullptr) {
        for (int i = 0; i < 16; ++i) d_anc_masks_16_out[i] = static_cast<uint16_t>(node_anc[i] & 0xFFFFu);
    }
    if (d_node_parents_out != nullptr) {
        for (int i = 0; i < kDFlash3MaxTreeNodes; ++i) d_node_parents_out[i] = node_par[i];
    }
    if (d_node_depths_out != nullptr) {
        for (int i = 0; i < kDFlash3MaxTreeNodes; ++i) d_node_depths_out[i] = node_dep[i];
    }
    if (d_meta_out != nullptr) {
        DFlash3MultiStemMeta meta{};
        meta.total_nodes = n_nodes;
        meta.n_stems     = (n_active_stems > 0) ? n_active_stems : 1;
        meta.is_chain    = is_chain ? 1 : 0;
        meta.max_depth   = max_dep;
        for (int w = 0; w < 3; ++w) {
            meta.stem_lens[w]    = stem_len[w];
            meta.stem_fork_nd[w] = stem_fnd[w];
        }
        meta.expected_acc = exp_acc;
        meta._pad         = 0.0f;
        *d_meta_out       = meta;
    }
}

inline void launch_dflash3_build_multistem_tree_v12(
    const int32_t* d_anchor_tok,
    const int32_t* d_beam_toks,
    const float* d_beam_surv,
    const int32_t* d_beam_fork_pos,
    const float* d_beam_root_prior,
    int32_t* d_verify_toks_out,
    uint64_t* d_packed_parents_out,
    uint64_t* d_packed_parents_5bit,
    uint32_t* d_anc_masks_24_out,
    uint16_t* d_anc_masks_16_out,
    int8_t* d_node_parents_out,
    int8_t* d_node_depths_out,
    DFlash3MultiStemMeta* d_meta_out,
    int W,
    int L_beam,
    int M_imm,
    const int32_t* d_M_opt = nullptr,
    int min_main_len = 2,
    float min_branch_gain = 0.08f,
    cudaStream_t stream = nullptr) {
    if (M_imm <= 0 && d_M_opt == nullptr) return;
    dflash3_build_multistem_tree_v12_kernel<<<1, 32, 0, stream>>>(
        d_anchor_tok, d_beam_toks, d_beam_surv, d_beam_fork_pos, d_beam_root_prior,
        d_verify_toks_out, d_packed_parents_out, d_packed_parents_5bit,
        d_anc_masks_24_out, d_anc_masks_16_out, d_node_parents_out, d_node_depths_out,
        d_meta_out, W, L_beam, M_imm, d_M_opt, min_main_len, min_branch_gain);
}

// ===========================================================================
// 13. V12 Front 1 Phase 3: Batched Multi-Slot DFlash2 Kernels (B=2..8, blk=4..8, M=B*blk<=32)
//     Bit-exact parity with C1 B=1 kernels per slot, 100% CUDA-Graph safe, 0 odd-UR descriptors!
// ===========================================================================

// 13a. Batched Noise Block-ID Init: block_ids[b * blk + t] = (t == 0) ? d_anchor_toks[b] : mask_token_id
//      Grid: B, Block: 32 (or rounded up to 32)
__global__ void dflash_init_block_ids_batch_kernel(
    int32_t* __restrict__ block_ids,
    const int32_t* __restrict__ d_anchor_toks,
    int32_t mask_token_id,
    int B,
    int blk) {
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    if (b >= B || t >= blk) return;
    block_ids[b * blk + t] = (t == 0 && d_anchor_toks != nullptr) ? d_anchor_toks[b] : mask_token_id;
}

inline void launch_dflash_init_block_ids_batch(
    int32_t* block_ids,
    const int32_t* d_anchor_toks,
    int32_t mask_token_id,
    int B,
    int blk,
    cudaStream_t stream = nullptr) {
    if (block_ids == nullptr || B <= 0 || blk <= 0) return;
    const int threads = (blk <= 32) ? 32 : ((blk + 31) & ~31);
    dflash_init_block_ids_batch_kernel<<<B, threads, 0, stream>>>(
        block_ids, d_anchor_toks, mask_token_id, B, blk);
}

// 13a-2. Vectorized 128-bit Per-Slot 5-Tap Gather/Scatter between flat [B * blk, row_elems]
//        and persistent pool [kMaxDflashBatchSlots, slot_stride, row_elems].
__global__ void __launch_bounds__(384, 4) dflash_batch_gather_slot_taps_bf16_kernel(
    const __nv_bfloat16* __restrict__ slot_tap_pool,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_sync_lens,
    __nv_bfloat16* __restrict__ dst_flat,
    int B,
    int blk,
    int slot_stride,
    int row_elems) {
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= B * blk) return;
    const int b = idx / blk;
    const int t = idx - b * blk;
    if (d_sync_lens != nullptr && t >= d_sync_lens[b]) return;
    const int slot = (d_batch_slots != nullptr) ? d_batch_slots[b] : b;
    const __nv_bfloat16* src = slot_tap_pool + (static_cast<size_t>(slot) * slot_stride + t) * row_elems;
    __nv_bfloat16* dst = dst_flat + static_cast<size_t>(idx) * row_elems;
    if ((row_elems & 7) == 0) {
        const int vec_n = row_elems >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int i = static_cast<int>(threadIdx.x); i < vec_n; i += static_cast<int>(blockDim.x)) {
            d4[i] = s4[i];
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < row_elems; i += static_cast<int>(blockDim.x)) {
            dst[i] = src[i];
        }
    }
}

__global__ void __launch_bounds__(384, 4) dflash_batch_scatter_slot_taps_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_flat,
    const int32_t* __restrict__ d_batch_slots,
    __nv_bfloat16* __restrict__ slot_tap_pool,
    int B,
    int blk,
    int slot_stride,
    int row_elems) {
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= B * blk) return;
    const int b = idx / blk;
    const int t = idx - b * blk;
    const int slot = (d_batch_slots != nullptr) ? d_batch_slots[b] : b;
    const __nv_bfloat16* src = src_flat + static_cast<size_t>(idx) * row_elems;
    __nv_bfloat16* dst = slot_tap_pool + (static_cast<size_t>(slot) * slot_stride + t) * row_elems;
    if ((row_elems & 7) == 0) {
        const int vec_n = row_elems >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int i = static_cast<int>(threadIdx.x); i < vec_n; i += static_cast<int>(blockDim.x)) {
            d4[i] = s4[i];
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < row_elems; i += static_cast<int>(blockDim.x)) {
            dst[i] = src[i];
        }
    }
}

inline void launch_dflash_batch_gather_slot_taps_bf16(
    const __nv_bfloat16* slot_tap_pool,
    const int32_t* d_batch_slots,
    const int32_t* d_sync_lens,
    __nv_bfloat16* dst_flat,
    int B, int blk, int slot_stride, int row_elems,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || blk <= 0 || row_elems <= 0) return;
    dflash_batch_gather_slot_taps_bf16_kernel<<<B * blk, 384, 0, stream>>>(
        slot_tap_pool, d_batch_slots, d_sync_lens, dst_flat, B, blk, slot_stride, row_elems);
}

inline void launch_dflash_batch_scatter_slot_taps_bf16(
    const __nv_bfloat16* src_flat,
    const int32_t* d_batch_slots,
    __nv_bfloat16* slot_tap_pool,
    int B, int blk, int slot_stride, int row_elems,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || blk <= 0 || row_elems <= 0) return;
    dflash_batch_scatter_slot_taps_bf16_kernel<<<B * blk, 384, 0, stream>>>(
        src_flat, d_batch_slots, slot_tap_pool, B, blk, slot_stride, row_elems);
}

// 13b. Batched FP8 E4M3 Context KV Store with Per-Slot Pointer Tables & Sync-Length Masking
//      kv_in        : [B * T_stride, 2 * kv_dim]
//      k_cache_ptrs : [kMaxDflashBatchSlots] device array of uint8_t* (indexed by physical slot_id)
//      v_cache_ptrs : [kMaxDflashBatchSlots] device array of uint8_t*
//      kv_sc_ptrs   : [kMaxDflashBatchSlots] device array of float2* (.x=k_sc, .y=v_sc)
//      d_batch_slots: [B] physical slot IDs (nullptr -> identity b)
//      d_ingest_pos : [B] starting KV position for each slot's newly accepted tokens
//      d_sync_lens  : [B] valid token count per slot in [0..T_stride] (nullptr -> all T_stride)
//      Grid: dim3(n_kv_heads, T_stride, B), Block: 128
__global__ void __launch_bounds__(128, 6) dflash_ctx_kv_norm_rope_store_fp8_batch_kernel(
    const __nv_bfloat16* __restrict__ kv_in,
    const __nv_bfloat16* __restrict__ k_norm,
    uint8_t* const* __restrict__ k_cache_ptrs,
    uint8_t* const* __restrict__ v_cache_ptrs,
    float2* const* __restrict__ kv_scale_ptrs,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_ingest_pos,
    const int32_t* __restrict__ d_sync_lens,
    int B, int T_stride, int n_kv_heads, int head_dim,
    int ring_size, int cache_cap, int use_rope, float eps, float theta) {

    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int d = static_cast<int>(threadIdx.x);
    if (h >= n_kv_heads || t >= T_stride || b >= B) return;

    const int n_sync_b = (d_sync_lens != nullptr) ? d_sync_lens[b] : T_stride;
    if (t >= n_sync_b) return;

    const int pos = d_ingest_pos[b] + t;
    if (pos < 0) return;
    const int ring_slot = (ring_size > 0)
        ? (((ring_size & (ring_size - 1)) == 0) ? (pos & (ring_size - 1)) : (pos % ring_size))
        : pos;
    if (ring_slot < 0 || ring_slot >= cache_cap) return;

    const int phys_slot = (d_batch_slots != nullptr) ? d_batch_slots[b] : b;
    uint8_t* k_cache_fp8    = k_cache_ptrs[phys_slot];
    uint8_t* v_cache_fp8    = v_cache_ptrs[phys_slot];
    float2*  kv_scale_cache = kv_scale_ptrs[phys_slot];
    if (k_cache_fp8 == nullptr || v_cache_fp8 == nullptr || kv_scale_cache == nullptr) return;

    const int kv_dim = n_kv_heads * head_dim;
    const int flat_t = b * T_stride + t;
    const __nv_bfloat16* row = kv_in + static_cast<size_t>(flat_t) * (2 * kv_dim);
    const bool valid_d = (d < head_dim);
    const float k_raw = valid_d ? __bfloat162float(row[h * head_dim + d]) : 0.0f;
    const float v_f   = valid_d ? __bfloat162float(row[kv_dim + h * head_dim + d]) : 0.0f;

    float ss = k_raw * k_raw;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float s_w[4];
    __shared__ float s_k[128];
    __shared__ float2 s_sc[64];
    __shared__ float s_ka[4];
    __shared__ float s_va[4];
    const int wid = d >> 5;
    const int lane = d & 31;
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float kn = valid_d ? (k_raw * s_w[0] * __bfloat162float(__ldg(k_norm + d))) : 0.0f;
    float k_final = kn;
    if (use_rope) {
        const int half = head_dim >> 1;
        if (valid_d) s_k[d] = kn;
        if (d < half) {
            const float freq = powf(theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
            float s, c;
            sincosf(static_cast<float>(pos) * freq, &s, &c);
            s_sc[d] = make_float2(s, c);
        }
        __syncthreads();
        if (valid_d) {
            const int i = (d < half) ? d : (d - half);
            const float2 sc = s_sc[i];
            if (d < half) {
                k_final = fmaf(kn, sc.y, -s_k[d + half] * sc.x);
            } else {
                k_final = fmaf(kn, sc.y,  s_k[i] * sc.x);
            }
        }
    }

    float k_am = valid_d ? fabsf(k_final) : 0.0f;
    float v_am = valid_d ? fabsf(v_f) : 0.0f;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int off = 16; off > 0; off >>= 1) {
        k_am = fmaxf(k_am, __shfl_down_sync(0xffffffffu, k_am, off));
        v_am = fmaxf(v_am, __shfl_down_sync(0xffffffffu, v_am, off));
    }
    if (lane == 0) {
        s_ka[wid] = k_am;
        s_va[wid] = v_am;
    }
    __syncthreads();
    if (wid == 0) {
        float ka = (lane < 4) ? s_ka[lane] : 0.0f;
        float va = (lane < 4) ? s_va[lane] : 0.0f;
        ka = fmaxf(ka, __shfl_down_sync(0xffffffffu, ka, 2));
        ka = fmaxf(ka, __shfl_down_sync(0xffffffffu, ka, 1));
        va = fmaxf(va, __shfl_down_sync(0xffffffffu, va, 2));
        va = fmaxf(va, __shfl_down_sync(0xffffffffu, va, 1));
        if (lane == 0) {
            const float k_sc = (ka > 1e-12f) ? (ka * (1.0f / 448.0f)) : 1.0f;
            const float v_sc = (va > 1e-12f) ? (va * (1.0f / 448.0f)) : 1.0f;
            s_ka[0] = (ka > 1e-12f) ? (448.0f / ka) : 0.0f;
            s_va[0] = (va > 1e-12f) ? (448.0f / va) : 0.0f;
            kv_scale_cache[static_cast<size_t>(ring_slot) * n_kv_heads + h] = make_float2(k_sc, v_sc);
        }
    }
    __syncthreads();

    if (valid_d) {
        const float k_inv = s_ka[0];
        const float v_inv = s_va[0];
        const uint8_t k_q = static_cast<uint8_t>(__nv_cvt_float_to_fp8(k_final * k_inv, __NV_SATFINITE, __NV_E4M3));
        const uint8_t v_q = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v_f * v_inv, __NV_SATFINITE, __NV_E4M3));
        k_cache_fp8[static_cast<size_t>(ring_slot) * kv_dim + h * head_dim + d] = k_q;
        v_cache_fp8[static_cast<size_t>(ring_slot) * kv_dim + h * head_dim + d] = v_q;
    }
}

inline void launch_dflash_ctx_kv_norm_rope_store_fp8_batch(
    const __nv_bfloat16* kv_in,
    const __nv_bfloat16* k_norm,
    uint8_t* const* k_cache_ptrs,
    uint8_t* const* v_cache_ptrs,
    float2* const* kv_scale_ptrs,
    const int32_t* d_batch_slots,
    const int32_t* d_ingest_pos,
    const int32_t* d_sync_lens,
    int B, int T_stride, int n_kv_heads, int head_dim,
    int ring_size, int cache_cap, int use_rope, float eps, float theta,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || T_stride <= 0 || n_kv_heads <= 0) return;
    dflash_ctx_kv_norm_rope_store_fp8_batch_kernel<<<dim3(n_kv_heads, T_stride, B), 128, 0, stream>>>(
        kv_in, k_norm, k_cache_ptrs, v_cache_ptrs, kv_scale_ptrs,
        d_batch_slots, d_ingest_pos, d_sync_lens,
        B, T_stride, n_kv_heads, head_dim,
        ring_size, cache_cap, use_rope, eps, theta);
}

// 13c. Batched GroupedDynamicCausalConv (per-slot over [0..blk-1], NEVER crosses slot boundaries!)
//      Grid: dim3(blk, B) for vec8 (384 threads), dim3((D+255)/256, blk, B) for scalar fallback.
__global__ void __launch_bounds__(256, 4) dflash_grouped_dynamic_conv_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    int B, int blk, int D, int K, int group_size, int side) {

    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (b >= B || t >= blk || c >= D) return;

    const int G = (group_size == 16) ? (D >> 4) : (D / group_size);
    const int g = (group_size == 16) ? (c >> 4) : (c / group_size);
    const int dyn_stride = 2 * K * G;
    const size_t slot_row0 = static_cast<size_t>(b) * blk;
    const __nv_bfloat16* hidden_slot = hidden + slot_row0 * D;
    const __nv_bfloat16* dyn_row = dyn + (slot_row0 + t) * dyn_stride + side * K * G;
    const __nv_bfloat16* base_side = base + static_cast<size_t>(side) * K * D;

    float acc = 0.0f;
    const int max_off = (t + 1 < K) ? (t + 1) : K;
    if (K == 2) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int off = 0; off < 2; ++off) {
            if (off < max_off) {
                const float val = __bfloat162float(hidden_slot[static_cast<size_t>(t - off) * D + c]);
                const float bk  = __bfloat162float(__ldg(base_side + static_cast<size_t>(off) * D + c));
                const float dk  = __bfloat162float(dyn_row[off * G + g]);
                acc = fmaf(bk + dk, val, acc);
            }
        }
    } else if (K == 4) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int off = 0; off < 4; ++off) {
            if (off < max_off) {
                const float val = __bfloat162float(hidden_slot[static_cast<size_t>(t - off) * D + c]);
                const float bk  = __bfloat162float(__ldg(base_side + static_cast<size_t>(off) * D + c));
                const float dk  = __bfloat162float(dyn_row[off * G + g]);
                acc = fmaf(bk + dk, val, acc);
            }
        }
    } else {
        for (int off = 0; off < max_off; ++off) {
            const float val = __bfloat162float(hidden_slot[static_cast<size_t>(t - off) * D + c]);
            const float bk  = __bfloat162float(__ldg(base_side + static_cast<size_t>(off) * D + c));
            const float dk  = __bfloat162float(dyn_row[off * G + g]);
            acc = fmaf(bk + dk, val, acc);
        }
    }
    out[(slot_row0 + t) * D + c] = __float2bfloat16(acc);
}

template <bool RESIDUAL_ADD>
__global__ void __launch_bounds__(384, 4) dflash_grouped_dynamic_conv_vec8_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    int B, int blk, int D, int K, int group_size, int side) {

    const int t = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B || t >= blk) return;

    const int vec_d = D >> 3;
    const int G = (group_size == 16) ? (D >> 4) : (D / group_size);
    const int dyn_stride = 2 * K * G;
    const size_t slot_row0 = static_cast<size_t>(b) * blk;
    const __nv_bfloat16* hidden_slot = hidden + slot_row0 * D;
    const __nv_bfloat16* dyn_row = dyn + (slot_row0 + t) * dyn_stride + side * K * G;
    const __nv_bfloat16* base_side = base + static_cast<size_t>(side) * K * D;
    const int max_off = (t + 1 < K) ? (t + 1) : K;

    for (int idx = static_cast<int>(threadIdx.x); idx < vec_d; idx += static_cast<int>(blockDim.x)) {
        const int g = (group_size == 16) ? (idx >> 1) : ((idx << 3) / group_size);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        auto accum_off = [&](int off) {
            const float dk = __bfloat162float(dyn_row[off * G + g]);
            const uint4 hv = reinterpret_cast<const uint4*>(hidden_slot + static_cast<size_t>(t - off) * D)[idx];
            const uint4 bv = __ldg(reinterpret_cast<const uint4*>(base_side + static_cast<size_t>(off) * D) + idx);
            const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
            const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
            const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
            const float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
            const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
            const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
            const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
            const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
            a0 = fmaf(b0.x + dk, h0.x, a0); a1 = fmaf(b0.y + dk, h0.y, a1);
            a2 = fmaf(b1.x + dk, h1.x, a2); a3 = fmaf(b1.y + dk, h1.y, a3);
            a4 = fmaf(b2.x + dk, h2.x, a4); a5 = fmaf(b2.y + dk, h2.y, a5);
            a6 = fmaf(b3.x + dk, h3.x, a6); a7 = fmaf(b3.y + dk, h3.y, a7);
        };

        if (K == 2) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int off = 0; off < 2; ++off) {
                if (off < max_off) accum_off(off);
            }
        } else if (K == 4) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int off = 0; off < 4; ++off) {
                if (off < max_off) accum_off(off);
            }
        } else {
            for (int off = 0; off < max_off; ++off) accum_off(off);
        }

        __nv_bfloat162 c0 = __floats2bfloat162_rn(a0, a1);
        __nv_bfloat162 c1 = __floats2bfloat162_rn(a2, a3);
        __nv_bfloat162 c2 = __floats2bfloat162_rn(a4, a5);
        __nv_bfloat162 c3 = __floats2bfloat162_rn(a6, a7);

        uint4* o4 = reinterpret_cast<uint4*>(out + (slot_row0 + t) * D) + idx;
        if constexpr (RESIDUAL_ADD) {
            const uint4 rv = *o4;
            const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
            const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
            const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z));
            const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w));
            const float2 f0 = __bfloat1622float2(c0);
            const float2 f1 = __bfloat1622float2(c1);
            const float2 f2 = __bfloat1622float2(c2);
            const float2 f3 = __bfloat1622float2(c3);
            c0 = __floats2bfloat162_rn(r0.x + f0.x, r0.y + f0.y);
            c1 = __floats2bfloat162_rn(r1.x + f1.x, r1.y + f1.y);
            c2 = __floats2bfloat162_rn(r2.x + f2.x, r2.y + f2.y);
            c3 = __floats2bfloat162_rn(r3.x + f3.x, r3.y + f3.y);
        }
        uint4 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&c0);
        ov.y = *reinterpret_cast<const uint32_t*>(&c1);
        ov.z = *reinterpret_cast<const uint32_t*>(&c2);
        ov.w = *reinterpret_cast<const uint32_t*>(&c3);
        *o4 = ov;
    }
}

inline void launch_dflash_grouped_dynamic_conv_vec8_bf16_batch(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* dyn,
    const __nv_bfloat16* base,
    __nv_bfloat16* out,
    int B, int blk, int D, int K, int group_size, int side,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || blk <= 0 || D <= 0) return;
    if ((D & 7) == 0 && (group_size & 7) == 0) {
        dflash_grouped_dynamic_conv_vec8_bf16_batch_kernel<false><<<dim3(blk, B), 384, 0, stream>>>(
            hidden, dyn, base, out, B, blk, D, K, group_size, side);
    } else {
        dflash_grouped_dynamic_conv_bf16_batch_kernel<<<dim3((D + 255) / 256, blk, B), 256, 0, stream>>>(
            hidden, dyn, base, out, B, blk, D, K, group_size, side);
    }
}

inline void launch_dflash_grouped_dynamic_conv_add_vec8_bf16_batch(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* dyn,
    const __nv_bfloat16* base,
    __nv_bfloat16* residual_dst,
    __nv_bfloat16* scratch_fallback,
    int B, int blk, int D, int K, int group_size, int side,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || blk <= 0 || D <= 0) return;
    if ((D & 7) == 0 && (group_size & 7) == 0) {
        dflash_grouped_dynamic_conv_vec8_bf16_batch_kernel<true><<<dim3(blk, B), 384, 0, stream>>>(
            hidden, dyn, base, residual_dst, B, blk, D, K, group_size, side);
    } else {
        dflash_grouped_dynamic_conv_bf16_batch_kernel<<<dim3((D + 255) / 256, blk, B), 256, 0, stream>>>(
            hidden, dyn, base, scratch_fallback, B, blk, D, K, group_size, side);
        const int total = B * blk * D;
        dflash_residual_add_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            residual_dst, scratch_fallback, total);
    }
}

// 13d. Batched Noise QKV RMSNorm + Per-Slot Half-Split RoPE (pos = d_ctx_lens[b] + local_pos)
//      Grid: dim3(n_q_heads + n_kv_heads, blk, B), Block: 128
__global__ void __launch_bounds__(128, 6) dflash_noise_qkv_norm_rope_batch_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const int32_t* __restrict__ d_ctx_lens,
    int B, int blk, int n_q_heads, int n_kv_heads, int head_dim,
    int use_rope, float eps, float theta, int pos_delta = 0) {

    const int blk_h   = static_cast<int>(blockIdx.x);
    const int local_t = static_cast<int>(blockIdx.y);
    const int b       = static_cast<int>(blockIdx.z);
    const int d       = static_cast<int>(threadIdx.x);
    // Block-uniform early exit only; d >= head_dim must still join every barrier/shuffle.
    if (b >= B || local_t >= blk) return;

    const int q_dim  = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int stride = q_dim + 2 * kv_dim;
    const int flat_row = b * blk + local_t;
    const int pos = d_ctx_lens[b] + pos_delta + local_t;

    const __nv_bfloat16* row = qkv_in + static_cast<size_t>(flat_row) * stride;
    const bool is_q = (blk_h < n_q_heads);
    const int h = is_q ? blk_h : (blk_h - n_q_heads);
    const bool valid_d = (d < head_dim);

    const float raw = valid_d
        ? __bfloat162float(is_q ? row[h * head_dim + d] : row[q_dim + h * head_dim + d])
        : 0.0f;
    const __nv_bfloat16* norm_w = is_q ? q_norm : k_norm;

    float ss = raw * raw;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float s_w[4];
    __shared__ float s_x[128];
    __shared__ float2 s_sc[64];
    const int wid = d >> 5;
    const int lane = d & 31;
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float xn = valid_d ? (raw * s_w[0] * __bfloat162float(__ldg(norm_w + d))) : 0.0f;
    float x_final = xn;
    if (use_rope) {
        const int half = head_dim >> 1;
        if (valid_d) s_x[d] = xn;
        if (d < half) {
            const float freq = powf(theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
            float s, c;
            sincosf(static_cast<float>(pos) * freq, &s, &c);
            s_sc[d] = make_float2(s, c);
        }
        __syncthreads();
        if (valid_d) {
            const int i = (d < half) ? d : (d - half);
            const float2 sc = s_sc[i];
            if (d < half) {
                x_final = fmaf(xn, sc.y, -s_x[d + half] * sc.x);
            } else {
                x_final = fmaf(xn, sc.y,  s_x[i] * sc.x);
            }
        }
    }

    if (valid_d) {
        if (is_q) {
            q_out[static_cast<size_t>(flat_row) * q_dim + h * head_dim + d] = __float2bfloat16(x_final);
        } else {
            k_out[static_cast<size_t>(flat_row) * kv_dim + h * head_dim + d] = __float2bfloat16(x_final);
            v_out[static_cast<size_t>(flat_row) * kv_dim + h * head_dim + d] = row[q_dim + kv_dim + h * head_dim + d];
        }
    }
}

inline void launch_dflash_noise_qkv_norm_rope_batch(
    const __nv_bfloat16* qkv_in,
    const __nv_bfloat16* q_norm,
    const __nv_bfloat16* k_norm,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    const int32_t* d_ctx_lens,
    int B, int blk, int n_q_heads, int n_kv_heads, int head_dim,
    int use_rope, float eps, float theta, int pos_delta = 0,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || blk <= 0 || n_q_heads <= 0 || n_kv_heads <= 0) return;
    dflash_noise_qkv_norm_rope_batch_kernel<<<dim3(n_q_heads + n_kv_heads, blk, B), 128, 0, stream>>>(
        qkv_in, q_norm, k_norm, q_out, k_out, v_out,
        d_ctx_lens, B, blk, n_q_heads, n_kv_heads, head_dim,
        use_rope, eps, theta, pos_delta);
}

// 13e. Batched FP8 Cached-KV Non-Causal/Causal GQA Attention across B slots
//      Reads slot `phys_slot = d_batch_slots[b]`'s FP8 KV cache [kv_start..ctx_len[b]-1]
//      + slot `b`'s local noise block [0..blk-1] (bit-exact with C1 launch_dflash_gqa_attn_fp8!).
__global__ void __launch_bounds__(128, 4) dflash_gqa_attn_fp8_batch_kernel(
    const __nv_bfloat16* __restrict__ q,
    uint8_t* const* __restrict__ k_cache_ptrs,
    uint8_t* const* __restrict__ v_cache_ptrs,
    float2* const* __restrict__ kv_scale_ptrs,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_ctx_lens,
    const int32_t* __restrict__ d_ctx_starts,
    int B, int blk, int n_q_heads, int n_kv_heads, int head_dim,
    int ring_size, int window,
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0) {

    const int h       = static_cast<int>(blockIdx.x);
    const int local_t = static_cast<int>(blockIdx.y);
    const int b       = static_cast<int>(blockIdx.z);
    if (h >= n_q_heads || local_t >= blk || b >= B) return;

    const int phys_slot = (d_batch_slots != nullptr) ? d_batch_slots[b] : b;
    const uint8_t* k_cache_fp8    = k_cache_ptrs[phys_slot];
    const uint8_t* v_cache_fp8    = v_cache_ptrs[phys_slot];
    const float2*  kv_scale_cache = kv_scale_ptrs[phys_slot];

    const int kvh    = h / (n_q_heads / n_kv_heads);
    const int q_dim  = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    int ctx_len = d_ctx_lens[b] + ctx_delta;
    if (ctx_len < 0) ctx_len = 0;
    if (ring_size <= 0 && cache_cap > 0 && ctx_len > cache_cap) ctx_len = cache_cap;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    int kv_start = (d_ctx_starts != nullptr) ? d_ctx_starts[b] : 0;
    if (kv_start < 0) kv_start = 0;
    if (window > 0) {
        const int min_pos = (ctx_len + local_t) - window + 1;
        if (min_pos > kv_start) kv_start = min_pos;
    }
    if (ring_size > 0) {
        const int ring_min = ctx_len - ring_size;
        if (ring_min > kv_start) kv_start = ring_min;
    }
    if (kv_start > ctx_len) kv_start = ctx_len;
    const int n_ctx   = (k_cache_fp8 != nullptr) ? (ctx_len - kv_start) : 0;
    const int n_noise = is_causal ? (local_t + 1) : blk;

    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d0   = lane * 4;

    const int flat_row = b * blk + local_t;
    const __nv_bfloat16* q_ptr = q + static_cast<size_t>(flat_row) * q_dim + h * head_dim + d0;
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_ptr));
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
    const float q0 = q01.x * scale;
    const float q1 = q01.y * scale;
    const float q2 = q23.x * scale;
    const float q3 = q23.y * scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const size_t kvh_off = static_cast<size_t>(kvh) * head_dim + d0;
    const bool ring_pow2 = (ring_size > 0) && ((ring_size & (ring_size - 1)) == 0);
    const int  ring_mask = ring_size - 1;
    const bool ring_safe = (cache_cap <= 0 || ring_size <= cache_cap);

    auto attend_kv_fp8 = [&](uint32_t kv, uint32_t vv, float2 sc) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        dflash_fp8x4_to_f32x4(kv, k0, k1, k2, k3);
        dflash_fp8x4_to_f32x4(vv, v0, v1, v2, v3);
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= sc.x;
        const float new_max = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(dot - new_max);
        const float pv = p * sc.y;
        l_sum = fmaf(l_sum, alpha, p);
        o0 = fmaf(o0, alpha, pv * v0);
        o1 = fmaf(o1, alpha, pv * v1);
        o2 = fmaf(o2, alpha, pv * v2);
        o3 = fmaf(o3, alpha, pv * v3);
        m_max = new_max;
    };

    auto attend_kv_bf16 = [&](const uint2& kv, const uint2& vv) {
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
        float dot = fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y)));
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float new_max = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(dot - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        o0 = fmaf(o0, alpha, p * v01.x);
        o1 = fmaf(o1, alpha, p * v01.y);
        o2 = fmaf(o2, alpha, p * v23.x);
        o3 = fmaf(o3, alpha, p * v23.y);
        m_max = new_max;
    };

    auto ctx_slot = [&](int idx) -> int {
        const int pos = kv_start + idx;
        if (ring_pow2) return pos & ring_mask;
        if (ring_size > 0) return pos % ring_size;
        return pos;
    };

    if (wid < n_ctx) {
        if (ring_safe) {
            int s_cur = ctx_slot(wid);
            size_t off_cur = static_cast<size_t>(s_cur) * kv_dim + kvh_off;
            uint32_t kv_cur = __ldg(reinterpret_cast<const uint32_t*>(k_cache_fp8 + off_cur));
            uint32_t vv_cur = __ldg(reinterpret_cast<const uint32_t*>(v_cache_fp8 + off_cur));
            float2   sc_cur = __ldg(kv_scale_cache + static_cast<size_t>(s_cur) * n_kv_heads + kvh);
            for (int idx = wid; idx < n_ctx; idx += 4) {
                uint32_t kv_nxt = 0u, vv_nxt = 0u;
                float2   sc_nxt = make_float2(1.0f, 1.0f);
                if (idx + 4 < n_ctx) {
                    const int s_nxt = ctx_slot(idx + 4);
                    const size_t off_nxt = static_cast<size_t>(s_nxt) * kv_dim + kvh_off;
                    kv_nxt = __ldg(reinterpret_cast<const uint32_t*>(k_cache_fp8 + off_nxt));
                    vv_nxt = __ldg(reinterpret_cast<const uint32_t*>(v_cache_fp8 + off_nxt));
                    sc_nxt = __ldg(kv_scale_cache + static_cast<size_t>(s_nxt) * n_kv_heads + kvh);
                }
                attend_kv_fp8(kv_cur, vv_cur, sc_cur);
                kv_cur = kv_nxt;
                vv_cur = vv_nxt;
                sc_cur = sc_nxt;
            }
        } else {
            for (int idx = wid; idx < n_ctx; idx += 4) {
                const int slot = ctx_slot(idx);
                if (slot < 0 || slot >= cache_cap) continue;
                const size_t cache_off = static_cast<size_t>(slot) * kv_dim + kvh_off;
                attend_kv_fp8(
                    __ldg(reinterpret_cast<const uint32_t*>(k_cache_fp8 + cache_off)),
                    __ldg(reinterpret_cast<const uint32_t*>(v_cache_fp8 + cache_off)),
                    __ldg(kv_scale_cache + static_cast<size_t>(slot) * n_kv_heads + kvh));
            }
        }
    }

    const __nv_bfloat16* k_noise_slot = k_noise + static_cast<size_t>(b) * blk * kv_dim;
    const __nv_bfloat16* v_noise_slot = v_noise + static_cast<size_t>(b) * blk * kv_dim;
    for (int j = wid; j < n_noise; j += 4) {
        const size_t noise_off = static_cast<size_t>(j) * kv_dim + kvh_off;
        attend_kv_bf16(__ldg(reinterpret_cast<const uint2*>(k_noise_slot + noise_off)),
                       __ldg(reinterpret_cast<const uint2*>(v_noise_slot + noise_off)));
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0] = o0;
    s_o[wid][d0 + 1] = o1;
    s_o[wid][d0 + 2] = o2;
    s_o[wid][d0 + 3] = o3;
    __syncthreads();

    if (wid == 0) {
        const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - gm) : 0.0f;
        const float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - gm) : 0.0f;
        const float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - gm) : 0.0f;
        const float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - gm) : 0.0f;
        const float gl = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        const float inv_l = (gl > 0.0f) ? __frcp_rn(gl) : 0.0f;
        float r_out[4];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int k = 0; k < 4; ++k) {
            r_out[k] = (s_o[0][d0 + k] * w0 + s_o[1][d0 + k] * w1 +
                        s_o[2][d0 + k] * w2 + s_o[3][d0 + k] * w3) * inv_l;
        }
        uint2 ov;
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(r_out[0], r_out[1]);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(r_out[2], r_out[3]);
        ov.x = *reinterpret_cast<const uint32_t*>(&b01);
        ov.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(out + static_cast<size_t>(flat_row) * q_dim + h * head_dim + d0) = ov;
    }
}

__global__ void __launch_bounds__(256, 3) dflash_gqa_attn_grouped3_fp8_batch_kernel(
    const __nv_bfloat16* __restrict__ q,
    uint8_t* const* __restrict__ k_cache_ptrs,
    uint8_t* const* __restrict__ v_cache_ptrs,
    float2* const* __restrict__ kv_scale_ptrs,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_ctx_lens,
    const int32_t* __restrict__ d_ctx_starts,
    int B, int blk, int n_q_heads, int n_kv_heads,
    int ring_size, int window,
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0) {

    const int qg      = static_cast<int>(blockIdx.x);
    const int local_t = static_cast<int>(blockIdx.y);
    const int b       = static_cast<int>(blockIdx.z);
    const int n_qg    = n_q_heads / 3;
    if (qg >= n_qg || local_t >= blk || b >= B) return;

    const int phys_slot = (d_batch_slots != nullptr) ? d_batch_slots[b] : b;
    const uint8_t* k_cache_fp8    = k_cache_ptrs[phys_slot];
    const uint8_t* v_cache_fp8    = v_cache_ptrs[phys_slot];
    const float2*  kv_scale_cache = kv_scale_ptrs[phys_slot];

    constexpr int kHeadDim = 128;
    const int h_base  = qg * 3;
    const int ratio   = n_q_heads / n_kv_heads;
    const int kvh     = h_base / ratio;
    const int q_dim   = n_q_heads * kHeadDim;
    const int kv_dim  = n_kv_heads * kHeadDim;

    int ctx_len = d_ctx_lens[b] + ctx_delta;
    if (ctx_len < 0) ctx_len = 0;
    if (ring_size <= 0 && cache_cap > 0 && ctx_len > cache_cap) ctx_len = cache_cap;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    int kv_start = (d_ctx_starts != nullptr) ? d_ctx_starts[b] : 0;
    if (kv_start < 0) kv_start = 0;
    if (window > 0) {
        const int min_pos = (ctx_len + local_t) - window + 1;
        if (min_pos > kv_start) kv_start = min_pos;
    }
    if (ring_size > 0) {
        const int ring_min = ctx_len - ring_size;
        if (ring_min > kv_start) kv_start = ring_min;
    }
    if (kv_start > ctx_len) kv_start = ctx_len;
    const int n_ctx   = (k_cache_fp8 != nullptr) ? (ctx_len - kv_start) : 0;
    const int n_noise = is_causal ? (local_t + 1) : blk;

    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d0   = lane << 2;

    float q0[3], q1[3], q2[3], q3[3];
    float m_max[3] = {-1e30f, -1e30f, -1e30f};
    float l_sum[3] = {0.0f, 0.0f, 0.0f};
    float o0[3] = {0.0f, 0.0f, 0.0f};
    float o1[3] = {0.0f, 0.0f, 0.0f};
    float o2[3] = {0.0f, 0.0f, 0.0f};
    float o3[3] = {0.0f, 0.0f, 0.0f};

    const int flat_row = b * blk + local_t;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int g = 0; g < 3; ++g) {
        const __nv_bfloat16* q_ptr = q + static_cast<size_t>(flat_row) * q_dim + (h_base + g) * kHeadDim + d0;
        const uint2 qv   = __ldg(reinterpret_cast<const uint2*>(q_ptr));
        const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
        const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
        q0[g] = q01.x * scale;
        q1[g] = q01.y * scale;
        q2[g] = q23.x * scale;
        q3[g] = q23.y * scale;
    }

    const size_t kvh_off = static_cast<size_t>(kvh) * kHeadDim + d0;
    const bool ring_pow2 = (ring_size > 0) && ((ring_size & (ring_size - 1)) == 0);
    const int  ring_mask = ring_size - 1;
    const bool ring_safe = (cache_cap <= 0 || ring_size <= cache_cap);

    auto attend_kv3_fp8 = [&](uint32_t kv, uint32_t vv, float2 sc) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        dflash_fp8x4_to_f32x4(kv, k0, k1, k2, k3);
        dflash_fp8x4_to_f32x4(vv, v0, v1, v2, v3);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int g = 0; g < 3; ++g) {
            float dot = fmaf(q0[g], k0, fmaf(q1[g], k1, fmaf(q2[g], k2, q3[g] * k3)));
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            dot *= sc.x;
            const float new_max = fmaxf(m_max[g], dot);
            const float alpha   = __expf(m_max[g] - new_max);
            const float p       = __expf(dot - new_max);
            const float pv      = p * sc.y;
            l_sum[g] = fmaf(l_sum[g], alpha, p);
            o0[g]    = fmaf(o0[g], alpha, pv * v0);
            o1[g]    = fmaf(o1[g], alpha, pv * v1);
            o2[g]    = fmaf(o2[g], alpha, pv * v2);
            o3[g]    = fmaf(o3[g], alpha, pv * v3);
            m_max[g] = new_max;
        }
    };

    auto attend_kv3_bf16 = [&](const uint2& kv, const uint2& vv) {
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int g = 0; g < 3; ++g) {
            float dot = fmaf(q0[g], k01.x, fmaf(q1[g], k01.y, fmaf(q2[g], k23.x, q3[g] * k23.y)));
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            const float new_max = fmaxf(m_max[g], dot);
            const float alpha   = __expf(m_max[g] - new_max);
            const float p       = __expf(dot - new_max);
            l_sum[g] = fmaf(l_sum[g], alpha, p);
            o0[g]    = fmaf(o0[g], alpha, p * v01.x);
            o1[g]    = fmaf(o1[g], alpha, p * v01.y);
            o2[g]    = fmaf(o2[g], alpha, p * v23.x);
            o3[g]    = fmaf(o3[g], alpha, p * v23.y);
            m_max[g] = new_max;
        }
    };

    auto ctx_slot = [&](int idx) -> int {
        const int pos = kv_start + idx;
        if (ring_pow2) return pos & ring_mask;
        if (ring_size > 0) return pos % ring_size;
        return pos;
    };

    if (wid < n_ctx) {
        if (ring_safe) {
            int s_cur = ctx_slot(wid);
            size_t off_cur = static_cast<size_t>(s_cur) * kv_dim + kvh_off;
            uint32_t kv_cur = __ldg(reinterpret_cast<const uint32_t*>(k_cache_fp8 + off_cur));
            uint32_t vv_cur = __ldg(reinterpret_cast<const uint32_t*>(v_cache_fp8 + off_cur));
            float2   sc_cur = __ldg(kv_scale_cache + static_cast<size_t>(s_cur) * n_kv_heads + kvh);
            for (int idx = wid; idx < n_ctx; idx += 8) {
                uint32_t kv_nxt = 0u, vv_nxt = 0u;
                float2   sc_nxt = make_float2(1.0f, 1.0f);
                if (idx + 8 < n_ctx) {
                    const int s_nxt = ctx_slot(idx + 8);
                    const size_t off_nxt = static_cast<size_t>(s_nxt) * kv_dim + kvh_off;
                    kv_nxt = __ldg(reinterpret_cast<const uint32_t*>(k_cache_fp8 + off_nxt));
                    vv_nxt = __ldg(reinterpret_cast<const uint32_t*>(v_cache_fp8 + off_nxt));
                    sc_nxt = __ldg(kv_scale_cache + static_cast<size_t>(s_nxt) * n_kv_heads + kvh);
                }
                attend_kv3_fp8(kv_cur, vv_cur, sc_cur);
                kv_cur = kv_nxt;
                vv_cur = vv_nxt;
                sc_cur = sc_nxt;
            }
        } else {
            for (int idx = wid; idx < n_ctx; idx += 8) {
                const int slot = ctx_slot(idx);
                if (slot < 0 || slot >= cache_cap) continue;
                const size_t cache_off = static_cast<size_t>(slot) * kv_dim + kvh_off;
                attend_kv3_fp8(
                    __ldg(reinterpret_cast<const uint32_t*>(k_cache_fp8 + cache_off)),
                    __ldg(reinterpret_cast<const uint32_t*>(v_cache_fp8 + cache_off)),
                    __ldg(kv_scale_cache + static_cast<size_t>(slot) * n_kv_heads + kvh));
            }
        }
    }

    const __nv_bfloat16* k_noise_slot = k_noise + static_cast<size_t>(b) * blk * kv_dim;
    const __nv_bfloat16* v_noise_slot = v_noise + static_cast<size_t>(b) * blk * kv_dim;
    for (int j = wid; j < n_noise; j += 8) {
        const size_t noise_off = static_cast<size_t>(j) * kv_dim + kvh_off;
        attend_kv3_bf16(__ldg(reinterpret_cast<const uint2*>(k_noise_slot + noise_off)),
                        __ldg(reinterpret_cast<const uint2*>(v_noise_slot + noise_off)));
    }

    __shared__ float s_m[3][8];
    __shared__ float s_l[3][8];
    __shared__ float s_o[3][8][128];

#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int g = 0; g < 3; ++g) {
        if (lane == 0) {
            s_m[g][wid] = m_max[g];
            s_l[g][wid] = l_sum[g];
        }
        s_o[g][wid][d0 + 0] = o0[g];
        s_o[g][wid][d0 + 1] = o1[g];
        s_o[g][wid][d0 + 2] = o2[g];
        s_o[g][wid][d0 + 3] = o3[g];
    }
    __syncthreads();

    if (wid < 3) {
        const int g = wid;
        float gm = s_m[g][0];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_m[g][w]);

        float ww[8];
        float gl = 0.0f;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int w = 0; w < 8; ++w) {
            const float sl = s_l[g][w];
            ww[w] = (sl > 0.0f) ? __expf(s_m[g][w] - gm) : 0.0f;
            gl = fmaf(sl, ww[w], gl);
        }
        const float inv_l = (gl > 0.0f) ? __frcp_rn(gl) : 0.0f;

        float r_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int w = 0; w < 8; ++w) {
            const float w_s = ww[w];
            r_out[0] = fmaf(s_o[g][w][d0 + 0], w_s, r_out[0]);
            r_out[1] = fmaf(s_o[g][w][d0 + 1], w_s, r_out[1]);
            r_out[2] = fmaf(s_o[g][w][d0 + 2], w_s, r_out[2]);
            r_out[3] = fmaf(s_o[g][w][d0 + 3], w_s, r_out[3]);
        }
        uint2 ov;
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(r_out[0] * inv_l, r_out[1] * inv_l);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(r_out[2] * inv_l, r_out[3] * inv_l);
        ov.x = *reinterpret_cast<const uint32_t*>(&b01);
        ov.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(out + static_cast<size_t>(flat_row) * q_dim + (h_base + g) * kHeadDim + d0) = ov;
    }
}

inline void launch_dflash_gqa_attn_fp8_batch(
    const __nv_bfloat16* q,
    uint8_t* const* k_cache_ptrs,
    uint8_t* const* v_cache_ptrs,
    float2* const* kv_scale_ptrs,
    const __nv_bfloat16* k_noise,
    const __nv_bfloat16* v_noise,
    __nv_bfloat16* out,
    const int32_t* d_batch_slots,
    const int32_t* d_ctx_lens,
    const int32_t* d_ctx_starts,
    int B, int blk, int n_q_heads, int n_kv_heads, int head_dim,
    int ring_size, int window,
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || blk <= 0 || n_q_heads <= 0 || n_kv_heads <= 0) return;
    if (head_dim == 128 && (n_q_heads % n_kv_heads) == 0 && ((n_q_heads / n_kv_heads) % 3) == 0) {
        dflash_gqa_attn_grouped3_fp8_batch_kernel<<<dim3(n_q_heads / 3, blk, B), 256, 0, stream>>>(
            q, k_cache_ptrs, v_cache_ptrs, kv_scale_ptrs, k_noise, v_noise, out,
            d_batch_slots, d_ctx_lens, d_ctx_starts,
            B, blk, n_q_heads, n_kv_heads,
            ring_size, window, ctx_delta, cache_cap, is_causal);
    } else {
        dflash_gqa_attn_fp8_batch_kernel<<<dim3(n_q_heads, blk, B), 128, 0, stream>>>(
            q, k_cache_ptrs, v_cache_ptrs, kv_scale_ptrs, k_noise, v_noise, out,
            d_batch_slots, d_ctx_lens, d_ctx_starts,
            B, blk, n_q_heads, n_kv_heads, head_dim,
            ring_size, window, ctx_delta, cache_cap, is_causal);
    }
}

// 13f. Fused Final RMSNorm Skipping Anchor Rows (t == 0) Across B Slots
//      Reads h[b * blk + (p + 1)] -> writes out[b * (blk - 1) + p] for b=0..B-1, p=0..blk-2.
//      Grid: B * (blk - 1), Block: 384 (or 256)
__global__ void dflash_rmsnorm_skip_anchor_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int B, int blk, int D, float eps) {

    const int m_per = blk - 1;
    const int m = static_cast<int>(blockIdx.x);
    if (m_per <= 0 || m >= B * m_per) return;
    const int b = m / m_per;
    const int p = m - b * m_per;
    const int src_row = b * blk + (p + 1);

    const __nv_bfloat16* xr = x + static_cast<size_t>(src_row) * D;
    __nv_bfloat16* orow = out + static_cast<size_t>(m) * D;

    const int tid   = static_cast<int>(threadIdx.x);
    const int bdim  = static_cast<int>(blockDim.x);
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int nwarp = bdim >> 5;
    __shared__ float s_warp[32];

    auto reduce_inv_rms = [&](float ss) -> float {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
        if (lane == 0) s_warp[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < nwarp) ? s_warp[lane] : 0.0f;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) s_warp[0] = rsqrtf(v / static_cast<float>(D) + eps);
        }
        __syncthreads();
        return s_warp[0];
    };

    if ((D & 7) == 0) {
        const int vec_d = D >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        uint4*       o4 = reinterpret_cast<uint4*>(orow);

        auto sum_sq_u4 = [](const uint4& xv, float ss) -> float {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, ss));
            ss = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss));
            ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, ss));
            ss = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss));
            return ss;
        };
        auto scale_store_u4 = [](const uint4& xv, const uint4& wv, float inv_rms, uint4* dst) {
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(x2.x * inv_rms * w2.x, x2.y * inv_rms * w2.y);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(x3.x * inv_rms * w3.x, x3.y * inv_rms * w3.y);
            uint4 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&b0);
            ov.y = *reinterpret_cast<const uint32_t*>(&b1);
            ov.z = *reinterpret_cast<const uint32_t*>(&b2);
            ov.w = *reinterpret_cast<const uint32_t*>(&b3);
            *dst = ov;
        };

        if (vec_d <= 2 * bdim) {
            uint4 rx0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 rx1 = make_uint4(0u, 0u, 0u, 0u);
            float ss = 0.0f;
            const bool has0 = (tid < vec_d);
            const bool has1 = (tid + bdim < vec_d);
            if (has0) { rx0 = x4[tid];        ss = sum_sq_u4(rx0, ss); }
            if (has1) { rx1 = x4[tid + bdim]; ss = sum_sq_u4(rx1, ss); }
            const float inv_rms = reduce_inv_rms(ss);
            if (has0) scale_store_u4(rx0, __ldg(w4 + tid),        inv_rms, o4 + tid);
            if (has1) scale_store_u4(rx1, __ldg(w4 + tid + bdim), inv_rms, o4 + tid + bdim);
        } else {
            float ss = 0.0f;
            for (int i = tid; i < vec_d; i += bdim) ss = sum_sq_u4(x4[i], ss);
            const float inv_rms = reduce_inv_rms(ss);
            for (int i = tid; i < vec_d; i += bdim) scale_store_u4(x4[i], __ldg(w4 + i), inv_rms, o4 + i);
        }
        return;
    }

    float ss = 0.0f;
    for (int d = tid; d < D; d += bdim) {
        float v = __bfloat162float(xr[d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = reduce_inv_rms(ss);
    for (int d = tid; d < D; d += bdim) {
        float v = __bfloat162float(xr[d]) * inv_rms * __bfloat162float(w[d]);
        orow[d] = __float2bfloat16(v);
    }
}

inline void launch_dflash_rmsnorm_skip_anchor_bf16_batch(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int B, int blk, int D, float eps, int tpb = 384,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || blk <= 1 || D <= 0) return;
    dflash_rmsnorm_skip_anchor_bf16_batch_kernel<<<B * (blk - 1), tpb, 0, stream>>>(
        x, w, out, B, blk, D, eps);
}

// 13g. Batched B-CTA Parallel CandidateSelector (`<<<B, 256>>>` — 1 CTA per slot in parallel!)
//      Exact bit-for-bit match to dflash_candidate_selector_kernel per slot `b = blockIdx.x`!
//      Supports mixed greedy (T=0) + stochastic (T>0) slots via per-slot DFlashSampleParamsGpu[B]!
__global__ void __launch_bounds__(256, 2) dflash_candidate_selector_batch_kernel(
    const float* __restrict__ unary,                     // [B * M_per, 32]
    const int32_t* __restrict__ cands,                   // [B * M_per, 32]
    const __nv_bfloat16* __restrict__ h_sel,             // [B * M_per, rank] (nullable -> unary)
    const __nv_bfloat16* __restrict__ pred_cb,           // [V, rank] (nullable -> unary)
    const __nv_bfloat16* __restrict__ succ_cb,           // [V, rank] (nullable -> unary)
    const int32_t* __restrict__ d_anchor_toks,           // [B]
    int32_t* __restrict__ out_toks,                      // optional [B * M_per]
    float* __restrict__ out_probs,                       // optional [B * M_per, 32]
    int B, int M_per, int rank,
    const DFlashSampleParamsGpu* __restrict__ d_params,  // optional [B] per-slot {seed, temp}
    int32_t* __restrict__ verify_toks_out = nullptr,     // optional [B * (M_per + 1)]
    DFlashConfOut* __restrict__ out_conf = nullptr) {    // optional [B] per-slot confidence summaries

    const int b    = static_cast<int>(blockIdx.x);
    const int r    = static_cast<int>(threadIdx.x);
    const int wid  = r >> 5;
    const int lane = r & 31;
    if (b >= B || M_per <= 0) return;

    const size_t slot_m0 = static_cast<size_t>(b) * M_per;
    const float*   unary_b   = unary + slot_m0 * 32;
    const int32_t* cands_b   = cands + slot_m0 * 32;
    const __nv_bfloat16* h_sel_b = (h_sel != nullptr) ? (h_sel + slot_m0 * rank) : nullptr;
    int32_t* out_toks_b      = (out_toks != nullptr) ? (out_toks + slot_m0) : nullptr;
    float*   out_probs_b     = (out_probs != nullptr) ? (out_probs + slot_m0 * 32) : nullptr;
    int32_t* verify_toks_b   = (verify_toks_out != nullptr) ? (verify_toks_out + static_cast<size_t>(b) * (M_per + 1)) : nullptr;
    DFlashConfOut* out_conf_b = (out_conf != nullptr) ? (out_conf + b) : nullptr;

    float conf_surv   = 1.0f;
    float conf_e_acc  = 0.0f;
    float conf_q_sum  = 0.0f;
    float conf_q_last = 0.0f;

    __shared__ int32_t s_pred;
    __shared__ alignas(16) float s_ph[512];
    __shared__ float s_w[8];
    __shared__ float s_scores[32];

    if (r == 0) {
        const int32_t anchor = (d_anchor_toks != nullptr) ? d_anchor_toks[b] : 0;
        s_pred = anchor;
        if (verify_toks_b != nullptr) verify_toks_b[0] = anchor;
    }
    __syncthreads();

    const float eff_temp    = (d_params != nullptr) ? d_params[b].temperature : 0.0f;
    const uint64_t eff_seed = (d_params != nullptr) ? d_params[b].seed : 0ULL;
    const bool has_pair     = (pred_cb != nullptr && succ_cb != nullptr && h_sel_b != nullptr && rank > 0);

    uint64_t rng = eff_seed + 0x9E3779B97F4A7C15ULL;
    rng = (rng ^ (rng >> 30)) * 0xBF58476D1CE4E5B9ULL;
    rng = (rng ^ (rng >> 27)) * 0x94D049BB133111EBULL;
    rng ^= (rng >> 31);
    if (rng == 0) rng = 0x123456789ABCDEFULL;

    for (int p = 0; p < M_per; ++p) {
        const int32_t pred = s_pred;
        const int32_t* p_cands = cands_b + static_cast<size_t>(p) * 32;
        const float*   p_unary = unary_b + static_cast<size_t>(p) * 32;

        if (!has_pair) {
            if (r < 32) {
                const int32_t cid = p_cands[r];
                const float u_val = p_unary[r];
                s_scores[r] = (cid >= 0 && isfinite(u_val)) ? u_val : -INFINITY;
            }
            __syncthreads();
        } else if (rank <= 512) {
            const __nv_bfloat16* pred_row = (pred >= 0) ? (pred_cb + static_cast<size_t>(pred) * rank) : nullptr;
            const __nv_bfloat16* h_row = h_sel_b + static_cast<size_t>(p) * rank;
            for (int idx = r; idx < rank; idx += 256) {
                s_ph[idx] = pred_row
                    ? (__bfloat162float(__ldg(pred_row + idx)) * __bfloat162float(__ldg(h_row + idx)))
                    : 0.0f;
            }
            __syncthreads();

            for (int k = wid; k < 32; k += 8) {
                const int32_t cid = p_cands[k];
                float sum = 0.0f;
                if (cid >= 0 && pred_row != nullptr) {
                    const __nv_bfloat16* succ_row = succ_cb + static_cast<size_t>(cid) * rank;
                    if (rank == 256) {
                        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ_row) + lane);
                        const float4 ph0 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 0];
                        const float4 ph1 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 1];
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
                        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
                        sum = fmaf(ph0.x, f0.x, sum);
                        sum = fmaf(ph0.y, f0.y, sum);
                        sum = fmaf(ph0.z, f1.x, sum);
                        sum = fmaf(ph0.w, f1.y, sum);
                        sum = fmaf(ph1.x, f2.x, sum);
                        sum = fmaf(ph1.y, f2.y, sum);
                        sum = fmaf(ph1.z, f3.x, sum);
                        sum = fmaf(ph1.w, f3.y, sum);
                    } else {
                        for (int idx = lane; idx < rank; idx += 32) {
                            sum = fmaf(s_ph[idx], __bfloat162float(__ldg(succ_row + idx)), sum);
                        }
                    }
                }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
                }
                if (lane == 0) {
                    const float u_val = p_unary[k];
                    s_scores[k] = (cid >= 0 && isfinite(u_val)) ? (u_val + sum) : -INFINITY;
                }
            }
            __syncthreads();
        } else {
            for (int k = 0; k < 32; ++k) {
                const int32_t cid = p_cands[k];
                float prod = 0.0f;
                if (pred >= 0 && cid >= 0) {
                    const __nv_bfloat16* pred_row = pred_cb + static_cast<size_t>(pred) * rank;
                    const __nv_bfloat16* h_row = h_sel_b + static_cast<size_t>(p) * rank;
                    const __nv_bfloat16* succ_row = succ_cb + static_cast<size_t>(cid) * rank;
                    for (int idx = r; idx < rank; idx += 256) {
                        prod = fmaf(
                            __bfloat162float(__ldg(pred_row + idx)) * __bfloat162float(__ldg(h_row + idx)),
                            __bfloat162float(__ldg(succ_row + idx)),
                            prod);
                    }
                }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
                for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
                if (lane == 0) s_w[wid] = prod;
                __syncthreads();
                if (wid == 0) {
                    float v = (lane < 8) ? s_w[lane] : 0.0f;
                    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                    if (lane == 0) {
                        const float u_val = p_unary[k];
                        s_scores[k] = (cid >= 0 && isfinite(u_val)) ? (u_val + v) : -INFINITY;
                    }
                }
                __syncthreads();
            }
        }

        if (r == 0) {
            int chosen_k = 0;
            float q_p = 0.0f;
            if (eff_temp <= 0.0f) {
                float best = s_scores[0];
                int32_t best_id = p_cands[0];
                for (int k = 1; k < 32; ++k) {
                    const float sk = s_scores[k];
                    const int32_t idk = p_cands[k];
                    if (dflash_better_logit(sk, idk, best, best_id)) {
                        best = sk;
                        best_id = idk;
                        chosen_k = k;
                    }
                }
                if (out_probs_b != nullptr || out_conf_b != nullptr) {
                    float z = 0.0f;
                    if (isfinite(best)) {
                        for (int k = 0; k < 32; ++k) {
                            const float sk = s_scores[k];
                            if (isfinite(sk)) z += expf(sk - best);
                        }
                    }
                    if (out_conf_b != nullptr && isfinite(best)) {
                        q_p = (z > 0.0f) ? __frcp_rn(z) : 0.0f;
                    }
                    if (out_probs_b != nullptr) {
                        float* p_probs = out_probs_b + static_cast<size_t>(p) * 32;
                        if (isfinite(best) && z > 0.0f) {
                            const float inv_z = 1.0f / z;
                            for (int k = 0; k < 32; ++k) {
                                const float sk = s_scores[k];
                                p_probs[k] = isfinite(sk) ? (expf(sk - best) * inv_z) : 0.0f;
                            }
                        } else {
                            for (int k = 0; k < 32; ++k) p_probs[k] = (k == chosen_k) ? 1.0f : 0.0f;
                        }
                    }
                }
            } else {
                float max_s = s_scores[0];
                int best_k = 0;
                int32_t best_id = p_cands[0];
                for (int k = 1; k < 32; ++k) {
                    const float sk = s_scores[k];
                    const int32_t idk = p_cands[k];
                    if (dflash_better_logit(sk, idk, max_s, best_id)) {
                        max_s = sk;
                        best_id = idk;
                        best_k = k;
                    }
                }
                const float inv_t = 1.0f / eff_temp;
                float sum = 0.0f;
                float probs[32];
                if (isfinite(max_s)) {
                    for (int k = 0; k < 32; ++k) {
                        const float sk = s_scores[k];
                        const float w = isfinite(sk) ? expf((sk - max_s) * inv_t) : 0.0f;
                        probs[k] = w;
                        sum += w;
                    }
                } else {
                    for (int k = 0; k < 32; ++k) probs[k] = (k == best_k) ? 1.0f : 0.0f;
                    sum = 1.0f;
                }
                const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                const float u = dflash_xorshift_u01(rng);
                float cdf = 0.0f;
                bool picked = false;
                int last_pos_k = best_k;
                float* p_probs = (out_probs_b != nullptr) ? (out_probs_b + static_cast<size_t>(p) * 32) : nullptr;
                for (int k = 0; k < 32; ++k) {
                    const float pk = (inv_sum > 0.0f) ? (probs[k] * inv_sum) : ((k == best_k) ? 1.0f : 0.0f);
                    if (p_probs != nullptr) p_probs[k] = pk;
                    if (pk > 0.0f) last_pos_k = k;
                    cdf += pk;
                    if (!picked && u < cdf) {
                        chosen_k = k;
                        picked = true;
                    }
                }
                if (!picked) chosen_k = last_pos_k;
                if (out_conf_b != nullptr) {
                    const float p_chosen = (inv_sum > 0.0f) ? (probs[chosen_k] * inv_sum) : 1.0f;
                    const float p_best   = (inv_sum > 0.0f) ? (probs[best_k] * inv_sum) : 1.0f;
                    q_p = 0.5f * (p_chosen + p_best);
                }
            }
            if (out_conf_b != nullptr) {
                if (q_p < 0.0f) q_p = 0.0f;
                if (q_p > 1.0f) q_p = 1.0f;
                if (p < 15) out_conf_b->top1_probs[p] = q_p;
                conf_surv  *= q_p;
                conf_e_acc += conf_surv;
                conf_q_sum += q_p;
                conf_q_last = q_p;
            }
            const int32_t next_tok = p_cands[chosen_k];
            if (out_toks_b != nullptr) out_toks_b[p] = next_tok;
            if (verify_toks_b != nullptr) verify_toks_b[p + 1] = next_tok;
            s_pred = next_tok;
        }
        __syncthreads();
    }

    if (r == 0 && out_conf_b != nullptr) {
        const float mean_q = (M_per > 0) ? (conf_q_sum / static_cast<float>(M_per)) : 0.0f;
        float q_ext = 0.5f * (mean_q + conf_q_last);
        if (q_ext > 0.92f) q_ext = 0.92f;
        if (q_ext < 0.0f)  q_ext = 0.0f;
        float e_proj = conf_e_acc;
        float s_ext  = conf_surv;
        for (int p = M_per; p < 15; ++p) {
            out_conf_b->top1_probs[p] = q_ext;
            s_ext  *= q_ext;
            e_proj += s_ext;
        }
        out_conf_b->e_acc        = conf_e_acc;
        out_conf_b->tail_surv    = conf_surv;
        out_conf_b->mean_q       = mean_q;
        out_conf_b->e_acc_proj15 = e_proj;
        out_conf_b->valid_len    = (M_per < 15) ? M_per : 15;
    }
}

inline void launch_dflash_candidate_selector_batch_params(
    const float* unary,
    const int32_t* cands,
    const __nv_bfloat16* h_sel,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_toks,
    int32_t* out_toks,
    float* out_probs,
    int B, int M_per, int rank,
    const DFlashSampleParamsGpu* d_params,
    int32_t* verify_toks_out = nullptr,
    DFlashConfOut* out_conf = nullptr,
    cudaStream_t stream = nullptr) {
    if (B <= 0 || M_per <= 0) return;
    dflash_candidate_selector_batch_kernel<<<B, 256, 0, stream>>>(
        unary, cands, h_sel, pred_cb, succ_cb,
        d_anchor_toks, out_toks, out_probs,
        B, M_per, rank, d_params, verify_toks_out, out_conf);
}

}  // namespace chonk
