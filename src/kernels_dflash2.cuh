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

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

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
    if (h >= n_kv_heads || t >= N || d >= head_dim) return;

    const int kv_dim = n_kv_heads * head_dim;
    const int pos = (d_pos_start ? *d_pos_start : pos_start_imm) + pos_delta + t;
    if (pos < 0) return;
    const int slot = (ring_size > 0)
        ? (((ring_size & (ring_size - 1)) == 0) ? (pos & (ring_size - 1)) : (pos % ring_size))
        : pos;
    if (slot < 0 || slot >= cache_cap) return;

    const __nv_bfloat16* row = kv_in + static_cast<size_t>(t) * (2 * kv_dim);
    const float k_raw = __bfloat162float(row[h * head_dim + d]);
    const __nv_bfloat16 v_raw = row[kv_dim + h * head_dim + d];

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

    const float kn = k_raw * s_w[0] * __bfloat162float(__ldg(k_norm + d));
    float k_final = kn;
    if (use_rope) {
        const int half = head_dim >> 1;
        s_k[d] = kn;
        if (d < half) {
            const float freq = powf(theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
            float s, c;
            // Exact IEEE range reduction (safe up to pos = 1,048,576+)
            sincosf(static_cast<float>(pos) * freq, &s, &c);
            s_sc[d] = make_float2(s, c);
        }
        __syncthreads();
        const int i = (d < half) ? d : (d - half);
        const float2 sc = s_sc[i];
        if (d < half) {
            k_final = fmaf(kn, sc.y, -s_k[d + half] * sc.x);
        } else {
            k_final = fmaf(kn, sc.y,  s_k[i] * sc.x);
        }
    }

    k_cache[static_cast<size_t>(slot) * kv_dim + h * head_dim + d] = __float2bfloat16(k_final);
    v_cache[static_cast<size_t>(slot) * kv_dim + h * head_dim + d] = v_raw;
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
    if (b >= B || d >= head_dim) return;

    const int q_dim = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int stride = q_dim + 2 * kv_dim;
    const int pos = (d_pos_start ? *d_pos_start : pos_start_imm) + pos_delta + b;

    const __nv_bfloat16* row = qkv_in + static_cast<size_t>(b) * stride;
    const bool is_q = (blk_h < n_q_heads);
    const int h = is_q ? blk_h : (blk_h - n_q_heads);

    const float raw = __bfloat162float(is_q ? row[h * head_dim + d] : row[q_dim + h * head_dim + d]);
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

    const float xn = raw * s_w[0] * __bfloat162float(__ldg(norm_w + d));
    float x_final = xn;
    if (use_rope) {
        const int half = head_dim >> 1;
        s_x[d] = xn;
        if (d < half) {
            const float freq = powf(theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
            float s, c;
            // Exact IEEE range reduction (safe up to pos = 1,048,576+)
            sincosf(static_cast<float>(pos) * freq, &s, &c);
            s_sc[d] = make_float2(s, c);
        }
        __syncthreads();
        const int i = (d < half) ? d : (d - half);
        const float2 sc = s_sc[i];
        if (d < half) {
            x_final = fmaf(xn, sc.y, -s_x[d + half] * sc.x);
        } else {
            x_final = fmaf(xn, sc.y,  s_x[i] * sc.x);
        }
    }

    if (is_q) {
        q_out[static_cast<size_t>(b) * q_dim + h * head_dim + d] = __float2bfloat16(x_final);
    } else {
        k_out[static_cast<size_t>(b) * kv_dim + h * head_dim + d] = __float2bfloat16(x_final);
        v_out[static_cast<size_t>(b) * kv_dim + h * head_dim + d] = row[q_dim + kv_dim + h * head_dim + d];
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
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0) {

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
    int kv_start = 0;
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
// 6b. V10.7 3-Q-Head-Grouped 8-Warp GQA Attention (`n_q_heads == 3 * n_kv_heads`, head_dim=128)
//     Grid: dim3(n_kv_heads, B), Block: 256 (8 warps/CTA -> 21.3 warps/SM at B=16!)
//     Loads each K/V token ONCE and updates all 3 Q-heads simultaneously in registers
//     (3x less KV cache bandwidth + 2x more KV split parallelism + 3-warp parallel epilogue!).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 3) dflash_gqa_attn_grouped3_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    __nv_bfloat16* __restrict__ out,
    int B, int n_kv_heads,
    int ctx_len_imm, const int32_t* __restrict__ d_ctx_len,
    int ring_size, int window,
    int ctx_delta = 0, int cache_cap = 0, int is_causal = 0) {

    const int kvh = static_cast<int>(blockIdx.x);
    const int b   = static_cast<int>(blockIdx.y);
    if (kvh >= n_kv_heads || b >= B) return;

    constexpr int kHeadDim = 128;
    const int n_q_heads = n_kv_heads * 3;
    const int q_dim     = n_q_heads * kHeadDim;
    const int kv_dim    = n_kv_heads * kHeadDim;

    int ctx_len = (d_ctx_len ? *d_ctx_len : ctx_len_imm) + ctx_delta;
    if (ctx_len < 0) ctx_len = 0;
    if (ring_size <= 0 && cache_cap > 0 && ctx_len > cache_cap) ctx_len = cache_cap;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    int kv_start = 0;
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

    const int h_base = kvh * 3;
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
    cudaStream_t stream = nullptr) {
    if (B <= 0 || n_q_heads <= 0 || n_kv_heads <= 0) return;
    if (head_dim == 128 && n_q_heads == n_kv_heads * 3) {
        dflash_gqa_attn_grouped3_bf16_kernel<<<dim3(n_kv_heads, B), 256, 0, stream>>>(
            q, k_cache, v_cache, k_noise, v_noise, out,
            B, n_kv_heads, ctx_len_imm, d_ctx_len,
            ring_size, window, ctx_delta, cache_cap, is_causal);
    } else {
        dflash_gqa_attn_bf16_kernel<<<dim3(n_q_heads, B), 128, 0, stream>>>(
            q, k_cache, v_cache, k_noise, v_noise, out,
            B, n_q_heads, n_kv_heads, head_dim,
            ctx_len_imm, d_ctx_len, ring_size, window,
            ctx_delta, cache_cap, is_causal);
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
    int32_t* __restrict__ verify_toks_out = nullptr) {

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
                if (out_probs != nullptr) {
                    float* p_probs = out_probs + static_cast<size_t>(p) * 32;
                    for (int k = 0; k < 32; ++k) p_probs[k] = (k == chosen_k) ? 1.0f : 0.0f;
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
                        picked = true;
                    }
                }
                if (!picked) chosen_k = last_pos_k;
            }
            const int32_t next_tok = p_cands[chosen_k];
            if (out_toks != nullptr) out_toks[p] = next_tok;
            if (verify_toks_out != nullptr) verify_toks_out[p + 1] = next_tok;
            s_pred = next_tok;
        }
        __syncthreads();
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
    cudaStream_t stream = nullptr) {
    if (M <= 0) return;
    dflash_candidate_selector_kernel<<<1, 256, 0, stream>>>(
        unary, cands, h_sel, pred_cb, succ_cb,
        anchor_tok_imm, d_anchor_tok, out_toks, out_probs,
        M, rank, temperature, rng_seed,
        d_temp, d_seed, verify_toks_out);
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
    cudaStream_t stream = nullptr) {
    if (M <= 0) return;
    const float* d_temp = (d_params != nullptr) ? &d_params->temperature : nullptr;
    const uint64_t* d_seed = (d_params != nullptr) ? &d_params->seed : nullptr;
    dflash_candidate_selector_kernel<<<1, 256, 0, stream>>>(
        unary, cands, h_sel, pred_cb, succ_cb,
        anchor_tok_imm, d_anchor_tok, out_toks, out_probs,
        M, rank, 0.0f, 0ULL,
        d_temp, d_seed, verify_toks_out);
}

}  // namespace chonk
