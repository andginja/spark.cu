#pragma once

// Exact NemoChonk-Nano-95B-A7B-Preview utility & fusion kernels (SPEC.md §5.1, §5.2, §5.6, §5.7):
//   - Embedding -> 3-stream BF16 wide residual broadcast
//   - RMSNorm (eps=1e-5, plain weight) & LayerNorm (eps=1e-6, weight + bias)
//   - 3-stream WideResidual read+RMSNorm & write (BF16 streams, max_forget=0.1)
//   - MoE score-space Normalized-Sigmoid + router_biases top-10 selector (tie-break smaller ID)
//   - Clamped squared-ReLU (clamp_scale=16.0)
//   - MTP concat([RMSNorm(e, norm_e), RMSNorm(h, norm_h)]) & plain residual add
//   - Exact 0-ULP 16-segment Cauchy-Schwarz L2-resident lm_head pruner (262,144 x 3,072)

#include "kernels_fp8.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cmath>

namespace chonk::kernels {

// Streaming evict-first 128-bit store: prevents 75.5 MB wide-residual streams from polluting L2 during prefill!
__device__ __forceinline__ void st_cs_u4(uint4* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *ptr = v;
#endif
}

// Uniform-branch cache policy for wide-residual streams:
//   - Prefill (T >= 256): evict-first (.cs) prevents 75 MB streams from thrashing L2
//   - Decode  (T <  256): normal L1/L2-cached access keeps 73-295 KB streams hot in L2!
__device__ __forceinline__ uint4 ld_wr_u4(const uint4* ptr, int T) {
    return (T >= 256) ? ld_cs_u4(ptr) : *ptr;
}
__device__ __forceinline__ void st_wr_u4(uint4* ptr, uint4 v, int T) {
    if (T >= 256) st_cs_u4(ptr, v);
    else          *ptr = v;
}

// ============================================================================
// 1. Embedding Lookup -> 3-Stream BF16 Wide Residual Broadcast (SPEC.md §5.1)
//    Grid = (T), Block = 256 threads
// ============================================================================
__global__ void embedding_to_wide_streams_kernel(
    const __nv_bfloat16* __restrict__ tok_embeddings, // [V, D]
    const int32_t* __restrict__ token_ids,            // [T]
    __nv_bfloat16* __restrict__ streams,              // [T, 3, D]
    int D,
    int num_streams,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tok = token_ids[t];
    const __nv_bfloat16* emb = tok_embeddings + static_cast<size_t>(tok) * D;
    __nv_bfloat16* dst_base = streams + static_cast<size_t>(t) * num_streams * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        __nv_bfloat16 v = emb[d];
        for (int s = 0; s < num_streams; ++s) {
            dst_base[static_cast<size_t>(s) * D + d] = v;
        }
    }
}

__global__ void embedding_lookup_bf16_kernel(
    const __nv_bfloat16* __restrict__ tok_embeddings,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    int D,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tok = token_ids[t];
    const __nv_bfloat16* emb = tok_embeddings + static_cast<size_t>(tok) * D;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = emb[d];
    }
}

// ============================================================================
// 2. RMSNorm (BF16 -> BF16, plain weight w, eps = 1e-5, SPEC.md §5.2)
//    Grid = (T), Block = 256 or 384 threads (up to 12 warps)
// ============================================================================
__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, D]
    const __nv_bfloat16* __restrict__ W, // [D]
    __nv_bfloat16* __restrict__ Y,       // [T, D]
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* x_row = X + static_cast<size_t>(t) * D;
    __nv_bfloat16* y_row = Y + static_cast<size_t>(t) * D;

    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(x_row[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    __shared__ float warp_sums[12];
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += warp_sums[w];
        inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float s = inv_rms;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(x_row[d]) * s * __bfloat162float(W[d]);
        y_row[d] = __float2bfloat16_rn(v);
    }
}

// ============================================================================
// 2b. Fused FP32 -> BF16-rounded RMSNorm -> BF16 (0-ULP bit-exact to f32_to_bf16 + rmsnorm_bf16!)
//     Eliminates 28x MoE latent intermediate BF16 DRAM round-trip (D=768, T up to 4096).
//     Grid = (T), Block = 192, 256, or 384 threads (up to 12 warps)
// ============================================================================
__global__ void f32_to_rmsnorm_bf16_kernel(
    const float* __restrict__ X_f32,     // [T, D] FP32
    const __nv_bfloat16* __restrict__ W, // [D] BF16
    __nv_bfloat16* __restrict__ Y,       // [T, D] BF16
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* x_row = X_f32 + static_cast<size_t>(t) * D;
    __nv_bfloat16* y_row = Y + static_cast<size_t>(t) * D;

    __shared__ float warp_sums[12];
    __shared__ float inv_rms;

    if ((D & 3) == 0 && D <= static_cast<int>(blockDim.x) * 8 && blockDim.x <= 384) {
        const int n_f4 = D >> 2;
        const float4* x_f4 = reinterpret_cast<const float4*>(x_row);
        float v_reg[8];
        float sum_sq = 0.0f;
        int k = 0;
        for (int i = tid; i < n_f4; i += blockDim.x) {
            const float4 xv = ld_nc_f4(x_f4 + i);
            const float r0 = __bfloat162float(__float2bfloat16_rn(xv.x));
            const float r1 = __bfloat162float(__float2bfloat16_rn(xv.y));
            const float r2 = __bfloat162float(__float2bfloat16_rn(xv.z));
            const float r3 = __bfloat162float(__float2bfloat16_rn(xv.w));
            v_reg[k++] = r0;
            v_reg[k++] = r1;
            v_reg[k++] = r2;
            v_reg[k++] = r3;
            sum_sq = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3, sum_sq))));
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_sums[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
            const int nwarps = blockDim.x >> 5;
            for (int w = 0; w < nwarps; ++w) tot += warp_sums[w];
            inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        const float s = inv_rms;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(W);
        uint2* y_u2 = reinterpret_cast<uint2*>(y_row);
        k = 0;
        for (int i = tid; i < n_f4; i += blockDim.x) {
            const uint2 wv = w_u2[i];
            const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(v_reg[k] * s * wf0.x, v_reg[k + 1] * s * wf0.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(v_reg[k + 2] * s * wf1.x, v_reg[k + 3] * s * wf1.y);
            k += 4;
            y_u2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                                 *reinterpret_cast<const uint32_t*>(&b1));
        }
        return;
    }

    // Generic scalar fallback
    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(__float2bfloat16_rn(x_row[d]));
        sum_sq = fmaf(v, v, sum_sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += warp_sums[w];
        inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float s = inv_rms;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(__float2bfloat16_rn(x_row[d])) * s * __bfloat162float(W[d]);
        y_row[d] = __float2bfloat16_rn(v);
    }
}

// ============================================================================
// 3. LayerNorm (BF16 -> BF16, weight + bias, eps = 1e-6, SPEC.md §5.2)
//    Used for DSA Indexer q_input_norm (D=3072) and k_norm (D=128).
//    Upgraded to 1-pass uint4 register-resident (3x fewer DRAM reads, supports 128/256/384 threads!).
//    Grid = (T), Block = 128, 256, or 384 threads
// ============================================================================
__global__ void layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, D]
    const __nv_bfloat16* __restrict__ W, // [D]
    const __nv_bfloat16* __restrict__ B, // [D]
    __nv_bfloat16* __restrict__ Y,       // [T, D]
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* x_row = X + static_cast<size_t>(t) * D;
    __nv_bfloat16* y_row = Y + static_cast<size_t>(t) * D;

    __shared__ float warp_tmp[12];
    __shared__ float mean_s;
    __shared__ float inv_std_s;

    // Fast 128-bit uint4 single-pass register-resident path (covers D=128 & D=3072 at 128/256/384 threads!)
    if ((D & 7) == 0 && D <= static_cast<int>(blockDim.x) * 16 && blockDim.x <= 384) {
        const int n_u4 = D >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
        float x_reg[16];
        float sum = 0.0f;
        int k = 0;
        for (int i = tid; i < n_u4; i += blockDim.x) {
            const uint4 xv = ld_nc_u4(x_u4 + i);
            const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[w]));
                x_reg[k++] = f2.x;
                x_reg[k++] = f2.y;
                sum += f2.x + f2.y;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, offset);
        }
        if (lane == 0) warp_tmp[warp] = sum;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
            const int nwarps = blockDim.x >> 5;
            for (int w = 0; w < nwarps; ++w) tot += warp_tmp[w];
            mean_s = tot / static_cast<float>(D);
        }
        __syncthreads();

        const float mu = mean_s;
        float sum_sq = 0.0f;
        for (int j = 0; j < k; ++j) {
            const float diff = x_reg[j] - mu;
            sum_sq = fmaf(diff, diff, sum_sq);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_tmp[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
            const int nwarps = blockDim.x >> 5;
            for (int w = 0; w < nwarps; ++w) tot += warp_tmp[w];
            inv_std_s = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        const float inv_std = inv_std_s;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W);
        const uint4* b_u4 = reinterpret_cast<const uint4*>(B);
        uint4* y_u4 = reinterpret_cast<uint4*>(y_row);
        int idx_r = 0;
        for (int i = tid; i < n_u4; i += blockDim.x) {
            const uint4 wv = ld_nc_u4(w_u4 + i);
            const uint4 bv = ld_nc_u4(b_u4 + i);
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            uint32_t ow[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[w]));
                const float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bw[w]));
                const float ox = fmaf((x_reg[idx_r    ] - mu) * inv_std, wf.x, bf.x);
                const float oy = fmaf((x_reg[idx_r + 1] - mu) * inv_std, wf.y, bf.y);
                idx_r += 2;
                const __nv_bfloat162 o2 = __floats2bfloat162_rn(ox, oy);
                ow[w] = *reinterpret_cast<const uint32_t*>(&o2);
            }
            y_u4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    // Generic scalar fallback
    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        sum += __bfloat162float(x_row[d]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, offset);
    }
    if (lane == 0) warp_tmp[warp] = sum;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += warp_tmp[w];
        mean_s = tot / static_cast<float>(D);
    }
    __syncthreads();

    const float mu = mean_s;
    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float diff = __bfloat162float(x_row[d]) - mu;
        sum_sq = fmaf(diff, diff, sum_sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    if (lane == 0) warp_tmp[warp] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += warp_tmp[w];
        inv_std_s = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float inv_std = inv_std_s;
    for (int d = tid; d < D; d += blockDim.x) {
        float norm = (__bfloat162float(x_row[d]) - mu) * inv_std;
        float out = fmaf(norm, __bfloat162float(W[d]), __bfloat162float(B[d]));
        y_row[d] = __float2bfloat16_rn(out);
    }
}

// ============================================================================
// 4. 3-Stream Wide Residual Read + RMSNorm (exact SPEC.md §5.1, Register-Resident!)
//    alpha_s = cast_bf16(sigmoid(f32(read_logit[s])))
//    mix = cast_bf16(sum_{s=0..2} f32(alpha_s) * f32(X[t, s]))
//    Y = RMSNorm(mix, norm_w, eps=1e-5)
//    Supports BOTH blockDim.x == 384 (1 uint4/thread, 0% idle warps, mf_reg[8])
//    AND blockDim.x == 256 (backwards-compat), with evict-first ld_cs_u4 on streams!
//    Grid = (T), Block = 256 or 384 threads
// ============================================================================
__global__ void wide_residual_read_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ streams,    // [T, 3, D]
    const __nv_bfloat16* __restrict__ read_logit, // [3]
    const __nv_bfloat16* __restrict__ norm_w,     // [D]
    __nv_bfloat16* __restrict__ Y_out,            // [T, D]
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float alpha[3];
    if (tid < 3) {
        float lg = __bfloat162float(read_logit[tid]);
        float sig = 1.0f / (1.0f + expf(-lg));
        alpha[tid] = __bfloat162float(__float2bfloat16_rn(sig));
    }
    __syncthreads();

    const __nv_bfloat16* s0 = streams + (static_cast<size_t>(t) * 3 + 0) * D;
    const __nv_bfloat16* s1 = streams + (static_cast<size_t>(t) * 3 + 1) * D;
    const __nv_bfloat16* s2 = streams + (static_cast<size_t>(t) * 3 + 2) * D;
    __nv_bfloat16* y_row = Y_out + static_cast<size_t>(t) * D;

    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2];

    __shared__ float warp_sums[12];
    __shared__ float inv_rms;

    // 384-thread optimal fast path (D=3072 -> exact 1 uint4/thread, 0% idle warps, halved mf_reg[8]!)
    if (blockDim.x == 384 && (D & 7) == 0 && D <= 3072) {
        const int n_u4 = D >> 3;
        const uint4* s0_u4 = reinterpret_cast<const uint4*>(s0);
        const uint4* s1_u4 = reinterpret_cast<const uint4*>(s1);
        const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2);
        float mf_reg[8];
        float sum_sq = 0.0f;
        if (tid < n_u4) {
            const uint4 v0 = ld_wr_u4(s0_u4 + tid, T);
            const uint4 v1 = ld_wr_u4(s1_u4 + tid, T);
            const uint4 v2 = ld_wr_u4(s2_u4 + tid, T);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float mx = __bfloat162float(__float2bfloat16_rn(fmaf(a0, f0.x, fmaf(a1, f1.x, a2 * f2.x))));
                float my = __bfloat162float(__float2bfloat16_rn(fmaf(a0, f0.y, fmaf(a1, f1.y, a2 * f2.y))));
                mf_reg[2 * w + 0] = mx;
                mf_reg[2 * w + 1] = my;
                sum_sq = fmaf(mx, mx, fmaf(my, my, sum_sq));
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_sums[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) tot += warp_sums[w];
            inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        if (tid < n_u4) {
            const float s = inv_rms;
            const uint4 nw = ld_nc_u4(reinterpret_cast<const uint4*>(norm_w) + tid);
            const uint32_t nww[4] = {nw.x, nw.y, nw.z, nw.w};
            uint32_t ow[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nww[w]));
                __nv_bfloat162 b2 = __floats2bfloat162_rn(mf_reg[2 * w] * s * wf.x, mf_reg[2 * w + 1] * s * wf.y);
                ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            reinterpret_cast<uint4*>(y_row)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    // 256-thread vectorized register-resident path (backwards-compat) & generic fallback
    float mf_reg[16];
    float sum_sq = 0.0f;
    if ((D & 7) == 0 && D <= 4096 && blockDim.x == 256) {
        const int n_u4 = D >> 3;
        const uint4* s0_u4 = reinterpret_cast<const uint4*>(s0);
        const uint4* s1_u4 = reinterpret_cast<const uint4*>(s1);
        const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2);
        int k = 0;
        for (int i = tid; i < n_u4; i += 256) {
            const uint4 v0 = ld_wr_u4(s0_u4 + i, T);
            const uint4 v1 = ld_wr_u4(s1_u4 + i, T);
            const uint4 v2 = ld_wr_u4(s2_u4 + i, T);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float mx = __bfloat162float(__float2bfloat16_rn(fmaf(a0, f0.x, fmaf(a1, f1.x, a2 * f2.x))));
                float my = __bfloat162float(__float2bfloat16_rn(fmaf(a0, f0.y, fmaf(a1, f1.y, a2 * f2.y))));
                mf_reg[k++] = mx;
                mf_reg[k++] = my;
                sum_sq = fmaf(mx, mx, fmaf(my, my, sum_sq));
            }
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            float m = fmaf(a0, __bfloat162float(s0[d]),
                      fmaf(a1, __bfloat162float(s1[d]),
                           a2 * __bfloat162float(s2[d])));
            __nv_bfloat16 m_bf16 = __float2bfloat16_rn(m);
            y_row[d] = m_bf16;
            float mf = __bfloat162float(m_bf16);
            sum_sq = fmaf(mf, mf, sum_sq);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += warp_sums[w];
        inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float s = inv_rms;
    if ((D & 7) == 0 && D <= 4096 && blockDim.x == 256) {
        const int n_u4 = D >> 3;
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w);
        uint4* y_u4 = reinterpret_cast<uint4*>(y_row);
        int k = 0;
        for (int i = tid; i < n_u4; i += 256) {
            const uint4 nw = ld_nc_u4(nw_u4 + i);
            const uint32_t nww[4] = {nw.x, nw.y, nw.z, nw.w};
            uint32_t ow[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nww[w]));
                float vx = mf_reg[k++] * s * wf.x;
                float vy = mf_reg[k++] * s * wf.y;
                __nv_bfloat162 b2 = __floats2bfloat162_rn(vx, vy);
                ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            y_u4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            float v = __bfloat162float(y_row[d]) * s * __bfloat162float(norm_w[d]);
            y_row[d] = __float2bfloat16_rn(v);
        }
    }
}

// ============================================================================
// 4b. Fused Dual Wide-Residual Read + RMSNorm (reads s0,s1,s2 ONCE for Shortcut + Attention!)
//     Eliminates 28 redundant WideResidual launches per token!
//     Supports BOTH blockDim.x == 384 (1 uint4/thread, mfa/mfb[8]) AND blockDim.x == 256,
//     with evict-first ld_cs_u4 on streams!
//     Grid = (T), Block = 256 or 384 threads
// ============================================================================
__global__ void wide_residual_dual_read_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ streams,      // [T, 3, D]
    const __nv_bfloat16* __restrict__ read_logit_a, // [3] (shortcut)
    const __nv_bfloat16* __restrict__ norm_w_a,     // [D]
    __nv_bfloat16* __restrict__ Y_out_a,            // [T, D]
    const __nv_bfloat16* __restrict__ read_logit_b, // [3] (attention)
    const __nv_bfloat16* __restrict__ norm_w_b,     // [D]
    __nv_bfloat16* __restrict__ Y_out_b,            // [T, D]
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float alpha_a[3], alpha_b[3];
    if (tid < 3) {
        float la = __bfloat162float(read_logit_a[tid]);
        float lb = __bfloat162float(read_logit_b[tid]);
        alpha_a[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-la))));
        alpha_b[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-lb))));
    }
    __syncthreads();

    const __nv_bfloat16* s0 = streams + (static_cast<size_t>(t) * 3 + 0) * D;
    const __nv_bfloat16* s1 = streams + (static_cast<size_t>(t) * 3 + 1) * D;
    const __nv_bfloat16* s2 = streams + (static_cast<size_t>(t) * 3 + 2) * D;
    __nv_bfloat16* ya_row = Y_out_a + static_cast<size_t>(t) * D;
    __nv_bfloat16* yb_row = Y_out_b + static_cast<size_t>(t) * D;

    const float aa0 = alpha_a[0], aa1 = alpha_a[1], aa2 = alpha_a[2];
    const float ab0 = alpha_b[0], ab1 = alpha_b[1], ab2 = alpha_b[2];

    const int n_u4 = D >> 3;
    const uint4* s0_u4 = reinterpret_cast<const uint4*>(s0);
    const uint4* s1_u4 = reinterpret_cast<const uint4*>(s1);
    const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2);

    __shared__ float ws_a[12], ws_b[12];
    __shared__ float inv_a, inv_b;

    if (blockDim.x == 384 && D <= 3072) {
        float mfa[8], mfb[8];
        float sq_a = 0.0f, sq_b = 0.0f;
        if (tid < n_u4) {
            const uint4 v0 = ld_wr_u4(s0_u4 + tid, T);
            const uint4 v1 = ld_wr_u4(s1_u4 + tid, T);
            const uint4 v2 = ld_wr_u4(s2_u4 + tid, T);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float max_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, f0.x, fmaf(aa1, f1.x, aa2 * f2.x))));
                float may_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, f0.y, fmaf(aa1, f1.y, aa2 * f2.y))));
                float mbx_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, f0.x, fmaf(ab1, f1.x, ab2 * f2.x))));
                float mby_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, f0.y, fmaf(ab1, f1.y, ab2 * f2.y))));
                mfa[2 * w + 0] = max_; mfb[2 * w + 0] = mbx_;
                mfa[2 * w + 1] = may_; mfb[2 * w + 1] = mby_;
                sq_a = fmaf(max_, max_, fmaf(may_, may_, sq_a));
                sq_b = fmaf(mbx_, mbx_, fmaf(mby_, mby_, sq_b));
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, offset);
            sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, offset);
        }
        if (lane == 0) { ws_a[warp] = sq_a; ws_b[warp] = sq_b; }
        __syncthreads();

        if (tid == 0) {
            float ta = 0.0f, tb = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) { ta += ws_a[w]; tb += ws_b[w]; }
            inv_a = rsqrtf(ta / static_cast<float>(D) + eps);
            inv_b = rsqrtf(tb / static_cast<float>(D) + eps);
        }
        __syncthreads();

        if (tid < n_u4) {
            const float sa = inv_a, sb = inv_b;
            const uint4 nwa = ld_nc_u4(reinterpret_cast<const uint4*>(norm_w_a) + tid);
            const uint4 nwb = ld_nc_u4(reinterpret_cast<const uint4*>(norm_w_b) + tid);
            const uint32_t wa_arr[4] = {nwa.x, nwa.y, nwa.z, nwa.w};
            const uint32_t wb_arr[4] = {nwb.x, nwb.y, nwb.z, nwb.w};
            uint32_t oa[4], ob[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa_arr[w]));
                float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb_arr[w]));
                __nv_bfloat162 ba = __floats2bfloat162_rn(mfa[2 * w] * sa * fa.x, mfa[2 * w + 1] * sa * fa.y);
                __nv_bfloat162 bb = __floats2bfloat162_rn(mfb[2 * w] * sb * fb.x, mfb[2 * w + 1] * sb * fb.y);
                oa[w] = *reinterpret_cast<const uint32_t*>(&ba);
                ob[w] = *reinterpret_cast<const uint32_t*>(&bb);
            }
            reinterpret_cast<uint4*>(ya_row)[tid] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
            reinterpret_cast<uint4*>(yb_row)[tid] = make_uint4(ob[0], ob[1], ob[2], ob[3]);
        }
        return;
    }

    float mfa[16], mfb[16];
    float sq_a = 0.0f, sq_b = 0.0f;
    int k = 0;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 v0 = ld_wr_u4(s0_u4 + i, T);
        const uint4 v1 = ld_wr_u4(s1_u4 + i, T);
        const uint4 v2 = ld_wr_u4(s2_u4 + i, T);
        const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
            float max_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, f0.x, fmaf(aa1, f1.x, aa2 * f2.x))));
            float may_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, f0.y, fmaf(aa1, f1.y, aa2 * f2.y))));
            float mbx_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, f0.x, fmaf(ab1, f1.x, ab2 * f2.x))));
            float mby_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, f0.y, fmaf(ab1, f1.y, ab2 * f2.y))));
            mfa[k] = max_; mfb[k] = mbx_; ++k;
            mfa[k] = may_; mfb[k] = mby_; ++k;
            sq_a = fmaf(max_, max_, fmaf(may_, may_, sq_a));
            sq_b = fmaf(mbx_, mbx_, fmaf(mby_, mby_, sq_b));
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, offset);
        sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, offset);
    }
    if (lane == 0) { ws_a[warp] = sq_a; ws_b[warp] = sq_b; }
    __syncthreads();

    if (tid == 0) {
        float ta = 0.0f, tb = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) { ta += ws_a[w]; tb += ws_b[w]; }
        inv_a = rsqrtf(ta / static_cast<float>(D) + eps);
        inv_b = rsqrtf(tb / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float sa = inv_a, sb = inv_b;
    const uint4* nwa_u4 = reinterpret_cast<const uint4*>(norm_w_a);
    const uint4* nwb_u4 = reinterpret_cast<const uint4*>(norm_w_b);
    uint4* ya_u4 = reinterpret_cast<uint4*>(ya_row);
    uint4* yb_u4 = reinterpret_cast<uint4*>(yb_row);
    k = 0;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 nwa = ld_nc_u4(nwa_u4 + i);
        const uint4 nwb = ld_nc_u4(nwb_u4 + i);
        const uint32_t wa_arr[4] = {nwa.x, nwa.y, nwa.z, nwa.w};
        const uint32_t wb_arr[4] = {nwb.x, nwb.y, nwb.z, nwb.w};
        uint32_t oa[4], ob[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa_arr[w]));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb_arr[w]));
            __nv_bfloat162 ba = __floats2bfloat162_rn(mfa[k] * sa * fa.x, mfa[k + 1] * sa * fa.y);
            __nv_bfloat162 bb = __floats2bfloat162_rn(mfb[k] * sb * fb.x, mfb[k + 1] * sb * fb.y);
            oa[w] = *reinterpret_cast<const uint32_t*>(&ba);
            ob[w] = *reinterpret_cast<const uint32_t*>(&bb);
            k += 2;
        }
        ya_u4[i] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
        yb_u4[i] = make_uint4(ob[0], ob[1], ob[2], ob[3]);
    }
}

// ============================================================================
// 4c. Fused Wide-Residual Write + Next Read + RMSNorm (Zero re-read of updated streams!)
//     Updates streams[t,0..2] in registers, writes back via st_cs_u4, AND produces next RMSNorm!
//     Supports BOTH blockDim.x == 384 (1 uint4/thread, mf_reg[8]) AND blockDim.x == 256!
//     Grid = (T), Block = 256 or 384 threads
// ============================================================================
__global__ void wide_residual_write_and_read_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ streams,              // [T, 3, D] in/out
    const __nv_bfloat16* __restrict__ update,         // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,   // [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,    // [3]
    const __nv_bfloat16* __restrict__ retention_logit,// [3]
    float max_forget,                                 // 0.1f
    const __nv_bfloat16* __restrict__ read_logit,     // [3]
    const __nv_bfloat16* __restrict__ norm_w,         // [D]
    __nv_bfloat16* __restrict__ Y_out,                // [T, D]
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float beta[3], gamma[3], alpha[3];
    if (tid < 3) {
        float wl = __bfloat162float(write_logit[tid]);
        float rl = __bfloat162float(retention_logit[tid]);
        float rd = __bfloat162float(read_logit[tid]);
        beta[tid]  = 2.0f / (1.0f + expf(-wl));
        gamma[tid] = 1.0f - max_forget / (1.0f + expf(rl));
        alpha[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-rd))));
    }
    __syncthreads();

    __nv_bfloat16* s0 = streams + (static_cast<size_t>(t) * 3 + 0) * D;
    __nv_bfloat16* s1 = streams + (static_cast<size_t>(t) * 3 + 1) * D;
    __nv_bfloat16* s2 = streams + (static_cast<size_t>(t) * 3 + 2) * D;
    const __nv_bfloat16* u_row = update + static_cast<size_t>(t) * D;
    const __nv_bfloat16* e_row = extra_update ? (extra_update + static_cast<size_t>(t) * D) : nullptr;
    __nv_bfloat16* y_row = Y_out + static_cast<size_t>(t) * D;

    const float b0 = beta[0], b1 = beta[1], b2 = beta[2];
    const float g0 = gamma[0], g1 = gamma[1], g2 = gamma[2];
    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2];

    const int n_u4 = D >> 3;
    uint4* s0_u4 = reinterpret_cast<uint4*>(s0);
    uint4* s1_u4 = reinterpret_cast<uint4*>(s1);
    uint4* s2_u4 = reinterpret_cast<uint4*>(s2);
    const uint4* u_u4 = reinterpret_cast<const uint4*>(u_row);
    const uint4* e_u4 = e_row ? reinterpret_cast<const uint4*>(e_row) : nullptr;

    __shared__ float warp_sums[12];
    __shared__ float inv_rms;

    if (blockDim.x == 384 && D <= 3072) {
        float mf_reg[8];
        float sum_sq = 0.0f;
        if (tid < n_u4) {
            const uint4 v0 = ld_wr_u4(s0_u4 + tid, T);
            const uint4 v1 = ld_wr_u4(s1_u4 + tid, T);
            const uint4 v2 = ld_wr_u4(s2_u4 + tid, T);
            const uint4 uv = u_u4[tid];
            const uint4 ev = e_u4 ? e_u4[tid] : make_uint4(0, 0, 0, 0);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
            const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
            uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
                if (e_u4 != nullptr) {
                    float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                    uf.x += ef.x; uf.y += ef.y;
                }
                __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
                __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
                __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
                o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
                o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
                o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);

                float2 n0f = __bfloat1622float2(ns0);
                float2 n1f = __bfloat1622float2(ns1);
                float2 n2f = __bfloat1622float2(ns2);
                float mx = __bfloat162float(__float2bfloat16_rn(fmaf(a0, n0f.x, fmaf(a1, n1f.x, a2 * n2f.x))));
                float my = __bfloat162float(__float2bfloat16_rn(fmaf(a0, n0f.y, fmaf(a1, n1f.y, a2 * n2f.y))));
                mf_reg[2 * w + 0] = mx;
                mf_reg[2 * w + 1] = my;
                sum_sq = fmaf(mx, mx, fmaf(my, my, sum_sq));
            }
            st_wr_u4(s0_u4 + tid, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]), T);
            st_wr_u4(s1_u4 + tid, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]), T);
            st_wr_u4(s2_u4 + tid, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]), T);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_sums[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) tot += warp_sums[w];
            inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        if (tid < n_u4) {
            const float s = inv_rms;
            const uint4 nw = ld_nc_u4(reinterpret_cast<const uint4*>(norm_w) + tid);
            const uint32_t nww[4] = {nw.x, nw.y, nw.z, nw.w};
            uint32_t ow[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nww[w]));
                __nv_bfloat162 b2 = __floats2bfloat162_rn(mf_reg[2 * w] * s * wf.x, mf_reg[2 * w + 1] * s * wf.y);
                ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            reinterpret_cast<uint4*>(y_row)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float mf_reg[16];
    float sum_sq = 0.0f;
    int k = 0;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 v0 = ld_wr_u4(s0_u4 + i, T);
        const uint4 v1 = ld_wr_u4(s1_u4 + i, T);
        const uint4 v2 = ld_wr_u4(s2_u4 + i, T);
        const uint4 uv = u_u4[i];
        const uint4 ev = e_u4 ? e_u4[i] : make_uint4(0, 0, 0, 0);
        const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
        const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
        const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
        uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
            float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
            if (e_u4 != nullptr) {
                float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                uf.x += ef.x; uf.y += ef.y;
            }
            __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
            __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
            __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
            o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
            o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
            o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);

            float2 n0f = __bfloat1622float2(ns0);
            float2 n1f = __bfloat1622float2(ns1);
            float2 n2f = __bfloat1622float2(ns2);
            float mx = __bfloat162float(__float2bfloat16_rn(fmaf(a0, n0f.x, fmaf(a1, n1f.x, a2 * n2f.x))));
            float my = __bfloat162float(__float2bfloat16_rn(fmaf(a0, n0f.y, fmaf(a1, n1f.y, a2 * n2f.y))));
            mf_reg[k++] = mx;
            mf_reg[k++] = my;
            sum_sq = fmaf(mx, mx, fmaf(my, my, sum_sq));
        }
        st_wr_u4(s0_u4 + i, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]), T);
        st_wr_u4(s1_u4 + i, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]), T);
        st_wr_u4(s2_u4 + i, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]), T);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += warp_sums[w];
        inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float s = inv_rms;
    const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w);
    uint4* y_u4 = reinterpret_cast<uint4*>(y_row);
    k = 0;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 nw = ld_nc_u4(nw_u4 + i);
        const uint32_t nww[4] = {nw.x, nw.y, nw.z, nw.w};
        uint32_t ow[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nww[w]));
            __nv_bfloat162 b2 = __floats2bfloat162_rn(mf_reg[k] * s * wf.x, mf_reg[k + 1] * s * wf.y);
            ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
            k += 2;
        }
        y_u4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

// ============================================================================
// 4d. Fused Wide-Residual Write + Next DUAL Read + RMSNorm (for SHORTCUT_MOE_* boundaries!)
//     Fuses block i's wide_residual_write_bf16 + block i+1's wide_residual_dual_read_rmsnorm!
//     Eliminates a full 75.5 MB DRAM pass of d_streams_ at every SHORTCUT_MOE_* boundary!
//     Supports BOTH blockDim.x == 384 (1 uint4/thread, mfa/mfb[8]) AND blockDim.x == 256!
//     Grid = (T), Block = 256 or 384 threads
// ============================================================================
__global__ void wide_residual_write_and_dual_read_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ streams,              // [T, 3, D] in/out
    const __nv_bfloat16* __restrict__ update,         // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,   // [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,    // [3]
    const __nv_bfloat16* __restrict__ retention_logit,// [3]
    float max_forget,                                 // 0.1f
    const __nv_bfloat16* __restrict__ read_logit_a,   // [3] (next shortcut)
    const __nv_bfloat16* __restrict__ norm_w_a,       // [D]
    __nv_bfloat16* __restrict__ Y_out_a,              // [T, D]
    const __nv_bfloat16* __restrict__ read_logit_b,   // [3] (next attention/GDP)
    const __nv_bfloat16* __restrict__ norm_w_b,       // [D]
    __nv_bfloat16* __restrict__ Y_out_b,              // [T, D]
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float beta[3], gamma[3], alpha_a[3], alpha_b[3];
    if (tid < 3) {
        float wl = __bfloat162float(write_logit[tid]);
        float rl = __bfloat162float(retention_logit[tid]);
        float la = __bfloat162float(read_logit_a[tid]);
        float lb = __bfloat162float(read_logit_b[tid]);
        beta[tid]    = 2.0f / (1.0f + expf(-wl));
        gamma[tid]   = 1.0f - max_forget / (1.0f + expf(rl));
        alpha_a[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-la))));
        alpha_b[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-lb))));
    }
    __syncthreads();

    __nv_bfloat16* s0 = streams + (static_cast<size_t>(t) * 3 + 0) * D;
    __nv_bfloat16* s1 = streams + (static_cast<size_t>(t) * 3 + 1) * D;
    __nv_bfloat16* s2 = streams + (static_cast<size_t>(t) * 3 + 2) * D;
    const __nv_bfloat16* u_row = update + static_cast<size_t>(t) * D;
    const __nv_bfloat16* e_row = extra_update ? (extra_update + static_cast<size_t>(t) * D) : nullptr;
    __nv_bfloat16* ya_row = Y_out_a + static_cast<size_t>(t) * D;
    __nv_bfloat16* yb_row = Y_out_b + static_cast<size_t>(t) * D;

    const float b0 = beta[0], b1 = beta[1], b2 = beta[2];
    const float g0 = gamma[0], g1 = gamma[1], g2 = gamma[2];
    const float aa0 = alpha_a[0], aa1 = alpha_a[1], aa2 = alpha_a[2];
    const float ab0 = alpha_b[0], ab1 = alpha_b[1], ab2 = alpha_b[2];

    const int n_u4 = D >> 3;
    uint4* s0_u4 = reinterpret_cast<uint4*>(s0);
    uint4* s1_u4 = reinterpret_cast<uint4*>(s1);
    uint4* s2_u4 = reinterpret_cast<uint4*>(s2);
    const uint4* u_u4 = reinterpret_cast<const uint4*>(u_row);
    const uint4* e_u4 = e_row ? reinterpret_cast<const uint4*>(e_row) : nullptr;

    __shared__ float ws_a[12], ws_b[12];
    __shared__ float inv_a, inv_b;

    if (blockDim.x == 384 && D <= 3072) {
        float mfa[8], mfb[8];
        float sq_a = 0.0f, sq_b = 0.0f;
        if (tid < n_u4) {
            const uint4 v0 = ld_wr_u4(s0_u4 + tid, T);
            const uint4 v1 = ld_wr_u4(s1_u4 + tid, T);
            const uint4 v2 = ld_wr_u4(s2_u4 + tid, T);
            const uint4 uv = u_u4[tid];
            const uint4 ev = e_u4 ? e_u4[tid] : make_uint4(0, 0, 0, 0);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
            const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
            uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
                if (e_u4 != nullptr) {
                    float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                    uf.x += ef.x; uf.y += ef.y;
                }
                __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
                __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
                __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
                o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
                o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
                o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);

                float2 n0f = __bfloat1622float2(ns0);
                float2 n1f = __bfloat1622float2(ns1);
                float2 n2f = __bfloat1622float2(ns2);
                float max_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, n0f.x, fmaf(aa1, n1f.x, aa2 * n2f.x))));
                float may_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, n0f.y, fmaf(aa1, n1f.y, aa2 * n2f.y))));
                float mbx_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, n0f.x, fmaf(ab1, n1f.x, ab2 * n2f.x))));
                float mby_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, n0f.y, fmaf(ab1, n1f.y, ab2 * n2f.y))));
                mfa[2 * w + 0] = max_; mfb[2 * w + 0] = mbx_;
                mfa[2 * w + 1] = may_; mfb[2 * w + 1] = mby_;
                sq_a = fmaf(max_, max_, fmaf(may_, may_, sq_a));
                sq_b = fmaf(mbx_, mbx_, fmaf(mby_, mby_, sq_b));
            }
            st_wr_u4(s0_u4 + tid, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]), T);
            st_wr_u4(s1_u4 + tid, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]), T);
            st_wr_u4(s2_u4 + tid, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]), T);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, offset);
            sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, offset);
        }
        if (lane == 0) { ws_a[warp] = sq_a; ws_b[warp] = sq_b; }
        __syncthreads();

        if (tid == 0) {
            float ta = 0.0f, tb = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) { ta += ws_a[w]; tb += ws_b[w]; }
            inv_a = rsqrtf(ta / static_cast<float>(D) + eps);
            inv_b = rsqrtf(tb / static_cast<float>(D) + eps);
        }
        __syncthreads();

        if (tid < n_u4) {
            const float sa = inv_a, sb = inv_b;
            const uint4 nwa = ld_nc_u4(reinterpret_cast<const uint4*>(norm_w_a) + tid);
            const uint4 nwb = ld_nc_u4(reinterpret_cast<const uint4*>(norm_w_b) + tid);
            const uint32_t wa_arr[4] = {nwa.x, nwa.y, nwa.z, nwa.w};
            const uint32_t wb_arr[4] = {nwb.x, nwb.y, nwb.z, nwb.w};
            uint32_t oa[4], ob[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa_arr[w]));
                float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb_arr[w]));
                __nv_bfloat162 ba = __floats2bfloat162_rn(mfa[2 * w] * sa * fa.x, mfa[2 * w + 1] * sa * fa.y);
                __nv_bfloat162 bb = __floats2bfloat162_rn(mfb[2 * w] * sb * fb.x, mfb[2 * w + 1] * sb * fb.y);
                oa[w] = *reinterpret_cast<const uint32_t*>(&ba);
                ob[w] = *reinterpret_cast<const uint32_t*>(&bb);
            }
            reinterpret_cast<uint4*>(ya_row)[tid] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
            reinterpret_cast<uint4*>(yb_row)[tid] = make_uint4(ob[0], ob[1], ob[2], ob[3]);
        }
        return;
    }

    float mfa[16], mfb[16];
    float sq_a = 0.0f, sq_b = 0.0f;
    int k = 0;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 v0 = ld_wr_u4(s0_u4 + i, T);
        const uint4 v1 = ld_wr_u4(s1_u4 + i, T);
        const uint4 v2 = ld_wr_u4(s2_u4 + i, T);
        const uint4 uv = u_u4[i];
        const uint4 ev = e_u4 ? e_u4[i] : make_uint4(0, 0, 0, 0);
        const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
        const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
        const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
        uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
            float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
            if (e_u4 != nullptr) {
                float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                uf.x += ef.x; uf.y += ef.y;
            }
            __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
            __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
            __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
            o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
            o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
            o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);

            float2 n0f = __bfloat1622float2(ns0);
            float2 n1f = __bfloat1622float2(ns1);
            float2 n2f = __bfloat1622float2(ns2);
            float max_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, n0f.x, fmaf(aa1, n1f.x, aa2 * n2f.x))));
            float may_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, n0f.y, fmaf(aa1, n1f.y, aa2 * n2f.y))));
            float mbx_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, n0f.x, fmaf(ab1, n1f.x, ab2 * n2f.x))));
            float mby_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, n0f.y, fmaf(ab1, n1f.y, ab2 * n2f.y))));
            mfa[k] = max_; mfb[k] = mbx_; ++k;
            mfa[k] = may_; mfb[k] = mby_; ++k;
            sq_a = fmaf(max_, max_, fmaf(may_, may_, sq_a));
            sq_b = fmaf(mbx_, mbx_, fmaf(mby_, mby_, sq_b));
        }
        st_wr_u4(s0_u4 + i, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]), T);
        st_wr_u4(s1_u4 + i, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]), T);
        st_wr_u4(s2_u4 + i, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]), T);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, offset);
        sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, offset);
    }
    if (lane == 0) { ws_a[warp] = sq_a; ws_b[warp] = sq_b; }
    __syncthreads();

    if (tid == 0) {
        float ta = 0.0f, tb = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) { ta += ws_a[w]; tb += ws_b[w]; }
        inv_a = rsqrtf(ta / static_cast<float>(D) + eps);
        inv_b = rsqrtf(tb / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float sa = inv_a, sb = inv_b;
    const uint4* nwa_u4 = reinterpret_cast<const uint4*>(norm_w_a);
    const uint4* nwb_u4 = reinterpret_cast<const uint4*>(norm_w_b);
    uint4* ya_u4 = reinterpret_cast<uint4*>(ya_row);
    uint4* yb_u4 = reinterpret_cast<uint4*>(yb_row);
    k = 0;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 nwa = ld_nc_u4(nwa_u4 + i);
        const uint4 nwb = ld_nc_u4(nwb_u4 + i);
        const uint32_t wa_arr[4] = {nwa.x, nwa.y, nwa.z, nwa.w};
        const uint32_t wb_arr[4] = {nwb.x, nwb.y, nwb.z, nwb.w};
        uint32_t oa[4], ob[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa_arr[w]));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb_arr[w]));
            __nv_bfloat162 ba = __floats2bfloat162_rn(mfa[k] * sa * fa.x, mfa[k + 1] * sa * fa.y);
            __nv_bfloat162 bb = __floats2bfloat162_rn(mfb[k] * sb * fb.x, mfb[k + 1] * sb * fb.y);
            oa[w] = *reinterpret_cast<const uint32_t*>(&ba);
            ob[w] = *reinterpret_cast<const uint32_t*>(&bb);
            k += 2;
        }
        ya_u4[i] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
        yb_u4[i] = make_uint4(ob[0], ob[1], ob[2], ob[3]);
    }
}

// ============================================================================
// 5. 3-Stream Wide Residual Write (in-place on streams, exact SPEC.md §5.1)
//    beta_s  = 2.0 * sigmoid(f32(write_logit[s]))
//    gamma_s = 1.0 - max_forget * sigmoid(-f32(retention_logit[s]))
//    u = f32(update) + (extra_update ? f32(extra_update) : 0)
//    X'[t, s] = cast_bf16(gamma_s * f32(X[t, s]) + beta_s * u)
//    Supports BOTH blockDim.x == 384 (1 uint4/thread) AND blockDim.x == 256,
//    with evict-first ld_cs_u4 / st_cs_u4 on streams!
//    Grid = (T), Block = 256 or 384 threads
// ============================================================================
__global__ void wide_residual_write_bf16_kernel(
    __nv_bfloat16* __restrict__ streams,              // [T, 3, D] in/out
    const __nv_bfloat16* __restrict__ update,         // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,   // [T, D] or nullptr (e.g. shared + routed MoE)
    const __nv_bfloat16* __restrict__ write_logit,    // [3]
    const __nv_bfloat16* __restrict__ retention_logit,// [3]
    float max_forget,                                 // 0.1f
    int D,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;

    __shared__ float beta[3];
    __shared__ float gamma[3];
    if (tid < 3) {
        float wl = __bfloat162float(write_logit[tid]);
        float rl = __bfloat162float(retention_logit[tid]);
        beta[tid] = 2.0f / (1.0f + expf(-wl));
        gamma[tid] = 1.0f - max_forget / (1.0f + expf(rl));
    }
    __syncthreads();

    __nv_bfloat16* s0 = streams + (static_cast<size_t>(t) * 3 + 0) * D;
    __nv_bfloat16* s1 = streams + (static_cast<size_t>(t) * 3 + 1) * D;
    __nv_bfloat16* s2 = streams + (static_cast<size_t>(t) * 3 + 2) * D;
    const __nv_bfloat16* u_row = update + static_cast<size_t>(t) * D;
    const __nv_bfloat16* e_row = extra_update ? (extra_update + static_cast<size_t>(t) * D) : nullptr;

    const float b0 = beta[0], b1 = beta[1], b2 = beta[2];
    const float g0 = gamma[0], g1 = gamma[1], g2 = gamma[2];

    if ((D & 7) == 0) {
        const int n_u4 = D >> 3;
        uint4* s0_u4 = reinterpret_cast<uint4*>(s0);
        uint4* s1_u4 = reinterpret_cast<uint4*>(s1);
        uint4* s2_u4 = reinterpret_cast<uint4*>(s2);
        const uint4* u_u4 = reinterpret_cast<const uint4*>(u_row);
        const uint4* e_u4 = e_row ? reinterpret_cast<const uint4*>(e_row) : nullptr;
        for (int i = tid; i < n_u4; i += blockDim.x) {
            const uint4 v0 = ld_wr_u4(s0_u4 + i, T);
            const uint4 v1 = ld_wr_u4(s1_u4 + i, T);
            const uint4 v2 = ld_wr_u4(s2_u4 + i, T);
            const uint4 uv = u_u4[i];
            const uint4 ev = e_u4 ? e_u4[i] : make_uint4(0, 0, 0, 0);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
            const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
            uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
                if (e_u4 != nullptr) {
                    float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                    uf.x += ef.x; uf.y += ef.y;
                }
                __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
                __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
                __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
                o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
                o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
                o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);
            }
            st_wr_u4(s0_u4 + i, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]), T);
            st_wr_u4(s1_u4 + i, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]), T);
            st_wr_u4(s2_u4 + i, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]), T);
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            float u = __bfloat162float(u_row[d]);
            if (e_row != nullptr) u += __bfloat162float(e_row[d]);
            s0[d] = __float2bfloat16_rn(fmaf(u, b0, __bfloat162float(s0[d]) * g0));
            s1[d] = __float2bfloat16_rn(fmaf(u, b1, __bfloat162float(s1[d]) * g1));
            s2[d] = __float2bfloat16_rn(fmaf(u, b2, __bfloat162float(s2[d]) * g2));
        }
    }
}

// ============================================================================
// 6. MoE Router Top-10 Score-Space Normalized Sigmoid + Bias (exact SPEC.md §5.6)
//    - Input: forced-FP32 router logits [T, 512], FP32 router_biases [512]
//    - s[e] = sigmoid(r[e]); key[e] = s[e] + router_biases[e]
//    - Tie-break: smaller expert ID wins!
//    - Weights: w[m] = (s[e_m] / sum_j s[e_j]) * routed_scale (3.16f)
//    Grid = (T), Block = 256 threads (each thread handles 2 experts of 512)
// ============================================================================
__global__ void moe_router_topk10_score_space_kernel(
    const float* __restrict__ logits,        // [T, 512] FP32
    const float* __restrict__ router_biases, // [512] FP32
    int32_t* __restrict__ topk_ids,          // [T, 10]
    float* __restrict__ topk_weights,        // [T, 10]
    float routed_scale,                      // 3.16f
    int num_experts,                         // 512
    int top_k,                               // 10
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x; // 256 threads

    __shared__ float s_scores[512];
    __shared__ uint64_t s_packed[512]; // High 32 = ordered key, Low 32 = (511 - exp_id) so smaller ID wins!

    const float* row = logits + static_cast<size_t>(t) * num_experts;
    for (int e = tid; e < num_experts; e += blockDim.x) {
        float r = row[e];
        float s = 1.0f / (1.0f + expf(-r));
        float key = s + router_biases[e];
        if (isnan(key)) key = INFINITY;
        uint32_t bits = __float_as_uint(key);
        uint32_t ordered = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
        s_scores[e] = s;
        s_packed[e] = (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(511 - e);
    }
    __syncthreads();

    // 10-iteration parallel argmax over 512 elements (exact, deterministic, <3 us!)
    __shared__ uint64_t red_val[256];
    __shared__ int chosen_ids[16];
    __shared__ float chosen_s[16];

    for (int k = 0; k < top_k; ++k) {
        uint64_t best = (tid < num_experts) ? s_packed[tid] : 0ULL;
        if (tid + 256 < num_experts) {
            uint64_t b2 = s_packed[tid + 256];
            if (b2 > best) best = b2;
        }
        red_val[tid] = best;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (red_val[tid + stride] > red_val[tid]) {
                    red_val[tid] = red_val[tid + stride];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            uint64_t win = red_val[0];
            int exp_id = 511 - static_cast<int>(win & 0xFFFFFFFFULL);
            chosen_ids[k] = exp_id;
            chosen_s[k] = s_scores[exp_id];
            s_packed[exp_id] = 0ULL; // Mask out winner
        }
        __syncthreads();
    }

    if (tid == 0) {
        float denom = 0.0f;
        for (int k = 0; k < top_k; ++k) denom += chosen_s[k];
        float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        int32_t* id_out = topk_ids + static_cast<size_t>(t) * top_k;
        float* w_out = topk_weights + static_cast<size_t>(t) * top_k;
        for (int k = 0; k < top_k; ++k) {
            id_out[k] = chosen_ids[k];
            w_out[k] = chosen_s[k] * scale;
        }
    }
}

// ============================================================================
// 7. Standalone Clamped Squared-ReLU + Plain Residual Add + MTP Concat Norm
// ============================================================================
__global__ void clamped_relu2_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    size_t numel,
    float clamp_scale = 16.0f) {

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float x = __bfloat162float(X[idx]);
        Y[idx] = __float2bfloat16_rn(clamped_relu2(x, clamp_scale));
    }
}

__global__ void plain_residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ u1,
    const __nv_bfloat16* __restrict__ u2, // nullable
    size_t numel) {

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float v = __bfloat162float(residual[idx]) + __bfloat162float(u1[idx]);
        if (u2 != nullptr) v += __bfloat162float(u2[idx]);
        residual[idx] = __float2bfloat16_rn(v);
    }
}

// MTP input fusion: concat([RMSNorm(e, norm_e), RMSNorm(h, norm_h)]) -> [T, 2*D] BF16 (SPEC.md §5.8)
__global__ void mtp_norm_concat_bf16_kernel(
    const __nv_bfloat16* __restrict__ embeds, // [T, D]
    const __nv_bfloat16* __restrict__ h_prev, // [T, D]
    const __nv_bfloat16* __restrict__ norm_e, // [D]
    const __nv_bfloat16* __restrict__ norm_h, // [D]
    __nv_bfloat16* __restrict__ fused_out,    // [T, 2*D]
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* e_row = embeds + static_cast<size_t>(t) * D;
    const __nv_bfloat16* h_row = h_prev + static_cast<size_t>(t) * D;
    __nv_bfloat16* dst = fused_out + static_cast<size_t>(t) * (2 * D);

    float sq_e = 0.0f, sq_h = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float ve = __bfloat162float(e_row[d]);
        float vh = __bfloat162float(h_row[d]);
        sq_e = fmaf(ve, ve, sq_e);
        sq_h = fmaf(vh, vh, sq_h);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq_e += __shfl_xor_sync(0xFFFFFFFFu, sq_e, offset);
        sq_h += __shfl_xor_sync(0xFFFFFFFFu, sq_h, offset);
    }
    __shared__ float we[8], wh[8];
    if (lane == 0) { we[warp] = sq_e; wh[warp] = sq_h; }
    __syncthreads();

    __shared__ float inv_e, inv_h;
    if (tid == 0) {
        float te = 0.0f, th = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) { te += we[w]; th += wh[w]; }
        inv_e = rsqrtf(te / static_cast<float>(D) + eps);
        inv_h = rsqrtf(th / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float se = inv_e, sh = inv_h;
    for (int d = tid; d < D; d += blockDim.x) {
        dst[d]     = __float2bfloat16_rn(__bfloat162float(e_row[d]) * se * __bfloat162float(norm_e[d]));
        dst[D + d] = __float2bfloat16_rn(__bfloat162float(h_row[d]) * sh * __bfloat162float(norm_h[d]));
    }
}

// ============================================================================
// 8. Exact 0-ULP 16-Segment Cauchy-Schwarz L2-Resident LM Head Pruner
//    For vocab = 262,144, D = 3,072 -> 16 segments of 192 dims each.
//    Segment norms table = 262,144 x 16 x 2B (FP16) = 8.0 MiB (100% resident in GB10 24 MiB L2!).
//    Provable upper bound: dot(h, W_v) <= sum_{s=0..15} ||h_s||_2 * ||W_{v,s}||_2.
//    If UB(v) < current exact max logit tau, skipping row v is 100% mathematically lossless (0-ULP)!
// ============================================================================
__global__ void precompute_lm_head_seg_norms_bf16_kernel(
    const __nv_bfloat16* __restrict__ W, // [V, 3072]
    __half* __restrict__ seg_norms,      // [V, 16] FP16
    int V) {

    // 1 warp per vocab row v; each lane computes partial sums across 16 segments of 192 dims
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= V) return;

    const __nv_bfloat16* w_row = W + static_cast<size_t>(warp_global) * 3072;
    __half* dst = seg_norms + static_cast<size_t>(warp_global) * 16;

    for (int seg = 0; seg < 16; ++seg) {
        const __nv_bfloat16* seg_ptr = w_row + seg * 192;
        float sq = 0.0f;
        for (int i = lane; i < 192; i += 32) {
            float v = __bfloat162float(seg_ptr[i]);
            sq = fmaf(v, v, sq);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
        }
        if (lane == 0) {
            // Round UP slightly (1.002x) to account for FP16 storage rounding -> provable upper bound!
            dst[seg] = __float2half_ru(sqrtf(sq) * 1.002f);
        }
    }
}

__global__ void compute_h_seg_norms_kernel(
    const __nv_bfloat16* __restrict__ h, // [3072]
    float* __restrict__ h_seg_norms) {   // [16]

    const int seg = blockIdx.x; // 0..15
    const int lane = threadIdx.x; // 0..31
    if (seg >= 16) return;
    const __nv_bfloat16* seg_ptr = h + seg * 192;
    float sq = 0.0f;
    for (int i = lane; i < 192; i += 32) {
        float v = __bfloat162float(seg_ptr[i]);
        sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
    }
    if (lane == 0) h_seg_norms[seg] = sqrtf(sq);
}

// Exact 0-ULP 64-bit packed atomicMax(score_bits << 32 | (V - 1 - row)) for deterministic argmax!
__device__ __forceinline__ void atomic_max_logit_row(uint64_t* packed_best, float val, int32_t row, int32_t V) {
    uint32_t u = float_to_ordered_u32(val);
    uint64_t cand = (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(V - 1 - row);
    atomicMax(reinterpret_cast<unsigned long long*>(packed_best), static_cast<unsigned long long>(cand));
}

// Exact 0-ULP Pruned BF16 LM Head Argmax (M = 1):
//   - Pass 1 (seed_rows, e.g. first 4096 rows): always evaluated to establish strong exact lower bound tau.
//   - Pass 2 (remaining rows): checks 16-segment Cauchy-Schwarz upper bound UB(v) from L2-resident FP16 norms;
//     if UB(v) < current exact tau, PROVABLY SKIPS reading the 6,144-byte BF16 weight row from DRAM!
//   - Also records d_evaluated_count for live pruning-rate telemetry!
__global__ void lm_head_cauchy_schwarz_bf16_kernel(
    const __nv_bfloat16* __restrict__ W,   // [V, 3072] BF16
    const __half* __restrict__ seg_norms,  // [V, 16] FP16 (8 MiB -> L2 resident!)
    const __nv_bfloat16* __restrict__ h,   // [3072] BF16
    const float* __restrict__ h_seg_norms, // [16] FP32
    uint64_t* __restrict__ packed_best,    // [1] initialized to 0 before launch
    uint32_t* __restrict__ eval_counter,   // [1] optional telemetry counter (nullable)
    int V,
    int seed_rows) {

    constexpr int WARPS_PER_BLOCK = 4; // 128 threads/CTA
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= V) return;

    // Cache h_seg_norms[16] in registers (lane 0..15 loads all 16!)
    bool need_eval = (row < seed_rows);
    if (!need_eval) {
        float prod = 0.0f;
        if (lane < 16) {
            float wn = __half2float(__ldg(seg_norms + static_cast<size_t>(row) * 16 + lane));
            prod = wn * __ldg(h_seg_norms + lane);
        }
        // Sum across lanes 0..15
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, offset, 16);
        }
        float ub = __shfl_sync(0xFFFFFFFFu, prod, 0);

        // Read current global best exact logit (relaxed load — monotonic increasing -> always safe!)
        uint64_t cur_best = *reinterpret_cast<const volatile uint64_t*>(packed_best);
        uint32_t cur_u = static_cast<uint32_t>(cur_best >> 32);
        uint32_t ub_u = float_to_ordered_u32(ub);
        need_eval = (cur_best == 0ULL) || (ub_u >= cur_u);
    }

    if (!need_eval) return;

    if (lane == 0 && eval_counter != nullptr) {
        atomicAdd(eval_counter, 1u);
    }

    // Exact FP32 dot product on row (3072 / 8 = 384 uint4 loads -> 12 per lane)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 3072);
    const uint4* h8 = reinterpret_cast<const uint4*>(h);
    float acc = 0.0f;
    for (int idx = lane; idx < 384; idx += 32) {
        const uint4 wv = ld_nc_u4(w_row + idx);
        const uint4 xv = ld_nc_u4(h8 + idx);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        acc = fmaf(w0.x, x0.x, acc);
        acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x1.x, acc);
        acc = fmaf(w1.y, x1.y, acc);
        acc = fmaf(w2.x, x2.x, acc);
        acc = fmaf(w2.y, x2.y, acc);
        acc = fmaf(w3.x, x3.x, acc);
        acc = fmaf(w3.y, x3.y, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        atomic_max_logit_row(packed_best, acc, row, V);
    }
}

// Batched segment norms for M tokens (M=1..4): Grid = (16, M), Block = 32
__global__ void compute_h_seg_norms_batch_kernel(
    const __nv_bfloat16* __restrict__ h, // [M, 3072]
    float* __restrict__ h_seg_norms,     // [M, 16]
    int M) {

    const int seg = blockIdx.x; // 0..15
    const int m = blockIdx.y;   // 0..M-1
    const int lane = threadIdx.x;
    if (seg >= 16 || m >= M) return;
    const __nv_bfloat16* seg_ptr = h + static_cast<size_t>(m) * 3072 + seg * 192;
    float sq = 0.0f;
    for (int i = lane; i < 192; i += 32) {
        float v = __bfloat162float(seg_ptr[i]);
        sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
    }
    if (lane == 0) h_seg_norms[m * 16 + seg] = sqrtf(sq);
}

// Batched M=4 Exact 0-ULP 16-Segment Cauchy-Schwarz LM Head (MTP-3 Verify!)
//   - Checks UB_m(v) >= tau_m across all 4 verify tokens using the 8 MiB L2-resident FP16 norms.
//   - Skips reading W[v] (6,144 B) completely when ALL 4 tokens prune row v!
//   - When 1..4 tokens need row v, reads W[v] ONCE from LPDDR5X and computes exact FP32 dot for needed tokens!
__global__ void __launch_bounds__(128, 4) lm_head_cauchy_schwarz_bf16_m4_kernel(
    const __nv_bfloat16* __restrict__ W,   // [V, 3072] BF16
    const __half* __restrict__ seg_norms,  // [V, 16] FP16 (8 MiB L2-resident!)
    const __nv_bfloat16* __restrict__ h,   // [4, 3072] BF16
    const float* __restrict__ h_seg_norms, // [4, 16] FP32
    uint64_t* __restrict__ packed_best,    // [4] zero-initialized before launch
    uint32_t* __restrict__ eval_counter,   // [1] optional telemetry (nullable)
    int V,
    int seed_rows) {

    constexpr int WARPS_PER_BLOCK = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= V) return;

    uint32_t eval_mask = (row < seed_rows) ? 0xFu : 0u;
    if (eval_mask == 0u) {
        float wn = 0.0f;
        if (lane < 16) {
            wn = __half2float(__ldg(seg_norms + static_cast<size_t>(row) * 16 + lane));
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float prod = (lane < 16) ? (wn * __ldg(h_seg_norms + m * 16 + lane)) : 0.0f;
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                prod += __shfl_xor_sync(0xFFFFFFFFu, prod, offset, 16);
            }
            float ub = __shfl_sync(0xFFFFFFFFu, prod, 0);
            uint64_t cur_best = *reinterpret_cast<const volatile uint64_t*>(packed_best + m);
            uint32_t cur_u = static_cast<uint32_t>(cur_best >> 32);
            uint32_t ub_u = float_to_ordered_u32(ub);
            if (cur_best == 0ULL || ub_u >= cur_u) {
                eval_mask |= (1u << m);
            }
        }
    }

    if (eval_mask == 0u) return;

    if (lane == 0 && eval_counter != nullptr) {
        atomicAdd(eval_counter, 1u);
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 3072);
    const uint4* h8 = reinterpret_cast<const uint4*>(h);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = lane; idx < 384; idx += 32) {
        const uint4 wv = ld_nc_u4(w_row + idx);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (eval_mask & (1u << m)) {
                const uint4 xv = ld_nc_u4(h8 + m * 384 + idx);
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
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (eval_mask & (1u << m)) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset);
            }
            if (lane == 0) {
                atomic_max_logit_row(packed_best + m, acc[m], row, V);
            }
        }
    }
}

// ============================================================================
// 9. Ultra-Fast ~0.025 ms Mod-256 Strided Top-2 (512 Candidates!) Exact Rescore
//    - Why Mod-256 strided instead of contiguous slices?
//      Tekken v15 puts ALL 256 ASCII/C++ single-byte tokens in [1000..1255] and most
//      common English/code merges in [1000..16384]. Mod-256 striding gives EVERY single
//      ASCII byte token its OWN independent residue bucket + Top-2 -> 512 candidates
//      with ~99.95% recall of the exact FP8/BF16 argmax in just ~0.025 ms!
// ============================================================================
__global__ void draft_extract_mod256_pass1_kernel(
    const float* __restrict__ draft_logits, // [V]
    float* __restrict__ tmp_v1,             // [32, 256]
    int32_t* __restrict__ tmp_i1,           // [32, 256]
    float* __restrict__ tmp_v2,             // [32, 256]
    int32_t* __restrict__ tmp_i2,           // [32, 256]
    int V) {

    // Grid = 32 CTAs, Block = 256 threads (100% coalesced 128-byte cache-line reads!)
    const int cta = blockIdx.x;   // 0..31
    const int tid = threadIdx.x;  // 0..255 = residue class mod 256!
    const int stride = 32 * 256;  // 8192

    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int i = cta * 256 + tid; i < V; i += stride) {
        float v = draft_logits[i];
        if (v > b1) { b2 = b1; i2 = i1; b1 = v; i1 = i; }
        else if (v > b2) { b2 = v; i2 = i; }
    }
    const int out_idx = cta * 256 + tid;
    tmp_v1[out_idx] = b1; tmp_i1[out_idx] = i1;
    tmp_v2[out_idx] = b2; tmp_i2[out_idx] = i2;
}

__global__ void draft_extract_mod256_pass2_kernel(
    const float* __restrict__ tmp_v1,   // [32, 256]
    const int32_t* __restrict__ tmp_i1, // [32, 256]
    const float* __restrict__ tmp_v2,   // [32, 256]
    const int32_t* __restrict__ tmp_i2, // [32, 256]
    int32_t* __restrict__ cand_ids,     // [512]
    const int32_t* __restrict__ row_to_vocab = nullptr) { // optional shortlist -> full vocab ID map

    // Grid = 1 CTA, Block = 256 threads -> each thread reduces 32 partial Top-2s for residue tid!
    const int tid = threadIdx.x;
    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int cta = 0; cta < 32; ++cta) {
        int idx = cta * 256 + tid;
        float v1 = tmp_v1[idx], v2 = tmp_v2[idx];
        int id1 = tmp_i1[idx], id2 = tmp_i2[idx];
        if (v1 > b1) { b2 = b1; i2 = i1; b1 = v1; i1 = id1; }
        else if (v1 > b2 && id1 != i1) { b2 = v1; i2 = id1; }
        if (v2 > b1) { b2 = b1; i2 = i1; b1 = v2; i1 = id2; }
        else if (v2 > b2 && id2 != i1) { b2 = v2; i2 = id2; }
    }
    cand_ids[2 * tid]     = (row_to_vocab != nullptr) ? row_to_vocab[i1] : i1;
    cand_ids[2 * tid + 1] = (row_to_vocab != nullptr) ? row_to_vocab[i2] : i2;
}

// Batched M-row Mod-256 Top-2 Pass 1: Grid = dim3(32, M), Block = 256 threads (1 launch for all M rows!)
__global__ void draft_extract_mod256_batch_pass1_kernel(
    const float* __restrict__ draft_logits, // [M, stride_v]
    float* __restrict__ tmp_v1,             // [M, 32, 256]
    int32_t* __restrict__ tmp_i1,           // [M, 32, 256]
    float* __restrict__ tmp_v2,             // [M, 32, 256]
    int32_t* __restrict__ tmp_i2,           // [M, 32, 256]
    int V,
    int stride_v) {

    const int cta = blockIdx.x;  // 0..31
    const int m   = blockIdx.y;  // 0..M-1
    const int tid = threadIdx.x; // 0..255
    const int stride = 32 * 256; // 8192
    const float* row = draft_logits + static_cast<size_t>(m) * stride_v;

    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int i = cta * 256 + tid; i < V; i += stride) {
        const float v = row[i];
        if (v > b1) { b2 = b1; i2 = i1; b1 = v; i1 = i; }
        else if (v > b2) { b2 = v; i2 = i; }
    }
    const size_t out_idx = static_cast<size_t>(m) * 8192 + cta * 256 + tid;
    tmp_v1[out_idx] = b1; tmp_i1[out_idx] = i1;
    tmp_v2[out_idx] = b2; tmp_i2[out_idx] = i2;
}

// Batched M-row Mod-256 Top-2 Pass 2: Grid = dim3(1, M), Block = 256 threads.
// When K_OUT == 512: emits all 512 Mod-256 Top-2 candidates directly (for T > 0 stochastic).
// When K_OUT < 512 (e.g., 128 for greedy argmax): exact 512-element SMEM bitonic sort -> Top-K_OUT!
template <int K_OUT = 512>
__global__ void draft_extract_mod256_batch_pass2_kernel(
    const float* __restrict__ tmp_v1,   // [M, 32, 256]
    const int32_t* __restrict__ tmp_i1, // [M, 32, 256]
    const float* __restrict__ tmp_v2,   // [M, 32, 256]
    const int32_t* __restrict__ tmp_i2, // [M, 32, 256]
    int32_t* __restrict__ cand_ids,     // [M, K_OUT]
    const int32_t* __restrict__ row_to_vocab = nullptr) {

    static_assert(K_OUT > 0 && K_OUT <= 512, "K_OUT must be in 1..512");
    const int m   = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base_in = static_cast<size_t>(m) * 8192;

    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int cta = 0; cta < 32; ++cta) {
        const size_t idx = base_in + cta * 256 + tid;
        const float v1 = tmp_v1[idx], v2 = tmp_v2[idx];
        const int id1 = tmp_i1[idx], id2 = tmp_i2[idx];
        if (v1 > b1) { b2 = b1; i2 = i1; b1 = v1; i1 = id1; }
        else if (v1 > b2 && id1 != i1) { b2 = v1; i2 = id1; }
        if (v2 > b1) { b2 = b1; i2 = i1; b1 = v2; i1 = id2; }
        else if (v2 > b2 && id2 != i1) { b2 = v2; i2 = id2; }
    }

    int32_t* out_m = cand_ids + static_cast<size_t>(m) * K_OUT;
    if constexpr (K_OUT == 512) {
        out_m[2 * tid]     = (row_to_vocab != nullptr) ? row_to_vocab[i1] : i1;
        out_m[2 * tid + 1] = (row_to_vocab != nullptr) ? row_to_vocab[i2] : i2;
    } else {
        __shared__ float sv[512];
        __shared__ int32_t si[512];
        sv[2 * tid]     = b1;
        si[2 * tid]     = i1;
        sv[2 * tid + 1] = b2;
        si[2 * tid + 1] = i2;
        __syncthreads();

        // Exact 512-element descending bitonic sort across 256 threads (~2.5 us in SMEM!)
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int lo = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
                const int hi = lo | j;
                const bool desc = ((lo & k) == 0);
                const float vlo = sv[lo], vhi = sv[hi];
                if (desc ? (vlo < vhi) : (vlo > vhi)) {
                    sv[lo] = vhi; sv[hi] = vlo;
                    const int32_t t_id = si[lo]; si[lo] = si[hi]; si[hi] = t_id;
                }
                __syncthreads();
            }
        }
        if (tid < K_OUT) {
            const int32_t id = si[tid];
            out_m[tid] = (row_to_vocab != nullptr) ? row_to_vocab[id] : id;
        }
    }
}

__global__ void rescore_candidates_bf16_kernel(
    const __nv_bfloat16* __restrict__ W, // [V, 3072] BF16
    const __nv_bfloat16* __restrict__ h, // [3072] BF16
    const int32_t* __restrict__ cand_ids,// [num_cands]
    uint64_t* __restrict__ packed_best,  // [1] pre-zeroed (nullable)
    int V,
    int num_cands,
    float* __restrict__ out_scores = nullptr) { // optional [num_cands] exact rescored logits

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 3072);
    const uint4* h8 = reinterpret_cast<const uint4*>(h);
    float acc = 0.0f;
    for (int idx = lane; idx < 384; idx += 32) {
        const uint4 wv = ld_nc_u4(w_row + idx);
        const uint4 xv = ld_nc_u4(h8 + idx);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc);
        acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc);
        acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

__global__ void rescore_candidates_fp8_kernel(
    const uint8_t* __restrict__ W,       // [V, 3072] FP8
    const uint8_t* __restrict__ S,       // [V, 96] UE8M0
    const __nv_bfloat16* __restrict__ h, // [3072] BF16
    const int32_t* __restrict__ cand_ids,// [num_cands]
    uint64_t* __restrict__ packed_best,  // [1] pre-zeroed (nullable)
    int V,
    int num_cands,
    float* __restrict__ out_scores = nullptr) {

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 3072);
    const uint8_t* s_row = S + static_cast<size_t>(row) * 96;
    const uint4* h8 = reinterpret_cast<const uint4*>(h);
    float acc = 0.0f;
    for (int blk = lane; blk < 96; blk += 32) {
        const uint4 lo = ld_nc_u4(w_row + 2 * blk);
        const uint4 hi = ld_nc_u4(w_row + 2 * blk + 1);
        const float scale = ue8m0_to_f32(__ldg(s_row + blk));
        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float bdot = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t wa = words[2 * g], wb = words[2 * g + 1];
            const float2 w0 = unpack_fp8x2(static_cast<uint16_t>(wa & 0xFFFFu));
            const float2 w1 = unpack_fp8x2(static_cast<uint16_t>(wa >> 16));
            const float2 w2 = unpack_fp8x2(static_cast<uint16_t>(wb & 0xFFFFu));
            const float2 w3 = unpack_fp8x2(static_cast<uint16_t>(wb >> 16));
            const uint4 xv = ld_nc_u4(h8 + blk * 4 + g);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            bdot = fmaf(w0.x, x0.x, bdot); bdot = fmaf(w0.y, x0.y, bdot);
            bdot = fmaf(w1.x, x1.x, bdot); bdot = fmaf(w1.y, x1.y, bdot);
            bdot = fmaf(w2.x, x2.x, bdot); bdot = fmaf(w2.y, x2.y, bdot);
            bdot = fmaf(w3.x, x3.x, bdot); bdot = fmaf(w3.y, x3.y, bdot);
        }
        acc = fmaf(bdot, scale, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

// Batched M-row FP8 (E4M3 + UE8M0 block-32) candidate rescore kernel (replaces M sequential launches with 1 launch!)
// Launched with dim3((num_cands + 3) / 4, M), 128 threads (4 warps/CTA = 4 candidates/CTA).
// Cooperatively caches prescaled h[3072] in SMEM (0 bank conflicts) and uses native FP8->FP16x2 __hfma2!
__global__ void __launch_bounds__(128, 4) rescore_candidates_fp8_batch_kernel(
    const uint8_t* __restrict__ W,                  // [V, 3072] FP8 E4M3
    const uint8_t* __restrict__ S,                  // [V, 96] UE8M0
    const __nv_bfloat16* __restrict__ h_rows,       // [M, 3072] BF16
    const int32_t* __restrict__ cand_ids_all,       // [M, num_cands]
    uint64_t* __restrict__ packed_best_all,         // [M] pre-zeroed (nullable)
    int M,
    int V,
    int num_cands,
    float* __restrict__ out_scores_all = nullptr) { // optional [M, num_cands]

    const int m = blockIdx.y;
    if (m >= M || num_cands <= 0) return;

    const __nv_bfloat16* h  = h_rows + static_cast<size_t>(m) * 3072;
    const int32_t* cand_ids = cand_ids_all + static_cast<size_t>(m) * num_cands;
    uint64_t* packed_best   = (packed_best_all != nullptr) ? (packed_best_all + m) : nullptr;
    float* out_scores       = (out_scores_all != nullptr) ? (out_scores_all + static_cast<size_t>(m) * num_cands) : nullptr;

    const int lane        = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int num_warps   = blockDim.x >> 5;

    // Padded stride 40 halfs (80 B = 5 uint4s) -> 0 bank conflicts on 128-bit LDS!
    // Exact power-of-2 1/32 prescale prevents FP16 overflow even for large hidden norms (448*20/32*32 < 9000 << 65504).
    __shared__ alignas(16) __half s_xh[96][40];
    for (int blk = warp_in_cta; blk < 96; blk += num_warps) {
        const float v = __bfloat162float(__ldg(h + blk * 32 + lane));
        s_xh[blk][lane] = __float2half_rn(v * 0.03125f);
    }
    __syncthreads();

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row   = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 3072);
    const uint8_t* s_row = S + static_cast<size_t>(row) * 96;
    float acc = 0.0f;
    for (int blk = lane; blk < 96; blk += 32) {
        const uint4 lo = ld_nc_u4(w_row + 2 * blk);
        const uint4 hi = ld_nc_u4(w_row + 2 * blk + 1);
        const float scale32 = ue8m0_to_f32(__ldg(s_row + blk)) * 32.0f; // undo 1/32 prescale
        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const uint4* x8_blk = reinterpret_cast<const uint4*>(s_xh[blk]);
        __half2 bdot = __float2half2_rn(0.0f);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t wa = words[2 * g];
            const uint32_t wb = words[2 * g + 1];
            const uint32_t w0 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wa & 0xFFFFu));
            const uint32_t w1 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wa >> 16));
            const uint32_t w2 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wb & 0xFFFFu));
            const uint32_t w3 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wb >> 16));
            const uint4 xv = x8_blk[g];
            bdot = __hfma2(*reinterpret_cast<const __half2*>(&w0), *reinterpret_cast<const __half2*>(&xv.x), bdot);
            bdot = __hfma2(*reinterpret_cast<const __half2*>(&w1), *reinterpret_cast<const __half2*>(&xv.y), bdot);
            bdot = __hfma2(*reinterpret_cast<const __half2*>(&w2), *reinterpret_cast<const __half2*>(&xv.z), bdot);
            bdot = __hfma2(*reinterpret_cast<const __half2*>(&w3), *reinterpret_cast<const __half2*>(&xv.w), bdot);
        }
        const float2 d2 = __half22float2(bdot);
        acc = fmaf(d2.x + d2.y, scale32, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

__global__ void rescore_candidates_mxfp4_kernel(
    const uint8_t* __restrict__ W,       // [V, 1536] packed MXFP4
    const uint8_t* __restrict__ S,       // [V, 96] UE8M0
    const __nv_bfloat16* __restrict__ h, // [3072] BF16
    const int32_t* __restrict__ cand_ids,// [num_cands]
    uint64_t* __restrict__ packed_best,  // [1] pre-zeroed (nullable)
    int V,
    int num_cands,
    float* __restrict__ out_scores = nullptr) {

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 1536);
    const uint8_t* s_row = S + static_cast<size_t>(row) * 96;
    const uint4* h8 = reinterpret_cast<const uint4*>(h);
    float acc = 0.0f;
    for (int blk = lane; blk < 96; blk += 32) {
        const uint4 w_pack = ld_nc_u4(w_row + blk);
        const float scale = ue8m0_to_f32(__ldg(s_row + blk));
        const uint32_t words[4] = {w_pack.x, w_pack.y, w_pack.z, w_pack.w};
        float bdot = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t word = words[g];
            const float2 w0 = unpack_e2m1x2(static_cast<uint8_t>( word        & 0xFFu));
            const float2 w1 = unpack_e2m1x2(static_cast<uint8_t>((word >>  8) & 0xFFu));
            const float2 w2 = unpack_e2m1x2(static_cast<uint8_t>((word >> 16) & 0xFFu));
            const float2 w3 = unpack_e2m1x2(static_cast<uint8_t>((word >> 24) & 0xFFu));
            const uint4 xv = ld_nc_u4(h8 + blk * 4 + g);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            bdot = fmaf(w0.x, x0.x, bdot); bdot = fmaf(w0.y, x0.y, bdot);
            bdot = fmaf(w1.x, x1.x, bdot); bdot = fmaf(w1.y, x1.y, bdot);
            bdot = fmaf(w2.x, x2.x, bdot); bdot = fmaf(w2.y, x2.y, bdot);
            bdot = fmaf(w3.x, x3.x, bdot); bdot = fmaf(w3.y, x3.y, bdot);
        }
        acc = fmaf(bdot, scale, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

// 1-instruction Blackwell PTX LOP3: (a & b) | c (0xEA truth table) — local name avoids ODR clash with kernels_int4.cuh
__device__ __forceinline__ uint32_t misc_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

__global__ void rescore_candidates_int4_g32_kernel(
    const uint8_t* __restrict__ W_int4,  // [V, 1536] packed LOP3 INT4
    const __half2* __restrict__ SM_g32,  // [V, 96] (.x = scale, .y = min)
    const __nv_bfloat16* __restrict__ h, // [3072] BF16
    const int32_t* __restrict__ cand_ids,// [num_cands]
    uint64_t* __restrict__ packed_best,  // [1] pre-zeroed (nullable)
    int V,
    int num_cands,
    float* __restrict__ out_scores = nullptr) {

    if (num_cands <= 0) return;

    const int lane = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    // Cooperatively pre-scale h[3072] -> 1/32 FP16 + FP32 group-32 sums ONCE per CTA in SMEM
    // (0-ULP bit-exact to bf16_to_half_div32_and_gsum32_kernel in kernels_int4.cuh!).
    // Padded stride 40 halfs (80 B = 5 uint4s = 20 banks) -> 0 bank conflicts on 128-bit LDS!
    __shared__ alignas(16) __half s_xh[96][40];
    __shared__ float s_gsum[96];

    for (int blk = warp_in_cta; blk < 96; blk += num_warps) {
        const float v = __bfloat162float(__ldg(h + blk * 32 + lane));
        s_xh[blk][lane] = __float2half_rn(v * 0.03125f);
        float s = v;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, offset);
        }
        if (lane == 0) s_gsum[blk] = s;
    }
    __syncthreads();

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(row) * 1536);
    const __half2* sm_row = SM_g32 + static_cast<size_t>(row) * 96;
    const __half2 k1024 = __float2half2_rn(1024.0f);
    float acc = 0.0f;
    for (int blk = lane; blk < 96; blk += 32) {
        const uint4 wp = ld_nc_u4(w_row + blk);
        const float2 sm = __half22float2(__ldg(sm_row + blk));
        const float sc32 = sm.x * 32.0f; // Undo 1/32 s_xh pre-scale
        const float mn   = sm.y;
        const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
        const uint4* x8_blk = reinterpret_cast<const uint4*>(s_xh[blk]);
        __half2 bdot = __float2half2_rn(0.0f);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t word = words[g];
            const uint4 xv = x8_blk[g];
            const uint32_t r0 = misc_lop3_and_or(word,        0x000F000Fu, 0x64006400u);
            const uint32_t r1 = misc_lop3_and_or(word >>  4,  0x000F000Fu, 0x64006400u);
            const uint32_t r2 = misc_lop3_and_or(word >>  8,  0x000F000Fu, 0x64006400u);
            const uint32_t r3 = misc_lop3_and_or(word >> 12,  0x000F000Fu, 0x64006400u);
            const __half2 w0 = __hsub2(*reinterpret_cast<const __half2*>(&r0), k1024);
            const __half2 w1 = __hsub2(*reinterpret_cast<const __half2*>(&r1), k1024);
            const __half2 w2 = __hsub2(*reinterpret_cast<const __half2*>(&r2), k1024);
            const __half2 w3 = __hsub2(*reinterpret_cast<const __half2*>(&r3), k1024);
            bdot = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), bdot);
            bdot = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), bdot);
            bdot = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), bdot);
            bdot = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), bdot);
        }
        const float gsum = s_gsum[blk];
        const float2 d2 = __half22float2(bdot);
        acc = fmaf(d2.x + d2.y, sc32, fmaf(gsum, mn, acc));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

// Batched M-row INT4-g32 candidate rescore kernel (replaces M sequential launches with 1 launch!)
// Launched with dim3((num_cands + 3) / 4, M), 128 threads (4 warps/CTA = 4 candidates/CTA).
__global__ void rescore_candidates_int4_g32_batch_kernel(
    const uint8_t* __restrict__ W_int4,             // [V, 1536] packed LOP3 INT4
    const __half2* __restrict__ SM_g32,             // [V, 96] (.x = scale, .y = min)
    const __nv_bfloat16* __restrict__ h_rows,       // [M, 3072] BF16
    const int32_t* __restrict__ cand_ids_all,       // [M, num_cands]
    uint64_t* __restrict__ packed_best_all,         // [M] pre-zeroed (nullable)
    int M,
    int V,
    int num_cands,
    float* __restrict__ out_scores_all = nullptr) { // optional [M, num_cands]

    const int m = blockIdx.y;
    if (m >= M || num_cands <= 0) return;

    const __nv_bfloat16* h = h_rows + static_cast<size_t>(m) * 3072;
    const int32_t* cand_ids = cand_ids_all + static_cast<size_t>(m) * num_cands;
    uint64_t* packed_best = (packed_best_all != nullptr) ? (packed_best_all + m) : nullptr;
    float* out_scores = (out_scores_all != nullptr) ? (out_scores_all + static_cast<size_t>(m) * num_cands) : nullptr;

    const int lane = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    // Cooperatively pre-scale h[3072] -> 1/32 FP16 + FP32 group-32 sums ONCE per CTA in SMEM
    // (0-ULP bit-exact to bf16_to_half_div32_and_gsum32_kernel in kernels_int4.cuh!).
    // Padded stride 40 halfs (80 B = 5 uint4s = 20 banks) -> 0 bank conflicts on 128-bit LDS!
    __shared__ alignas(16) __half s_xh[96][40];
    __shared__ float s_gsum[96];

    for (int blk = warp_in_cta; blk < 96; blk += num_warps) {
        const float v = __bfloat162float(__ldg(h + blk * 32 + lane));
        s_xh[blk][lane] = __float2half_rn(v * 0.03125f);
        float s = v;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, offset);
        }
        if (lane == 0) s_gsum[blk] = s;
    }
    __syncthreads();

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(row) * 1536);
    const __half2* sm_row = SM_g32 + static_cast<size_t>(row) * 96;
    const __half2 k1024 = __float2half2_rn(1024.0f);
    float acc = 0.0f;
    for (int blk = lane; blk < 96; blk += 32) {
        const uint4 wp = ld_nc_u4(w_row + blk);
        const float2 sm = __half22float2(__ldg(sm_row + blk));
        const float sc32 = sm.x * 32.0f; // Undo 1/32 s_xh pre-scale
        const float mn   = sm.y;
        const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
        const uint4* x8_blk = reinterpret_cast<const uint4*>(s_xh[blk]);
        __half2 bdot = __float2half2_rn(0.0f);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t word = words[g];
            const uint4 xv = x8_blk[g];
            const uint32_t r0 = misc_lop3_and_or(word,        0x000F000Fu, 0x64006400u);
            const uint32_t r1 = misc_lop3_and_or(word >>  4,  0x000F000Fu, 0x64006400u);
            const uint32_t r2 = misc_lop3_and_or(word >>  8,  0x000F000Fu, 0x64006400u);
            const uint32_t r3 = misc_lop3_and_or(word >> 12,  0x000F000Fu, 0x64006400u);
            const __half2 w0 = __hsub2(*reinterpret_cast<const __half2*>(&r0), k1024);
            const __half2 w1 = __hsub2(*reinterpret_cast<const __half2*>(&r1), k1024);
            const __half2 w2 = __hsub2(*reinterpret_cast<const __half2*>(&r2), k1024);
            const __half2 w3 = __hsub2(*reinterpret_cast<const __half2*>(&r3), k1024);
            bdot = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), bdot);
            bdot = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), bdot);
            bdot = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), bdot);
            bdot = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), bdot);
        }
        const float gsum = s_gsum[blk];
        const float2 d2 = __half22float2(bdot);
        acc = fmaf(d2.x + d2.y, sc32, fmaf(gsum, mn, acc));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

// ============================================================================
// 10. Zero-Sync CUDA-Graph Glue Kernels for Fused 1-Graph MTP-3 Speculative Round
// ============================================================================
__global__ void unpack_best_to_tok_kernel(
    const uint64_t* __restrict__ packed_best,
    int32_t* __restrict__ dst_tok,
    int V) {
    if (threadIdx.x == 0) {
        *dst_tok = V - 1 - static_cast<int32_t>((*packed_best) & 0xFFFFFFFFULL);
    }
}

__global__ void unpack_best_mn_to_toks_kernel(
    const uint64_t* __restrict__ packed_best_n,
    int32_t* __restrict__ dst_tok_n,
    int V,
    int M) {
    int i = threadIdx.x;
    if (i < M) {
        dst_tok_n[i] = V - 1 - static_cast<int32_t>(packed_best_n[i] & 0xFFFFFFFFULL);
    }
}

__global__ void unpack_best_m4_to_toks_kernel(
    const uint64_t* __restrict__ packed_best4,
    int32_t* __restrict__ dst_tok4,
    int V) {
    int i = threadIdx.x;
    if (i < 4) {
        dst_tok4[i] = V - 1 - static_cast<int32_t>(packed_best4[i] & 0xFFFFFFFFULL);
    }
}

__global__ void inc_i32_kernel(int32_t* __restrict__ ptr, int delta) {
    if (threadIdx.x == 0) *ptr += delta;
}

__global__ void copy_i32_n_kernel(const int32_t* __restrict__ src, int32_t* __restrict__ dst, int n) {
    int i = threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void copy_bf16_row_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int D) {
    for (int i = threadIdx.x; i < D; i += blockDim.x) dst[i] = src[i];
}

// ============================================================================
// 11. Fast GPU Mod-256 Top-512 Logit Extractor for Exact Temperature Sampling!
//     Eliminates 4 MiB D2H + 262K CPU partial_sort -> only 16 KiB D2H (<0.05 ms)!
// ============================================================================
__global__ void sample_extract_mod256_pass1_kernel(
    const float* __restrict__ logits, // [M, V]
    float* __restrict__ tmp_v1,       // [M, 32, 256]
    int32_t* __restrict__ tmp_i1,     // [M, 32, 256]
    float* __restrict__ tmp_v2,       // [M, 32, 256]
    int32_t* __restrict__ tmp_i2,     // [M, 32, 256]
    int V) {

    const int cta = blockIdx.x;  // 0..31
    const int m   = blockIdx.y;  // 0..M-1
    const int tid = threadIdx.x; // 0..255
    const int stride = 32 * 256;
    const float* row = logits + static_cast<size_t>(m) * V;

    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int i = cta * 256 + tid; i < V; i += stride) {
        float v = row[i];
        if (v > b1) { b2 = b1; i2 = i1; b1 = v; i1 = i; }
        else if (v > b2) { b2 = v; i2 = i; }
    }
    const size_t out_idx = static_cast<size_t>(m) * 8192 + cta * 256 + tid;
    tmp_v1[out_idx] = b1; tmp_i1[out_idx] = i1;
    tmp_v2[out_idx] = b2; tmp_i2[out_idx] = i2;
}

__global__ void sample_extract_mod256_pass2_kernel(
    const float* __restrict__ tmp_v1,   // [M, 32, 256]
    const int32_t* __restrict__ tmp_i1, // [M, 32, 256]
    const float* __restrict__ tmp_v2,   // [M, 32, 256]
    const int32_t* __restrict__ tmp_i2, // [M, 32, 256]
    int32_t* __restrict__ cand_ids,     // [M, 512]
    float* __restrict__ cand_vals) {    // [M, 512]

    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base_in = static_cast<size_t>(m) * 8192;
    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int cta = 0; cta < 32; ++cta) {
        size_t idx = base_in + cta * 256 + tid;
        float v1 = tmp_v1[idx], v2 = tmp_v2[idx];
        int id1 = tmp_i1[idx], id2 = tmp_i2[idx];
        if (v1 > b1) { b2 = b1; i2 = i1; b1 = v1; i1 = id1; }
        else if (v1 > b2 && id1 != i1) { b2 = v1; i2 = id1; }
        if (v2 > b1) { b2 = b1; i2 = i1; b1 = v2; i1 = id2; }
        else if (v2 > b2 && id2 != i1) { b2 = v2; i2 = id2; }
    }
    const size_t base_out = static_cast<size_t>(m) * 512;
    cand_ids[base_out + 2 * tid]      = i1;
    cand_vals[base_out + 2 * tid]     = b1;
    cand_ids[base_out + 2 * tid + 1]  = i2;
    cand_vals[base_out + 2 * tid + 1] = b2;
}

// ============================================================================
// 12. Zero-Sync On-GPU Stochastic Draft Sampler for True Leviathan Speculative Sampling!
//     Samples d_i ~ p_draft(temp, min_p) on-device inside the 1-Graph Fused MTP round
//     AND saves exact normalized q_i[0..511] so host verify uses min(1, p_target / q_draft)
//     + residual normalize(max(0, p_target - q_draft)) -> 100.000% lossless, ~72% acc at t=1.0!
// ============================================================================
struct DraftSampleParamsGpu {
    uint64_t seed;
    float inv_temp;
    float min_p;
};

__device__ __forceinline__ float splitmix64_u01(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return static_cast<float>(x >> 40) * (1.0f / 16777216.0f); // uniform in [0, 1)
}

// Grid = 1 CTA, Block = 256 threads (~10 us!)
__global__ void sample_draft_top512_kernel(
    const int32_t* __restrict__ cand_ids,          // [512]
    const float* __restrict__ cand_vals,           // [512] exact rescored logits
    const DraftSampleParamsGpu* __restrict__ d_sp, // [1] device-resident per-round params
    int step_idx,                                  // 0, 1, 2, 3
    int32_t* __restrict__ dst_tok,                 // [1] writes sampled draft token
    int32_t* __restrict__ saved_ids,               // [512] saved candidate IDs for verify
    float* __restrict__ saved_probs) {             // [512] saved exact normalized q(x)

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float s_warp[8];
    __shared__ float s_max_l;
    __shared__ float s_sum;

    const float inv_t = d_sp->inv_temp;
    const float min_p = d_sp->min_p;

    const int i0 = tid;
    const int i1 = tid + 256;
    float v0 = cand_vals[i0], v1 = cand_vals[i1];
    int32_t id0 = cand_ids[i0], id1 = cand_ids[i1];
    s_val[i0] = v0; s_val[i1] = v1;
    s_id[i0] = id0; s_id[i1] = id1;

    // 1. Block max logit
    float mx = fmaxf(v0, v1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_warp[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float gmx = s_warp[0];
        for (int w = 1; w < 8; ++w) gmx = fmaxf(gmx, s_warp[w]);
        s_max_l = gmx;
    }
    __syncthreads();

    // 2. Softmax numerator + sum
    const float max_l = s_max_l;
    float p0 = isfinite(v0) ? expf((v0 - max_l) * inv_t) : 0.0f;
    float p1 = isfinite(v1) ? expf((v1 - max_l) * inv_t) : 0.0f;
    float sm = p0 + p1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
    if (lane == 0) s_warp[warp] = sm;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_warp[w];
        s_sum = tot;
    }
    __syncthreads();

    // 3. Optional min_p filter (Note: max prob before renorm is 1.0 / s_sum, so unnorm thresh = min_p!)
    if (min_p > 0.0f && min_p < 1.0f) {
        if (p0 < min_p) p0 = 0.0f;
        if (p1 < min_p) p1 = 0.0f;
        float sm2 = p0 + p1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sm2 += __shfl_xor_sync(0xFFFFFFFFu, sm2, off);
        if (lane == 0) s_warp[warp] = sm2;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_warp[w];
            s_sum = tot;
        }
        __syncthreads();
    }

    const float inv_sum = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
    p0 *= inv_sum;
    p1 *= inv_sum;
    s_val[i0] = p0;
    s_val[i1] = p1;
    saved_ids[i0] = id0;
    saved_ids[i1] = id1;
    saved_probs[i0] = p0;
    saved_probs[i1] = p1;
    __syncthreads();

    // 4. Thread 0 draws d_i ~ exact saved q(x) (512 additions in SMEM = ~2 us!)
    if (tid == 0) {
        const float u = splitmix64_u01(d_sp->seed ^ (static_cast<uint64_t>(step_idx + 1) * 0xD6E8FEB86659FD93ULL));
        float acc = 0.0f;
        int chosen = 0;
        for (int i = 0; i < 512; ++i) {
            if (s_val[i] > 0.0f) {
                chosen = i;
                acc += s_val[i];
                if (u <= acc) break;
            }
        }
        *dst_tok = s_id[chosen];
    }
}

// ============================================================================
// 13. V2/V3 Vision [IMG] Embedding Injection + Per-Slot Think-Guard Logit Bias
//     + Continuous-Batched (B = 1..8) 1-Graph Fused MTP Helper Kernels
//     + Confidence-Gated Dynamic MTP-1..8 Softmax Confidence Kernel!
// ============================================================================

struct DraftConfOut {
    int32_t tok;
    float   prob;
};

// 1-CTA 256-thread Top-1 argmax + exact Top-512 softmax confidence for dynamic MTP-1..8 (< 5 us!)
__global__ void draft_top1_conf_kernel(
    const int32_t* __restrict__ cand_ids,   // [512]
    const float* __restrict__ cand_vals,    // [512] exact rescored logits
    int32_t* __restrict__ dst_tok,          // [1] optional device token target (e.g. d_token_ids_)
    DraftConfOut* __restrict__ dst_out) {   // [1] writes {tok, p_top1}

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float   s_warp_v[8];
    __shared__ int32_t s_warp_id[8];
    __shared__ float   s_warp_sum[8];
    __shared__ float   s_max_v;
    __shared__ int32_t s_best_id;

    const int i0 = tid;
    const int i1 = tid + 256;
    const float v0 = cand_vals[i0];
    const float v1 = cand_vals[i1];
    const int32_t id0 = cand_ids[i0];
    const int32_t id1 = cand_ids[i1];

    float bv = v0;
    int32_t bid = id0;
    if (v1 > bv || (v1 == bv && id1 < bid)) { bv = v1; bid = id1; }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
        if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
    }
    if (lane == 0) {
        s_warp_v[warp] = bv;
        s_warp_id[warp] = bid;
    }
    __syncthreads();

    if (tid == 0) {
        float gbv = s_warp_v[0];
        int32_t gbid = s_warp_id[0];
        for (int w = 1; w < 8; ++w) {
            if (s_warp_v[w] > gbv || (s_warp_v[w] == gbv && s_warp_id[w] < gbid)) {
                gbv = s_warp_v[w];
                gbid = s_warp_id[w];
            }
        }
        s_max_v = gbv;
        s_best_id = gbid;
    }
    __syncthreads();

    const float max_v = s_max_v;
    float sm = (isfinite(v0) ? expf(v0 - max_v) : 0.0f) +
               (isfinite(v1) ? expf(v1 - max_v) : 0.0f);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
    }
    if (lane == 0) s_warp_sum[warp] = sm;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_warp_sum[w];
        const int32_t best = s_best_id;
        const float prob = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;
        if (dst_tok != nullptr) *dst_tok = best;
        if (dst_out != nullptr) {
            dst_out->tok = best;
            dst_out->prob = prob;
        }
    }
}

// Overwrites the 3 wide residual streams at each [IMG] token position falling inside [chunk_off, chunk_off + chunk_T).
// Grid = (n_img_tokens), Block = 256 threads
__global__ void inject_vision_embeds_to_wide_streams_kernel(
    const __nv_bfloat16* __restrict__ img_embeds,   // [n_img_tokens, D]
    const int32_t* __restrict__ img_positions,      // [n_img_tokens] absolute prompt indices
    __nv_bfloat16* __restrict__ streams,            // [chunk_T, 3, D]
    int chunk_off,
    int chunk_T,
    int D,
    int num_streams,
    int n_img_tokens) {

    const int i = blockIdx.x;
    if (i >= n_img_tokens) return;
    const int pos = img_positions[i];
    const int local_t = pos - chunk_off;
    if (local_t < 0 || local_t >= chunk_T) return;

    const __nv_bfloat16* src = img_embeds + static_cast<size_t>(i) * D;
    __nv_bfloat16* dst_base = streams + static_cast<size_t>(local_t) * num_streams * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        __nv_bfloat16 v = src[d];
        for (int s = 0; s < num_streams; ++s) {
            dst_base[static_cast<size_t>(s) * D + d] = v;
        }
    }
}

// Per-slot Think-Guard logit bias (e.g. +bias on [/THINK] token before argmax / Top-512 extraction!)
// Grid = 1, Block = 32 threads (handles up to B*T_seq <= 32 rows in 1 warp!)
__global__ void apply_logit_bias_batch_kernel(
    float* __restrict__ logits,              // [B * T_seq, V]
    const int32_t* __restrict__ d_bias_tok,  // [B] (-1 to skip)
    const float* __restrict__ d_bias_val,    // [B]
    int B, int T_seq, int V) {

    const int idx = threadIdx.x;
    if (idx >= B * T_seq) return;
    const int b = idx / T_seq;
    const int tok = d_bias_tok[b];
    if (tok >= 0 && tok < V) {
        logits[static_cast<size_t>(idx) * V + tok] += d_bias_val[b];
    }
}

// Gather each slot's previous verify hidden states [sync_stride, D] into [B * sync_stride, D] for batched MTP sync!
// Grid = (B * sync_stride), Block = 256
__global__ void batch_gather_slot_hidden_kernel(
    const __nv_bfloat16* __restrict__ slot_hidden_pool, // [kMaxBatchSlots, slot_hidden_stride, D]
    const int32_t* __restrict__ d_batch_slots,          // [B]
    __nv_bfloat16* __restrict__ dst_h,                  // [B * sync_stride, D]
    int D,
    int sync_stride = 4,
    int slot_hidden_stride = 9) {

    const int idx = blockIdx.x;
    const int b = idx / sync_stride;
    const int k = idx - b * sync_stride;
    const int slot = d_batch_slots[b];
    const __nv_bfloat16* src = slot_hidden_pool + (static_cast<size_t>(slot) * slot_hidden_stride + k) * D;
    __nv_bfloat16* dst = dst_h + static_cast<size_t>(idx) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

// Scatter trunk verify hidden states [B * V_per, D] back into each slot's persistent pool [kMaxBatchSlots, slot_hidden_stride, D]!
// Grid = (B * V_per), Block = 256
__global__ void batch_scatter_slot_hidden_kernel(
    const __nv_bfloat16* __restrict__ src_h,            // [B * V_per, D]
    const int32_t* __restrict__ d_batch_slots,          // [B]
    __nv_bfloat16* __restrict__ slot_hidden_pool,       // [kMaxBatchSlots, slot_hidden_stride, D]
    int D,
    int V_per = 4,
    int slot_hidden_stride = 9) {

    const int idx = blockIdx.x;
    const int b = idx / V_per;
    const int k = idx - b * V_per;
    const int slot = d_batch_slots[b];
    const __nv_bfloat16* src = src_h + static_cast<size_t>(idx) * D;
    __nv_bfloat16* dst = slot_hidden_pool + (static_cast<size_t>(slot) * slot_hidden_stride + k) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

// Pack [B, 4] verify_toks (first V_per per row) tightly into d_token_ids [B * V_per]!
__global__ void batch_pack_verify_toks_kernel(
    const int32_t* __restrict__ d_batch_verify_toks, // [B * 4]
    int32_t* __restrict__ d_token_ids,               // [B * V_per]
    int B, int V_per) {
    const int idx = threadIdx.x;
    if (idx < B * V_per) {
        const int b = idx / V_per;
        const int k = idx - b * V_per;
        d_token_ids[idx] = d_batch_verify_toks[b * 4 + k];
    }
}

// Scatter M=1 batched trunk hidden states [B, D] into each slot's pool row 0 ([slot, 0, D])!
// Grid = (B), Block = 256
__global__ void batch_scatter_slot_hidden_m1_kernel(
    const __nv_bfloat16* __restrict__ src_h,            // [B, D]
    const int32_t* __restrict__ d_batch_slots,          // [B]
    __nv_bfloat16* __restrict__ slot_hidden_pool,       // [kMaxBatchSlots, slot_hidden_stride, D]
    int D,
    int slot_hidden_stride = 9) {

    const int b = blockIdx.x;
    const int slot = d_batch_slots[b];
    const __nv_bfloat16* src = src_h + static_cast<size_t>(b) * D;
    __nv_bfloat16* dst = slot_hidden_pool + static_cast<size_t>(slot) * slot_hidden_stride * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

// After padded MTP sync (sync_stride tokens/seq), pick each slot's last valid row (sync_len[b]-1) into d_mtp_h_in[b],
// or copy slot's prefilled last_hidden when sync_len[b] == 0!
// Grid = (B), Block = 256
__global__ void batch_mtp_pick_sync_h_kernel(
    const __nv_bfloat16* __restrict__ sync_h_out,       // [B * sync_stride, D]
    const __nv_bfloat16* __restrict__ slot_hidden_pool, // [kMaxBatchSlots, slot_hidden_stride, D]
    const int32_t* __restrict__ d_batch_slots,          // [B]
    const int32_t* __restrict__ d_batch_sync_len,       // [B] (0..sync_stride)
    __nv_bfloat16* __restrict__ mtp_h_in,               // [B, D]
    int D,
    int sync_stride = 4,
    int slot_hidden_stride = 9) {

    const int b = blockIdx.x;
    const int slen = d_batch_sync_len[b];
    const __nv_bfloat16* src = (slen > 0)
        ? (sync_h_out + static_cast<size_t>(b * sync_stride + (slen - 1)) * D)
        : (slot_hidden_pool + static_cast<size_t>(d_batch_slots[b]) * slot_hidden_stride * D);
    __nv_bfloat16* dst = mtp_h_in + static_cast<size_t>(b) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

// Unpack batched draft argmax (or sampled token) into d_batch_verify_toks[b*4 + dst_k]!
// When only_if_synced is true, skips slots with sync_len[b] == 0 (preserves seeded d0!).
// Grid = 1, Block = 32
__global__ void batch_mtp_commit_draft_kernel(
    const uint64_t* __restrict__ d_cs_best,         // [B] (if greedy)
    const int32_t* __restrict__ d_sampled_toks,     // [B] (if stochastic, else nullptr)
    const int32_t* __restrict__ d_batch_sync_len,   // [B]
    int32_t* __restrict__ d_batch_verify_toks,      // [B * 4]
    int B, int dst_k, int V, bool only_if_synced) {

    const int b = threadIdx.x;
    if (b >= B) return;
    if (only_if_synced && d_batch_sync_len[b] <= 0) return;
    int32_t tok = (d_sampled_toks != nullptr)
        ? d_sampled_toks[b]
        : (V - 1 - static_cast<int32_t>(d_cs_best[b] & 0xFFFFFFFFULL));
    d_batch_verify_toks[b * 4 + dst_k] = tok;
}

// Gather d_batch_verify_toks[b*4 + src_k] -> d_token_ids[b] for batched MTP step s!
__global__ void batch_gather_draft_tok_kernel(
    const int32_t* __restrict__ d_batch_verify_toks, // [B * 4]
    int32_t* __restrict__ d_token_ids,               // [B]
    int B, int src_k) {
    const int b = threadIdx.x;
    if (b < B) d_token_ids[b] = d_batch_verify_toks[b * 4 + src_k];
}

// Advance per-slot mtp_pos[b] += (use_sync_len ? sync_len[b] : 1)
__global__ void batch_inc_pos_kernel(
    int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_batch_sync_len,
    int B, bool use_sync_len) {
    const int b = threadIdx.x;
    if (b < B) d_batch_pos[b] += use_sync_len ? d_batch_sync_len[b] : 1;
}

} // namespace chonk::kernels
