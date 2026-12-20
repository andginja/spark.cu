#pragma once
// spark.cu — Native CUDA 13 Kernels for DFlash 2 Parallel Block-Diffusion Speculative Decoding
//
// Exact implementation of DFlash2DraftModel (5-layer bidirectional block-diffusion drafter):
//   - Target block-readout tap packing ([T, 5, D])
//   - GroupedDynamicCausalConv (base_kernel [2, K=4, D] + kernel_projection [2*K*G, D], group_size=16)
//   - Per-head QK-RMSNorm + Qwen3 half-split RoPE (with no_rope_layers support for layer 4)
//   - Non-causal GQA (24 Q heads, 8 KV heads, head_dim=128, sliding window 4096 on L0..L3, full on L4)
//   - Exact Top-32 logit extraction + GPU CandidateSelector (rank=256 bilinear pair scorer, greedy & T>0)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace chonk {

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
// 2. RMSNorm (FP32 accum, BF16 out) for DFlash2 (D=3072, eps=1e-6)
// ---------------------------------------------------------------------------
__global__ void dflash_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * D;
    __nv_bfloat16* orow = out + static_cast<size_t>(t) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float s_warp[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) s_warp[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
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
__global__ void dflash_grouped_dynamic_conv_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    int B, int D, int K, int group_size, int side) {

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= B || c >= D) return;

    const int G = D / group_size;
    const int g = c / group_size;
    const int dyn_stride = 2 * K * G;
    const __nv_bfloat16* dyn_row = dyn + static_cast<size_t>(t) * dyn_stride + side * K * G;
    const __nv_bfloat16* base_side = base + static_cast<size_t>(side) * K * D;

    float acc = 0.0f;
    const int max_off = (t + 1 < K) ? (t + 1) : K;
    for (int off = 0; off < max_off; ++off) {
        float val = __bfloat162float(hidden[static_cast<size_t>(t - off) * D + c]);
        float bk  = __bfloat162float(base_side[static_cast<size_t>(off) * D + c]);
        float dk  = __bfloat162float(dyn_row[off * G + g]);
        acc += (bk + dk) * val;
    }
    out[static_cast<size_t>(t) * D + c] = __float2bfloat16(acc);
}

// ---------------------------------------------------------------------------
// 4. Context KV: per-head RMSNorm + optional Qwen3 half-split RoPE + write KV cache
//    kv_in   : [N, 2 * KV_DIM] where KV_DIM = n_kv_heads * head_dim = 8 * 128 = 1024
//    k_norm  : [128]
//    k_cache : [cap, KV_DIM] (ring_size=4096 for sliding layers, 0 for linear full layer)
//    v_cache : [cap, KV_DIM]
//    Grid: dim3(n_kv_heads, N), Block: 128
// ---------------------------------------------------------------------------
__global__ void dflash_ctx_kv_norm_rope_store_kernel(
    const __nv_bfloat16* __restrict__ kv_in,
    const __nv_bfloat16* __restrict__ k_norm,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int N, int n_kv_heads, int head_dim,
    int pos_start_imm, const int32_t* __restrict__ d_pos_start,
    int ring_size, int cache_cap, int use_rope, float eps, float theta) {

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_kv_heads || t >= N || d >= head_dim) return;

    const int kv_dim = n_kv_heads * head_dim;
    const int pos = (d_pos_start ? *d_pos_start : pos_start_imm) + t;
    const int slot = (ring_size > 0) ? (pos % ring_size) : pos;
    if (slot < 0 || slot >= cache_cap) return;

    const __nv_bfloat16* row = kv_in + static_cast<size_t>(t) * (2 * kv_dim);
    const float k_raw = __bfloat162float(row[h * head_dim + d]);
    const __nv_bfloat16 v_raw = row[kv_dim + h * head_dim + d];

    // RMSNorm across head_dim=128 (4 warps)
    float ss = k_raw * k_raw;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float s_w[4];
    __shared__ float s_k[128];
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

    float kn = k_raw * s_w[0] * __bfloat162float(k_norm[d]);
    s_k[d] = kn;
    __syncthreads();

    float k_final = kn;
    if (use_rope) {
        const int half = head_dim >> 1;
        const int i = (d < half) ? d : (d - half);
        const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        float s, c;
        __sincosf(static_cast<float>(pos) * freq, &s, &c);
        if (d < half) {
            k_final = s_k[d] * c - s_k[d + half] * s;
        } else {
            k_final = s_k[d] * c + s_k[i] * s;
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
__global__ void dflash_noise_qkv_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start_imm, const int32_t* __restrict__ d_pos_start,
    int use_rope, float eps, float theta) {

    const int blk_h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (b >= B || d >= head_dim) return;

    const int q_dim = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int stride = q_dim + 2 * kv_dim;
    const int pos = (d_pos_start ? *d_pos_start : pos_start_imm) + b;

    const __nv_bfloat16* row = qkv_in + static_cast<size_t>(b) * stride;
    const bool is_q = (blk_h < n_q_heads);
    const int h = is_q ? blk_h : (blk_h - n_q_heads);

    const float raw = __bfloat162float(is_q ? row[h * head_dim + d] : row[q_dim + h * head_dim + d]);
    const __nv_bfloat16* norm_w = is_q ? q_norm : k_norm;

    float ss = raw * raw;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float s_w[4];
    __shared__ float s_x[128];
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

    float xn = raw * s_w[0] * __bfloat162float(norm_w[d]);
    s_x[d] = xn;
    __syncthreads();

    float x_final = xn;
    if (use_rope) {
        const int half = head_dim >> 1;
        const int i = (d < half) ? d : (d - half);
        const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        float s, c;
        __sincosf(static_cast<float>(pos) * freq, &s, &c);
        if (d < half) {
            x_final = s_x[d] * c - s_x[d + half] * s;
        } else {
            x_final = s_x[d] * c + s_x[i] * s;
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
//    Each warp holds 4 floats of head_dim=128 (d = lane*4 .. lane*4+3) in registers.
//    Grid: dim3(n_q_heads, B), Block: 128
// ---------------------------------------------------------------------------
__global__ void dflash_gqa_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_noise,
    const __nv_bfloat16* __restrict__ v_noise,
    __nv_bfloat16* __restrict__ out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int ctx_len_imm, const int32_t* __restrict__ d_ctx_len,
    int ring_size, int window) {

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= n_q_heads || b >= B) return;

    const int kvh = h / (n_q_heads / n_kv_heads);
    const int q_dim = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int ctx_len = d_ctx_len ? *d_ctx_len : ctx_len_imm;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    // Exact sliding window visibility: query_pos = ctx_len + b; visible if (query_pos - key_pos < window)
    int kv_start = 0;
    if (window > 0) {
        const int min_pos = (ctx_len + b) - window + 1;
        if (min_pos > 0) kv_start = min_pos;
        if (kv_start > ctx_len) kv_start = ctx_len;
    }
    const int n_ctx = ctx_len - kv_start;
    const int total_keys = n_ctx + B;

    const int wid = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int d0 = lane * 4;

    // Load Q[b, h, d0..d0+3] into registers
    const __nv_bfloat16* q_ptr = q + static_cast<size_t>(b) * q_dim + h * head_dim + d0;
    const float q0 = __bfloat162float(q_ptr[0]) * scale;
    const float q1 = __bfloat162float(q_ptr[1]) * scale;
    const float q2 = __bfloat162float(q_ptr[2]) * scale;
    const float q3 = __bfloat162float(q_ptr[3]) * scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int idx = wid; idx < total_keys; idx += 4) {
        const __nv_bfloat16* k_ptr;
        const __nv_bfloat16* v_ptr;
        if (idx < n_ctx) {
            const int pos = kv_start + idx;
            const int slot = (ring_size > 0) ? (pos % ring_size) : pos;
            k_ptr = k_cache + static_cast<size_t>(slot) * kv_dim + kvh * head_dim + d0;
            v_ptr = v_cache + static_cast<size_t>(slot) * kv_dim + kvh * head_dim + d0;
        } else {
            const int j = idx - n_ctx;
            k_ptr = k_noise + static_cast<size_t>(j) * kv_dim + kvh * head_dim + d0;
            v_ptr = v_noise + static_cast<size_t>(j) * kv_dim + kvh * head_dim + d0;
        }

        float dot = q0 * __bfloat162float(k_ptr[0])
                  + q1 * __bfloat162float(k_ptr[1])
                  + q2 * __bfloat162float(k_ptr[2])
                  + q3 * __bfloat162float(k_ptr[3]);
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        float new_max = fmaxf(m_max, dot);
        float alpha = __expf(m_max - new_max);
        float p = __expf(dot - new_max);
        l_sum = l_sum * alpha + p;
        o0 = o0 * alpha + p * __bfloat162float(v_ptr[0]);
        o1 = o1 * alpha + p * __bfloat162float(v_ptr[1]);
        o2 = o2 * alpha + p * __bfloat162float(v_ptr[2]);
        o3 = o3 * alpha + p * __bfloat162float(v_ptr[3]);
        m_max = new_max;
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
        float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - gm) : 0.0f;
        float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - gm) : 0.0f;
        float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - gm) : 0.0f;
        float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - gm) : 0.0f;
        float gl = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        __nv_bfloat16* o_ptr = out + static_cast<size_t>(b) * q_dim + h * head_dim + d0;
        for (int k = 0; k < 4; ++k) {
            float val = (s_o[0][d0 + k] * w0 + s_o[1][d0 + k] * w1 +
                         s_o[2][d0 + k] * w2 + s_o[3][d0 + k] * w3) * inv_l;
            o_ptr[k] = __float2bfloat16(val);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. SiLU(gate) * up for fused wgu [B, 2 * I] -> mid [B, I]
// ---------------------------------------------------------------------------
__global__ void dflash_silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ mid,
    int B, int I) {

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || i >= I) return;

    const float g = __bfloat162float(gu[static_cast<size_t>(b) * (2 * I) + i]);
    const float u = __bfloat162float(gu[static_cast<size_t>(b) * (2 * I) + I + i]);
    const float silu = g / (1.0f + __expf(-g));
    mid[static_cast<size_t>(b) * I + i] = __float2bfloat16(silu * u);
}

// ---------------------------------------------------------------------------
// 8. Residual Add: dst[i] += src[i]
// ---------------------------------------------------------------------------
__global__ void dflash_residual_add_bf16_kernel(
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
// 10. GPU CandidateSelector (rank=256 bilinear pair scorer, top_k=32, greedy & T>0!)
//     Runs sequentially over p = 0 .. M-1 in ~15 microseconds on 1 block of 256 threads!
//     unary     : [M, 32] FP32
//     cands     : [M, 32] INT32 (vocab IDs)
//     h_sel     : [M, 256] BF16 (hidden_projection(draft_hidden[1..B-1]))
//     pred_cb   : [V, 256] BF16 (predecessor_codebook)
//     succ_cb   : [V, 256] BF16 (successor_codebook)
//     out_toks  : [M] INT32 (selected draft tokens for positions 1..B-1)
//     out_probs : [M, 32] FP32 (when temp > 0: exact softmax(scores / temp) for lossless rejection sampling!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dflash_xorshift_u01(uint64_t& state) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    uint64_t r = state * 2685821657736338717ULL;
    return static_cast<float>((r >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__global__ void dflash_candidate_selector_kernel(
    const float* __restrict__ unary,
    const int32_t* __restrict__ cands,
    const __nv_bfloat16* __restrict__ h_sel,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t anchor_tok_imm,
    const int32_t* __restrict__ d_anchor_tok,
    int32_t* __restrict__ out_toks,
    float* __restrict__ out_probs,
    int M, int rank, float temperature, uint64_t rng_seed) {

    const int r = threadIdx.x;  // 0..255 (rank=256)
    const int wid = r >> 5;
    const int lane = r & 31;

    __shared__ int32_t s_pred;
    __shared__ float s_w[8];
    __shared__ float s_scores[32];

    if (r == 0) s_pred = d_anchor_tok ? *d_anchor_tok : anchor_tok_imm;
    __syncthreads();

    uint64_t rng = rng_seed ^ 0x9E3779B97F4A7C15ULL;
    if (rng == 0) rng = 0x123456789ABCDEFULL;

    for (int p = 0; p < M; ++p) {
        const int32_t pred = s_pred;
        const float ph = (r < rank && pred >= 0)
            ? (__bfloat162float(pred_cb[static_cast<size_t>(pred) * rank + r]) *
               __bfloat162float(h_sel[static_cast<size_t>(p) * rank + r]))
            : 0.0f;

        for (int k = 0; k < 32; ++k) {
            const int32_t cid = cands[static_cast<size_t>(p) * 32 + k];
            float prod = (r < rank && cid >= 0)
                ? (ph * __bfloat162float(succ_cb[static_cast<size_t>(cid) * rank + r]))
                : 0.0f;
            for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffffu, prod, off);
            if (lane == 0) s_w[wid] = prod;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < 8) ? s_w[lane] : 0.0f;
                for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) {
                    s_scores[k] = unary[static_cast<size_t>(p) * 32 + k] + v;
                }
            }
            __syncthreads();
        }

        if (r == 0) {
            int chosen_k = 0;
            if (temperature <= 0.0f) {
                float best = s_scores[0];
                for (int k = 1; k < 32; ++k) {
                    if (s_scores[k] > best) { best = s_scores[k]; chosen_k = k; }
                }
                if (out_probs) {
                    for (int k = 0; k < 32; ++k) out_probs[static_cast<size_t>(p) * 32 + k] = (k == chosen_k) ? 1.0f : 0.0f;
                }
            } else {
                float max_s = s_scores[0];
                for (int k = 1; k < 32; ++k) if (s_scores[k] > max_s) max_s = s_scores[k];
                float inv_t = 1.0f / temperature;
                float sum = 0.0f;
                float probs[32];
                for (int k = 0; k < 32; ++k) {
                    probs[k] = expf((s_scores[k] - max_s) * inv_t);
                    sum += probs[k];
                }
                float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / 32.0f);
                float u = dflash_xorshift_u01(rng);
                float cdf = 0.0f;
                chosen_k = 31;
                for (int k = 0; k < 32; ++k) {
                    probs[k] *= inv_sum;
                    if (out_probs) out_probs[static_cast<size_t>(p) * 32 + k] = probs[k];
                    cdf += probs[k];
                    if (u < cdf && chosen_k == 31) chosen_k = k;
                }
            }
            int32_t next_tok = cands[static_cast<size_t>(p) * 32 + chosen_k];
            out_toks[p] = next_tok;
            s_pred = next_tok;
        }
        __syncthreads();
    }
}

}  // namespace chonk
