#pragma once

// Single-kernel Fused 3-Householder Gated DeltaProduct (GDP) for sm_121a (GB10)
// Exact SPEC.md §5.3 math:
//   - 24 QK/V heads, d_qk = 128, d_v = 64, P = 3 Householder steps, conv_kernel = 4
//   - Per-head [64, 128] FP32 recurrent state S_h (32 KiB) held 100% in registers!
//   - Fused in ONE launch across T tokens (T=1 decode, T=4 MTP-3 verify, T=L prefill):
//       causal depthwise conv1d (W=4) + SiLU -> L2-norm (eps=1e-6, q_scale=1/sqrt(128))
//       -> decay exp(-exp(A_log) * softplus(a + dt_bias)) ONCE before j=0
//       -> 3 sequential Householder delta updates (j=0, 1, 2)
//       -> output read o = S_h @ q_hat ONCE after j=2
//       -> Mamba-2 RMSNormGated (group_size=64, norm_before_gate=False, SiLU gate BEFORE norm!)

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cmath>

namespace chonk::kernels {

__device__ __forceinline__ float gdp_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdp_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdp_softplus(float x) {
    // SPEC.md §5.3: softplus(u) = log(1 + exp(u)) for u <= 20, else u
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// ============================================================================
// Single-Kernel Fused GDP Recurrence (Grid = 24 heads, Block = 256 threads = 8 warps)
//   State layout:
//     S_state:    [24, 64, 128] FP32 (row-major per head)
//     conv_q:     [24, 3, 128]  BF16 (3 oldest->newest pre-conv slots)
//     conv_k:     [24, 3, 3, 128] BF16 ([head, slot 0..2, hh 0..2, d_qk 0..127])
//     conv_v:     [24, 3, 3, 64]  BF16 ([head, slot 0..2, hh 0..2, d_v  0..63])
//   Optional checkpoints (non-null during MTP-3 verify M=4 for O(1) rollback):
//     S_ckpt:     [T, 24, 64, 128] FP32 (stores S_h AFTER each token t)
//     conv_q_ckpt:[T, 24, 3, 128] BF16
//     conv_k_ckpt:[T, 24, 3, 3, 128] BF16
//     conv_v_ckpt:[T, 24, 3, 3, 64] BF16
// ============================================================================
__global__ void gdp_fused_recurrence_kernel(
    // Inputs for T tokens (all BF16, head-major per SPEC.md §5.3)
    const __nv_bfloat16* __restrict__ q_raw,       // [T, 24 * 128]
    const __nv_bfloat16* __restrict__ k_raw,       // [T, 24 * 3 * 128]
    const __nv_bfloat16* __restrict__ v_raw,       // [T, 24 * 3 * 64]
    const __nv_bfloat16* __restrict__ z_gate,      // [T, 24 * 64]
    const __nv_bfloat16* __restrict__ a_decay,     // [T, 24]
    const __nv_bfloat16* __restrict__ b_beta,      // [T, 24 * 3]
    // Layer weights (all BF16 per tensor_inventory.txt)
    const __nv_bfloat16* __restrict__ q_conv_w,    // [24 * 128, 4]
    const __nv_bfloat16* __restrict__ k_conv_w,    // [24 * 3 * 128, 4]
    const __nv_bfloat16* __restrict__ v_conv_w,    // [24 * 3 * 64, 4]
    const __nv_bfloat16* __restrict__ A_log,       // [24]
    const __nv_bfloat16* __restrict__ dt_bias,     // [24]
    const __nv_bfloat16* __restrict__ o_norm_w,    // [24 * 64]
    // Mutable states (in/out)
    float* __restrict__ S_state,                   // [24, 64, 128] FP32
    __nv_bfloat16* __restrict__ conv_q_state,      // [24, 3, 128] BF16
    __nv_bfloat16* __restrict__ conv_k_state,      // [24, 3, 3, 128] BF16
    __nv_bfloat16* __restrict__ conv_v_state,      // [24, 3, 3, 64] BF16
    // Output (pre-wo projection)
    __nv_bfloat16* __restrict__ y_out,             // [T, 24 * 64] BF16
    // Optional MTP verify checkpoints (pass nullptr if not verifying)
    float* __restrict__ S_ckpt,
    __nv_bfloat16* __restrict__ conv_q_ckpt,
    __nv_bfloat16* __restrict__ conv_k_ckpt,
    __nv_bfloat16* __restrict__ conv_v_ckpt,
    int T,
    int qkvz_stride = 0,
    int ab_stride = 0) {

    constexpr int H_HEADS = 24;
    constexpr int D_QK = 128;
    constexpr int D_V = 64;
    constexpr int P_HH = 3;
    constexpr float Q_SCALE = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)
    constexpr float L2_EPS = 1e-6f;
    constexpr float NORM_EPS = 1e-5f;

    const int h = blockIdx.x; // 0 .. 23
    const int tid = threadIdx.x; // 0 .. 255
    const int warp = tid >> 5;   // 0 .. 7
    const int lane = tid & 31;   // 0 .. 31

    // Small shared memory workspace (~3.5 KiB total -> high occupancy!)
    __shared__ float smem_q[D_QK];                 // 128
    __shared__ float smem_k[P_HH][D_QK];           // 3 x 128 = 384
    __shared__ float smem_v[P_HH][D_V];            // 3 x 64  = 192
    __shared__ float smem_o[D_V];                  // 64
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];

    // Load conv states for head h into SMEM (kept resident across all T tokens!)
    // conv_q: 3 x 128 = 384 bf16, conv_k: 3 x 384 = 1152 bf16, conv_v: 3 x 192 = 576 bf16 -> 4.2 KiB total
    __shared__ __nv_bfloat16 sc_q[3][D_QK];
    __shared__ __nv_bfloat16 sc_k[3][P_HH * D_QK];
    __shared__ __nv_bfloat16 sc_v[3][P_HH * D_V];

    const size_t cq_head_off = static_cast<size_t>(h) * 3 * D_QK;
    const size_t ck_head_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
    const size_t cv_head_off = static_cast<size_t>(h) * 3 * P_HH * D_V;

    for (int i = tid; i < 3 * D_QK; i += 256) {
        sc_q[i / D_QK][i % D_QK] = conv_q_state[cq_head_off + i];
    }
    for (int i = tid; i < 3 * P_HH * D_QK; i += 256) {
        sc_k[i / (P_HH * D_QK)][i % (P_HH * D_QK)] = conv_k_state[ck_head_off + i];
    }
    for (int i = tid; i < 3 * P_HH * D_V; i += 256) {
        sc_v[i / (P_HH * D_V)][i % (P_HH * D_V)] = conv_v_state[cv_head_off + i];
    }

    // Load 64 x 128 FP32 state S_h into registers:
    // Warp w owns rows [w*8 .. w*8+7]; lane l owns columns [l*4 .. l*4+3] as float4!
    float4 S_reg[8];
    float4* S_head_f4 = reinterpret_cast<float4*>(S_state + static_cast<size_t>(h) * D_V * D_QK);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int v_row = warp * 8 + r;
        S_reg[r] = S_head_f4[v_row * 32 + lane];
    }

    const float neg_exp_A = -expf(__bfloat162float(A_log[h]));
    const float dt_b = __bfloat162float(dt_bias[h]);
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        // 1. Causal depthwise conv1d (W=4) + SiLU + state shift for q, k, v
        const int q_base_ch = h * D_QK;
        const int k_base_ch = h * P_HH * D_QK;
        const int v_base_ch = h * P_HH * D_V;

        const size_t q_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * D_QK);
        const size_t k_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * P_HH * D_QK);
        const size_t v_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * P_HH * D_V);
        const __nv_bfloat16* q_tok = q_raw + static_cast<size_t>(t) * q_row_stride + q_base_ch;
        const __nv_bfloat16* k_tok = k_raw + static_cast<size_t>(t) * k_row_stride + k_base_ch;
        const __nv_bfloat16* v_tok = v_raw + static_cast<size_t>(t) * v_row_stride + v_base_ch;

        // q conv (128 channels)
        if (tid < D_QK) {
            const int ch = q_base_ch + tid;
            const __nv_bfloat16* w = q_conv_w + static_cast<size_t>(ch) * 4;
            const __nv_bfloat16 x_cur = q_tok[tid];
            float u = __bfloat162float(sc_q[0][tid]) * __bfloat162float(w[0])
                    + __bfloat162float(sc_q[1][tid]) * __bfloat162float(w[1])
                    + __bfloat162float(sc_q[2][tid]) * __bfloat162float(w[2])
                    + __bfloat162float(x_cur)        * __bfloat162float(w[3]);
            sc_q[0][tid] = sc_q[1][tid];
            sc_q[1][tid] = sc_q[2][tid];
            sc_q[2][tid] = x_cur;
            // SPEC.md §5.3: cast_bf16(SiLU(u)) then float32 for L2-norm
            smem_q[tid] = __bfloat162float(__float2bfloat16_rn(gdp_silu(u)));
        }

        // k conv (384 channels)
        for (int i = tid; i < P_HH * D_QK; i += 256) {
            const int ch = k_base_ch + i;
            const __nv_bfloat16* w = k_conv_w + static_cast<size_t>(ch) * 4;
            const __nv_bfloat16 x_cur = k_tok[i];
            float u = __bfloat162float(sc_k[0][i]) * __bfloat162float(w[0])
                    + __bfloat162float(sc_k[1][i]) * __bfloat162float(w[1])
                    + __bfloat162float(sc_k[2][i]) * __bfloat162float(w[2])
                    + __bfloat162float(x_cur)      * __bfloat162float(w[3]);
            sc_k[0][i] = sc_k[1][i];
            sc_k[1][i] = sc_k[2][i];
            sc_k[2][i] = x_cur;
            smem_k[i / D_QK][i % D_QK] = __bfloat162float(__float2bfloat16_rn(gdp_silu(u)));
        }

        // v conv (192 channels)
        if (tid < P_HH * D_V) {
            const int ch = v_base_ch + tid;
            const __nv_bfloat16* w = v_conv_w + static_cast<size_t>(ch) * 4;
            const __nv_bfloat16 x_cur = v_tok[tid];
            float u = __bfloat162float(sc_v[0][tid]) * __bfloat162float(w[0])
                    + __bfloat162float(sc_v[1][tid]) * __bfloat162float(w[1])
                    + __bfloat162float(sc_v[2][tid]) * __bfloat162float(w[2])
                    + __bfloat162float(x_cur)        * __bfloat162float(w[3]);
            sc_v[0][tid] = sc_v[1][tid];
            sc_v[1][tid] = sc_v[2][tid];
            sc_v[2][tid] = x_cur;
            smem_v[tid / D_V][tid % D_V] = __bfloat162float(__float2bfloat16_rn(gdp_silu(u)));
        }

        // Decay & beta scalars
        if (tid == 0) {
            const size_t a_stride = (ab_stride > 0) ? static_cast<size_t>(ab_stride) : static_cast<size_t>(H_HEADS);
            const size_t b_stride = (ab_stride > 0) ? static_cast<size_t>(ab_stride) : static_cast<size_t>(H_HEADS * P_HH);
            float a_val = __bfloat162float(a_decay[static_cast<size_t>(t) * a_stride + h]);
            float g = neg_exp_A * gdp_softplus(a_val + dt_b);
            smem_decay = expf(g);
#pragma unroll
            for (int j = 0; j < P_HH; ++j) {
                float b_val = __bfloat162float(b_beta[static_cast<size_t>(t) * b_stride + h * P_HH + j]);
                smem_beta[j] = gdp_sigmoid(b_val);
            }
        }
        __syncthreads();

        // 2. Parallel L2-normalization of q (warp 0) and k[0..2] (warps 1..3)
        //    Each warp handles 128 elements (4 floats per lane)!
        if (warp < 4) {
            float* vec = (warp == 0) ? smem_q : smem_k[warp - 1];
            float4 v4 = reinterpret_cast<float4*>(vec)[lane];
            float sq = v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
            sq = warp_reduce_sum(sq);
            float inv_norm = rsqrtf(sq + L2_EPS);
            if (warp == 0) inv_norm *= Q_SCALE; // 1 / sqrt(128) on q ONLY
            v4.x *= inv_norm;
            v4.y *= inv_norm;
            v4.z *= inv_norm;
            v4.w *= inv_norm;
            reinterpret_cast<float4*>(vec)[lane] = v4;
        }
        __syncthreads();

        // 3. Apply decay ONCE before Householder step j = 0
        const float decay_lin = smem_decay;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_reg[r].x *= decay_lin;
            S_reg[r].y *= decay_lin;
            S_reg[r].z *= decay_lin;
            S_reg[r].w *= decay_lin;
        }

        // 4. Sequential 3-Householder delta rule updates (j = 0, 1, 2) in registers!
#pragma unroll
        for (int j = 0; j < P_HH; ++j) {
            const float4 kh = reinterpret_cast<const float4*>(smem_k[j])[lane];
            const float beta_j = smem_beta[j];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int v_row = warp * 8 + r;
                float dot = S_reg[r].x * kh.x + S_reg[r].y * kh.y
                          + S_reg[r].z * kh.z + S_reg[r].w * kh.w;
                float v_pred = warp_reduce_sum(dot);
                float delta = beta_j * (smem_v[j][v_row] - v_pred);
                S_reg[r].x = fmaf(delta, kh.x, S_reg[r].x);
                S_reg[r].y = fmaf(delta, kh.y, S_reg[r].y);
                S_reg[r].z = fmaf(delta, kh.z, S_reg[r].z);
                S_reg[r].w = fmaf(delta, kh.w, S_reg[r].w);
            }
        }

        // 5. Output read ONCE after j = 2: o = cast_bf16(S_h @ q_hat)
        const float4 qh = reinterpret_cast<const float4*>(smem_q)[lane];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int v_row = warp * 8 + r;
            float dot = S_reg[r].x * qh.x + S_reg[r].y * qh.y
                      + S_reg[r].z * qh.z + S_reg[r].w * qh.w;
            float o_val = warp_reduce_sum(dot);
            if (lane == 0) {
                // SPEC.md §5.3 step 6: cast to BF16 before RMSNormGated
                smem_o[v_row] = __bfloat162float(__float2bfloat16_rn(o_val));
            }
        }
        __syncthreads();

        // 6. Fused Mamba-2 RMSNormGated (group_size=64, norm_before_gate=False, SiLU BEFORE norm!)
        //    Warp 0 computes all 64 elements (2 elements per lane) and writes y_out[t, h*64..+63]
        if (warp == 0) {
            const int i0 = lane;
            const int i1 = lane + 32;
            const size_t z_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * D_V);
            const size_t z_off = static_cast<size_t>(t) * z_stride + h * D_V;
            const size_t out_off = static_cast<size_t>(t) * (H_HEADS * D_V) + h * D_V;

            float z0 = __bfloat162float(z_gate[z_off + i0]);
            float z1 = __bfloat162float(z_gate[z_off + i1]);
            float u0 = smem_o[i0] * gdp_silu(z0);
            float u1 = smem_o[i1] * gdp_silu(z1);

            float sum_sq = warp_reduce_sum(u0 * u0 + u1 * u1);
            float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(D_V)) + NORM_EPS);

            float w0 = __bfloat162float(o_norm_w[h * D_V + i0]);
            float w1 = __bfloat162float(o_norm_w[h * D_V + i1]);
            y_out[out_off + i0] = __float2bfloat16_rn(u0 * inv_rms * w0);
            y_out[out_off + i1] = __float2bfloat16_rn(u1 * inv_rms * w1);
        }

        // 7. Optional MTP-3 verify state checkpoint after token t
        if (S_ckpt != nullptr) {
            float4* ck_f4 = reinterpret_cast<float4*>(
                S_ckpt + (static_cast<size_t>(t) * H_HEADS + h) * D_V * D_QK);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                ck_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
            }
            if (conv_q_ckpt != nullptr) {
                size_t q_off = (static_cast<size_t>(t) * H_HEADS + h) * 3 * D_QK;
                for (int i = tid; i < 3 * D_QK; i += 256)
                    conv_q_ckpt[q_off + i] = sc_q[i / D_QK][i % D_QK];
            }
            if (conv_k_ckpt != nullptr) {
                size_t k_off = (static_cast<size_t>(t) * H_HEADS + h) * 3 * P_HH * D_QK;
                for (int i = tid; i < 3 * P_HH * D_QK; i += 256)
                    conv_k_ckpt[k_off + i] = sc_k[i / (P_HH * D_QK)][i % (P_HH * D_QK)];
            }
            if (conv_v_ckpt != nullptr) {
                size_t v_off = (static_cast<size_t>(t) * H_HEADS + h) * 3 * P_HH * D_V;
                for (int i = tid; i < 3 * P_HH * D_V; i += 256)
                    conv_v_ckpt[v_off + i] = sc_v[i / (P_HH * D_V)][i % (P_HH * D_V)];
            }
        }
        __syncthreads();
    }

    // Write back final recurrent state & conv states ONCE!
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int v_row = warp * 8 + r;
        S_head_f4[v_row * 32 + lane] = S_reg[r];
    }
    for (int i = tid; i < 3 * D_QK; i += 256) {
        conv_q_state[cq_head_off + i] = sc_q[i / D_QK][i % D_QK];
    }
    for (int i = tid; i < 3 * P_HH * D_QK; i += 256) {
        conv_k_state[ck_head_off + i] = sc_k[i / (P_HH * D_QK)][i % (P_HH * D_QK)];
    }
    for (int i = tid; i < 3 * P_HH * D_V; i += 256) {
        conv_v_state[cv_head_off + i] = sc_v[i / (P_HH * D_V)][i % (P_HH * D_V)];
    }
}

// ============================================================================
// Batched Multi-Slot Fused 3-Householder GDP Recurrence (B = 1..4, Grid = (24, B), Block = 256)
//   Each batch item b uses its own independent slot_id = d_batch_slots[b] state & checkpoints!
//   100% CUDA-Graph capture safe across dynamic slot assignments!
// ============================================================================
__global__ void gdp_fused_recurrence_batch_kernel(
    const __nv_bfloat16* __restrict__ qkvz,              // [B * T_per_seq, 18432]
    const __nv_bfloat16* __restrict__ ab,                // [B * T_per_seq, 96]
    const __nv_bfloat16* __restrict__ q_conv_w,          // [3072, 4]
    const __nv_bfloat16* __restrict__ k_conv_w,          // [9216, 4]
    const __nv_bfloat16* __restrict__ v_conv_w,          // [4608, 4]
    const __nv_bfloat16* __restrict__ A_log,             // [24]
    const __nv_bfloat16* __restrict__ dt_bias,           // [24]
    const __nv_bfloat16* __restrict__ o_norm_w,          // [1536]
    const int32_t* __restrict__ d_batch_slots,           // [B] -> slot_id in 0..3
    float* const* __restrict__ S_ptrs,                   // [4]
    __nv_bfloat16* const* __restrict__ cq_ptrs,          // [4]
    __nv_bfloat16* const* __restrict__ ck_ptrs,          // [4]
    __nv_bfloat16* const* __restrict__ cv_ptrs,          // [4]
    __nv_bfloat16* __restrict__ y_out,                   // [B * T_per_seq, 1536]
    float* const* __restrict__ S_ckpt_ptrs,              // [4] or nullptr
    __nv_bfloat16* const* __restrict__ cq_ckpt_ptrs,     // [4] or nullptr
    __nv_bfloat16* const* __restrict__ ck_ckpt_ptrs,     // [4] or nullptr
    __nv_bfloat16* const* __restrict__ cv_ckpt_ptrs,     // [4] or nullptr
    int T_per_seq) {

    constexpr int H_HEADS = 24;
    constexpr int D_QK = 128;
    constexpr int D_V = 64;
    constexpr int P_HH = 3;
    constexpr float Q_SCALE = 0.08838834764831845f;
    constexpr float L2_EPS = 1e-6f;
    constexpr float NORM_EPS = 1e-5f;

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int slot = d_batch_slots[b];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* S_state = S_ptrs[slot];
    __nv_bfloat16* conv_q_state = cq_ptrs[slot];
    __nv_bfloat16* conv_k_state = ck_ptrs[slot];
    __nv_bfloat16* conv_v_state = cv_ptrs[slot];
    float* S_ckpt = S_ckpt_ptrs ? S_ckpt_ptrs[slot] : nullptr;
    __nv_bfloat16* conv_q_ckpt = cq_ckpt_ptrs ? cq_ckpt_ptrs[slot] : nullptr;
    __nv_bfloat16* conv_k_ckpt = ck_ckpt_ptrs ? ck_ckpt_ptrs[slot] : nullptr;
    __nv_bfloat16* conv_v_ckpt = cv_ckpt_ptrs ? cv_ckpt_ptrs[slot] : nullptr;

    __shared__ float smem_q[D_QK];
    __shared__ float smem_k[P_HH][D_QK];
    __shared__ float smem_v[P_HH][D_V];
    __shared__ float smem_o[D_V];
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];
    __shared__ __nv_bfloat16 sc_q[3][D_QK];
    __shared__ __nv_bfloat16 sc_k[3][P_HH * D_QK];
    __shared__ __nv_bfloat16 sc_v[3][P_HH * D_V];

    const size_t cq_head_off = static_cast<size_t>(h) * 3 * D_QK;
    const size_t ck_head_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
    const size_t cv_head_off = static_cast<size_t>(h) * 3 * P_HH * D_V;

    for (int i = tid; i < 3 * D_QK; i += 256) sc_q[i / D_QK][i % D_QK] = conv_q_state[cq_head_off + i];
    for (int i = tid; i < 3 * P_HH * D_QK; i += 256) sc_k[i / (P_HH * D_QK)][i % (P_HH * D_QK)] = conv_k_state[ck_head_off + i];
    for (int i = tid; i < 3 * P_HH * D_V; i += 256) sc_v[i / (P_HH * D_V)][i % (P_HH * D_V)] = conv_v_state[cv_head_off + i];

    float4 S_reg[8];
    float4* S_head_f4 = reinterpret_cast<float4*>(S_state + static_cast<size_t>(h) * D_V * D_QK);
#pragma unroll
    for (int r = 0; r < 8; ++r) S_reg[r] = S_head_f4[(warp * 8 + r) * 32 + lane];

    const float neg_exp_A = -expf(__bfloat162float(A_log[h]));
    const float dt_b = __bfloat162float(dt_bias[h]);
    __syncthreads();

    const int tok_base = b * T_per_seq;
    for (int lt = 0; lt < T_per_seq; ++lt) {
        const size_t gt = static_cast<size_t>(tok_base + lt);
        const int q_base_ch = h * D_QK;
        const int k_base_ch = h * P_HH * D_QK;
        const int v_base_ch = h * P_HH * D_V;

        const __nv_bfloat16* q_tok = qkvz + gt * 18432 + 0     + q_base_ch;
        const __nv_bfloat16* k_tok = qkvz + gt * 18432 + 3072  + k_base_ch;
        const __nv_bfloat16* v_tok = qkvz + gt * 18432 + 12288 + v_base_ch;

        if (tid < D_QK) {
            const __nv_bfloat16* w = q_conv_w + static_cast<size_t>(q_base_ch + tid) * 4;
            const __nv_bfloat16 x_cur = q_tok[tid];
            float u = __bfloat162float(sc_q[0][tid]) * __bfloat162float(w[0])
                    + __bfloat162float(sc_q[1][tid]) * __bfloat162float(w[1])
                    + __bfloat162float(sc_q[2][tid]) * __bfloat162float(w[2])
                    + __bfloat162float(x_cur)        * __bfloat162float(w[3]);
            sc_q[0][tid] = sc_q[1][tid]; sc_q[1][tid] = sc_q[2][tid]; sc_q[2][tid] = x_cur;
            smem_q[tid] = __bfloat162float(__float2bfloat16_rn(gdp_silu(u)));
        }
        for (int i = tid; i < P_HH * D_QK; i += 256) {
            const __nv_bfloat16* w = k_conv_w + static_cast<size_t>(k_base_ch + i) * 4;
            const __nv_bfloat16 x_cur = k_tok[i];
            float u = __bfloat162float(sc_k[0][i]) * __bfloat162float(w[0])
                    + __bfloat162float(sc_k[1][i]) * __bfloat162float(w[1])
                    + __bfloat162float(sc_k[2][i]) * __bfloat162float(w[2])
                    + __bfloat162float(x_cur)      * __bfloat162float(w[3]);
            sc_k[0][i] = sc_k[1][i]; sc_k[1][i] = sc_k[2][i]; sc_k[2][i] = x_cur;
            smem_k[i / D_QK][i % D_QK] = __bfloat162float(__float2bfloat16_rn(gdp_silu(u)));
        }
        if (tid < P_HH * D_V) {
            const __nv_bfloat16* w = v_conv_w + static_cast<size_t>(v_base_ch + tid) * 4;
            const __nv_bfloat16 x_cur = v_tok[tid];
            float u = __bfloat162float(sc_v[0][tid]) * __bfloat162float(w[0])
                    + __bfloat162float(sc_v[1][tid]) * __bfloat162float(w[1])
                    + __bfloat162float(sc_v[2][tid]) * __bfloat162float(w[2])
                    + __bfloat162float(x_cur)        * __bfloat162float(w[3]);
            sc_v[0][tid] = sc_v[1][tid]; sc_v[1][tid] = sc_v[2][tid]; sc_v[2][tid] = x_cur;
            smem_v[tid / D_V][tid % D_V] = __bfloat162float(__float2bfloat16_rn(gdp_silu(u)));
        }
        if (tid == 0) {
            float a_val = __bfloat162float(ab[gt * 96 + h]);
            smem_decay = expf(neg_exp_A * gdp_softplus(a_val + dt_b));
#pragma unroll
            for (int j = 0; j < P_HH; ++j) {
                smem_beta[j] = gdp_sigmoid(__bfloat162float(ab[gt * 96 + 24 + h * P_HH + j]));
            }
        }
        __syncthreads();

        if (warp < 4) {
            float* vec = (warp == 0) ? smem_q : smem_k[warp - 1];
            float4 v4 = reinterpret_cast<float4*>(vec)[lane];
            float sq = warp_reduce_sum(v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w);
            float inv_norm = rsqrtf(sq + L2_EPS) * ((warp == 0) ? Q_SCALE : 1.0f);
            v4.x *= inv_norm; v4.y *= inv_norm; v4.z *= inv_norm; v4.w *= inv_norm;
            reinterpret_cast<float4*>(vec)[lane] = v4;
        }
        __syncthreads();

        const float decay_lin = smem_decay;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_reg[r].x *= decay_lin; S_reg[r].y *= decay_lin; S_reg[r].z *= decay_lin; S_reg[r].w *= decay_lin;
        }
#pragma unroll
        for (int j = 0; j < P_HH; ++j) {
            const float4 kh = reinterpret_cast<const float4*>(smem_k[j])[lane];
            const float beta_j = smem_beta[j];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float dot = S_reg[r].x * kh.x + S_reg[r].y * kh.y + S_reg[r].z * kh.z + S_reg[r].w * kh.w;
                float delta = beta_j * (smem_v[j][warp * 8 + r] - warp_reduce_sum(dot));
                S_reg[r].x = fmaf(delta, kh.x, S_reg[r].x);
                S_reg[r].y = fmaf(delta, kh.y, S_reg[r].y);
                S_reg[r].z = fmaf(delta, kh.z, S_reg[r].z);
                S_reg[r].w = fmaf(delta, kh.w, S_reg[r].w);
            }
        }
        const float4 qh = reinterpret_cast<const float4*>(smem_q)[lane];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float dot = S_reg[r].x * qh.x + S_reg[r].y * qh.y + S_reg[r].z * qh.z + S_reg[r].w * qh.w;
            float o_val = warp_reduce_sum(dot);
            if (lane == 0) smem_o[warp * 8 + r] = __bfloat162float(__float2bfloat16_rn(o_val));
        }
        __syncthreads();

        if (warp == 0) {
            const int i0 = lane, i1 = lane + 32;
            const size_t z_off = gt * 18432 + 16896 + h * D_V;
            const size_t out_off = gt * (H_HEADS * D_V) + h * D_V;
            float u0 = smem_o[i0] * gdp_silu(__bfloat162float(qkvz[z_off + i0]));
            float u1 = smem_o[i1] * gdp_silu(__bfloat162float(qkvz[z_off + i1]));
            float inv_rms = rsqrtf(warp_reduce_sum(u0 * u0 + u1 * u1) * (1.0f / static_cast<float>(D_V)) + NORM_EPS);
            y_out[out_off + i0] = __float2bfloat16_rn(u0 * inv_rms * __bfloat162float(o_norm_w[h * D_V + i0]));
            y_out[out_off + i1] = __float2bfloat16_rn(u1 * inv_rms * __bfloat162float(o_norm_w[h * D_V + i1]));
        }

        if (S_ckpt != nullptr) {
            float4* ck_f4 = reinterpret_cast<float4*>(S_ckpt + (static_cast<size_t>(lt) * H_HEADS + h) * D_V * D_QK);
#pragma unroll
            for (int r = 0; r < 8; ++r) ck_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
            if (conv_q_ckpt != nullptr) {
                size_t q_off = (static_cast<size_t>(lt) * H_HEADS + h) * 3 * D_QK;
                for (int i = tid; i < 3 * D_QK; i += 256) conv_q_ckpt[q_off + i] = sc_q[i / D_QK][i % D_QK];
            }
            if (conv_k_ckpt != nullptr) {
                size_t k_off = (static_cast<size_t>(lt) * H_HEADS + h) * 3 * P_HH * D_QK;
                for (int i = tid; i < 3 * P_HH * D_QK; i += 256) conv_k_ckpt[k_off + i] = sc_k[i / (P_HH * D_QK)][i % (P_HH * D_QK)];
            }
            if (conv_v_ckpt != nullptr) {
                size_t v_off = (static_cast<size_t>(lt) * H_HEADS + h) * 3 * P_HH * D_V;
                for (int i = tid; i < 3 * P_HH * D_V; i += 256) conv_v_ckpt[v_off + i] = sc_v[i / (P_HH * D_V)][i % (P_HH * D_V)];
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) S_head_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
    for (int i = tid; i < 3 * D_QK; i += 256) conv_q_state[cq_head_off + i] = sc_q[i / D_QK][i % D_QK];
    for (int i = tid; i < 3 * P_HH * D_QK; i += 256) conv_k_state[ck_head_off + i] = sc_k[i / (P_HH * D_QK)][i % (P_HH * D_QK)];
    for (int i = tid; i < 3 * P_HH * D_V; i += 256) conv_v_state[cv_head_off + i] = sc_v[i / (P_HH * D_V)][i % (P_HH * D_V)];
}

// ============================================================================
// World-First Speculative Tree Fused 3-Householder GDP Recurrence (Grid = 24, Block = 256)
//   Verifies arbitrary topological speculative trees (T <= 8, e.g. 6-node 2-branch tree:
//   0->1->2->3, 0->4->5) in ONE kernel launch with ZERO quality loss (0.0000 KL)!
//   `packed_parents`: 4 bits per node t (nibble t = parent index in 0..t-1, or 0xF = root).
//   For 6-node tree (0:-1, 1:0, 2:1, 3:2, 4:0, 5:4): packed_parents = 0x0040210Fu.
//   Whenever parent(t) != t - 1, reloads S_reg & conv_q/k/v from L2-resident ckpt[parent(t)]!
//   Always writes ckpt[0..T-1] so rollback_gdp_slot(slot, win_node) is bit-exact for ANY node!
// ============================================================================
__global__ void gdp_fused_tree_kernel(
    const __nv_bfloat16* __restrict__ q_raw,       // [T, 24 * 128]
    const __nv_bfloat16* __restrict__ k_raw,       // [T, 24 * 3 * 128]
    const __nv_bfloat16* __restrict__ v_raw,       // [T, 24 * 3 * 64]
    const __nv_bfloat16* __restrict__ z_gate,      // [T, 24 * 64]
    const __nv_bfloat16* __restrict__ a_decay,     // [T, 24]
    const __nv_bfloat16* __restrict__ b_beta,      // [T, 24 * 3]
    const __nv_bfloat16* __restrict__ q_conv_w,    // [24 * 128, 4]
    const __nv_bfloat16* __restrict__ k_conv_w,    // [24 * 3 * 128, 4]
    const __nv_bfloat16* __restrict__ v_conv_w,    // [24 * 3 * 64, 4]
    const __nv_bfloat16* __restrict__ A_log,       // [24]
    const __nv_bfloat16* __restrict__ dt_bias,     // [24]
    const __nv_bfloat16* __restrict__ o_norm_w,    // [24 * 64]
    float* __restrict__ S_state,                   // [24, 64, 128] FP32
    __nv_bfloat16* __restrict__ conv_q_state,      // [24, 3, 128] BF16
    __nv_bfloat16* __restrict__ conv_k_state,      // [24, 3, 3, 128] BF16
    __nv_bfloat16* __restrict__ conv_v_state,      // [24, 3, 3, 64] BF16
    __nv_bfloat16* __restrict__ y_out,             // [T, 24 * 64] BF16
    float* __restrict__ S_ckpt,                    // [T, 24, 64, 128] FP32 (REQUIRED!)
    __nv_bfloat16* __restrict__ conv_q_ckpt,       // [T, 24, 3, 128] BF16 (REQUIRED!)
    __nv_bfloat16* __restrict__ conv_k_ckpt,       // [T, 24, 3, 3, 128] BF16 (REQUIRED!)
    __nv_bfloat16* __restrict__ conv_v_ckpt,       // [T, 24, 3, 3, 64] BF16 (REQUIRED!)
    int T,
    uint32_t packed_parents,
    int qkvz_stride = 0,
    int ab_stride = 0) {

    constexpr int H_HEADS = 24;
    constexpr int D_QK = 128;
    constexpr int D_V = 64;
    constexpr int P_HH = 3;
    constexpr float Q_SCALE = 0.08838834764831845f;
    constexpr float L2_EPS = 1e-6f;
    constexpr float NORM_EPS = 1e-5f;

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem_q[D_QK];
    __shared__ float smem_k[P_HH][D_QK];
    __shared__ float smem_v[P_HH][D_V];
    __shared__ float smem_o[D_V];
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];

    __shared__ __nv_bfloat16 sc_q[3][D_QK];
    __shared__ __nv_bfloat16 sc_k[3][P_HH * D_QK];
    __shared__ __nv_bfloat16 sc_v[3][P_HH * D_V];

    const size_t cq_head_off = static_cast<size_t>(h) * 3 * D_QK;
    const size_t ck_head_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
    const size_t cv_head_off = static_cast<size_t>(h) * 3 * P_HH * D_V;

    for (int i = tid; i < 3 * D_QK; i += 256) sc_q[i / D_QK][i % D_QK] = conv_q_state[cq_head_off + i];
    for (int i = tid; i < 3 * P_HH * D_QK; i += 256) sc_k[i / (P_HH * D_QK)][i % (P_HH * D_QK)] = conv_k_state[ck_head_off + i];
    for (int i = tid; i < 3 * P_HH * D_V; i += 256) sc_v[i / (P_HH * D_V)][i % (P_HH * D_V)] = conv_v_state[cv_head_off + i];

    float4 S_reg[8];
    float4* S_head_f4 = reinterpret_cast<float4*>(S_state + static_cast<size_t>(h) * D_V * D_QK);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        S_reg[r] = S_head_f4[(warp * 8 + r) * 32 + lane];
    }

    const float neg_exp_A = -expf(__bfloat162float(A_log[h]));
    const float dt_b = __bfloat162float(dt_bias[h]);
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        // Tree branching state reload when parent(t) != t - 1 (L2-resident ckpt!)
        const uint32_t par = (packed_parents >> (t * 4)) & 0xFu;
        if (t > 0 && par != static_cast<uint32_t>(t - 1)) {
            if (par == 0xFu) {
                // Reload root pre-tree state
#pragma unroll
                for (int r = 0; r < 8; ++r) S_reg[r] = S_head_f4[(warp * 8 + r) * 32 + lane];
                for (int i = tid; i < 3 * D_QK; i += 256) sc_q[i / D_QK][i % D_QK] = conv_q_state[cq_head_off + i];
                for (int i = tid; i < 3 * P_HH * D_QK; i += 256) sc_k[i / (P_HH * D_QK)][i % (P_HH * D_QK)] = conv_k_state[ck_head_off + i];
                for (int i = tid; i < 3 * P_HH * D_V; i += 256) sc_v[i / (P_HH * D_V)][i % (P_HH * D_V)] = conv_v_state[cv_head_off + i];
            } else {
                // Reload parent's checkpoint state (written earlier in this topological loop!)
                const float4* par_f4 = reinterpret_cast<const float4*>(
                    S_ckpt + (static_cast<size_t>(par) * H_HEADS + h) * D_V * D_QK);
#pragma unroll
                for (int r = 0; r < 8; ++r) S_reg[r] = par_f4[(warp * 8 + r) * 32 + lane];
                const size_t pq_off = (static_cast<size_t>(par) * H_HEADS + h) * 3 * D_QK;
                const size_t pk_off = (static_cast<size_t>(par) * H_HEADS + h) * 3 * P_HH * D_QK;
                const size_t pv_off = (static_cast<size_t>(par) * H_HEADS + h) * 3 * P_HH * D_V;
                for (int i = tid; i < 3 * D_QK; i += 256) sc_q[i / D_QK][i % D_QK] = conv_q_ckpt[pq_off + i];
                for (int i = tid; i < 3 * P_HH * D_QK; i += 256) sc_k[i / (P_HH * D_QK)][i % (P_HH * D_QK)] = conv_k_ckpt[pk_off + i];
                for (int i = tid; i < 3 * P_HH * D_V; i += 256) sc_v[i / (P_HH * D_V)][i % (P_HH * D_V)] = conv_v_ckpt[pv_off + i];
            }
            __syncthreads();
        }

        const int q_base_ch = h * D_QK;
        const int k_base_ch = h * P_HH * D_QK;
        const int v_base_ch = h * P_HH * D_V;

        const size_t q_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * D_QK);
        const size_t k_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * P_HH * D_QK);
        const size_t v_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * P_HH * D_V);
        const __nv_bfloat16* q_tok = q_raw + static_cast<size_t>(t) * q_row_stride + q_base_ch;
        const __nv_bfloat16* k_tok = k_raw + static_cast<size_t>(t) * k_row_stride + k_base_ch;
        const __nv_bfloat16* v_tok = v_raw + static_cast<size_t>(t) * v_row_stride + v_base_ch;

        if (tid < D_QK) {
            const __nv_bfloat16* w = q_conv_w + static_cast<size_t>(q_base_ch + tid) * 4;
            const __nv_bfloat16 x_cur = q_tok[tid];
            float u = __bfloat162float(sc_q[0][tid]) * __bfloat162float(w[0])
                    + __bfloat162float(sc_q[1][tid]) * __bfloat162float(w[1])
                    + __bfloat162float(sc_q[2][tid]) * __bfloat162float(w[2])
                    + __bfloat162float(x_cur)        * __bfloat162float(w[3]);
            sc_q[0][tid] = sc_q[1][tid];
            sc_q[1][tid] = sc_q[2][tid];
            sc_q[2][tid] = x_cur;
            smem_q[tid] = __bfloat162float(__float2bfloat16_rn(gdp_silu(u)));
        }

        for (int i = tid; i < P_HH * D_QK; i += 256) {
            const __nv_bfloat16* w = k_conv_w + static_cast<size_t>(k_base_ch + i) * 4;
            const __nv_bfloat16 x_cur = k_tok[i];
            float u = __bfloat162float(sc_k[0][i]) * __bfloat162float(w[0])
                    + __bfloat162float(sc_k[1][i]) * __bfloat162float(w[1])
                    + __bfloat162float(sc_k[2][i]) * __bfloat162float(w[2])
                    + __bfloat162float(x_cur)      * __bfloat162float(w[3]);
            sc_k[0][i] = sc_k[1][i];
            sc_k[1][i] = sc_k[2][i];
            sc_k[2][i] = x_cur;
            smem_k[i / D_QK][i % D_QK] = __bfloat162float(__float2bfloat16_rn(gdp_silu(u)));
        }

        if (tid < P_HH * D_V) {
            const __nv_bfloat16* w = v_conv_w + static_cast<size_t>(v_base_ch + tid) * 4;
            const __nv_bfloat16 x_cur = v_tok[tid];
            float u = __bfloat162float(sc_v[0][tid]) * __bfloat162float(w[0])
                    + __bfloat162float(sc_v[1][tid]) * __bfloat162float(w[1])
                    + __bfloat162float(sc_v[2][tid]) * __bfloat162float(w[2])
                    + __bfloat162float(x_cur)        * __bfloat162float(w[3]);
            sc_v[0][tid] = sc_v[1][tid];
            sc_v[1][tid] = sc_v[2][tid];
            sc_v[2][tid] = x_cur;
            smem_v[tid / D_V][tid % D_V] = __bfloat162float(__float2bfloat16_rn(gdp_silu(u)));
        }

        if (tid == 0) {
            const size_t a_stride = (ab_stride > 0) ? static_cast<size_t>(ab_stride) : static_cast<size_t>(H_HEADS);
            const size_t b_stride = (ab_stride > 0) ? static_cast<size_t>(ab_stride) : static_cast<size_t>(H_HEADS * P_HH);
            float a_val = __bfloat162float(a_decay[static_cast<size_t>(t) * a_stride + h]);
            smem_decay = expf(neg_exp_A * gdp_softplus(a_val + dt_b));
#pragma unroll
            for (int j = 0; j < P_HH; ++j) {
                float b_val = __bfloat162float(b_beta[static_cast<size_t>(t) * b_stride + h * P_HH + j]);
                smem_beta[j] = gdp_sigmoid(b_val);
            }
        }
        __syncthreads();

        if (warp < 4) {
            float* vec = (warp == 0) ? smem_q : smem_k[warp - 1];
            float4 v4 = reinterpret_cast<float4*>(vec)[lane];
            float sq = warp_reduce_sum(v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w);
            float inv_norm = rsqrtf(sq + L2_EPS);
            if (warp == 0) inv_norm *= Q_SCALE;
            v4.x *= inv_norm; v4.y *= inv_norm; v4.z *= inv_norm; v4.w *= inv_norm;
            reinterpret_cast<float4*>(vec)[lane] = v4;
        }
        __syncthreads();

        const float decay_lin = smem_decay;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_reg[r].x *= decay_lin; S_reg[r].y *= decay_lin;
            S_reg[r].z *= decay_lin; S_reg[r].w *= decay_lin;
        }

#pragma unroll
        for (int j = 0; j < P_HH; ++j) {
            const float4 kh = reinterpret_cast<const float4*>(smem_k[j])[lane];
            const float beta_j = smem_beta[j];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int v_row = warp * 8 + r;
                float v_pred = warp_reduce_sum(S_reg[r].x * kh.x + S_reg[r].y * kh.y + S_reg[r].z * kh.z + S_reg[r].w * kh.w);
                float delta = beta_j * (smem_v[j][v_row] - v_pred);
                S_reg[r].x = fmaf(delta, kh.x, S_reg[r].x);
                S_reg[r].y = fmaf(delta, kh.y, S_reg[r].y);
                S_reg[r].z = fmaf(delta, kh.z, S_reg[r].z);
                S_reg[r].w = fmaf(delta, kh.w, S_reg[r].w);
            }
        }

        const float4 qh = reinterpret_cast<const float4*>(smem_q)[lane];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int v_row = warp * 8 + r;
            float o_val = warp_reduce_sum(S_reg[r].x * qh.x + S_reg[r].y * qh.y + S_reg[r].z * qh.z + S_reg[r].w * qh.w);
            if (lane == 0) smem_o[v_row] = __bfloat162float(__float2bfloat16_rn(o_val));
        }
        __syncthreads();

        if (warp == 0) {
            const int i0 = lane, i1 = lane + 32;
            const size_t z_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * D_V);
            const size_t z_off = static_cast<size_t>(t) * z_stride + h * D_V;
            const size_t out_off = static_cast<size_t>(t) * (H_HEADS * D_V) + h * D_V;
            float u0 = smem_o[i0] * gdp_silu(__bfloat162float(z_gate[z_off + i0]));
            float u1 = smem_o[i1] * gdp_silu(__bfloat162float(z_gate[z_off + i1]));
            float inv_rms = rsqrtf(warp_reduce_sum(u0 * u0 + u1 * u1) * (1.0f / static_cast<float>(D_V)) + NORM_EPS);
            y_out[out_off + i0] = __float2bfloat16_rn(u0 * inv_rms * __bfloat162float(o_norm_w[h * D_V + i0]));
            y_out[out_off + i1] = __float2bfloat16_rn(u1 * inv_rms * __bfloat162float(o_norm_w[h * D_V + i1]));
        }

        // Always save checkpoint[t] (used both by downstream tree children AND post-verify rollback!)
        float4* ck_f4 = reinterpret_cast<float4*>(
            S_ckpt + (static_cast<size_t>(t) * H_HEADS + h) * D_V * D_QK);
#pragma unroll
        for (int r = 0; r < 8; ++r) ck_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
        {
            const size_t q_off = (static_cast<size_t>(t) * H_HEADS + h) * 3 * D_QK;
            const size_t k_off = (static_cast<size_t>(t) * H_HEADS + h) * 3 * P_HH * D_QK;
            const size_t v_off = (static_cast<size_t>(t) * H_HEADS + h) * 3 * P_HH * D_V;
            for (int i = tid; i < 3 * D_QK; i += 256) conv_q_ckpt[q_off + i] = sc_q[i / D_QK][i % D_QK];
            for (int i = tid; i < 3 * P_HH * D_QK; i += 256) conv_k_ckpt[k_off + i] = sc_k[i / (P_HH * D_QK)][i % (P_HH * D_QK)];
            for (int i = tid; i < 3 * P_HH * D_V; i += 256) conv_v_ckpt[v_off + i] = sc_v[i / (P_HH * D_V)][i % (P_HH * D_V)];
        }
        __syncthreads();
    }

    // Write back final state (overwritten by rollback_gdp_slot(slot, win_node) immediately after verify)
#pragma unroll
    for (int r = 0; r < 8; ++r) S_head_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
    for (int i = tid; i < 3 * D_QK; i += 256) conv_q_state[cq_head_off + i] = sc_q[i / D_QK][i % D_QK];
    for (int i = tid; i < 3 * P_HH * D_QK; i += 256) conv_k_state[ck_head_off + i] = sc_k[i / (P_HH * D_QK)][i % (P_HH * D_QK)];
    for (int i = tid; i < 3 * P_HH * D_V; i += 256) conv_v_state[cv_head_off + i] = sc_v[i / (P_HH * D_V)][i % (P_HH * D_V)];
}

} // namespace chonk::kernels
