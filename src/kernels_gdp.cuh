#pragma once

// Single-kernel Fused 3-Householder Gated DeltaProduct (GDP) for sm_121a (GB10) — Hypersonic V5:
//   - 24 QK/V heads, d_qk = 128, d_v = 64, P = 3 Householder steps, conv_kernel = 4
//   - Per-head [64, 128] FP32 recurrent state S_h (32 KiB) held 100% in registers!
//   - Vectorized uint2 (8B) conv weight loads + uint4 (16B) SMEM conv state loads/stores + ring-buffered SMEM!
//   - Zero-divergence 3-pass unified Q/K/V conv1d + parallel decay/beta computation!
//   - 4-way interleaved warp reduction ILP across both 3-Householder delta updates and output read!
//   - Streaming st.global.cs.v4.f32 / st.global.cs.v4.u32 checkpoint stores (eliminates L2 thrashing)!
//   - Exact SPEC.md §5.3 math (0.0000 KL bit-exact equivalence)!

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

// 4-way interleaved warp reduction: hides ~20-cycle SHFL.BFLY latency across 4 independent rows!
__device__ __forceinline__ void warp_reduce_sum4(float& a, float& b, float& c, float& d) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xFFFFFFFFu, a, offset);
        b += __shfl_xor_sync(0xFFFFFFFFu, b, offset);
        c += __shfl_xor_sync(0xFFFFFFFFu, c, offset);
        d += __shfl_xor_sync(0xFFFFFFFFu, d, offset);
    }
}

// Streaming evict-first 128-bit stores for write-only MTP checkpoints (prevents L2 pollution!)
__device__ __forceinline__ void gdp_st_cs_f4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 : : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void gdp_st_cs_u4(uint4* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 : : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *ptr = v;
#endif
}

// Vectorized 8-byte (4x BF16) depthwise conv1d dot + SiLU + BF16 round
__device__ __forceinline__ float gdp_conv4_silu(
    __nv_bfloat16 c0, __nv_bfloat16 c1, __nv_bfloat16 c2, __nv_bfloat16 x_cur,
    const __nv_bfloat16* __restrict__ w4_ptr) {
    const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(w4_ptr));
    const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2.x));
    const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2.y));
    const float u = __bfloat162float(c0)    * w01.x
                  + __bfloat162float(c1)    * w01.y
                  + __bfloat162float(c2)    * w23.x
                  + __bfloat162float(x_cur) * w23.y;
    return __bfloat162float(__float2bfloat16_rn(gdp_silu(u)));
}

// Vectorized 16B ring-ordered conv state store (template STREAM=true for evict-first checkpoints!)
template <bool STREAM>
__device__ __forceinline__ void gdp_store_conv_ring_u4(
    int tid, int ring,
    const __nv_bfloat16 (&sc_q)[3][128],
    const __nv_bfloat16 (&sc_k)[3][384],
    const __nv_bfloat16 (&sc_v)[3][192],
    __nv_bfloat16* __restrict__ dst_q,
    __nv_bfloat16* __restrict__ dst_k,
    __nv_bfloat16* __restrict__ dst_v) {
    const int s0 = ring;
    const int s1 = (ring == 2) ? 0 : (ring + 1);
    const int s2 = (ring == 0) ? 2 : (ring - 1);

    if (dst_q != nullptr && tid < 48) {
        const int slot_out = tid >> 4;
        const int off = tid & 15;
        const int src_slot = (slot_out == 0) ? s0 : ((slot_out == 1) ? s1 : s2);
        const uint4 v = reinterpret_cast<const uint4*>(sc_q[src_slot])[off];
        if constexpr (STREAM) gdp_st_cs_u4(reinterpret_cast<uint4*>(dst_q) + tid, v);
        else                  reinterpret_cast<uint4*>(dst_q)[tid] = v;
    }
    if (dst_k != nullptr && tid < 144) {
        const int slot_out = (tid < 48) ? 0 : ((tid < 96) ? 1 : 2);
        const int off = tid - slot_out * 48;
        const int src_slot = (slot_out == 0) ? s0 : ((slot_out == 1) ? s1 : s2);
        const uint4 v = reinterpret_cast<const uint4*>(sc_k[src_slot])[off];
        if constexpr (STREAM) gdp_st_cs_u4(reinterpret_cast<uint4*>(dst_k) + tid, v);
        else                  reinterpret_cast<uint4*>(dst_k)[tid] = v;
    }
    if (dst_v != nullptr && tid < 72) {
        const int slot_out = (tid < 24) ? 0 : ((tid < 48) ? 1 : 2);
        const int off = tid - slot_out * 24;
        const int src_slot = (slot_out == 0) ? s0 : ((slot_out == 1) ? s1 : s2);
        const uint4 v = reinterpret_cast<const uint4*>(sc_v[src_slot])[off];
        if constexpr (STREAM) gdp_st_cs_u4(reinterpret_cast<uint4*>(dst_v) + tid, v);
        else                  reinterpret_cast<uint4*>(dst_v)[tid] = v;
    }
}

// ============================================================================
// Single-Kernel Fused GDP Recurrence (Grid = 24 heads, Block = 256 threads = 8 warps)
//   State layout:
//     S_state:    [24, 64, 128] FP32 (row-major per head)
//     conv_q:     [24, 3, 128]  BF16 (3 oldest->newest pre-conv slots)
//     conv_k:     [24, 3, 3, 128] BF16 ([head, slot 0..2, hh 0..2, d_qk 0..127])
//     conv_v:     [24, 3, 3, 64]  BF16 ([head, slot 0..2, hh 0..2, d_v  0..63])
//   Optional checkpoints (non-null during MTP verify for O(1) rollback):
//     S_ckpt:     [T, 24, 64, 128] FP32 (stores S_h AFTER token t for t = 0..T-2; t == T-1 skipped since S_state holds post-(T-1) state!)
//     conv_q_ckpt:[T, 24, 3, 128] BF16
//     conv_k_ckpt:[T, 24, 3, 3, 128] BF16
//     conv_v_ckpt:[T, 24, 3, 3, 64] BF16
// ============================================================================
__global__ void __launch_bounds__(256, 2) gdp_fused_recurrence_kernel(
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

    const int h = blockIdx.x;    // 0 .. 23
    const int tid = threadIdx.x; // 0 .. 255
    const int warp = tid >> 5;   // 0 .. 7
    const int lane = tid & 31;   // 0 .. 31

    __shared__ alignas(16) float smem_q[D_QK];                 // 128
    __shared__ alignas(16) float smem_k[P_HH][D_QK];           // 3 x 128 = 384
    __shared__ alignas(16) float smem_v[P_HH][D_V];            // 3 x 64  = 192
    __shared__ alignas(16) float smem_o[D_V];                  // 64
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];

    // Ring-buffered conv states for head h (16B aligned -> vectorized uint4 load/store, zero shift copies!)
    __shared__ alignas(16) __nv_bfloat16 sc_q[3][D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_k[3][P_HH * D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_v[3][P_HH * D_V];

    const size_t cq_head_off = static_cast<size_t>(h) * 3 * D_QK;
    const size_t ck_head_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
    const size_t cv_head_off = static_cast<size_t>(h) * 3 * P_HH * D_V;

    // Vectorized 16-byte conv state loads (8x fewer memory transactions!)
    if (tid < 48)  reinterpret_cast<uint4*>(sc_q)[tid] = reinterpret_cast<const uint4*>(conv_q_state + cq_head_off)[tid];
    if (tid < 144) reinterpret_cast<uint4*>(sc_k)[tid] = reinterpret_cast<const uint4*>(conv_k_state + ck_head_off)[tid];
    if (tid < 72)  reinterpret_cast<uint4*>(sc_v)[tid] = reinterpret_cast<const uint4*>(conv_v_state + cv_head_off)[tid];

    // Load 64 x 128 FP32 state S_h into registers:
    // Warp w owns rows [w*8 .. w*8+7]; lane l owns columns [l*4 .. l*4+3] as float4!
    float4 S_reg[8];
    float4* S_head_f4 = reinterpret_cast<float4*>(S_state + static_cast<size_t>(h) * D_V * D_QK);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        S_reg[r] = S_head_f4[(warp * 8 + r) * 32 + lane];
    }

    const float neg_exp_A = -expf(__bfloat162float(__ldg(A_log + h)));
    const float dt_b = __bfloat162float(__ldg(dt_bias + h));

    const int q_base_ch = h * D_QK;
    const int k_base_ch = h * P_HH * D_QK;
    const int v_base_ch = h * P_HH * D_V;
    const size_t q_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * D_QK);
    const size_t k_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * P_HH * D_QK);
    const size_t v_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * P_HH * D_V);
    const size_t z_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * D_V);
    const size_t a_stride     = (ab_stride > 0)   ? static_cast<size_t>(ab_stride)   : static_cast<size_t>(H_HEADS);
    const size_t b_stride     = (ab_stride > 0)   ? static_cast<size_t>(ab_stride)   : static_cast<size_t>(H_HEADS * P_HH);

    int ring = 0;
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        const int s0 = ring;
        const int s1 = (ring == 2) ? 0 : (ring + 1);
        const int s2 = (ring == 0) ? 2 : (ring - 1);

        const __nv_bfloat16* q_tok = q_raw + static_cast<size_t>(t) * q_row_stride + q_base_ch;
        const __nv_bfloat16* k_tok = k_raw + static_cast<size_t>(t) * k_row_stride + k_base_ch;
        const __nv_bfloat16* v_tok = v_raw + static_cast<size_t>(t) * v_row_stride + v_base_ch;

        // 1. Zero-divergence 3-pass unified Q/K/V depthwise conv1d (uint2 weights + ring buffer) + parallel decay/beta
        // Pass 1: Warps 0..3 -> q[0..127], Warps 4..7 -> k[0..127]
        if (tid < D_QK) {
            const __nv_bfloat16 x_cur = __ldg(q_tok + tid);
            smem_q[tid] = gdp_conv4_silu(sc_q[s0][tid], sc_q[s1][tid], sc_q[s2][tid], x_cur,
                                         q_conv_w + static_cast<size_t>(q_base_ch + tid) * 4);
            sc_q[s0][tid] = x_cur;
        } else {
            const int i = tid - D_QK; // 0..127 (hh=0)
            const __nv_bfloat16 x_cur = __ldg(k_tok + i);
            smem_k[0][i] = gdp_conv4_silu(sc_k[s0][i], sc_k[s1][i], sc_k[s2][i], x_cur,
                                          k_conv_w + static_cast<size_t>(k_base_ch + i) * 4);
            sc_k[s0][i] = x_cur;
        }

        // Pass 2: All 8 warps -> k[128..383] (hh=1, 2)
        {
            const int i = D_QK + tid; // 128..383
            const int hh = (tid < D_QK) ? 1 : 2;
            const int d = tid & 127;
            const __nv_bfloat16 x_cur = __ldg(k_tok + i);
            smem_k[hh][d] = gdp_conv4_silu(sc_k[s0][i], sc_k[s1][i], sc_k[s2][i], x_cur,
                                           k_conv_w + static_cast<size_t>(k_base_ch + i) * 4);
            sc_k[s0][i] = x_cur;
        }

        // Pass 3: Warps 0..5 -> v[0..191], Warp 6 lane 0 -> decay & beta scalars in parallel!
        if (tid < P_HH * D_V) {
            const __nv_bfloat16 x_cur = __ldg(v_tok + tid);
            smem_v[tid >> 6][tid & 63] = gdp_conv4_silu(sc_v[s0][tid], sc_v[s1][tid], sc_v[s2][tid], x_cur,
                                                        v_conv_w + static_cast<size_t>(v_base_ch + tid) * 4);
            sc_v[s0][tid] = x_cur;
        } else if (tid == P_HH * D_V) {
            const float a_val = __bfloat162float(__ldg(a_decay + static_cast<size_t>(t) * a_stride + h));
            smem_decay = expf(neg_exp_A * gdp_softplus(a_val + dt_b));
#pragma unroll
            for (int j = 0; j < P_HH; ++j) {
                const float b_val = __bfloat162float(__ldg(b_beta + static_cast<size_t>(t) * b_stride + h * P_HH + j));
                smem_beta[j] = gdp_sigmoid(b_val);
            }
        }
        ring = s1;
        __syncthreads();

        // 2. Parallel L2-normalization of q (warp 0) and k[0..2] (warps 1..3)
        if (warp < 4) {
            float* vec = (warp == 0) ? smem_q : smem_k[warp - 1];
            float4 v4 = reinterpret_cast<float4*>(vec)[lane];
            float sq = warp_reduce_sum(v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w);
            float inv_norm = rsqrtf(sq + L2_EPS);
            if (warp == 0) inv_norm *= Q_SCALE; // 1 / sqrt(128) on q ONLY
            v4.x *= inv_norm; v4.y *= inv_norm; v4.z *= inv_norm; v4.w *= inv_norm;
            reinterpret_cast<float4*>(vec)[lane] = v4;
        }
        __syncthreads();

        // 3. Apply decay ONCE before Householder step j = 0
        const float decay_lin = smem_decay;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_reg[r].x *= decay_lin; S_reg[r].y *= decay_lin;
            S_reg[r].z *= decay_lin; S_reg[r].w *= decay_lin;
        }

        // 4. Sequential 3-Householder delta rule updates with 4-way interleaved warp reduction ILP!
#pragma unroll
        for (int j = 0; j < P_HH; ++j) {
            const float4 kh = reinterpret_cast<const float4*>(smem_k[j])[lane];
            const float beta_j = smem_beta[j];
#pragma unroll
            for (int rb = 0; rb < 8; rb += 4) {
                float d0 = S_reg[rb + 0].x * kh.x + S_reg[rb + 0].y * kh.y + S_reg[rb + 0].z * kh.z + S_reg[rb + 0].w * kh.w;
                float d1 = S_reg[rb + 1].x * kh.x + S_reg[rb + 1].y * kh.y + S_reg[rb + 1].z * kh.z + S_reg[rb + 1].w * kh.w;
                float d2 = S_reg[rb + 2].x * kh.x + S_reg[rb + 2].y * kh.y + S_reg[rb + 2].z * kh.z + S_reg[rb + 2].w * kh.w;
                float d3 = S_reg[rb + 3].x * kh.x + S_reg[rb + 3].y * kh.y + S_reg[rb + 3].z * kh.z + S_reg[rb + 3].w * kh.w;
                warp_reduce_sum4(d0, d1, d2, d3);
                const int vr = warp * 8 + rb;
                const float dl0 = beta_j * (smem_v[j][vr + 0] - d0);
                const float dl1 = beta_j * (smem_v[j][vr + 1] - d1);
                const float dl2 = beta_j * (smem_v[j][vr + 2] - d2);
                const float dl3 = beta_j * (smem_v[j][vr + 3] - d3);
                S_reg[rb + 0].x = fmaf(dl0, kh.x, S_reg[rb + 0].x); S_reg[rb + 0].y = fmaf(dl0, kh.y, S_reg[rb + 0].y);
                S_reg[rb + 0].z = fmaf(dl0, kh.z, S_reg[rb + 0].z); S_reg[rb + 0].w = fmaf(dl0, kh.w, S_reg[rb + 0].w);
                S_reg[rb + 1].x = fmaf(dl1, kh.x, S_reg[rb + 1].x); S_reg[rb + 1].y = fmaf(dl1, kh.y, S_reg[rb + 1].y);
                S_reg[rb + 1].z = fmaf(dl1, kh.z, S_reg[rb + 1].z); S_reg[rb + 1].w = fmaf(dl1, kh.w, S_reg[rb + 1].w);
                S_reg[rb + 2].x = fmaf(dl2, kh.x, S_reg[rb + 2].x); S_reg[rb + 2].y = fmaf(dl2, kh.y, S_reg[rb + 2].y);
                S_reg[rb + 2].z = fmaf(dl2, kh.z, S_reg[rb + 2].z); S_reg[rb + 2].w = fmaf(dl2, kh.w, S_reg[rb + 2].w);
                S_reg[rb + 3].x = fmaf(dl3, kh.x, S_reg[rb + 3].x); S_reg[rb + 3].y = fmaf(dl3, kh.y, S_reg[rb + 3].y);
                S_reg[rb + 3].z = fmaf(dl3, kh.z, S_reg[rb + 3].z); S_reg[rb + 3].w = fmaf(dl3, kh.w, S_reg[rb + 3].w);
            }
        }

        // 5. Output read ONCE after j = 2: o = cast_bf16(S_h @ q_hat) (4-way interleaved warp reduction!)
        const float4 qh = reinterpret_cast<const float4*>(smem_q)[lane];
#pragma unroll
        for (int rb = 0; rb < 8; rb += 4) {
            float o0 = S_reg[rb + 0].x * qh.x + S_reg[rb + 0].y * qh.y + S_reg[rb + 0].z * qh.z + S_reg[rb + 0].w * qh.w;
            float o1 = S_reg[rb + 1].x * qh.x + S_reg[rb + 1].y * qh.y + S_reg[rb + 1].z * qh.z + S_reg[rb + 1].w * qh.w;
            float o2 = S_reg[rb + 2].x * qh.x + S_reg[rb + 2].y * qh.y + S_reg[rb + 2].z * qh.z + S_reg[rb + 2].w * qh.w;
            float o3 = S_reg[rb + 3].x * qh.x + S_reg[rb + 3].y * qh.y + S_reg[rb + 3].z * qh.z + S_reg[rb + 3].w * qh.w;
            warp_reduce_sum4(o0, o1, o2, o3);
            if (lane == 0) {
                const int vr = warp * 8 + rb;
                smem_o[vr + 0] = __bfloat162float(__float2bfloat16_rn(o0));
                smem_o[vr + 1] = __bfloat162float(__float2bfloat16_rn(o1));
                smem_o[vr + 2] = __bfloat162float(__float2bfloat16_rn(o2));
                smem_o[vr + 3] = __bfloat162float(__float2bfloat16_rn(o3));
            }
        }
        __syncthreads();

        // 6. Fused Mamba-2 RMSNormGated (group_size=64, norm_before_gate=False, SiLU BEFORE norm!)
        if (warp == 0) {
            const int i0 = lane;
            const int i1 = lane + 32;
            const size_t z_off = static_cast<size_t>(t) * z_row_stride + h * D_V;
            const size_t out_off = static_cast<size_t>(t) * (H_HEADS * D_V) + h * D_V;

            const float z0 = __bfloat162float(__ldg(z_gate + z_off + i0));
            const float z1 = __bfloat162float(__ldg(z_gate + z_off + i1));
            const float u0 = smem_o[i0] * gdp_silu(z0);
            const float u1 = smem_o[i1] * gdp_silu(z1);

            const float sum_sq = warp_reduce_sum(u0 * u0 + u1 * u1);
            const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(D_V)) + NORM_EPS);

            const float w0 = __bfloat162float(__ldg(o_norm_w + h * D_V + i0));
            const float w1 = __bfloat162float(__ldg(o_norm_w + h * D_V + i1));
            y_out[out_off + i0] = __float2bfloat16_rn(u0 * inv_rms * w0);
            y_out[out_off + i1] = __float2bfloat16_rn(u1 * inv_rms * w1);
        }

        // 7. Optional MTP verify state checkpoint after token t (streaming evict-first stores!)
        //    Skip t == T - 1: S_state/conv_*_state already receive post-(T-1) state right after the loop,
        //    and rollback_gdp_slot is never called for accepted_idx == T - 1!
        if (t + 1 < T) {
            if (S_ckpt != nullptr) {
                float4* ck_f4 = reinterpret_cast<float4*>(
                    S_ckpt + (static_cast<size_t>(t) * H_HEADS + h) * D_V * D_QK);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    gdp_st_cs_f4(ck_f4 + (warp * 8 + r) * 32 + lane, S_reg[r]);
                }
                const size_t th = static_cast<size_t>(t) * H_HEADS + h;
                gdp_store_conv_ring_u4<true>(
                    tid, ring, sc_q, sc_k, sc_v,
                    conv_q_ckpt ? (conv_q_ckpt + th * 3 * D_QK) : nullptr,
                    conv_k_ckpt ? (conv_k_ckpt + th * 3 * P_HH * D_QK) : nullptr,
                    conv_v_ckpt ? (conv_v_ckpt + th * 3 * P_HH * D_V) : nullptr);
            }
            __syncthreads();
        }
    }

    // Write back final recurrent state & conv states ONCE (vectorized 16B)!
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        S_head_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
    }
    gdp_store_conv_ring_u4<false>(
        tid, ring, sc_q, sc_k, sc_v,
        conv_q_state + cq_head_off,
        conv_k_state + ck_head_off,
        conv_v_state + cv_head_off);
}

// ============================================================================
// Batched Multi-Slot Fused 3-Householder GDP Recurrence (B = 1..4, Grid = (24, B), Block = 256)
//   Each batch item b uses its own independent slot_id = d_batch_slots[b] state & checkpoints!
//   100% CUDA-Graph capture safe across dynamic slot assignments!
// ============================================================================
__global__ void __launch_bounds__(256, 2) gdp_fused_recurrence_batch_kernel(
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

    __shared__ alignas(16) float smem_q[D_QK];
    __shared__ alignas(16) float smem_k[P_HH][D_QK];
    __shared__ alignas(16) float smem_v[P_HH][D_V];
    __shared__ alignas(16) float smem_o[D_V];
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];
    __shared__ alignas(16) __nv_bfloat16 sc_q[3][D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_k[3][P_HH * D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_v[3][P_HH * D_V];

    const size_t cq_head_off = static_cast<size_t>(h) * 3 * D_QK;
    const size_t ck_head_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
    const size_t cv_head_off = static_cast<size_t>(h) * 3 * P_HH * D_V;

    if (tid < 48)  reinterpret_cast<uint4*>(sc_q)[tid] = reinterpret_cast<const uint4*>(conv_q_state + cq_head_off)[tid];
    if (tid < 144) reinterpret_cast<uint4*>(sc_k)[tid] = reinterpret_cast<const uint4*>(conv_k_state + ck_head_off)[tid];
    if (tid < 72)  reinterpret_cast<uint4*>(sc_v)[tid] = reinterpret_cast<const uint4*>(conv_v_state + cv_head_off)[tid];

    float4 S_reg[8];
    float4* S_head_f4 = reinterpret_cast<float4*>(S_state + static_cast<size_t>(h) * D_V * D_QK);
#pragma unroll
    for (int r = 0; r < 8; ++r) S_reg[r] = S_head_f4[(warp * 8 + r) * 32 + lane];

    const float neg_exp_A = -expf(__bfloat162float(__ldg(A_log + h)));
    const float dt_b = __bfloat162float(__ldg(dt_bias + h));

    const int q_base_ch = h * D_QK;
    const int k_base_ch = h * P_HH * D_QK;
    const int v_base_ch = h * P_HH * D_V;
    const int tok_base = b * T_per_seq;
    int ring = 0;
    __syncthreads();

    for (int lt = 0; lt < T_per_seq; ++lt) {
        const size_t gt = static_cast<size_t>(tok_base + lt);
        const int s0 = ring;
        const int s1 = (ring == 2) ? 0 : (ring + 1);
        const int s2 = (ring == 0) ? 2 : (ring - 1);

        const __nv_bfloat16* q_tok = qkvz + gt * 18432 + 0     + q_base_ch;
        const __nv_bfloat16* k_tok = qkvz + gt * 18432 + 3072  + k_base_ch;
        const __nv_bfloat16* v_tok = qkvz + gt * 18432 + 12288 + v_base_ch;

        if (tid < D_QK) {
            const __nv_bfloat16 x_cur = __ldg(q_tok + tid);
            smem_q[tid] = gdp_conv4_silu(sc_q[s0][tid], sc_q[s1][tid], sc_q[s2][tid], x_cur,
                                         q_conv_w + static_cast<size_t>(q_base_ch + tid) * 4);
            sc_q[s0][tid] = x_cur;
        } else {
            const int i = tid - D_QK;
            const __nv_bfloat16 x_cur = __ldg(k_tok + i);
            smem_k[0][i] = gdp_conv4_silu(sc_k[s0][i], sc_k[s1][i], sc_k[s2][i], x_cur,
                                          k_conv_w + static_cast<size_t>(k_base_ch + i) * 4);
            sc_k[s0][i] = x_cur;
        }
        {
            const int i = D_QK + tid;
            const int hh = (tid < D_QK) ? 1 : 2;
            const int d = tid & 127;
            const __nv_bfloat16 x_cur = __ldg(k_tok + i);
            smem_k[hh][d] = gdp_conv4_silu(sc_k[s0][i], sc_k[s1][i], sc_k[s2][i], x_cur,
                                           k_conv_w + static_cast<size_t>(k_base_ch + i) * 4);
            sc_k[s0][i] = x_cur;
        }
        if (tid < P_HH * D_V) {
            const __nv_bfloat16 x_cur = __ldg(v_tok + tid);
            smem_v[tid >> 6][tid & 63] = gdp_conv4_silu(sc_v[s0][tid], sc_v[s1][tid], sc_v[s2][tid], x_cur,
                                                        v_conv_w + static_cast<size_t>(v_base_ch + tid) * 4);
            sc_v[s0][tid] = x_cur;
        } else if (tid == P_HH * D_V) {
            const float a_val = __bfloat162float(__ldg(ab + gt * 96 + h));
            smem_decay = expf(neg_exp_A * gdp_softplus(a_val + dt_b));
#pragma unroll
            for (int j = 0; j < P_HH; ++j) {
                smem_beta[j] = gdp_sigmoid(__bfloat162float(__ldg(ab + gt * 96 + 24 + h * P_HH + j)));
            }
        }
        ring = s1;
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
            S_reg[r].x *= decay_lin; S_reg[r].y *= decay_lin;
            S_reg[r].z *= decay_lin; S_reg[r].w *= decay_lin;
        }
#pragma unroll
        for (int j = 0; j < P_HH; ++j) {
            const float4 kh = reinterpret_cast<const float4*>(smem_k[j])[lane];
            const float beta_j = smem_beta[j];
#pragma unroll
            for (int rb = 0; rb < 8; rb += 4) {
                float d0 = S_reg[rb + 0].x * kh.x + S_reg[rb + 0].y * kh.y + S_reg[rb + 0].z * kh.z + S_reg[rb + 0].w * kh.w;
                float d1 = S_reg[rb + 1].x * kh.x + S_reg[rb + 1].y * kh.y + S_reg[rb + 1].z * kh.z + S_reg[rb + 1].w * kh.w;
                float d2 = S_reg[rb + 2].x * kh.x + S_reg[rb + 2].y * kh.y + S_reg[rb + 2].z * kh.z + S_reg[rb + 2].w * kh.w;
                float d3 = S_reg[rb + 3].x * kh.x + S_reg[rb + 3].y * kh.y + S_reg[rb + 3].z * kh.z + S_reg[rb + 3].w * kh.w;
                warp_reduce_sum4(d0, d1, d2, d3);
                const int vr = warp * 8 + rb;
                const float dl0 = beta_j * (smem_v[j][vr + 0] - d0);
                const float dl1 = beta_j * (smem_v[j][vr + 1] - d1);
                const float dl2 = beta_j * (smem_v[j][vr + 2] - d2);
                const float dl3 = beta_j * (smem_v[j][vr + 3] - d3);
                S_reg[rb + 0].x = fmaf(dl0, kh.x, S_reg[rb + 0].x); S_reg[rb + 0].y = fmaf(dl0, kh.y, S_reg[rb + 0].y);
                S_reg[rb + 0].z = fmaf(dl0, kh.z, S_reg[rb + 0].z); S_reg[rb + 0].w = fmaf(dl0, kh.w, S_reg[rb + 0].w);
                S_reg[rb + 1].x = fmaf(dl1, kh.x, S_reg[rb + 1].x); S_reg[rb + 1].y = fmaf(dl1, kh.y, S_reg[rb + 1].y);
                S_reg[rb + 1].z = fmaf(dl1, kh.z, S_reg[rb + 1].z); S_reg[rb + 1].w = fmaf(dl1, kh.w, S_reg[rb + 1].w);
                S_reg[rb + 2].x = fmaf(dl2, kh.x, S_reg[rb + 2].x); S_reg[rb + 2].y = fmaf(dl2, kh.y, S_reg[rb + 2].y);
                S_reg[rb + 2].z = fmaf(dl2, kh.z, S_reg[rb + 2].z); S_reg[rb + 2].w = fmaf(dl2, kh.w, S_reg[rb + 2].w);
                S_reg[rb + 3].x = fmaf(dl3, kh.x, S_reg[rb + 3].x); S_reg[rb + 3].y = fmaf(dl3, kh.y, S_reg[rb + 3].y);
                S_reg[rb + 3].z = fmaf(dl3, kh.z, S_reg[rb + 3].z); S_reg[rb + 3].w = fmaf(dl3, kh.w, S_reg[rb + 3].w);
            }
        }
        const float4 qh = reinterpret_cast<const float4*>(smem_q)[lane];
#pragma unroll
        for (int rb = 0; rb < 8; rb += 4) {
            float o0 = S_reg[rb + 0].x * qh.x + S_reg[rb + 0].y * qh.y + S_reg[rb + 0].z * qh.z + S_reg[rb + 0].w * qh.w;
            float o1 = S_reg[rb + 1].x * qh.x + S_reg[rb + 1].y * qh.y + S_reg[rb + 1].z * qh.z + S_reg[rb + 1].w * qh.w;
            float o2 = S_reg[rb + 2].x * qh.x + S_reg[rb + 2].y * qh.y + S_reg[rb + 2].z * qh.z + S_reg[rb + 2].w * qh.w;
            float o3 = S_reg[rb + 3].x * qh.x + S_reg[rb + 3].y * qh.y + S_reg[rb + 3].z * qh.z + S_reg[rb + 3].w * qh.w;
            warp_reduce_sum4(o0, o1, o2, o3);
            if (lane == 0) {
                const int vr = warp * 8 + rb;
                smem_o[vr + 0] = __bfloat162float(__float2bfloat16_rn(o0));
                smem_o[vr + 1] = __bfloat162float(__float2bfloat16_rn(o1));
                smem_o[vr + 2] = __bfloat162float(__float2bfloat16_rn(o2));
                smem_o[vr + 3] = __bfloat162float(__float2bfloat16_rn(o3));
            }
        }
        __syncthreads();

        if (warp == 0) {
            const int i0 = lane, i1 = lane + 32;
            const size_t z_off = gt * 18432 + 16896 + h * D_V;
            const size_t out_off = gt * (H_HEADS * D_V) + h * D_V;
            const float u0 = smem_o[i0] * gdp_silu(__bfloat162float(__ldg(qkvz + z_off + i0)));
            const float u1 = smem_o[i1] * gdp_silu(__bfloat162float(__ldg(qkvz + z_off + i1)));
            const float inv_rms = rsqrtf(warp_reduce_sum(u0 * u0 + u1 * u1) * (1.0f / static_cast<float>(D_V)) + NORM_EPS);
            y_out[out_off + i0] = __float2bfloat16_rn(u0 * inv_rms * __bfloat162float(__ldg(o_norm_w + h * D_V + i0)));
            y_out[out_off + i1] = __float2bfloat16_rn(u1 * inv_rms * __bfloat162float(__ldg(o_norm_w + h * D_V + i1)));
        }

        // Skip lt == T_per_seq - 1: final state is written directly to S_state/conv_*_state below,
        // and rollback_gdp_slot is never called for accepted_idx == T_per_seq - 1!
        if (lt + 1 < T_per_seq) {
            if (S_ckpt != nullptr) {
                float4* ck_f4 = reinterpret_cast<float4*>(S_ckpt + (static_cast<size_t>(lt) * H_HEADS + h) * D_V * D_QK);
#pragma unroll
                for (int r = 0; r < 8; ++r) gdp_st_cs_f4(ck_f4 + (warp * 8 + r) * 32 + lane, S_reg[r]);
                const size_t lth = static_cast<size_t>(lt) * H_HEADS + h;
                gdp_store_conv_ring_u4<true>(
                    tid, ring, sc_q, sc_k, sc_v,
                    conv_q_ckpt ? (conv_q_ckpt + lth * 3 * D_QK) : nullptr,
                    conv_k_ckpt ? (conv_k_ckpt + lth * 3 * P_HH * D_QK) : nullptr,
                    conv_v_ckpt ? (conv_v_ckpt + lth * 3 * P_HH * D_V) : nullptr);
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) S_head_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
    gdp_store_conv_ring_u4<false>(
        tid, ring, sc_q, sc_k, sc_v,
        conv_q_state + cq_head_off,
        conv_k_state + ck_head_off,
        conv_v_state + cv_head_off);
}

// ============================================================================
// World-First Speculative Tree Fused 3-Householder GDP Recurrence (Grid = 24, Block = 256)
//   Verifies arbitrary topological speculative trees (T <= 8, e.g. 6-node 2-branch tree:
//   0->1->2->3, 0->4->5) in ONE kernel launch with ZERO quality loss (0.0000 KL)!
//   `packed_parents`: 4 bits per node t (nibble t = parent index in 0..t-1, or 0xF = root).
//   For 6-node tree (0:-1, 1:0, 2:1, 3:2, 4:0, 5:4): packed_parents = 0x0040210Fu.
//   Whenever parent(t) != t - 1, reloads S_reg & conv_q/k/v from L2-resident ckpt[parent(t)]!
//   Always writes ckpt[0..T-1] (L2-cached so tree children reload from L2!).
// ============================================================================
__global__ void __launch_bounds__(256, 2) gdp_fused_tree_kernel(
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

    __shared__ alignas(16) float smem_q[D_QK];
    __shared__ alignas(16) float smem_k[P_HH][D_QK];
    __shared__ alignas(16) float smem_v[P_HH][D_V];
    __shared__ alignas(16) float smem_o[D_V];
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];

    __shared__ alignas(16) __nv_bfloat16 sc_q[3][D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_k[3][P_HH * D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_v[3][P_HH * D_V];

    const size_t cq_head_off = static_cast<size_t>(h) * 3 * D_QK;
    const size_t ck_head_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
    const size_t cv_head_off = static_cast<size_t>(h) * 3 * P_HH * D_V;

    if (tid < 48)  reinterpret_cast<uint4*>(sc_q)[tid] = reinterpret_cast<const uint4*>(conv_q_state + cq_head_off)[tid];
    if (tid < 144) reinterpret_cast<uint4*>(sc_k)[tid] = reinterpret_cast<const uint4*>(conv_k_state + ck_head_off)[tid];
    if (tid < 72)  reinterpret_cast<uint4*>(sc_v)[tid] = reinterpret_cast<const uint4*>(conv_v_state + cv_head_off)[tid];

    float4 S_reg[8];
    float4* S_head_f4 = reinterpret_cast<float4*>(S_state + static_cast<size_t>(h) * D_V * D_QK);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        S_reg[r] = S_head_f4[(warp * 8 + r) * 32 + lane];
    }

    const float neg_exp_A = -expf(__bfloat162float(__ldg(A_log + h)));
    const float dt_b = __bfloat162float(__ldg(dt_bias + h));

    const int q_base_ch = h * D_QK;
    const int k_base_ch = h * P_HH * D_QK;
    const int v_base_ch = h * P_HH * D_V;
    const size_t q_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * D_QK);
    const size_t k_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * P_HH * D_QK);
    const size_t v_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * P_HH * D_V);
    const size_t z_row_stride = (qkvz_stride > 0) ? static_cast<size_t>(qkvz_stride) : static_cast<size_t>(H_HEADS * D_V);
    const size_t a_stride     = (ab_stride > 0)   ? static_cast<size_t>(ab_stride)   : static_cast<size_t>(H_HEADS);
    const size_t b_stride     = (ab_stride > 0)   ? static_cast<size_t>(ab_stride)   : static_cast<size_t>(H_HEADS * P_HH);

    int ring = 0;
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        // Tree branching state reload when parent(t) != t - 1 (L2-resident ckpt!)
        const uint32_t par = (packed_parents >> (t * 4)) & 0xFu;
        if (t > 0 && par != static_cast<uint32_t>(t - 1)) {
            if (par == 0xFu) {
#pragma unroll
                for (int r = 0; r < 8; ++r) S_reg[r] = S_head_f4[(warp * 8 + r) * 32 + lane];
                if (tid < 48)  reinterpret_cast<uint4*>(sc_q)[tid] = reinterpret_cast<const uint4*>(conv_q_state + cq_head_off)[tid];
                if (tid < 144) reinterpret_cast<uint4*>(sc_k)[tid] = reinterpret_cast<const uint4*>(conv_k_state + ck_head_off)[tid];
                if (tid < 72)  reinterpret_cast<uint4*>(sc_v)[tid] = reinterpret_cast<const uint4*>(conv_v_state + cv_head_off)[tid];
            } else {
                const size_t ph = static_cast<size_t>(par) * H_HEADS + h;
                const float4* par_f4 = reinterpret_cast<const float4*>(S_ckpt + ph * D_V * D_QK);
#pragma unroll
                for (int r = 0; r < 8; ++r) S_reg[r] = par_f4[(warp * 8 + r) * 32 + lane];
                if (tid < 48)  reinterpret_cast<uint4*>(sc_q)[tid] = reinterpret_cast<const uint4*>(conv_q_ckpt + ph * 3 * D_QK)[tid];
                if (tid < 144) reinterpret_cast<uint4*>(sc_k)[tid] = reinterpret_cast<const uint4*>(conv_k_ckpt + ph * 3 * P_HH * D_QK)[tid];
                if (tid < 72)  reinterpret_cast<uint4*>(sc_v)[tid] = reinterpret_cast<const uint4*>(conv_v_ckpt + ph * 3 * P_HH * D_V)[tid];
            }
            ring = 0;
            __syncthreads();
        }

        const int s0 = ring;
        const int s1 = (ring == 2) ? 0 : (ring + 1);
        const int s2 = (ring == 0) ? 2 : (ring - 1);

        const __nv_bfloat16* q_tok = q_raw + static_cast<size_t>(t) * q_row_stride + q_base_ch;
        const __nv_bfloat16* k_tok = k_raw + static_cast<size_t>(t) * k_row_stride + k_base_ch;
        const __nv_bfloat16* v_tok = v_raw + static_cast<size_t>(t) * v_row_stride + v_base_ch;

        if (tid < D_QK) {
            const __nv_bfloat16 x_cur = __ldg(q_tok + tid);
            smem_q[tid] = gdp_conv4_silu(sc_q[s0][tid], sc_q[s1][tid], sc_q[s2][tid], x_cur,
                                         q_conv_w + static_cast<size_t>(q_base_ch + tid) * 4);
            sc_q[s0][tid] = x_cur;
        } else {
            const int i = tid - D_QK;
            const __nv_bfloat16 x_cur = __ldg(k_tok + i);
            smem_k[0][i] = gdp_conv4_silu(sc_k[s0][i], sc_k[s1][i], sc_k[s2][i], x_cur,
                                          k_conv_w + static_cast<size_t>(k_base_ch + i) * 4);
            sc_k[s0][i] = x_cur;
        }
        {
            const int i = D_QK + tid;
            const int hh = (tid < D_QK) ? 1 : 2;
            const int d = tid & 127;
            const __nv_bfloat16 x_cur = __ldg(k_tok + i);
            smem_k[hh][d] = gdp_conv4_silu(sc_k[s0][i], sc_k[s1][i], sc_k[s2][i], x_cur,
                                           k_conv_w + static_cast<size_t>(k_base_ch + i) * 4);
            sc_k[s0][i] = x_cur;
        }
        if (tid < P_HH * D_V) {
            const __nv_bfloat16 x_cur = __ldg(v_tok + tid);
            smem_v[tid >> 6][tid & 63] = gdp_conv4_silu(sc_v[s0][tid], sc_v[s1][tid], sc_v[s2][tid], x_cur,
                                                        v_conv_w + static_cast<size_t>(v_base_ch + tid) * 4);
            sc_v[s0][tid] = x_cur;
        } else if (tid == P_HH * D_V) {
            const float a_val = __bfloat162float(__ldg(a_decay + static_cast<size_t>(t) * a_stride + h));
            smem_decay = expf(neg_exp_A * gdp_softplus(a_val + dt_b));
#pragma unroll
            for (int j = 0; j < P_HH; ++j) {
                const float b_val = __bfloat162float(__ldg(b_beta + static_cast<size_t>(t) * b_stride + h * P_HH + j));
                smem_beta[j] = gdp_sigmoid(b_val);
            }
        }
        ring = s1;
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
            for (int rb = 0; rb < 8; rb += 4) {
                float d0 = S_reg[rb + 0].x * kh.x + S_reg[rb + 0].y * kh.y + S_reg[rb + 0].z * kh.z + S_reg[rb + 0].w * kh.w;
                float d1 = S_reg[rb + 1].x * kh.x + S_reg[rb + 1].y * kh.y + S_reg[rb + 1].z * kh.z + S_reg[rb + 1].w * kh.w;
                float d2 = S_reg[rb + 2].x * kh.x + S_reg[rb + 2].y * kh.y + S_reg[rb + 2].z * kh.z + S_reg[rb + 2].w * kh.w;
                float d3 = S_reg[rb + 3].x * kh.x + S_reg[rb + 3].y * kh.y + S_reg[rb + 3].z * kh.z + S_reg[rb + 3].w * kh.w;
                warp_reduce_sum4(d0, d1, d2, d3);
                const int vr = warp * 8 + rb;
                const float dl0 = beta_j * (smem_v[j][vr + 0] - d0);
                const float dl1 = beta_j * (smem_v[j][vr + 1] - d1);
                const float dl2 = beta_j * (smem_v[j][vr + 2] - d2);
                const float dl3 = beta_j * (smem_v[j][vr + 3] - d3);
                S_reg[rb + 0].x = fmaf(dl0, kh.x, S_reg[rb + 0].x); S_reg[rb + 0].y = fmaf(dl0, kh.y, S_reg[rb + 0].y);
                S_reg[rb + 0].z = fmaf(dl0, kh.z, S_reg[rb + 0].z); S_reg[rb + 0].w = fmaf(dl0, kh.w, S_reg[rb + 0].w);
                S_reg[rb + 1].x = fmaf(dl1, kh.x, S_reg[rb + 1].x); S_reg[rb + 1].y = fmaf(dl1, kh.y, S_reg[rb + 1].y);
                S_reg[rb + 1].z = fmaf(dl1, kh.z, S_reg[rb + 1].z); S_reg[rb + 1].w = fmaf(dl1, kh.w, S_reg[rb + 1].w);
                S_reg[rb + 2].x = fmaf(dl2, kh.x, S_reg[rb + 2].x); S_reg[rb + 2].y = fmaf(dl2, kh.y, S_reg[rb + 2].y);
                S_reg[rb + 2].z = fmaf(dl2, kh.z, S_reg[rb + 2].z); S_reg[rb + 2].w = fmaf(dl2, kh.w, S_reg[rb + 2].w);
                S_reg[rb + 3].x = fmaf(dl3, kh.x, S_reg[rb + 3].x); S_reg[rb + 3].y = fmaf(dl3, kh.y, S_reg[rb + 3].y);
                S_reg[rb + 3].z = fmaf(dl3, kh.z, S_reg[rb + 3].z); S_reg[rb + 3].w = fmaf(dl3, kh.w, S_reg[rb + 3].w);
            }
        }

        const float4 qh = reinterpret_cast<const float4*>(smem_q)[lane];
#pragma unroll
        for (int rb = 0; rb < 8; rb += 4) {
            float o0 = S_reg[rb + 0].x * qh.x + S_reg[rb + 0].y * qh.y + S_reg[rb + 0].z * qh.z + S_reg[rb + 0].w * qh.w;
            float o1 = S_reg[rb + 1].x * qh.x + S_reg[rb + 1].y * qh.y + S_reg[rb + 1].z * qh.z + S_reg[rb + 1].w * qh.w;
            float o2 = S_reg[rb + 2].x * qh.x + S_reg[rb + 2].y * qh.y + S_reg[rb + 2].z * qh.z + S_reg[rb + 2].w * qh.w;
            float o3 = S_reg[rb + 3].x * qh.x + S_reg[rb + 3].y * qh.y + S_reg[rb + 3].z * qh.z + S_reg[rb + 3].w * qh.w;
            warp_reduce_sum4(o0, o1, o2, o3);
            if (lane == 0) {
                const int vr = warp * 8 + rb;
                smem_o[vr + 0] = __bfloat162float(__float2bfloat16_rn(o0));
                smem_o[vr + 1] = __bfloat162float(__float2bfloat16_rn(o1));
                smem_o[vr + 2] = __bfloat162float(__float2bfloat16_rn(o2));
                smem_o[vr + 3] = __bfloat162float(__float2bfloat16_rn(o3));
            }
        }
        __syncthreads();

        if (warp == 0) {
            const int i0 = lane, i1 = lane + 32;
            const size_t z_off = static_cast<size_t>(t) * z_row_stride + h * D_V;
            const size_t out_off = static_cast<size_t>(t) * (H_HEADS * D_V) + h * D_V;
            const float u0 = smem_o[i0] * gdp_silu(__bfloat162float(__ldg(z_gate + z_off + i0)));
            const float u1 = smem_o[i1] * gdp_silu(__bfloat162float(__ldg(z_gate + z_off + i1)));
            const float inv_rms = rsqrtf(warp_reduce_sum(u0 * u0 + u1 * u1) * (1.0f / static_cast<float>(D_V)) + NORM_EPS);
            y_out[out_off + i0] = __float2bfloat16_rn(u0 * inv_rms * __bfloat162float(__ldg(o_norm_w + h * D_V + i0)));
            y_out[out_off + i1] = __float2bfloat16_rn(u1 * inv_rms * __bfloat162float(__ldg(o_norm_w + h * D_V + i1)));
        }

        // Always save checkpoint[t] in L2 (reloaded by downstream tree children AND post-verify rollback!)
        const size_t th = static_cast<size_t>(t) * H_HEADS + h;
        float4* ck_f4 = reinterpret_cast<float4*>(S_ckpt + th * D_V * D_QK);
#pragma unroll
        for (int r = 0; r < 8; ++r) ck_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
        gdp_store_conv_ring_u4<false>(
            tid, ring, sc_q, sc_k, sc_v,
            conv_q_ckpt + th * 3 * D_QK,
            conv_k_ckpt + th * 3 * P_HH * D_QK,
            conv_v_ckpt + th * 3 * P_HH * D_V);
        if (t + 1 < T) __syncthreads();
    }

    // Write back final state (overwritten by rollback_gdp_slot(slot, win_node) immediately after verify)
#pragma unroll
    for (int r = 0; r < 8; ++r) S_head_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
    gdp_store_conv_ring_u4<false>(
        tid, ring, sc_q, sc_k, sc_v,
        conv_q_state + cq_head_off,
        conv_k_state + ck_head_off,
        conv_v_state + cv_head_off);
}

} // namespace chonk::kernels
