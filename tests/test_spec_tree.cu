// Standalone GB10 sm_121a Unit Test for Project Hypersonic V4 Track C:
//   1. Bit-exact 6-Node Speculative Tree GDP Recurrence (0->1->2->3, 0->4->5)
//   2. Bit-exact 6-Node Speculative Tree NoPE DSA (short kv_pos=120 & long sparse kv_pos=2500) + Alt Compaction
//   3. Zero-Atomic L2-Resident M=6,7,8,16 MoE (MXFP4 + Bent-WHT-64 Q3_NL/Q2_NL) vs Atomic Reference!
//
// Build on DGX Spark:
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc tests/test_spec_tree.cu -o build/test_spec_tree

#include "kernels_misc.cuh"
#include "kernels_gdp.cuh"
#include "kernels_dsa.cuh"
#include "kernels_mxfp4.cuh"
#include "kernels_mxfp4_w25.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CHECK_CUDA(call)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                                 \
                         cudaGetErrorString(err__), __FILE__, __LINE__);                     \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

__global__ static void f32_to_bf16_test_kernel(const float* in, __nv_bfloat16* out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}

static std::vector<__nv_bfloat16> rand_bf16(size_t n, std::mt19937& rng, float scale = 0.5f) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<__nv_bfloat16> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(dist(rng));
    return out;
}

static std::vector<float> rand_f32(size_t n, std::mt19937& rng, float scale = 0.5f) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
    return out;
}

static float max_abs_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
    }
    return m;
}

static float max_abs_f32(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

// ============================================================================
// Test 1: Bit-Exact 6-Node GDP Speculative Tree (0->1->2->3, 0->4->5)
// ============================================================================
static bool test_gdp_tree6() {
    std::mt19937 rng(42);
    constexpr int T = 6;
    constexpr int H = 24, D_QK = 128, D_V = 64, P_HH = 3;
    constexpr uint32_t kTree6Parents = 0x0040210Fu;

    auto h_qkvz = rand_bf16(T * 18432, rng, 0.4f);
    auto h_ab   = rand_bf16(T * 96, rng, 0.4f);
    auto h_qcw  = rand_bf16(H * D_QK * 4, rng, 0.25f);
    auto h_kcw  = rand_bf16(H * P_HH * D_QK * 4, rng, 0.25f);
    auto h_vcw  = rand_bf16(H * P_HH * D_V * 4, rng, 0.25f);
    auto h_Alog = rand_bf16(H, rng, 0.3f);
    auto h_dtb  = rand_bf16(H, rng, 0.3f);
    auto h_onw  = rand_bf16(H * D_V, rng, 0.5f);

    auto h_S0  = rand_f32(H * D_V * D_QK, rng, 0.2f);
    auto h_cq0 = rand_bf16(H * 3 * D_QK, rng, 0.3f);
    auto h_ck0 = rand_bf16(H * 3 * P_HH * D_QK, rng, 0.3f);
    auto h_cv0 = rand_bf16(H * 3 * P_HH * D_V, rng, 0.3f);

    auto upload = [](const auto& v) {
        using Elem = typename std::decay_t<decltype(v)>::value_type;
        Elem* d = nullptr;
        CHECK_CUDA(cudaMalloc(&d, v.size() * sizeof(Elem)));
        CHECK_CUDA(cudaMemcpy(d, v.data(), v.size() * sizeof(Elem), cudaMemcpyHostToDevice));
        return d;
    };

    auto* d_qkvz = upload(h_qkvz);
    auto* d_ab   = upload(h_ab);
    auto* d_qcw  = upload(h_qcw);
    auto* d_kcw  = upload(h_kcw);
    auto* d_vcw  = upload(h_vcw);
    auto* d_Alog = upload(h_Alog);
    auto* d_dtb  = upload(h_dtb);
    auto* d_onw  = upload(h_onw);

    // Run 1: Tree kernel on all 6 nodes at once
    auto* d_S_tree  = upload(h_S0);
    auto* d_cq_tree = upload(h_cq0);
    auto* d_ck_tree = upload(h_ck0);
    auto* d_cv_tree = upload(h_cv0);

    __nv_bfloat16* d_y_tree = nullptr;
    float* d_S_ckpt = nullptr;
    __nv_bfloat16 *d_cq_ckpt = nullptr, *d_ck_ckpt = nullptr, *d_cv_ckpt = nullptr;
    CHECK_CUDA(cudaMalloc(&d_y_tree, T * H * D_V * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_S_ckpt, T * h_S0.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cq_ckpt, T * h_cq0.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ck_ckpt, T * h_ck0.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv_ckpt, T * h_cv0.size() * sizeof(__nv_bfloat16)));

    gdp_fused_tree_kernel<<<24, 256>>>(
        d_qkvz + 0, d_qkvz + 3072, d_qkvz + 12288, d_qkvz + 16896,
        d_ab + 0, d_ab + 24,
        d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
        d_S_tree, d_cq_tree, d_ck_tree, d_cv_tree,
        d_y_tree, d_S_ckpt, d_cq_ckpt, d_ck_ckpt, d_cv_ckpt,
        T, kTree6Parents, 18432, 96);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_y_tree(T * H * D_V);
    CHECK_CUDA(cudaMemcpy(h_y_tree.data(), d_y_tree, h_y_tree.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> h_S_ckpt(T * h_S0.size());
    CHECK_CUDA(cudaMemcpy(h_S_ckpt.data(), d_S_ckpt, h_S_ckpt.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<__nv_bfloat16> h_cq_ckpt(T * h_cq0.size());
    CHECK_CUDA(cudaMemcpy(h_cq_ckpt.data(), d_cq_ckpt, h_cq_ckpt.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // Reference Run A: Sequential main branch [0, 1, 2, 3]
    auto* d_S_ref  = upload(h_S0);
    auto* d_cq_ref = upload(h_cq0);
    auto* d_ck_ref = upload(h_ck0);
    auto* d_cv_ref = upload(h_cv0);
    __nv_bfloat16* d_y_ref = nullptr;
    CHECK_CUDA(cudaMalloc(&d_y_ref, 4 * H * D_V * sizeof(__nv_bfloat16)));

    gdp_fused_recurrence_kernel<<<24, 256>>>(
        d_qkvz + 0, d_qkvz + 3072, d_qkvz + 12288, d_qkvz + 16896,
        d_ab + 0, d_ab + 24,
        d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
        d_S_ref, d_cq_ref, d_ck_ref, d_cv_ref,
        d_y_ref, nullptr, nullptr, nullptr, nullptr,
        4, 18432, 96);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_y_main(4 * H * D_V);
    std::vector<float> h_S_main(h_S0.size());
    std::vector<__nv_bfloat16> h_cq_main(h_cq0.size());
    CHECK_CUDA(cudaMemcpy(h_y_main.data(), d_y_ref, h_y_main.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_S_main.data(), d_S_ref, h_S_main.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_cq_main.data(), d_cq_ref, h_cq_main.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    std::vector<__nv_bfloat16> tree_main(h_y_tree.begin(), h_y_tree.begin() + 4 * H * D_V);
    std::vector<float> tree_S3(h_S_ckpt.begin() + 3 * h_S0.size(), h_S_ckpt.begin() + 4 * h_S0.size());
    std::vector<__nv_bfloat16> tree_cq3(h_cq_ckpt.begin() + 3 * h_cq0.size(), h_cq_ckpt.begin() + 4 * h_cq0.size());
    float err_y_main = max_abs_bf16(h_y_main, tree_main);
    float err_S_main = max_abs_f32(h_S_main, tree_S3);
    float err_cq_main = max_abs_bf16(h_cq_main, tree_cq3);

    // Reference Run B: Sequential alt branch [0, 4, 5]
    std::vector<__nv_bfloat16> h_qkvz_alt(3 * 18432), h_ab_alt(3 * 96);
    int alt_idx[3] = {0, 4, 5};
    for (int i = 0; i < 3; ++i) {
        std::memcpy(&h_qkvz_alt[i * 18432], &h_qkvz[alt_idx[i] * 18432], 18432 * sizeof(__nv_bfloat16));
        std::memcpy(&h_ab_alt[i * 96], &h_ab[alt_idx[i] * 96], 96 * sizeof(__nv_bfloat16));
    }
    auto* d_qkvz_alt = upload(h_qkvz_alt);
    auto* d_ab_alt   = upload(h_ab_alt);
    CHECK_CUDA(cudaMemcpy(d_S_ref, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cq_ref, h_cq0.data(), h_cq0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ck_ref, h_ck0.data(), h_ck0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cv_ref, h_cv0.data(), h_cv0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    gdp_fused_recurrence_kernel<<<24, 256>>>(
        d_qkvz_alt + 0, d_qkvz_alt + 3072, d_qkvz_alt + 12288, d_qkvz_alt + 16896,
        d_ab_alt + 0, d_ab_alt + 24,
        d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
        d_S_ref, d_cq_ref, d_ck_ref, d_cv_ref,
        d_y_ref, nullptr, nullptr, nullptr, nullptr,
        3, 18432, 96);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_y_alt(3 * H * D_V);
    std::vector<float> h_S_alt(h_S0.size());
    std::vector<__nv_bfloat16> h_cq_alt(h_cq0.size());
    CHECK_CUDA(cudaMemcpy(h_y_alt.data(), d_y_ref, h_y_alt.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_S_alt.data(), d_S_ref, h_S_alt.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_cq_alt.data(), d_cq_ref, h_cq_alt.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    std::vector<__nv_bfloat16> tree_alt(3 * H * D_V);
    for (int i = 0; i < 3; ++i) {
        std::memcpy(&tree_alt[i * H * D_V], &h_y_tree[alt_idx[i] * H * D_V], H * D_V * sizeof(__nv_bfloat16));
    }
    std::vector<float> tree_S5(h_S_ckpt.begin() + 5 * h_S0.size(), h_S_ckpt.begin() + 6 * h_S0.size());
    std::vector<__nv_bfloat16> tree_cq5(h_cq_ckpt.begin() + 5 * h_cq0.size(), h_cq_ckpt.begin() + 6 * h_cq0.size());

    float err_y_alt = max_abs_bf16(h_y_alt, tree_alt);
    float err_S_alt = max_abs_f32(h_S_alt, tree_S5);
    float err_cq_alt = max_abs_bf16(h_cq_alt, tree_cq5);

    bool ok = (err_y_main == 0.0f && err_S_main == 0.0f && err_cq_main == 0.0f &&
               err_y_alt == 0.0f && err_S_alt == 0.0f && err_cq_alt == 0.0f);
    std::printf("[TEST 1: GDP Tree6] main(y=%.1e, S3=%.1e, cq3=%.1e) | alt(y=%.1e, S5=%.1e, cq5=%.1e) -> %s\n",
                err_y_main, err_S_main, err_cq_main, err_y_alt, err_S_alt, err_cq_alt, ok ? "PASS (BIT-EXACT!)" : "FAIL");

    cudaFree(d_qkvz); cudaFree(d_ab); cudaFree(d_qcw); cudaFree(d_kcw); cudaFree(d_vcw);
    cudaFree(d_Alog); cudaFree(d_dtb); cudaFree(d_onw);
    cudaFree(d_S_tree); cudaFree(d_cq_tree); cudaFree(d_ck_tree); cudaFree(d_cv_tree);
    cudaFree(d_y_tree); cudaFree(d_S_ckpt); cudaFree(d_cq_ckpt); cudaFree(d_ck_ckpt); cudaFree(d_cv_ckpt);
    cudaFree(d_S_ref); cudaFree(d_cq_ref); cudaFree(d_ck_ref); cudaFree(d_cv_ref);
    cudaFree(d_y_ref); cudaFree(d_qkvz_alt); cudaFree(d_ab_alt);
    return ok;
}

// ============================================================================
// Test 2: Bit-Exact 6-Node NoPE DSA Tree (short kv_pos=120 & long kv_pos=2500) + Compaction
// ============================================================================
static bool test_dsa_tree6_at(int kv_pos) {
    std::mt19937 rng(100 + kv_pos);
    constexpr int T = 6;
    constexpr int TOPK = 2048;
    constexpr int MAX_SEQ = 4096;
    constexpr uint64_t kTree6AncMasks = 0x000031110F070301ULL;

    // Populate prefix [0..kv_pos-1] + 6 tree nodes
    auto h_k_pref   = rand_bf16(kv_pos * 256, rng, 0.5f);
    auto h_v_pref   = rand_bf16(kv_pos * 256, rng, 0.5f);
    auto h_ik_pref  = rand_bf16(kv_pos * 128, rng, 0.5f);
    auto h_iq_pref  = rand_bf16(kv_pos * 512, rng, 0.5f);
    auto h_iw_pref  = rand_bf16(kv_pos * 4, rng, 0.5f);

    auto h_q_tree   = rand_bf16(T * 4096, rng, 0.5f);
    auto h_k_tree   = rand_bf16(T * 256, rng, 0.5f);
    auto h_v_tree   = rand_bf16(T * 256, rng, 0.5f);
    auto h_iq_tree  = rand_bf16(T * 512, rng, 0.5f);
    auto h_ik_tree  = rand_bf16(T * 128, rng, 0.5f);
    auto h_iw_tree  = rand_bf16(T * 4, rng, 0.5f);

    auto upload = [](const auto& v) {
        using Elem = typename std::decay_t<decltype(v)>::value_type;
        Elem* d = nullptr;
        CHECK_CUDA(cudaMalloc(&d, v.size() * sizeof(Elem)));
        CHECK_CUDA(cudaMemcpy(d, v.data(), v.size() * sizeof(Elem), cudaMemcpyHostToDevice));
        return d;
    };

    auto* d_k_pref  = upload(h_k_pref);  auto* d_v_pref  = upload(h_v_pref);
    auto* d_ik_pref = upload(h_ik_pref); auto* d_iq_pref = upload(h_iq_pref); auto* d_iw_pref = upload(h_iw_pref);
    auto* d_q_tree  = upload(h_q_tree);  auto* d_k_tree  = upload(h_k_tree);  auto* d_v_tree  = upload(h_v_tree);
    auto* d_iq_tree = upload(h_iq_tree); auto* d_ik_tree = upload(h_ik_tree); auto* d_iw_tree = upload(h_iw_tree);

    Fp8KvRow528 *d_kv_tree = nullptr, *d_kv_ref = nullptr;
    uint8_t *d_ikfp8_tree = nullptr, *d_ikfp8_ref = nullptr, *d_iqfp8 = nullptr;
    float *d_iksc_tree = nullptr, *d_iksc_ref = nullptr, *d_wt = nullptr, *d_scores = nullptr;
    int32_t *d_topk = nullptr, *d_topk_len = nullptr, *d_pos = nullptr;
    __nv_bfloat16 *d_o_tree = nullptr, *d_o_ref = nullptr;

    CHECK_CUDA(cudaMalloc(&d_kv_tree, MAX_SEQ * sizeof(Fp8KvRow528)));
    CHECK_CUDA(cudaMalloc(&d_kv_ref, MAX_SEQ * sizeof(Fp8KvRow528)));
    CHECK_CUDA(cudaMalloc(&d_ikfp8_tree, MAX_SEQ * 128));
    CHECK_CUDA(cudaMalloc(&d_ikfp8_ref, MAX_SEQ * 128));
    CHECK_CUDA(cudaMalloc(&d_iksc_tree, MAX_SEQ * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_iksc_ref, MAX_SEQ * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_iqfp8, MAX_SEQ * 512));
    CHECK_CUDA(cudaMalloc(&d_wt, MAX_SEQ * 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scores, T * MAX_SEQ * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_topk, T * TOPK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_len, T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_o_tree, T * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_o_ref, T * 4096 * sizeof(__nv_bfloat16)));

    // Write prefix [0..kv_pos-1] into BOTH caches
    dsa_kv_write_fp8_kernel<<<kv_pos, 128>>>(d_k_pref, d_v_pref, d_kv_tree, 0, kv_pos);
    dsa_indexer_pack_qk_kernel<<<kv_pos, 160>>>(d_iq_pref, d_ik_pref, d_iw_pref, d_iqfp8, d_wt, d_ikfp8_tree, d_iksc_tree, 0, kv_pos);
    CHECK_CUDA(cudaMemcpy(d_kv_ref, d_kv_tree, kv_pos * sizeof(Fp8KvRow528), cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(d_ikfp8_ref, d_ikfp8_tree, kv_pos * 128, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(d_iksc_ref, d_iksc_tree, kv_pos * sizeof(float), cudaMemcpyDeviceToDevice));

    // Tree run (T=6)
    CHECK_CUDA(cudaMemcpy(d_pos, &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
    dsa_kv_write_fp8_dpos_kernel<<<T, 128>>>(d_k_tree, d_v_tree, d_kv_tree, d_pos, T);
    dsa_indexer_pack_qk_dpos_kernel<<<T, 160>>>(d_iq_tree, d_ik_tree, d_iw_tree, d_iqfp8, d_wt, d_ikfp8_tree, d_iksc_tree, d_pos, T);
    dsa_indexer_score_tree_dpos_kernel<<<dim3(128, T), 128>>>(d_iqfp8, d_wt, d_ikfp8_tree, d_iksc_tree, d_scores, d_pos, MAX_SEQ, TOPK, T, kTree6AncMasks);
    dsa_indexer_select_topk_tree_dpos_kernel<<<T, 256>>>(d_scores, d_topk, d_topk_len, d_pos, MAX_SEQ, TOPK, T, kTree6AncMasks);
    dsa_sparse_mqa_kernel<true><<<T, 512>>>(d_q_tree, d_kv_tree, nullptr, nullptr, d_topk, d_topk_len, d_o_tree, TOPK, T);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_o_tree(T * 4096);
    std::vector<int32_t> h_topk_tree(T * TOPK), h_tlen_tree(T);
    CHECK_CUDA(cudaMemcpy(h_o_tree.data(), d_o_tree, h_o_tree.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_topk_tree.data(), d_topk, h_topk_tree.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tlen_tree.data(), d_topk_len, h_tlen_tree.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Reference A: Main branch [0, 1, 2, 3]
    dsa_kv_write_fp8_dpos_kernel<<<4, 128>>>(d_k_tree, d_v_tree, d_kv_ref, d_pos, 4);
    dsa_indexer_pack_qk_dpos_kernel<<<4, 160>>>(d_iq_tree, d_ik_tree, d_iw_tree, d_iqfp8, d_wt, d_ikfp8_ref, d_iksc_ref, d_pos, 4);
    dsa_indexer_score_dpos_kernel<<<dim3(128, 4), 128>>>(d_iqfp8, d_wt, d_ikfp8_ref, d_iksc_ref, d_scores, d_pos, MAX_SEQ, TOPK, 4);
    dsa_indexer_select_topk_dpos_kernel<<<4, 256>>>(d_scores, d_topk, d_topk_len, d_pos, MAX_SEQ, TOPK, 4);
    dsa_sparse_mqa_kernel<true><<<4, 512>>>(d_q_tree, d_kv_ref, nullptr, nullptr, d_topk, d_topk_len, d_o_ref, TOPK, 4);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_o_main(4 * 4096);
    std::vector<int32_t> h_topk_main(4 * TOPK), h_tlen_main(4);
    CHECK_CUDA(cudaMemcpy(h_o_main.data(), d_o_ref, h_o_main.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_topk_main.data(), d_topk, h_topk_main.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tlen_main.data(), d_topk_len, h_tlen_main.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<__nv_bfloat16> tree_main(h_o_tree.begin(), h_o_tree.begin() + 4 * 4096);
    float err_main = max_abs_bf16(h_o_main, tree_main);

    bool main_idx_exact = true;
    for (int i = 0; i < 4; ++i) {
        if (h_tlen_tree[i] != h_tlen_main[i]) { main_idx_exact = false; break; }
        int len = h_tlen_main[i];
        std::vector<int32_t> a(h_topk_tree.begin() + i * TOPK, h_topk_tree.begin() + i * TOPK + len);
        std::vector<int32_t> b(h_topk_main.begin() + i * TOPK, h_topk_main.begin() + i * TOPK + len);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        if (a != b) main_idx_exact = false;
    }

    // Reference B: Alt branch [0, 4, 5] written sequentially at kv_pos, kv_pos+1, kv_pos+2
    int alt_idx[3] = {0, 4, 5};
    std::vector<__nv_bfloat16> h_qa(3 * 4096), h_ka(3 * 256), h_va(3 * 256), h_iqa(3 * 512), h_ika(3 * 128), h_iwa(3 * 4);
    for (int i = 0; i < 3; ++i) {
        std::memcpy(&h_qa[i * 4096], &h_q_tree[alt_idx[i] * 4096], 4096 * sizeof(__nv_bfloat16));
        std::memcpy(&h_ka[i * 256],  &h_k_tree[alt_idx[i] * 256],  256 * sizeof(__nv_bfloat16));
        std::memcpy(&h_va[i * 256],  &h_v_tree[alt_idx[i] * 256],  256 * sizeof(__nv_bfloat16));
        std::memcpy(&h_iqa[i * 512], &h_iq_tree[alt_idx[i] * 512], 512 * sizeof(__nv_bfloat16));
        std::memcpy(&h_ika[i * 128], &h_ik_tree[alt_idx[i] * 128], 128 * sizeof(__nv_bfloat16));
        std::memcpy(&h_iwa[i * 4],   &h_iw_tree[alt_idx[i] * 4],   4 * sizeof(__nv_bfloat16));
    }
    auto *d_qa = upload(h_qa), *d_ka = upload(h_ka), *d_va = upload(h_va);
    auto *d_iqa = upload(h_iqa), *d_ika = upload(h_ika), *d_iwa = upload(h_iwa);

    dsa_kv_write_fp8_dpos_kernel<<<3, 128>>>(d_ka, d_va, d_kv_ref, d_pos, 3);
    dsa_indexer_pack_qk_dpos_kernel<<<3, 160>>>(d_iqa, d_ika, d_iwa, d_iqfp8, d_wt, d_ikfp8_ref, d_iksc_ref, d_pos, 3);
    dsa_indexer_score_dpos_kernel<<<dim3(128, 3), 128>>>(d_iqfp8, d_wt, d_ikfp8_ref, d_iksc_ref, d_scores, d_pos, MAX_SEQ, TOPK, 3);
    dsa_indexer_select_topk_dpos_kernel<<<3, 256>>>(d_scores, d_topk, d_topk_len, d_pos, MAX_SEQ, TOPK, 3);
    dsa_sparse_mqa_kernel<true><<<3, 512>>>(d_qa, d_kv_ref, nullptr, nullptr, d_topk, d_topk_len, d_o_ref, TOPK, 3);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_o_alt(3 * 4096);
    std::vector<int32_t> h_topk_alt(3 * TOPK), h_tlen_alt(3);
    CHECK_CUDA(cudaMemcpy(h_o_alt.data(), d_o_ref, h_o_alt.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_topk_alt.data(), d_topk, h_topk_alt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tlen_alt.data(), d_topk_len, h_tlen_alt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<__nv_bfloat16> tree_alt(3 * 4096);
    for (int i = 0; i < 3; ++i) {
        std::memcpy(&tree_alt[i * 4096], &h_o_tree[alt_idx[i] * 4096], 4096 * sizeof(__nv_bfloat16));
    }
    float err_alt = max_abs_bf16(h_o_alt, tree_alt);

    bool alt_idx_exact = true;
    for (int i = 0; i < 3; ++i) {
        int tn = alt_idx[i];
        if (h_tlen_tree[tn] != h_tlen_alt[i]) { alt_idx_exact = false; break; }
        int len = h_tlen_alt[i];
        std::vector<int32_t> a(h_topk_tree.begin() + tn * TOPK, h_topk_tree.begin() + tn * TOPK + len);
        std::vector<int32_t> b(h_topk_alt.begin() + i * TOPK, h_topk_alt.begin() + i * TOPK + len);
        // Map alt-branch logical positions (kv_pos+4 -> kv_pos+1, kv_pos+5 -> kv_pos+2) for exact set check!
        for (int32_t& idx : a) {
            if (idx == kv_pos + 4) idx = kv_pos + 1;
            else if (idx == kv_pos + 5) idx = kv_pos + 2;
        }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        if (a != b) alt_idx_exact = false;
    }

    // Test alt-branch KV compaction: compact [kv_pos+4, kv_pos+5] -> [kv_pos+1, kv_pos+2] and compare byte-for-byte with d_kv_ref!
    dsa_kv_compact_alt_kernel<true><<<2, 256>>>(d_kv_tree, nullptr, nullptr, d_ikfp8_tree, d_iksc_tree, kv_pos, 4, 1, 2);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> kv_t(3 * sizeof(Fp8KvRow528)), kv_r(3 * sizeof(Fp8KvRow528));
    std::vector<uint8_t> ik_t(3 * 128), ik_r(3 * 128);
    std::vector<float> sc_t(3), sc_r(3);
    CHECK_CUDA(cudaMemcpy(kv_t.data(), d_kv_tree + kv_pos, kv_t.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(kv_r.data(), d_kv_ref + kv_pos, kv_r.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ik_t.data(), d_ikfp8_tree + kv_pos * 128, ik_t.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ik_r.data(), d_ikfp8_ref + kv_pos * 128, ik_r.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sc_t.data(), d_iksc_tree + kv_pos, 3 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sc_r.data(), d_iksc_ref + kv_pos, 3 * sizeof(float), cudaMemcpyDeviceToHost));
    bool compact_ok = (kv_t == kv_r) && (ik_t == ik_r) && (max_abs_f32(sc_t, sc_r) == 0.0f);

    // Deterministic warp-ballot compaction makes BOTH short (kv=120) AND long sparse (kv=2500) 0.0e+00 BIT-EXACT!
    bool ok = (err_main == 0.0f) && (err_alt == 0.0f) && main_idx_exact && alt_idx_exact && compact_ok;
    std::printf("[TEST 2: DSA Tree6 kv=%4d] main_err=%.1e(idx=%d) | alt_err=%.1e(idx=%d) | compact=%d -> %s\n",
                kv_pos, err_main, int(main_idx_exact), err_alt, int(alt_idx_exact), int(compact_ok), ok ? "PASS (BIT-EXACT!)" : "FAIL");

    cudaFree(d_k_pref); cudaFree(d_v_pref); cudaFree(d_ik_pref); cudaFree(d_iq_pref); cudaFree(d_iw_pref);
    cudaFree(d_q_tree); cudaFree(d_k_tree); cudaFree(d_v_tree); cudaFree(d_iq_tree); cudaFree(d_ik_tree); cudaFree(d_iw_tree);
    cudaFree(d_kv_tree); cudaFree(d_kv_ref); cudaFree(d_ikfp8_tree); cudaFree(d_ikfp8_ref);
    cudaFree(d_iksc_tree); cudaFree(d_iksc_ref); cudaFree(d_iqfp8); cudaFree(d_wt);
    cudaFree(d_scores); cudaFree(d_topk); cudaFree(d_topk_len); cudaFree(d_pos);
    cudaFree(d_o_tree); cudaFree(d_o_ref);
    cudaFree(d_qa); cudaFree(d_ka); cudaFree(d_va); cudaFree(d_iqa); cudaFree(d_ika); cudaFree(d_iwa);
    return ok;
}

// ============================================================================
// Test 3: Zero-Atomic L2-Resident M=6,7,8,16 MoE (MXFP4 + WHT-64 Q3_NL) vs Atomic Ref
// ============================================================================
static bool test_zero_atomic_m16_moe() {
    std::mt19937 rng(777);
    constexpr int E = 32, K_lat = 768, N_mid = 4096, TOP_K = 10;
    const size_t w1_one = static_cast<size_t>(N_mid) * (K_lat / 2);
    const size_t s1_one = static_cast<size_t>(N_mid) * (K_lat / 32);
    const size_t w2_one = static_cast<size_t>(K_lat) * (N_mid / 2);
    const size_t s2_one = static_cast<size_t>(K_lat) * (N_mid / 32);

    std::uniform_int_distribution<int> u8d(0, 255);
    std::uniform_int_distribution<int> scd(122, 127);
    std::vector<uint8_t> h_w1(E * w1_one), h_s1(E * s1_one), h_w2(E * w2_one), h_s2(E * s2_one);
    for (auto& b : h_w1) b = static_cast<uint8_t>(u8d(rng));
    for (auto& b : h_w2) b = static_cast<uint8_t>(u8d(rng));
    for (auto& b : h_s1) b = static_cast<uint8_t>(scd(rng));
    for (auto& b : h_s2) b = static_cast<uint8_t>(scd(rng));

    uint8_t *d_w1_slab, *d_s1_slab, *d_w2_slab, *d_s2_slab;
    CHECK_CUDA(cudaMalloc(&d_w1_slab, h_w1.size())); CHECK_CUDA(cudaMemcpy(d_w1_slab, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_s1_slab, h_s1.size())); CHECK_CUDA(cudaMemcpy(d_s1_slab, h_s1.data(), h_s1.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_w2_slab, h_w2.size())); CHECK_CUDA(cudaMemcpy(d_w2_slab, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_s2_slab, h_s2.size())); CHECK_CUDA(cudaMemcpy(d_s2_slab, h_s2.data(), h_s2.size(), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> p_w1(E), p_s1(E), p_w2(E), p_s2(E);
    for (int e = 0; e < E; ++e) {
        p_w1[e] = d_w1_slab + e * w1_one; p_s1[e] = d_s1_slab + e * s1_one;
        p_w2[e] = d_w2_slab + e * w2_one; p_s2[e] = d_s2_slab + e * s2_one;
    }
    const uint8_t **d_w1p, **d_s1p, **d_w2p, **d_s2p;
    CHECK_CUDA(cudaMalloc(&d_w1p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_w1p, p_w1.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_s1p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_s1p, p_s1.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_w2p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_w2p, p_w2.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_s2p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_s2p, p_s2.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

    // Convert same experts to Bent-WHT-64 Q3_NL on GPU
    const size_t w1m_one = static_cast<size_t>(N_mid) * (K_lat / 4);
    const size_t w1s_one = static_cast<size_t>(N_mid) * (K_lat / 8);
    const size_t s1h_one = static_cast<size_t>(N_mid) * (K_lat / 64);
    const size_t w2m_one = static_cast<size_t>(K_lat) * (N_mid / 4);
    const size_t w2s_one = static_cast<size_t>(K_lat) * (N_mid / 8);
    const size_t s2h_one = static_cast<size_t>(K_lat) * (N_mid / 64);

    uint8_t *d_w1m, *d_w1sg, *d_w2m, *d_w2sg;
    __half *d_s1h, *d_s2h;
    CHECK_CUDA(cudaMalloc(&d_w1m, E * w1m_one)); CHECK_CUDA(cudaMalloc(&d_w1sg, E * w1s_one)); CHECK_CUDA(cudaMalloc(&d_s1h, E * s1h_one * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_w2m, E * w2m_one)); CHECK_CUDA(cudaMalloc(&d_w2sg, E * w2s_one)); CHECK_CUDA(cudaMalloc(&d_s2h, E * s2h_one * sizeof(__half)));

    std::vector<const uint8_t*> pw1m(E), pw1sg(E), pw2m(E), pw2sg(E);
    std::vector<const __half*> ps1h(E), ps2h(E);
    for (int e = 0; e < E; ++e) {
        quantize_mxfp4_to_wht64_q3nl_kernel<<<static_cast<int>((s1h_one + 3) / 4), 128>>>(
            d_w1_slab + e * w1_one, d_s1_slab + e * s1_one,
            d_w1m + e * w1m_one, d_w1sg + e * w1s_one, d_s1h + e * s1h_one, N_mid, K_lat);
        quantize_mxfp4_to_wht64_q3nl_kernel<<<static_cast<int>((s2h_one + 3) / 4), 128>>>(
            d_w2_slab + e * w2_one, d_s2_slab + e * s2_one,
            d_w2m + e * w2m_one, d_w2sg + e * w2s_one, d_s2h + e * s2h_one, K_lat, N_mid);
        pw1m[e] = d_w1m + e * w1m_one; pw1sg[e] = d_w1sg + e * w1s_one; ps1h[e] = d_s1h + e * s1h_one;
        pw2m[e] = d_w2m + e * w2m_one; pw2sg[e] = d_w2sg + e * w2s_one; ps2h[e] = d_s2h + e * s2h_one;
    }
    const uint8_t **d_w1mp, **d_w1sgp, **d_w2mp, **d_w2sgp;
    const __half **d_s1hp, **d_s2hp;
    CHECK_CUDA(cudaMalloc(&d_w1mp, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_w1mp, pw1m.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_w1sgp, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_w1sgp, pw1sg.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_s1hp, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_s1hp, ps1h.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_w2mp, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_w2mp, pw2m.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_w2sgp, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_w2sgp, pw2sg.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_s2hp, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_s2hp, ps2h.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

    // Shared scratchpads
    auto h_norm_w = rand_bf16(K_lat, rng, 1.0f);
    __nv_bfloat16* d_norm_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_norm_w, K_lat * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_norm_w, h_norm_w.data(), K_lat * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    __nv_bfloat16 *d_x_bf16, *d_y_atom_bf16, *d_y_ref, *d_y_noat;
    __half *d_x_h, *d_h_mid_h;
    float *d_w2_tmp, *d_y_f32, *d_topk_w, *d_u_rws;
    int32_t *d_topk_ids, *d_num_u, *d_u_exp, *d_u_cnt, *d_u_toks, *d_u_slots;
    CHECK_CUDA(cudaMalloc(&d_x_bf16, 16 * K_lat * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_atom_bf16, 16 * K_lat * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_ref, 16 * K_lat * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_noat, 16 * K_lat * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_x_h, 16 * K_lat * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_h_mid_h, 160 * N_mid * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_w2_tmp, 250 * K_lat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_f32, 16 * K_lat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_topk_ids, 160 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_w, 160 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_num_u, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_u_exp, 160 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_u_cnt, 160 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_u_toks, 160 * 16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_u_slots, 160 * 16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_u_rws, 160 * 16 * sizeof(float)));

    bool all_ok = true;
    int test_Ts[4] = {6, 7, 8, 16};
    for (int T : test_Ts) {
        auto h_x = rand_bf16(T * K_lat, rng, 0.3f);
        std::vector<int32_t> h_ids(T * TOP_K);
        std::vector<float> h_ws(T * TOP_K);
        for (int t = 0; t < T; ++t) {
            std::vector<int> perm(E);
            for (int e = 0; e < E; ++e) perm[e] = e;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int k = 0; k < TOP_K; ++k) {
                h_ids[t * TOP_K + k] = perm[k];
                h_ws[t * TOP_K + k] = 0.2f + 0.05f * k;
            }
        }
        CHECK_CUDA(cudaMemcpy(d_x_bf16, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topk_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topk_w, h_ws.data(), h_ws.size() * sizeof(float), cudaMemcpyHostToDevice));

        // 3a: MXFP4 atomic vs noatomic
        std::vector<__half> h_xh(T * K_lat);
        for (size_t i = 0; i < h_x.size(); ++i) h_xh[i] = __float2half_rn(__bfloat162float(h_x[i]));
        CHECK_CUDA(cudaMemcpy(d_x_h, h_xh.data(), h_xh.size() * sizeof(__half), cudaMemcpyHostToDevice));

        build_moe_dedup_m16_kernel<<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws, T);
        moe_mxfp4_w1_dedup_m16_h2_kernel<8, 2, 128><<<384, 128>>>(d_w1p, d_s1p, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_x_h, d_h_mid_h, N_mid, K_lat);

        CHECK_CUDA(cudaMemset(d_y_f32, 0, T * K_lat * sizeof(float)));
        moe_mxfp4_w2_dedup_m16_h2_kernel<2, 128><<<384, 128>>>(d_w2p, d_s2p, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws, d_h_mid_h, d_y_f32, K_lat, N_mid);
        f32_to_bf16_test_kernel<<<(T * K_lat + 255) / 256, 256>>>(d_y_f32, d_y_atom_bf16, T * K_lat);
        rmsnorm_bf16_kernel<<<T, 256>>>(d_y_atom_bf16, d_norm_w, d_y_ref, K_lat, 1e-5f, T);

        moe_mxfp4_w2_dedup_m16_noatomic_h2_kernel<2, 128><<<288, 128>>>(d_w2p, d_s2p, d_num_u, d_u_exp, d_u_cnt, d_u_slots, d_u_rws, d_h_mid_h, d_w2_tmp, K_lat, N_mid);
        moe_m16_reduce_rmsnorm_kernel<<<T, 256>>>(d_w2_tmp, d_num_u, d_u_cnt, d_u_toks, d_u_slots, d_norm_w, d_y_noat, K_lat, 1e-5f);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_ref(T * K_lat), h_got(T * K_lat);
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_y_noat, h_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        float err_fp4 = max_abs_bf16(h_ref, h_got);

        // 3b: WHT-64 Q3_NL atomic vs noatomic
        const size_t x_groups = static_cast<size_t>(T) * (K_lat >> 6);
        wht64_bf16_to_half_kernel<<<static_cast<int>((x_groups + 3) / 4), 128>>>(d_x_bf16, d_x_h, T, K_lat);
        moe_q2nl_w1_dedup_m16_h2_kernel<4, 2, 128, true, true><<<384, 128>>>(d_w1mp, d_w1sgp, d_s1hp, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_x_h, d_h_mid_h, N_mid, K_lat);

        CHECK_CUDA(cudaMemset(d_y_f32, 0, T * K_lat * sizeof(float)));
        moe_q2nl_w2_dedup_m16_h2_kernel<2, 128, true><<<384, 128>>>(d_w2mp, d_w2sgp, d_s2hp, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws, d_h_mid_h, d_y_f32, K_lat, N_mid);
        f32_to_bf16_test_kernel<<<(T * K_lat + 255) / 256, 256>>>(d_y_f32, d_y_atom_bf16, T * K_lat);
        rmsnorm_bf16_kernel<<<T, 256>>>(d_y_atom_bf16, d_norm_w, d_y_ref, K_lat, 1e-5f, T);

        moe_q2nl_w2_dedup_m16_noatomic_h2_kernel<2, 128, true><<<288, 128>>>(d_w2mp, d_w2sgp, d_s2hp, d_num_u, d_u_exp, d_u_cnt, d_u_slots, d_u_rws, d_h_mid_h, d_w2_tmp, K_lat, N_mid);
        moe_m16_reduce_rmsnorm_kernel<<<T, 256>>>(d_w2_tmp, d_num_u, d_u_cnt, d_u_toks, d_u_slots, d_norm_w, d_y_noat, K_lat, 1e-5f);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_y_noat, h_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        float err_q3 = max_abs_bf16(h_ref, h_got);

        bool ok = (err_fp4 <= 2e-2f) && (err_q3 <= 2e-2f); // BF16 rounding of 10-term sum order <= 1 ULP
        all_ok = all_ok && ok;
        std::printf("[TEST 3: Zero-Atomic MoE T=%2d] mxfp4_max_abs=%.2e | q3nl_max_abs=%.2e -> %s\n",
                    T, err_fp4, err_q3, ok ? "PASS" : "FAIL");
    }

    cudaFree(d_w1_slab); cudaFree(d_s1_slab); cudaFree(d_w2_slab); cudaFree(d_s2_slab);
    cudaFree(d_w1p); cudaFree(d_s1p); cudaFree(d_w2p); cudaFree(d_s2p);
    cudaFree(d_w1m); cudaFree(d_w1sg); cudaFree(d_s1h); cudaFree(d_w2m); cudaFree(d_w2sg); cudaFree(d_s2h);
    cudaFree(d_w1mp); cudaFree(d_w1sgp); cudaFree(d_s1hp); cudaFree(d_w2mp); cudaFree(d_w2sgp); cudaFree(d_s2hp);
    cudaFree(d_norm_w); cudaFree(d_x_bf16); cudaFree(d_y_atom_bf16); cudaFree(d_y_ref); cudaFree(d_y_noat);
    cudaFree(d_x_h); cudaFree(d_h_mid_h); cudaFree(d_w2_tmp); cudaFree(d_y_f32);
    cudaFree(d_topk_ids); cudaFree(d_topk_w); cudaFree(d_num_u); cudaFree(d_u_exp);
    cudaFree(d_u_cnt); cudaFree(d_u_toks); cudaFree(d_u_slots); cudaFree(d_u_rws);
    return all_ok;
}

int main() {
    std::printf("=== Project Hypersonic V4 Track C — Speculative Tree & Zero-Atomic M=6..16 MoE Unit Tests ===\n");
    bool ok1 = test_gdp_tree6();
    bool ok2a = test_dsa_tree6_at(120);
    bool ok2b = test_dsa_tree6_at(2500);
    bool ok3 = test_zero_atomic_m16_moe();
    bool all = ok1 && ok2a && ok2b && ok3;
    std::printf("=== SUMMARY: %s ===\n", all ? "ALL 4 SUITES PASSED!" : "FAILURE DETECTED!");
    return all ? 0 : 1;
}
