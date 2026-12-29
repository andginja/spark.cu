// ============================================================================
// Standalone GPU Parity + GB10 Timing Benchmark for spark.cu v12 Wave 4C Prefill:
//   Suite A: Box ∩ Ball DoSA++ FP8 m16n8k32 TC Pre-Scan (SPARK_V12_PF_DOSA_TC_SCAN=1,
//            SPARK_V12_PF_IDX_DOSA_MIN_SEQ=16384) -> 100.0000% exact recall vs reference
//            + ms/layer timing at S = 16K, 32K, 64K, 128K.
//   Suite B: MoE Prefill W1 9-Bin LPT Dynamic Work-Stealing (SPARK_V12_PF_W1_LPT=1)
//            -> 0.00e+00 bit-exact parity (H_fp4, SH_ue8m0, k128_mask) + Zipfian
//            ms/layer timing vs static W1 (full-E & L2WAVE=8 composition!).
//   Suite C: CHUNK_T=32 (L=96) FP8 m16n8k32 Cluster-2 WY (`k_gdp_wy_cluster2_fp8_t32_v12`,
//            SPARK_V12_PF_GDP_WY_FP8_T32=1) -> rel_l2, cos > 0.9995, max_abs, conv exactness,
//            AND ms/layer GB10 timing vs `k_gdp_wy_ring_96cta_v8` & `k_gdp_wy_cluster2_v11`
//            at T = 8192!
//
// Build on Spark GB10 (CUDA 13.0, sm_121a):
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc
//     -Xcompiler -Wall,-Wextra,-pthread -Xptxas -v
//     tests/test_v12_prefill_kernels.cu -o build/test_v12_prefill_kernels
// ============================================================================

#include "../src/kernels_sm121_prefill.cuh"
#include "../src/kernels_prefill_v8.cuh"
#include "../src/kernels_pdl_gdp_v8.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_set>
#include <vector>

using namespace chonk::kernels;

#define CHECK_CUDA(expr) do {                                              \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n",               \
                (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__, #expr); \
        std::exit(1);                                                      \
    }                                                                      \
} while (0)

namespace {

// ============================================================================
// Shared Metrics & Random Initializers
// ============================================================================
struct VecMetrics {
    float  max_abs = 0.0f;
    float  rel_l2  = 0.0f;
    double cos_sim = 1.0;
};

VecMetrics compare_bf16_vec(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    double sum_diff2 = 0.0;
    double sum_a2    = 0.0;
    double sum_b2    = 0.0;
    double sum_ab    = 0.0;
    float  max_abs   = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(__bfloat162float(a[i]));
        const double vb = static_cast<double>(__bfloat162float(b[i]));
        const float  d  = static_cast<float>(std::fabs(va - vb));
        if (d > max_abs) max_abs = d;
        sum_diff2 += (va - vb) * (va - vb);
        sum_a2    += va * va;
        sum_b2    += vb * vb;
        sum_ab    += va * vb;
    }
    VecMetrics m{};
    m.max_abs = max_abs;
    m.rel_l2  = (sum_a2 > 0.0) ? static_cast<float>(std::sqrt(sum_diff2 / sum_a2)) : 0.0f;
    m.cos_sim = (sum_a2 > 0.0 && sum_b2 > 0.0) ? (sum_ab / std::sqrt(sum_a2 * sum_b2)) : 1.0;
    return m;
}

VecMetrics compare_f32_vec(const std::vector<float>& a, const std::vector<float>& b) {
    double sum_diff2 = 0.0;
    double sum_a2    = 0.0;
    double sum_b2    = 0.0;
    double sum_ab    = 0.0;
    float  max_abs   = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        const float  d  = static_cast<float>(std::fabs(va - vb));
        if (d > max_abs) max_abs = d;
        sum_diff2 += (va - vb) * (va - vb);
        sum_a2    += va * va;
        sum_b2    += vb * vb;
        sum_ab    += va * vb;
    }
    VecMetrics m{};
    m.max_abs = max_abs;
    m.rel_l2  = (sum_a2 > 0.0) ? static_cast<float>(std::sqrt(sum_diff2 / sum_a2)) : 0.0f;
    m.cos_sim = (sum_a2 > 0.0 && sum_b2 > 0.0) ? (sum_ab / std::sqrt(sum_a2 * sum_b2)) : 1.0;
    return m;
}

void fill_rand_bf16(std::vector<__nv_bfloat16>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
}

void fill_rand_f32(std::vector<float>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = dist(rng);
}

uint8_t host_f32_to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

// ============================================================================
// Suite A: Box ∩ Ball DoSA++ FP8 m16n8k32 TC Pre-Scan Parity & Timing
// ============================================================================
__global__ void build_dosa_page_minmax_v12_test_kernel(
    const uint8_t* __restrict__ k_cache_fp8,
    const float*   __restrict__ k_cache_scale,
    __half2*       __restrict__ page_minmax,
    int total_tokens)
{
    const int d     = threadIdx.x;
    const int log_p = blockIdx.x;
    if (d >= 128) return;
    const int base = log_p << 6;
    const int hi   = min(base + 64, total_tokens);
    if (base >= hi) return;
    float cur_min =  3.402823466e+38f;
    float cur_max = -3.402823466e+38f;
    for (int s = base; s < hi; ++s) {
        const __half2 h2 = unpack_fp8x2_h2(static_cast<uint16_t>(k_cache_fp8[static_cast<size_t>(s) * 128 + d]));
        const float kv = __low2float(h2) * k_cache_scale[s];
        cur_min = fminf(cur_min, kv);
        cur_max = fmaxf(cur_max, kv);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    page_minmax[static_cast<size_t>(log_p) * 128 + d] =
        __halves2half2(__float2half_rd(cur_min), __float2half_ru(cur_max));
#else
    page_minmax[static_cast<size_t>(log_p) * 128 + d] =
        __halves2half2(__float2half(cur_min), __float2half(cur_max));
#endif
}

double compute_exact_topk_recall_v12(
    const std::vector<int32_t>& ref_topk,
    const std::vector<int32_t>& ref_len,
    const std::vector<int32_t>& got_topk,
    const std::vector<int32_t>& got_len,
    int T, int topk,
    int& out_exact_rows,
    int& out_sorted_errs)
{
    out_exact_rows  = 0;
    out_sorted_errs = 0;
    size_t total_hits = 0;
    size_t total_cnt  = 0;
    for (int t = 0; t < T; ++t) {
        const int lr = ref_len[t];
        const int lg = got_len[t];
        if (lr != lg) return 0.0;
        const int32_t* pr = ref_topk.data() + static_cast<size_t>(t) * topk;
        const int32_t* pg = got_topk.data() + static_cast<size_t>(t) * topk;
        bool sorted = true;
        for (int i = 1; i < lg; ++i) {
            if (pg[i] <= pg[i - 1]) { sorted = false; break; }
        }
        if (!sorted) ++out_sorted_errs;
        if (std::memcmp(pr, pg, static_cast<size_t>(lr) * sizeof(int32_t)) == 0) {
            ++out_exact_rows;
            total_hits += static_cast<size_t>(lr);
            total_cnt  += static_cast<size_t>(lr);
            continue;
        }
        std::unordered_set<int32_t> s(pr, pr + lr);
        for (int i = 0; i < lg; ++i) {
            if (s.count(pg[i]) != 0u) ++total_hits;
        }
        total_cnt += static_cast<size_t>(lr);
    }
    return (total_cnt > 0u) ? (100.0 * static_cast<double>(total_hits) / static_cast<double>(total_cnt)) : 100.0;
}

bool run_dosa_tc_case(int T, int S, std::mt19937& rng) {
    const int topk      = 2048;
    const int pos_start = S - T;
    const int cur_end   = S;
    const int stride    = (cur_end + 31) & ~31;
    const int n_pages   = (cur_end + 63) >> 6;

    std::vector<uint8_t> h_q(static_cast<size_t>(T) * 512);
    std::vector<float>   h_w(static_cast<size_t>(T) * 4);
    std::vector<uint8_t> h_k(static_cast<size_t>(cur_end) * 128);
    std::vector<float>   h_ks(cur_end);

    std::uniform_real_distribution<float> u_small(-0.35f, 0.35f);
    std::uniform_real_distribution<float> u_pos(0.25f, 1.40f);
    std::uniform_real_distribution<float> u_w(0.15f, 2.0f);

    // Include mixed-sign weights (head 3 negative on 25% of queries) to exercise both upper & lower Ball/Box bounds!
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < 4; ++h) {
            float wv = u_w(rng);
            if (h == 3 && ((t & 3) == 0)) wv = -0.35f * wv;
            h_w[static_cast<size_t>(t) * 4 + h] = wv;
            uint8_t* qp = h_q.data() + (static_cast<size_t>(t) * 4 + h) * 128;
            for (int d = 0; d < 128; ++d) {
                const float val = (d < 32) ? u_pos(rng) : u_small(rng);
                qp[d] = host_f32_to_e4m3(val);
            }
        }
    }

    const int recent_lo_page = (pos_start > 4096) ? ((pos_start - 3584) >> 6) : 0;
    for (int p = 0; p < n_pages; ++p) {
        const bool is_salient = (p < 8) || (p >= recent_lo_page) || ((p % 8) == 0);
        const int s_lo = p * 64;
        const int s_hi = std::min(cur_end, s_lo + 64);
        // Tight page cluster around a page centroid (realistic RoPE/semantic key locality -> tight Ball radius!)
        float cent[128];
        for (int d = 0; d < 128; ++d) {
            cent[d] = is_salient ? ((d < 32) ? 0.9f : 0.0f) : ((d < 32) ? -0.7f : 0.0f);
        }
        for (int s = s_lo; s < s_hi; ++s) {
            h_ks[s] = is_salient ? (0.04f + 0.01f * fabsf(u_small(rng))) : (0.012f + 0.003f * fabsf(u_small(rng)));
            uint8_t* kp = h_k.data() + static_cast<size_t>(s) * 128;
            for (int d = 0; d < 128; ++d) {
                kp[d] = host_f32_to_e4m3(cent[d] + 0.15f * u_small(rng));
            }
        }
    }

    uint8_t *d_q = nullptr, *d_k = nullptr;
    float   *d_w = nullptr, *d_ks = nullptr, *d_scores = nullptr;
    __half2 *d_mm = nullptr;
    DosaPageBallBound *d_ball = nullptr;
    int32_t *d_out_ref = nullptr, *d_len_ref = nullptr;
    int32_t *d_out_sc  = nullptr, *d_len_sc  = nullptr;
    int32_t *d_out_tc  = nullptr, *d_len_tc  = nullptr;
    unsigned long long *d_pruned = nullptr;

    const int score_rows_f32 = 256;
    CHECK_CUDA(cudaMalloc(&d_q,      h_q.size()));
    CHECK_CUDA(cudaMalloc(&d_w,      h_w.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_k,      h_k.size()));
    CHECK_CUDA(cudaMalloc(&d_ks,     h_ks.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scores, static_cast<size_t>(score_rows_f32) * stride * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mm,     static_cast<size_t>(n_pages) * 128 * sizeof(__half2)));
    CHECK_CUDA(cudaMalloc(&d_ball,   static_cast<size_t>(n_pages) * sizeof(DosaPageBallBound)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, static_cast<size_t>(T) * topk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_len_ref, static_cast<size_t>(T) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_sc,  static_cast<size_t>(T) * topk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_len_sc,  static_cast<size_t>(T) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_tc,  static_cast<size_t>(T) * topk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_len_tc,  static_cast<size_t>(T) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pruned,  sizeof(unsigned long long)));

    CHECK_CUDA(cudaMemcpy(d_q,  h_q.data(),  h_q.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w,  h_w.data(),  h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k,  h_k.data(),  h_k.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));

    build_dosa_page_minmax_v12_test_kernel<<<n_pages, 128>>>(d_k, d_ks, d_mm, cur_end);
    launch_dosa_update_page_ball_bounds_v12(d_k, d_ks, d_ball, 0, cur_end, nullptr, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 1. Reference (QT128 u8, DoSA disabled)
    launch_dsa_indexer_u8_slab_v11_qt128(
        d_q, d_w, d_k, d_ks, d_scores, stride, score_rows_f32,
        pos_start, T, topk, nullptr, d_out_ref, d_len_ref, nullptr,
        nullptr, false, nullptr, nullptr, nullptr, 0);

    // 2. Box ∩ Ball Scalar Pre-Scan
    CHECK_CUDA(cudaMemset(d_pruned, 0, sizeof(unsigned long long)));
    launch_dsa_indexer_u8_slab_v11_qt128(
        d_q, d_w, d_k, d_ks, d_scores, stride, score_rows_f32,
        pos_start, T, topk, nullptr, d_out_sc, d_len_sc, nullptr,
        d_mm, true, nullptr, d_pruned, d_ball, /*tc_ball_scan_override=*/0);
    unsigned long long h_pruned_sc = 0;
    CHECK_CUDA(cudaMemcpy(&h_pruned_sc, d_pruned, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    // 3. Box ∩ Ball FP8 m16n8k32 TC Pre-Scan
    CHECK_CUDA(cudaMemset(d_pruned, 0, sizeof(unsigned long long)));
    launch_dsa_indexer_u8_slab_v11_qt128(
        d_q, d_w, d_k, d_ks, d_scores, stride, score_rows_f32,
        pos_start, T, topk, nullptr, d_out_tc, d_len_tc, nullptr,
        d_mm, true, nullptr, d_pruned, d_ball, /*tc_ball_scan_override=*/1);
    unsigned long long h_pruned_tc = 0;
    CHECK_CUDA(cudaMemcpy(&h_pruned_tc, d_pruned, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> h_out_ref(static_cast<size_t>(T) * topk), h_len_ref(T);
    std::vector<int32_t> h_out_sc(static_cast<size_t>(T) * topk),  h_len_sc(T);
    std::vector<int32_t> h_out_tc(static_cast<size_t>(T) * topk),  h_len_tc(T);
    CHECK_CUDA(cudaMemcpy(h_out_ref.data(), d_out_ref, h_out_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_len_ref.data(), d_len_ref, h_len_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_out_sc.data(),  d_out_sc,  h_out_sc.size()  * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_len_sc.data(),  d_len_sc,  h_len_sc.size()  * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_out_tc.data(),  d_out_tc,  h_out_tc.size()  * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_len_tc.data(),  d_len_tc,  h_len_tc.size()  * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int exact_sc = 0, sort_err_sc = 0;
    int exact_tc = 0, sort_err_tc = 0;
    const double rec_sc = compute_exact_topk_recall_v12(h_out_ref, h_len_ref, h_out_sc, h_len_sc, T, topk, exact_sc, sort_err_sc);
    const double rec_tc = compute_exact_topk_recall_v12(h_out_ref, h_len_ref, h_out_tc, h_len_tc, T, topk, exact_tc, sort_err_tc);

    // 4. Timing (ms/layer on GB10)
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    const int iters = (S >= 131072) ? 5 : 10;

    auto bench_mode = [&](bool dosa, int tc_ov) -> float {
        for (int i = 0; i < 2; ++i) {
            launch_dsa_indexer_u8_slab_v11_qt128(
                d_q, d_w, d_k, d_ks, d_scores, stride, score_rows_f32,
                pos_start, T, topk, nullptr, d_out_tc, d_len_tc, nullptr,
                dosa ? d_mm : nullptr, dosa, nullptr, nullptr, dosa ? d_ball : nullptr, tc_ov);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            launch_dsa_indexer_u8_slab_v11_qt128(
                d_q, d_w, d_k, d_ks, d_scores, stride, score_rows_f32,
                pos_start, T, topk, nullptr, d_out_tc, d_len_tc, nullptr,
                dosa ? d_mm : nullptr, dosa, nullptr, nullptr, dosa ? d_ball : nullptr, tc_ov);
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms / static_cast<float>(iters);
    };

    const float ms_ref = bench_mode(false, 0);
    const float ms_sc  = bench_mode(true,  0);
    const float ms_tc  = bench_mode(true,  1);

    const bool ok = (rec_sc >= 100.0 - 1e-9) && (rec_tc >= 100.0 - 1e-9) &&
                    (exact_sc == T) && (exact_tc == T) &&
                    (sort_err_sc == 0) && (sort_err_tc == 0);
    printf("  [S=%6d, T=%4d] recall: sc=%.4f%% (%d/%d) tc=%.4f%% (%d/%d) | pruned: sc=%llu tc=%llu | ref=%.3fms sc=%.3fms tc=%.3fms (%.2fx vs ref, %.2fx vs sc) %s\n",
           S, T, rec_sc, exact_sc, T, rec_tc, exact_tc, T,
           h_pruned_sc, h_pruned_tc,
           ms_ref, ms_sc, ms_tc,
           (ms_tc > 0.0f ? ms_ref / ms_tc : 0.0f),
           (ms_tc > 0.0f ? ms_sc  / ms_tc : 0.0f),
           ok ? "PASS" : "FAIL");

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_ks); cudaFree(d_scores);
    cudaFree(d_mm); cudaFree(d_ball);
    cudaFree(d_out_ref); cudaFree(d_len_ref);
    cudaFree(d_out_sc);  cudaFree(d_len_sc);
    cudaFree(d_out_tc);  cudaFree(d_len_tc);
    cudaFree(d_pruned);
    return ok;
}

bool run_suite_a_dosa_tc(std::mt19937& rng) {
    printf("\n=== Suite A: Box ∩ Ball DoSA++ FP8 m16n8k32 TC Pre-Scan ===\n");
    bool ok = true;
    ok &= run_dosa_tc_case(4096,  16384, rng);
    ok &= run_dosa_tc_case(4096,  32768, rng);
    ok &= run_dosa_tc_case(4096,  65536, rng);
    ok &= run_dosa_tc_case(4096, 131072, rng);
    return ok;
}

// ============================================================================
// Suite B: MoE Prefill W1 9-Bin LPT Dynamic Work-Stealing Parity & Timing
// ============================================================================
bool run_suite_b_w1_lpt(std::mt19937& rng) {
    printf("\n=== Suite B: MoE Prefill W1 9-Bin LPT Dynamic Work-Stealing ===\n");
    const int E      = 512;
    const int T      = 4096;
    const int TOP_K  = 10;
    const int P      = T * TOP_K;
    const int K_lat  = 768;
    const int N_mid  = 4096;
    const int BM     = 256;
    const int max_tiles = E + (P + BM - 1) / BM;

    // Zipfian routing distribution (alpha ~ 1.15): top hot experts get 500-2000 tokens, tail gets 1-20!
    std::vector<double> cdf(E);
    double sum_w = 0.0;
    for (int e = 0; e < E; ++e) {
        sum_w += 1.0 / std::pow(static_cast<double>(e + 1), 1.15);
        cdf[e] = sum_w;
    }
    for (int e = 0; e < E; ++e) cdf[e] /= sum_w;

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<float>  uw(0.05f, 0.25f);
    std::vector<int32_t> h_topk_ids(P);
    std::vector<float>   h_topk_w(P);
    for (int t = 0; t < T; ++t) {
        int chosen[10];
        for (int k = 0; k < TOP_K; ++k) {
            int e = 0;
            for (int tries = 0; tries < 64; ++tries) {
                double r = u01(rng);
                e = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), r) - cdf.begin());
                if (e >= E) e = E - 1;
                bool dup = false;
                for (int j = 0; j < k; ++j) if (chosen[j] == e) { dup = true; break; }
                if (!dup) break;
            }
            chosen[k] = e;
            h_topk_ids[t * TOP_K + k] = e;
            h_topk_w[t * TOP_K + k]   = uw(rng);
        }
    }

    // Random W1 MXFP4 slab [E, N_mid, K_lat/2], S1 [E, N_mid, K_lat/32], and BF16 latent A [T, K_lat]
    const size_t w1_bytes = static_cast<size_t>(E) * N_mid * (K_lat >> 1);
    const size_t s1_bytes = static_cast<size_t>(E) * N_mid * (K_lat >> 5);
    std::vector<uint8_t> h_w1(w1_bytes);
    std::vector<uint8_t> h_s1(s1_bytes);
    std::vector<__nv_bfloat16> h_A(static_cast<size_t>(T) * K_lat);

    std::uniform_int_distribution<int> u_byte(0, 255);
    std::uniform_int_distribution<int> u_exp(121, 128);
    for (size_t i = 0; i < w1_bytes; ++i) h_w1[i] = static_cast<uint8_t>(u_byte(rng));
    for (size_t i = 0; i < s1_bytes; ++i) h_s1[i] = static_cast<uint8_t>(u_exp(rng));
    fill_rand_bf16(h_A, rng, -1.0f, 1.0f);

    uint8_t *d_W1 = nullptr, *d_S1 = nullptr;
    __nv_bfloat16 *d_A_bf16 = nullptr;
    uint8_t *d_A_fp4 = nullptr, *d_SA = nullptr;
    int32_t *d_topk_ids = nullptr, *d_offsets = nullptr, *d_sorted_tok = nullptr;
    float   *d_topk_w = nullptr, *d_sorted_w = nullptr;
    uint32_t *d_tile_offsets = nullptr, *d_num_tiles = nullptr;
    MoeWsTileMetaV10 *d_tiles = nullptr;
    uint8_t *d_H_ref = nullptr, *d_SH_ref = nullptr;
    uint8_t *d_H_lpt = nullptr, *d_SH_lpt = nullptr;
    uint32_t *d_mask_ref = nullptr, *d_mask_lpt = nullptr;

    const size_t h_bytes  = static_cast<size_t>(P) * (N_mid >> 1);
    const size_t sh_bytes = static_cast<size_t>(P) * (N_mid >> 5);

    CHECK_CUDA(cudaMalloc(&d_W1,           w1_bytes));
    CHECK_CUDA(cudaMalloc(&d_S1,           s1_bytes));
    CHECK_CUDA(cudaMalloc(&d_A_bf16,       h_A.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_A_fp4,        static_cast<size_t>(T) * (K_lat >> 1)));
    CHECK_CUDA(cudaMalloc(&d_SA,           static_cast<size_t>(T) * (K_lat >> 5)));
    CHECK_CUDA(cudaMalloc(&d_topk_ids,     static_cast<size_t>(P) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_w,       static_cast<size_t>(P) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_offsets,      static_cast<size_t>(E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tile_offsets, static_cast<size_t>(E + 1) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sorted_tok,   static_cast<size_t>(P) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sorted_w,     static_cast<size_t>(P) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tiles,        static_cast<size_t>(max_tiles) * sizeof(MoeWsTileMetaV10)));
    CHECK_CUDA(cudaMalloc(&d_num_tiles,    sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_H_ref,        h_bytes));
    CHECK_CUDA(cudaMalloc(&d_SH_ref,       sh_bytes));
    CHECK_CUDA(cudaMalloc(&d_H_lpt,        h_bytes));
    CHECK_CUDA(cudaMalloc(&d_SH_lpt,       sh_bytes));
    CHECK_CUDA(cudaMalloc(&d_mask_ref,     static_cast<size_t>(max_tiles) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_mask_lpt,     static_cast<size_t>(max_tiles) * sizeof(uint32_t)));

    CHECK_CUDA(cudaMemcpy(d_W1,       h_w1.data(),       w1_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_S1,       h_s1.data(),       s1_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_A_bf16,   h_A.data(),        h_A.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk_ids, h_topk_ids.data(), static_cast<size_t>(P) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk_w,   h_topk_w.data(),   static_cast<size_t>(P) * sizeof(float), cudaMemcpyHostToDevice));

    launch_moe_build_ws_tiles_v106(
        d_topk_ids, d_topk_w, d_offsets, d_sorted_tok, d_sorted_w,
        d_tiles, d_num_tiles, T, TOP_K, E, BM, nullptr, d_tile_offsets);
    launch_quant_bf16_to_mxfp4_v8(d_A_bf16, d_A_fp4, d_SA, T, K_lat, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    bool all_ok = true;
    const int wave_sizes[] = {512, 8};
    for (int wave_e : wave_sizes) {
        const bool ws_l2 = (wave_e < E);
        CHECK_CUDA(cudaMemset(d_H_ref,    0, h_bytes));
        CHECK_CUDA(cudaMemset(d_SH_ref,   0, sh_bytes));
        CHECK_CUDA(cudaMemset(d_H_lpt,    0, h_bytes));
        CHECK_CUDA(cudaMemset(d_SH_lpt,   0, sh_bytes));
        CHECK_CUDA(cudaMemset(d_mask_ref, 0, static_cast<size_t>(max_tiles) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_mask_lpt, 0, static_cast<size_t>(max_tiles) * sizeof(uint32_t)));

        auto run_waves = [&](uint8_t* d_H, uint8_t* d_SH, uint32_t* d_mask, int lpt_ov) {
            for (int e0 = 0; e0 < E; e0 += wave_e) {
                const int e1 = std::min(E, e0 + wave_e);
                launch_moe_prefill_w1_omma_ws_v10(
                    d_W1, nullptr, d_S1, d_tiles, d_num_tiles,
                    d_sorted_tok, d_sorted_w, d_A_fp4, d_SA, nullptr, nullptr,
                    d_H, d_SH, d_mask,
                    E, N_mid, K_lat, max_tiles, 16.0f, false, nullptr,
                    e0, e1, ws_l2, 0,
                    ws_l2 ? d_offsets : nullptr,
                    ws_l2 ? d_tile_offsets : nullptr,
                    lpt_ov);
            }
        };

        run_waves(d_H_ref, d_SH_ref, d_mask_ref, 0);
        run_waves(d_H_lpt, d_SH_lpt, d_mask_lpt, 1);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Compare bit-exact parity: for ws_l2, final wave lives at offset 0 of d_H, AND full d_mask covers all tiles!
        std::vector<uint8_t> h_Href(h_bytes), h_Hlpt(h_bytes);
        std::vector<uint8_t> h_SHref(sh_bytes), h_SHlpt(sh_bytes);
        std::vector<uint32_t> h_mref(max_tiles), h_mlpt(max_tiles);
        CHECK_CUDA(cudaMemcpy(h_Href.data(),  d_H_ref,    h_bytes,  cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_Hlpt.data(),  d_H_lpt,    h_bytes,  cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_SHref.data(), d_SH_ref,   sh_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_SHlpt.data(), d_SH_lpt,   sh_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_mref.data(),  d_mask_ref, static_cast<size_t>(max_tiles) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_mlpt.data(),  d_mask_lpt, static_cast<size_t>(max_tiles) * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        size_t diff_h = 0, diff_sh = 0, diff_m = 0;
        for (size_t i = 0; i < h_bytes;  ++i) if (h_Href[i]  != h_Hlpt[i])  ++diff_h;
        for (size_t i = 0; i < sh_bytes; ++i) if (h_SHref[i] != h_SHlpt[i]) ++diff_sh;
        for (int    i = 0; i < max_tiles; ++i) if (h_mref[i] != h_mlpt[i])  ++diff_m;

        // Timing benchmark
        const int iters = 10;
        for (int i = 0; i < 3; ++i) run_waves(d_H_ref, d_SH_ref, d_mask_ref, 0);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) run_waves(d_H_ref, d_SH_ref, d_mask_ref, 0);
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_static = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_static, ev0, ev1));
        ms_static /= static_cast<float>(iters);

        for (int i = 0; i < 3; ++i) run_waves(d_H_lpt, d_SH_lpt, d_mask_lpt, 1);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) run_waves(d_H_lpt, d_SH_lpt, d_mask_lpt, 1);
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_lpt = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_lpt, ev0, ev1));
        ms_lpt /= static_cast<float>(iters);

        const bool ok = (diff_h == 0u) && (diff_sh == 0u) && (diff_m == 0u);
        printf("  [T=%d Zipfian, wave_e=%3d] diff: H=%zu SH=%zu mask=%zu (0.00e+00) | static=%.3fms lpt=%.3fms (%.2fx, 28L: %.1f->%.1fms) %s\n",
               T, wave_e, diff_h, diff_sh, diff_m,
               ms_static, ms_lpt, (ms_lpt > 0.0f ? ms_static / ms_lpt : 0.0f),
               ms_static * 28.0f, ms_lpt * 28.0f, ok ? "PASS" : "FAIL");
        all_ok &= ok;
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_W1); cudaFree(d_S1); cudaFree(d_A_bf16); cudaFree(d_A_fp4); cudaFree(d_SA);
    cudaFree(d_topk_ids); cudaFree(d_topk_w); cudaFree(d_offsets); cudaFree(d_tile_offsets);
    cudaFree(d_sorted_tok); cudaFree(d_sorted_w); cudaFree(d_tiles); cudaFree(d_num_tiles);
    cudaFree(d_H_ref); cudaFree(d_SH_ref); cudaFree(d_H_lpt); cudaFree(d_SH_lpt);
    cudaFree(d_mask_ref); cudaFree(d_mask_lpt);
    return all_ok;
}

// ============================================================================
// Suite C: CHUNK_T=32 (L=96) FP8 m16n8k32 Cluster-2 WY Parity & GB10 Timing
// ============================================================================
static constexpr int kHHeads     = 24;
static constexpr int kDQK        = 128;
static constexpr int kDV         = 64;
static constexpr int kPHH        = 3;
static constexpr int kQkvzStride = 18432;
static constexpr int kAbStride   = 96;
static constexpr size_t kSElems  = kHHeads * kDV * kDQK;
static constexpr size_t kCqElems = kHHeads * 3 * kDQK;
static constexpr size_t kCkElems = kHHeads * 3 * kPHH * kDQK;
static constexpr size_t kCvElems = kHHeads * 3 * kPHH * kDV;

struct GdpWeightsDevV12 {
    __nv_bfloat16 *q_conv_w = nullptr, *k_conv_w = nullptr, *v_conv_w = nullptr;
    __nv_bfloat16 *A_log = nullptr, *dt_bias = nullptr, *o_norm_w = nullptr;

    void alloc_init(std::mt19937& rng) {
        std::vector<__nv_bfloat16> h_qc(kHHeads * kDQK * 4);
        std::vector<__nv_bfloat16> h_kc(kHHeads * kPHH * kDQK * 4);
        std::vector<__nv_bfloat16> h_vc(kHHeads * kPHH * kDV * 4);
        std::vector<__nv_bfloat16> h_A(kHHeads), h_dt(kHHeads), h_on(kHHeads * kDV);
        fill_rand_bf16(h_qc, rng, -0.35f, 0.35f);
        fill_rand_bf16(h_kc, rng, -0.35f, 0.35f);
        fill_rand_bf16(h_vc, rng, -0.35f, 0.35f);
        fill_rand_bf16(h_A,  rng, -2.5f, -0.5f);
        fill_rand_bf16(h_dt, rng, -1.5f,  0.5f);
        fill_rand_bf16(h_on, rng,  0.5f,  1.5f);

        CHECK_CUDA(cudaMalloc(&q_conv_w, h_qc.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&k_conv_w, h_kc.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&v_conv_w, h_vc.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&A_log,    h_A.size()  * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dt_bias,  h_dt.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&o_norm_w, h_on.size() * sizeof(__nv_bfloat16)));

        CHECK_CUDA(cudaMemcpy(q_conv_w, h_qc.data(), h_qc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(k_conv_w, h_kc.data(), h_kc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(v_conv_w, h_vc.data(), h_vc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(A_log,    h_A.data(),  h_A.size()  * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dt_bias,  h_dt.data(), h_dt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(o_norm_w, h_on.data(), h_on.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }

    void free_all() {
        cudaFree(q_conv_w); cudaFree(k_conv_w); cudaFree(v_conv_w);
        cudaFree(A_log); cudaFree(dt_bias); cudaFree(o_norm_w);
    }
};

struct GdpStateDevV12 {
    float*         S  = nullptr;
    __nv_bfloat16* cq = nullptr;
    __nv_bfloat16* ck = nullptr;
    __nv_bfloat16* cv = nullptr;

    void alloc() {
        CHECK_CUDA(cudaMalloc(&S,  kSElems  * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&cq, kCqElems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&ck, kCkElems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&cv, kCvElems * sizeof(__nv_bfloat16)));
    }
    void upload(const std::vector<float>& hS,
                const std::vector<__nv_bfloat16>& hcq,
                const std::vector<__nv_bfloat16>& hck,
                const std::vector<__nv_bfloat16>& hcv) {
        CHECK_CUDA(cudaMemcpy(S,  hS.data(),  kSElems  * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(cq, hcq.data(), kCqElems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ck, hck.data(), kCkElems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(cv, hcv.data(), kCvElems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    void download(std::vector<float>& hS,
                  std::vector<__nv_bfloat16>& hcq,
                  std::vector<__nv_bfloat16>& hck,
                  std::vector<__nv_bfloat16>& hcv) const {
        hS.resize(kSElems); hcq.resize(kCqElems); hck.resize(kCkElems); hcv.resize(kCvElems);
        CHECK_CUDA(cudaMemcpy(hS.data(),  S,  kSElems  * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcq.data(), cq, kCqElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hck.data(), ck, kCkElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcv.data(), cv, kCvElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    }
    void free_all() {
        cudaFree(S); cudaFree(cq); cudaFree(ck); cudaFree(cv);
    }
};

bool run_suite_c_gdp_fp8_t32(std::mt19937& rng) {
    printf("\n=== Suite C: CHUNK_T=32 (L=96) FP8 m16n8k32 Cluster-2 WY vs v8 Ring & v11 Cluster-2 ===\n");
    GdpWeightsDevV12 w;
    w.alloc_init(rng);

    std::vector<float> hS0(kSElems);
    std::vector<__nv_bfloat16> hcq0(kCqElems), hck0(kCkElems), hcv0(kCvElems);
    fill_rand_f32(hS0, rng, -0.30f, 0.30f);
    fill_rand_bf16(hcq0, rng, -0.50f, 0.50f);
    fill_rand_bf16(hck0, rng, -0.50f, 0.50f);
    fill_rand_bf16(hcv0, rng, -0.50f, 0.50f);

    GdpStateDevV12 st_v8, st_c2, st_fp8;
    st_v8.alloc();
    st_c2.alloc();
    st_fp8.alloc();

    const int max_T = 8192;
    std::vector<__nv_bfloat16> h_qkvz(static_cast<size_t>(max_T) * kQkvzStride);
    std::vector<__nv_bfloat16> h_ab(static_cast<size_t>(max_T) * kAbStride);
    fill_rand_bf16(h_qkvz, rng, -0.75f, 0.75f);
    fill_rand_bf16(h_ab,   rng, -1.50f, 1.50f);

    __nv_bfloat16 *d_qkvz = nullptr, *d_ab = nullptr;
    __nv_bfloat16 *d_y_v8 = nullptr, *d_y_c2 = nullptr, *d_y_fp8 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qkvz,  h_qkvz.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ab,    h_ab.size()   * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_v8,  static_cast<size_t>(max_T) * kHHeads * kDV * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_c2,  static_cast<size_t>(max_T) * kHHeads * kDV * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_fp8, static_cast<size_t>(max_T) * kHHeads * kDV * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ab,   h_ab.data(),   h_ab.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    bool all_ok = true;
    const int test_Ts[] = {10, 25, 32, 64, 512, 1000, 4096, 8192};
    for (int T : test_Ts) {
        const size_t y_elems = static_cast<size_t>(T) * kHHeads * kDV;
        CHECK_CUDA(cudaMemset(d_y_v8,  0, y_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_y_c2,  0, y_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_y_fp8, 0, y_elems * sizeof(__nv_bfloat16)));

        st_v8.upload(hS0, hcq0, hck0, hcv0);
        CHECK_CUDA(launch_gdp_prefill_96cta_wy(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_v8.S, st_v8.cq, st_v8.ck, st_v8.cv, d_y_v8,
            T, true, nullptr, kQkvzStride, kAbStride));

        st_c2.upload(hS0, hcq0, hck0, hcv0);
        CHECK_CUDA(launch_gdp_prefill_cluster2_v11(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_c2.S, st_c2.cq, st_c2.ck, st_c2.cv, d_y_c2,
            T, true, nullptr, kQkvzStride, kAbStride));

        st_fp8.upload(hS0, hcq0, hck0, hcv0);
        CHECK_CUDA(launch_gdp_prefill_cluster2_fp8_t32_v12(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_fp8.S, st_fp8.cq, st_fp8.ck, st_fp8.cv, d_y_fp8,
            T, true, nullptr, kQkvzStride, kAbStride));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_v8(y_elems), hy_c2(y_elems), hy_fp8(y_elems);
        CHECK_CUDA(cudaMemcpy(hy_v8.data(),  d_y_v8,  y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hy_c2.data(),  d_y_c2,  y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hy_fp8.data(), d_y_fp8, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        std::vector<float> hS_v8, hS_fp8;
        std::vector<__nv_bfloat16> hcq_v8, hck_v8, hcv_v8, hcq_fp8, hck_fp8, hcv_fp8;
        st_v8.download(hS_v8, hcq_v8, hck_v8, hcv_v8);
        st_fp8.download(hS_fp8, hcq_fp8, hck_fp8, hcv_fp8);

        const VecMetrics ey_v8 = compare_bf16_vec(hy_v8, hy_fp8);
        const VecMetrics ey_c2 = compare_bf16_vec(hy_c2, hy_fp8);
        const VecMetrics eS_v8 = compare_f32_vec(hS_v8, hS_fp8);
        const float econv = fmaxf(compare_bf16_vec(hcq_v8, hcq_fp8).max_abs,
                            fmaxf(compare_bf16_vec(hck_v8, hck_fp8).max_abs,
                                  compare_bf16_vec(hcv_v8, hcv_fp8).max_abs));

        float ms_v8 = 0.0f, ms_c2 = 0.0f, ms_fp8 = 0.0f;
        if (T == 4096 || T == 8192) {
            const int iters = 10;
            auto bench_fn = [&](auto fn) -> float {
                for (int i = 0; i < 3; ++i) fn();
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaEventRecord(ev0));
                for (int i = 0; i < iters; ++i) fn();
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                return ms / static_cast<float>(iters);
            };
            ms_v8 = bench_fn([&]() {
                CHECK_CUDA(launch_gdp_prefill_96cta_wy(
                    d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                    st_v8.S, st_v8.cq, st_v8.ck, st_v8.cv, d_y_v8,
                    T, true, nullptr, kQkvzStride, kAbStride));
            });
            ms_c2 = bench_fn([&]() {
                CHECK_CUDA(launch_gdp_prefill_cluster2_v11(
                    d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                    st_c2.S, st_c2.cq, st_c2.ck, st_c2.cv, d_y_c2,
                    T, true, nullptr, kQkvzStride, kAbStride));
            });
            ms_fp8 = bench_fn([&]() {
                CHECK_CUDA(launch_gdp_prefill_cluster2_fp8_t32_v12(
                    d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                    st_fp8.S, st_fp8.cq, st_fp8.ck, st_fp8.cv, d_y_fp8,
                    T, true, nullptr, kQkvzStride, kAbStride));
            });
        }

        const bool ok = (ey_v8.cos_sim > 0.9995) && (ey_c2.cos_sim > 0.9995) &&
                        (eS_v8.cos_sim > 0.9995) && (ey_v8.rel_l2 < 3.5e-2f) &&
                        (econv == 0.0f);
        if (T == 4096 || T == 8192) {
            printf("  [T=%5d] y(v8): rl2=%.2e cos=%.6f max=%.2e | S: rl2=%.2e cos=%.6f | v8=%.3fms c2=%.3fms fp8_t32=%.3fms (%.2fx vs v8, %.2fx vs c2, 32L=%.1fms) %s\n",
                   T, ey_v8.rel_l2, ey_v8.cos_sim, ey_v8.max_abs,
                   eS_v8.rel_l2, eS_v8.cos_sim,
                   ms_v8, ms_c2, ms_fp8,
                   (ms_fp8 > 0.0f ? ms_v8 / ms_fp8 : 0.0f),
                   (ms_fp8 > 0.0f ? ms_c2 / ms_fp8 : 0.0f),
                   ms_fp8 * 32.0f, ok ? "PASS" : "FAIL");
        } else {
            printf("  [T=%5d] y(v8): rl2=%.2e cos=%.6f max=%.2e | S: rl2=%.2e cos=%.6f | conv=%.1e %s\n",
                   T, ey_v8.rel_l2, ey_v8.cos_sim, ey_v8.max_abs,
                   eS_v8.rel_l2, eS_v8.cos_sim, econv, ok ? "PASS" : "FAIL");
        }
        all_ok &= ok;
    }

    {
        __half* d_S_snap = nullptr;
        CHECK_CUDA(cudaMalloc(&d_S_snap, kSElems * sizeof(__half)));

        st_fp8.upload(hS0, hcq0, hck0, hcv0);
        const cudaError_t snap_bad = launch_gdp_prefill_cluster2_fp8_t32_v12(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_fp8.S, st_fp8.cq, st_fp8.ck, st_fp8.cv, d_y_fp8,
            100, true, nullptr, kQkvzStride, kAbStride, 37, d_S_snap);
        if (snap_bad != cudaErrorInvalidValue) {
            printf("  [FAIL] non-32-aligned V12 T32 snapshot snap_at_tok=37: got err=%d (%s)\n",
                   static_cast<int>(snap_bad), cudaGetErrorString(snap_bad));
            all_ok = false;
        } else {
            printf("  [PASS] V12 T32 rejects non-32-aligned snap_at_tok=37 (cudaErrorInvalidValue)\n");
        }

        st_fp8.upload(hS0, hcq0, hck0, hcv0);
        const cudaError_t snap_good = launch_gdp_prefill_cluster2_fp8_t32_v12(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_fp8.S, st_fp8.cq, st_fp8.ck, st_fp8.cv, d_y_fp8,
            100, true, nullptr, kQkvzStride, kAbStride, 64, d_S_snap);
        if (snap_good != cudaSuccess) {
            printf("  [FAIL] 32-aligned V12 T32 snapshot snap_at_tok=64: got err=%d (%s)\n",
                   static_cast<int>(snap_good), cudaGetErrorString(snap_good));
            all_ok = false;
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        const cudaError_t hi_bad = launch_gdp_prefill_cluster2_fp8_t32_v12(
            d_qkvz, nullptr, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_fp8.S, st_fp8.cq, st_fp8.ck, st_fp8.cv, d_y_fp8,
            64, true, nullptr, kQkvzStride, kAbStride, -1, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, false,
            d_qkvz, 9216);
        if (hi_bad != cudaErrorInvalidValue) {
            printf("  [FAIL] qkvz_hi with ab==nullptr: got err=%d (%s)\n",
                   static_cast<int>(hi_bad), cudaGetErrorString(hi_bad));
            all_ok = false;
        } else {
            printf("  [PASS] V12 T32 rejects qkvz_hi with ab==nullptr (cudaErrorInvalidValue)\n");
        }
        cudaFree(d_S_snap);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_qkvz); cudaFree(d_ab);
    cudaFree(d_y_v8); cudaFree(d_y_c2); cudaFree(d_y_fp8);
    st_v8.free_all(); st_c2.free_all(); st_fp8.free_all();
    w.free_all();
    return all_ok;
}

} // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    printf("spark.cu v12 Wave 4C Prefill Kernels Parity & Timing Benchmark\n");
    printf("Device: %s (SM %d.%d, %d SMs, %.1f KiB max opt-in SMEM)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           static_cast<double>(prop.sharedMemPerBlockOptin) / 1024.0);

    std::mt19937 rng(20261229u);
    bool ok_a = run_suite_a_dosa_tc(rng);
    bool ok_b = run_suite_b_w1_lpt(rng);
    bool ok_c = run_suite_c_gdp_fp8_t32(rng);

    printf("\nSummary: SuiteA(DoSA-TC)=%s  SuiteB(W1-LPT)=%s  SuiteC(GDP-FP8-T32)=%s\n",
           ok_a ? "PASS" : "FAIL", ok_b ? "PASS" : "FAIL", ok_c ? "PASS" : "FAIL");
    return (ok_a && ok_b && ok_c) ? 0 : 1;
}
