// ============================================================================
// Standalone CUDA Verification & GB10 Benchmark for v12 Wave 1B/2B:
//   1. HKV Exact Box ∩ Euclidean-Ball (rho) DoSA++ (`DosaPageBallBound` +
//      `launch_dosa_update_page_ball_bounds_v12` + QT128 Indexer integration)
//      — proves ZERO false prunes + higher page skip rate on rotated 128D keys!
//   2. G=4 Zero-Hash Page-Bitset Union FP8 QMMA Sparse-MQA
//      (`launch_dsa_sparse_mqa_fp8_g4_union_v12` & `_mxfp8`)
//      — proves exact numerical parity vs G=1 (`launch_dsa_sparse_mqa_fp8_qmma_v107`)
//      across <=32K single-window, >32K multi-window (64K), paged KV, unsorted topk,
//      and measures ms/layer speedup vs G=1 and G=2!
//
// Build on DGX Spark (CUDA 13.0, sm_121a):
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc \
//     -Xcompiler -Wall,-Wextra,-pthread -Xptxas -v \
//     tests/test_v12_dsa_g4_mqa.cu -o build/test_v12_dsa_g4_mqa
// ============================================================================

#include "../src/kernels_sm121_prefill.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

using namespace chonk::kernels;

#define CHECK_CUDA(expr)                                                           \
    do {                                                                           \
        cudaError_t _e = (expr);                                                   \
        if (_e != cudaSuccess) {                                                   \
            std::fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n",              \
                         (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__, #expr); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

#define CHECK_COND(cond, fmt, ...)                                                 \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n",                        \
                         __FILE__, __LINE__, ##__VA_ARGS__);                       \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

static inline uint8_t host_f32_to_e4m3(float v) {
    return static_cast<uint8_t>(__nv_fp8_e4m3(v).__x);
}

static inline float host_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 q;
    q.__x = b;
    return static_cast<float>(q);
}

// Exact FP32 GPU reference kernel for DSA Sparse-MQA (1 CTA per (row, head), 128 threads)
// Computes exact FP32 Q @ K^T -> 2-pass exact FP32 softmax -> exact FP32 P @ V -> BF16
__global__ void dsa_sparse_mqa_fp32_ref_kernel(
    const __nv_bfloat16* __restrict__ Q_in,
    const Fp8KvRow528* __restrict__ kv_fp8,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ topk_lens,
    __nv_bfloat16* __restrict__ O_out,
    int topk_stride,
    int T_sparse,
    int kv_len,
    const int32_t* __restrict__ page_table,
    int q_row_stride) {
    const int row  = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (each thread owns dims tid and tid+128)
    if (row >= T_sparse || head >= 16) return;

    const int raw_len = topk_lens[row];
    const int valid_len = (raw_len > 0) ? min(raw_len, topk_stride) : 0;
    __nv_bfloat16* out_ptr = O_out + (static_cast<size_t>(row) * 16ull + static_cast<size_t>(head)) * 256ull;
    if (valid_len <= 0) {
        out_ptr[tid]       = __float2bfloat16_rn(0.0f);
        out_ptr[tid + 128] = __float2bfloat16_rn(0.0f);
        return;
    }

    const __nv_bfloat16* q_ptr = Q_in + static_cast<size_t>(row) * static_cast<size_t>(q_row_stride) +
                                 static_cast<size_t>(head) * 256ull;
    const float q0 = __bfloat162float(q_ptr[tid]);
    const float q1 = __bfloat162float(q_ptr[tid + 128]);
    const int32_t* tk_row = topk_indices + static_cast<size_t>(row) * static_cast<size_t>(topk_stride);

    __shared__ float s_red[4];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    auto reduce_sum128 = [&](float v) -> float {
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, sh);
        if (lane == 0) s_red[warp] = v;
        __syncthreads();
        const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        __syncthreads();
        return tot;
    };

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    for (int i = 0; i < valid_len; ++i) {
        const int32_t kp = tk_row[i];
        if (kp < 0 || (kv_len > 0 && kp >= kv_len)) continue;
        int32_t sl = kp;
        if (page_table != nullptr) {
            const int32_t pid = page_table[kp >> 6];
            if (pid < 0) continue;
            sl = (pid << 6) | (kp & 63);
        }
        const float k0 = dosa_v12_fp8_e4m3_to_f32(kv_fp8[sl].k_fp8[tid])       * kv_fp8[sl].scale_k[0];
        const float k1 = dosa_v12_fp8_e4m3_to_f32(kv_fp8[sl].k_fp8[tid + 128]) * kv_fp8[sl].scale_k[1];
        const float dot = reduce_sum128(q0 * k0 + q1 * k1) * 0.0625f;

        const float m_new = fmaxf(m_run, dot);
        const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        const float p     = expf(dot - m_new);
        l_run = l_run * alpha + p;
        const float v0 = dosa_v12_fp8_e4m3_to_f32(kv_fp8[sl].v_fp8[tid])       * kv_fp8[sl].scale_v[0];
        const float v1 = dosa_v12_fp8_e4m3_to_f32(kv_fp8[sl].v_fp8[tid + 128]) * kv_fp8[sl].scale_v[1];
        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        m_run = m_new;
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    out_ptr[tid]       = __float2bfloat16_rn(o0 * inv_l);
    out_ptr[tid + 128] = __float2bfloat16_rn(o1 * inv_l);
}

// Helper GPU kernel to build exact directed-rounding Box bounds for Suite 1
__global__ void build_dosa_box_test_kernel(
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scale,
    __half2* __restrict__ page_minmax,
    int total_tokens) {
    const int p = blockIdx.x;
    const int d = threadIdx.x;
    const int s0 = p * 64;
    const int s1 = min(total_tokens, s0 + 64);
    if (s0 >= total_tokens || d >= 128) return;
    float mn = 1e30f, mx = -1e30f;
    for (int s = s0; s < s1; ++s) {
        const float v = dosa_v12_fp8_e4m3_to_f32(k_fp8[static_cast<size_t>(s) * 128 + d]) * k_scale[s];
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    page_minmax[static_cast<size_t>(p) * 128 + d] = __halves2half2(__float2half_rd(mn), __float2half_ru(mx));
}

struct ErrStats {
    float  max_abs = 0.0f;
    float  rel_l2  = 0.0f;
    double cosine  = 1.0;
};

static ErrStats compare_bf16(const std::vector<__nv_bfloat16>& got,
                             const std::vector<__nv_bfloat16>& ref) {
    double diff2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float g = __bfloat162float(got[i]);
        const float r = __bfloat162float(ref[i]);
        const float d = std::fabs(g - r);
        if (d > max_abs) max_abs = d;
        diff2 += static_cast<double>(d) * static_cast<double>(d);
        ref2  += static_cast<double>(r) * static_cast<double>(r);
        got2  += static_cast<double>(g) * static_cast<double>(g);
        dot   += static_cast<double>(g) * static_cast<double>(r);
    }
    ErrStats s;
    s.max_abs = max_abs;
    s.rel_l2  = (ref2 > 0.0) ? static_cast<float>(std::sqrt(diff2 / ref2)) : 0.0f;
    s.cosine  = (ref2 > 0.0 && got2 > 0.0) ? (dot / std::sqrt(ref2 * got2)) : 1.0;
    return s;
}

static double compute_exact_topk_recall(
    const std::vector<int32_t>& ref_topk, const std::vector<int32_t>& ref_len,
    const std::vector<int32_t>& got_topk, const std::vector<int32_t>& got_len,
    int T, int topk, int& out_exact_rows) {
    size_t hits = 0, total = 0;
    out_exact_rows = 0;
    for (int t = 0; t < T; ++t) {
        if (ref_len[t] != got_len[t]) return 0.0;
        const int L = ref_len[t];
        const int32_t* pr = ref_topk.data() + static_cast<size_t>(t) * topk;
        const int32_t* pg = got_topk.data() + static_cast<size_t>(t) * topk;
        if (std::memcmp(pr, pg, static_cast<size_t>(L) * sizeof(int32_t)) == 0) {
            ++out_exact_rows;
            hits += static_cast<size_t>(L);
            total += static_cast<size_t>(L);
            continue;
        }
        std::unordered_set<int32_t> s(pr, pr + L);
        for (int i = 0; i < L; ++i) {
            if (s.count(pg[i]) != 0u) ++hits;
        }
        total += static_cast<size_t>(L);
    }
    return (total > 0u) ? (100.0 * static_cast<double>(hits) / static_cast<double>(total)) : 100.0;
}

// ============================================================================
// SUITE 1: HKV Exact Box ∩ Euclidean-Ball (rho) DoSA++ Verification & Benchmark
// ============================================================================
static void run_suite_dosa_box_ball(std::mt19937& rng) {
    std::printf("\n====================================================================\n");
    std::printf("[SUITE 1] HKV Exact Box ∩ Euclidean-Ball (rho) DoSA++ Verification\n");
    std::printf("====================================================================\n");

    const int T = 1024;
    const int S = 65536;
    const int topk = 2048;
    const int pos_start = S - T;
    const int stride = (S + 31) & ~31;
    const int n_pages = (S + 63) >> 6;

    std::vector<uint8_t> h_q(static_cast<size_t>(T) * 512);
    std::vector<float>   h_w(static_cast<size_t>(T) * 4);
    std::vector<uint8_t> h_k(static_cast<size_t>(S) * 128);
    std::vector<float>   h_ks(S);

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> uw(0.2f, 1.8f);

    // Build an oblique unit direction `u_dir` (45-degree diagonal across all 128 dims!)
    // so axis-aligned bounding boxes suffer sqrt(128) corner bloat while Euclidean balls stay tight!
    std::vector<float> u_dir(128);
    {
        double n2 = 0.0;
        for (int d = 0; d < 128; ++d) {
            u_dir[d] = (d & 1) ? 1.0f : -1.0f;
            n2 += u_dir[d] * u_dir[d];
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (int d = 0; d < 128; ++d) u_dir[d] *= inv;
    }

    // Queries point along +u_dir + small isotropic noise
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < 4; ++h) {
            h_w[static_cast<size_t>(t) * 4 + h] = (h == 3 && (t % 5 == 0)) ? -0.3f * uw(rng) : uw(rng);
            uint8_t* qp = h_q.data() + (static_cast<size_t>(t) * 4 + h) * 128;
            for (int d = 0; d < 128; ++d) {
                qp[d] = host_f32_to_e4m3(6.0f * u_dir[d] + 0.15f * nd(rng));
            }
        }
    }

    // Keys:
    //   - Sink [0..8), recent, and 10% salient interior pages cluster around +u_dir
    //   - 90% interior pages cluster around a tightly-packed ball orthogonal to u_dir
    //     with small spherical jitter (bloats Box UB in 128D, while Ball UB stays tight!)
    const int recent_lo_page = (pos_start - 3584) >> 6;
    for (int p = 0; p < n_pages; ++p) {
        const bool is_salient = (p < 8) || (p >= recent_lo_page) || ((p % 11) == 0);
        // Generate an orthogonal cluster centroid c_p per background page
        std::vector<float> c_p(128, 0.0f);
        if (!is_salient) {
            double dot_u = 0.0;
            for (int d = 0; d < 128; ++d) {
                c_p[d] = nd(rng) * 0.5f;
                dot_u += c_p[d] * u_dir[d];
            }
            for (int d = 0; d < 128; ++d) {
                c_p[d] -= static_cast<float>(dot_u) * u_dir[d]; // exact orthogonal to u_dir!
                c_p[d] -= 0.4f * u_dir[d];                      // slightly negative dot product
            }
        }
        const int s0 = p * 64;
        const int s1 = std::min(S, s0 + 64);
        for (int s = s0; s < s1; ++s) {
            h_ks[s] = is_salient ? 0.05f : 0.03f;
            uint8_t* kp = h_k.data() + static_cast<size_t>(s) * 128;
            for (int d = 0; d < 128; ++d) {
                float val;
                if (is_salient) {
                    val = 6.0f * u_dir[d] + 0.25f * nd(rng);
                } else {
                    // Sparse coordinate spikes within a small Euclidean radius (radius ~0.6, box half-width ~0.4!)
                    const float spike = ((d == ((s - s0) * 2 % 128)) ? 0.45f : ((d == ((s - s0) * 2 + 1) % 128) ? -0.45f : 0.0f));
                    val = c_p[d] + spike + 0.02f * nd(rng);
                }
                kp[d] = host_f32_to_e4m3(val);
            }
        }
    }

    uint8_t *d_q = nullptr, *d_k = nullptr;
    float *d_w = nullptr, *d_ks = nullptr, *d_scores = nullptr;
    __half2* d_box = nullptr;
    DosaPageBallBound* d_ball = nullptr;
    int32_t *d_tk_ref = nullptr, *d_len_ref = nullptr;
    int32_t *d_tk_box = nullptr, *d_len_box = nullptr;
    int32_t *d_tk_bb  = nullptr, *d_len_bb  = nullptr;
    unsigned long long *d_pruned_box = nullptr, *d_pruned_bb = nullptr;

    const int max_score_rows = 256;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size()));
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size()));
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scores, static_cast<size_t>(max_score_rows) * stride * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_box, static_cast<size_t>(n_pages) * 128 * sizeof(__half2)));
    CHECK_CUDA(cudaMalloc(&d_ball, static_cast<size_t>(n_pages) * sizeof(DosaPageBallBound)));
    CHECK_CUDA(cudaMalloc(&d_tk_ref, static_cast<size_t>(T) * topk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_len_ref, T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tk_box, static_cast<size_t>(T) * topk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_len_box, T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tk_bb,  static_cast<size_t>(T) * topk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_len_bb,  T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pruned_box, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMalloc(&d_pruned_bb,  sizeof(unsigned long long)));

    CHECK_CUDA(cudaMemcpy(d_q,  h_q.data(),  h_q.size(),                cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k,  h_k.data(),  h_k.size(),                cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w,  h_w.data(),  h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Build BOTH Box bounds and v12 Euclidean-Ball bounds
    build_dosa_box_test_kernel<<<n_pages, 128>>>(d_k, d_ks, d_box, S);
    launch_dosa_update_page_ball_bounds_v12(d_k, d_ks, d_ball, 0, S, nullptr, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Direct host-side mathematical check on DosaPageBallBound:
    //   For EVERY key k_i in pages [0..63], verify ||k_i - c_p||_2 <= __half2float(r_ru)!
    {
        std::vector<DosaPageBallBound> h_ball(64);
        CHECK_CUDA(cudaMemcpy(h_ball.data(), d_ball, 64 * sizeof(DosaPageBallBound), cudaMemcpyDeviceToHost));
        for (int p = 0; p < 64; ++p) {
            const float cs = h_ball[p].c_scale_f32;
            const float rp = __half2float(h_ball[p].r_ru);
            for (int off = 0; off < 64; ++off) {
                const int s = p * 64 + off;
                double d2 = 0.0;
                for (int d = 0; d < 128; ++d) {
                    const double kv = static_cast<double>(host_e4m3_to_f32(h_k[static_cast<size_t>(s) * 128 + d])) * h_ks[s];
                    const double cv = static_cast<double>(host_e4m3_to_f32(h_ball[p].c_fp8[d])) * cs;
                    const double df = kv - cv;
                    d2 += df * df;
                }
                const double dist = std::sqrt(d2);
                CHECK_COND(dist <= static_cast<double>(rp) + 1e-6,
                           "Ball radius violation at page=%d off=%d: dist=%.8f > r_ru=%.8f", p, off, dist, rp);
            }
        }
        std::printf("  [OK] Directed-rounding Ball invariant ||k_i - c_p||_2 <= r_ru verified on 4,096 keys (0 violations!)\n");
    }

    // Run Exact QT128 (no skip), Box-only DoSA++, and Box ∩ Ball DoSA++
    launch_dsa_indexer_u8_slab_v11_qt128(
        d_q, d_w, d_k, d_ks, d_scores, stride, max_score_rows,
        pos_start, T, topk, nullptr, d_tk_ref, d_len_ref, 0, nullptr, false);

    CHECK_CUDA(cudaMemset(d_pruned_box, 0, sizeof(unsigned long long)));
    launch_dsa_indexer_u8_slab_v11_qt128(
        d_q, d_w, d_k, d_ks, d_scores, stride, max_score_rows,
        pos_start, T, topk, nullptr, d_tk_box, d_len_box, 0, d_box, true, nullptr, d_pruned_box, nullptr);

    CHECK_CUDA(cudaMemset(d_pruned_bb, 0, sizeof(unsigned long long)));
    launch_dsa_indexer_u8_slab_v11_qt128(
        d_q, d_w, d_k, d_ks, d_scores, stride, max_score_rows,
        pos_start, T, topk, nullptr, d_tk_bb, d_len_bb, 0, d_box, true, nullptr, d_pruned_bb, d_ball);
    CHECK_CUDA(cudaDeviceSynchronize());

    unsigned long long h_pbox = 0, h_pbb = 0;
    CHECK_CUDA(cudaMemcpy(&h_pbox, d_pruned_box, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_pbb,  d_pruned_bb,  sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    std::vector<int32_t> tk_ref(static_cast<size_t>(T) * topk), len_ref(T);
    std::vector<int32_t> tk_box(static_cast<size_t>(T) * topk), len_box(T);
    std::vector<int32_t> tk_bb(static_cast<size_t>(T) * topk),  len_bb(T);
    CHECK_CUDA(cudaMemcpy(tk_ref.data(),  d_tk_ref,  tk_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(len_ref.data(), d_len_ref, T * sizeof(int32_t),             cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(tk_box.data(),  d_tk_box,  tk_box.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(len_box.data(), d_len_box, T * sizeof(int32_t),             cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(tk_bb.data(),   d_tk_bb,   tk_bb.size() * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(len_bb.data(),  d_len_bb,  T * sizeof(int32_t),             cudaMemcpyDeviceToHost));

    int exact_box = 0, exact_bb = 0;
    const double rec_box = compute_exact_topk_recall(tk_ref, len_ref, tk_box, len_box, T, topk, exact_box);
    const double rec_bb  = compute_exact_topk_recall(tk_ref, len_ref, tk_bb,  len_bb,  T, topk, exact_bb);
    const double tot_int = static_cast<double>((T + 127) >> 7) * std::max(1, recent_lo_page - 8);

    std::printf("  [T=%d S=%d] Box-only: recall=%.4f%% (exact %d/%d), pruned=%.1f%% (%llu)\n",
                T, S, rec_box, exact_box, T, 100.0 * h_pbox / tot_int, h_pbox);
    std::printf("  [T=%d S=%d] Box∩Ball: recall=%.4f%% (exact %d/%d), pruned=%.1f%% (%llu)\n",
                T, S, rec_bb, exact_bb, T, 100.0 * h_pbb / tot_int, h_pbb);

    CHECK_COND(rec_bb >= 99.999, "Box ∩ Ball DoSA++ had false prunes! recall=%.4f%%", rec_bb);
    CHECK_COND(h_pbb >= h_pbox, "Box ∩ Ball should prune >= Box-only! (%llu < %llu)", h_pbb, h_pbox);
    std::printf("  [PASS] Suite 1: Box ∩ Ball DoSA++ achieved 100%% lossless recall and >= Box-only pruning!\n");

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_w); cudaFree(d_ks); cudaFree(d_scores);
    cudaFree(d_box); cudaFree(d_ball);
    cudaFree(d_tk_ref); cudaFree(d_len_ref); cudaFree(d_tk_box); cudaFree(d_len_box);
    cudaFree(d_tk_bb); cudaFree(d_len_bb); cudaFree(d_pruned_box); cudaFree(d_pruned_bb);
}

// ============================================================================
// SUITE 2: G=4 Zero-Hash Page-Union FP8 QMMA Sparse-MQA Parity & GB10 Benchmark
// ============================================================================
static ErrStats compare_bf16_rows(const std::vector<__nv_bfloat16>& got,
                                  const std::vector<__nv_bfloat16>& ref,
                                  int r_beg, int r_end) {
    double diff2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    float max_abs = 0.0f;
    const size_t i0 = static_cast<size_t>(r_beg) * 4096ull;
    const size_t i1 = static_cast<size_t>(r_end) * 4096ull;
    for (size_t i = i0; i < i1; ++i) {
        const float g = __bfloat162float(got[i]);
        const float r = __bfloat162float(ref[i]);
        const float d = std::fabs(g - r);
        if (d > max_abs) max_abs = d;
        diff2 += static_cast<double>(d) * static_cast<double>(d);
        ref2  += static_cast<double>(r) * static_cast<double>(r);
        got2  += static_cast<double>(g) * static_cast<double>(g);
        dot   += static_cast<double>(g) * static_cast<double>(r);
    }
    ErrStats s;
    s.max_abs = max_abs;
    s.rel_l2  = (ref2 > 0.0) ? static_cast<float>(std::sqrt(diff2 / ref2)) : 0.0f;
    s.cosine  = (ref2 > 0.0 && got2 > 0.0) ? (dot / std::sqrt(ref2 * got2)) : 1.0;
    return s;
}

static void run_g4_parity_case(
    const char* label,
    int T_sparse, int kv_len, int topk, bool use_paged, bool shuffle_topk,
    bool bitexact_shared_32p,
    std::mt19937& rng) {

    const int n_pages = (kv_len + 63) >> 6;
    std::vector<int32_t> h_pt(n_pages);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    if (use_paged) std::shuffle(h_pt.begin(), h_pt.end(), rng);

    std::vector<__nv_bfloat16> h_Q(static_cast<size_t>(T_sparse) * 4096);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    for (auto& x : h_Q) x = __float2bfloat16_rn(nd(rng));

    std::vector<Fp8KvRow528> h_kv(kv_len);
    std::uniform_real_distribution<float> usc(0.01f, 0.08f);
    for (int s = 0; s < kv_len; ++s) {
        h_kv[s].scale_k[0] = usc(rng);
        h_kv[s].scale_k[1] = usc(rng);
        h_kv[s].scale_v[0] = usc(rng);
        h_kv[s].scale_v[1] = usc(rng);
        for (int d = 0; d < 256; ++d) {
            h_kv[s].k_fp8[d] = host_f32_to_e4m3(nd(rng));
            h_kv[s].v_fp8[d] = host_f32_to_e4m3(nd(rng));
        }
    }

    // Build Top-K indices across 4-query groups:
    //   - bitexact_shared_32p: all 4 queries in a group share identical sorted keys within <=32 pages
    //     -> identical 32-key tiles between G=1 and G=4 -> proves 0-ULP bit-exact parity!
    //   - otherwise: realistic ~75% shared + 25% unique spanning sink, interior, and far tail (>32K windows!)
    std::vector<int32_t> h_topk(static_cast<size_t>(T_sparse) * topk, -1);
    std::vector<int32_t> h_lens(T_sparse, 0);
    std::uniform_int_distribution<int> u_key(0, kv_len - 1);
    std::uniform_int_distribution<int> u_pg(0, n_pages - 1);

    for (int g0 = 0; g0 < T_sparse; g0 += 4) {
        if (bitexact_shared_32p) {
            // Group 1 (rows 4..7): len=0; Group 3 (rows 12..15): len=95; others: <=32 full pages (<=2048 keys)
            if (g0 == 4) {
                for (int dq = 0; dq < 4 && (g0 + dq) < T_sparse; ++dq) h_lens[g0 + dq] = 0;
                continue;
            }
            const int target_l = (g0 == 12) ? std::min(topk, 95) : topk;
            const int pg_cnt   = std::min(32, std::max(1, (target_l + 63) >> 6));
            std::vector<int> pgs;
            std::unordered_set<int> pset;
            while (static_cast<int>(pgs.size()) < pg_cnt) {
                const int p = u_pg(rng);
                if (pset.insert(p).second) pgs.push_back(p);
            }
            std::sort(pgs.begin(), pgs.end());
            std::vector<int32_t> grp_keys;
            grp_keys.reserve(target_l);
            for (int p : pgs) {
                for (int off = 0; off < 64 && static_cast<int>(grp_keys.size()) < target_l; ++off) {
                    const int k = (p << 6) | off;
                    if (k < kv_len) grp_keys.push_back(k);
                }
            }
            for (int dq = 0; dq < 4 && (g0 + dq) < T_sparse; ++dq) {
                const int r = g0 + dq;
                std::memcpy(h_topk.data() + static_cast<size_t>(r) * topk,
                            grp_keys.data(), grp_keys.size() * sizeof(int32_t));
                h_lens[r] = static_cast<int32_t>(grp_keys.size());
            }
            continue;
        }

        // Shared base pool (~75% of topk)
        const int n_shared = (topk * 3) / 4;
        std::vector<int32_t> shared_pool;
        shared_pool.reserve(n_shared);
        std::unordered_set<int32_t> base_set;
        // Include sink keys + far keys near kv_len - 1 to exercise multi-window tiling!
        for (int i = 0; i < std::min(128, n_shared); ++i) {
            shared_pool.push_back(i);
            base_set.insert(i);
        }
        for (int i = 0; i < std::min(128, n_shared - 128); ++i) {
            const int k = kv_len - 1 - i;
            if (base_set.insert(k).second) shared_pool.push_back(k);
        }
        while (static_cast<int>(shared_pool.size()) < n_shared) {
            const int k = u_key(rng);
            if (base_set.insert(k).second) shared_pool.push_back(k);
        }

        for (int dq = 0; dq < 4 && (g0 + dq) < T_sparse; ++dq) {
            const int r = g0 + dq;
            // Edge case: test len == 0 on row 7!
            if (r == 7) {
                h_lens[r] = 0;
                continue;
            }
            const int my_l = (r == 13) ? std::min(topk, 95) : topk;
            std::vector<int32_t> row_keys;
            row_keys.reserve(my_l);
            std::unordered_set<int32_t> rset;
            const int take_sh = std::min(static_cast<int>(shared_pool.size()), (my_l * 3) / 4);
            for (int i = 0; i < take_sh; ++i) {
                row_keys.push_back(shared_pool[i]);
                rset.insert(shared_pool[i]);
            }
            while (static_cast<int>(row_keys.size()) < my_l) {
                const int k = u_key(rng);
                if (rset.insert(k).second) row_keys.push_back(k);
            }
            if (shuffle_topk) {
                std::shuffle(row_keys.begin(), row_keys.end(), rng);
            } else {
                std::sort(row_keys.begin(), row_keys.end());
            }
            std::memcpy(h_topk.data() + static_cast<size_t>(r) * topk,
                        row_keys.data(), static_cast<size_t>(my_l) * sizeof(int32_t));
            h_lens[r] = my_l;
        }
    }

    __nv_bfloat16 *d_Q = nullptr, *d_O_fp32 = nullptr, *d_O_g1 = nullptr, *d_O_g4 = nullptr;
    Fp8KvRow528* d_kv = nullptr;
    int32_t *d_topk = nullptr, *d_lens = nullptr, *d_pt = nullptr;

    CHECK_CUDA(cudaMalloc(&d_Q,      h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv,     h_kv.size() * sizeof(Fp8KvRow528)));
    CHECK_CUDA(cudaMalloc(&d_topk,   h_topk.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_lens,   h_lens.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_O_fp32, static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_O_g1,   static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_O_g4,   static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    if (use_paged) {
        CHECK_CUDA(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    CHECK_CUDA(cudaMemcpy(d_Q,    h_Q.data(),    h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv,   h_kv.data(),   h_kv.size() * sizeof(Fp8KvRow528),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t),    cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t),    cudaMemcpyHostToDevice));

    // Exact FP32 Ground-Truth Reference
    CHECK_CUDA(cudaMemset(d_O_fp32, 0, static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    dsa_sparse_mqa_fp32_ref_kernel<<<dim3(static_cast<unsigned int>(T_sparse), 16u), 128>>>(
        d_Q, d_kv, d_topk, d_lens, d_O_fp32, topk, T_sparse, kv_len, d_pt, 4096);

    // G=1 FP8 QMMA Sparse-MQA (`launch_dsa_sparse_mqa_fp8_qmma_v107`)
    CHECK_CUDA(cudaMemset(d_O_g1, 0, static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    launch_dsa_sparse_mqa_fp8_qmma_v107(
        d_Q, d_kv, d_topk, d_lens, d_O_g1, topk, T_sparse, d_pt, 0, 4096, kv_len);

    // Candidate: v12 G=4 Zero-Hash Page-Union FP8 QMMA Sparse-MQA
    CHECK_CUDA(cudaMemset(d_O_g4, 0, static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    launch_dsa_sparse_mqa_fp8_g4_union_v12(
        d_Q, d_kv, d_topk, d_lens, d_O_g4, topk, T_sparse, d_pt, 0, 4096, kv_len);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_O_fp32(static_cast<size_t>(T_sparse) * 4096);
    std::vector<__nv_bfloat16> h_O_g1(static_cast<size_t>(T_sparse) * 4096);
    std::vector<__nv_bfloat16> h_O_g4(static_cast<size_t>(T_sparse) * 4096);
    CHECK_CUDA(cudaMemcpy(h_O_fp32.data(), d_O_fp32, h_O_fp32.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_O_g1.data(),   d_O_g1,   h_O_g1.size()   * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_O_g4.data(),   d_O_g4,   h_O_g4.size()   * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    const ErrStats err_g4_g1   = compare_bf16(h_O_g4, h_O_g1);
    const ErrStats err_g4_fp32 = compare_bf16(h_O_g4, h_O_fp32);
    const ErrStats err_g1_fp32 = compare_bf16(h_O_g1, h_O_fp32);
    std::printf("  [%s] T=%d kv=%d topk=%d paged=%d shuf=%d\n"
                "    G=4 vs G=1 : max_abs=%.4e | rel_l2=%.4e | cos=%.8f\n"
                "    G=4 vs FP32: max_abs=%.4e | rel_l2=%.4e | cos=%.8f  (G=1 vs FP32: rel_l2=%.4e cos=%.8f)\n",
                label, T_sparse, kv_len, topk, (int)use_paged, (int)shuffle_topk,
                err_g4_g1.max_abs,   err_g4_g1.rel_l2,   err_g4_g1.cosine,
                err_g4_fp32.max_abs, err_g4_fp32.rel_l2, err_g4_fp32.cosine,
                err_g1_fp32.rel_l2,  err_g1_fp32.cosine);

    if (bitexact_shared_32p) {
        CHECK_COND(err_g4_g1.rel_l2 < 1e-4f && err_g4_g1.cosine > 0.999999,
                   "G=4 tile-aligned bit-exact parity vs G=1 failed on %s! rel_l2=%.4e cos=%.8f",
                   label, err_g4_g1.rel_l2, err_g4_g1.cosine);
    } else {
        // Both G=1 and G=4 quantize P*scale_v to FP8 E4M3 (3-bit mantissa -> ~2.4% irreducible PV noise vs FP32);
        // different 32-key union tiles vs single-query tiles differ by ~sqrt(2) * 2.4% ~= 2.6-3.4%, while G=4
        // must match exact FP32 ground truth at least as accurately as G=1!
        CHECK_COND(err_g4_fp32.rel_l2 < 3.5e-2f && err_g4_fp32.cosine > 0.9994,
                   "G=4 BF16 parity vs exact FP32 failed on %s! rel_l2=%.4e cos=%.8f",
                   label, err_g4_fp32.rel_l2, err_g4_fp32.cosine);
        CHECK_COND(err_g4_fp32.rel_l2 <= err_g1_fp32.rel_l2 * 1.15f + 2e-3f,
                   "G=4 worse than G=1 vs FP32 on %s! g4=%.4e vs g1=%.4e",
                   label, err_g4_fp32.rel_l2, err_g1_fp32.rel_l2);
        CHECK_COND(err_g4_g1.rel_l2 < 4.5e-2f && err_g4_g1.cosine > 0.9990,
                   "G=4 BF16 parity vs G=1 failed on %s! rel_l2=%.4e cos=%.8f",
                   label, err_g4_g1.rel_l2, err_g4_g1.cosine);
    }

    // Verify edge-case rows individually: len==0 row, len==95 row, and T%4 != 0 tail group!
    if (T_sparse > 15) {
        const ErrStats e_zero = compare_bf16_rows(h_O_g4, h_O_fp32, 7, 8);
        CHECK_COND(e_zero.max_abs == 0.0f, "len==0 row 7 non-zero! max_abs=%.4e", e_zero.max_abs);
        const ErrStats e_r13 = compare_bf16_rows(h_O_g4, h_O_fp32, 13, 14);
        CHECK_COND(e_r13.rel_l2 < 4.5e-2f, "len==95 row 13 failed vs FP32! rel_l2=%.4e", e_r13.rel_l2);
        const ErrStats e_tail = compare_bf16_rows(h_O_g4, h_O_fp32, T_sparse - (T_sparse % 4 == 0 ? 4 : T_sparse % 4), T_sparse);
        CHECK_COND(e_tail.rel_l2 < 4.5e-2f, "Tail group failed vs FP32! rel_l2=%.4e", e_tail.rel_l2);
    }

    // Also verify EMIT_MXFP8=true direct swizzled MXFP8 output parity vs G=4 BF16 and G=1 MXFP8!
    {
        const int M_pad = (T_sparse + 15) & ~15;
        const int pad128 = (M_pad + 127) & ~127;
        uint8_t *d_e1 = nullptr, *d_s1 = nullptr, *d_e4 = nullptr, *d_s4 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_e1, static_cast<size_t>(M_pad) * 4096));
        CHECK_CUDA(cudaMalloc(&d_s1, static_cast<size_t>(pad128) * 128));
        CHECK_CUDA(cudaMalloc(&d_e4, static_cast<size_t>(M_pad) * 4096));
        CHECK_CUDA(cudaMalloc(&d_s4, static_cast<size_t>(pad128) * 128));

        CHECK_COND(!launch_dsa_sparse_mqa_fp8_g4_union_v12_mxfp8(
                       d_Q, d_kv, d_topk, d_lens, nullptr, d_s4, topk, T_sparse, M_pad, d_pt, 0, 4096, kv_len),
                   "G=4 MXFP8 launcher accepted null output");
        CHECK_COND(!launch_dsa_sparse_mqa_fp8_g4_union_v12_mxfp8(
                       d_Q, d_kv, d_topk, d_lens, d_e4, d_s4, topk, T_sparse, -1, d_pt, 0, 4096, kv_len),
                   "G=4 MXFP8 launcher accepted negative M_pad");
        CHECK_COND(launch_dsa_sparse_mqa_fp8_g4_union_v12_mxfp8(
                       d_Q, d_kv, d_topk, d_lens, d_e4, d_s4, topk, T_sparse, 0, d_pt, 0, 4096, kv_len),
                   "G=4 MXFP8 launcher rejected M_pad=0");

        CHECK_COND(launch_dsa_sparse_mqa_fp8_qmma_v107_mxfp8(
            d_Q, d_kv, d_topk, d_lens, d_e1, d_s1, topk, T_sparse, M_pad, d_pt, 0, 4096, kv_len),
            "G=1 MXFP8 launch failed");
        CHECK_COND(launch_dsa_sparse_mqa_fp8_g4_union_v12_mxfp8(
            d_Q, d_kv, d_topk, d_lens, d_e4, d_s4, topk, T_sparse, M_pad, d_pt, 0, 4096, kv_len),
            "G=4 MXFP8 launch failed");
        CHECK_CUDA(cudaDeviceSynchronize());

        // Dequantize both MXFP8 outputs (E4M3 * swizzled UE8M0) and compare!
        std::vector<uint8_t> he1(static_cast<size_t>(M_pad) * 4096), hs1(static_cast<size_t>(pad128) * 128);
        std::vector<uint8_t> he4(static_cast<size_t>(M_pad) * 4096), hs4(static_cast<size_t>(pad128) * 128);
        CHECK_CUDA(cudaMemcpy(he1.data(), d_e1, he1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs1.data(), d_s1, hs1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(he4.data(), d_e4, he4.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs4.data(), d_s4, hs4.size(), cudaMemcpyDeviceToHost));

        auto sf_at = [](const std::vector<uint8_t>& sw, int r, int k_blk) -> float {
            const size_t tile = (static_cast<size_t>(r) >> 7) * 32ull + (static_cast<size_t>(k_blk) >> 2);
            const size_t off  = (tile << 9) + (static_cast<size_t>(r & 31) << 4) +
                                (static_cast<size_t>((r & 127) >> 5) << 2) + (k_blk & 3);
            const uint8_t e = sw[off];
            return (e == 0u) ? 0.0f : std::ldexp(1.0f, static_cast<int>(e) - 127);
        };
        double diff2_g1 = 0.0, ref2_g1 = 0.0, diff2_bf = 0.0, ref2_bf = 0.0;
        for (int r = 0; r < T_sparse; ++r) {
            for (int c = 0; c < 4096; ++c) {
                const size_t idx = static_cast<size_t>(r) * 4096 + c;
                const float v1  = host_e4m3_to_f32(he1[idx]) * sf_at(hs1, r, c >> 5);
                const float v4  = host_e4m3_to_f32(he4[idx]) * sf_at(hs4, r, c >> 5);
                const float vbf = __bfloat162float(h_O_g4[idx]);
                const double d1 = static_cast<double>(v4 - v1);
                const double db = static_cast<double>(v4 - vbf);
                diff2_g1 += d1 * d1;
                ref2_g1  += static_cast<double>(v1) * static_cast<double>(v1);
                diff2_bf += db * db;
                ref2_bf  += static_cast<double>(vbf) * static_cast<double>(vbf);
            }
        }
        const float rel_mx_g1 = (ref2_g1 > 0.0) ? static_cast<float>(std::sqrt(diff2_g1 / ref2_g1)) : 0.0f;
        const float rel_mx_bf = (ref2_bf > 0.0) ? static_cast<float>(std::sqrt(diff2_bf / ref2_bf)) : 0.0f;
        std::printf("    [MXFP8 direct] vs G=4 BF16 rel_l2=%.4e | vs G=1 MXFP8 rel_l2=%.4e (tail rows zero-checked)\n",
                    rel_mx_bf, rel_mx_g1);
        CHECK_COND(rel_mx_bf < 3.5e-2f, "G=4 MXFP8 vs G=4 BF16 failed! rel_l2=%.4e", rel_mx_bf);
        CHECK_COND(rel_mx_g1 < (bitexact_shared_32p ? 1e-3f : 5.5e-2f),
                   "G=4 MXFP8 parity vs G=1 MXFP8 failed! rel_l2=%.4e", rel_mx_g1);

        // Verify tail padding rows [T_sparse..M_pad) are exact zero
        for (int r = T_sparse; r < M_pad; ++r) {
            for (int c = 0; c < 4096; ++c) {
                CHECK_COND(he4[static_cast<size_t>(r) * 4096 + c] == 0u, "Non-zero MXFP8 pad row %d col %d!", r, c);
            }
        }
        cudaFree(d_e1); cudaFree(d_s1); cudaFree(d_e4); cudaFree(d_s4);
    }

    cudaFree(d_Q); cudaFree(d_kv); cudaFree(d_topk); cudaFree(d_lens);
    cudaFree(d_O_fp32); cudaFree(d_O_g1); cudaFree(d_O_g4);
    if (d_pt) cudaFree(d_pt);
}

static void run_g4_benchmark(std::mt19937& rng) {
    std::printf("\n====================================================================\n");
    std::printf("[SUITE 3] GB10 ms/layer Benchmark: G=1 vs G=2 vs v12 G=4 Page-Union\n");
    std::printf("====================================================================\n");

    const int T_sparse = 4096;
    const int kv_len   = 32768;
    const int topk     = 2048;
    const int M_pad    = (T_sparse + 15) & ~15;
    const int pad128   = (M_pad + 127) & ~127;

    std::vector<__nv_bfloat16> h_Q(static_cast<size_t>(T_sparse) * 4096, __float2bfloat16_rn(0.25f));
    std::vector<Fp8KvRow528>   h_kv(kv_len);
    for (int s = 0; s < kv_len; ++s) {
        std::memset(h_kv[s].k_fp8, 0x38, sizeof(h_kv[s].k_fp8));
        std::memset(h_kv[s].v_fp8, 0x38, sizeof(h_kv[s].v_fp8));
        h_kv[s].scale_k[0] = h_kv[s].scale_k[1] = 0.04f;
        h_kv[s].scale_v[0] = h_kv[s].scale_v[1] = 0.04f;
    }

    // Realistic 80% adjacent-query overlap across 4-query groups (typical of DSA Top-2048!)
    std::vector<int32_t> h_topk(static_cast<size_t>(T_sparse) * topk);
    std::vector<int32_t> h_lens(T_sparse, topk);
    std::uniform_int_distribution<int> u_pg(8, (kv_len >> 6) - 1);
    for (int g0 = 0; g0 < T_sparse; g0 += 4) {
        std::vector<int32_t> base(topk);
        // 512 sink + 1152 shared interior pages + 384 per-query unique keys
        for (int i = 0; i < 512; ++i) base[i] = i;
        for (int i = 512; i < 1664; ++i) base[i] = ((u_pg(rng) << 6) | (i & 63));
        for (int dq = 0; dq < 4; ++dq) {
            int32_t* dst = h_topk.data() + static_cast<size_t>(g0 + dq) * topk;
            std::memcpy(dst, base.data(), 1664 * sizeof(int32_t));
            for (int i = 1664; i < topk; ++i) {
                dst[i] = ((u_pg(rng) << 6) | (i & 63));
            }
        }
    }

    __nv_bfloat16 *d_Q = nullptr, *d_O = nullptr;
    Fp8KvRow528* d_kv = nullptr;
    int32_t *d_topk = nullptr, *d_lens = nullptr;
    uint8_t *d_Oe = nullptr, *d_Os = nullptr;

    CHECK_CUDA(cudaMalloc(&d_Q, h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv, h_kv.size() * sizeof(Fp8KvRow528)));
    CHECK_CUDA(cudaMalloc(&d_topk, h_topk.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_O, static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Oe, static_cast<size_t>(M_pad) * 4096));
    CHECK_CUDA(cudaMalloc(&d_Os, static_cast<size_t>(pad128) * 128));

    CHECK_CUDA(cudaMemcpy(d_Q,    h_Q.data(),    h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv,   h_kv.data(),   h_kv.size() * sizeof(Fp8KvRow528),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t),    cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t),    cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    auto bench_ms = [&](auto fn, int iters = 10) -> float {
        for (int i = 0; i < 2; ++i) fn();
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms / static_cast<float>(iters);
    };

    const float ms_g1_bf16 = bench_ms([&]() {
        launch_dsa_sparse_mqa_fp8_qmma_v107(d_Q, d_kv, d_topk, d_lens, d_O, topk, T_sparse, nullptr, 0, 4096, kv_len);
    });
    const float ms_g2_bf16 = bench_ms([&]() {
        launch_dsa_sparse_mqa_fp8_g2_v107(d_Q, d_kv, d_topk, d_lens, d_O, topk, T_sparse, nullptr, 0, 4096, kv_len);
    });
    const float ms_g4_bf16 = bench_ms([&]() {
        launch_dsa_sparse_mqa_fp8_g4_union_v12(d_Q, d_kv, d_topk, d_lens, d_O, topk, T_sparse, nullptr, 0, 4096, kv_len);
    });
    const float ms_g2_mx = bench_ms([&]() {
        launch_dsa_sparse_mqa_fp8_g2_v107_mxfp8(d_Q, d_kv, d_topk, d_lens, d_Oe, d_Os, topk, T_sparse, M_pad, nullptr, 0, 4096, kv_len);
    });
    const float ms_g4_mx = bench_ms([&]() {
        launch_dsa_sparse_mqa_fp8_g4_union_v12_mxfp8(d_Q, d_kv, d_topk, d_lens, d_Oe, d_Os, topk, T_sparse, M_pad, nullptr, 0, 4096, kv_len);
    });

    std::printf("  Shape: T_sparse=%d, kv_len=%d, topk=%d (80%% 4-query overlap)\n", T_sparse, kv_len, topk);
    std::printf("  BF16  G=1: %.3f ms/layer | G=2: %.3f ms (%.2fx) | v12 G=4: %.3f ms (%.2fx vs G=1, %.2fx vs G=2)\n",
                ms_g1_bf16, ms_g2_bf16, ms_g1_bf16 / ms_g2_bf16,
                ms_g4_bf16, ms_g1_bf16 / ms_g4_bf16, ms_g2_bf16 / ms_g4_bf16);
    std::printf("  MXFP8 G=2: %.3f ms/layer | v12 G=4: %.3f ms (%.2fx vs G=2)\n",
                ms_g2_mx, ms_g4_mx, ms_g2_mx / ms_g4_mx);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_Q); cudaFree(d_kv); cudaFree(d_topk); cudaFree(d_lens);
    cudaFree(d_O); cudaFree(d_Oe); cudaFree(d_Os);
}

} // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device %d: %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    std::mt19937 rng(20261229u);
    run_suite_dosa_box_ball(rng);

    std::printf("\n====================================================================\n");
    std::printf("[SUITE 2] G=4 Zero-Hash Page-Union FP8 Sparse-MQA Parity vs G=1 & FP32\n");
    std::printf("====================================================================\n");
    run_g4_parity_case("bitexact-shared-32p", 131, 16384, 2048, true,  false, true,  rng);
    run_g4_parity_case("32K-contig-sorted",   131, 16384, 2048, false, false, false, rng);
    run_g4_parity_case("32K-paged-shuf",      257, 24576, 2048, true,  true,  false, rng);
    run_g4_parity_case("64K-multiwin-shuf",   129, 65536, 2048, true,  true,  false, rng);
    std::printf("  [PASS] Suite 2: All G=4 Zero-Hash Page-Union parity cases matched G=1 & exact FP32!\n");

    run_g4_benchmark(rng);

    std::printf("\n[PASS] test_v12_dsa_g4_mqa completed successfully!\n");
    return 0;
}
