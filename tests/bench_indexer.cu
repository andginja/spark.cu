// tests/bench_indexer.cu -- microbenchmark the indexer pipeline stages at long
// context to split the quadratic cost (score pass vs row write vs select).
#include "kernels_sm121_prefill.cuh"

#include <cstdio>
#include <functional>
#include <cstdlib>
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s: %s\n", #x, cudaGetErrorString(e)); std::exit(1); } } while (0)

static float bench(std::function<void(cudaStream_t)> fn, int iters = 5) {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    for (int i = 0; i < 2; ++i) fn(s); // warmup
    CK(cudaStreamSynchronize(s));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, s));
    for (int i = 0; i < iters; ++i) fn(s);
    CK(cudaEventRecord(b, s));
    CK(cudaStreamSynchronize(s));
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaStreamDestroy(s));
    return ms / iters;
}

int main() {
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> byte(0, 254);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);

    const int rows = 256;            // one score tile (kIdxScoreTile)
    const int pos_start = 280000;    // long-context position
    const int cur_end = pos_start + rows;
    const int stride = (cur_end + 15) & ~15;
    const int topk = 2048;
    const int bm_stride = (cur_end + 4095) >> 12;

    std::vector<uint8_t> h_q((size_t)rows * 512), h_k((size_t)cur_end * 128);
    std::vector<float> h_w((size_t)rows * 4), h_ks(cur_end);
    for (auto& x : h_q) x = (uint8_t)byte(rng);
    for (auto& x : h_k) x = (uint8_t)byte(rng);
    for (auto& x : h_w) x = uni(rng);
    for (auto& x : h_ks) x = 0.01f + uni(rng);

    uint8_t *d_q, *d_k; float *d_w, *d_ks, *d_scores, *d_bm;
    CK(cudaMalloc(&d_q, h_q.size()));
    CK(cudaMalloc(&d_k, h_k.size()));
    CK(cudaMalloc(&d_w, h_w.size() * 4));
    CK(cudaMalloc(&d_ks, h_ks.size() * 4));
    CK(cudaMalloc(&d_scores, (size_t)rows * stride * 4));
    CK(cudaMalloc(&d_bm, (size_t)rows * bm_stride * 4));
    CK(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * 4, cudaMemcpyHostToDevice));

    int32_t *d_topk, *d_len;
    CK(cudaMalloc(&d_topk, (size_t)rows * topk * 4));
    CK(cudaMalloc(&d_len, rows * 4));

    const int gk64 = (cur_end + 63) / 64;
    const int gk16 = gk64;

    float t64 = bench([&](cudaStream_t s) {
        dim3 g(gk64, (rows + 63) / 64);
        dsa_indexer_score_tc_prefill_kernel<64><<<g, 512, 0, s>>>(
            d_q, d_w, d_k, d_ks, d_scores, pos_start, stride, rows, nullptr, d_bm, bm_stride);
    });
    float t32 = bench([&](cudaStream_t s) {
        dim3 g(gk16, (rows + 31) / 32);
        dsa_indexer_score_tc_prefill_kernel<32><<<g, 256, 0, s>>>(
            d_q, d_w, d_k, d_ks, d_scores, pos_start, stride, rows, nullptr, d_bm, bm_stride);
    });
    float t128 = bench([&](cudaStream_t s) {
        dim3 g(gk64, (rows + 127) / 128);
        dsa_indexer_score_tc_prefill_kernel<128><<<g, 1024, 0, s>>>(
            d_q, d_w, d_k, d_ks, d_scores, pos_start, stride, rows, nullptr, d_bm, bm_stride);
    });
    float t64_nobm = bench([&](cudaStream_t s) {
        dim3 g(gk64, (rows + 63) / 64);
        dsa_indexer_score_tc_prefill_kernel<64><<<g, 512, 0, s>>>(
            d_q, d_w, d_k, d_ks, d_scores, pos_start, stride, rows, nullptr, nullptr, 0);
    });
    float t_fast = bench([&](cudaStream_t s) {
        dsa_indexer_select_topk_fast_kernel<<<rows, 256, 0, s>>>(
            d_scores, d_topk, d_len, pos_start, stride, topk, rows);
    });
    float t_radix = bench([&](cudaStream_t s) {
        dsa_indexer_select_topk_kernel<<<rows, 256, 0, s>>>(
            d_scores, d_topk, d_len, pos_start, stride, topk, rows);
    });

    printf("rows=%d pos_start=%d (per score-tile of %d rows, 8 layers, %d tok/chunk)\n",
                rows, pos_start, rows, rows);
    printf("  score <32>  (256 thr, row+bm): %8.3f ms\n", t32);
    printf("  score <64>  (512 thr, row+bm): %8.3f ms\n", t64);
    printf("  score <128> (1024 thr,row+bm): %8.3f ms\n", t128);
    printf("  score <64>  no blockmax      : %8.3f ms\n", t64_nobm);
    printf("  select fast (cache+sorts)    : %8.3f ms\n", t_fast);
    printf("  select radix (3-pass)        : %8.3f ms\n", t_radix);
    printf("per-token per-layer at 280K: score64=%.1f us fast=%.1f us\n",
                t64 * 1000.f / rows, t_fast * 1000.f / rows);
    return 0;
}
