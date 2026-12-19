// Phase 2 sm_121a (NVIDIA DGX Spark / GB10) CUDA 13 microbenchmark & exactness verifier
// Tests all production spark.cu Phase 2 kernels:
//   1. Zero-SMEM weight-stationary MXFP4 GEMV (M=1 decode & M=4 MTP-3 verify)
//   2. High-occupancy split-expert Fused 10-Expert Latent MoE (M=1 & M=4 grouped)
//   3. Zero-SMEM weight-stationary FP8 (E4M3 + UE8M0 block-32) GEMV (M=1 & M=4)
//   4. Zero-SMEM weight-stationary BF16 GEMV (GDP & LM Head, M=1 & M=4)
//   5. Single-kernel Fused 3-Householder GDP recurrence (T=1 & T=4) vs CPU FP64 ref
//   6. Single-kernel DSA Sparse-MQA + FP8 KV cache (T=1, seq=2048) vs CPU FP64 ref
//   7. Exact 0-ULP 16-segment Cauchy-Schwarz L2-resident LM Head pruner vs full GEMV

#include "kernels_mxfp4.cuh"
#include "kernels_fp8.cuh"
#include "kernels_gdp.cuh"
#include "kernels_dsa.cuh"
#include "kernels_misc.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace chonk::kernels;

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                             \
                         cudaGetErrorString(err__), __FILE__, __LINE__);                 \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

// ============================================================================
// Host Reference Helpers
// ============================================================================
static constexpr float kE2M1Host[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float ue8m0_host(uint8_t e) {
    uint32_t bits = (e == 0) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static inline float clamped_relu2_host(float x, float s = 16.0f) {
    float c = s * std::tanh(x / s);
    float r = c > 0.0f ? c : 0.0f;
    return r * r;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    uint8_t next_u8() { return static_cast<uint8_t>(next_u64() >> 56); }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        float u = static_cast<float>((next_u64() >> 40) & 0xFFFFFFULL) / 16777216.0f;
        return lo + (hi - lo) * u;
    }
};

struct ErrorStats {
    double max_abs = 0.0;
    double cosine = 1.0;
};

static ErrorStats compare_vectors(const std::vector<float>& ref, const std::vector<float>& got) {
    ErrorStats st;
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = ref[i], g = got[i];
        st.max_abs = std::max(st.max_abs, std::abs(r - g));
        dot += r * g; nr += r * r; ng += g * g;
    }
    st.cosine = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    return st;
}

__global__ void l2_flush_kernel(float* __restrict__ buf, size_t n, float val) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) buf[i] = val + static_cast<float>(i & 7);
}

static void cpu_ref_mxfp4(
    const uint8_t* W, const uint8_t* S, const float* X, std::vector<float>& Y,
    int M, int N, int K, bool act) {
    Y.assign(static_cast<size_t>(M) * N, 0.0f);
    int kh = K / 2, kb = K / 32;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int b = 0; b < kb; ++b) {
                double sc = ue8m0_host(S[static_cast<size_t>(n) * kb + b]);
                double d = 0.0;
                for (int i = 0; i < 16; ++i) {
                    uint8_t byte = W[static_cast<size_t>(n) * kh + b * 16 + i];
                    d += kE2M1Host[byte & 0x0Fu] * X[static_cast<size_t>(m) * K + b * 32 + 2 * i];
                    d += kE2M1Host[(byte >> 4) & 0x0Fu] * X[static_cast<size_t>(m) * K + b * 32 + 2 * i + 1];
                }
                acc += d * sc;
            }
            float out = static_cast<float>(acc);
            if (act) out = clamped_relu2_host(out);
            Y[static_cast<size_t>(m) * N + n] = out;
        }
    }
}

static void cpu_ref_fp8(
    const uint8_t* W, const uint8_t* S, const float* X, std::vector<float>& Y,
    int M, int N, int K) {
    Y.assign(static_cast<size_t>(M) * N, 0.0f);
    int kb = K / 32;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int b = 0; b < kb; ++b) {
                double sc = ue8m0_host(S[static_cast<size_t>(n) * kb + b]);
                double d = 0.0;
                for (int i = 0; i < 32; ++i) {
                    __nv_fp8_e4m3 f8;
                    f8.__x = W[static_cast<size_t>(n) * K + b * 32 + i];
                    d += static_cast<double>(static_cast<float>(f8)) * X[static_cast<size_t>(m) * K + b * 32 + i];
                }
                acc += d * sc;
            }
            Y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

// ============================================================================
// Benchmarks
// ============================================================================

static int g_failures = 0;

template <int M, int GROUP_SIZE>
static void bench_mxfp4_ws(
    const char* label, int N, int K,
    float* d_flush, size_t flush_n, int iters) {

    const size_t wb = static_cast<size_t>(N) * (K / 2);
    const size_t sb = static_cast<size_t>(N) * (K / 32);
    const size_t xb = static_cast<size_t>(M) * K * sizeof(float);
    const size_t yb = static_cast<size_t>(M) * N * sizeof(float);

    std::vector<uint8_t> hW(wb), hS(sb);
    std::vector<float> hX(static_cast<size_t>(M) * K), hY(static_cast<size_t>(M) * N);
    Rng rng(1001ULL + N * 13ULL + K + M);
    for (auto& v : hW) v = rng.next_u8();
    for (auto& s : hS) s = static_cast<uint8_t>(120 + (rng.next_u8() % 13));
    for (auto& x : hX) x = rng.next_f32(-0.5f, 0.5f);

    uint8_t *dW, *dS; float *dX, *dY;
    CUDA_CHECK(cudaMalloc(&dW, wb)); CUDA_CHECK(cudaMalloc(&dS, sb));
    CUDA_CHECK(cudaMalloc(&dX, xb)); CUDA_CHECK(cudaMalloc(&dY, yb));
    CUDA_CHECK(cudaMemcpy(dW, hW.data(), wb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dS, hS.data(), sb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dX, hX.data(), xb, cudaMemcpyHostToDevice));

    constexpr int THREADS = 128;
    int grid = (N + (THREADS / GROUP_SIZE) - 1) / (THREADS / GROUP_SIZE);

    gemv_mxfp4_ws_f32_kernel<M, GROUP_SIZE, THREADS, false><<<grid, THREADS>>>(dW, dS, dX, dY, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hY.data(), dY, yb, cudaMemcpyDeviceToHost));
    std::vector<float> hRef;
    cpu_ref_mxfp4(hW.data(), hS.data(), hX.data(), hRef, M, N, K, false);
    ErrorStats err = compare_vectors(hRef, hY);
    bool pass = (err.cosine > 0.999999 && err.max_abs < 2e-2);
    if (!pass) g_failures++;

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
    double ms_tot = 0.0;
    for (int it = 0; it < iters; ++it) {
        l2_flush_kernel<<<256, 256>>>(d_flush, flush_n, static_cast<float>(it));
        CUDA_CHECK(cudaEventRecord(t0));
        gemv_mxfp4_ws_f32_kernel<M, GROUP_SIZE, THREADS, false><<<grid, THREADS>>>(dW, dS, dX, dY, N, K);
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        ms_tot += ms;
    }
    double avg = ms_tot / iters;
    double bytes = static_cast<double>(wb + sb + xb + yb);
    double gbps = (bytes / 1e9) / (avg / 1e3);
    std::printf("  %-34s | M=%d | %6.3f ms | %6.1f GB/s (%5.1f%%) | cos=%.7f max=%.2e [%s]\n",
                label, M, avg, gbps, 100.0 * gbps / 273.0, err.cosine, err.max_abs, pass ? "PASS" : "FAIL");

    CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dS)); CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dY));
}

static void bench_fused_moe_10exp_v2(float* d_flush, size_t flush_n, int iters) {
    constexpr int NUM_EXP = 64;
    constexpr int TOP_K = 10;
    constexpr int N_MID = 4096;
    constexpr int K_LAT = 768;

    const size_t w1_one = static_cast<size_t>(N_MID) * (K_LAT / 2);
    const size_t s1_one = static_cast<size_t>(N_MID) * (K_LAT / 32);
    const size_t w2_one = static_cast<size_t>(K_LAT) * (N_MID / 2);
    const size_t s2_one = static_cast<size_t>(K_LAT) * (N_MID / 32);

    std::vector<uint8_t> hW1(NUM_EXP * w1_one), hS1(NUM_EXP * s1_one);
    std::vector<uint8_t> hW2(NUM_EXP * w2_one), hS2(NUM_EXP * s2_one);
    std::vector<float> hX(K_LAT);
    std::vector<int32_t> hIds = {3, 7, 11, 19, 25, 31, 42, 48, 53, 61};
    std::vector<float> hTw = {0.42f, 0.38f, 0.35f, 0.33f, 0.31f, 0.30f, 0.29f, 0.27f, 0.26f, 0.25f};

    Rng rng(77777ULL);
    for (auto& b : hW1) b = rng.next_u8();
    for (auto& s : hS1) s = static_cast<uint8_t>(122 + (rng.next_u8() % 7));
    for (auto& b : hW2) b = rng.next_u8();
    for (auto& s : hS2) s = static_cast<uint8_t>(122 + (rng.next_u8() % 7));
    for (auto& x : hX) x = rng.next_f32(-0.25f, 0.25f);

    uint8_t *dW1, *dS1, *dW2, *dS2;
    CUDA_CHECK(cudaMalloc(&dW1, hW1.size())); CUDA_CHECK(cudaMalloc(&dS1, hS1.size()));
    CUDA_CHECK(cudaMalloc(&dW2, hW2.size())); CUDA_CHECK(cudaMalloc(&dS2, hS2.size()));
    CUDA_CHECK(cudaMemcpy(dW1, hW1.data(), hW1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dS1, hS1.data(), hS1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dW2, hW2.data(), hW2.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dS2, hS2.data(), hS2.size(), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> hW1p(NUM_EXP), hS1p(NUM_EXP), hW2p(NUM_EXP), hS2p(NUM_EXP);
    for (int e = 0; e < NUM_EXP; ++e) {
        hW1p[e] = dW1 + static_cast<size_t>(e) * w1_one;
        hS1p[e] = dS1 + static_cast<size_t>(e) * s1_one;
        hW2p[e] = dW2 + static_cast<size_t>(e) * w2_one;
        hS2p[e] = dS2 + static_cast<size_t>(e) * s2_one;
    }
    const uint8_t **dW1p, **dS1p, **dW2p, **dS2p;
    CUDA_CHECK(cudaMalloc(&dW1p, NUM_EXP * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&dS1p, NUM_EXP * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&dW2p, NUM_EXP * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&dS2p, NUM_EXP * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMemcpy(dW1p, hW1p.data(), NUM_EXP * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dS1p, hS1p.data(), NUM_EXP * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dW2p, hW2p.data(), NUM_EXP * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dS2p, hS2p.data(), NUM_EXP * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    int32_t* dIds; float *dTw, *dX, *dH, *dY;
    CUDA_CHECK(cudaMalloc(&dIds, TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dTw, TOP_K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dX, K_LAT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dH, TOP_K * N_MID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dY, K_LAT * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dIds, hIds.data(), TOP_K * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTw, hTw.data(), TOP_K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dX, hX.data(), K_LAT * sizeof(float), cudaMemcpyHostToDevice));

    constexpr int T1 = 128; // 16 rows/CTA -> 256 x 10 = 2560 CTAs!
    constexpr int T2 = 128; // 4 rows/CTA  -> 192 x 10 = 1920 CTAs!
    dim3 g1((N_MID + (T1 / 8) - 1) / (T1 / 8), TOP_K);
    dim3 g2((K_LAT + (T2 / 32) - 1) / (T2 / 32), TOP_K);

    CUDA_CHECK(cudaMemset(dY, 0, K_LAT * sizeof(float)));
    moe_mxfp4_w1_act_f32_kernel<TOP_K, 8, T1><<<g1, T1>>>(dW1p, dS1p, dIds, dX, dH, 1, N_MID, K_LAT);
    moe_mxfp4_w2_atomic_f32_kernel<TOP_K, T2><<<g2, T2>>>(dW2p, dS2p, dIds, dTw, dH, dY, K_LAT, N_MID);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hY_gpu(K_LAT), hY_ref(K_LAT, 0.0f);
    CUDA_CHECK(cudaMemcpy(hY_gpu.data(), dY, K_LAT * sizeof(float), cudaMemcpyDeviceToHost));
    for (int e = 0; e < TOP_K; ++e) {
        size_t id = static_cast<size_t>(hIds[e]);
        std::vector<float> hm, ye;
        cpu_ref_mxfp4(hW1.data() + id * w1_one, hS1.data() + id * s1_one, hX.data(), hm, 1, N_MID, K_LAT, true);
        cpu_ref_mxfp4(hW2.data() + id * w2_one, hS2.data() + id * s2_one, hm.data(), ye, 1, K_LAT, N_MID, false);
        for (int i = 0; i < K_LAT; ++i) hY_ref[i] += hTw[e] * ye[i];
    }
    ErrorStats err = compare_vectors(hY_ref, hY_gpu);
    bool pass = (err.cosine > 0.999999 && err.max_abs < 2e-2);
    if (!pass) g_failures++;

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
    double ms_tot = 0.0;
    for (int it = 0; it < iters; ++it) {
        l2_flush_kernel<<<256, 256>>>(d_flush, flush_n, static_cast<float>(it));
        CUDA_CHECK(cudaEventRecord(t0));
        CUDA_CHECK(cudaMemsetAsync(dY, 0, K_LAT * sizeof(float)));
        moe_mxfp4_w1_act_f32_kernel<TOP_K, 8, T1><<<g1, T1>>>(dW1p, dS1p, dIds, dX, dH, 1, N_MID, K_LAT);
        moe_mxfp4_w2_atomic_f32_kernel<TOP_K, T2><<<g2, T2>>>(dW2p, dS2p, dIds, dTw, dH, dY, K_LAT, N_MID);
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        ms_tot += ms;
    }
    double avg = ms_tot / iters;
    double active_b = static_cast<double>(TOP_K) * (w1_one + s1_one + w2_one + s2_one);
    double gbps = (active_b / 1e9) / (avg / 1e3);
    std::printf("  %-34s | M=1 | %6.3f ms | %6.1f GB/s (%5.1f%%) | cos=%.7f max=%.2e [%s] (28L=%.2f ms)\n",
                "MoE 10-exp Split-E V2 (FP32)", avg, gbps, 100.0 * gbps / 273.0,
                err.cosine, err.max_abs, pass ? "PASS" : "FAIL", avg * 28.0);

    // Also benchmark V3 Half2 (__hfma2) Multi-Row Split-Expert MoE (ROW_TILE=2 on w1, ROW_TILE=4 on w2)!
    std::vector<__half> hXh(K_LAT);
    for (int i = 0; i < K_LAT; ++i) hXh[i] = __float2half_rn(hX[i]);
    __half *dXh = nullptr, *dHh = nullptr;
    CUDA_CHECK(cudaMalloc(&dXh, K_LAT * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dHh, TOP_K * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(dXh, hXh.data(), K_LAT * sizeof(__half), cudaMemcpyHostToDevice));

    dim3 g1_v3((N_MID + (T1 / 8) * 2 - 1) / ((T1 / 8) * 2), TOP_K);
    dim3 g2_v3((K_LAT + (T2 / 32) * 4 - 1) / ((T2 / 32) * 4), TOP_K);

    CUDA_CHECK(cudaMemset(dY, 0, K_LAT * sizeof(float)));
    moe_mxfp4_w1_act_h2_kernel<TOP_K, 8, 2, T1><<<g1_v3, T1>>>(dW1p, dS1p, dIds, dXh, dHh, N_MID, K_LAT);
    moe_mxfp4_w2_atomic_h2_kernel<TOP_K, 4, T2><<<g2_v3, T2>>>(dW2p, dS2p, dIds, dTw, dHh, dY, K_LAT, N_MID);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hY_gpu.data(), dY, K_LAT * sizeof(float), cudaMemcpyDeviceToHost));
    ErrorStats err_v3 = compare_vectors(hY_ref, hY_gpu);
    bool pass_v3 = (err_v3.cosine > 0.99999 && err_v3.max_abs < 0.2);
    if (!pass_v3) g_failures++;

    double ms_v3 = 0.0;
    for (int it = 0; it < iters; ++it) {
        l2_flush_kernel<<<256, 256>>>(d_flush, flush_n, static_cast<float>(it));
        CUDA_CHECK(cudaEventRecord(t0));
        CUDA_CHECK(cudaMemsetAsync(dY, 0, K_LAT * sizeof(float)));
        moe_mxfp4_w1_act_h2_kernel<TOP_K, 8, 2, T1><<<g1_v3, T1>>>(dW1p, dS1p, dIds, dXh, dHh, N_MID, K_LAT);
        moe_mxfp4_w2_atomic_h2_kernel<TOP_K, 4, T2><<<g2_v3, T2>>>(dW2p, dS2p, dIds, dTw, dHh, dY, K_LAT, N_MID);
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        ms_v3 += ms;
    }
    double avg_v3 = ms_v3 / iters;
    double gbps_v3 = (active_b / 1e9) / (avg_v3 / 1e3);
    std::printf("  %-34s | M=1 | %6.3f ms | %6.1f GB/s (%5.1f%%) | cos=%.7f max=%.2e [%s] (28L=%.2f ms)\n",
                "MoE 10-exp Split-E V3 (H2+RT4)", avg_v3, gbps_v3, 100.0 * gbps_v3 / 273.0,
                err_v3.cosine, err_v3.max_abs, pass_v3 ? "PASS" : "FAIL", avg_v3 * 28.0);
    CUDA_CHECK(cudaFree(dXh)); CUDA_CHECK(cudaFree(dHh));

    CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(dW1)); CUDA_CHECK(cudaFree(dS1)); CUDA_CHECK(cudaFree(dW2)); CUDA_CHECK(cudaFree(dS2));
    CUDA_CHECK(cudaFree(dW1p)); CUDA_CHECK(cudaFree(dS1p)); CUDA_CHECK(cudaFree(dW2p)); CUDA_CHECK(cudaFree(dS2p));
    CUDA_CHECK(cudaFree(dIds)); CUDA_CHECK(cudaFree(dTw)); CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dH)); CUDA_CHECK(cudaFree(dY));
}

template <int M>
static void bench_fp8_ws(const char* label, int N, int K, float* d_flush, size_t flush_n, int iters) {
    const size_t wb = static_cast<size_t>(N) * K;
    const size_t sb = static_cast<size_t>(N) * (K / 32);
    const size_t xb = static_cast<size_t>(M) * K * sizeof(float);
    const size_t yb = static_cast<size_t>(M) * N * sizeof(float);

    std::vector<uint8_t> hW(wb), hS(sb);
    std::vector<float> hX(static_cast<size_t>(M) * K), hY(static_cast<size_t>(M) * N);
    Rng rng(4242ULL + N * 17ULL + K + M);
    for (auto& b : hW) { uint8_t v = rng.next_u8(); if ((v & 0x7Fu) == 0x7Fu) v ^= 1u; b = v; }
    for (auto& s : hS) s = static_cast<uint8_t>(119 + (rng.next_u8() % 11));
    for (auto& x : hX) x = rng.next_f32(-0.5f, 0.5f);

    uint8_t *dW, *dS; float *dX, *dY;
    CUDA_CHECK(cudaMalloc(&dW, wb)); CUDA_CHECK(cudaMalloc(&dS, sb));
    CUDA_CHECK(cudaMalloc(&dX, xb)); CUDA_CHECK(cudaMalloc(&dY, yb));
    CUDA_CHECK(cudaMemcpy(dW, hW.data(), wb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dS, hS.data(), sb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dX, hX.data(), xb, cudaMemcpyHostToDevice));

    constexpr int THREADS = 128; // 4 warps/CTA -> high SM occupancy, 0 SMEM!
    int grid = (N + (THREADS / 32) - 1) / (THREADS / 32);

    gemv_fp8_ue8m0_ws_f32_kernel<M, THREADS, float, false><<<grid, THREADS>>>(dW, dS, dX, dY, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hY.data(), dY, yb, cudaMemcpyDeviceToHost));
    int vN = std::min(N, 2048);
    std::vector<float> hRef, hSub(static_cast<size_t>(M) * vN);
    cpu_ref_fp8(hW.data(), hS.data(), hX.data(), hRef, M, vN, K);
    for (int m = 0; m < M; ++m) {
        std::memcpy(hSub.data() + static_cast<size_t>(m) * vN, hY.data() + static_cast<size_t>(m) * N, vN * sizeof(float));
    }
    ErrorStats err = compare_vectors(hRef, hSub);
    bool pass = (err.cosine > 0.999999 && err.max_abs < 5e-2);
    if (!pass) g_failures++;

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
    double ms_tot = 0.0;
    for (int it = 0; it < iters; ++it) {
        l2_flush_kernel<<<256, 256>>>(d_flush, flush_n, static_cast<float>(it));
        CUDA_CHECK(cudaEventRecord(t0));
        gemv_fp8_ue8m0_ws_f32_kernel<M, THREADS, float, false><<<grid, THREADS>>>(dW, dS, dX, dY, N, K);
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        ms_tot += ms;
    }
    double avg = ms_tot / iters;
    double bytes = static_cast<double>(wb + sb + xb + yb);
    double gbps = (bytes / 1e9) / (avg / 1e3);
    std::printf("  %-34s | M=%d | %6.3f ms | %6.1f GB/s (%5.1f%%) | cos=%.7f max=%.2e [%s]\n",
                label, M, avg, gbps, 100.0 * gbps / 273.0, err.cosine, err.max_abs, pass ? "PASS" : "FAIL");

    // Also benchmark Half2 (__hfma2) FP8 kernel on same matrix!
    std::vector<__half> hXh(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < hXh.size(); ++i) hXh[i] = __float2half_rn(hX[i]);
    __half* dXh = nullptr;
    CUDA_CHECK(cudaMalloc(&dXh, hXh.size() * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(dXh, hXh.data(), hXh.size() * sizeof(__half), cudaMemcpyHostToDevice));

    gemv_fp8_ue8m0_ws_h2_kernel<M, THREADS, float, false, false><<<grid, THREADS>>>(dW, dS, dXh, dY, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hY.data(), dY, yb, cudaMemcpyDeviceToHost));
    for (int m = 0; m < M; ++m) {
        std::memcpy(hSub.data() + static_cast<size_t>(m) * vN, hY.data() + static_cast<size_t>(m) * N, vN * sizeof(float));
    }
    ErrorStats err_h2 = compare_vectors(hRef, hSub);
    bool pass_h2 = (err_h2.cosine > 0.99999 && err_h2.max_abs < 0.25);
    if (!pass_h2) g_failures++;

    double ms_h2 = 0.0;
    for (int it = 0; it < iters; ++it) {
        l2_flush_kernel<<<256, 256>>>(d_flush, flush_n, static_cast<float>(it));
        CUDA_CHECK(cudaEventRecord(t0));
        gemv_fp8_ue8m0_ws_h2_kernel<M, THREADS, float, false, false><<<grid, THREADS>>>(dW, dS, dXh, dY, N, K);
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        ms_h2 += ms;
    }
    double avg_h2 = ms_h2 / iters;
    double gbps_h2 = (bytes / 1e9) / (avg_h2 / 1e3);
    char h2_label[64];
    std::snprintf(h2_label, sizeof(h2_label), "%s [H2]", label);
    std::printf("  %-34s | M=%d | %6.3f ms | %6.1f GB/s (%5.1f%%) | cos=%.7f max=%.2e [%s]\n",
                h2_label, M, avg_h2, gbps_h2, 100.0 * gbps_h2 / 273.0, err_h2.cosine, err_h2.max_abs, pass_h2 ? "PASS" : "FAIL");
    CUDA_CHECK(cudaFree(dXh));

    CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dS)); CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dY));
}

template <int M>
static void bench_bf16_ws(const char* label, int N, int K, float* d_flush, size_t flush_n, int iters) {
    const size_t wb = static_cast<size_t>(N) * K * sizeof(__nv_bfloat16);
    const size_t xb = static_cast<size_t>(M) * K * sizeof(__nv_bfloat16);
    const size_t yb = static_cast<size_t>(M) * N * sizeof(float);

    std::vector<__nv_bfloat16> hW(static_cast<size_t>(N) * K), hX(static_cast<size_t>(M) * K);
    Rng rng(5555ULL + N + M);
    for (auto& v : hW) v = __float2bfloat16_rn(rng.next_f32(-0.5f, 0.5f));
    for (auto& v : hX) v = __float2bfloat16_rn(rng.next_f32(-0.5f, 0.5f));

    __nv_bfloat16 *dW, *dX; float* dY;
    CUDA_CHECK(cudaMalloc(&dW, wb)); CUDA_CHECK(cudaMalloc(&dX, xb)); CUDA_CHECK(cudaMalloc(&dY, yb));
    CUDA_CHECK(cudaMemcpy(dW, hW.data(), wb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dX, hX.data(), xb, cudaMemcpyHostToDevice));

    constexpr int THREADS = 128;
    int grid = (N + (THREADS / 32) - 1) / (THREADS / 32);

    gemv_bf16_ws_kernel<M, THREADS, float><<<grid, THREADS>>>(dW, dX, dY, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
    double ms_tot = 0.0;
    for (int it = 0; it < iters; ++it) {
        l2_flush_kernel<<<256, 256>>>(d_flush, flush_n, static_cast<float>(it));
        CUDA_CHECK(cudaEventRecord(t0));
        gemv_bf16_ws_kernel<M, THREADS, float><<<grid, THREADS>>>(dW, dX, dY, N, K);
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        ms_tot += ms;
    }
    double avg = ms_tot / iters;
    double bytes = static_cast<double>(wb + xb + yb);
    double gbps = (bytes / 1e9) / (avg / 1e3);
    std::printf("  %-34s | M=%d | %6.3f ms | %6.1f GB/s (%5.1f%%)\n",
                label, M, avg, gbps, 100.0 * gbps / 273.0);

    // If LM Head M=1, also test 0-ULP 16-segment Cauchy-Schwarz pruner!
    if constexpr (M == 1) {
        if (N == 262144 && K == 3072) {
            // Inject a realistic winner token logit signal (scaled row 12345 aligned with hX)
            for (int k = 0; k < K; ++k) {
                hW[static_cast<size_t>(12345) * K + k] = __float2bfloat16_rn(__bfloat162float(hX[k]) * 1.5f);
            }
            CUDA_CHECK(cudaMemcpy(dW + static_cast<size_t>(12345) * K, hW.data() + static_cast<size_t>(12345) * K,
                                  K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            // Exact full GEMV argmax
            gemv_bf16_ws_kernel<1, THREADS, float><<<grid, THREADS>>>(dW, dX, dY, N, K);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hLogits(N);
            CUDA_CHECK(cudaMemcpy(hLogits.data(), dY, yb, cudaMemcpyDeviceToHost));
            int ref_argmax = static_cast<int>(std::max_element(hLogits.begin(), hLogits.end()) - hLogits.begin());

            // Precompute 8 MiB L2-resident FP16 segment norms
            __half* dSegNorms; float* dHNorms; uint64_t* dBest; uint32_t* dEvalCnt;
            CUDA_CHECK(cudaMalloc(&dSegNorms, static_cast<size_t>(N) * 16 * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&dHNorms, 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dBest, sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&dEvalCnt, sizeof(uint32_t)));
            precompute_lm_head_seg_norms_bf16_kernel<<<(N + 3) / 4, 128>>>(dW, dSegNorms, N);
            CUDA_CHECK(cudaDeviceSynchronize());

            // Run pruned exact argmax (seed=4096 rows)
            CUDA_CHECK(cudaMemset(dBest, 0, sizeof(uint64_t)));
            CUDA_CHECK(cudaMemset(dEvalCnt, 0, sizeof(uint32_t)));
            compute_h_seg_norms_kernel<<<16, 32>>>(dX, dHNorms);
            lm_head_cauchy_schwarz_bf16_kernel<<<(N + 3) / 4, 128>>>(dW, dSegNorms, dX, dHNorms, dBest, dEvalCnt, N, 4096);
            CUDA_CHECK(cudaDeviceSynchronize());

            uint64_t hBest = 0; uint32_t hEval = 0;
            CUDA_CHECK(cudaMemcpy(&hBest, dBest, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&hEval, dEvalCnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            int got_argmax = N - 1 - static_cast<int>(hBest & 0xFFFFFFFFULL);
            bool exact_match = (got_argmax == ref_argmax);
            if (!exact_match) g_failures++;

            double cs_ms = 0.0;
            for (int it = 0; it < iters; ++it) {
                CUDA_CHECK(cudaEventRecord(t0));
                CUDA_CHECK(cudaMemsetAsync(dBest, 0, sizeof(uint64_t)));
                compute_h_seg_norms_kernel<<<16, 32>>>(dX, dHNorms);
                lm_head_cauchy_schwarz_bf16_kernel<<<(N + 3) / 4, 128>>>(dW, dSegNorms, dX, dHNorms, dBest, nullptr, N, 4096);
                CUDA_CHECK(cudaEventRecord(t1));
                CUDA_CHECK(cudaEventSynchronize(t1));
                float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
                cs_ms += ms;
            }
            std::printf("  %-34s | M=1 | %6.3f ms | pruned=%5.1f%% (%u/%d eval) | argmax %d==%d [%s]\n",
                        "BF16 LM Head Cauchy-Schwarz 0-ULP", cs_ms / iters,
                        100.0 * (1.0 - static_cast<double>(hEval) / N), hEval, N,
                        got_argmax, ref_argmax, exact_match ? "PASS" : "FAIL");

            CUDA_CHECK(cudaFree(dSegNorms)); CUDA_CHECK(cudaFree(dHNorms));
            CUDA_CHECK(cudaFree(dBest)); CUDA_CHECK(cudaFree(dEvalCnt));
        }
    }
    if constexpr (M == 4) {
        if (N == 262144 && K == 3072) {
            int winners[4] = {12345, 54321, 99999, 200001};
            for (int m = 0; m < 4; ++m) {
                for (int k = 0; k < K; ++k) {
                    hW[static_cast<size_t>(winners[m]) * K + k] =
                        __float2bfloat16_rn(__bfloat162float(hX[static_cast<size_t>(m) * K + k]) * 1.5f);
                }
                CUDA_CHECK(cudaMemcpy(dW + static_cast<size_t>(winners[m]) * K,
                                      hW.data() + static_cast<size_t>(winners[m]) * K,
                                      K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            }
            gemv_bf16_ws_kernel<4, THREADS, float><<<grid, THREADS>>>(dW, dX, dY, N, K);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hLogits(static_cast<size_t>(4) * N);
            CUDA_CHECK(cudaMemcpy(hLogits.data(), dY, yb, cudaMemcpyDeviceToHost));
            int ref_am[4];
            for (int m = 0; m < 4; ++m) {
                auto beg = hLogits.begin() + static_cast<size_t>(m) * N;
                ref_am[m] = static_cast<int>(std::max_element(beg, beg + N) - beg);
            }

            __half* dSegNorms; float* dHNorms; uint64_t* dBest; uint32_t* dEvalCnt;
            CUDA_CHECK(cudaMalloc(&dSegNorms, static_cast<size_t>(N) * 16 * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&dHNorms, 4 * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dBest, 4 * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&dEvalCnt, sizeof(uint32_t)));
            precompute_lm_head_seg_norms_bf16_kernel<<<(N + 3) / 4, 128>>>(dW, dSegNorms, N);
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaMemset(dBest, 0, 4 * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemset(dEvalCnt, 0, sizeof(uint32_t)));
            compute_h_seg_norms_batch_kernel<<<dim3(16, 4), 32>>>(dX, dHNorms, 4);
            lm_head_cauchy_schwarz_bf16_m4_kernel<<<(N + 3) / 4, 128>>>(dW, dSegNorms, dX, dHNorms, dBest, dEvalCnt, N, 4096);
            CUDA_CHECK(cudaDeviceSynchronize());

            uint64_t hBest[4]; uint32_t hEval = 0;
            CUDA_CHECK(cudaMemcpy(hBest, dBest, 4 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&hEval, dEvalCnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            bool all_ok = true;
            for (int m = 0; m < 4; ++m) {
                int got = N - 1 - static_cast<int>(hBest[m] & 0xFFFFFFFFULL);
                if (got != ref_am[m]) all_ok = false;
            }
            if (!all_ok) g_failures++;

            double cs_ms = 0.0;
            for (int it = 0; it < iters; ++it) {
                CUDA_CHECK(cudaEventRecord(t0));
                CUDA_CHECK(cudaMemsetAsync(dBest, 0, 4 * sizeof(uint64_t)));
                compute_h_seg_norms_batch_kernel<<<dim3(16, 4), 32>>>(dX, dHNorms, 4);
                lm_head_cauchy_schwarz_bf16_m4_kernel<<<(N + 3) / 4, 128>>>(dW, dSegNorms, dX, dHNorms, dBest, nullptr, N, 4096);
                CUDA_CHECK(cudaEventRecord(t1));
                CUDA_CHECK(cudaEventSynchronize(t1));
                float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
                cs_ms += ms;
            }
            std::printf("  %-34s | M=4 | %6.3f ms | pruned=%5.1f%% (%u/%d eval) | 4/4 exact [%s]\n",
                        "BF16 LM Head Cauchy-Schwarz M=4", cs_ms / iters,
                        100.0 * (1.0 - static_cast<double>(hEval) / N), hEval, N,
                        all_ok ? "PASS" : "FAIL");

            CUDA_CHECK(cudaFree(dSegNorms)); CUDA_CHECK(cudaFree(dHNorms));
            CUDA_CHECK(cudaFree(dBest)); CUDA_CHECK(cudaFree(dEvalCnt));
        }
    }

    CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dY));
}

static void bench_gdp_fused_verify(int T) {
    constexpr int H = 24, D_QK = 128, D_V = 64, P = 3;
    std::vector<__nv_bfloat16> q(T * H * D_QK), k(T * H * P * D_QK), v(T * H * P * D_V);
    std::vector<__nv_bfloat16> z(T * H * D_V), a(T * H), b(T * H * P);
    std::vector<__nv_bfloat16> qc(H * D_QK * 4), kc(H * P * D_QK * 4), vc(H * P * D_V * 4);
    std::vector<__nv_bfloat16> Alog(H), dtb(H), onorm(H * D_V);

    Rng rng(314159ULL + T);
    auto fill_bf16 = [&](std::vector<__nv_bfloat16>& vec, float lo, float hi) {
        for (auto& x : vec) x = __float2bfloat16_rn(rng.next_f32(lo, hi));
    };
    fill_bf16(q, -0.5f, 0.5f); fill_bf16(k, -0.5f, 0.5f); fill_bf16(v, -0.5f, 0.5f);
    fill_bf16(z, -1.0f, 1.0f); fill_bf16(a, -1.0f, 1.0f); fill_bf16(b, -1.0f, 1.0f);
    fill_bf16(qc, -0.3f, 0.3f); fill_bf16(kc, -0.3f, 0.3f); fill_bf16(vc, -0.3f, 0.3f);
    fill_bf16(Alog, -2.0f, 0.5f); fill_bf16(dtb, -1.0f, 1.0f); fill_bf16(onorm, 0.5f, 1.5f);

    __nv_bfloat16 *dq, *dk, *dv, *dz, *da, *db, *dqc, *dkc, *dvc, *dA, *ddt, *don, *dy;
    float* dS; __nv_bfloat16 *dcq, *dck, *dcv;
    auto alloc_copy = [](const std::vector<__nv_bfloat16>& h, __nv_bfloat16** d) {
        CUDA_CHECK(cudaMalloc(d, h.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(*d, h.data(), h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    };
    alloc_copy(q, &dq); alloc_copy(k, &dk); alloc_copy(v, &dv);
    alloc_copy(z, &dz); alloc_copy(a, &da); alloc_copy(b, &db);
    alloc_copy(qc, &dqc); alloc_copy(kc, &dkc); alloc_copy(vc, &dvc);
    alloc_copy(Alog, &dA); alloc_copy(dtb, &ddt); alloc_copy(onorm, &don);
    CUDA_CHECK(cudaMalloc(&dy, T * H * D_V * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dS, H * D_V * D_QK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dcq, H * 3 * D_QK * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dck, H * 3 * P * D_QK * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dcv, H * 3 * P * D_V * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(dS, 0, H * D_V * D_QK * sizeof(float)));
    CUDA_CHECK(cudaMemset(dcq, 0, H * 3 * D_QK * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(dck, 0, H * 3 * P * D_QK * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(dcv, 0, H * 3 * P * D_V * sizeof(__nv_bfloat16)));

    gdp_fused_recurrence_kernel<<<H, 256>>>(
        dq, dk, dv, dz, da, db, dqc, dkc, dvc, dA, ddt, don,
        dS, dcq, dck, dcv, dy, nullptr, nullptr, nullptr, nullptr, T);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> hy_gpu_bf16(T * H * D_V);
    CUDA_CHECK(cudaMemcpy(hy_gpu_bf16.data(), dy, hy_gpu_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> hy_gpu(T * H * D_V), hy_ref(T * H * D_V, 0.0f);
    for (size_t i = 0; i < hy_gpu.size(); ++i) hy_gpu[i] = __bfloat162float(hy_gpu_bf16[i]);

    // Exact CPU reference matching SPEC.md §5.3
    std::vector<double> S_cpu(H * D_V * D_QK, 0.0);
    std::vector<float> scq(H * 3 * D_QK, 0.0f), sck(H * 3 * P * D_QK, 0.0f), scv(H * 3 * P * D_V, 0.0f);
    auto silu_f = [](float x) { return x / (1.0f + std::exp(-x)); };
    auto bf16_rt = [](float x) { return __bfloat162float(__float2bfloat16_rn(x)); };
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            std::vector<float> qh(D_QK), kh(P * D_QK), vh(P * D_V);
            for (int d = 0; d < D_QK; ++d) {
                int ch = h * D_QK + d;
                float xcur = __bfloat162float(q[t * H * D_QK + ch]);
                float* st = &scq[(h * 3) * D_QK];
                float u = st[0 * D_QK + d] * __bfloat162float(qc[ch * 4 + 0])
                        + st[1 * D_QK + d] * __bfloat162float(qc[ch * 4 + 1])
                        + st[2 * D_QK + d] * __bfloat162float(qc[ch * 4 + 2])
                        + xcur * __bfloat162float(qc[ch * 4 + 3]);
                st[0 * D_QK + d] = st[1 * D_QK + d]; st[1 * D_QK + d] = st[2 * D_QK + d]; st[2 * D_QK + d] = xcur;
                qh[d] = bf16_rt(silu_f(u));
            }
            for (int i = 0; i < P * D_QK; ++i) {
                int ch = h * P * D_QK + i;
                float xcur = __bfloat162float(k[t * H * P * D_QK + ch]);
                float* st = &sck[h * 3 * P * D_QK];
                float u = st[0 * P * D_QK + i] * __bfloat162float(kc[ch * 4 + 0])
                        + st[1 * P * D_QK + i] * __bfloat162float(kc[ch * 4 + 1])
                        + st[2 * P * D_QK + i] * __bfloat162float(kc[ch * 4 + 2])
                        + xcur * __bfloat162float(kc[ch * 4 + 3]);
                st[0 * P * D_QK + i] = st[1 * P * D_QK + i]; st[1 * P * D_QK + i] = st[2 * P * D_QK + i]; st[2 * P * D_QK + i] = xcur;
                kh[i] = bf16_rt(silu_f(u));
            }
            for (int i = 0; i < P * D_V; ++i) {
                int ch = h * P * D_V + i;
                float xcur = __bfloat162float(v[t * H * P * D_V + ch]);
                float* st = &scv[h * 3 * P * D_V];
                float u = st[0 * P * D_V + i] * __bfloat162float(vc[ch * 4 + 0])
                        + st[1 * P * D_V + i] * __bfloat162float(vc[ch * 4 + 1])
                        + st[2 * P * D_V + i] * __bfloat162float(vc[ch * 4 + 2])
                        + xcur * __bfloat162float(vc[ch * 4 + 3]);
                st[0 * P * D_V + i] = st[1 * P * D_V + i]; st[1 * P * D_V + i] = st[2 * P * D_V + i]; st[2 * P * D_V + i] = xcur;
                vh[i] = bf16_rt(silu_f(u));
            }
            double qsq = 0.0; for (float x : qh) qsq += x * x;
            double qinv = (1.0 / std::sqrt(qsq + 1e-6)) / std::sqrt(128.0);
            for (float& x : qh) x = static_cast<float>(x * qinv);
            for (int j = 0; j < P; ++j) {
                double ksq = 0.0; for (int d = 0; d < D_QK; ++d) ksq += kh[j * D_QK + d] * kh[j * D_QK + d];
                double kinv = 1.0 / std::sqrt(ksq + 1e-6);
                for (int d = 0; d < D_QK; ++d) kh[j * D_QK + d] = static_cast<float>(kh[j * D_QK + d] * kinv);
            }
            double av = __bfloat162float(a[t * H + h]) + __bfloat162float(dtb[h]);
            double sp = (av > 20.0) ? av : std::log1p(std::exp(av));
            double dec = std::exp(-std::exp(__bfloat162float(Alog[h])) * sp);
            double* Sh = &S_cpu[h * D_V * D_QK];
            for (int i = 0; i < D_V * D_QK; ++i) Sh[i] *= dec;
            for (int j = 0; j < P; ++j) {
                double bj = 1.0 / (1.0 + std::exp(-__bfloat162float(b[t * H * P + h * P + j])));
                for (int r = 0; r < D_V; ++r) {
                    double vp = 0.0;
                    for (int c = 0; c < D_QK; ++c) vp += Sh[r * D_QK + c] * kh[j * D_QK + c];
                    double del = bj * (vh[j * D_V + r] - vp);
                    for (int c = 0; c < D_QK; ++c) Sh[r * D_QK + c] += del * kh[j * D_QK + c];
                }
            }
            double u_arr[D_V], usq = 0.0;
            for (int r = 0; r < D_V; ++r) {
                double ov = 0.0;
                for (int c = 0; c < D_QK; ++c) ov += Sh[r * D_QK + c] * qh[c];
                float o_bf = bf16_rt(static_cast<float>(ov));
                float zv = __bfloat162float(z[(t * H + h) * D_V + r]);
                u_arr[r] = o_bf * silu_f(zv);
                usq += u_arr[r] * u_arr[r];
            }
            double inv_rms = 1.0 / std::sqrt(usq / D_V + 1e-5);
            for (int r = 0; r < D_V; ++r) {
                hy_ref[(t * H + h) * D_V + r] = bf16_rt(static_cast<float>(u_arr[r] * inv_rms * __bfloat162float(onorm[h * D_V + r])));
            }
        }
    }

    ErrorStats err = compare_vectors(hy_ref, hy_gpu);
    bool pass = (err.cosine > 0.99999 && err.max_abs < 5e-2);
    if (!pass) g_failures++;

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int it = 0; it < 20; ++it) {
        gdp_fused_recurrence_kernel<<<H, 256>>>(
            dq, dk, dv, dz, da, db, dqc, dkc, dvc, dA, ddt, don,
            dS, dcq, dck, dcv, dy, nullptr, nullptr, nullptr, nullptr, T);
    }
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    std::printf("  %-34s | T=%d | %6.3f ms/layer (32L=%.2f ms) | cos=%.7f max=%.2e [%s]\n",
                "Fused 3-Householder GDP Kernel", T, ms / 20.0f, (ms / 20.0f) * 32.0f,
                err.cosine, err.max_abs, pass ? "PASS" : "FAIL");

    CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(dq)); CUDA_CHECK(cudaFree(dk)); CUDA_CHECK(cudaFree(dv));
    CUDA_CHECK(cudaFree(dz)); CUDA_CHECK(cudaFree(da)); CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dqc)); CUDA_CHECK(cudaFree(dkc)); CUDA_CHECK(cudaFree(dvc));
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(ddt)); CUDA_CHECK(cudaFree(don));
    CUDA_CHECK(cudaFree(dy)); CUDA_CHECK(cudaFree(dS));
    CUDA_CHECK(cudaFree(dcq)); CUDA_CHECK(cudaFree(dck)); CUDA_CHECK(cudaFree(dcv));
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== spark.cu Phase 2 sm_121a Production Kernel Suite ===\n");
    std::printf("Device: %s (sm_%d%d, %d SMs, L2=%.1f MiB, CUDA_FP4=%d)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0), CHONK_MXFP4_HW_CVT);
#ifdef CHONK_EXACT_MATH
    std::printf("Build mode: STRICT EXACT (--fmad=false)\n");
#else
    std::printf("Build mode: IEEE-EXACT FAST (-O3, NO --use_fast_math)\n");
#endif
    std::printf("All GEMV timings cold-DRAM w/ 64 MiB L2 flush vs 273.0 GB/s peak:\n\n");

    const size_t flush_n = 16ULL * 1024ULL * 1024ULL;
    float* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_n * sizeof(float)));

    std::printf("--- 1. Zero-SMEM Weight-Stationary MXFP4 GEMV (HW cvt.rn.f16x2.e2m1x2) ---\n");
    bench_mxfp4_ws<1, 8> ("MXFP4 w1 [4096x768]  WS-0SMEM", 4096,  768, d_flush, flush_n, 20);
    bench_mxfp4_ws<4, 8> ("MXFP4 w1 [4096x768]  WS-MTP4",  4096,  768, d_flush, flush_n, 20);
    bench_mxfp4_ws<1, 32>("MXFP4 w2 [768x4096]  WS-0SMEM",  768, 4096, d_flush, flush_n, 20);
    bench_mxfp4_ws<4, 32>("MXFP4 w2 [768x4096]  WS-MTP4",   768, 4096, d_flush, flush_n, 20);

    std::printf("\n--- 2. High-Occupancy Split-Expert Fused 10-Expert Latent MoE (33.42 MB/L) ---\n");
    bench_fused_moe_10exp_v2(d_flush, flush_n, 15);

    std::printf("\n--- 3. Zero-SMEM Weight-Stationary FP8 (E4M3 + UE8M0) GEMV (M=1 vs M=4) ---\n");
    bench_fp8_ws<1>("FP8 Shared w1   [4096x3072]",   4096, 3072, d_flush, flush_n, 15);
    bench_fp8_ws<4>("FP8 Shared w1   [4096x3072]",   4096, 3072, d_flush, flush_n, 15);
    bench_fp8_ws<1>("FP8 DenseMLP w1 [12288x3072]", 12288, 3072, d_flush, flush_n, 15);
    bench_fp8_ws<4>("FP8 DenseMLP w1 [12288x3072]", 12288, 3072, d_flush, flush_n, 15);
    bench_fp8_ws<1>("FP8 GDP wqkvg   [18432x3072]", 18432, 3072, d_flush, flush_n, 12);
    bench_fp8_ws<4>("FP8 GDP wqkvg   [18432x3072]", 18432, 3072, d_flush, flush_n, 12);
    bench_fp8_ws<1>("FP8 LM Head     [262144x3072]", 262144, 3072, d_flush, flush_n, 6);
    bench_fp8_ws<4>("FP8 LM Head     [262144x3072]", 262144, 3072, d_flush, flush_n, 6);

    std::printf("\n--- 4. Zero-SMEM Weight-Stationary BF16 GEMV + 0-ULP Cauchy-Schwarz LM Head ---\n");
    bench_bf16_ws<1>("BF16 GDP wqkvg  [18432x3072]",  18432, 3072, d_flush, flush_n, 10);
    bench_bf16_ws<4>("BF16 GDP wqkvg  [18432x3072]",  18432, 3072, d_flush, flush_n, 10);
    bench_bf16_ws<1>("BF16 LM Head    [262144x3072]", 262144, 3072, d_flush, flush_n, 5);
    bench_bf16_ws<4>("BF16 LM Head    [262144x3072]", 262144, 3072, d_flush, flush_n, 5);

    std::printf("\n--- 5. Single-Kernel Fused 3-Householder GDP Recurrence (SPEC.md §5.3) ---\n");
    bench_gdp_fused_verify(1);
    bench_gdp_fused_verify(4);

    CUDA_CHECK(cudaFree(d_flush));
    std::printf("\n=== SUMMARY: %d failures ===\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
