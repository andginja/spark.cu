// Focused regression for DFlash2 noise/norm/rope kernels with head_dim < 128:
// early exits must be block-uniform so every thread reaches __syncthreads() and
// full-warp shuffles, and all d >= head_dim lanes must contribute zero.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "kernels_dflash2.cuh"

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(err__));                                     \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

static float rand_f32(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return static_cast<float>((s >> 8) & 0xFFFFFFu) / 8388608.0f - 1.0f;
}
static __nv_bfloat16 rand_bf16(uint32_t& s) {
    return __float2bfloat16(rand_f32(s));
}

static bool run_head_dim_case(int head_dim) {
    constexpr int kQHeads = 2;
    constexpr int kKVHeads = 1;
    constexpr int kBlk = 3;
    constexpr int kB = 2;
    constexpr int kM = kB * kBlk;
    constexpr float kEps = 1e-6f;
    constexpr float kTheta = 10000.0f;
    const int q_dim = kQHeads * head_dim;
    const int kv_dim = kKVHeads * head_dim;
    const int qkv_dim = q_dim + 2 * kv_dim;
    uint32_t rng = 0x1234ABCDu ^ static_cast<uint32_t>(head_dim * 31);

    std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(kM) * qkv_dim);
    std::vector<__nv_bfloat16> h_qn(head_dim), h_kn(head_dim);
    std::vector<int32_t> h_ctx(kB);
    for (auto& v : h_qkv) v = rand_bf16(rng);
    for (auto& v : h_qn)  v = __float2bfloat16(0.5f + 0.5f * std::fabs(rand_f32(rng)));
    for (auto& v : h_kn)  v = __float2bfloat16(0.5f + 0.5f * std::fabs(rand_f32(rng)));
    for (int b = 0; b < kB; ++b) h_ctx[b] = 17 + b * 101;

    // CPU reference for noise QKV norm+rope (matches kernel math in float).
    auto ref_noise = [&](int b, int local_t, bool is_q, int h, int d) -> float {
        const int flat = b * kBlk + local_t;
        const __nv_bfloat16* row = h_qkv.data() + static_cast<size_t>(flat) * qkv_dim;
        const __nv_bfloat16* norm_w = is_q ? h_qn.data() : h_kn.data();
        double ss = 0.0;
        for (int i = 0; i < head_dim; ++i) {
            const float x = __bfloat162float(is_q ? row[h * head_dim + i]
                                                  : row[q_dim + h * head_dim + i]);
            ss += static_cast<double>(x) * static_cast<double>(x);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / head_dim) + kEps);
        auto xn = [&](int i) -> float {
            const float x = __bfloat162float(is_q ? row[h * head_dim + i]
                                                  : row[q_dim + h * head_dim + i]);
            return x * inv * __bfloat162float(norm_w[i]);
        };
        const int half = head_dim >> 1;
        const int pos = h_ctx[b] + local_t;
        if (d < half) {
            const float freq = std::pow(kTheta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
            float s, c;
            sincosf(static_cast<float>(pos) * freq, &s, &c);
            return xn(d) * c - xn(d + half) * s;
        }
        const int i = d - half;
        const float freq = std::pow(kTheta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        float s, c;
        sincosf(static_cast<float>(pos) * freq, &s, &c);
        return xn(d) * c + xn(i) * s;
    };

    __nv_bfloat16 *d_qkv = nullptr, *d_qn = nullptr, *d_kn = nullptr;
    __nv_bfloat16 *d_qb = nullptr, *d_kb = nullptr, *d_vb = nullptr;
    __nv_bfloat16 *d_qs = nullptr, *d_ks = nullptr, *d_vs = nullptr;
    int32_t* d_ctx = nullptr;
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_qn, head_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kn, head_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_qb, static_cast<size_t>(kM) * q_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kb, static_cast<size_t>(kM) * kv_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vb, static_cast<size_t>(kM) * kv_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_qs, static_cast<size_t>(kM) * q_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ks, static_cast<size_t>(kM) * kv_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vs, static_cast<size_t>(kM) * kv_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ctx, kB * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), head_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), head_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ctx, h_ctx.data(), kB * sizeof(int32_t), cudaMemcpyHostToDevice));

    chonk::launch_dflash_noise_qkv_norm_rope_batch(
        d_qkv, d_qn, d_kn, d_qb, d_kb, d_vb, d_ctx,
        kB, kBlk, kQHeads, kKVHeads, head_dim, 1, kEps, kTheta, 0, nullptr);
    for (int b = 0; b < kB; ++b) {
        chonk::dflash_noise_qkv_norm_rope_kernel<<<dim3(kQHeads + kKVHeads, kBlk), 128>>>(
            d_qkv + static_cast<size_t>(b) * kBlk * qkv_dim, d_qn, d_kn,
            d_qs + static_cast<size_t>(b) * kBlk * q_dim,
            d_ks + static_cast<size_t>(b) * kBlk * kv_dim,
            d_vs + static_cast<size_t>(b) * kBlk * kv_dim,
            kBlk, kQHeads, kKVHeads, head_dim,
            h_ctx[b], nullptr, 1, kEps, kTheta, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> qb(static_cast<size_t>(kM) * q_dim), qs(qb.size());
    std::vector<__nv_bfloat16> kb(static_cast<size_t>(kM) * kv_dim), ks(kb.size());
    std::vector<__nv_bfloat16> vb(static_cast<size_t>(kM) * kv_dim), vs(vb.size());
    CUDA_CHECK(cudaMemcpy(qb.data(), d_qb, qb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(qs.data(), d_qs, qs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(kb.data(), d_kb, kb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ks.data(), d_ks, ks.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(vb.data(), d_vb, vb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(vs.data(), d_vs, vs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    float max_diff = 0.0f;
    for (int b = 0; b < kB; ++b) {
        for (int t = 0; t < kBlk; ++t) {
            const int flat = b * kBlk + t;
            for (int h = 0; h < kQHeads; ++h) {
                for (int d = 0; d < head_dim; ++d) {
                    const size_t idx = static_cast<size_t>(flat) * q_dim + h * head_dim + d;
                    if (std::memcmp(&qb[idx], &qs[idx], sizeof(__nv_bfloat16)) != 0) {
                        std::fprintf(stderr, "[FAIL] single/batch mismatch q hd=%d flat=%d h=%d d=%d\n",
                                     head_dim, flat, h, d);
                        return false;
                    }
                    const float ref = ref_noise(b, t, true, h, d);
                    max_diff = std::fmax(max_diff, std::fabs(__bfloat162float(qb[idx]) - ref));
                }
            }
            for (int h = 0; h < kKVHeads; ++h) {
                for (int d = 0; d < head_dim; ++d) {
                    const size_t idx = static_cast<size_t>(flat) * kv_dim + h * head_dim + d;
                    if (std::memcmp(&kb[idx], &ks[idx], sizeof(__nv_bfloat16)) != 0 ||
                        std::memcmp(&vb[idx], &vs[idx], sizeof(__nv_bfloat16)) != 0) {
                        std::fprintf(stderr, "[FAIL] single/batch mismatch k/v hd=%d\n", head_dim);
                        return false;
                    }
                    const float ref_k = ref_noise(b, t, false, h, d);
                    max_diff = std::fmax(max_diff, std::fabs(__bfloat162float(kb[idx]) - ref_k));
                    const int flat_idx = flat * qkv_dim + q_dim + kv_dim + h * head_dim + d;
                    if (std::memcmp(&vb[idx], &h_qkv[flat_idx], sizeof(__nv_bfloat16)) != 0) {
                        std::fprintf(stderr, "[FAIL] V copy mismatch hd=%d\n", head_dim);
                        return false;
                    }
                }
            }
        }
    }

    // Context BF16 store kernel: compare against CPU norm+rope and slot ring placement.
    constexpr int kRing = 16;
    constexpr int kN = 5;
    const int kv_dim_ctx = kKVHeads * head_dim;
    std::vector<__nv_bfloat16> h_kvin(static_cast<size_t>(kN) * 2 * kv_dim_ctx);
    for (auto& v : h_kvin) v = rand_bf16(rng);
    __nv_bfloat16 *d_kvin = nullptr, *d_kc = nullptr, *d_vc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kvin, h_kvin.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kc, static_cast<size_t>(kRing) * kv_dim_ctx * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vc, static_cast<size_t>(kRing) * kv_dim_ctx * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_kc, 0, static_cast<size_t>(kRing) * kv_dim_ctx * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_vc, 0, static_cast<size_t>(kRing) * kv_dim_ctx * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_kvin, h_kvin.data(), h_kvin.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    const int pos_start = 11;
    chonk::dflash_ctx_kv_norm_rope_store_kernel<<<dim3(kKVHeads, kN), 128>>>(
        d_kvin, d_kn, d_kc, d_vc, kN, kKVHeads, head_dim,
        pos_start, nullptr, kRing, kRing, 1, kEps, kTheta, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> kc(static_cast<size_t>(kRing) * kv_dim_ctx), vc(kc.size());
    CUDA_CHECK(cudaMemcpy(kc.data(), d_kc, kc.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(vc.data(), d_vc, vc.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (int t = 0; t < kN; ++t) {
        const int pos = pos_start + t;
        const int slot = pos % kRing;
        const __nv_bfloat16* row = h_kvin.data() + static_cast<size_t>(t) * 2 * kv_dim_ctx;
        for (int h = 0; h < kKVHeads; ++h) {
            double ss = 0.0;
            for (int i = 0; i < head_dim; ++i) {
                const float x = __bfloat162float(row[h * head_dim + i]);
                ss += static_cast<double>(x) * static_cast<double>(x);
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / head_dim) + kEps);
            auto xn = [&](int i) -> float {
                return __bfloat162float(row[h * head_dim + i]) * inv * __bfloat162float(h_kn[i]);
            };
            const int half = head_dim >> 1;
            for (int d = 0; d < head_dim; ++d) {
                float ref = 0.0f;
                if (d < half) {
                    const float freq = std::pow(kTheta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
                    float s, c;
                    sincosf(static_cast<float>(pos) * freq, &s, &c);
                    ref = xn(d) * c - xn(d + half) * s;
                } else {
                    const int i = d - half;
                    const float freq = std::pow(kTheta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
                    float s, c;
                    sincosf(static_cast<float>(pos) * freq, &s, &c);
                    ref = xn(d) * c + xn(i) * s;
                }
                const size_t idx = static_cast<size_t>(slot) * kv_dim_ctx + h * head_dim + d;
                max_diff = std::fmax(max_diff, std::fabs(__bfloat162float(kc[idx]) - ref));
                const __nv_bfloat16 v_ref = row[kv_dim_ctx + h * head_dim + d];
                if (std::memcmp(&vc[idx], &v_ref, sizeof(__nv_bfloat16)) != 0) {
                    std::fprintf(stderr, "[FAIL] ctx V mismatch hd=%d t=%d h=%d d=%d\n", head_dim, t, h, d);
                    return false;
                }
            }
        }
    }

    cudaFree(d_qkv); cudaFree(d_qn); cudaFree(d_kn);
    cudaFree(d_qb); cudaFree(d_kb); cudaFree(d_vb);
    cudaFree(d_qs); cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_ctx);
    cudaFree(d_kvin); cudaFree(d_kc); cudaFree(d_vc);

    const bool ok = std::isfinite(max_diff) && max_diff <= 2e-2f;
    std::printf("[%s] DFlash2 noise/context norm+rope head_dim=%d (uniform barriers, max_diff=%.4g)\n",
                ok ? "PASS" : "FAIL", head_dim, max_diff);
    return ok;
}

int main() {
    bool ok = true;
    ok &= run_head_dim_case(64);
    ok &= run_head_dim_case(96);
    if (!ok) {
        std::fprintf(stderr, "DFLASH2 HEAD_DIM REGRESSION FAILED\n");
        return 1;
    }
    std::printf("ALL DFLASH2 HEAD_DIM REGRESSION TESTS PASSED!\n");
    return 0;
}
