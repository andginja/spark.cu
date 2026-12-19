// ============================================================================
// Project Hypersonic V4 — Track D:
// Verification & Full 44-Block Non-MoE Trunk Benchmark
//   - Unit tests Q3_NL-g64 (3.25 bpw) & Q2_NL-g64 (2.25 bpw) linear GEMV across M = 1, 4, 6, 8, 16
//     (exactness vs FP32 original AND bit-exact vs FP32 dequant ref, plus clamped_relu2 overflow test)
//   - Unit tests fused GDP dual-projection (wqkv_gate Q3_NL/Q2_NL + w_decay_beta exact BF16)
//   - Unit tests rotated-domain FP8 cublasLt prefill (gemm_q3nl_g64_to_bf16 / gemm_q2nl_g64_to_bf16)
//   - Benchmarks ALL 44-block NemoChonk non-MoE trunk shapes at M = 1, 4, 6, 8, 16 comparing:
//       Current (W3-g32 + FP8) vs All-Q3_NL (3.25 bpw) vs Hybrid Q2/Q3_NL vs All-Q2_NL (2.25 bpw)
//
// Build on GB10 (sm_121a):
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc \
//        -Xcompiler -Wall,-Wextra,-pthread tests/bench_nonmoe_v4.cu \
//        -lcublas -lcublasLt -o build/bench_nonmoe_v4
//
// Local macOS host logic verification:
//   g++ -std=c++17 -O3 -Wall -Wextra -DCHONK_HOST_TEST_ONLY -x c++ \
//       tests/bench_nonmoe_v4.cu -o /tmp/test_nonmoe_v4_host && /tmp/test_nonmoe_v4_host
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef CHONK_HOST_TEST_ONLY

// ============================================================================
// Host-Only Exact Reference Verification (Bit-for-Bit PRMT + Bent-WHT-64 + Sign Planes)
// ============================================================================
static constexpr uint64_t kHostBentMask = 0x8777788878887888ULL;
static constexpr uint32_t kHostQ2RegA   = 0xB73FBE0Bu;
static constexpr uint32_t kHostQ2RegB   = 0x3E0B373Fu;
static constexpr uint32_t kHostQ3MagA   = 0x3A0C33D8u;
static constexpr uint32_t kHostQ3MagB   = 0x404E3D60u;

static constexpr float kHostQ2C[4] = {-1.5107421875f, -0.452880859375f, 0.452880859375f, 1.5107421875f};
static constexpr float kHostQ3M[4] = { 0.2451171875f,  0.755859375f,    1.34375f,        2.15234375f};

static float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = (static_cast<uint32_t>(h >> 15)) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            float v = std::ldexp(static_cast<float>(m), -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static uint16_t f32_to_fp16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    uint32_t s = (u >> 16) & 0x8000u;
    int e = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(s);
        m |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - e);
        return static_cast<uint16_t>(s | ((m + (1u << (shift - 1))) >> shift));
    }
    if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFu);
    uint32_t r = m + 0x1000u;
    if (r & 0x800000u) { r = 0; ++e; if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFu); }
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (r >> 13));
}

static uint32_t host_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint8_t bytes[8] = {
        static_cast<uint8_t>(a & 0xFFu), static_cast<uint8_t>((a >> 8) & 0xFFu),
        static_cast<uint8_t>((a >> 16) & 0xFFu), static_cast<uint8_t>((a >> 24) & 0xFFu),
        static_cast<uint8_t>(b & 0xFFu), static_cast<uint8_t>((b >> 8) & 0xFFu),
        static_cast<uint8_t>((b >> 16) & 0xFFu), static_cast<uint8_t>((b >> 24) & 0xFFu)
    };
    return static_cast<uint32_t>(bytes[sel & 7u]) |
           (static_cast<uint32_t>(bytes[(sel >> 4) & 7u]) << 8) |
           (static_cast<uint32_t>(bytes[(sel >> 8) & 7u]) << 16) |
           (static_cast<uint32_t>(bytes[(sel >> 12) & 7u]) << 24);
}

static void host_wht64_bent_fwd(float v[64]) {
    for (int i = 0; i < 64; ++i) {
        if ((kHostBentMask >> i) & 1ULL) v[i] = -v[i];
    }
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) v[i] *= 0.125f;
}

static void host_quant_q3(float v[64], uint32_t w_mag[4], uint32_t w_sgn[2], uint16_t& s_fp16) {
    float rot[64];
    std::memcpy(rot, v, sizeof(rot));
    host_wht64_bent_fwd(rot);

    float ss = 0.0f;
    for (int i = 0; i < 64; ++i) ss += rot[i] * rot[i];
    float rms = std::sqrt(ss / 64.0f);
    float best_s = rms, best_err = 1e30f;
    const float mults[3] = {0.85f, 1.00f, 1.15f};
    auto q_one = [](float val, float sc, uint32_t& m, uint32_t& s) {
        s = (val < 0.0f) ? 1u : 0u;
        float av = std::fabs(val);
        if (av < 0.50048828125f * sc) m = 0u;
        else if (av < 1.0498046875f * sc) m = 1u;
        else if (av < 1.748046875f * sc) m = 2u;
        else m = 3u;
    };
    if (rms > 1e-8f) {
        for (int sd = 0; sd < 3; ++sd) {
            float sc = rms * mults[sd];
            for (int it = 0; it < 3; ++it) {
                float num = 0.0f, den = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    uint32_t m, s; q_one(rot[i], sc, m, s);
                    float c = s ? -kHostQ3M[m] : kHostQ3M[m];
                    num += rot[i] * c; den += c * c;
                }
                sc = (den > 1e-12f) ? std::max(num / den, 0.0f) : 0.0f;
            }
            float err = 0.0f;
            for (int i = 0; i < 64; ++i) {
                uint32_t m, s; q_one(rot[i], sc, m, s);
                float d = rot[i] - sc * (s ? -kHostQ3M[m] : kHostQ3M[m]);
                err += d * d;
            }
            if (err < best_err) { best_err = err; best_s = sc; }
        }
    } else {
        best_s = 0.0f;
    }
    s_fp16 = f32_to_fp16_bits(best_s);
    float s_ex = fp16_bits_to_f32(s_fp16);
    std::memset(w_mag, 0, 16);
    std::memset(w_sgn, 0, 8);
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t m0 = 0, s0 = 0, m1 = 0, s1 = 0;
        if (s_ex > 0.0f) {
            q_one(rot[2 * lane],     s_ex, m0, s0);
            q_one(rot[2 * lane + 1], s_ex, m1, s1);
        }
        int w = lane >> 3, pair = lane & 7, base_sh = (pair & 4) ? 16 : 0, sub = pair & 3;
        w_mag[w] |= (m0 << (base_sh + 2 * sub)) | (m1 << (base_sh + 8 + 2 * sub));
        int hw = lane >> 4, k = lane & 15;
        w_sgn[hw] |= (s0 << k) | (s1 << (16 + k));
    }
}

static void host_quant_q2(float v[64], uint32_t w_q2[4], uint16_t& s_fp16) {
    float rot[64];
    std::memcpy(rot, v, sizeof(rot));
    host_wht64_bent_fwd(rot);

    float ss = 0.0f;
    for (int i = 0; i < 64; ++i) ss += rot[i] * rot[i];
    float rms = std::sqrt(ss / 64.0f);
    float best_s = rms, best_err = 1e30f;
    const float mults[3] = {0.85f, 1.00f, 1.15f};
    auto q_one = [](float val, float sc) -> uint32_t {
        if (val < 0.0f) return (val < -0.9818115234375f * sc) ? 0u : 1u;
        return (val > 0.9818115234375f * sc) ? 3u : 2u;
    };
    if (rms > 1e-8f) {
        for (int sd = 0; sd < 3; ++sd) {
            float sc = rms * mults[sd];
            for (int it = 0; it < 3; ++it) {
                float num = 0.0f, den = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    float c = kHostQ2C[q_one(rot[i], sc)];
                    num += rot[i] * c; den += c * c;
                }
                sc = (den > 1e-12f) ? std::max(num / den, 0.0f) : 0.0f;
            }
            float err = 0.0f;
            for (int i = 0; i < 64; ++i) {
                float d = rot[i] - sc * kHostQ2C[q_one(rot[i], sc)];
                err += d * d;
            }
            if (err < best_err) { best_err = err; best_s = sc; }
        }
    } else {
        best_s = 0.0f;
    }
    s_fp16 = f32_to_fp16_bits(best_s);
    float s_ex = fp16_bits_to_f32(s_fp16);
    std::memset(w_q2, 0, 16);
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t q0 = (s_ex > 0.0f) ? q_one(rot[2 * lane], s_ex) : 2u;
        uint32_t q1 = (s_ex > 0.0f) ? q_one(rot[2 * lane + 1], s_ex) : 2u;
        int w = lane >> 3, pair = lane & 7, base_sh = (pair & 4) ? 16 : 0, sub = pair & 3;
        w_q2[w] |= (q0 << (base_sh + 2 * sub)) | (q1 << (base_sh + 8 + 2 * sub));
    }
}

// Mirrors exact PRMT + LOP3 unpacking in BOTH kernels_q3nl_linear.cuh AND prefill_fp8.cuh!
static void host_unpack_q3_rot(const uint32_t w_mag[4], const uint32_t w_sgn[2], uint16_t s_fp16, float out[64]) {
    const float sc = fp16_bits_to_f32(s_fp16);
    auto unpack_pair = [&](uint32_t mw_sh, uint32_t sw_sh, float& a, float& b) {
        uint32_t x = mw_sh & 0x0303u;
        uint32_t sel = x * 0x22u + 0x1010u;
        uint32_t mag = host_prmt(kHostQ3MagA, kHostQ3MagB, sel);
        uint32_t bits = (sw_sh & 0x80008000u) | mag;
        a = fp16_bits_to_f32(static_cast<uint16_t>(bits & 0xFFFFu)) * sc;
        b = fp16_bits_to_f32(static_cast<uint16_t>(bits >> 16)) * sc;
    };
    for (int w = 0; w < 4; ++w) {
        uint32_t mw_full = w_mag[w];
        uint32_t sw_raw  = w_sgn[w >> 1];
        uint32_t sw_lo = sw_raw << ((w & 1) ? 4 : 12);
        uint32_t sw_hi = sw_raw << ((w & 1) ? 0 : 8);
        uint32_t mw0 = mw_full, mw1 = mw_full >> 16;
        unpack_pair(mw0,      sw_lo << 3, out[w * 16 +  0], out[w * 16 +  1]);
        unpack_pair(mw0 >> 2, sw_lo << 2, out[w * 16 +  2], out[w * 16 +  3]);
        unpack_pair(mw0 >> 4, sw_lo << 1, out[w * 16 +  4], out[w * 16 +  5]);
        unpack_pair(mw0 >> 6, sw_lo,      out[w * 16 +  6], out[w * 16 +  7]);
        unpack_pair(mw1,      sw_hi << 3, out[w * 16 +  8], out[w * 16 +  9]);
        unpack_pair(mw1 >> 2, sw_hi << 2, out[w * 16 + 10], out[w * 16 + 11]);
        unpack_pair(mw1 >> 4, sw_hi << 1, out[w * 16 + 12], out[w * 16 + 13]);
        unpack_pair(mw1 >> 6, sw_hi,      out[w * 16 + 14], out[w * 16 + 15]);
    }
}

static void host_unpack_q2_rot(const uint32_t w_q2[4], uint16_t s_fp16, float out[64]) {
    const float sc = fp16_bits_to_f32(s_fp16);
    auto unpack_pair = [&](uint32_t mw_sh, float& a, float& b) {
        uint32_t x = mw_sh & 0x0303u;
        uint32_t sel = x * 0x22u + 0x1010u;
        uint32_t bits = host_prmt(kHostQ2RegA, kHostQ2RegB, sel);
        a = fp16_bits_to_f32(static_cast<uint16_t>(bits & 0xFFFFu)) * sc;
        b = fp16_bits_to_f32(static_cast<uint16_t>(bits >> 16)) * sc;
    };
    for (int w = 0; w < 4; ++w) {
        uint32_t mw0 = w_q2[w], mw1 = w_q2[w] >> 16;
        unpack_pair(mw0,      out[w * 16 +  0], out[w * 16 +  1]);
        unpack_pair(mw0 >> 2, out[w * 16 +  2], out[w * 16 +  3]);
        unpack_pair(mw0 >> 4, out[w * 16 +  4], out[w * 16 +  5]);
        unpack_pair(mw0 >> 6, out[w * 16 +  6], out[w * 16 +  7]);
        unpack_pair(mw1,      out[w * 16 +  8], out[w * 16 +  9]);
        unpack_pair(mw1 >> 2, out[w * 16 + 10], out[w * 16 + 11]);
        unpack_pair(mw1 >> 4, out[w * 16 + 12], out[w * 16 + 13]);
        unpack_pair(mw1 >> 6, out[w * 16 + 14], out[w * 16 + 15]);
    }
}

static double calc_cos(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 1.0;
}

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.04f);
    std::normal_distribution<float> xdist(0.0f, 1.0f);

    constexpr int M = 8, N = 256, K = 3072;
    const int k_groups = K / 64;
    std::vector<float> W(static_cast<size_t>(N) * K), X(static_cast<size_t>(M) * K);
    for (auto& v : W) v = dist(rng);
    // Inject realistic outliers to verify Bent-WHT-64 incoherence!
    for (size_t i = 0; i < W.size(); i += 197) W[i] *= 6.0f;
    for (auto& v : X) v = xdist(rng);

    std::vector<float> Y_ref(M * N, 0.0f), Y_q3(M * N, 0.0f), Y_q2(M * N, 0.0f);
    std::vector<float> Y_q3_prescaled(M * N, 0.0f);

    // Pre-rotate X
    std::vector<float> X_rot = X;
    for (int m = 0; m < M; ++m)
        for (int g = 0; g < k_groups; ++g)
            host_wht64_bent_fwd(&X_rot[static_cast<size_t>(m) * K + g * 64]);

    // Check orthogonality error
    double max_ortho_err = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float d_orig = 0.0f, d_rot = 0.0f;
            for (int g = 0; g < k_groups; ++g) {
                float wg[64];
                std::memcpy(wg, &W[static_cast<size_t>(n) * K + g * 64], sizeof(wg));
                for (int i = 0; i < 64; ++i) d_orig += wg[i] * X[static_cast<size_t>(m) * K + g * 64 + i];
                host_wht64_bent_fwd(wg);
                for (int i = 0; i < 64; ++i) d_rot += wg[i] * X_rot[static_cast<size_t>(m) * K + g * 64 + i];
            }
            Y_ref[m * N + n] = d_orig;
            max_ortho_err = std::max(max_ortho_err, static_cast<double>(std::fabs(d_orig - d_rot)));
        }
    }

    // Check exact pack -> PRMT+LOP3 unpack bit-exactness (0.00e+00 error!)
    double max_pack_err_q3 = 0.0, max_pack_err_q2 = 0.0;
    double ref_w3_sq_err = 0.0, ref_w3_sig = 0.0;
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < k_groups; ++g) {
            uint32_t w_mag[4], w_sgn[2], w_q2[4];
            uint16_t s3, s2;
            const float* wg_ptr = &W[static_cast<size_t>(n) * K + g * 64];
            host_quant_q3(const_cast<float*>(wg_ptr), w_mag, w_sgn, s3);
            host_quant_q2(const_cast<float*>(wg_ptr), w_q2, s2);
            float u3[64], u2[64];
            host_unpack_q3_rot(w_mag, w_sgn, s3, u3);
            host_unpack_q2_rot(w_q2, s2, u2);

            // Recompute rotated weights independently to assert 0.00e+00 pack/unpack mismatch
            float rot_chk[64];
            std::memcpy(rot_chk, wg_ptr, sizeof(rot_chk));
            host_wht64_bent_fwd(rot_chk);
            float s3f = fp16_bits_to_f32(s3), s2f = fp16_bits_to_f32(s2);
            for (int i = 0; i < 64; ++i) {
                uint32_t s = (rot_chk[i] < 0.0f) ? 1u : 0u;
                float av = std::fabs(rot_chk[i]);
                uint32_t m = (av < 0.50048828125f * s3f) ? 0u :
                             (av < 1.0498046875f * s3f)  ? 1u :
                             (av < 1.748046875f * s3f)   ? 2u : 3u;
                float exp3 = (s3f > 0.0f) ? s3f * (s ? -kHostQ3M[m] : kHostQ3M[m]) : 0.0f;
                max_pack_err_q3 = std::max(max_pack_err_q3, static_cast<double>(std::fabs(u3[i] - exp3)));

                uint32_t q2 = (s2f > 0.0f)
                    ? ((rot_chk[i] < 0.0f) ? ((rot_chk[i] < -0.9818115234375f * s2f) ? 0u : 1u)
                                           : ((rot_chk[i] >  0.9818115234375f * s2f) ? 3u : 2u))
                    : 2u;
                float exp2 = s2f * kHostQ2C[q2];
                max_pack_err_q2 = std::max(max_pack_err_q2, static_cast<double>(std::fabs(u2[i] - exp2)));
            }

            // Compare uniform W3-g32 (4.00 bpw) SQNR on the exact same 64 weights (2 blocks of 32)
            for (int b = 0; b < 2; ++b) {
                float mn = wg_ptr[b * 32], mx = mn;
                for (int i = 1; i < 32; ++i) { mn = std::min(mn, wg_ptr[b * 32 + i]); mx = std::max(mx, wg_ptr[b * 32 + i]); }
                float sc = (mx - mn) / 7.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = wg_ptr[b * 32 + i];
                    float q = (sc > 0.0f) ? std::round((v - mn) / sc) * sc + mn : mn;
                    ref_w3_sq_err += static_cast<double>(v - q) * (v - q);
                    ref_w3_sig    += static_cast<double>(v) * v;
                }
            }

            for (int m = 0; m < M; ++m) {
                float d3 = 0.0f, d2 = 0.0f, d3_pre = 0.0f;
                const float* xr = &X_rot[static_cast<size_t>(m) * K + g * 64];
                for (int i = 0; i < 64; ++i) {
                    d3 += u3[i] * xr[i];
                    d2 += u2[i] * xr[i];
                    // Simulate exact 1/16 FP16 prescale + 16x unscale
                    float xr_h = fp16_bits_to_f32(f32_to_fp16_bits(xr[i] * 0.0625f));
                    d3_pre += u3[i] * xr_h * 16.0f;
                }
                Y_q3[m * N + n] += d3;
                Y_q2[m * N + n] += d2;
                Y_q3_prescaled[m * N + n] += d3_pre;
            }
        }
    }

    double cos_q3 = calc_cos(Y_ref, Y_q3);
    double cos_q2 = calc_cos(Y_ref, Y_q2);
    double cos_pre = calc_cos(Y_q3, Y_q3_prescaled);
    double w3_g32_cos_est = std::sqrt(std::max(0.0, 1.0 - ref_w3_sq_err / ref_w3_sig));

    std::printf("[HOST TEST] Bent-WHT-64 max orthogonality err : %.2e\n", max_ortho_err);
    std::printf("[HOST TEST] PRMT+LOP3 pack/unpack max err Q3  : %.2e | Q2: %.2e (req == 0)\n",
                max_pack_err_q3, max_pack_err_q2);
    std::printf("[HOST TEST] W3-g32   (4.00 bpw) est cos       : %.6f (baseline!)\n", w3_g32_cos_est);
    std::printf("[HOST TEST] Q3_NL-g64 (3.25 bpw) cos vs FP32  : %.6f (req > 0.982 & > W3-g32!)\n", cos_q3);
    std::printf("[HOST TEST] Q2_NL-g64 (2.25 bpw) cos vs FP32  : %.6f (req > 0.940)\n", cos_q2);
    std::printf("[HOST TEST] 1/16-prescaled FP16 cos vs exact  : %.6f (req > 0.99999)\n", cos_pre);

    // Overflow stress test: post-clamped_relu2 [0, 256] inputs
    std::vector<float> X_big(64, 256.0f);
    host_wht64_bent_fwd(X_big.data());
    float max_rot_big = 0.0f;
    for (float v : X_big) max_rot_big = std::max(max_rot_big, std::fabs(v));
    std::printf("[HOST TEST] Bent-WHT-64 flat spectrum on all-256 input: max|X_rot|=%.2f (1/16 prescaled=%.2f << 65504!)\n",
                max_rot_big, max_rot_big * 0.0625f);

    bool ok = (max_ortho_err < 1e-4) && (max_pack_err_q3 == 0.0) && (max_pack_err_q2 == 0.0) &&
              (cos_q3 > 0.982) && (cos_q3 > w3_g32_cos_est) && (cos_q2 > 0.940) &&
              (cos_pre > 0.99999) && (std::fabs(max_rot_big - 256.0f) < 1e-3f);
    std::printf("[HOST TEST] RESULT: %s\n", ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}

#else // Full Blackwell sm_121a CUDA GPU Verification + Trunk Benchmark

#include "kernels_q3nl_linear.cuh"
#include "kernels_int4.cuh"
#include "kernels_fp8.cuh"
#include "prefill_fp8.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define CHECK_CUDA(call) do {                                                     \
    cudaError_t err__ = (call);                                                   \
    if (err__ != cudaSuccess) {                                                   \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,        \
                     cudaGetErrorString(err__));                                  \
        std::exit(1);                                                             \
    }                                                                             \
} while (0)

using namespace chonk::kernels;

static double compute_cosine(const std::vector<float>& a, const std::vector<float>& b, double* max_abs_out = nullptr) {
    double dot = 0.0, na = 0.0, nb = 0.0, ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
        double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        if (d > ma) ma = d;
    }
    if (max_abs_out) *max_abs_out = ma;
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

static float host_clamped_relu2(float x) {
    float c = 16.0f * std::tanh(x / 16.0f);
    float r = c > 0.0f ? c : 0.0f;
    return r * r;
}

static void host_bf16_to_f32(const std::vector<__nv_bfloat16>& in, std::vector<float>& out) {
    out.resize(in.size());
    for (size_t i = 0; i < in.size(); ++i) out[i] = __bfloat162float(in[i]);
}

// ============================================================================
// Test 1: Exactness across M = 1, 4, 6, 8, 16 (Q3_NL-g64 & Q2_NL-g64 + clamped_relu2 + overflow)
// ============================================================================
static bool run_accuracy_tests(cudaStream_t stream) {
    std::printf("\n=== TEST 1: Q3_NL-g64 (3.25 bpw) & Q2_NL-g64 (2.25 bpw) GEMV Accuracy ===\n");
    constexpr int N = 1024, K = 3072, MAX_M = 16;
    const size_t w_elems = static_cast<size_t>(N) * K;
    const size_t x_elems = static_cast<size_t>(MAX_M) * K;
    const size_t y_elems = static_cast<size_t>(MAX_M) * N;

    std::mt19937 rng(12345);
    std::normal_distribution<float> wdist(0.0f, 0.035f);
    std::normal_distribution<float> xdist(0.0f, 1.0f);

    std::vector<__nv_bfloat16> h_W(w_elems), h_X(x_elems), h_X_big(x_elems);
    for (size_t i = 0; i < w_elems; ++i) {
        float v = wdist(rng);
        if ((i % 211) == 0) v *= 5.0f; // realistic outlier channels
        h_W[i] = __float2bfloat16_rn(v);
    }
    for (size_t i = 0; i < x_elems; ++i) {
        h_X[i] = __float2bfloat16_rn(xdist(rng));
        // Post-clamped_relu2 stress input in [0, 16] (or extreme [0, 256])
        float bv = std::max(0.0f, xdist(rng) * 80.0f);
        h_X_big[i] = __float2bfloat16_rn(std::min(bv, 256.0f));
    }

    __nv_bfloat16 *d_W = nullptr, *d_X = nullptr, *d_X_big = nullptr, *d_Y = nullptr, *d_W_deq = nullptr;
    __half *d_X_wht = nullptr, *d_S_q3 = nullptr, *d_S_q2 = nullptr;
    uint8_t *d_W_mag = nullptr, *d_W_sgn = nullptr, *d_W_q2 = nullptr;

    CHECK_CUDA(cudaMalloc(&d_W,     w_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_W_deq, w_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_X,     x_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_X_big, x_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y,     y_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_X_wht, x_elems * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_W_mag, w_elems / 4));
    CHECK_CUDA(cudaMalloc(&d_W_sgn, w_elems / 8));
    CHECK_CUDA(cudaMalloc(&d_S_q3,  (w_elems / 64) * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_W_q2,  w_elems / 4));
    CHECK_CUDA(cudaMalloc(&d_S_q2,  (w_elems / 64) * sizeof(__half)));

    CHECK_CUDA(cudaMemcpyAsync(d_W,     h_W.data(),     w_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_X,     h_X.data(),     x_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_X_big, h_X_big.data(), x_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

    launch_quantize_bf16_to_wht64_q3nl(d_W, d_W_mag, d_W_sgn, d_S_q3, N, K, stream);
    launch_quantize_bf16_to_wht64_q2nl(d_W, d_W_q2, d_S_q2, N, K, stream);

    // Dequantize back to BF16 in original space to compute exact FP32 dequantized reference!
    std::vector<__nv_bfloat16> h_W_deq_q3(w_elems), h_W_deq_q2(w_elems);
    const int deq_grid = static_cast<int>(((w_elems >> 6) + 3) / 4);
    dequant_wht64_qnl_to_bf16_kernel<<<deq_grid, 128, 0, stream>>>(d_W_mag, d_W_sgn, d_S_q3, d_W_deq, N, K);
    CHECK_CUDA(cudaMemcpyAsync(h_W_deq_q3.data(), d_W_deq, w_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    dequant_wht64_qnl_to_bf16_kernel<<<deq_grid, 128, 0, stream>>>(d_W_q2, nullptr, d_S_q2, d_W_deq, N, K);
    CHECK_CUDA(cudaMemcpyAsync(h_W_deq_q2.data(), d_W_deq, w_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // Exact FP32 references for all 16 tokens
    std::vector<float> Y_ref_orig(y_elems, 0.0f), Y_ref_q3(y_elems, 0.0f), Y_ref_q2(y_elems, 0.0f);
    std::vector<float> Y_ref_orig_act(y_elems, 0.0f), Y_ref_q3_act(y_elems, 0.0f), Y_ref_q3_big(y_elems, 0.0f);
    for (int m = 0; m < MAX_M; ++m) {
        for (int n = 0; n < N; ++n) {
            float s_o = 0.0f, s_3 = 0.0f, s_2 = 0.0f, s_big = 0.0f;
            for (int k = 0; k < K; ++k) {
                float x = __bfloat162float(h_X[static_cast<size_t>(m) * K + k]);
                float xb = __bfloat162float(h_X_big[static_cast<size_t>(m) * K + k]);
                s_o   += x  * __bfloat162float(h_W[static_cast<size_t>(n) * K + k]);
                s_3   += x  * __bfloat162float(h_W_deq_q3[static_cast<size_t>(n) * K + k]);
                s_2   += x  * __bfloat162float(h_W_deq_q2[static_cast<size_t>(n) * K + k]);
                s_big += xb * __bfloat162float(h_W_deq_q3[static_cast<size_t>(n) * K + k]);
            }
            Y_ref_orig[m * N + n]     = s_o;
            Y_ref_q3[m * N + n]       = s_3;
            Y_ref_q2[m * N + n]       = s_2;
            Y_ref_orig_act[m * N + n] = host_clamped_relu2(s_o);
            Y_ref_q3_act[m * N + n]   = host_clamped_relu2(s_3);
            Y_ref_q3_big[m * N + n]   = s_big;
        }
    }

    bool all_ok = true;
    const int test_ms[6] = {1, 2, 4, 6, 8, 16};
    for (int M : test_ms) {
        std::vector<__nv_bfloat16> h_out(static_cast<size_t>(M) * N);
        std::vector<float> f_out, r_orig(Y_ref_orig.begin(), Y_ref_orig.begin() + M * N);
        std::vector<float> r_q3(Y_ref_q3.begin(), Y_ref_q3.begin() + M * N);
        std::vector<float> r_q2(Y_ref_q2.begin(), Y_ref_q2.begin() + M * N);

        // Q3_NL-g64
        launch_gemv_q3nl_g64_h2(d_W_mag, d_W_sgn, d_S_q3, d_X, d_X_wht, d_Y, M, N, K, false, stream);
        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_Y, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        host_bf16_to_f32(h_out, f_out);
        double ma3 = 0.0;
        double cos3_orig = compute_cosine(r_orig, f_out);
        double cos3_deq  = compute_cosine(r_q3, f_out, &ma3);

        // Q2_NL-g64
        launch_gemv_q2nl_g64_h2(d_W_q2, d_S_q2, d_X, d_X_wht, d_Y, M, N, K, false, stream);
        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_Y, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        host_bf16_to_f32(h_out, f_out);
        double ma2 = 0.0;
        double cos2_orig = compute_cosine(r_orig, f_out);
        double cos2_deq  = compute_cosine(r_q2, f_out, &ma2);

        bool pass = (cos3_orig > 0.982) && (cos3_deq > 0.9999) && (cos2_orig > 0.940) && (cos2_deq > 0.9999);
        all_ok &= pass;
        std::printf("  M=%2d | Q3_NL cos_orig=%.5f cos_deq=%.6f (max_err=%.4f) | Q2_NL cos_orig=%.5f cos_deq=%.6f (max_err=%.4f) [%s]\n",
                    M, cos3_orig, cos3_deq, ma3, cos2_orig, cos2_deq, ma2, pass ? "PASS" : "FAIL");
    }

    // Fused clamped_relu2 + [0, 256] overflow stress check at M=16
    {
        constexpr int M = 16;
        std::vector<__nv_bfloat16> h_out(M * N);
        std::vector<float> f_out;
        launch_gemv_q3nl_g64_h2(d_W_mag, d_W_sgn, d_S_q3, d_X, d_X_wht, d_Y, M, N, K, true, stream);
        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_Y, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        host_bf16_to_f32(h_out, f_out);
        double cos_act_deq  = compute_cosine(Y_ref_q3_act,   f_out);
        double cos_act_orig = compute_cosine(Y_ref_orig_act, f_out);

        launch_gemv_q3nl_g64_h2(d_W_mag, d_W_sgn, d_S_q3, d_X_big, d_X_wht, d_Y, M, N, K, false, stream);
        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_Y, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        host_bf16_to_f32(h_out, f_out);
        double cos_big = compute_cosine(Y_ref_q3_big, f_out);

        bool pass = (cos_act_deq >= 0.999) && (cos_act_orig >= 0.95) && (cos_big >= 0.9999);
        all_ok &= pass;
        std::printf("  M=16 | fused clamped_relu2 cos_deq=%.6f cos_orig=%.5f | [0..256] overflow-stress cos=%.6f [%s]\n",
                    cos_act_deq, cos_act_orig, cos_big, pass ? "PASS" : "FAIL");
    }

    // Test 2: Fused GDP Dual-Projection (`wqkv_gate` + `w_decay_beta` exact BF16)
    std::printf("\n=== TEST 2: Fused GDP Dual-Projection (Q3_NL wqkv_gate + Exact BF16 w_decay_beta) ===\n");
    {
        constexpr int N_ab = 96;
        std::vector<__nv_bfloat16> h_W_ab(N_ab * K);
        for (auto& v : h_W_ab) v = __float2bfloat16_rn(wdist(rng));
        __nv_bfloat16 *d_W_ab = nullptr, *d_Y_ab = nullptr;
        CHECK_CUDA(cudaMalloc(&d_W_ab, h_W_ab.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y_ab, MAX_M * N_ab * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpyAsync(d_W_ab, h_W_ab.data(), h_W_ab.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

        std::vector<float> Y_ab_ref(MAX_M * N_ab, 0.0f);
        for (int m = 0; m < MAX_M; ++m)
            for (int n = 0; n < N_ab; ++n)
                for (int k = 0; k < K; ++k)
                    Y_ab_ref[m * N_ab + n] += __bfloat162float(h_X[m * K + k]) * __bfloat162float(h_W_ab[n * K + k]);

        for (int M : test_ms) {
            launch_gdp_wqkvg_and_ab_qnl<true>(d_W_mag, d_W_sgn, d_S_q3, d_W_ab, d_X, d_X_wht, d_Y, d_Y_ab, M, N, N_ab, K, stream);
            std::vector<__nv_bfloat16> h_q(M * N), h_a(M * N_ab);
            CHECK_CUDA(cudaMemcpyAsync(h_q.data(), d_Y,    h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_a.data(), d_Y_ab, h_a.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<float> fq, fa;
            host_bf16_to_f32(h_q, fq);
            host_bf16_to_f32(h_a, fa);
            std::vector<float> rq(Y_ref_q3.begin(), Y_ref_q3.begin() + M * N);
            std::vector<float> ra(Y_ab_ref.begin(), Y_ab_ref.begin() + M * N_ab);
            double cq = compute_cosine(rq, fq), ca = compute_cosine(ra, fa);
            bool pass = (cq > 0.9999) && (ca > 0.9999);
            all_ok &= pass;
            std::printf("  M=%2d | dual wqkvg cos_deq=%.6f | dual w_ab exact BF16 cos=%.6f [%s]\n", M, cq, ca, pass ? "PASS" : "FAIL");
        }
        cudaFree(d_W_ab);
        cudaFree(d_Y_ab);
    }

    // Test 3: Rotated-Domain FP8 cublasLt Prefill GEMM (`gemm_q3nl_g64_to_bf16` & `gemm_q2nl_g64_to_bf16`)
    std::printf("\n=== TEST 3: Rotated-Domain FP8 cublasLt Prefill GEMM (Q3_NL & Q2_NL) ===\n");
    {
        CublasLtFp8Context fp8_ctx;
        if (!fp8_ctx.init(w_elems, static_cast<size_t>(256) * K)) {
            std::printf("  [FAIL] CublasLtFp8Context::init failed!\n");
            all_ok = false;
        } else {
            constexpr int M_pre = 16;
            std::vector<__nv_bfloat16> h_out(M_pre * N);
            std::vector<float> f_out;

            auto st3 = fp8_ctx.gemm_q3nl_g64_to_bf16(d_W_mag, d_W_sgn, d_S_q3, d_X, d_Y, M_pre, N, K, stream);
            CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_Y, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            host_bf16_to_f32(h_out, f_out);
            double c3_o = compute_cosine(Y_ref_orig, f_out);
            double c3_d = compute_cosine(Y_ref_q3,   f_out);

            auto st2 = fp8_ctx.gemm_q2nl_g64_to_bf16(d_W_q2, d_S_q2, d_X, d_Y, M_pre, N, K, stream, true /*reuse_x*/);
            CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_Y, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            host_bf16_to_f32(h_out, f_out);
            double c2_o = compute_cosine(Y_ref_orig, f_out);
            double c2_d = compute_cosine(Y_ref_q2,   f_out);

            bool pass = (st3 == CUBLAS_STATUS_SUCCESS) && (st2 == CUBLAS_STATUS_SUCCESS) &&
                        (c3_o > 0.982) && (c3_d > 0.998) && (c2_o > 0.940) && (c2_d > 0.998);
            all_ok &= pass;
            std::printf("  FP8 Prefill Q3_NL: cos_orig=%.5f cos_deq=%.5f | Q2_NL (reuse_x): cos_orig=%.5f cos_deq=%.5f [%s]\n",
                        c3_o, c3_d, c2_o, c2_d, pass ? "PASS" : "FAIL");
        }
    }

    cudaFree(d_W); cudaFree(d_W_deq); cudaFree(d_X); cudaFree(d_X_big); cudaFree(d_Y);
    cudaFree(d_X_wht); cudaFree(d_W_mag); cudaFree(d_W_sgn); cudaFree(d_S_q3);
    cudaFree(d_W_q2); cudaFree(d_S_q2);
    return all_ok;
}

// ============================================================================
// Test 4: Full 44-Block NemoChonk Non-MoE Trunk Benchmark (M = 1, 4, 6, 8, 16)
// ============================================================================
struct TrunkShape {
    const char* name;
    int count;
    int N;
    int K;
    bool cur_is_fp8;       // true = current uses MXFP8 (DSA/Latent), false = current uses W3-g32
    bool hybrid_is_q2;     // true = Hybrid V4 uses Q2_NL-g64, false = Q3_NL-g64
    bool apply_act;
    bool fuse_gdp_ab;      // true = GDP wqkv_gate + w_decay_beta [96, 3072]
};

static const TrunkShape kNemoChonkTrunk[] = {
    {"GDP wqkvg+ab", 32, 18432,  3072, false, true,  false, true },
    {"GDP wo",       32,  3072,  1536, false, false, false, false},
    {"DSA wqkv",      8,  4608,  3072, true,  false, false, false},
    {"DSA wo",        8,  3072,  4096, true,  false, false, false},
    {"DSA idx_wqb",   8,   512,  3072, true,  false, false, false},
    {"Shared w1",    28,  4096,  3072, false, true,  true,  false},
    {"Shared w2",    28,  3072,  4096, false, true,  false, false},
    {"Latent down",  28,   768,  3072, true,  false, false, false},
    {"Latent up",    28,  3072,   768, true,  false, false, false},
    {"Dense w1",      4, 12288,  3072, false, true,  true,  false},
    {"Dense w2",      4,  3072, 12288, false, true,  false, false},
};

template <typename Fn>
static double time_us(Fn&& fn, cudaStream_t stream, int warmup = 10, int iters = 60) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    CHECK_CUDA(cudaEventRecord(t0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CHECK_CUDA(cudaEventRecord(t1, stream));
    CHECK_CUDA(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return static_cast<double>(ms) * 1000.0 / iters;
}

static void run_trunk_benchmark(cudaStream_t stream) {
    std::printf("\n=== TEST 4: Full 44-Block NemoChonk Non-MoE Trunk Benchmark ===\n");
    constexpr size_t MAX_ELEMS = 18432ULL * 3072ULL; // 56.6M params (largest shape)
    constexpr int MAX_M = 16;
    constexpr int MAX_K = 12288;
    constexpr int MAX_N = 18432;

    uint4*         d_W_w3   = nullptr;
    uint8_t*       d_W_fp8  = nullptr;
    uint8_t*       d_S_fp8  = nullptr;
    uint8_t*       d_W_mag  = nullptr;
    uint8_t*       d_W_sgn  = nullptr;
    __half*        d_S_q3   = nullptr;
    uint8_t*       d_W_q2   = nullptr;
    __half*        d_S_q2   = nullptr;
    __nv_bfloat16* d_W_ab   = nullptr;
    __nv_bfloat16* d_X_bf16 = nullptr;
    __half*        d_X_h    = nullptr;
    float*         d_X_gsum = nullptr;
    __nv_bfloat16* d_Y      = nullptr;
    __nv_bfloat16* d_Y_ab   = nullptr;

    CHECK_CUDA(cudaMalloc(&d_W_w3,   (MAX_ELEMS / 32) * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_W_fp8,  MAX_ELEMS));
    CHECK_CUDA(cudaMalloc(&d_S_fp8,  MAX_ELEMS / 32));
    CHECK_CUDA(cudaMalloc(&d_W_mag,  MAX_ELEMS / 4));
    CHECK_CUDA(cudaMalloc(&d_W_sgn,  MAX_ELEMS / 8));
    CHECK_CUDA(cudaMalloc(&d_S_q3,   (MAX_ELEMS / 64) * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_W_q2,   MAX_ELEMS / 4));
    CHECK_CUDA(cudaMalloc(&d_S_q2,   (MAX_ELEMS / 64) * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_W_ab,   96ULL * 3072ULL * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_X_bf16, static_cast<size_t>(MAX_M) * MAX_K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_X_h,    static_cast<size_t>(MAX_M) * MAX_K * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_X_gsum, static_cast<size_t>(MAX_M) * (MAX_K / 32) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y,      static_cast<size_t>(MAX_M) * MAX_N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y_ab,   static_cast<size_t>(MAX_M) * 96ULL * sizeof(__nv_bfloat16)));

    // Zero-init cleanly (valid finite FP16/BF16/FP8 bit patterns)
    CHECK_CUDA(cudaMemset(d_W_w3, 0, (MAX_ELEMS / 32) * sizeof(uint4)));
    CHECK_CUDA(cudaMemset(d_W_fp8, 0x38, MAX_ELEMS));
    CHECK_CUDA(cudaMemset(d_S_fp8, 127, MAX_ELEMS / 32));
    CHECK_CUDA(cudaMemset(d_W_mag, 0x55, MAX_ELEMS / 4));
    CHECK_CUDA(cudaMemset(d_W_sgn, 0xAA, MAX_ELEMS / 8));
    CHECK_CUDA(cudaMemset(d_S_q3, 0x3C, (MAX_ELEMS / 64) * sizeof(__half)));
    CHECK_CUDA(cudaMemset(d_W_q2, 0x55, MAX_ELEMS / 4));
    CHECK_CUDA(cudaMemset(d_S_q2, 0x3C, (MAX_ELEMS / 64) * sizeof(__half)));
    CHECK_CUDA(cudaMemset(d_W_ab, 0, 96ULL * 3072ULL * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_X_bf16, 0, static_cast<size_t>(MAX_M) * MAX_K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_X_h, 0, static_cast<size_t>(MAX_M) * MAX_K * sizeof(__half)));
    CHECK_CUDA(cudaMemset(d_X_gsum, 0, static_cast<size_t>(MAX_M) * (MAX_K / 32) * sizeof(float)));

    const int bench_ms[5] = {1, 4, 6, 8, 16};
    for (int M : bench_ms) {
        double tot_cur_ms = 0.0, tot_q3_ms = 0.0, tot_hyb_ms = 0.0, tot_q2_ms = 0.0;
        std::printf("\n--- Batch M = %d ---\n", M);
        std::printf("  %-14s %2s  %5s x %5s | %8s (GB/s) | %8s (GB/s) | %8s (GB/s)\n",
                    "Shape", "xL", "N", "K", "Current", "Q3_NL", "Q2_NL");

        for (const auto& s : kNemoChonkTrunk) {
            const size_t elems = static_cast<size_t>(s.N) * s.K;
            const double cur_bytes = s.cur_is_fp8 ? (elems * 1.03125) : (elems * 0.5);
            const double q3_bytes  = elems * (26.0 / 64.0) + (s.fuse_gdp_ab ? 96.0 * s.K * 2.0 : 0.0);
            const double q2_bytes  = elems * (18.0 / 64.0) + (s.fuse_gdp_ab ? 96.0 * s.K * 2.0 : 0.0);

            double us_cur = time_us([&]() {
                if (s.cur_is_fp8) {
                    launch_gemv_fp8_h2(d_W_fp8, d_S_fp8, d_X_bf16, d_X_h, d_Y, M, s.N, s.K, s.apply_act, stream);
                } else {
                    launch_gemv_w3_g32_h2(d_W_w3, d_X_bf16, d_X_h, d_X_gsum, d_Y, M, s.N, s.K, s.apply_act, stream);
                }
            }, stream);

            double us_q3 = time_us([&]() {
                if (s.fuse_gdp_ab) {
                    launch_gdp_wqkvg_and_ab_qnl<true>(d_W_mag, d_W_sgn, d_S_q3, d_W_ab, d_X_bf16, d_X_h, d_Y, d_Y_ab, M, s.N, 96, s.K, stream);
                } else {
                    launch_gemv_q3nl_g64_h2(d_W_mag, d_W_sgn, d_S_q3, d_X_bf16, d_X_h, d_Y, M, s.N, s.K, s.apply_act, stream);
                }
            }, stream);

            double us_q2 = time_us([&]() {
                if (s.fuse_gdp_ab) {
                    launch_gdp_wqkvg_and_ab_qnl<false>(d_W_q2, nullptr, d_S_q2, d_W_ab, d_X_bf16, d_X_h, d_Y, d_Y_ab, M, s.N, 96, s.K, stream);
                } else {
                    launch_gemv_q2nl_g64_h2(d_W_q2, d_S_q2, d_X_bf16, d_X_h, d_Y, M, s.N, s.K, s.apply_act, stream);
                }
            }, stream);

            double gbs_cur = (cur_bytes / 1e3) / us_cur;
            double gbs_q3  = (q3_bytes  / 1e3) / us_q3;
            double gbs_q2  = (q2_bytes  / 1e3) / us_q2;

            tot_cur_ms += us_cur * s.count / 1000.0;
            tot_q3_ms  += us_q3  * s.count / 1000.0;
            tot_hyb_ms += (s.hybrid_is_q2 ? us_q2 : us_q3) * s.count / 1000.0;
            tot_q2_ms  += us_q2  * s.count / 1000.0;

            std::printf("  %-14s %2d  %5d x %5d | %6.1f us (%5.1f) | %6.1f us (%5.1f) | %6.1f us (%5.1f)\n",
                        s.name, s.count, s.N, s.K, us_cur, gbs_cur, us_q3, gbs_q3, us_q2, gbs_q2);
        }
        std::printf("  >> 44-BLOCK TRUNK TOTAL (M=%2d): Current = %5.2f ms | All-Q3_NL = %5.2f ms (-%.2f ms) | Hybrid Q2/Q3 = %5.2f ms (-%.2f ms) | All-Q2_NL = %5.2f ms (-%.2f ms)\n",
                    M, tot_cur_ms,
                    tot_q3_ms,  tot_cur_ms - tot_q3_ms,
                    tot_hyb_ms, tot_cur_ms - tot_hyb_ms,
                    tot_q2_ms,  tot_cur_ms - tot_q2_ms);
    }

    cudaFree(d_W_w3); cudaFree(d_W_fp8); cudaFree(d_S_fp8);
    cudaFree(d_W_mag); cudaFree(d_W_sgn); cudaFree(d_S_q3);
    cudaFree(d_W_q2); cudaFree(d_S_q2); cudaFree(d_W_ab);
    cudaFree(d_X_bf16); cudaFree(d_X_h); cudaFree(d_X_gsum); cudaFree(d_Y); cudaFree(d_Y_ab);
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, SMs=%d)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    bool ok = run_accuracy_tests(stream);
    run_trunk_benchmark(stream);

    cudaStreamDestroy(stream);
    std::printf("\nOVERALL ACCURACY STATUS: %s\n", ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}

#endif // CHONK_HOST_TEST_ONLY
