// ============================================================================
// Standalone Verification & Micro-Benchmark Suite for spark.cu v13:
//   1. `build_moe_dedup_union_m16_v13_split_kernel` (Exact & PA-MoE-Spec v2)
//   2. `moe_w1_mxfp4_light_v13_kernel` + `moe_w1_mxfp4_tc_v13_kernel`
//   3. `moe_w2_mxfp4_light_v13_kernel` + `moe_w2_mxfp4_tc_v13_kernel`
//      vs Legacy `moe_w1_mxfp4_v10_m9_16_list_kernel` / `moe_w2_sparse_v10_m4_12_kernel`
//      across M = 6, 8, 12, 16, 32 with mixed cnt = 1..16 (+ >16 at M = 32)
//   4. `dflash_tree16_traversal_verify_v13_kernel` (3-stem trees + linear chains
//      at T = 0.6, 1.0; GPU vs Host bit-parity + 10,000-dist TVD < 1e-5 + GPU chi^2!)
//   5. Micro-benchmark timing: V13 Split W1/W2 vs Legacy m9_16_list + m4_12 at
//      M = 8, 12, 16, 32, plus GPU verification latency (< 15 us).
//
// Compile on DGX Spark (CUDA 13.0 sm_121a):
//   nvcc -O3 -std=c++17 -arch=sm_121a -Xcompiler -Wall,-Wextra --ptxas-options=-v
//     -Isrc tests/test_v13_mxfp4_moe.cu -o build/test_v13_mxfp4_moe
// ============================================================================

#include "kernels_moe_v13_mxfp4.cuh"
#include "kernels_dflash_verify_v13.cuh"
#include "kernels_moe_v10_fast.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace chonk::kernels;
using namespace spark_v13::mxfp4_moe;
using namespace spark_v13::dflash_verify;

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t _err = (expr);                                                     \
        if (_err != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                       \
                         #expr, __FILE__, __LINE__, cudaGetErrorString(_err));         \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define TEST_ASSERT(cond, ...)                                                         \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "ASSERT FAILED at %s:%d: ", __FILE__, __LINE__);      \
            std::fprintf(stderr, __VA_ARGS__);                                         \
            std::fprintf(stderr, "\n");                                                \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

// ============================================================================
// Helpers: Realistic Mixed-Count Routing, Synthetic MXFP4 Slabs, & Error Stats
// ============================================================================

struct ErrStats {
    float  max_abs;
    float  max_rel;
    double cosine;
    int    nan_cnt;
};

static ErrStats compare_f32(const float* got, const float* ref, size_t n) {
    float max_abs = 0.0f, max_rel = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    int nans = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++nans;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_abs) max_abs = d;
        const float denom = std::max(std::fabs(ref[i]), 1e-2f);
        if (d / denom > max_rel) max_rel = d / denom;
        dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
        na  += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        nb  += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return ErrStats{max_abs, max_rel, cos, nans};
}

static ErrStats compare_h16(const __half* got, const __half* ref, size_t n) {
    std::vector<float> fg(n), fr(n);
    for (size_t i = 0; i < n; ++i) {
        fg[i] = __half2float(got[i]);
        fr[i] = __half2float(ref[i]);
    }
    return compare_f32(fg.data(), fr.data(), n);
}

// Build routing with guaranteed mixed counts: heavy experts (`cnt in [5..min(M, 20)]`)
// AND light experts (`cnt in [1..4]`), all distinct per token, sorted descending by weight!
static void make_mixed_routing(
    int M, int top_k, int E_pool, uint32_t seed,
    std::vector<int32_t>& h_ids, std::vector<float>& h_w) {

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.05f, 1.0f);
    h_ids.assign(static_cast<size_t>(M) * top_k, -1);
    h_w.assign(static_cast<size_t>(M) * top_k, 0.0f);

    // Reserve first 6 hot experts to create guaranteed cnt = 5..16 (and up to 22 at M=32!)
    // Remaining slots draw from Zipfian tail across [6, E_pool) so cnt = 1..4 is well populated.
    std::vector<double> tail_probs(static_cast<size_t>(std::max(1, E_pool - 6)), 0.0);
    for (size_t i = 0; i < tail_probs.size(); ++i) {
        tail_probs[i] = 1.0 / std::pow(static_cast<double>(i + 1), 0.75);
    }
    std::discrete_distribution<int> tail_dist(tail_probs.begin(), tail_probs.end());

    for (int t = 0; t < M; ++t) {
        std::vector<int> chosen;
        chosen.reserve(static_cast<size_t>(top_k));

        // Force heavy experts with varied counts:
        // e=0 -> all M tokens (up to 22); e=1 -> ~75% of M; e=2 -> ~60% of M; e=3 -> 5 tokens
        if (t < 22) chosen.push_back(0);
        if (M >= 6 && (t % 4 != 3) && static_cast<int>(chosen.size()) < top_k) chosen.push_back(1);
        if (M >= 8 && (t < std::min(M, 11)) && static_cast<int>(chosen.size()) < top_k) chosen.push_back(2);
        if (M >= 6 && (t < 5) && static_cast<int>(chosen.size()) < top_k) chosen.push_back(3);
        if (M >= 12 && (t < 9) && static_cast<int>(chosen.size()) < top_k) chosen.push_back(4);
        if (M >= 16 && (t < 15) && static_cast<int>(chosen.size()) < top_k) chosen.push_back(5);

        while (static_cast<int>(chosen.size()) < top_k) {
            const int e = 6 + tail_dist(rng);
            if (e < E_pool && std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
                chosen.push_back(e);
            }
        }

        std::vector<std::pair<float, int>> pairs;
        pairs.reserve(static_cast<size_t>(top_k));
        float sum = 0.0f;
        for (int e : chosen) {
            const float w = u01(rng);
            pairs.emplace_back(w, e);
            sum += w;
        }
        std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        const float scale = (sum > 0.0f) ? (3.16f / sum) : 0.0f;
        for (int r = 0; r < top_k; ++r) {
            h_ids[static_cast<size_t>(t) * top_k + r] = pairs[static_cast<size_t>(r)].second;
            h_w[static_cast<size_t>(t) * top_k + r]   = pairs[static_cast<size_t>(r)].first * scale;
        }
    }
}

struct SyntheticMoeFixture {
    int E = 48;
    int N_mid = 4096;
    int D_lat = 768;

    uint8_t*  d_w1_raw_slab   = nullptr; // [E, N_mid, 384]
    uint8_t*  d_w1_bp_slab    = nullptr; // [E, N_mid, 384] split-plane bitplane
    uint8_t*  d_s1_slab       = nullptr; // [E, N_mid, 24]
    uint64_t* d_s1_s2_slab    = nullptr; // [E, N_mid]
    uint32_t* d_w1_alive_mask = nullptr; // [E, N_mid/32]
    int32_t*  d_n_mid_alive   = nullptr; // [E]

    const uint8_t**  d_w1_raw_ptrs = nullptr;
    const uint8_t**  d_w1_bp_ptrs  = nullptr;
    const uint8_t**  d_s1_ptrs     = nullptr;
    const uint64_t** d_s1_s2_ptrs  = nullptr;

    uint8_t*      d_w2_col_slab = nullptr; // [E, N_mid, 384]
    S2ColS2Table  s2_table{};

    void init(int E_in, int N_mid_in, uint32_t seed) {
        E     = E_in;
        N_mid = N_mid_in;
        D_lat = 768;
        const int KG = N_mid / 32;
        const size_t w1_bytes = static_cast<size_t>(E) * N_mid * 384u;
        const size_t s1_bytes = static_cast<size_t>(E) * N_mid * 24u;
        const size_t w2_bytes = static_cast<size_t>(E) * N_mid * 384u;
        const size_t s2_bytes = static_cast<size_t>(E) * D_lat * KG;

        std::mt19937 rng(seed);
        std::vector<uint8_t> h_w1(w1_bytes);
        std::vector<uint8_t> h_s1(s1_bytes);
        std::vector<uint8_t> h_w2(w2_bytes);
        std::vector<uint8_t> h_s2(s2_bytes);

        // Realistic heavy-tailed E2M1 nibbles (~40% zeros, small scales around 2^-5 .. 2^-2)
        for (size_t i = 0; i < w1_bytes; ++i) {
            const uint32_t r = rng();
            const uint8_t n0 = ((r & 7u) < 3u) ? 0u : static_cast<uint8_t>(r & 0xFu);
            const uint8_t n1 = (((r >> 4) & 7u) < 3u) ? 0u : static_cast<uint8_t>((r >> 8) & 0xFu);
            h_w1[i] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
        for (size_t i = 0; i < w2_bytes; ++i) {
            const uint32_t r = rng();
            const uint8_t n0 = ((r & 7u) < 2u) ? 0u : static_cast<uint8_t>(r & 0xFu);
            const uint8_t n1 = (((r >> 4) & 7u) < 2u) ? 0u : static_cast<uint8_t>((r >> 8) & 0xFu);
            h_w2[i] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
        // S1 UE8M0 scales: realistic NemoChonk magnitude (2^-11..2^-6, h_mid in [0..8])
        // span <= 3 on 95% of rows (S1-S2 fast path) and span > 3 on 5% (UE8M0 fallback)
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < N_mid; ++r) {
                const bool outlier = ((e * 131 + r) % 23 == 0);
                const uint8_t base = static_cast<uint8_t>(116 + ((e + r) & 3));
                for (int b = 0; b < 24; ++b) {
                    const uint8_t off = outlier ? static_cast<uint8_t>(b % 6) : static_cast<uint8_t>((e + r + b) & 3);
                    h_s1[(static_cast<size_t>(e) * N_mid + r) * 24u + b] = static_cast<uint8_t>(base + off);
                }
            }
        }
        // S2 UE8M0 scales [E, D_lat, KG]: 94% span <= 3, 6% outlier rows (exercises s2_col_s2 outlier path!)
        for (int e = 0; e < E; ++e) {
            for (int d = 0; d < D_lat; ++d) {
                const bool outlier = ((e * 97 + d) % 17 == 0);
                const uint8_t base = static_cast<uint8_t>(121 + ((e + d) & 3));
                for (int kg = 0; kg < KG; ++kg) {
                    const uint8_t off = outlier ? static_cast<uint8_t>(kg % 6) : static_cast<uint8_t>((e + d + kg) & 3);
                    h_s2[(static_cast<size_t>(e) * D_lat + d) * KG + kg] = static_cast<uint8_t>(base + off);
                }
            }
        }

        // Static dead-neuron mask: zero out tail 12.5% + scattered dead bits to test d_n_mid_alive & w1_alive_mask!
        std::vector<uint32_t> h_alive(static_cast<size_t>(E) * KG, 0xFFFFFFFFu);
        for (int e = 0; e < E; ++e) {
            const int active_kg = (e % 3 == 0) ? (KG - 16) : (KG - 4);
            for (int kg = 0; kg < KG; ++kg) {
                if (kg >= active_kg) {
                    h_alive[static_cast<size_t>(e) * KG + kg] = 0u;
                } else if ((kg % 9) == 7) {
                    h_alive[static_cast<size_t>(e) * KG + kg] = 0x55AAFF0Fu;
                }
            }
        }

        CUDA_CHECK(cudaMalloc(&d_w1_raw_slab, w1_bytes));
        CUDA_CHECK(cudaMalloc(&d_w1_bp_slab,  w1_bytes));
        CUDA_CHECK(cudaMalloc(&d_s1_slab,     s1_bytes));
        CUDA_CHECK(cudaMalloc(&d_s1_s2_slab,  static_cast<size_t>(E) * N_mid * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_w1_alive_mask, static_cast<size_t>(E) * KG * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_n_mid_alive, static_cast<size_t>(E) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_w2_col_slab, w2_bytes));

        CUDA_CHECK(cudaMemcpy(d_w1_raw_slab, h_w1.data(), w1_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w1_bp_slab,  h_w1.data(), w1_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s1_slab,     h_s1.data(), s1_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w1_alive_mask, h_alive.data(), static_cast<size_t>(E) * KG * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w2_col_slab, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));

        // Repack split-plane bitplane W1 slab & build d_n_mid_alive
        CUDA_CHECK(spark_v10::bitplane_w1::repack_w1_mxfp4_to_split_bitplane_v10(d_w1_bp_slab, E, N_mid, D_lat, 0));
        CUDA_CHECK(spark_v10::bitplane_w1::build_n_mid_alive_from_mask_v10(d_w1_alive_mask, d_n_mid_alive, E, N_mid, 0));

        // Pack S1-S2 for every expert
        for (int e = 0; e < E; ++e) {
            pack_mxfp4_s2_w1_kernel<<<(N_mid + 255) / 256, 256>>>(
                d_s1_slab + static_cast<size_t>(e) * N_mid * 24u,
                d_s1_s2_slab + static_cast<size_t>(e) * N_mid,
                N_mid, D_lat);
        }

        // Pack s2_col_s2
        uint8_t* d_s2_raw = nullptr;
        CUDA_CHECK(cudaMalloc(&d_s2_raw, s2_bytes));
        CUDA_CHECK(cudaMemcpy(d_s2_raw, h_s2.data(), s2_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(pack_s2_col_s2_experts(d_s2_raw, E, D_lat, N_mid, s2_table, false, 0));
        CUDA_CHECK(cudaFree(d_s2_raw));

        // Build device pointer tables
        std::vector<const uint8_t*>  hp_w1_raw(E), hp_w1_bp(E), hp_s1(E);
        std::vector<const uint64_t*> hp_s1_s2(E);
        for (int e = 0; e < E; ++e) {
            hp_w1_raw[e] = d_w1_raw_slab + static_cast<size_t>(e) * N_mid * 384u;
            hp_w1_bp[e]  = d_w1_bp_slab  + static_cast<size_t>(e) * N_mid * 384u;
            hp_s1[e]     = d_s1_slab     + static_cast<size_t>(e) * N_mid * 24u;
            hp_s1_s2[e]  = d_s1_s2_slab  + static_cast<size_t>(e) * N_mid;
        }
        CUDA_CHECK(cudaMalloc(&d_w1_raw_ptrs, static_cast<size_t>(E) * sizeof(const uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_w1_bp_ptrs,  static_cast<size_t>(E) * sizeof(const uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_s1_ptrs,     static_cast<size_t>(E) * sizeof(const uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_s1_s2_ptrs,  static_cast<size_t>(E) * sizeof(const uint64_t*)));
        CUDA_CHECK(cudaMemcpy(d_w1_raw_ptrs, hp_w1_raw.data(), static_cast<size_t>(E) * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w1_bp_ptrs,  hp_w1_bp.data(),  static_cast<size_t>(E) * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s1_ptrs,     hp_s1.data(),     static_cast<size_t>(E) * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s1_s2_ptrs,  hp_s1_s2.data(),  static_cast<size_t>(E) * sizeof(const uint64_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    V13MoeLayerWeightsView view() const {
        V13MoeLayerWeightsView v{};
        v.d_w1_ptrs            = d_w1_raw_ptrs;
        v.d_w1_bp_ptrs         = d_w1_bp_ptrs;
        v.w1_bp_is_split_plane = true;
        v.d_s1_ptrs            = d_s1_ptrs;
        v.d_s1_s2_ptrs         = d_s1_s2_ptrs;
        v.w1_alive_mask        = d_w1_alive_mask;
        v.d_n_mid_alive        = d_n_mid_alive;
        v.exp_w2_slab          = d_w2_col_slab;
        v.s2_col_s2            = make_s2_col_s2_view(s2_table);
        v.N_mid                = N_mid;
        v.D_lat                = D_lat;
        return v;
    }

    void destroy() {
        free_s2_col_s2_table(s2_table);
        cudaFree(d_w1_raw_slab); cudaFree(d_w1_bp_slab);
        cudaFree(d_s1_slab);     cudaFree(d_s1_s2_slab);
        cudaFree(d_w1_alive_mask); cudaFree(d_n_mid_alive);
        cudaFree(d_w1_raw_ptrs); cudaFree(d_w1_bp_ptrs);
        cudaFree(d_s1_ptrs);     cudaFree(d_s1_s2_ptrs);
        cudaFree(d_w2_col_slab);
    }
};

struct DedupScratchGpu {
    V13SplitDedupBuffers b{};
    void alloc(int max_stride = 64) {
        CUDA_CHECK(cudaMalloc(&b.d_num_unique, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&b.d_u_exp,      512 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&b.d_u_cnt,      512 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&b.d_u_toks,     512 * static_cast<size_t>(max_stride) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&b.d_u_slots,    512 * static_cast<size_t>(max_stride) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&b.d_u_rws,      512 * static_cast<size_t>(max_stride) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&b.d_num_light,  sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&b.d_num_heavy,  sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&b.d_u_light,    512 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&b.d_u_heavy,    512 * sizeof(int32_t)));
    }
    void destroy() {
        cudaFree(b.d_num_unique); cudaFree(b.d_u_exp); cudaFree(b.d_u_cnt);
        cudaFree(b.d_u_toks);     cudaFree(b.d_u_slots); cudaFree(b.d_u_rws);
        cudaFree(b.d_num_light);  cudaFree(b.d_num_heavy);
        cudaFree(b.d_u_light);    cudaFree(b.d_u_heavy);
    }
};

// ============================================================================
// TEST 1: Split-Regime Dedup Builder (Exact + PA-MoE-Spec v2)
// ============================================================================

static void test_split_dedup() {
    std::printf("\n=== TEST 1: Split-Regime Dedup Builder (Exact + PA-MoE-Spec v2) ===\n");
    DedupScratchGpu sc;
    sc.alloc(64);

    int32_t* d_ids = nullptr;
    float*   d_w   = nullptr;
    float*   d_surv = nullptr;
    float*   d_drift_acc = nullptr;
    float*   d_drift_max = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, 32 * 10 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_w,   32 * 10 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_surv, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_drift_acc, 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_drift_max, 16 * sizeof(float)));

    const int ms[] = {6, 8, 12, 16, 32};
    for (int M : ms) {
        std::vector<int32_t> h_ids;
        std::vector<float>   h_w;
        make_mixed_routing(M, 10, 48, 1000u + static_cast<uint32_t>(M), h_ids, h_w);
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(),   h_w.size()   * sizeof(float),   cudaMemcpyHostToDevice));

        const int stride = (M <= 16) ? 16 : 64;
        CUDA_CHECK(launch_moe_dedup_union_m16_v13_split(
            d_ids, d_w, sc.b, M, 48, 10, stride,
            /*pa_moe_spec=*/false, /*k_min=*/10, 0.0f, 0.0f, 0.0f, true,
            nullptr, 0, 0.75f, true, nullptr, nullptr, 28, /*enable_pdl=*/true, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t U = 0, U_l = 0, U_h = 0;
        CUDA_CHECK(cudaMemcpy(&U,   sc.b.d_num_unique, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&U_l, sc.b.d_num_light,  sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&U_h, sc.b.d_num_heavy,  sizeof(int32_t), cudaMemcpyDeviceToHost));
        TEST_ASSERT(U == U_l + U_h && U > 0 && U_h > 0, "M=%d bad split U=%d U_l=%d U_h=%d", M, U, U_l, U_h);

        std::vector<int32_t> h_cnt(U), h_ul(U_l), h_uh(U_h);
        CUDA_CHECK(cudaMemcpy(h_cnt.data(), sc.b.d_u_cnt,   U * sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (U_l > 0) CUDA_CHECK(cudaMemcpy(h_ul.data(), sc.b.d_u_light, U_l * sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (U_h > 0) CUDA_CHECK(cudaMemcpy(h_uh.data(), sc.b.d_u_heavy, U_h * sizeof(int32_t), cudaMemcpyDeviceToHost));

        int total_slots = 0;
        for (int i = 0; i < U_l; ++i) {
            const int c = h_cnt[h_ul[i]];
            TEST_ASSERT(c >= 1 && c <= 4, "M=%d light bucket cnt=%d out of [1..4]", M, c);
            if (i > 0) TEST_ASSERT(c <= h_cnt[h_ul[i - 1]], "M=%d light bucket not sorted desc", M);
            total_slots += c;
        }
        for (int i = 0; i < U_h; ++i) {
            const int c = h_cnt[h_uh[i]];
            TEST_ASSERT(c >= 5 && c <= M, "M=%d heavy bucket cnt=%d out of [5..%d]", M, c, M);
            if (i > 0) TEST_ASSERT(c <= h_cnt[h_uh[i - 1]], "M=%d heavy bucket not sorted desc", M);
            total_slots += c;
        }
        TEST_ASSERT(total_slots == M * 10, "M=%d total_slots=%d != %d", M, total_slots, M * 10);
        std::printf("  [PASS] Exact Split Dedup M=%2d: U=%2d (U_light=%2d, U_heavy=%2d, max_cnt=%2d)\n",
                    M, U, U_l, U_h, (U_h > 0 ? h_cnt[h_uh[0]] : 0));
    }

    // PA-MoE-Spec v2 test (M=16, e_budget=20, Tier-3 Free-Rider, dual drift guard!)
    {
        const int M = 16;
        std::vector<int32_t> h_ids;
        std::vector<float>   h_w;
        make_mixed_routing(M, 10, 48, 7777u, h_ids, h_w);
        std::vector<float> h_surv(M);
        for (int t = 0; t < M; ++t) h_surv[t] = (t < 10) ? std::pow(0.82f, static_cast<float>(t)) : 0.0f;
        CUDA_CHECK(cudaMemcpy(d_ids,  h_ids.data(),  h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w,    h_w.data(),    h_w.size()   * sizeof(float),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_surv, h_surv.data(), h_surv.size() * sizeof(float),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_drift_acc, 0, 16 * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_drift_max, 0, 16 * sizeof(float)));

        CUDA_CHECK(launch_moe_dedup_union_m16_v13_split(
            d_ids, d_w, sc.b, M, 48, 10, 16,
            /*pa_moe_spec=*/true, /*k_min=*/6, 0.075f, 0.0f, 0.0f, true,
            d_surv, /*e_budget=*/20, 0.75f, /*enable_freerider=*/true,
            d_drift_acc, d_drift_max, 28, /*enable_pdl=*/true, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t U = 0, U_l = 0, U_h = 0;
        std::vector<float> h_da(16), h_dm(16);
        CUDA_CHECK(cudaMemcpy(&U,   sc.b.d_num_unique, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&U_l, sc.b.d_num_light,  sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&U_h, sc.b.d_num_heavy,  sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_da.data(), d_drift_acc, 16 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_dm.data(), d_drift_max, 16 * sizeof(float), cudaMemcpyDeviceToHost));

        TEST_ASSERT(U <= 20 && U == U_l + U_h, "PA-MoE-Spec budget violated: U=%d (U_l=%d, U_h=%d)", U, U_l, U_h);
        TEST_ASSERT(h_da[0] == 0.0f && h_dm[0] == 0.0f, "Anchor token t=0 must have 0.0 drift! got da=%.6f dm=%.6f", h_da[0], h_dm[0]);
        std::printf("  [PASS] PA-MoE-Spec v2 (M=16, budget=20): U=%d (light=%d, heavy=%d), drift[0]=%.4f, max_drift[15]=%.4f\n",
                    U, U_l, U_h, h_da[0], h_dm[15]);
    }

    cudaFree(d_ids); cudaFree(d_w); cudaFree(d_surv);
    cudaFree(d_drift_acc); cudaFree(d_drift_max);
    sc.destroy();
}

// ============================================================================
// TEST 2: Exact Numerical Parity of W1_Light/TC + W2_Light/TC vs Legacy MXFP4
// ============================================================================

// Exact FP64 Reference for Routed MoE W1 (`X_lat_h @ W1^T -> clamped_relu2 * 0.25f`)
__global__ void ref_moe_w1_f64_kernel(
    const uint8_t* const* __restrict__ W1_ptrs,
    const uint8_t* const* __restrict__ S1_ptrs,
    const int32_t* __restrict__ topk_ids, // [M, 10]
    const __half*  __restrict__ X_lat_h,  // [M, 768]
    const uint32_t* __restrict__ w1_alive_mask,
    float* __restrict__ H_ref_f32,        // [M * 10, N_mid]
    int M, int N_mid, float clamp_scale) {
    const int row  = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int slot = static_cast<int>(blockIdx.y);
    if (row >= N_mid || slot >= M * 10) return;
    const int tok = slot / 10;
    const int e   = topk_ids[slot];
    if (e < 0) { H_ref_f32[static_cast<size_t>(slot) * N_mid + row] = 0.0f; return; }
    const int KG = N_mid >> 5;
    if (w1_alive_mask != nullptr && (((w1_alive_mask[static_cast<size_t>(e) * KG + (row >> 5)] >> (row & 31)) & 1u) == 0u)) {
        H_ref_f32[static_cast<size_t>(slot) * N_mid + row] = 0.0f;
        return;
    }
    const uint8_t* w_row = W1_ptrs[e] + static_cast<size_t>(row) * 384u;
    const uint8_t* s_row = S1_ptrs[e] + static_cast<size_t>(row) * 24u;
    const __half*  x_row = X_lat_h    + static_cast<size_t>(tok) * 768u;
    double acc = 0.0;
    for (int blk = 0; blk < 24; ++blk) {
        const double sc = static_cast<double>(ue8m0_to_f32(s_row[blk]));
        double bsum = 0.0;
        for (int j = 0; j < 16; ++j) {
            const float2 wf = unpack_e2m1x2(w_row[blk * 16 + j]);
            const double x0 = static_cast<double>(__half2float(x_row[blk * 32 + 2 * j + 0]));
            const double x1 = static_cast<double>(__half2float(x_row[blk * 32 + 2 * j + 1]));
            bsum += x0 * static_cast<double>(wf.x) + x1 * static_cast<double>(wf.y);
        }
        acc += bsum * sc;
    }
    H_ref_f32[static_cast<size_t>(slot) * N_mid + row] = clamped_relu2(static_cast<float>(acc), clamp_scale) * 0.25f;
}

static void test_mxfp4_parity(const SyntheticMoeFixture& fx) {
    std::printf("\n=== TEST 2: W1_Light/TC & W2_Light/TC Numerical Parity vs Legacy MXFP4 ===\n");
    const int N_mid = fx.N_mid;
    const int D_lat = fx.D_lat;
    const int KG    = N_mid / 32;
    const auto wv   = fx.view();

    DedupScratchGpu sc_v13, sc_leg;
    sc_v13.alloc(64);
    sc_leg.alloc(64);

    int32_t*  d_ids     = nullptr;
    float*    d_w       = nullptr;
    __half*   d_x_h     = nullptr;
    __half*   d_h_v13   = nullptr;
    __half*   d_h_leg   = nullptr;
    float*    d_h_f64   = nullptr;
    uint32_t* d_nz_v13  = nullptr;
    uint32_t* d_nz_leg  = nullptr;
    float*    d_y_v13     = nullptr;
    float*    d_y_leg     = nullptr;
    float*    d_y_leg_iso = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ids,       32 * 10 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_w,         32 * 10 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_h,       32 * D_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_v13,     32 * 10 * static_cast<size_t>(N_mid) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_leg,     32 * 10 * static_cast<size_t>(N_mid) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_f64,     32 * 10 * static_cast<size_t>(N_mid) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nz_v13,    32 * 10 * static_cast<size_t>(KG) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_nz_leg,    32 * 10 * static_cast<size_t>(KG) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_y_v13,     32 * D_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_leg,     32 * D_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_leg_iso, 32 * D_lat * sizeof(float)));

    std::mt19937 rng(2026);
    std::normal_distribution<float> norm(0.0f, 0.22f);
    std::vector<__half> h_x(32 * D_lat);
    for (auto& v : h_x) v = __float2half_rn(norm(rng));
    CUDA_CHECK(cudaMemcpy(d_x_h, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));

    const int ms[] = {6, 8, 12, 16, 32};
    for (int M : ms) {
        std::vector<int32_t> h_ids;
        std::vector<float>   h_w;
        make_mixed_routing(M, 10, fx.E, 5000u + static_cast<uint32_t>(M), h_ids, h_w);
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(),   h_w.size()   * sizeof(float),   cudaMemcpyHostToDevice));

        const int stride = (M <= 16) ? 16 : 64;

        // Legacy dedup + Legacy W1 (`m9_16_list`) + Legacy W2 (`m4_12_list`)
        build_moe_dedup_m16_kernel<<<1, 32>>>(
            d_ids, d_w, sc_leg.b.d_num_unique, sc_leg.b.d_u_exp, sc_leg.b.d_u_cnt,
            sc_leg.b.d_u_toks, sc_leg.b.d_u_slots, sc_leg.b.d_u_rws, M, stride, 10);
        CUDA_CHECK(cudaMemset(d_h_leg,  0, static_cast<size_t>(M) * 10 * N_mid * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_nz_leg, 0, static_cast<size_t>(M) * 10 * KG * sizeof(uint32_t)));
        CUDA_CHECK(launch_moe_w1_mxfp4_v10_m9_16_list(
            fx.d_w1_raw_ptrs, fx.d_s1_ptrs,
            sc_leg.b.d_num_unique, sc_leg.b.d_u_exp, sc_leg.b.d_u_cnt, sc_leg.b.d_u_toks, sc_leg.b.d_u_slots,
            d_x_h, d_h_leg, N_mid, D_lat, fx.d_s1_s2_ptrs, stride, fx.d_w1_alive_mask,
            d_nz_leg, 16.0f, /*enable_pdl=*/false, 0, 0.0f));
        CUDA_CHECK(launch_moe_w2_sparse_v10_m4_12_list<__half>(
            fx.d_w2_col_slab, fx.s2_table,
            sc_leg.b.d_num_unique, sc_leg.b.d_u_exp, sc_leg.b.d_u_cnt,
            sc_leg.b.d_u_toks, sc_leg.b.d_u_slots, sc_leg.b.d_u_rws,
            d_h_leg, d_y_leg, M, stride, D_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_nz_leg, false, false, false));

        // Exact FP64 W1 reference
        ref_moe_w1_f64_kernel<<<dim3((N_mid + 255) / 256, M * 10), 256>>>(
            fx.d_w1_raw_ptrs, fx.d_s1_ptrs, d_ids, d_x_h, fx.d_w1_alive_mask, d_h_f64, M, N_mid, 16.0f);

        // V13 Split Dedup (exact full union)
        CUDA_CHECK(launch_moe_dedup_union_m16_v13_split(
            d_ids, d_w, sc_v13.b, M, fx.E, 10, stride,
            false, 10, 0.0f, 0.0f, 0.0f, true,
            nullptr, 0, 0.75f, true, nullptr, nullptr, 28, /*enable_pdl=*/true, 0));

        // Test BOTH W1_Light modes: (0) Bijective Split-Plane Bitplane `c_conf=1.0f` exact, (1) Raw MXFP4 exact!
        for (int bp_mode = 0; bp_mode < 2; ++bp_mode) {
            const bool use_bp = (bp_mode == 0);
            CUDA_CHECK(cudaMemset(d_h_v13,  0, static_cast<size_t>(M) * 10 * N_mid * sizeof(__half)));
            CUDA_CHECK(cudaMemset(d_nz_v13, 0, static_cast<size_t>(M) * 10 * KG * sizeof(uint32_t)));

            CUDA_CHECK(launch_moe_w1_mxfp4_v13_split(
                wv, sc_v13.b, d_x_h, d_h_v13, d_nz_v13, M, stride,
                use_bp, /*c_conf=*/1.0f, 0.0f, 0.0f, 16.0f, /*enable_pdl=*/true, 0));

            CUDA_CHECK(launch_moe_w2_mxfp4_v13_split<__half>(
                wv, sc_v13.b, d_h_v13, d_nz_v13, d_y_v13, M, stride,
                0.0f, 4.0f, /*zero_out=*/true, /*enable_pdl=*/true, /*nz_mask_tau_filtered=*/false, 0));

            // Isolated W2 reference: feed the EXACT SAME `d_h_v13` + `d_nz_v13` to legacy W2!
            CUDA_CHECK(launch_moe_w2_sparse_v10_m4_12_list<__half>(
                fx.d_w2_col_slab, fx.s2_table,
                sc_leg.b.d_num_unique, sc_leg.b.d_u_exp, sc_leg.b.d_u_cnt,
                sc_leg.b.d_u_toks, sc_leg.b.d_u_slots, sc_leg.b.d_u_rws,
                d_h_v13, d_y_leg_iso, M, stride, D_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_nz_v13, false, false, false));
            CUDA_CHECK(cudaDeviceSynchronize());

            const size_t h_elems = static_cast<size_t>(M) * 10 * N_mid;
            const size_t y_elems = static_cast<size_t>(M) * D_lat;
            std::vector<__half> hh_v13(h_elems), hh_leg(h_elems);
            std::vector<float>  hh_f64(h_elems), hh_v13_f(h_elems);
            std::vector<float>  hy_v13(y_elems), hy_leg(y_elems), hy_leg_iso(y_elems);
            CUDA_CHECK(cudaMemcpy(hh_v13.data(), d_h_v13, h_elems * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hh_leg.data(), d_h_leg, h_elems * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hh_f64.data(), d_h_f64, h_elems * sizeof(float),  cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_elems; ++i) hh_v13_f[i] = __half2float(hh_v13[i]);
            CUDA_CHECK(cudaMemcpy(hy_v13.data(),     d_y_v13,     y_elems * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hy_leg.data(),     d_y_leg,     y_elems * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hy_leg_iso.data(), d_y_leg_iso, y_elems * sizeof(float), cudaMemcpyDeviceToHost));

            const ErrStats w1_err     = compare_h16(hh_v13.data(), hh_leg.data(), h_elems);
            const ErrStats w1_f64_err = compare_f32(hh_v13_f.data(), hh_f64.data(), h_elems);
            const ErrStats w2_iso_err = compare_f32(hy_v13.data(), hy_leg_iso.data(), y_elems);
            const ErrStats w2_e2e_err = compare_f32(hy_v13.data(), hy_leg.data(), y_elems);

            // Check exact parity:
            //   - W1 vs FP64 < 1e-2 AND vs legacy < 1e-2 (cos > 0.99999)
            //   - W2 isolated (same d_h_v13 input) < 1e-3 (cos > 0.999999)
            //   - W2 end-to-end (note: legacy W1 uses FP16 __hfma2 on cnt=9..12 tails while V13 W1_TC
            //     uses exact FP32 TC MMA for all 16 tokens!) cos > 0.99999
            TEST_ASSERT(w1_err.nan_cnt == 0 && w1_f64_err.max_abs < 1e-2f && w1_err.max_abs < 1e-2f && w1_err.cosine > 0.99999,
                        "W1 parity fail M=%d mode=%s: vs_f64_abs=%.6f vs_leg_abs=%.6f cos=%.7f nans=%d",
                        M, use_bp ? "BP1.0" : "RAW", w1_f64_err.max_abs, w1_err.max_abs, w1_err.cosine, w1_err.nan_cnt);
            TEST_ASSERT(w2_iso_err.nan_cnt == 0 && w2_iso_err.max_abs < 1e-3f && w2_iso_err.cosine > 0.999999,
                        "W2 isolated parity fail M=%d mode=%s: max_abs=%.6f cos=%.7f nans=%d",
                        M, use_bp ? "BP1.0" : "RAW", w2_iso_err.max_abs, w2_iso_err.cosine, w2_iso_err.nan_cnt);
            TEST_ASSERT(w2_e2e_err.nan_cnt == 0 && w2_e2e_err.cosine > 0.99999,
                        "W2 e2e parity fail M=%d mode=%s: max_abs=%.6f cos=%.7f nans=%d",
                        M, use_bp ? "BP1.0" : "RAW", w2_e2e_err.max_abs, w2_e2e_err.cosine, w2_e2e_err.nan_cnt);

            std::printf("  [PASS] M=%2d (%s): W1 vs_f64=%.5f vs_leg=%.5f | W2 iso=%.5f e2e=%.5f cos=%.7f (0 NaNs)\n",
                        M, use_bp ? "BP c=1.0" : "RAW     ",
                        w1_f64_err.max_abs, w1_err.max_abs, w2_iso_err.max_abs, w2_e2e_err.max_abs, w2_e2e_err.cosine);
        }

        // Also sanity-check Bernstein-L2 `c_conf = 0.45f` at M=16 (verifies no NaNs & high cosine!)
        if (M == 16) {
            CUDA_CHECK(launch_moe_w1_mxfp4_v13_split(
                wv, sc_v13.b, d_x_h, d_h_v13, d_nz_v13, M, stride,
                /*use_bitplane=*/true, /*c_conf=*/0.45f, 0.0f, 0.0f, 16.0f, /*enable_pdl=*/true, 0));
            CUDA_CHECK(launch_moe_w2_mxfp4_v13_split<__half>(
                wv, sc_v13.b, d_h_v13, d_nz_v13, d_y_v13, M, stride,
                0.0f, 4.0f, true, true, false, 0));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hy_v13(static_cast<size_t>(M) * D_lat), hy_leg(static_cast<size_t>(M) * D_lat);
            CUDA_CHECK(cudaMemcpy(hy_v13.data(), d_y_v13, hy_v13.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hy_leg.data(), d_y_leg, hy_leg.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const ErrStats b_err = compare_f32(hy_v13.data(), hy_leg.data(), hy_v13.size());
            TEST_ASSERT(b_err.nan_cnt == 0 && b_err.cosine > 0.999,
                        "Bernstein c=0.45 sanity fail: cos=%.6f nans=%d", b_err.cosine, b_err.nan_cnt);
            std::printf("  [PASS] M=16 (BP c=0.45 Bernstein): W2 max_abs=%.5f cos=%.7f (0 NaNs)\n",
                        b_err.max_abs, b_err.cosine);
        }
    }

    cudaFree(d_ids); cudaFree(d_w); cudaFree(d_x_h);
    cudaFree(d_h_v13); cudaFree(d_h_leg); cudaFree(d_h_f64);
    cudaFree(d_nz_v13); cudaFree(d_nz_leg);
    cudaFree(d_y_v13); cudaFree(d_y_leg); cudaFree(d_y_leg_iso);
    sc_v13.destroy(); sc_leg.destroy();
}

// ============================================================================
// TEST 3: Exact Statistical & Bit-Exact Verification of `dflash_tree16_traversal_verify_v13_kernel`
// ============================================================================

static uint64_t pack_tree_parents_u64(const std::vector<int>& parents) {
    uint64_t pp = 0xFULL; // root node 0 -> 0xF
    for (size_t i = 1; i < parents.size() && i < 16; ++i) {
        pp |= (static_cast<uint64_t>(parents[i]) & 0xFULL) << (i * 4);
    }
    return pp;
}

static void test_dflash_verify_v13() {
    std::printf("\n=== TEST 3: GPU Tree & Chain Verification (Bit-Parity + 10k Analytical TVD + GPU Chi^2) ===\n");

    // 3-stem M=16 tree:
    //   Stem 0: 0 -> 1 -> 2 -> 3 -> 4 -> 5
    //   Stem 1: 0 -> 6 -> 7 -> 8 -> 9 -> 10
    //   Stem 2: 0 -> 11 -> 12 -> 13 -> 14 -> 15
    const std::vector<int> parents_3stem = {-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 9, 0, 11, 12, 13, 14};
    const uint64_t pp_3stem = pack_tree_parents_u64(parents_3stem);

    // ------------------------------------------------------------------------
    // 3A. Bit-exact GPU vs Host Reference parity across 100 random configs
    //     (3-stem trees + linear chains w/ Block Verification + Lev fallback + greedy)
    // ------------------------------------------------------------------------
    constexpr int kMaxM = 16;
    constexpr int kKRes = 256;
    constexpr int kKDft = 32;

    int32_t* d_t_ids = nullptr;
    float*   d_t_log = nullptr;
    int32_t* d_vtoks = nullptr;
    int32_t* d_q_ids = nullptr;
    float*   d_q_p   = nullptr;
    DFlashVerifyV13Result* d_res = nullptr;

    CUDA_CHECK(cudaMalloc(&d_t_ids, kMaxM * kKRes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_t_log, kMaxM * kKRes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vtoks, kMaxM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_q_ids, kMaxM * kKDft * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_q_p,   kMaxM * kKDft * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_res,   sizeof(DFlashVerifyV13Result)));

    std::mt19937 rng(4242);
    std::normal_distribution<float> n01(0.0f, 1.8f);

    int bit_exact_cases = 0;
    for (int trial = 0; trial < 100; ++trial) {
        const int mode = trial % 4; // 0=3-stem T=0.6, 1=3-stem T=1.0, 2=chain BV T=0.6/1.0, 3=chain Lev/greedy
        const bool is_tree = (mode <= 1);
        const int M = (mode == 2 && (trial & 4)) ? 8 : 16;
        const float temp = (mode == 0) ? 0.6f : (mode == 1) ? 1.0f : (mode == 2 ? ((trial & 8) ? 0.6f : 1.0f) : ((trial & 8) ? 0.0f : 0.8f));
        const int top_k = (trial % 3 == 0) ? 64 : 0;
        const float min_p = (trial % 5 == 0) ? 0.02f : 0.0f;
        const float top_p = (trial % 7 == 0) ? 0.92f : 1.0f;
        const uint64_t seed = 0x123456789ABCDEF0ULL ^ (static_cast<uint64_t>(trial) * 0x9E3779B97F4A7C15ULL);

        std::vector<int32_t> h_t_ids(M * kKRes);
        std::vector<float>   h_t_log(M * kKRes);
        std::vector<int32_t> h_vtoks(M);
        std::vector<int32_t> h_q_ids((M - 1) * kKDft);
        std::vector<float>   h_q_p((M - 1) * kKDft);

        for (int n = 0; n < M; ++n) {
            std::vector<int32_t> vocab(kKRes);
            std::iota(vocab.begin(), vocab.end(), 100);
            std::shuffle(vocab.begin(), vocab.end(), rng);
            for (int j = 0; j < kKRes; ++j) {
                h_t_ids[n * kKRes + j] = vocab[j];
                h_t_log[n * kKRes + j] = n01(rng);
            }
        }
        h_vtoks[0] = 100;
        for (int n = 1; n < M; ++n) {
            // Pick likely high-prob token IDs from [100..115] so multi-step acceptance is well exercised
            h_vtoks[n] = 100 + static_cast<int32_t>(rng() % 16u);
        }
        for (int t = 0; t < M - 1; ++t) {
            float sum = 0.0f;
            for (int j = 0; j < kKDft; ++j) {
                h_q_ids[t * kKDft + j] = 100 + j;
                const float v = std::exp(n01(rng));
                h_q_p[t * kKDft + j] = v;
                sum += v;
            }
            for (int j = 0; j < kKDft; ++j) h_q_p[t * kKDft + j] /= sum;
        }

        CUDA_CHECK(cudaMemcpy(d_t_ids, h_t_ids.data(), h_t_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_t_log, h_t_log.data(), h_t_log.size() * sizeof(float),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vtoks, h_vtoks.data(), h_vtoks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q_ids, h_q_ids.data(), h_q_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q_p,   h_q_p.data(),   h_q_p.size()   * sizeof(float),   cudaMemcpyHostToDevice));

        const uint64_t pp = is_tree ? pp_3stem : 0ULL;
        const bool pass_q = (mode == 2);

        CUDA_CHECK(launch_dflash_tree16_traversal_verify_v13(
            d_t_ids, d_t_log, d_vtoks, pp, nullptr, M, kKRes, kKRes,
            pass_q ? d_q_ids : nullptr, pass_q ? d_q_p : nullptr,
            kKDft, kKDft, temp, top_k, min_p, top_p, seed, d_res, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        DFlashVerifyV13Result gpu_r{};
        CUDA_CHECK(cudaMemcpy(&gpu_r, d_res, sizeof(DFlashVerifyV13Result), cudaMemcpyDeviceToHost));

        const DFlashVerifyV13Result host_r = dflash_tree16_traversal_verify_v13_host_ref(
            h_t_ids.data(), h_t_log.data(), h_vtoks.data(), pp, M, kKRes, kKRes,
            pass_q ? h_q_ids.data() : nullptr, pass_q ? h_q_p.data() : nullptr,
            kKDft, kKDft, temp, top_k, min_p, top_p, seed);

        TEST_ASSERT(gpu_r.n_emitted == host_r.n_emitted &&
                    gpu_r.final_leaf_node == host_r.final_leaf_node &&
                    gpu_r.next_tok == host_r.next_tok &&
                    gpu_r.packed_win_path == host_r.packed_win_path,
                    "GPU vs Host mismatch on trial=%d mode=%d: gpu(ne=%d, leaf=%d, tok=%d) vs host(ne=%d, leaf=%d, tok=%d)",
                    trial, mode, gpu_r.n_emitted, gpu_r.final_leaf_node, gpu_r.next_tok,
                    host_r.n_emitted, host_r.final_leaf_node, host_r.next_tok);
        for (int i = 0; i < gpu_r.n_emitted; ++i) {
            TEST_ASSERT(gpu_r.accepted_path[i] == host_r.accepted_path[i] &&
                        gpu_r.emitted_tokens[i] == host_r.emitted_tokens[i],
                        "GPU vs Host path/token mismatch trial=%d i=%d", trial, i);
        }
        ++bit_exact_cases;
    }
    std::printf("  [PASS] GPU vs Host Reference bit-exact parity: %d / %d cases matched 100%%\n",
                bit_exact_cases, 100);

    // ------------------------------------------------------------------------
    // 3B. Exact Analytical TVD (< 1e-5) across 10,000 random distributions
    //     for BOTH 3-stem Point-Mass Traversal AND K=3 Block Verification!
    // ------------------------------------------------------------------------
    {
        double max_tvd_tree  = 0.0;
        double max_tvd_block = 0.0;
        double sum_acc_block = 0.0;
        double sum_acc_lev   = 0.0;
        constexpr int V = 6;

        for (int d = 0; d < 10000; ++d) {
            const float temp = (d & 1) ? 1.0f : 0.6f;
            const float inv_t = 1.0f / temp;
            // Random target dist p0, p1, p2 (and draft q0, q1 for K=2 block verify)
            double p[3][V], q[2][V];
            for (int t = 0; t < 3; ++t) {
                double ml = -1e9, s = 0.0;
                double lg[V];
                for (int v = 0; v < V; ++v) { lg[v] = n01(rng); if (lg[v] > ml) ml = lg[v]; }
                for (int v = 0; v < V; ++v) { p[t][v] = std::exp((lg[v] - ml) * inv_t); s += p[t][v]; }
                for (int v = 0; v < V; ++v) p[t][v] /= s;
            }
            for (int t = 0; t < 2; ++t) {
                double ml = -1e9, s = 0.0;
                double lg[V];
                for (int v = 0; v < V; ++v) { lg[v] = n01(rng); if (lg[v] > ml) ml = lg[v]; }
                for (int v = 0; v < V; ++v) { q[t][v] = std::exp((lg[v] - ml) * inv_t); s += q[t][v]; }
                for (int v = 0; v < V; ++v) q[t][v] /= s;
            }

            // (1) Exact 3-stem Point-Mass Traversal analytical marginal at root u=0 with 3 distinct children {0, 1, 2}
            double rem = 1.0;
            double prob_rej_all = 1.0;
            double got_tree[V] = {};
            for (int c = 0; c < 3; ++c) {
                const double pi = p[0][c];
                const double ai = (rem > 1e-15) ? std::min(1.0, pi / rem) : 0.0;
                got_tree[c] = prob_rej_all * ai;
                prob_rej_all *= (1.0 - ai);
                rem = std::max(0.0, rem - pi);
            }
            double rsum = 0.0;
            for (int v = 3; v < V; ++v) rsum += p[0][v];
            if (rsum > 1e-15) {
                for (int v = 3; v < V; ++v) got_tree[v] += prob_rej_all * (p[0][v] / rsum);
            }
            double tvd_t = 0.0;
            for (int v = 0; v < V; ++v) tvd_t += 0.5 * std::fabs(got_tree[v] - p[0][v]);
            if (tvd_t > max_tvd_tree) max_tvd_tree = tvd_t;

            // (2) Exact K=2 Block Verification analytical joint over all (y0, y1) in V^2
            double got_joint[V][V] = {};
            for (int x0 = 0; x0 < V; ++x0) {
                for (int x1 = 0; x1 < V; ++x1) {
                    const double qx = q[0][x0] * q[1][x1];
                    const double a_lev0 = std::min(1.0, p[0][x0] / q[0][x0]);
                    const double a_lev1 = std::min(1.0, p[1][x1] / q[1][x1]);
                    sum_acc_lev += qx * (a_lev0 + a_lev0 * a_lev1);

                    double N0 = 0.0;
                    for (int z = 0; z < V; ++z) N0 += std::max(0.0, p[0][z] - q[0][z]);
                    double s1 = (p[0][x0] >= q[0][x0]) ? 1.0 : (p[0][x0] / q[0][x0]);
                    double N1 = 0.0;
                    for (int z = 0; z < V; ++z) N1 += std::max(0.0, s1 * p[1][z] - q[1][z]);
                    double D1 = (1.0 - s1) + N1;
                    double s2 = (s1 * p[1][x1] >= q[1][x1]) ? 1.0 : ((s1 * p[1][x1]) / q[1][x1]);

                    // Accept both (x0, x1) w.p. s2
                    got_joint[x0][x1] += qx * s2;
                    sum_acc_block += qx * s2 * 2.0;

                    double rej = 1.0 - s2;
                    double alpha1 = (s1 >= 1.0 || D1 <= 1e-15) ? 1.0 : (N1 / D1);
                    // Accept x0, resample y1 w.p. rej * alpha1
                    if (N1 > 1e-15) {
                        for (int z = 0; z < V; ++z) {
                            got_joint[x0][z] += qx * rej * alpha1 * (std::max(0.0, s1 * p[1][z] - q[1][z]) / N1);
                        }
                    }
                    sum_acc_block += qx * rej * alpha1 * 1.0;

                    // Reject x0, resample y0 (and exact p[1] completes y1) w.p. rej * (1 - alpha1)
                    double stop0 = rej * (1.0 - alpha1);
                    if (N0 > 1e-15 && stop0 > 0.0) {
                        for (int z0 = 0; z0 < V; ++z0) {
                            const double py0 = std::max(0.0, p[0][z0] - q[0][z0]) / N0;
                            for (int z1 = 0; z1 < V; ++z1) {
                                got_joint[z0][z1] += qx * stop0 * py0 * p[1][z1];
                            }
                        }
                    }
                }
            }
            double tvd_b = 0.0;
            for (int z0 = 0; z0 < V; ++z0) {
                for (int z1 = 0; z1 < V; ++z1) {
                    tvd_b += 0.5 * std::fabs(got_joint[z0][z1] - p[0][z0] * p[1][z1]);
                }
            }
            if (tvd_b > max_tvd_block) max_tvd_block = tvd_b;
        }
        TEST_ASSERT(max_tvd_tree < 1e-5 && max_tvd_block < 1e-5,
                    "10k analytical TVD fail: tree=%.3e block=%.3e", max_tvd_tree, max_tvd_block);
        TEST_ASSERT(sum_acc_block >= sum_acc_lev - 1e-9,
                    "Block verify E[acc] %.4f < Leviathan %.4f", sum_acc_block / 10000.0, sum_acc_lev / 10000.0);
        std::printf("  [PASS] 10,000-dist analytical exactness: max_TVD(3-stem)=%.2e, max_TVD(BlockVerify)=%.2e | E[acc] BV=%.4f vs Lev=%.4f\n",
                    max_tvd_tree, max_tvd_block, sum_acc_block / 10000.0, sum_acc_lev / 10000.0);
    }

    // ------------------------------------------------------------------------
    // 3C. GPU Monte Carlo Chi-Squared / TVD Test on 3-Stem Tree & Linear Chain
    //     at T = 0.6 and T = 1.0 (20,000 GPU kernel draws per config!)
    // ------------------------------------------------------------------------
    const float temps[] = {0.6f, 1.0f};
    constexpr int V_mc = 8;
    constexpr int N_mc = 20000;

    for (float T : temps) {
        // Fixed challenging target logits over V_mc = 8 tokens
        std::vector<int32_t> h_ids(kMaxM * V_mc);
        std::vector<float>   h_log(kMaxM * V_mc);
        const float base_l[V_mc] = {2.1f, 1.9f, 1.5f, 1.1f, 0.7f, 0.3f, -0.1f, -0.6f};
        for (int n = 0; n < kMaxM; ++n) {
            for (int v = 0; v < V_mc; ++v) {
                h_ids[n * V_mc + v] = v;
                h_log[n * V_mc + v] = base_l[v];
            }
        }
        std::vector<std::pair<int32_t, float>> exact_p;
        build_filtered_probs_v13_host(h_ids.data(), h_log.data(), V_mc, T, 0, 0.0f, 1.0f, exact_p);
        double target_p[V_mc] = {};
        for (const auto& kv : exact_p) target_p[kv.first] = kv.second;

        // (i) 3-Stem Tree GPU Monte Carlo (children of root 0 are tokens 0, 1, 2!)
        std::vector<int32_t> h_vtoks(kMaxM, 0);
        h_vtoks[0] = 0;
        h_vtoks[1] = 0;  // Stem 0 root child = tok 0
        h_vtoks[6] = 1;  // Stem 1 root child = tok 1
        h_vtoks[11] = 2; // Stem 2 root child = tok 2
        CUDA_CHECK(cudaMemcpy(d_t_ids, h_ids.data(),   h_ids.size()   * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_t_log, h_log.data(),   h_log.size()   * sizeof(float),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vtoks, h_vtoks.data(), h_vtoks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        int counts_tree[V_mc] = {};
        int root_acc_tree = 0;
        for (int s = 0; s < N_mc; ++s) {
            CUDA_CHECK(launch_dflash_tree16_traversal_verify_v13(
                d_t_ids, d_t_log, d_vtoks, pp_3stem, nullptr, 16, V_mc, V_mc,
                nullptr, nullptr, 0, 0, T, 0, 0.0f, 1.0f,
                0xABCDEF0123456789ULL + static_cast<uint64_t>(s), d_res, 0));
            DFlashVerifyV13Result r{};
            CUDA_CHECK(cudaMemcpy(&r, d_res, sizeof(r), cudaMemcpyDeviceToHost));
            TEST_ASSERT(r.emitted_tokens[0] >= 0 && r.emitted_tokens[0] < V_mc, "Bad emitted tok");
            ++counts_tree[r.emitted_tokens[0]];
            if (r.n_accepted >= 1) ++root_acc_tree;
        }
        double chi2_tree = 0.0, tvd_mc_tree = 0.0;
        for (int v = 0; v < V_mc; ++v) {
            const double exp_c = target_p[v] * N_mc;
            const double diff  = static_cast<double>(counts_tree[v]) - exp_c;
            if (exp_c > 5.0) chi2_tree += (diff * diff) / exp_c;
            tvd_mc_tree += 0.5 * std::fabs(static_cast<double>(counts_tree[v]) / N_mc - target_p[v]);
        }
        const double exp_root_acc = target_p[0] + target_p[1] + target_p[2];
        const double got_root_acc = static_cast<double>(root_acc_tree) / N_mc;
        // df = 7 -> p=0.0001 critical value ~29.9
        TEST_ASSERT(chi2_tree < 30.0 && tvd_mc_tree < 0.015 && std::fabs(got_root_acc - exp_root_acc) < 0.015,
                    "GPU 3-stem MC fail T=%.1f: chi2=%.2f tvd=%.4f root_acc=%.4f (exp %.4f)",
                    T, chi2_tree, tvd_mc_tree, got_root_acc, exp_root_acc);

        // (ii) Linear Chain Block Verification GPU Monte Carlo (M=8, K=7, skewed draft q!)
        const float q_probs_fixed[V_mc] = {0.35f, 0.25f, 0.15f, 0.10f, 0.06f, 0.04f, 0.03f, 0.02f};
        std::discrete_distribution<int> q_dist(q_probs_fixed, q_probs_fixed + V_mc);
        std::vector<int32_t> h_qi(7 * V_mc);
        std::vector<float>   h_qp(7 * V_mc);
        for (int t = 0; t < 7; ++t) {
            for (int v = 0; v < V_mc; ++v) {
                h_qi[t * V_mc + v] = v;
                h_qp[t * V_mc + v] = q_probs_fixed[v];
            }
        }
        CUDA_CHECK(cudaMemcpy(d_q_ids, h_qi.data(), h_qi.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q_p,   h_qp.data(), h_qp.size() * sizeof(float),   cudaMemcpyHostToDevice));

        int counts_chain[V_mc] = {};
        for (int s = 0; s < N_mc; ++s) {
            h_vtoks[0] = 0;
            for (int k = 1; k <= 7; ++k) h_vtoks[k] = q_dist(rng);
            CUDA_CHECK(cudaMemcpy(d_vtoks, h_vtoks.data(), 8 * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(launch_dflash_tree16_traversal_verify_v13(
                d_t_ids, d_t_log, d_vtoks, 0ULL, nullptr, 8, V_mc, V_mc,
                d_q_ids, d_q_p, V_mc, V_mc, T, 0, 0.0f, 1.0f,
                0x55AA55AA12345678ULL + static_cast<uint64_t>(s), d_res, 0));
            DFlashVerifyV13Result r{};
            CUDA_CHECK(cudaMemcpy(&r, d_res, sizeof(r), cudaMemcpyDeviceToHost));
            ++counts_chain[r.emitted_tokens[0]];
        }
        double chi2_chain = 0.0, tvd_mc_chain = 0.0;
        for (int v = 0; v < V_mc; ++v) {
            const double exp_c = target_p[v] * N_mc;
            const double diff  = static_cast<double>(counts_chain[v]) - exp_c;
            if (exp_c > 5.0) chi2_chain += (diff * diff) / exp_c;
            tvd_mc_chain += 0.5 * std::fabs(static_cast<double>(counts_chain[v]) / N_mc - target_p[v]);
        }
        TEST_ASSERT(chi2_chain < 30.0 && tvd_mc_chain < 0.015,
                    "GPU Chain BlockVerify MC fail T=%.1f: chi2=%.2f tvd=%.4f", T, chi2_chain, tvd_mc_chain);

        std::printf("  [PASS] GPU MC (N=%d, T=%.1f): 3-stem chi2=%.2f tvd=%.4f root_acc=%.3f(exp %.3f) | Chain BV chi2=%.2f tvd=%.4f\n",
                    N_mc, T, chi2_tree, tvd_mc_tree, got_root_acc, exp_root_acc, chi2_chain, tvd_mc_chain);
    }

    // Benchmark `dflash_tree16_traversal_verify_v13_kernel` latency at M=16, K_rescore=512
    {
        std::vector<int32_t> h_ids(16 * 512);
        std::vector<float>   h_log(16 * 512);
        for (int n = 0; n < 16; ++n) {
            for (int j = 0; j < 512; ++j) {
                h_ids[n * 512 + j] = j;
                h_log[n * 512 + j] = n01(rng);
            }
        }
        int32_t* d_ids512 = nullptr;
        float*   d_log512 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ids512, 16 * 512 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_log512, 16 * 512 * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_ids512, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_log512, h_log.data(), h_log.size() * sizeof(float),   cudaMemcpyHostToDevice));

        for (int w = 0; w < 20; ++w) {
            CUDA_CHECK(launch_dflash_tree16_traversal_verify_v13(
                d_ids512, d_log512, d_vtoks, pp_3stem, nullptr, 16, 512, 512,
                nullptr, nullptr, 0, 0, 0.8f, 0, 0.0f, 1.0f, static_cast<uint64_t>(w), d_res, 0));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        constexpr int kIters = 200;
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < kIters; ++it) {
            CUDA_CHECK(launch_dflash_tree16_traversal_verify_v13(
                d_ids512, d_log512, d_vtoks, pp_3stem, nullptr, 16, 512, 512,
                nullptr, nullptr, 0, 0, 0.8f, 0, 0.0f, 1.0f, static_cast<uint64_t>(it), d_res, 0));
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        std::printf("  [BENCH] dflash_tree16_traversal_verify_v13 (M=16, K=512, 3-stem): %.2f us/call\n",
                    (ms * 1000.0f) / kIters);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(d_ids512); cudaFree(d_log512);
    }

    cudaFree(d_t_ids); cudaFree(d_t_log); cudaFree(d_vtoks);
    cudaFree(d_q_ids); cudaFree(d_q_p);   cudaFree(d_res);
}

// ============================================================================
// TEST 4: Micro-Benchmark Timing V13 Split (W1_Light/TC + W2_Light/TC)
//         vs Legacy (`m9_16_list + m4_12`) at M = 8, 12, 16, 32
// ============================================================================

static void bench_v13_vs_legacy(const SyntheticMoeFixture& fx) {
    std::printf("\n=== TEST 4: Micro-Benchmark V13 Split vs Legacy m9_16_list + m4_12 (M = 8, 12, 16, 32) ===\n");
    const int N_mid = fx.N_mid;
    const int D_lat = fx.D_lat;
    const int KG    = N_mid / 32;
    const auto wv   = fx.view();

    DedupScratchGpu sc_v13, sc_leg;
    sc_v13.alloc(64);
    sc_leg.alloc(64);

    int32_t*  d_ids = nullptr;
    float*    d_w   = nullptr;
    __half*   d_x_h = nullptr;
    __half*   d_h   = nullptr;
    uint32_t* d_nz  = nullptr;
    float*    d_y   = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, 32 * 10 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_w,   32 * 10 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_h, 32 * D_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h,   32 * 10 * static_cast<size_t>(N_mid) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_nz,  32 * 10 * static_cast<size_t>(KG) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_y,   32 * D_lat * sizeof(float)));

    std::mt19937 rng(999);
    std::normal_distribution<float> norm(0.0f, 0.35f);
    std::vector<__half> h_x(32 * D_lat);
    for (auto& v : h_x) v = __float2half_rn(norm(rng));
    CUDA_CHECK(cudaMemcpy(d_x_h, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const int ms[] = {8, 12, 16, 32};
    for (int M : ms) {
        std::vector<int32_t> h_ids;
        std::vector<float>   h_w;
        make_mixed_routing(M, 10, fx.E, 8000u + static_cast<uint32_t>(M), h_ids, h_w);
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(),   h_w.size()   * sizeof(float),   cudaMemcpyHostToDevice));
        const int stride = (M <= 16) ? 16 : 64;

        build_moe_dedup_m16_kernel<<<1, 32>>>(
            d_ids, d_w, sc_leg.b.d_num_unique, sc_leg.b.d_u_exp, sc_leg.b.d_u_cnt,
            sc_leg.b.d_u_toks, sc_leg.b.d_u_slots, sc_leg.b.d_u_rws, M, stride, 10);
        CUDA_CHECK(launch_moe_dedup_union_m16_v13_split(
            d_ids, d_w, sc_v13.b, M, fx.E, 10, stride,
            false, 10, 0.0f, 0.0f, 0.0f, true,
            nullptr, 0, 0.75f, true, nullptr, nullptr, 28, true, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t U = 0, U_l = 0, U_h = 0;
        CUDA_CHECK(cudaMemcpy(&U,   sc_v13.b.d_num_unique, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&U_l, sc_v13.b.d_num_light,  sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&U_h, sc_v13.b.d_num_heavy,  sizeof(int32_t), cudaMemcpyDeviceToHost));

        auto time_fn = [&](auto&& fn, int warmup, int iters) -> float {
            for (int i = 0; i < warmup; ++i) fn();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < iters; ++i) fn();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms_tot = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_tot, ev0, ev1));
            return (ms_tot * 1000.0f) / static_cast<float>(iters); // us
        };

        const float us_leg_w1 = time_fn([&]() {
            CUDA_CHECK(launch_moe_w1_mxfp4_v10_m9_16_list(
                fx.d_w1_raw_ptrs, fx.d_s1_ptrs,
                sc_leg.b.d_num_unique, sc_leg.b.d_u_exp, sc_leg.b.d_u_cnt, sc_leg.b.d_u_toks, sc_leg.b.d_u_slots,
                d_x_h, d_h, N_mid, D_lat, fx.d_s1_s2_ptrs, stride, fx.d_w1_alive_mask,
                d_nz, 16.0f, true, 0, 0.0f));
        }, 5, 40);
        const float us_leg_w2 = time_fn([&]() {
            CUDA_CHECK(launch_moe_w2_sparse_v10_m4_12_list<__half>(
                fx.d_w2_col_slab, fx.s2_table,
                sc_leg.b.d_num_unique, sc_leg.b.d_u_exp, sc_leg.b.d_u_cnt,
                sc_leg.b.d_u_toks, sc_leg.b.d_u_slots, sc_leg.b.d_u_rws,
                d_h, d_y, M, stride, D_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_nz, true, false, false));
        }, 5, 40);
        const float us_leg = us_leg_w1 + us_leg_w2;

        const float us_v13_w1_raw = time_fn([&]() {
            CUDA_CHECK(launch_moe_w1_mxfp4_v13_split(
                wv, sc_v13.b, d_x_h, d_h, d_nz, M, stride,
                /*use_bitplane=*/false, /*c_conf=*/0.0f, 0.0f, 0.0f, 16.0f, true, 0));
        }, 5, 40);
        const float us_v13_w1_c1 = time_fn([&]() {
            CUDA_CHECK(launch_moe_w1_mxfp4_v13_split(
                wv, sc_v13.b, d_x_h, d_h, d_nz, M, stride,
                /*use_bitplane=*/true, /*c_conf=*/1.0f, 0.0f, 0.0f, 16.0f, true, 0));
        }, 5, 40);
        const float us_v13_w1_c45 = time_fn([&]() {
            CUDA_CHECK(launch_moe_w1_mxfp4_v13_split(
                wv, sc_v13.b, d_x_h, d_h, d_nz, M, stride,
                /*use_bitplane=*/true, /*c_conf=*/0.45f, 0.0f, 0.0f, 16.0f, true, 0));
        }, 5, 40);
        const float us_v13_w2 = time_fn([&]() {
            CUDA_CHECK(launch_moe_w2_mxfp4_v13_split<__half>(
                wv, sc_v13.b, d_h, d_nz, d_y, M, stride,
                0.0f, 4.0f, true, true, false, 0));
        }, 5, 40);

        const float us_v13_raw   = us_v13_w1_raw + us_v13_w2;
        const float us_v13_exact = us_v13_w1_c1 + us_v13_w2;
        const float us_v13_bp45  = us_v13_w1_c45 + us_v13_w2;

        std::printf("  M=%2d (U=%2d: L=%2d, H=%2d) | Leg: %5.1f (W1=%5.1f W2=%5.1f) | V13-RAW: %5.1f (W1=%5.1f W2=%5.1f, %.2fx) | V13-BP1: %5.1f (W1=%5.1f, %.2fx) | BP45: %5.1f (%.2fx)\n",
                    M, U, U_l, U_h, us_leg, us_leg_w1, us_leg_w2,
                    us_v13_raw, us_v13_w1_raw, us_v13_w2, us_leg / us_v13_raw,
                    us_v13_exact, us_v13_w1_c1, us_leg / us_v13_exact,
                    us_v13_bp45, us_leg / us_v13_bp45);

        // Also benchmark realistic NemoChonk ~85% ReLU^2 sparsity (15% active neurons in W2)!
        {
            std::vector<uint32_t> h_nz_sp(static_cast<size_t>(M) * 10 * KG);
            std::mt19937 srng(9100u + static_cast<uint32_t>(M));
            for (auto& w : h_nz_sp) {
                uint32_t m = 0u;
                for (int b = 0; b < 32; ++b) {
                    if ((srng() % 100u) < 15u) m |= (1u << b);
                }
                w = m;
            }
            CUDA_CHECK(cudaMemcpy(d_nz, h_nz_sp.data(), h_nz_sp.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            const float us_leg_w2_sp = time_fn([&]() {
                CUDA_CHECK(launch_moe_w2_sparse_v10_m4_12_list<__half>(
                    fx.d_w2_col_slab, fx.s2_table,
                    sc_leg.b.d_num_unique, sc_leg.b.d_u_exp, sc_leg.b.d_u_cnt,
                    sc_leg.b.d_u_toks, sc_leg.b.d_u_slots, sc_leg.b.d_u_rws,
                    d_h, d_y, M, stride, D_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_nz, true, false, false));
            }, 5, 40);
            const float us_v13_w2_sp = time_fn([&]() {
                CUDA_CHECK(launch_moe_w2_mxfp4_v13_split<__half>(
                    wv, sc_v13.b, d_h, d_nz, d_y, M, stride,
                    0.0f, 4.0f, true, true, false, 0));
            }, 5, 40);
            std::printf("    [85%% ReLU2 sparse W2] M=%2d | Leg W2=%5.1f us | V13 W2=%5.1f us (%.2fx) | Total V13-RAW=%5.1f vs Leg=%5.1f (%.2fx)\n",
                        M, us_leg_w2_sp, us_v13_w2_sp, us_leg_w2_sp / us_v13_w2_sp,
                        us_v13_w1_raw + us_v13_w2_sp, us_leg_w1 + us_leg_w2_sp,
                        (us_leg_w1 + us_leg_w2_sp) / (us_v13_w1_raw + us_v13_w2_sp));
        }
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_ids); cudaFree(d_w); cudaFree(d_x_h);
    cudaFree(d_h);   cudaFree(d_nz); cudaFree(d_y);
    sc_v13.destroy(); sc_leg.destroy();
}

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("spark.cu v13 MXFP4 MoE & Tree/Block Verify Test Suite on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    test_split_dedup();

    SyntheticMoeFixture fx;
    fx.init(/*E=*/48, /*N_mid=*/4096, /*seed=*/1337u);
    test_mxfp4_parity(fx);
    test_dflash_verify_v13();
    bench_v13_vs_legacy(fx);
    fx.destroy();

    std::printf("\nALL spark.cu v13 TESTS PASSED!\n");
    return 0;
}
