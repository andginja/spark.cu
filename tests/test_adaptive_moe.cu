// Standalone Verification & Unique-Expert DRAM Reduction Simulator
// for Track 2: Batch-Union-Aware Adaptive `top-k` MoE Routing (`k = 6..10`)
//
// Full GPU Build & Run on DGX Spark (GB10 sm_121a):
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc \
//        -Xcompiler -Wall,-Wextra,-pthread \
//        tests/test_adaptive_moe.cu -o build/test_adaptive_moe && ./build/test_adaptive_moe
//
// Host-Only Logic & Simulation Verification (macOS / Linux without nvcc):
//   g++ -std=c++17 -O3 -Wall -Wextra -DCHONK_HOST_TEST_ONLY -x c++ \
//       tests/test_adaptive_moe.cu -o /tmp/test_adaptive_moe && /tmp/test_adaptive_moe

#ifndef CHONK_HOST_TEST_ONLY
#include "kernels_moe_adaptive.cuh"
#include "kernels_misc.cuh"
#include "kernels_mxfp4.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef CHONK_HOST_TEST_ONLY
using namespace chonk::kernels;
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err));                             \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)
#else
// Host-only mirror of Track E compute_layer_k_min / compute_layer_tail_thresh for macOS CI
inline int compute_layer_k_min(int moe_slot, int base_k_min, int mode, int num_moe_layers = 28) {
    const int base = (base_k_min < 1) ? 1 : ((base_k_min > 10) ? 10 : base_k_min);
    if (base >= 10 || mode == 0 || moe_slot < 0 || num_moe_layers < 8) return base;
    int k = base;
    switch (mode) {
        case 1: k = ((moe_slot < 4) || (moe_slot >= num_moe_layers - 4)) ? (base + 1) : (base - 1); break;
        case 2: k = ((moe_slot < 4) || (moe_slot >= num_moe_layers - 4)) ? base : (base - 1); break;
        case 3:
            if ((moe_slot < 3) || (moe_slot >= num_moe_layers - 3)) k = base;
            else if ((moe_slot == 3) || (moe_slot == num_moe_layers - 4)) k = base - 1;
            else k = base - 2;
            break;
        case 4:
            if (moe_slot < 6) k = base + 1;
            else if (moe_slot >= num_moe_layers - 6) k = base;
            else k = base - 1;
            break;
        default: k = base; break;
    }
    return (k < 1) ? 1 : ((k > 10) ? 10 : k);
}
inline float compute_layer_tail_thresh(int moe_slot, float base_tail_thresh, int mode, int num_moe_layers = 28) {
    if (mode == 0 || base_tail_thresh <= 0.0f || moe_slot < 0 || num_moe_layers < 8) return base_tail_thresh;
    const bool is_edge = (moe_slot < 4) || (moe_slot >= num_moe_layers - 4);
    if (mode == 1) return is_edge ? (base_tail_thresh * 0.90f) : (base_tail_thresh * 1.05f);
    if (mode == 2) return is_edge ? base_tail_thresh : (base_tail_thresh * 1.08f);
    if (mode == 3) return is_edge ? base_tail_thresh : (base_tail_thresh * 1.15f);
    if (mode == 4) return (moe_slot < 6) ? (base_tail_thresh * 0.90f) : base_tail_thresh;
    return base_tail_thresh;
}
inline float compute_schedule_avg_k_min(int base_k_min, int mode, int num_moe_layers = 28) {
    if (num_moe_layers <= 0) return static_cast<float>(base_k_min);
    int sum = 0;
    for (int l = 0; l < num_moe_layers; ++l) sum += compute_layer_k_min(l, base_k_min, mode, num_moe_layers);
    return static_cast<float>(sum) / static_cast<float>(num_moe_layers);
}
#endif

struct Rng {
    uint32_t s = 0xCAFEBABEu;
    uint32_t next_u32() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
    float uniform01() { return static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f; }
    float normal(float sd = 1.0f) {
        float acc = 0.0f;
        for (int i = 0; i < 6; ++i) acc += (uniform01() * 2.0f - 1.0f);
        return acc * (sd * 0.70710678f);
    }
};

// ============================================================================
// Exact Host Reference Implementation (1-to-1 mirror of kernels_moe_adaptive.cuh)
// ============================================================================
struct UnionDedupResult {
    int U = 0;
    std::vector<int32_t> u_exp;
    std::vector<int32_t> u_cnt;
    std::vector<uint8_t> u_mask;
    std::vector<int32_t> u_toks;  // [U * 16]
    std::vector<int32_t> u_slots; // [U * 16]
    std::vector<float>   u_rws;   // [U * 16]
    std::vector<int>     kept_per_tok;
    std::vector<double>  mass_kept_frac;
    int free_union_recoveries = 0;
};

static uint32_t f32_to_bits(float x) {
    uint32_t b;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

static void ref_router_topk10_adaptive(
    const std::vector<float>& logits,
    const std::vector<float>& biases,
    int T, float routed_scale, int k_min, float mass_thresh, bool sort_always,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_w) {

    const int E = 512, K = 10;
    out_ids.assign(static_cast<size_t>(T) * K, -1);
    out_w.assign(static_cast<size_t>(T) * K, 0.0f);

    for (int t = 0; t < T; ++t) {
        std::vector<float> scores(E);
        std::vector<uint64_t> packed(E);
        for (int e = 0; e < E; ++e) {
            float r = logits[static_cast<size_t>(t) * E + e];
            float s = 1.0f / (1.0f + std::exp(-r));
            float key = s + biases[e];
            if (std::isnan(key)) key = INFINITY;
            uint32_t bits = f32_to_bits(key);
            uint32_t ord = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
            scores[e] = s;
            packed[e] = (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(511 - e);
        }
        int ids[10];
        float vals[10];
        for (int k = 0; k < K; ++k) {
            uint64_t best = 0ULL;
            for (int e = 0; e < E; ++e) if (packed[e] > best) best = packed[e];
            int eid = 511 - static_cast<int>(best & 0xFFFFFFFFULL);
            ids[k] = eid;
            vals[k] = scores[eid];
            packed[eid] = 0ULL;
        }
        bool do_prune = (k_min < K && mass_thresh < 1.0f);
        if (do_prune || sort_always) {
            for (int i = 1; i < K; ++i) {
                int kid = ids[i]; float kv = vals[i];
                int j = i - 1;
                while (j >= 0 && vals[j] < kv) { ids[j + 1] = ids[j]; vals[j + 1] = vals[j]; --j; }
                ids[j + 1] = kid; vals[j + 1] = kv;
            }
        }
        float sum_all = 0.0f;
        for (int k = 0; k < K; ++k) sum_all += vals[k];
        int k_keep = K;
        float sum_kept = sum_all;
        if (do_prune) {
            int km = std::max(1, k_min);
            float target = mass_thresh * sum_all;
            sum_kept = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum_kept += vals[k];
                if (k + 1 >= km && sum_kept >= target) { k_keep = k + 1; break; }
            }
        }
        float sc = (sum_kept > 0.0f) ? (routed_scale / sum_kept) : 0.0f;
        for (int k = 0; k < k_keep; ++k) {
            out_ids[static_cast<size_t>(t) * K + k] = ids[k];
            out_w[static_cast<size_t>(t) * K + k]   = vals[k] * sc;
        }
        for (int k = k_keep; k < K; ++k) {
            out_ids[static_cast<size_t>(t) * K + k] = -1;
            out_w[static_cast<size_t>(t) * K + k]   = 0.0f;
        }
    }
}

static UnionDedupResult ref_build_union_dedup(
    const std::vector<int32_t>& topk_ids,
    const std::vector<float>& topk_w,
    int T, int k_min, float tail_thresh) {

    UnionDedupResult res{};
    res.kept_per_tok.assign(T, 0);
    res.mass_kept_frac.assign(T, 0.0);

    uint32_t kept_mask[16] = {};
    int km = std::max(1, std::min(10, k_min));
    bool prune_active = (km < 10 && tail_thresh > 0.0f);

    std::vector<float> sum_orig(T, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < 10; ++r) {
            int e = topk_ids[t * 10 + r];
            if (e >= 0 && e < 512) sum_orig[t] += topk_w[t * 10 + r];
        }
        float inv_s = (sum_orig[t] > 0.0f) ? (1.0f / sum_orig[t]) : 0.0f;
        for (int r = 0; r < km; ++r) {
            int e = topk_ids[t * 10 + r];
            if (e >= 0 && e < 512) kept_mask[e >> 5] |= (1u << (e & 31));
        }
        for (int r = km; r < 10; ++r) {
            int e = topk_ids[t * 10 + r];
            if (e >= 0 && e < 512) {
                if (!prune_active || (topk_w[t * 10 + r] * inv_s >= tail_thresh)) {
                    kept_mask[e >> 5] |= (1u << (e & 31));
                }
            }
        }
    }

    std::vector<uint16_t> keep_bits(T, 0u);
    std::vector<float> renorm(T, 1.0f);
    for (int t = 0; t < T; ++t) {
        uint16_t ob = 0u, kb = 0u;
        float sk = 0.0f;
        float inv_s = (sum_orig[t] > 0.0f) ? (1.0f / sum_orig[t]) : 0.0f;
        for (int r = 0; r < 10; ++r) {
            int e = topk_ids[t * 10 + r];
            if (e >= 0 && e < 512) {
                ob |= static_cast<uint16_t>(1u << r);
                bool in_mask = ((kept_mask[e >> 5] >> (e & 31)) & 1u) != 0u;
                if (!prune_active || r < km || in_mask) {
                    kb |= static_cast<uint16_t>(1u << r);
                    sk += topk_w[t * 10 + r];
                    res.kept_per_tok[t]++;
                    if (prune_active && r >= km && (topk_w[t * 10 + r] * inv_s < tail_thresh) && in_mask) {
                        res.free_union_recoveries++;
                    }
                }
            }
        }
        keep_bits[t] = kb;
        renorm[t] = (kb == ob) ? 1.0f : ((sk > 0.0f) ? (sum_orig[t] / sk) : 1.0f);
        res.mass_kept_frac[t] = (sum_orig[t] > 0.0f) ? (static_cast<double>(sk) / sum_orig[t]) : 1.0;
    }

    int16_t exp_to_u[512];
    for (int e = 0; e < 512; ++e) exp_to_u[e] = -1;

    res.u_exp.assign(160, -1);
    res.u_cnt.assign(160, 0);
    res.u_mask.assign(160, 0u);
    res.u_toks.assign(160 * 16, 0);
    res.u_slots.assign(160 * 16, 0);
    res.u_rws.assign(160 * 16, 0.0f);

    int U = 0;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < 10; ++r) {
            if (!((keep_bits[t] >> r) & 1u)) continue;
            int s = t * 10 + r;
            int e = topk_ids[s];
            int u = exp_to_u[e];
            if (u < 0) {
                u = U++;
                exp_to_u[e] = static_cast<int16_t>(u);
                res.u_exp[u] = e;
                res.u_cnt[u] = 0;
                res.u_mask[u] = 0u;
            }
            int c = res.u_cnt[u];
            res.u_toks[u * 16 + c]  = t;
            res.u_slots[u * 16 + c] = s;
            res.u_rws[u * 16 + c]   = topk_w[s] * renorm[t];
            res.u_cnt[u] = c + 1;
            if (t < 8) res.u_mask[u] |= static_cast<uint8_t>(1u << t);
        }
    }
    res.U = U;
    return res;
}

// ============================================================================
// Unit Tests 1-3 + Simulation (runs identically on Host AND GPU!)
// ============================================================================
static bool run_unit_tests() {
    bool ok = true;
    constexpr float ROUTED_SCALE = 3.16f;
    Rng rng{0x98765432u};

    // --- Test 1: k_min=10 / mass_thresh=1.0f bit-exactness ---
    {
        const int T = 16;
        std::vector<float> logits(T * 512), biases(512);
        for (auto& v : logits) v = rng.normal(2.0f) - 1.5f;
        for (auto& v : biases) v = rng.normal(0.15f);

        std::vector<int32_t> id_ref, id_adp;
        std::vector<float>   w_ref,  w_adp;
        ref_router_topk10_adaptive(logits, biases, T, ROUTED_SCALE, 10, 1.0f, false, id_ref, w_ref);
        ref_router_topk10_adaptive(logits, biases, T, ROUTED_SCALE, 10, 0.88f, false, id_adp, w_adp);

        bool exact = (id_ref == id_adp && w_ref == w_adp);
        std::printf("  [TEST 1a] Host k_min=10 bit-exactness: %s\n", exact ? "PASS" : "FAIL");
        ok = ok && exact;

#ifndef CHONK_HOST_TEST_ONLY
        float *dLog, *dBias, *dW_orig, *dW_adp, *dW_sort;
        int32_t *dI_orig, *dI_adp, *dI_sort;
        CUDA_CHECK(cudaMalloc(&dLog, logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dBias, biases.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dLog, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dBias, biases.data(), biases.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dI_orig, T * 10 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dW_orig, T * 10 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dI_adp,  T * 10 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dW_adp,  T * 10 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dI_sort, T * 10 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dW_sort, T * 10 * sizeof(float)));

        moe_router_topk10_score_space_kernel<<<T, 256>>>(dLog, dBias, dI_orig, dW_orig, ROUTED_SCALE, 512, 10, T);
        moe_router_topk10_adaptive_kernel<<<T, 256>>>(dLog, dBias, dI_adp, dW_adp, ROUTED_SCALE, 512, 10, T, 10, 1.0f);
        moe_router_topk10_sorted_kernel<<<T, 256>>>(dLog, dBias, dI_sort, dW_sort, ROUTED_SCALE, 512, 10, T);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> hIo(T * 10), hIa(T * 10), hIs(T * 10);
        std::vector<float>   hWo(T * 10), hWa(T * 10), hWs(T * 10);
        CUDA_CHECK(cudaMemcpy(hIo.data(), dI_orig, T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hWo.data(), dW_orig, T * 10 * sizeof(float),   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hIa.data(), dI_adp,  T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hWa.data(), dW_adp,  T * 10 * sizeof(float),   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hIs.data(), dI_sort, T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hWs.data(), dW_sort, T * 10 * sizeof(float),   cudaMemcpyDeviceToHost));

        bool gpu_bit_exact = (hIo == hIa && hWo == hWa);
        bool gpu_sorted_ok = true;
        for (int t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (int k = 0; k < 10; ++k) {
                sum += hWs[t * 10 + k];
                if (k > 0 && hWs[t * 10 + k] > hWs[t * 10 + k - 1]) gpu_sorted_ok = false;
            }
            if (std::abs(sum - ROUTED_SCALE) > 1e-4f) gpu_sorted_ok = false;
        }
        std::printf("  [TEST 1b] GPU k_min=10 0-ULP vs score_space_kernel: %s | sorted_kernel: %s\n",
                    gpu_bit_exact ? "PASS" : "FAIL", gpu_sorted_ok ? "PASS" : "FAIL");
        ok = ok && gpu_bit_exact && gpu_sorted_ok;

        // --- Test 2 (GPU): Adaptive mass-threshold pruning (k_min=6, mass_thresh=0.88) ---
        moe_router_topk10_adaptive_kernel<<<T, 256>>>(dLog, dBias, dI_adp, dW_adp, ROUTED_SCALE, 512, 10, T, 6, 0.88f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hIa.data(), dI_adp, T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hWa.data(), dW_adp, T * 10 * sizeof(float),   cudaMemcpyDeviceToHost));

        bool adp_ok = true;
        int sum_k = 0;
        for (int t = 0; t < T; ++t) {
            int k_keep = 0;
            float w_sum = 0.0f;
            for (int k = 0; k < 10; ++k) {
                int eid = hIa[t * 10 + k];
                float w = hWa[t * 10 + k];
                if (eid >= 0) {
                    if (k != k_keep) adp_ok = false; // kept must be contiguous prefix!
                    if (k > 0 && w > hWa[t * 10 + k - 1]) adp_ok = false;
                    w_sum += w;
                    ++k_keep;
                } else {
                    if (eid != -1 || w != 0.0f) adp_ok = false;
                }
            }
            if (k_keep < 6 || k_keep > 10) adp_ok = false;
            if (std::abs(w_sum - ROUTED_SCALE) > 1e-4f) adp_ok = false;
            sum_k += k_keep;
        }
        std::printf("  [TEST 2 ] GPU adaptive_kernel (k_min=6, mass=0.88): avg_k=%.2f renorm==3.16 -> %s\n",
                    static_cast<double>(sum_k) / T, adp_ok ? "PASS" : "FAIL");
        ok = ok && adp_ok;

        cudaFree(dLog); cudaFree(dBias); cudaFree(dI_orig); cudaFree(dW_orig);
        cudaFree(dI_adp); cudaFree(dW_adp); cudaFree(dI_sort); cudaFree(dW_sort);
#else
        // Host Test 2 verification
        std::vector<int32_t> hIa; std::vector<float> hWa;
        ref_router_topk10_adaptive(logits, biases, T, ROUTED_SCALE, 6, 0.88f, false, hIa, hWa);
        bool adp_ok = true;
        int sum_k = 0;
        for (int t = 0; t < T; ++t) {
            int k_keep = 0;
            float w_sum = 0.0f;
            for (int k = 0; k < 10; ++k) {
                int eid = hIa[t * 10 + k];
                float w = hWa[t * 10 + k];
                if (eid >= 0) {
                    if (k != k_keep) adp_ok = false;
                    if (k > 0 && w > hWa[t * 10 + k - 1]) adp_ok = false;
                    w_sum += w; ++k_keep;
                } else if (eid != -1 || w != 0.0f) {
                    adp_ok = false;
                }
            }
            if (k_keep < 6 || k_keep > 10 || std::abs(w_sum - ROUTED_SCALE) > 1e-4f) adp_ok = false;
            sum_k += k_keep;
        }
        std::printf("  [TEST 2 ] Host adaptive_router (k_min=6, mass=0.88): avg_k=%.2f renorm==3.16 -> %s\n",
                    static_cast<double>(sum_k) / T, adp_ok ? "PASS" : "FAIL");
        ok = ok && adp_ok;
#endif
    }

    // --- Test 3: Hand-Crafted Free Batch-Union Reuse & Strong-Tail Promotion ---
    {
        // T=4 tokens, k_min=6, tail_thresh=0.075f:
        //   tok 0: core={10,20,30,40,50,60} (frac=0.14 each), weak tail={101,102,103,104} (frac=0.04 each -> all pruned!)
        //   tok 1: core={70,80,90,100,110,120}, weak tail={10, 20, 201, 202} -> 10 & 20 KEPT FOR FREE! 201,202 pruned!
        //   tok 2: core={130,140,150,160,170,180}, tail={300(0.09 >= 0.075 KEPT!), 203(0.03), 204(0.03), 205(0.03)}
        //   tok 3: core={190,200,210,220,230,240}, tail={300(0.03 -> KEPT FOR FREE from tok 2!), 70(0.03 -> FREE from tok 1!), 206, 207}
        // Expected unique experts: 6*4 (cores) + 1 (strong tail 300) = 25 unique experts (vs 37 unpruned -> -32.4%!)
        // Expected kept per token: tok0=6, tok1=8 (6+2 free!), tok2=7 (6+1 strong), tok3=8 (6+2 free!)
        const int T = 4;
        std::vector<int32_t> ids = {
             10,  20,  30,  40,  50,  60,  101, 102, 103, 104,
             70,  80,  90, 100, 110, 120,   10,  20, 201, 202,
            130, 140, 150, 160, 170, 180,  300, 203, 204, 205,
            190, 200, 210, 220, 230, 240,  300,  70, 206, 207
        };
        std::vector<float> ws = {
            0.14f, 0.14f, 0.14f, 0.14f, 0.14f, 0.14f, 0.04f, 0.04f, 0.04f, 0.04f,
            0.14f, 0.14f, 0.14f, 0.14f, 0.14f, 0.14f, 0.04f, 0.04f, 0.04f, 0.04f,
            0.14f, 0.14f, 0.14f, 0.14f, 0.14f, 0.12f, 0.09f, 0.03f, 0.03f, 0.03f,
            0.15f, 0.15f, 0.15f, 0.15f, 0.14f, 0.14f, 0.03f, 0.03f, 0.03f, 0.03f
        };
        for (auto& v : ws) v *= ROUTED_SCALE;

        UnionDedupResult ref = ref_build_union_dedup(ids, ws, T, 6, 0.075f);
        bool host_u_ok = (ref.U == 25) &&
                         (ref.kept_per_tok[0] == 6) &&
                         (ref.kept_per_tok[1] == 8) &&
                         (ref.kept_per_tok[2] == 7) &&
                         (ref.kept_per_tok[3] == 8) &&
                         (ref.free_union_recoveries == 4);
        // Check exact per-token renormalized sum == ROUTED_SCALE
        std::vector<float> tok_sums(T, 0.0f);
        for (int u = 0; u < ref.U; ++u) {
            for (int c = 0; c < ref.u_cnt[u]; ++c) {
                tok_sums[ref.u_toks[u * 16 + c]] += ref.u_rws[u * 16 + c];
            }
        }
        for (int t = 0; t < T; ++t) {
            if (std::abs(tok_sums[t] - ROUTED_SCALE) > 1e-4f) host_u_ok = false;
        }
        std::printf("  [TEST 3a] Free Batch-Union Reuse (U=%d/37, free_rec=%d, kept=[%d,%d,%d,%d]): %s\n",
                    ref.U, ref.free_union_recoveries,
                    ref.kept_per_tok[0], ref.kept_per_tok[1], ref.kept_per_tok[2], ref.kept_per_tok[3],
                    host_u_ok ? "PASS" : "FAIL");
        ok = ok && host_u_ok;

#ifndef CHONK_HOST_TEST_ONLY
        // Verify BOTH GPU build_moe_dedup_union_m4_kernel<4> AND build_moe_dedup_union_m16_kernel against ref!
        int32_t *dIds, *dNumU, *dExp, *dCnt, *dToks, *dSlots;
        uint8_t *dMask;
        float   *dW, *dRws;
        CUDA_CHECK(cudaMalloc(&dIds,   ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dW,     ws.size()  * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dIds, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dW,   ws.data(),  ws.size()  * sizeof(float),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dNumU,  sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dExp,   160 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dCnt,   160 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dMask,  160 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&dToks,  160 * 16 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dSlots, 160 * 16 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dRws,   160 * 16 * sizeof(float)));

        // M4 kernel
        build_moe_dedup_union_m4_kernel<4><<<1, 32>>>(
            dIds, dW, dNumU, dExp, dMask, dSlots, dRws, T, 6, 0.075f);
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t hU4 = 0;
        std::vector<int32_t> hExp4(40), hSlot4(40 * 4);
        std::vector<uint8_t> hMask4(40);
        std::vector<float>   hRw4(40 * 4);
        CUDA_CHECK(cudaMemcpy(&hU4, dNumU, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hExp4.data(),  dExp,   40 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hMask4.data(), dMask,  40 * sizeof(uint8_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hSlot4.data(), dSlots, 40 * 4 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hRw4.data(),   dRws,   40 * 4 * sizeof(float),   cudaMemcpyDeviceToHost));

        bool gpu_m4_ok = (hU4 == ref.U);
        std::vector<float> sums4(T, 0.0f);
        for (int u = 0; u < hU4 && gpu_m4_ok; ++u) {
            if (hExp4[u] != ref.u_exp[u] || hMask4[u] != ref.u_mask[u]) gpu_m4_ok = false;
            for (int t = 0; t < T; ++t) {
                if (hMask4[u] & (1u << t)) sums4[t] += hRw4[u * 4 + t];
            }
        }
        for (int t = 0; t < T; ++t) if (std::abs(sums4[t] - ROUTED_SCALE) > 1e-4f) gpu_m4_ok = false;

        // M16 kernel
        build_moe_dedup_union_m16_kernel<<<1, 32>>>(
            dIds, dW, dNumU, dExp, dCnt, dToks, dSlots, dRws, T, 6, 0.075f);
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t hU16 = 0;
        std::vector<int32_t> hExp16(160), hCnt16(160), hTok16(160 * 16), hSlot16(160 * 16);
        std::vector<float>   hRw16(160 * 16);
        CUDA_CHECK(cudaMemcpy(&hU16, dNumU, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hExp16.data(),  dExp,   160 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hCnt16.data(),  dCnt,   160 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hTok16.data(),  dToks,  160 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hSlot16.data(), dSlots, 160 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hRw16.data(),   dRws,   160 * 16 * sizeof(float),   cudaMemcpyDeviceToHost));

        bool gpu_m16_ok = (hU16 == ref.U);
        for (int u = 0; u < hU16 && gpu_m16_ok; ++u) {
            if (hExp16[u] != ref.u_exp[u] || hCnt16[u] != ref.u_cnt[u]) gpu_m16_ok = false;
            for (int c = 0; c < hCnt16[u]; ++c) {
                int idx = u * 16 + c;
                if (hTok16[idx] != ref.u_toks[idx] || hSlot16[idx] != ref.u_slots[idx] ||
                    std::abs(hRw16[idx] - ref.u_rws[idx]) > 1e-5f) gpu_m16_ok = false;
            }
        }
        std::printf("  [TEST 3b] GPU dedup_union_m4 (U=%d): %s | dedup_union_m16 (U=%d): %s\n",
                    hU4, gpu_m4_ok ? "PASS" : "FAIL", hU16, gpu_m16_ok ? "PASS" : "FAIL");
        ok = ok && gpu_m4_ok && gpu_m16_ok;

        cudaFree(dIds); cudaFree(dW); cudaFree(dNumU); cudaFree(dExp);
        cudaFree(dCnt); cudaFree(dMask); cudaFree(dToks); cudaFree(dSlots); cudaFree(dRws);
#endif
    }

    // --- Test 4: Unique-Expert DRAM Reduction Simulation across T = 4, 8, 12, 16 ---
    // Models realistic NemoChonk 512-expert routing (shared topic cluster + per-sequence diversity + realistic score decay!)
    {
        std::printf("\n  === Realistic 512-Expert Batch-Union Unique-Expert Reduction Simulation ===\n");
        std::printf("  %-4s | %-18s | %8s | %8s | %9s | %7s | %8s\n",
                    "T", "Config", "U_top10", "U_union", "DRAM Save", "k_eff", "MassKept");
        std::printf("  ----------------------------------------------------------------------------\n");

        struct Cfg { const char* name; int k_min; float tail_thresh; };
        Cfg cfgs[] = {
            {"k6  tail=0.075", 6, 0.075f},
            {"k6  tail=0.090", 6, 0.090f},
            {"k6  pure-union", 6, 1.000f},
            {"k7  tail=0.075", 7, 0.075f},
            {"k7  pure-union", 7, 1.000f},
        };
        const int TRIALS = 100;
        for (int T : {4, 8, 12, 16}) {
            // Generate TRIALS batches of realistic non-saturated sigmoid router logits
            // (4-seq C4 diverse prompts: 1 sequence per 4 tokens; top-10 spans ~[0.18 .. 0.05] frac)
            std::vector<std::vector<int32_t>> all_ids(TRIALS);
            std::vector<std::vector<float>>   all_ws(TRIALS);
            std::vector<float> biases(512, 0.0f);
            for (int tr = 0; tr < TRIALS; ++tr) {
                std::vector<float> global_pop(512);
                for (int e = 0; e < 512; ++e) global_pop[e] = rng.normal(0.8f);
                int n_seqs = std::max(1, (T + 3) / 4);
                std::vector<std::vector<float>> seq_topic(n_seqs, std::vector<float>(512));
                for (int sq = 0; sq < n_seqs; ++sq)
                    for (int e = 0; e < 512; ++e) seq_topic[sq][e] = rng.normal(1.0f);

                std::vector<float> logits(static_cast<size_t>(T) * 512);
                for (int t = 0; t < T; ++t) {
                    int sq = t / 4;
                    for (int e = 0; e < 512; ++e) {
                        logits[static_cast<size_t>(t) * 512 + e] =
                            -4.8f + global_pop[e] + seq_topic[sq][e] + rng.normal(1.2f);
                    }
                }
                ref_router_topk10_adaptive(logits, biases, T, ROUTED_SCALE, 10, 1.0f, true, all_ids[tr], all_ws[tr]);
            }

            double avg_u10 = 0.0;
            for (int tr = 0; tr < TRIALS; ++tr) {
                avg_u10 += ref_build_union_dedup(all_ids[tr], all_ws[tr], T, 10, 0.0f).U;
            }
            avg_u10 /= TRIALS;

            for (const auto& c : cfgs) {
                double avg_u = 0.0, avg_k = 0.0, avg_mass = 0.0;
                for (int tr = 0; tr < TRIALS; ++tr) {
                    UnionDedupResult r = ref_build_union_dedup(all_ids[tr], all_ws[tr], T, c.k_min, c.tail_thresh);
                    avg_u += r.U;
                    for (int t = 0; t < T; ++t) {
                        avg_k += r.kept_per_tok[t];
                        avg_mass += r.mass_kept_frac[t];
                    }
                }
                avg_u /= TRIALS;
                avg_k /= (TRIALS * T);
                avg_mass = (avg_mass / (TRIALS * T)) * 100.0;
                double save_pct = 100.0 * (1.0 - avg_u / avg_u10);
                std::printf("  T=%-2d | %-18s | %8.1f | %8.1f |  -%5.1f%%  |  %5.2f  |  %6.2f%%\n",
                            T, c.name, avg_u10, avg_u, save_pct, avg_k, avg_mass);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Test 6: Track E Layer-Wise Sensitivity Adaptive k_min[28] Schedule
    // ------------------------------------------------------------------------
    {
        constexpr int E = 512;
        bool sched_ok = true;
        // 6a) Safety invariants: base_k_min=10 ALWAYS returns 10; mode=0 ALWAYS returns base; slot<0 returns base
        for (int mode = 0; mode <= 4; ++mode) {
            for (int l = 0; l < 28; ++l) {
                if (compute_layer_k_min(l, 10, mode, 28) != 10) sched_ok = false;
                if (compute_layer_k_min(l, 6, 0, 28) != 6) sched_ok = false;
                int k = compute_layer_k_min(l, 6, mode, 28);
                if (k < 1 || k > 10) sched_ok = false;
            }
            if (compute_layer_k_min(-1, 6, mode, 28) != 6) sched_ok = false;
        }
        // 6b) Exact 28-layer averages at base_k_min=6
        const float avg0 = compute_schedule_avg_k_min(6, 0, 28);
        const float avg1 = compute_schedule_avg_k_min(6, 1, 28);
        const float avg2 = compute_schedule_avg_k_min(6, 2, 28);
        const float avg3 = compute_schedule_avg_k_min(6, 3, 28);
        const float avg4 = compute_schedule_avg_k_min(6, 4, 28);
        if (std::fabs(avg0 - 6.0f) > 1e-4f)          sched_ok = false;
        if (std::fabs(avg1 - 156.0f / 28.0f) > 1e-4f) sched_ok = false;
        if (std::fabs(avg2 - 148.0f / 28.0f) > 1e-4f) sched_ok = false;
        if (std::fabs(avg3 - 126.0f / 28.0f) > 1e-4f) sched_ok = false;
        if (std::fabs(avg4 - 158.0f / 28.0f) > 1e-4f) sched_ok = false;

        // 6c) Verify edge layers have strictly higher k_min than interior in UShapeMild (mode=1)
        if (compute_layer_k_min(0, 6, 1, 28) != 7 || compute_layer_k_min(27, 6, 1, 28) != 7 ||
            compute_layer_k_min(14, 6, 1, 28) != 5) {
            sched_ok = false;
        }
        // 6d) Tail threshold scaling sanity
        if (!(compute_layer_tail_thresh(0, 0.09f, 1, 28) < 0.09f &&
              compute_layer_tail_thresh(14, 0.09f, 1, 28) > 0.09f)) {
            sched_ok = false;
        }

        std::printf("[Test 6] Layer-Wise Adaptive k_min[28] Schedule (base=6): %s\n", sched_ok ? "PASS" : "FAIL");
        std::printf("  mode=0 Flat       : avg_k_min=%.2f (28x6)\n", avg0);
        std::printf("  mode=1 UShapeMild : avg_k_min=%.2f (8x7 edges + 20x5 interior -> stronger edges & -7.1%% core!)\n", avg1);
        std::printf("  mode=2 UShapeFast : avg_k_min=%.2f (8x6 edges + 20x5 interior -> -11.9%% core!)\n", avg2);
        std::printf("  mode=3 UShapeTurbo: avg_k_min=%.2f (6x6 + 2x5 + 20x4 interior -> -25.0%% core!)\n", avg3);
        std::printf("  mode=4 EarlyHeavy : avg_k_min=%.2f (6x7 early + 16x5 mid + 6x6 late)\n", avg4);

        // 6e) Full 28-layer DRAM reduction simulation across T=4 (MTP-3) & T=8 (C8)
        std::printf("\n  [28-Layer Cumulative Unique Experts: Flat k=6 vs UShape Schedules (tail=0.09)]\n");
        std::printf("  T  | Schedule           | Avg k_min | 28-Lyr U (vs top-10) | Delta vs Flat k=6\n");
        std::printf("  ---+--------------------+-----------+----------------------+------------------\n");
        const int sim_Ts[2] = {4, 8};
        const char* mode_names[4] = {"mode=0 Flat", "mode=1 UShapeMild", "mode=2 UShapeFast", "mode=3 UShapeTurbo"};
        for (int T : sim_Ts) {
            constexpr int N_SIM = 40;
            double u10_28 = 0.0;
            double u_mode[4] = {0.0, 0.0, 0.0, 0.0};
            std::vector<float> biases(E, 0.0f);
            for (int tr = 0; tr < N_SIM; ++tr) {
                int n_seqs = std::max(1, (T + 3) / 4);
                for (int l = 0; l < 28; ++l) {
                    std::vector<float> global_pop(E);
                    for (int e = 0; e < E; ++e) global_pop[e] = rng.normal(0.8f);
                    std::vector<std::vector<float>> seq_topic(n_seqs, std::vector<float>(E));
                    for (int sq = 0; sq < n_seqs; ++sq)
                        for (int e = 0; e < E; ++e) seq_topic[sq][e] = rng.normal(1.0f);
                    std::vector<float> logits(static_cast<size_t>(T) * E);
                    for (int t = 0; t < T; ++t) {
                        int sq = t / 4;
                        for (int e = 0; e < E; ++e) {
                            logits[static_cast<size_t>(t) * E + e] =
                                -4.8f + global_pop[e] + seq_topic[sq][e] + rng.normal(1.2f);
                        }
                    }
                    std::vector<int32_t> ids;
                    std::vector<float> ws;
                    ref_router_topk10_adaptive(logits, biases, T, ROUTED_SCALE, 10, 1.0f, true, ids, ws);
                    u10_28 += ref_build_union_dedup(ids, ws, T, 10, 0.0f).U;
                    for (int m = 0; m < 4; ++m) {
                        int km = compute_layer_k_min(l, 6, m, 28);
                        float tt = compute_layer_tail_thresh(l, 0.09f, m, 28);
                        u_mode[m] += ref_build_union_dedup(ids, ws, T, km, tt).U;
                    }
                }
            }
            u10_28 /= N_SIM;
            for (int m = 0; m < 4; ++m) u_mode[m] /= N_SIM;
            for (int m = 0; m < 4; ++m) {
                double save10 = 100.0 * (1.0 - u_mode[m] / u10_28);
                double save_flat = 100.0 * (1.0 - u_mode[m] / u_mode[0]);
                std::printf("  T=%-1d| %-18s |   %5.2f   | %6.1f  (-%4.1f%%)    | %+5.1f%%\n",
                            T, mode_names[m], compute_schedule_avg_k_min(6, m, 28), u_mode[m], save10, -save_flat);
            }
        }
        if (!sched_ok) ok = false;
    }

    return ok;
}

int main() {
#ifndef CHONK_HOST_TEST_ONLY
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Track 2: Batch-Union-Aware Adaptive MoE Test (GPU: %s SM %d.%d) ===\n",
                prop.name, prop.major, prop.minor);
#else
    std::printf("=== Track 2: Batch-Union-Aware Adaptive MoE Test (Host Verification) ===\n");
#endif
    bool ok = run_unit_tests();
    std::printf("\nOVERALL ADAPTIVE MOE TEST: %s\n", ok ? "ALL PASS!" : "FAILED!");
    return ok ? 0 : 1;
}
