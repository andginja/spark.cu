// Regression tests for FITQ-EoRA v11 CUDA data races:
//   1. SMEM WAR race / CTA barrier desync on `s_sub_nnz` across `if (nnz_tot == 0) continue;`
//      in all 4 Family-C W2 kernels (verified under `compute-sanitizer --tool racecheck`),
//      covering empty->non-empty, empty->empty->non-empty, empty final kg4, outer m0/tile wraps,
//      and both IS_MASK=true and IS_MASK=false MoE paths.
//   2. Inter-kernel PDL RAW race in `fitq_v11_dense_prep_z_kernel` and `fitq_v11_moe_w1_prep_x_kernel`
//      when launched with `enable_pdl = true` after a PDL producer that signals `launch_dependents`
//      before completing its global stores.

#include "../src/kernels_fitq_eora_v11.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error [%s:%d]: %s\n",                             \
                         __FILE__, __LINE__, cudaGetErrorString(err__));                 \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

using namespace spark_v11::fitq_eora;
using namespace spark_v11::fitq_kernels;

namespace {

// Dummy PDL producer: signals `griddepcontrol.launch_dependents` immediately, spins for `spin_cycles`,
// and only then writes `val` to every element of `out`. Any dependent kernel launched with
// `programmaticStreamSerializationAllowed=1` that omits `v11_pdl_wait(enable_pdl)` will start early
// and read stale zeros instead of `val`.
template <typename OutT>
__global__ void dummy_pdl_producer_kernel(OutT* __restrict__ out, int n, float val, uint64_t spin_cycles) {
    if (threadIdx.x == 0) {
        v11_pdl_launch_dep(1u);
    }
    const uint64_t t0 = clock64();
    while (static_cast<uint64_t>(clock64() - t0) < spin_cycles) {
        // Busy-wait so any consumer missing griddepcontrol.wait overlaps before stores land.
    }
    asm volatile("" ::: "memory");
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            out[i] = __float2bfloat16(val);
        } else {
            out[i] = __float2half(val);
        }
    }
}

void test_family_c_w2_smem_war_all_4_kernels(cudaStream_t stream) {
    // Pattern `(kg4 % 3) == 1 && kg4 != 31` across 32 kg4 blocks (N_mid=4096) exercises:
    //   - empty(0) -> non-empty(1)
    //   - empty(2) -> empty(3) -> non-empty(4) (consecutive empty iterations)
    //   - empty final kg4 = 31 (empty exit before outer m0/tile loop wrap)
    // M = 6 wraps `for (int m0 = 0; m0 < M; m0 += 4)` in shared_w2 / splitk.
    constexpr int M = 6;
    constexpr int N_mid = 4096;
    constexpr int D_out = 512;  // G_out = 8 (multiple of 8 for splitk path)
    constexpr int G_out = D_out / 64;
    constexpr int B_words = 5;  // RATE_2P5
    constexpr int col_w_shared = G_out * B_words;
    constexpr int col_w_moe = kV11MoeG64 * B_words; // 12 * 5 = 60

    std::vector<__half> h_mid_host(static_cast<size_t>(M) * N_mid, __float2half(0.0f));
    for (int m = 0; m < M; ++m) {
        for (int kg4 = 0; kg4 < (N_mid / 128); ++kg4) {
            if ((kg4 % 3) == 1 && kg4 != 31) {
                const int base = kg4 * 128;
                h_mid_host[static_cast<size_t>(m) * N_mid + base + 0]  = __float2half(1.25f);
                h_mid_host[static_cast<size_t>(m) * N_mid + base + 33] = __float2half(0.75f);
                h_mid_host[static_cast<size_t>(m) * N_mid + base + 66] = __float2half(1.50f);
                h_mid_host[static_cast<size_t>(m) * N_mid + base + 99] = __float2half(0.50f);
            }
        }
    }

    // Non-trivial packed trellis words & FP16 scales (0x3C00 = 1.0f)
    std::vector<uint32_t> w_shared_h(static_cast<size_t>(N_mid) * col_w_shared, 0xA5A55A5Au);
    std::vector<uint16_t> s_shared_h(static_cast<size_t>(N_mid) * G_out, 0x3C00u);
    std::vector<uint32_t> w_moe_h(static_cast<size_t>(N_mid) * col_w_moe, 0xA5A55A5Au);
    std::vector<uint16_t> s_moe_h(static_cast<size_t>(N_mid) * kV11MoeG64, 0x3C00u);

    __half* d_h_mid = nullptr;
    uint32_t* d_w_shared = nullptr;
    uint16_t* d_s_shared = nullptr;
    float* d_y_shared_splitk = nullptr;
    float* d_y_shared_nosplit = nullptr;
    float* d_rot_scratch = nullptr;

    CUDA_CHECK(cudaMalloc(&d_h_mid, h_mid_host.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w_shared, w_shared_h.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_s_shared, s_shared_h.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_y_shared_splitk, static_cast<size_t>(M) * D_out * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_shared_nosplit, static_cast<size_t>(M) * D_out * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rot_scratch, static_cast<size_t>(M) * D_out * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_h_mid, h_mid_host.data(), h_mid_host.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_shared, w_shared_h.data(), w_shared_h.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_shared, s_shared_h.data(), s_shared_h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    // (1a) shared_w2_left_wht64_colsp_splitk_v11_kernel
    CUDA_CHECK(cudaMemsetAsync(d_rot_scratch, 0, static_cast<size_t>(M) * D_out * sizeof(float), stream));
    CUDA_CHECK((launch_shared_w2_left_wht64_colsp_v11<__half, float>(
        V11TrellisRate::RATE_2P5, V11TrellisCodec::CODEC_3INSTP_F16,
        d_w_shared, d_s_shared, d_h_mid, nullptr, d_y_shared_splitk,
        M, D_out, N_mid, 0.0f, 1.0f, true, false, stream, d_rot_scratch)));

    // (1b) shared_w2_left_wht64_colsp_v11_kernel (f32_rot_scratch == nullptr)
    CUDA_CHECK((launch_shared_w2_left_wht64_colsp_v11<__half, float>(
        V11TrellisRate::RATE_2P5, V11TrellisCodec::CODEC_3INSTP_F16,
        d_w_shared, d_s_shared, d_h_mid, nullptr, d_y_shared_nosplit,
        M, D_out, N_mid, 0.0f, 1.0f, true, false, stream, nullptr)));

    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> y_sk(static_cast<size_t>(M) * D_out);
    std::vector<float> y_ns(static_cast<size_t>(M) * D_out);
    CUDA_CHECK(cudaMemcpy(y_sk.data(), d_y_shared_splitk, y_sk.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y_ns.data(), d_y_shared_nosplit, y_ns.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_shared_diff = 0.0f;
    float max_shared_abs = 0.0f;
    for (size_t i = 0; i < y_sk.size(); ++i) {
        CHECK(std::isfinite(y_sk[i]) && std::isfinite(y_ns[i]));
        max_shared_abs = std::max(max_shared_abs, std::fabs(y_ns[i]));
        max_shared_diff = std::max(max_shared_diff, std::fabs(y_sk[i] - y_ns[i]));
    }
    CHECK(max_shared_abs > 1e-3f);
    CHECK(max_shared_diff < 1e-3f);

    // (1c) moe_w2_left_wht64_colsp_v11_kernel & (1d) moe_w2_left_wht64_colsp_mixed_v11_kernel
    // Use U = 24 unique experts (2 chunks/exp * SPLIT_K=6 = 288 tiles > gridDim.x=192 -> wraps outer tile loop!)
    // and test BOTH list mode (IS_MASK=false) and mask mode (IS_MASK=true).
    constexpr int U = 24;
    uint32_t* d_w_moe = nullptr;
    uint16_t* d_s_moe = nullptr;
    const uint32_t** d_w_ptrs = nullptr;
    const uint16_t** d_s_ptrs = nullptr;
    uint8_t* d_exp_rates = nullptr;
    int32_t* d_num_unique = nullptr;
    int32_t* d_u_exp = nullptr;
    uint8_t* d_u_mask = nullptr;
    int32_t* d_u_cnt = nullptr;
    int32_t* d_u_toks = nullptr;
    int32_t* d_u_slots = nullptr;
    float* d_u_rws = nullptr;
    float* d_out_unif_list = nullptr;
    float* d_out_mixed_list = nullptr;
    float* d_out_unif_mask = nullptr;
    float* d_out_mixed_mask = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w_moe, w_moe_h.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_s_moe, s_moe_h.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_w_ptrs, sizeof(uint32_t*)));
    CUDA_CHECK(cudaMalloc(&d_s_ptrs, sizeof(uint16_t*)));
    CUDA_CHECK(cudaMalloc(&d_exp_rates, sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_num_unique, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp, U * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_mask, U * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt, U * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks, static_cast<size_t>(U) * M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots, static_cast<size_t>(U) * M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws, static_cast<size_t>(U) * M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_unif_list, static_cast<size_t>(M) * kV11MoeKLat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_mixed_list, static_cast<size_t>(M) * kV11MoeKLat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_unif_mask, static_cast<size_t>(M) * kV11MoeKLat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_mixed_mask, static_cast<size_t>(M) * kV11MoeKLat * sizeof(float)));

    const uint32_t* h_wp = d_w_moe;
    const uint16_t* h_sp = d_s_moe;
    const uint8_t h_rate = static_cast<uint8_t>(V11TrellisRate::RATE_2P5);
    const int32_t h_nu = U;
    std::vector<int32_t> h_exp(U, 0);
    std::vector<uint8_t> h_mask(U, static_cast<uint8_t>((1u << M) - 1u));
    std::vector<int32_t> h_cnt(U, M);
    std::vector<int32_t> h_toks(static_cast<size_t>(U) * M);
    std::vector<int32_t> h_slots(static_cast<size_t>(U) * M);
    std::vector<float> h_rws(static_cast<size_t>(U) * M, 1.0f / static_cast<float>(U));
    for (int u = 0; u < U; ++u) {
        for (int m = 0; m < M; ++m) {
            h_toks[static_cast<size_t>(u) * M + m]  = m;
            h_slots[static_cast<size_t>(u) * M + m] = m;
        }
    }

    CUDA_CHECK(cudaMemcpy(d_w_moe, w_moe_h.data(), w_moe_h.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_moe, s_moe_h.data(), s_moe_h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_ptrs, &h_wp, sizeof(h_wp), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_ptrs, &h_sp, sizeof(h_sp), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_exp_rates, &h_rate, sizeof(h_rate), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_num_unique, &h_nu, sizeof(h_nu), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_exp, h_exp.data(), h_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_mask, h_mask.data(), h_mask.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_cnt, h_cnt.data(), h_cnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_rws, h_rws.data(), h_rws.size() * sizeof(float), cudaMemcpyHostToDevice));

    // List mode (IS_MASK = false, top_k_or_stride = M)
    CUDA_CHECK(cudaMemsetAsync(d_out_unif_list, 0, static_cast<size_t>(M) * kV11MoeKLat * sizeof(float), stream));
    CUDA_CHECK((launch_moe_w2_left_wht64_colsp_v11<__half>(
        V11TrellisRate::RATE_2P5, V11TrellisCodec::CODEC_3INSTP_F16,
        d_w_ptrs, d_s_ptrs, d_num_unique, d_u_exp, nullptr,
        d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
        d_h_mid, nullptr, d_out_unif_list, M, M, N_mid,
        0.0f, 1.0f, true, false, stream, /*hmma_override=*/0)));

    CUDA_CHECK(cudaMemsetAsync(d_out_mixed_list, 0, static_cast<size_t>(M) * kV11MoeKLat * sizeof(float), stream));
    CUDA_CHECK((launch_moe_w2_left_wht64_colsp_mixed_v11<__half>(
        d_w_ptrs, d_s_ptrs, d_exp_rates, d_num_unique, d_u_exp, nullptr,
        d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
        d_h_mid, nullptr, d_out_mixed_list, M, M, N_mid,
        0.0f, 1.0f, true, false, stream, /*hmma_override=*/0)));

    // Mask mode (IS_MASK = true, d_u_cnt = nullptr, d_u_toks = nullptr, top_k_or_stride = M)
    CUDA_CHECK(cudaMemsetAsync(d_out_unif_mask, 0, static_cast<size_t>(M) * kV11MoeKLat * sizeof(float), stream));
    CUDA_CHECK((launch_moe_w2_left_wht64_colsp_v11<__half>(
        V11TrellisRate::RATE_2P5, V11TrellisCodec::CODEC_3INSTP_F16,
        d_w_ptrs, d_s_ptrs, d_num_unique, d_u_exp, d_u_mask,
        nullptr, nullptr, d_u_slots, d_u_rws,
        d_h_mid, nullptr, d_out_unif_mask, M, M, N_mid,
        0.0f, 1.0f, true, false, stream, /*hmma_override=*/0)));

    CUDA_CHECK(cudaMemsetAsync(d_out_mixed_mask, 0, static_cast<size_t>(M) * kV11MoeKLat * sizeof(float), stream));
    CUDA_CHECK((launch_moe_w2_left_wht64_colsp_mixed_v11<__half>(
        d_w_ptrs, d_s_ptrs, d_exp_rates, d_num_unique, d_u_exp, d_u_mask,
        nullptr, nullptr, d_u_slots, d_u_rws,
        d_h_mid, nullptr, d_out_mixed_mask, M, M, N_mid,
        0.0f, 1.0f, true, false, stream, /*hmma_override=*/0)));

    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> y_ul(static_cast<size_t>(M) * kV11MoeKLat);
    std::vector<float> y_ml(static_cast<size_t>(M) * kV11MoeKLat);
    std::vector<float> y_um(static_cast<size_t>(M) * kV11MoeKLat);
    std::vector<float> y_mm(static_cast<size_t>(M) * kV11MoeKLat);
    CUDA_CHECK(cudaMemcpy(y_ul.data(), d_out_unif_list, y_ul.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y_ml.data(), d_out_mixed_list, y_ml.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y_um.data(), d_out_unif_mask, y_um.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y_mm.data(), d_out_mixed_mask, y_mm.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_moe_diff = 0.0f;
    float max_moe_abs = 0.0f;
    for (size_t i = 0; i < y_ul.size(); ++i) {
        CHECK(std::isfinite(y_ul[i]) && std::isfinite(y_ml[i]) && std::isfinite(y_um[i]) && std::isfinite(y_mm[i]));
        max_moe_abs = std::max(max_moe_abs, std::fabs(y_ul[i]));
        max_moe_diff = std::max(max_moe_diff, std::fabs(y_ul[i] - y_ml[i]));
        max_moe_diff = std::max(max_moe_diff, std::fabs(y_ul[i] - y_um[i]));
        max_moe_diff = std::max(max_moe_diff, std::fabs(y_ul[i] - y_mm[i]));
    }
    CHECK(max_moe_abs > 1e-3f);
    CHECK(max_moe_diff < 1e-3f);

    CUDA_CHECK(cudaFree(d_h_mid)); CUDA_CHECK(cudaFree(d_w_shared)); CUDA_CHECK(cudaFree(d_s_shared));
    CUDA_CHECK(cudaFree(d_y_shared_splitk)); CUDA_CHECK(cudaFree(d_y_shared_nosplit)); CUDA_CHECK(cudaFree(d_rot_scratch));
    CUDA_CHECK(cudaFree(d_w_moe)); CUDA_CHECK(cudaFree(d_s_moe)); CUDA_CHECK(cudaFree(d_w_ptrs)); CUDA_CHECK(cudaFree(d_s_ptrs));
    CUDA_CHECK(cudaFree(d_exp_rates)); CUDA_CHECK(cudaFree(d_num_unique)); CUDA_CHECK(cudaFree(d_u_exp)); CUDA_CHECK(cudaFree(d_u_mask));
    CUDA_CHECK(cudaFree(d_u_cnt)); CUDA_CHECK(cudaFree(d_u_toks)); CUDA_CHECK(cudaFree(d_u_slots)); CUDA_CHECK(cudaFree(d_u_rws));
    CUDA_CHECK(cudaFree(d_out_unif_list)); CUDA_CHECK(cudaFree(d_out_mixed_list));
    CUDA_CHECK(cudaFree(d_out_unif_mask)); CUDA_CHECK(cudaFree(d_out_mixed_mask));

    std::printf("[PASS] Test 1: All 4 Family-C W2 kernels (list+mask, empty->empty->non-empty, m0/tile wrap, max_shared_diff=%.6f, max_moe_diff=%.6f)\n",
                max_shared_diff, max_moe_diff);
}

void test_pdl_raw_prep_kernels(cudaStream_t stream) {
    // 2a. fitq_v11_dense_prep_z_kernel preceded by spinning PDL producer writing X_in = 1.0f
    {
        constexpr int M = 2;
        constexpr int K = 512;
        constexpr int R = 16;
        __nv_bfloat16* d_x = nullptr;
        __half* d_v = nullptr;
        float* d_z = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_v, static_cast<size_t>(R) * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_z, static_cast<size_t>(M) * R * sizeof(float)));

        std::vector<__half> h_v(static_cast<size_t>(R) * K, __float2half(1.0f));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__half), cudaMemcpyHostToDevice));

        for (int iter = 0; iter < 16; ++iter) {
            CUDA_CHECK(cudaMemsetAsync(d_x, 0, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16), stream));
            CUDA_CHECK(cudaMemsetAsync(d_z, 0, static_cast<size_t>(M) * R * sizeof(float), stream));

            // Producer signals launch_dependents BEFORE spinning and storing 1.0f into d_x
            dummy_pdl_producer_kernel<__nv_bfloat16><<<4, 128, 0, stream>>>(d_x, M * K, 1.0f, 500000ULL);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(launch_pdl_v11(
                true, dim3(R), dim3(256), 0u, stream,
                fitq_v11_dense_prep_z_kernel<__nv_bfloat16, 16>,
                static_cast<const __nv_bfloat16*>(d_x),
                static_cast<const __half*>(nullptr),
                static_cast<const __half*>(d_v),
                d_z, M, K, R, 1u));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> h_z(static_cast<size_t>(M) * R);
            CUDA_CHECK(cudaMemcpy(h_z.data(), d_z, h_z.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_z.size(); ++i) {
                if (std::fabs(h_z[i] - static_cast<float>(K)) > 1e-2f) {
                    std::fprintf(stderr, "FAIL [dense_prep_z PDL RAW]: iter=%d idx=%zu got=%.3f expected=%.1f\n",
                                 iter, i, h_z[i], static_cast<float>(K));
                    std::exit(1);
                }
            }
        }
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_v)); CUDA_CHECK(cudaFree(d_z));
        std::printf("[PASS] Test 2a: fitq_v11_dense_prep_z_kernel respects PDL wait (16/16 iters exact)\n");
    }

    // 2b. fitq_v11_moe_w1_prep_x_kernel preceded by spinning PDL producer writing X_lat_h = 1.0f
    //     Checks z_raw, x_pnorm (chunk 0) AND x_rot_h energy across all 12 g64 blocks (chunks 0, 1, 2).
    {
        constexpr int M = 2;
        constexpr int K = kV11MoeKLat; // 768
        constexpr int R = 16;
        __half* d_x = nullptr;
        __half* d_v = nullptr;
        V11MoeW1PrepBuffers prep{};
        CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(M) * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_v, static_cast<size_t>(R) * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&prep.z_raw, static_cast<size_t>(M) * R * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&prep.x_pnorm, static_cast<size_t>(M) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&prep.x_rot_h, static_cast<size_t>(M) * K * sizeof(__half)));

        // Orthonormal basis V16_shared[r, r] = 1.0 -> z_raw[m, r] == 1.0, x_pnorm[m] == sqrt(768 - 16),
        // and orthogonal Bent-WHT64 preserves per-g64 L2 energy: 48.0 for g=0 and 64.0 for g=1..11!
        std::vector<__half> h_v(static_cast<size_t>(R) * K, __float2half(0.0f));
        for (int r = 0; r < R; ++r) {
            h_v[static_cast<size_t>(r) * K + r] = __float2half(1.0f);
        }
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__half), cudaMemcpyHostToDevice));
        const float expected_pnorm = std::sqrt(static_cast<float>(K - R));

        for (int iter = 0; iter < 16; ++iter) {
            CUDA_CHECK(cudaMemsetAsync(d_x, 0, static_cast<size_t>(M) * K * sizeof(__half), stream));
            CUDA_CHECK(cudaMemsetAsync(prep.z_raw, 0, static_cast<size_t>(M) * R * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(prep.x_pnorm, 0, static_cast<size_t>(M) * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(prep.x_rot_h, 0, static_cast<size_t>(M) * K * sizeof(__half), stream));

            dummy_pdl_producer_kernel<__half><<<4, 128, 0, stream>>>(d_x, M * K, 1.0f, 500000ULL);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(launch_pdl_v11(
                true, dim3(M * 3), dim3(128), 0u, stream,
                fitq_v11_moe_w1_prep_x_kernel<true>,
                static_cast<const __half*>(d_x),
                static_cast<const __half*>(d_v),
                prep, M, 1u));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> h_z(static_cast<size_t>(M) * R);
            std::vector<float> h_pn(M);
            std::vector<__half> h_rot(static_cast<size_t>(M) * K);
            CUDA_CHECK(cudaMemcpy(h_z.data(), prep.z_raw, h_z.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_pn.data(), prep.x_pnorm, h_pn.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_rot.data(), prep.x_rot_h, h_rot.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            for (int m = 0; m < M; ++m) {
                if (std::fabs(h_pn[m] - expected_pnorm) > 1e-2f) {
                    std::fprintf(stderr, "FAIL [moe_w1_prep_x PDL RAW]: iter=%d m=%d x_pnorm=%.3f expected=%.3f\n",
                                 iter, m, h_pn[m], expected_pnorm);
                    std::exit(1);
                }
                for (int g = 0; g < kV11MoeG64; ++g) {
                    float energy = 0.0f;
                    for (int k = 0; k < 64; ++k) {
                        const float v = __half2float(h_rot[static_cast<size_t>(m) * K + g * 64 + k]);
                        energy += v * v;
                    }
                    const float expected_e = (g == 0) ? 48.0f : 64.0f;
                    if (std::fabs(energy - expected_e) > 1.0f) {
                        std::fprintf(stderr, "FAIL [moe_w1_prep_x PDL RAW]: iter=%d m=%d g=%d energy=%.3f expected=%.1f\n",
                                     iter, m, g, energy, expected_e);
                        std::exit(1);
                    }
                }
            }
            for (size_t i = 0; i < h_z.size(); ++i) {
                if (std::fabs(h_z[i] - 1.0f) > 1e-2f) {
                    std::fprintf(stderr, "FAIL [moe_w1_prep_x PDL RAW]: iter=%d idx=%zu z_raw=%.3f expected=1.0\n",
                                 iter, i, h_z[i]);
                    std::exit(1);
                }
            }
        }
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_v));
        CUDA_CHECK(cudaFree(prep.z_raw)); CUDA_CHECK(cudaFree(prep.x_pnorm)); CUDA_CHECK(cudaFree(prep.x_rot_h));
        std::printf("[PASS] Test 2b: fitq_v11_moe_w1_prep_x_kernel respects PDL wait (16/16 iters, all 3 chunks exact)\n");
    }
}

} // namespace

int main() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    test_family_c_w2_smem_war_all_4_kernels(stream);
    test_pdl_raw_prep_kernels(stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("ALL V11 FITQ-EORA RACE REGRESSION TESTS PASSED!\n");
    return 0;
}
