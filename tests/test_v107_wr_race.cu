// tests/test_v107_wr_race.cu — Regression & compute-sanitizer racecheck test for the
// v10.7 double-buffered wide-residual kernels with WHT16 amax reduction:
//   1. wide_residual_write_and_read_rmsnorm_i8_v107_kernel<false, true>
//   2. wide_residual_write_and_dual_read_rmsnorm_i8_v107_kernel<false, true>
//      (both dual-amax and single-amax A-only / B-only paths)
//
// At T=4096, D=3072, fast_grid_x = min(T, 3 * num_sms) never divides T=4096, so
// CTAs split across consecutive even and odd row counts; on odd-row-count CTAs
// (final buf == 0), reusing warp_sums[0] / ws_a[0] / ws_b[0] post-loop without
// a preceding __syncthreads() causes a shared-memory WAR race.
//
// Build & verify on GB10 (sm_121a):
//   make test_v107_wr_race
//   compute-sanitizer --tool racecheck ./build/test_v107_wr_race

#include "kernels_misc.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace chonk::kernels;

#define CUDA_CHECK(call)                                                                                \
    do {                                                                                                \
        cudaError_t _e = (call);                                                                        \
        if (_e != cudaSuccess) {                                                                        \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

static float pseudo_rand(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return (static_cast<float>((state >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
}

static float u32_to_f32(uint32_t bits) {
    float val = 0.0f;
    std::memcpy(&val, &bits, sizeof(float));
    return val;
}

static float max_abs_diff_bf16(const std::vector<__nv_bfloat16>& a,
                               const std::vector<__nv_bfloat16>& b) {
    float max_err = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) return INFINITY;
        max_err = std::fmax(max_err, std::fabs(fa - fb));
    }
    return max_err;
}

static bool check_amax_close(const char* label, uint32_t got_u32, uint32_t ref_u32) {
    const float got = u32_to_f32(got_u32);
    const float ref = u32_to_f32(ref_u32);
    const float rel = (ref > 0.0f) ? std::fabs(got - ref) / ref : std::fabs(got - ref);
    const bool ok = std::isfinite(got) && std::isfinite(ref) && (ref > 0.0f) && (rel <= 1e-3f);
    std::printf("    %s: got=%.6f ref=%.6f rel_err=%.6g -> %s\n",
                label, got, ref, rel, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    if (!detail_wr_i8::v107_wr_fast_enabled()) {
        std::fprintf(stderr, "ERROR: SPARK_V107_WR_FAST=0 disables the v10.7 kernels under test.\n");
        return 1;
    }

    constexpr int T = 4096;
    constexpr int D = 3072;
    constexpr int n_g = D / 32;
    constexpr float eps = 1e-5f;
    constexpr float max_forget = 0.1f;

    const int num_sms = detail_wr_i8::v107_wr_num_sms();
    const int fast_grid_x = std::min(T, num_sms * 3);
    const int min_rows = T / fast_grid_x;
    const int max_rows = (T + fast_grid_x - 1) / fast_grid_x;
    std::printf("test_v107_wr_race: T=%d D=%d num_sms=%d fast_grid_x=%d rows/CTA=[%d..%d]\n",
                T, D, num_sms, fast_grid_x, min_rows, max_rows);

    uint32_t rng = 0x5A17C3D1u;
    const size_t td = static_cast<size_t>(T) * static_cast<size_t>(D);
    const size_t streams_i8_elems = td * 3u;
    const size_t streams_sc_elems = static_cast<size_t>(T) * 3u * static_cast<size_t>(n_g);

    std::vector<__nv_bfloat16> h_x0(td);
    std::vector<__nv_bfloat16> h_upd(td);
    std::vector<__nv_bfloat16> h_norm_a(D);
    std::vector<__nv_bfloat16> h_norm_b(D);
    std::vector<__nv_bfloat16> h_wl(3), h_rl(3), h_rd_a(3), h_rd_b(3);

    for (auto& v : h_x0)     v = __float2bfloat16_rn(pseudo_rand(rng) * 1.25f);
    for (auto& v : h_upd)    v = __float2bfloat16_rn(pseudo_rand(rng) * 0.75f);
    for (auto& v : h_norm_a) v = __float2bfloat16_rn(0.5f + 0.5f * std::fabs(pseudo_rand(rng)));
    for (auto& v : h_norm_b) v = __float2bfloat16_rn(0.5f + 0.5f * std::fabs(pseudo_rand(rng)));
    for (int i = 0; i < 3; ++i) {
        h_wl[i]   = __float2bfloat16_rn(pseudo_rand(rng) * 0.5f);
        h_rl[i]   = __float2bfloat16_rn(pseudo_rand(rng) * 0.5f);
        h_rd_a[i] = __float2bfloat16_rn(pseudo_rand(rng) * 0.5f);
        h_rd_b[i] = __float2bfloat16_rn(pseudo_rand(rng) * 0.5f);
    }

    __nv_bfloat16 *d_x0 = nullptr, *d_upd = nullptr;
    __nv_bfloat16 *d_norm_a = nullptr, *d_norm_b = nullptr;
    __nv_bfloat16 *d_wl = nullptr, *d_rl = nullptr, *d_rd_a = nullptr, *d_rd_b = nullptr;
    __nv_bfloat16 *d_y_a = nullptr, *d_y_b = nullptr, *d_y_a_ref = nullptr, *d_y_b_ref = nullptr;
    int8_t *d_streams_i8_init = nullptr, *d_streams_i8_v107 = nullptr, *d_streams_i8_ref = nullptr;
    __half *d_streams_sc_init = nullptr, *d_streams_sc_v107 = nullptr, *d_streams_sc_ref = nullptr;
    uint32_t *d_amax_a = nullptr, *d_amax_b = nullptr, *d_amax_a_ref = nullptr, *d_amax_b_ref = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x0, td * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_upd, td * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_norm_a, static_cast<size_t>(D) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_norm_b, static_cast<size_t>(D) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wl, 3 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_rl, 3 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_rd_a, 3 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_rd_b, 3 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y_a, td * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y_b, td * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y_a_ref, td * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y_b_ref, td * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_streams_i8_init, streams_i8_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_streams_i8_v107, streams_i8_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_streams_i8_ref, streams_i8_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_streams_sc_init, streams_sc_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_streams_sc_v107, streams_sc_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_streams_sc_ref, streams_sc_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_amax_a, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_amax_b, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_amax_a_ref, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_amax_b_ref, sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_x0, h_x0.data(), td * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_upd, h_upd.data(), td * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm_a, h_norm_a.data(), static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm_b, h_norm_b.data(), static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wl, h_wl.data(), 3 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rl, h_rl.data(), 3 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rd_a, h_rd_a.data(), 3 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rd_b, h_rd_b.data(), 3 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    launch_wide_residual_init_i8_from_bf16(d_x0, d_streams_i8_init, d_streams_sc_init, D, T, nullptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    auto reset_streams = [&]() {
        CUDA_CHECK(cudaMemcpy(d_streams_i8_v107, d_streams_i8_init, streams_i8_elems * sizeof(int8_t), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_streams_i8_ref,  d_streams_i8_init, streams_i8_elems * sizeof(int8_t), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_streams_sc_v107, d_streams_sc_init, streams_sc_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_streams_sc_ref,  d_streams_sc_init, streams_sc_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
    };

    const unsigned int ref_grid_x = detail_wr_i8::grid_x_for_rows(T);
    std::vector<__nv_bfloat16> h_y_a(td), h_y_b(td), h_y_a_ref(td), h_y_b_ref(td);
    bool all_ok = true;

    // ------------------------------------------------------------------------
    // Case 1: Single-read v10.7 kernel with WHT16 amax enabled
    // ------------------------------------------------------------------------
    {
        reset_streams();
        launch_wide_residual_write_and_read_i8(
            d_streams_i8_v107, d_streams_sc_v107, d_upd, nullptr,
            d_wl, d_rl, max_forget, d_rd_a, d_norm_a, d_y_a,
            D, eps, T, nullptr, false,
            nullptr, nullptr, 0, nullptr, d_amax_a);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemset(d_amax_a_ref, 0, sizeof(uint32_t)));
        wide_residual_write_and_read_rmsnorm_i8_kernel<1, false, true><<<ref_grid_x, 384>>>(
            d_streams_i8_ref, d_streams_sc_ref, d_upd, nullptr,
            d_wl, d_rl, max_forget, d_rd_a, d_norm_a, d_y_a_ref,
            nullptr, nullptr, nullptr, d_amax_a_ref,
            D, eps, T, T, 0u);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_y_a.data(), d_y_a, td * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_y_a_ref.data(), d_y_a_ref, td * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        uint32_t amax_got = 0u, amax_ref = 0u;
        CUDA_CHECK(cudaMemcpy(&amax_got, d_amax_a, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&amax_ref, d_amax_a_ref, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        const float y_err = max_abs_diff_bf16(h_y_a, h_y_a_ref);
        const bool y_ok = (y_err <= 2e-2f);
        std::printf("  [1] wide_residual_write_and_read_rmsnorm_i8_v107: Y_max_err=%.5f -> %s\n",
                    y_err, y_ok ? "PASS" : "FAIL");
        const bool amax_ok = check_amax_close("amax", amax_got, amax_ref);
        all_ok = all_ok && y_ok && amax_ok;
    }

    // ------------------------------------------------------------------------
    // Case 2: Dual-read v10.7 kernel with BOTH d_amax_a_out and d_amax_b_out
    // ------------------------------------------------------------------------
    {
        reset_streams();
        launch_wide_residual_write_and_dual_read_i8(
            d_streams_i8_v107, d_streams_sc_v107, d_upd, nullptr,
            d_wl, d_rl, max_forget,
            d_rd_a, d_norm_a, d_y_a,
            d_rd_b, d_norm_b, d_y_b,
            D, eps, T, nullptr, false,
            nullptr, nullptr, 0, nullptr,
            d_amax_a, d_amax_b, nullptr, nullptr);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemset(d_amax_a_ref, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_amax_b_ref, 0, sizeof(uint32_t)));
        wide_residual_write_and_dual_read_rmsnorm_i8_kernel<1, false, true><<<ref_grid_x, 384>>>(
            d_streams_i8_ref, d_streams_sc_ref, d_upd, nullptr,
            d_wl, d_rl, max_forget,
            d_rd_a, d_norm_a, d_y_a_ref,
            d_rd_b, d_norm_b, d_y_b_ref,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            d_amax_a_ref, d_amax_b_ref,
            D, eps, T, T, 0u);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_y_a.data(), d_y_a, td * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_y_b.data(), d_y_b, td * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_y_a_ref.data(), d_y_a_ref, td * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_y_b_ref.data(), d_y_b_ref, td * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        uint32_t amax_a_got = 0u, amax_b_got = 0u, amax_a_ref = 0u, amax_b_ref = 0u;
        CUDA_CHECK(cudaMemcpy(&amax_a_got, d_amax_a, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&amax_b_got, d_amax_b, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&amax_a_ref, d_amax_a_ref, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&amax_b_ref, d_amax_b_ref, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        const float ya_err = max_abs_diff_bf16(h_y_a, h_y_a_ref);
        const float yb_err = max_abs_diff_bf16(h_y_b, h_y_b_ref);
        const bool y_ok = (ya_err <= 2e-2f) && (yb_err <= 2e-2f);
        std::printf("  [2] wide_residual_write_and_dual_read_rmsnorm_i8_v107 (dual amax): Ya_err=%.5f Yb_err=%.5f -> %s\n",
                    ya_err, yb_err, y_ok ? "PASS" : "FAIL");
        const bool amax_a_ok = check_amax_close("amax_a", amax_a_got, amax_a_ref);
        const bool amax_b_ok = check_amax_close("amax_b", amax_b_got, amax_b_ref);
        all_ok = all_ok && y_ok && amax_a_ok && amax_b_ok;
    }

    // ------------------------------------------------------------------------
    // Case 3: Dual-read v10.7 kernel with single-stream amax (B-only, then A-only)
    // ------------------------------------------------------------------------
    {
        reset_streams();
        launch_wide_residual_write_and_dual_read_i8(
            d_streams_i8_v107, d_streams_sc_v107, d_upd, nullptr,
            d_wl, d_rl, max_forget,
            d_rd_a, d_norm_a, d_y_a,
            d_rd_b, d_norm_b, d_y_b,
            D, eps, T, nullptr, false,
            nullptr, nullptr, 0, nullptr,
            nullptr, d_amax_b, nullptr, nullptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        uint32_t amax_b_got = 0u, amax_b_ref = 0u;
        CUDA_CHECK(cudaMemcpy(&amax_b_got, d_amax_b, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&amax_b_ref, d_amax_b_ref, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::printf("  [3] wide_residual_write_and_dual_read_rmsnorm_i8_v107 (B-only amax):\n");
        all_ok = all_ok && check_amax_close("amax_b", amax_b_got, amax_b_ref);

        reset_streams();
        launch_wide_residual_write_and_dual_read_i8(
            d_streams_i8_v107, d_streams_sc_v107, d_upd, nullptr,
            d_wl, d_rl, max_forget,
            d_rd_a, d_norm_a, d_y_a,
            d_rd_b, d_norm_b, d_y_b,
            D, eps, T, nullptr, false,
            nullptr, nullptr, 0, nullptr,
            d_amax_a, nullptr, nullptr, nullptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        uint32_t amax_a_got = 0u, amax_a_ref = 0u;
        CUDA_CHECK(cudaMemcpy(&amax_a_got, d_amax_a, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&amax_a_ref, d_amax_a_ref, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::printf("  [4] wide_residual_write_and_dual_read_rmsnorm_i8_v107 (A-only amax):\n");
        all_ok = all_ok && check_amax_close("amax_a", amax_a_got, amax_a_ref);
    }

    cudaFree(d_x0);
    cudaFree(d_upd);
    cudaFree(d_norm_a);
    cudaFree(d_norm_b);
    cudaFree(d_wl);
    cudaFree(d_rl);
    cudaFree(d_rd_a);
    cudaFree(d_rd_b);
    cudaFree(d_y_a);
    cudaFree(d_y_b);
    cudaFree(d_y_a_ref);
    cudaFree(d_y_b_ref);
    cudaFree(d_streams_i8_init);
    cudaFree(d_streams_i8_v107);
    cudaFree(d_streams_i8_ref);
    cudaFree(d_streams_sc_init);
    cudaFree(d_streams_sc_v107);
    cudaFree(d_streams_sc_ref);
    cudaFree(d_amax_a);
    cudaFree(d_amax_b);
    cudaFree(d_amax_a_ref);
    cudaFree(d_amax_b_ref);

    std::printf("\nResult: %s\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
