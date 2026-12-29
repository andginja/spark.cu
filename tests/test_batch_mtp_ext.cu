// Regression: batched-MTP external/suffix draft kernel must be a no-op when
// per-slot override count is 0 (device count), so the default graph can always
// launch it without changing the CUDA-Graph key when suffix drafting toggles.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "kernels_misc.cuh"

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(err__));                                     \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

int main() {
    constexpr int B = 4;
    int32_t h_toks[B * 4] = {
        10, 11, 12, 13,
        20, 21, 22, 23,
        30, 31, 32, 33,
        40, 41, 42, 43,
    };
    int32_t h_n_zero[B] = {0, 0, 0, 0};
    int32_t h_n_mixed[B] = {0, 2, 3, 1};
    int32_t h_verify[B * 4] = {
        100, 101, 102, 103,
        200, 201, 202, 203,
        300, 301, 302, 303,
        400, 401, 402, 403,
    };
    int32_t *d_toks = nullptr, *d_n = nullptr, *d_verify = nullptr;
    CUDA_CHECK(cudaMalloc(&d_toks, sizeof(h_toks)));
    CUDA_CHECK(cudaMalloc(&d_n, sizeof(h_n_zero)));
    CUDA_CHECK(cudaMalloc(&d_verify, sizeof(h_verify)));

    // n=0 everywhere must leave every verify token bit-identical (harmless no-op).
    CUDA_CHECK(cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_n, h_n_zero, sizeof(h_n_zero), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_verify, h_verify, sizeof(h_verify), cudaMemcpyHostToDevice));
    chonk::kernels::batch_mtp_apply_external_draft_kernel<<<1, 64>>>(d_toks, d_n, d_verify, B, 1);
    chonk::kernels::batch_mtp_apply_external_draft_kernel<<<1, 64>>>(d_toks, d_n, d_verify, B, 2);
    chonk::kernels::batch_mtp_apply_external_draft_kernel<<<1, 64>>>(d_toks, d_n, d_verify, B, 3);
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t out[B * 4] = {};
    CUDA_CHECK(cudaMemcpy(out, d_verify, sizeof(out), cudaMemcpyDeviceToHost));
    for (int i = 0; i < B * 4; ++i) {
        if (out[i] != h_verify[i]) {
            std::fprintf(stderr, "[FAIL] n=0 external draft kernel changed token %d: %d != %d\n",
                         i, out[i], h_verify[i]);
            return 1;
        }
    }

    // Mixed override counts: only k <= n[b] slots are replaced.
    CUDA_CHECK(cudaMemcpy(d_n, h_n_mixed, sizeof(h_n_mixed), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_verify, h_verify, sizeof(h_verify), cudaMemcpyHostToDevice));
    chonk::kernels::batch_mtp_apply_external_draft_kernel<<<1, 64>>>(d_toks, d_n, d_verify, B, 1);
    chonk::kernels::batch_mtp_apply_external_draft_kernel<<<1, 64>>>(d_toks, d_n, d_verify, B, 2);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out, d_verify, sizeof(out), cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; ++b) {
        for (int k = 1; k <= 2; ++k) {
            const int32_t want = (k <= h_n_mixed[b]) ? h_toks[b * 4 + k] : h_verify[b * 4 + k];
            if (out[b * 4 + k] != want) {
                std::fprintf(stderr, "[FAIL] mixed override b=%d k=%d got=%d want=%d\n",
                             b, k, out[b * 4 + k], want);
                return 1;
            }
        }
    }

    cudaFree(d_toks); cudaFree(d_n); cudaFree(d_verify);
    std::puts("BATCH MTP EXTERNAL DRAFT NP-0 REGRESSION PASSED!");
    return 0;
}
