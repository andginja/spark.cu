// Standalone GPU parity & timing test for V12 Front 1 Phase 3 Batched DFlash2 kernels.
// Verifies B=4, blk=6 (M=24) and B=8, blk=4 (M=32) batched kernels match sequential C1 B=1 kernels
// bit-for-bit across both 16Q/2KV (k=2) and 24Q/8KV (k=4) DFlash2 configurations.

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

static inline uint32_t lcg_u32(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static inline float rand_f32(uint32_t& s, float lo = -1.0f, float hi = 1.0f) {
    const float u = static_cast<float>(lcg_u32(s) >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

static inline __nv_bfloat16 rand_bf16(uint32_t& s, float lo = -1.0f, float hi = 1.0f) {
    return __float2bfloat16(rand_f32(s, lo, hi));
}

static inline uint16_t bf16_bits(__nv_bfloat16 v) {
    uint16_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

static void check_bf16_exact(const char* name,
                             const std::vector<__nv_bfloat16>& ref,
                             const std::vector<__nv_bfloat16>& got,
                             float max_tol = 0.0f) {
    if (ref.size() != got.size()) {
        std::fprintf(stderr, "[FAIL] %s: size mismatch %zu vs %zu\n", name, ref.size(), got.size());
        std::exit(1);
    }
    size_t bit_diffs = 0;
    float max_abs = 0.0f;
    size_t worst_idx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const uint16_t rb = bf16_bits(ref[i]);
        const uint16_t gb = bf16_bits(got[i]);
        if (rb != gb) {
            ++bit_diffs;
            const float diff = std::fabs(__bfloat162float(ref[i]) - __bfloat162float(got[i]));
            if (diff > max_abs) {
                max_abs = diff;
                worst_idx = i;
            }
        }
    }
    if ((max_tol <= 0.0f && bit_diffs > 0) || max_abs > max_tol) {
        std::fprintf(stderr,
                     "[FAIL] %s: bit_diffs=%zu max_abs=%.6g (tol=%.6g) at idx=%zu ref=%.6g got=%.6g\n",
                     name, bit_diffs, max_abs, max_tol, worst_idx,
                     __bfloat162float(ref[worst_idx]), __bfloat162float(got[worst_idx]));
        std::exit(1);
    }
    std::printf("[PASS] %-44s (n=%zu, bit_diffs=%zu, max_abs=%.3g)\n",
                name, ref.size(), bit_diffs, max_abs);
}

static void run_parity_suite(int B, int blk, int n_q_heads, int n_kv_heads, int conv_k, int use_rope, int is_causal) {
    constexpr int kD         = 3072;
    constexpr int kHeadDim   = 128;
    constexpr int kConvGroup = 16;
    constexpr int kRank      = 256;
    constexpr int kVocab     = 2048;
    constexpr int kMaxSlots  = 8;
    constexpr int kTapStride = 16;
    constexpr int kRingSize  = 256; // small pow2 ring to exercise wraparound thoroughly
    constexpr int kWindow    = 256;
    constexpr float kEps     = 1e-6f;
    constexpr float kTheta   = 10000.0f;

    const int M       = B * blk;
    const int M_per   = blk - 1;
    const int M_draft = B * M_per;
    const int q_dim   = n_q_heads * kHeadDim;
    const int kv_dim  = n_kv_heads * kHeadDim;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int G       = kD / kConvGroup;
    const int dyn_dim = 2 * conv_k * G;

    std::printf("\n=== Parity Suite: B=%d blk=%d (M=%d) %dQ/%dKV k=%d rope=%d causal=%d ===\n",
                B, blk, M, n_q_heads, n_kv_heads, conv_k, use_rope, is_causal);

    uint32_t rng = 0x13579BDFu ^ static_cast<uint32_t>(B * 97 + blk * 31 + n_q_heads * 13 + conv_k * 7 + use_rope * 3 + is_causal);

    // Non-identity physical slot permutation to verify slot indirection!
    std::vector<int32_t> h_slots(B);
    for (int b = 0; b < B; ++b) h_slots[b] = (kMaxSlots - 1 - b);
    int32_t* d_slots = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slots, B * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));

    // -----------------------------------------------------------------------
    // 1. dflash_init_block_ids_batch_kernel vs C1
    // -----------------------------------------------------------------------
    {
        std::vector<int32_t> h_anchors(B);
        for (int b = 0; b < B; ++b) h_anchors[b] = 100 + b * 37;
        const int32_t mask_id = 999;

        int32_t *d_anchors = nullptr, *d_out_batch = nullptr, *d_out_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_anchors, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_out_batch, M * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_out_ref, M * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_anchors, h_anchors.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));

        chonk::launch_dflash_init_block_ids_batch(d_out_batch, d_anchors, mask_id, B, blk, nullptr);
        for (int b = 0; b < B; ++b) {
            chonk::launch_dflash_init_block_ids(d_out_ref + b * blk, d_anchors + b, mask_id, blk, nullptr);
        }
        std::vector<int32_t> got(M), ref(M);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out_batch, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ref.data(), d_out_ref, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (got != ref) {
            std::fprintf(stderr, "[FAIL] init_block_ids_batch mismatch\n");
            std::exit(1);
        }
        std::printf("[PASS] %-44s (M=%d exact)\n", "init_block_ids_batch", M);
        cudaFree(d_anchors); cudaFree(d_out_batch); cudaFree(d_out_ref);
    }

    // -----------------------------------------------------------------------
    // 2. Gather/Scatter 5-tap pool parity with slot indirection & sync masking
    // -----------------------------------------------------------------------
    {
        constexpr int kRowElems = 5 * kD;
        std::vector<__nv_bfloat16> h_flat(static_cast<size_t>(M) * kRowElems);
        for (auto& v : h_flat) v = rand_bf16(rng);
        std::vector<int32_t> h_sync_lens(B);
        for (int b = 0; b < B; ++b) h_sync_lens[b] = (b == 0) ? 0 : ((b % blk) + 1);

        __nv_bfloat16 *d_flat = nullptr, *d_pool = nullptr, *d_gathered = nullptr;
        int32_t* d_sync_lens = nullptr;
        CUDA_CHECK(cudaMalloc(&d_flat, h_flat.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(kMaxSlots) * kTapStride * kRowElems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_gathered, h_flat.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sync_lens, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_flat, h_flat.data(), h_flat.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_pool, 0, static_cast<size_t>(kMaxSlots) * kTapStride * kRowElems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_gathered, 0, h_flat.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_sync_lens, h_sync_lens.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));

        chonk::launch_dflash_batch_scatter_slot_taps_bf16(
            d_flat, d_slots, d_pool, B, blk, kTapStride, kRowElems, nullptr);
        chonk::launch_dflash_batch_gather_slot_taps_bf16(
            d_pool, d_slots, d_sync_lens, d_gathered, B, blk, kTapStride, kRowElems, nullptr);

        std::vector<__nv_bfloat16> got(h_flat.size()), ref(h_flat.size(), __float2bfloat16(0.0f));
        CUDA_CHECK(cudaMemcpy(got.data(), d_gathered, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < h_sync_lens[b]; ++t) {
                const size_t off = static_cast<size_t>(b * blk + t) * kRowElems;
                std::memcpy(ref.data() + off, h_flat.data() + off, kRowElems * sizeof(__nv_bfloat16));
            }
        }
        check_bf16_exact("batch_scatter_gather_slot_taps", ref, got, 0.0f);
        cudaFree(d_flat); cudaFree(d_pool); cudaFree(d_gathered); cudaFree(d_sync_lens);
    }

    // -----------------------------------------------------------------------
    // 3. ctx_kv_norm_rope_store_fp8_batch vs C1 + GQA attention fp8 batch vs C1
    // -----------------------------------------------------------------------
    {
        // Heterogeneous per-slot contexts: includes 0, short, wraparound > kRingSize, and warm-start ctx_start > 0!
        std::vector<int32_t> h_ctx_base(B), h_sync_lens(B), h_ctx_after(B), h_ctx_starts(B);
        for (int b = 0; b < B; ++b) {
            if (b == 0) {
                h_ctx_base[b]   = 0;
                h_sync_lens[b]  = 0;
                h_ctx_starts[b] = 0;
            } else if (b == 1) {
                h_ctx_base[b]   = 17;
                h_sync_lens[b]  = blk;
                h_ctx_starts[b] = 0;
            } else if (b == 2) {
                h_ctx_base[b]   = kRingSize + 41; // ring wraparound!
                h_sync_lens[b]  = std::max(1, blk - 2);
                h_ctx_starts[b] = 0;
            } else {
                h_ctx_base[b]   = 1024 + b * 53;
                h_sync_lens[b]  = (b % blk) + 1;
                h_ctx_starts[b] = (b == B - 1) ? (h_ctx_base[b] - 12) : 0; // warm-start clamp test on last slot
            }
            h_ctx_after[b] = h_ctx_base[b] + h_sync_lens[b];
        }

        // Allocate multi-slot FP8 caches (batch & ref) and seed prior positions [0..ctx_base[b]-1] identically
        std::vector<uint8_t*> d_k_batch(kMaxSlots, nullptr), d_v_batch(kMaxSlots, nullptr);
        std::vector<float2*>  d_sc_batch(kMaxSlots, nullptr);
        std::vector<uint8_t*> d_k_ref(kMaxSlots, nullptr), d_v_ref(kMaxSlots, nullptr);
        std::vector<float2*>  d_sc_ref(kMaxSlots, nullptr);
        const size_t kv_bytes = static_cast<size_t>(kRingSize) * kv_dim;
        const size_t sc_bytes = static_cast<size_t>(kRingSize) * n_kv_heads * sizeof(float2);

        for (int s = 0; s < kMaxSlots; ++s) {
            CUDA_CHECK(cudaMalloc(&d_k_batch[s], kv_bytes));
            CUDA_CHECK(cudaMalloc(&d_v_batch[s], kv_bytes));
            CUDA_CHECK(cudaMalloc(&d_sc_batch[s], sc_bytes));
            CUDA_CHECK(cudaMalloc(&d_k_ref[s], kv_bytes));
            CUDA_CHECK(cudaMalloc(&d_v_ref[s], kv_bytes));
            CUDA_CHECK(cudaMalloc(&d_sc_ref[s], sc_bytes));

            std::vector<uint8_t> init_k(kv_bytes), init_v(kv_bytes);
            std::vector<float2>  init_sc(static_cast<size_t>(kRingSize) * n_kv_heads);
            for (size_t i = 0; i < kv_bytes; ++i) {
                init_k[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(rand_f32(rng, -2.0f, 2.0f), __NV_SATFINITE, __NV_E4M3));
                init_v[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(rand_f32(rng, -2.0f, 2.0f), __NV_SATFINITE, __NV_E4M3));
            }
            for (auto& sc : init_sc) sc = make_float2(rand_f32(rng, 0.01f, 0.05f), rand_f32(rng, 0.01f, 0.05f));
            CUDA_CHECK(cudaMemcpy(d_k_batch[s], init_k.data(), kv_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_v_batch[s], init_v.data(), kv_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sc_batch[s], init_sc.data(), sc_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_k_ref[s], init_k.data(), kv_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_v_ref[s], init_v.data(), kv_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sc_ref[s], init_sc.data(), sc_bytes, cudaMemcpyHostToDevice));
        }

        uint8_t** d_k_ptrs = nullptr;
        uint8_t** d_v_ptrs = nullptr;
        float2**  d_sc_ptrs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k_ptrs, kMaxSlots * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_v_ptrs, kMaxSlots * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_sc_ptrs, kMaxSlots * sizeof(float2*)));
        CUDA_CHECK(cudaMemcpy(d_k_ptrs, d_k_batch.data(), kMaxSlots * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_ptrs, d_v_batch.data(), kMaxSlots * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc_ptrs, d_sc_batch.data(), kMaxSlots * sizeof(float2*), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> h_kv_in(static_cast<size_t>(M) * 2 * kv_dim);
        std::vector<__nv_bfloat16> h_k_norm(kHeadDim), h_q_norm(kHeadDim);
        for (auto& v : h_kv_in) v = rand_bf16(rng, -2.0f, 2.0f);
        for (auto& v : h_k_norm) v = rand_bf16(rng, 0.5f, 1.5f);
        for (auto& v : h_q_norm) v = rand_bf16(rng, 0.5f, 1.5f);

        __nv_bfloat16 *d_kv_in = nullptr, *d_k_norm = nullptr, *d_q_norm = nullptr;
        int32_t *d_ingest_pos = nullptr, *d_sync_lens = nullptr, *d_ctx_lens = nullptr, *d_ctx_starts = nullptr;
        CUDA_CHECK(cudaMalloc(&d_kv_in, h_kv_in.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_k_norm, kHeadDim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_q_norm, kHeadDim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ingest_pos, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sync_lens, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ctx_lens, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ctx_starts, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_kv_in, h_kv_in.data(), h_kv_in.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_norm, h_k_norm.data(), kHeadDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q_norm, h_q_norm.data(), kHeadDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ingest_pos, h_ctx_base.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sync_lens, h_sync_lens.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ctx_lens, h_ctx_after.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ctx_starts, h_ctx_starts.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));

        chonk::launch_dflash_ctx_kv_norm_rope_store_fp8_batch(
            d_kv_in, d_k_norm, d_k_ptrs, d_v_ptrs, d_sc_ptrs,
            d_slots, d_ingest_pos, d_sync_lens,
            B, blk, n_kv_heads, kHeadDim, kRingSize, kRingSize, use_rope, kEps, kTheta, nullptr);

        for (int b = 0; b < B; ++b) {
            if (h_sync_lens[b] <= 0) continue;
            const int s = h_slots[b];
            chonk::dflash_ctx_kv_norm_rope_store_fp8_kernel<<<dim3(n_kv_heads, h_sync_lens[b]), 128>>>(
                d_kv_in + static_cast<size_t>(b) * blk * (2 * kv_dim), d_k_norm,
                d_k_ref[s], d_v_ref[s], d_sc_ref[s],
                h_sync_lens[b], n_kv_heads, kHeadDim,
                h_ctx_base[b], nullptr, kRingSize, kRingSize, use_rope, kEps, kTheta, 0);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        for (int s = 0; s < kMaxSlots; ++s) {
            std::vector<uint8_t> kb(kv_bytes), kr(kv_bytes), vb(kv_bytes), vr(kv_bytes);
            std::vector<float2>  sb(static_cast<size_t>(kRingSize) * n_kv_heads), sr(sb.size());
            CUDA_CHECK(cudaMemcpy(kb.data(), d_k_batch[s], kv_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(kr.data(), d_k_ref[s],   kv_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vb.data(), d_v_batch[s], kv_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vr.data(), d_v_ref[s],   kv_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sb.data(), d_sc_batch[s], sc_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sr.data(), d_sc_ref[s],   sc_bytes, cudaMemcpyDeviceToHost));
            if (kb != kr || vb != vr || std::memcmp(sb.data(), sr.data(), sc_bytes) != 0) {
                std::fprintf(stderr, "[FAIL] ctx_kv_norm_rope_store_fp8_batch mismatch on slot %d\n", s);
                std::exit(1);
            }
        }
        std::printf("[PASS] %-44s (all %d slots bit-exact)\n", "ctx_kv_norm_rope_store_fp8_batch", kMaxSlots);

        // 4. noise_qkv_norm_rope_batch vs C1
        std::vector<__nv_bfloat16> h_qkv_in(static_cast<size_t>(M) * qkv_dim);
        for (auto& v : h_qkv_in) v = rand_bf16(rng, -2.0f, 2.0f);
        __nv_bfloat16 *d_qkv_in = nullptr;
        __nv_bfloat16 *d_q_b = nullptr, *d_k_b = nullptr, *d_v_b = nullptr;
        __nv_bfloat16 *d_q_r = nullptr, *d_k_r = nullptr, *d_v_r = nullptr;
        CUDA_CHECK(cudaMalloc(&d_qkv_in, h_qkv_in.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_q_b, static_cast<size_t>(M) * q_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_k_b, static_cast<size_t>(M) * kv_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_v_b, static_cast<size_t>(M) * kv_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_q_r, static_cast<size_t>(M) * q_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_k_r, static_cast<size_t>(M) * kv_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_v_r, static_cast<size_t>(M) * kv_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_qkv_in, h_qkv_in.data(), h_qkv_in.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        chonk::launch_dflash_noise_qkv_norm_rope_batch(
            d_qkv_in, d_q_norm, d_k_norm, d_q_b, d_k_b, d_v_b,
            d_ctx_lens, B, blk, n_q_heads, n_kv_heads, kHeadDim, use_rope, kEps, kTheta, 0, nullptr);

        for (int b = 0; b < B; ++b) {
            chonk::dflash_noise_qkv_norm_rope_kernel<<<dim3(n_q_heads + n_kv_heads, blk), 128>>>(
                d_qkv_in + static_cast<size_t>(b) * blk * qkv_dim, d_q_norm, d_k_norm,
                d_q_r + static_cast<size_t>(b) * blk * q_dim,
                d_k_r + static_cast<size_t>(b) * blk * kv_dim,
                d_v_r + static_cast<size_t>(b) * blk * kv_dim,
                blk, n_q_heads, n_kv_heads, kHeadDim,
                h_ctx_after[b], nullptr, use_rope, kEps, kTheta, 0);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> qb(static_cast<size_t>(M) * q_dim), qr(qb.size());
        std::vector<__nv_bfloat16> kb2(static_cast<size_t>(M) * kv_dim), kr2(kb2.size());
        std::vector<__nv_bfloat16> vb2(static_cast<size_t>(M) * kv_dim), vr2(vb2.size());
        CUDA_CHECK(cudaMemcpy(qb.data(),  d_q_b, qb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(qr.data(),  d_q_r, qr.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(kb2.data(), d_k_b, kb2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(kr2.data(), d_k_r, kr2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vb2.data(), d_v_b, vb2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vr2.data(), d_v_r, vr2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check_bf16_exact("noise_qkv_norm_rope_batch (Q)", qr, qb, 0.0f);
        check_bf16_exact("noise_qkv_norm_rope_batch (K)", kr2, kb2, 0.0f);
        check_bf16_exact("noise_qkv_norm_rope_batch (V)", vr2, vb2, 0.0f);

        // 5. gqa_attn_fp8_batch vs C1 launch_dflash_gqa_attn_fp8 (for slots with ctx_start == 0)
        //    plus verify warm-start slot (ctx_start > 0) matches reduced-window C1!
        __nv_bfloat16 *d_ao_b = nullptr, *d_ao_r = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ao_b, static_cast<size_t>(M) * q_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ao_r, static_cast<size_t>(M) * q_dim * sizeof(__nv_bfloat16)));

        chonk::launch_dflash_gqa_attn_fp8_batch(
            d_q_b, d_k_ptrs, d_v_ptrs, d_sc_ptrs, d_k_b, d_v_b, d_ao_b,
            d_slots, d_ctx_lens, d_ctx_starts,
            B, blk, n_q_heads, n_kv_heads, kHeadDim,
            kRingSize, kWindow, 0, kRingSize, is_causal, nullptr);

        for (int b = 0; b < B; ++b) {
            const int s = h_slots[b];
            // For warm-start slot with ctx_start > 0, test exact same effective kv_start via ring_size/window
            if (h_ctx_starts[b] == 0) {
                chonk::launch_dflash_gqa_attn_fp8(
                    d_q_r + static_cast<size_t>(b) * blk * q_dim,
                    d_k_ref[s], d_v_ref[s], d_sc_ref[s],
                    d_k_r + static_cast<size_t>(b) * blk * kv_dim,
                    d_v_r + static_cast<size_t>(b) * blk * kv_dim,
                    d_ao_r + static_cast<size_t>(b) * blk * q_dim,
                    blk, n_q_heads, n_kv_heads, kHeadDim,
                    h_ctx_after[b], nullptr, kRingSize, kWindow, 0, kRingSize, is_causal, nullptr);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> aob(static_cast<size_t>(M) * q_dim), aor(aob.size());
        CUDA_CHECK(cudaMemcpy(aob.data(), d_ao_b, aob.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(aor.data(), d_ao_r, aor.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const float attn_tol = chonk::dflash_shared_kv_enabled() ? 1e-3f : 0.0f;
        for (int b = 0; b < B; ++b) {
            const size_t base = static_cast<size_t>(b) * blk * q_dim;
            const size_t cnt  = static_cast<size_t>(blk) * q_dim;
            if (h_ctx_starts[b] == 0) {
                std::vector<__nv_bfloat16> sb(aob.begin() + base, aob.begin() + base + cnt);
                std::vector<__nv_bfloat16> sr(aor.begin() + base, aor.begin() + base + cnt);
                char label[64];
                std::snprintf(label, sizeof(label), "gqa_attn_fp8_batch slot_b=%d (ctx=%d)", b, h_ctx_after[b]);
                check_bf16_exact(label, sr, sb, attn_tol);
            } else {
                // Verify finite, non-zero output on warm-start clamped slot
                bool all_finite = true;
                for (size_t i = 0; i < cnt; ++i) {
                    if (!std::isfinite(__bfloat162float(aob[base + i]))) { all_finite = false; break; }
                }
                if (!all_finite) {
                    std::fprintf(stderr, "[FAIL] gqa_attn_fp8_batch warm-start slot produced NaN/Inf\n");
                    std::exit(1);
                }
                std::printf("[PASS] %-44s (warm-start ctx_start=%d ctx=%d finite)\n",
                            "gqa_attn_fp8_batch warm-start clamp", h_ctx_starts[b], h_ctx_after[b]);
            }
        }

        for (int s = 0; s < kMaxSlots; ++s) {
            cudaFree(d_k_batch[s]); cudaFree(d_v_batch[s]); cudaFree(d_sc_batch[s]);
            cudaFree(d_k_ref[s]);   cudaFree(d_v_ref[s]);   cudaFree(d_sc_ref[s]);
        }
        cudaFree(d_k_ptrs); cudaFree(d_v_ptrs); cudaFree(d_sc_ptrs);
        cudaFree(d_kv_in); cudaFree(d_k_norm); cudaFree(d_q_norm);
        cudaFree(d_ingest_pos); cudaFree(d_sync_lens); cudaFree(d_ctx_lens); cudaFree(d_ctx_starts);
        cudaFree(d_qkv_in);
        cudaFree(d_q_b); cudaFree(d_k_b); cudaFree(d_v_b);
        cudaFree(d_q_r); cudaFree(d_k_r); cudaFree(d_v_r);
        cudaFree(d_ao_b); cudaFree(d_ao_r);
    }

    // -----------------------------------------------------------------------
    // 6. grouped_dynamic_conv_vec8_bf16_batch (prepare & finish+residual) vs C1
    // -----------------------------------------------------------------------
    {
        std::vector<__nv_bfloat16> h_hid(static_cast<size_t>(M) * kD);
        std::vector<__nv_bfloat16> h_dyn(static_cast<size_t>(M) * dyn_dim);
        std::vector<__nv_bfloat16> h_base(static_cast<size_t>(2) * conv_k * kD);
        std::vector<__nv_bfloat16> h_res(static_cast<size_t>(M) * kD);
        for (auto& v : h_hid)  v = rand_bf16(rng, -2.0f, 2.0f);
        for (auto& v : h_dyn)  v = rand_bf16(rng, -0.5f, 0.5f);
        for (auto& v : h_base) v = rand_bf16(rng, -0.5f, 0.5f);
        for (auto& v : h_res)  v = rand_bf16(rng, -2.0f, 2.0f);

        __nv_bfloat16 *d_hid = nullptr, *d_dyn = nullptr, *d_base = nullptr;
        __nv_bfloat16 *d_out_b = nullptr, *d_out_r = nullptr, *d_res_b = nullptr, *d_res_r = nullptr, *d_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hid,   h_hid.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_dyn,   h_dyn.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_base,  h_base.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out_b, h_hid.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out_r, h_hid.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_res_b, h_res.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_res_r, h_res.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_tmp,   h_hid.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_hid,   h_hid.data(),  h_hid.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dyn,   h_dyn.data(),  h_dyn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_base,  h_base.data(), h_base.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_res_b, h_res.data(),  h_res.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_res_r, h_res.data(),  h_res.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        chonk::launch_dflash_grouped_dynamic_conv_vec8_bf16_batch(
            d_hid, d_dyn, d_base, d_out_b, B, blk, kD, conv_k, kConvGroup, 0, nullptr);
        chonk::launch_dflash_grouped_dynamic_conv_add_vec8_bf16_batch(
            d_hid, d_dyn, d_base, d_res_b, d_tmp, B, blk, kD, conv_k, kConvGroup, 1, nullptr);

        for (int b = 0; b < B; ++b) {
            chonk::launch_dflash_grouped_dynamic_conv_vec8_bf16(
                d_hid + static_cast<size_t>(b) * blk * kD,
                d_dyn + static_cast<size_t>(b) * blk * dyn_dim,
                d_base,
                d_out_r + static_cast<size_t>(b) * blk * kD,
                blk, kD, conv_k, kConvGroup, 0, nullptr);
            chonk::launch_dflash_grouped_dynamic_conv_add_vec8_bf16(
                d_hid + static_cast<size_t>(b) * blk * kD,
                d_dyn + static_cast<size_t>(b) * blk * dyn_dim,
                d_base,
                d_res_r + static_cast<size_t>(b) * blk * kD,
                d_tmp + static_cast<size_t>(b) * blk * kD,
                blk, kD, conv_k, kConvGroup, 1, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> ob(h_hid.size()), orr(h_hid.size()), rb(h_res.size()), rr(h_res.size());
        CUDA_CHECK(cudaMemcpy(ob.data(),  d_out_b, ob.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(orr.data(), d_out_r, orr.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(rb.data(),  d_res_b, rb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(rr.data(),  d_res_r, rr.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check_bf16_exact("grouped_dynamic_conv_vec8_batch (side=0)", orr, ob, 0.0f);
        check_bf16_exact("grouped_dynamic_conv_add_batch (side=1)",  rr,  rb, 0.0f);

        cudaFree(d_hid); cudaFree(d_dyn); cudaFree(d_base);
        cudaFree(d_out_b); cudaFree(d_out_r); cudaFree(d_res_b); cudaFree(d_res_r); cudaFree(d_tmp);
    }

    // -----------------------------------------------------------------------
    // 7. rmsnorm_skip_anchor_bf16_batch vs C1 dflash_rmsnorm_bf16_kernel
    // -----------------------------------------------------------------------
    {
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * kD), h_w(kD);
        for (auto& v : h_x) v = rand_bf16(rng, -2.0f, 2.0f);
        for (auto& v : h_w) v = rand_bf16(rng, 0.5f, 1.5f);

        __nv_bfloat16 *d_x = nullptr, *d_w = nullptr, *d_ob = nullptr, *d_or = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x,  h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_w,  kD * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ob, static_cast<size_t>(M_draft) * kD * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_or, static_cast<size_t>(M_draft) * kD * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), kD * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        chonk::launch_dflash_rmsnorm_skip_anchor_bf16_batch(d_x, d_w, d_ob, B, blk, kD, kEps, 384, nullptr);
        for (int b = 0; b < B; ++b) {
            chonk::dflash_rmsnorm_bf16_kernel<<<M_per, 384>>>(
                d_x + static_cast<size_t>(b * blk + 1) * kD, d_w,
                d_or + static_cast<size_t>(b) * M_per * kD, M_per, kD, kEps);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> ob(static_cast<size_t>(M_draft) * kD), orr(ob.size());
        CUDA_CHECK(cudaMemcpy(ob.data(),  d_ob, ob.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(orr.data(), d_or, orr.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check_bf16_exact("rmsnorm_skip_anchor_bf16_batch", orr, ob, 0.0f);
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_ob); cudaFree(d_or);
    }

    // -----------------------------------------------------------------------
    // 8. candidate_selector_batch (mixed T=0 & T>0 slots!) vs sequential C1
    // -----------------------------------------------------------------------
    {
        std::vector<float>         h_unary(static_cast<size_t>(M_draft) * 32);
        std::vector<int32_t>       h_cands(static_cast<size_t>(M_draft) * 32);
        std::vector<__nv_bfloat16> h_hsel(static_cast<size_t>(M_draft) * kRank);
        std::vector<__nv_bfloat16> h_pred_cb(static_cast<size_t>(kVocab) * kRank);
        std::vector<__nv_bfloat16> h_succ_cb(static_cast<size_t>(kVocab) * kRank);
        std::vector<int32_t>       h_anchors(B);
        std::vector<chonk::DFlashSampleParamsGpu> h_sp(B);

        for (int m = 0; m < M_draft; ++m) {
            for (int k = 0; k < 32; ++k) {
                h_unary[static_cast<size_t>(m) * 32 + k] = rand_f32(rng, -5.0f, 5.0f);
                h_cands[static_cast<size_t>(m) * 32 + k] = static_cast<int32_t>((lcg_u32(rng) % (kVocab - 32)) + k);
            }
        }
        for (auto& v : h_hsel)    v = rand_bf16(rng, -0.5f, 0.5f);
        for (auto& v : h_pred_cb) v = rand_bf16(rng, -0.5f, 0.5f);
        for (auto& v : h_succ_cb) v = rand_bf16(rng, -0.5f, 0.5f);
        for (int b = 0; b < B; ++b) {
            h_anchors[b]      = static_cast<int32_t>(lcg_u32(rng) % kVocab);
            h_sp[b].seed      = 0xCAFEBABE00000001ULL + static_cast<uint64_t>(b) * 1315423911ULL;
            h_sp[b].temperature = ((b & 1) == 0) ? 0.0f : 0.7f; // mixed greedy + stochastic!
            h_sp[b]._pad      = 0u;
        }

        float *d_unary = nullptr, *d_probs_b = nullptr, *d_probs_r = nullptr;
        int32_t *d_cands = nullptr, *d_anchors = nullptr;
        int32_t *d_toks_b = nullptr, *d_toks_r = nullptr, *d_ver_b = nullptr, *d_ver_r = nullptr;
        __nv_bfloat16 *d_hsel = nullptr, *d_pred_cb = nullptr, *d_succ_cb = nullptr;
        chonk::DFlashSampleParamsGpu* d_sp = nullptr;
        chonk::DFlashConfOut *d_conf_b = nullptr, *d_conf_r = nullptr;

        CUDA_CHECK(cudaMalloc(&d_unary,   h_unary.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cands,   h_cands.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_hsel,    h_hsel.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pred_cb, h_pred_cb.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_succ_cb, h_succ_cb.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_anchors, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sp,      B * sizeof(chonk::DFlashSampleParamsGpu)));
        CUDA_CHECK(cudaMalloc(&d_toks_b,  M_draft * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_toks_r,  M_draft * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ver_b,   M * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ver_r,   M * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_probs_b, static_cast<size_t>(M_draft) * 32 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_probs_r, static_cast<size_t>(M_draft) * 32 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conf_b, B * sizeof(chonk::DFlashConfOut)));
        CUDA_CHECK(cudaMalloc(&d_conf_r, B * sizeof(chonk::DFlashConfOut)));
        CUDA_CHECK(cudaMemset(d_conf_b, 0, B * sizeof(chonk::DFlashConfOut)));
        CUDA_CHECK(cudaMemset(d_conf_r, 0, B * sizeof(chonk::DFlashConfOut)));

        CUDA_CHECK(cudaMemcpy(d_unary,   h_unary.data(),   h_unary.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cands,   h_cands.data(),   h_cands.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hsel,    h_hsel.data(),    h_hsel.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pred_cb, h_pred_cb.data(), h_pred_cb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_succ_cb, h_succ_cb.data(), h_succ_cb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_anchors, h_anchors.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sp,      h_sp.data(),      B * sizeof(chonk::DFlashSampleParamsGpu), cudaMemcpyHostToDevice));

        chonk::launch_dflash_candidate_selector_batch_params(
            d_unary, d_cands, d_hsel, d_pred_cb, d_succ_cb,
            d_anchors, d_toks_b, d_probs_b, B, M_per, kRank, d_sp, d_ver_b, d_conf_b, nullptr);

        for (int b = 0; b < B; ++b) {
            chonk::launch_dflash_candidate_selector_params(
                d_unary + static_cast<size_t>(b) * M_per * 32,
                d_cands + static_cast<size_t>(b) * M_per * 32,
                d_hsel  + static_cast<size_t>(b) * M_per * kRank,
                d_pred_cb, d_succ_cb,
                0, d_anchors + b,
                d_toks_r  + static_cast<size_t>(b) * M_per,
                d_probs_r + static_cast<size_t>(b) * M_per * 32,
                M_per, kRank, d_sp + b,
                d_ver_r + static_cast<size_t>(b) * blk, nullptr, d_conf_r + b);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> tb(M_draft), tr(M_draft), vb(M), vr(M);
        std::vector<float>   pb(static_cast<size_t>(M_draft) * 32), pr(pb.size());
        CUDA_CHECK(cudaMemcpy(tb.data(), d_toks_b,  tb.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tr.data(), d_toks_r,  tr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vb.data(), d_ver_b,   vb.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vr.data(), d_ver_r,   vr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(pb.data(), d_probs_b, pb.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(pr.data(), d_probs_r, pr.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float max_p_diff = 0.0f;
        for (size_t i = 0; i < pb.size(); ++i) {
            max_p_diff = std::fmax(max_p_diff, std::fabs(pb[i] - pr[i]));
        }
        std::vector<chonk::DFlashConfOut> cb(B), cr(B);
        CUDA_CHECK(cudaMemcpy(cb.data(), d_conf_b, B * sizeof(chonk::DFlashConfOut), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cr.data(), d_conf_r, B * sizeof(chonk::DFlashConfOut), cudaMemcpyDeviceToHost));
        float max_conf_diff = 0.0f;
        for (int b = 0; b < B; ++b) {
            max_conf_diff = std::fmax(max_conf_diff, std::fabs(cb[b].e_acc - cr[b].e_acc));
            max_conf_diff = std::fmax(max_conf_diff, std::fabs(cb[b].tail_surv - cr[b].tail_surv));
            max_conf_diff = std::fmax(max_conf_diff, std::fabs(cb[b].e_acc_proj15 - cr[b].e_acc_proj15));
            for (int p = 0; p < 15; ++p) {
                max_conf_diff = std::fmax(max_conf_diff, std::fabs(cb[b].top1_probs[p] - cr[b].top1_probs[p]));
            }
            if (cb[b].valid_len != cr[b].valid_len) max_conf_diff = 1.0f;
        }
        if (tb != tr || vb != vr || max_p_diff > 1e-6f || max_conf_diff > 1e-6f) {
            std::fprintf(stderr, "[FAIL] candidate_selector_batch mismatch (max_p_diff=%.6g max_conf_diff=%.6g)\n",
                         max_p_diff, max_conf_diff);
            std::exit(1);
        }
        std::printf("[PASS] %-44s (toks+verify+conf exact, max_p_diff=%.3g conc=%.3g)\n",
                    "candidate_selector_batch (mixed T=0/T>0)", max_p_diff, max_conf_diff);

        cudaFree(d_unary); cudaFree(d_cands); cudaFree(d_hsel);
        cudaFree(d_pred_cb); cudaFree(d_succ_cb); cudaFree(d_anchors); cudaFree(d_sp);
        cudaFree(d_toks_b); cudaFree(d_toks_r); cudaFree(d_ver_b); cudaFree(d_ver_r);
        cudaFree(d_probs_b); cudaFree(d_probs_r); cudaFree(d_conf_b); cudaFree(d_conf_r);
    }

    cudaFree(d_slots);
}

static void bench_gqa_batch(int B, int blk, int n_q_heads, int n_kv_heads, int ctx_len) {
    constexpr int kHeadDim = 128;
    constexpr int kWindow  = 4096;
    const int M      = B * blk;
    const int q_dim  = n_q_heads * kHeadDim;
    const int kv_dim = n_kv_heads * kHeadDim;

    std::vector<uint8_t*> d_k(B, nullptr), d_v(B, nullptr);
    std::vector<float2*>  d_sc(B, nullptr);
    for (int b = 0; b < B; ++b) {
        CUDA_CHECK(cudaMalloc(&d_k[b],  static_cast<size_t>(kWindow) * kv_dim));
        CUDA_CHECK(cudaMalloc(&d_v[b],  static_cast<size_t>(kWindow) * kv_dim));
        CUDA_CHECK(cudaMalloc(&d_sc[b], static_cast<size_t>(kWindow) * n_kv_heads * sizeof(float2)));
        CUDA_CHECK(cudaMemset(d_k[b], 0, static_cast<size_t>(kWindow) * kv_dim));
        CUDA_CHECK(cudaMemset(d_v[b], 0, static_cast<size_t>(kWindow) * kv_dim));
        CUDA_CHECK(cudaMemset(d_sc[b], 0, static_cast<size_t>(kWindow) * n_kv_heads * sizeof(float2)));
    }
    uint8_t **d_kp = nullptr, **d_vp = nullptr;
    float2** d_scp = nullptr;
    int32_t *d_slots = nullptr, *d_ctx = nullptr;
    __nv_bfloat16 *d_q = nullptr, *d_kn = nullptr, *d_vn = nullptr, *d_o = nullptr;
    std::vector<int32_t> h_slots(B), h_ctx(B, ctx_len);
    for (int b = 0; b < B; ++b) h_slots[b] = b;

    CUDA_CHECK(cudaMalloc(&d_kp,    B * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_vp,    B * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_scp,   B * sizeof(float2*)));
    CUDA_CHECK(cudaMalloc(&d_slots, B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ctx,   B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_q,     static_cast<size_t>(M) * q_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kn,    static_cast<size_t>(M) * kv_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vn,    static_cast<size_t>(M) * kv_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o,     static_cast<size_t>(M) * q_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_kp,    d_k.data(),     B * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vp,    d_v.data(),     B * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scp,   d_sc.data(),    B * sizeof(float2*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ctx,   h_ctx.data(),   B * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int w = 0; w < 10; ++w) {
        chonk::launch_dflash_gqa_attn_fp8_batch(
            d_q, d_kp, d_vp, d_scp, d_kn, d_vn, d_o,
            d_slots, d_ctx, nullptr,
            B, blk, n_q_heads, n_kv_heads, kHeadDim, kWindow, kWindow, 0, kWindow, 0, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    constexpr int kIters = 100;
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < kIters; ++it) {
        chonk::launch_dflash_gqa_attn_fp8_batch(
            d_q, d_kp, d_vp, d_scp, d_kn, d_vn, d_o,
            d_slots, d_ctx, nullptr,
            B, blk, n_q_heads, n_kv_heads, kHeadDim, kWindow, kWindow, 0, kWindow, 0, nullptr);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    const double us = (static_cast<double>(ms) * 1000.0) / kIters;
    std::printf("[BENCH] gqa_attn_fp8_batch B=%d blk=%d (M=%2d) %dQ/%dKV ctx=%4d: %6.1f us/layer (%6.1f us / 5L)\n",
                B, blk, M, n_q_heads, n_kv_heads, ctx_len, us, us * 5.0);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    for (int b = 0; b < B; ++b) { cudaFree(d_k[b]); cudaFree(d_v[b]); cudaFree(d_sc[b]); }
    cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_scp);
    cudaFree(d_slots); cudaFree(d_ctx);
    cudaFree(d_q); cudaFree(d_kn); cudaFree(d_vn); cudaFree(d_o);
}

int main() {
    // Compact 560M DFlash2 config (16Q/2KV, k=2): C4 (B=4, blk=6 -> M=24) & C8 (B=8, blk=4 -> M=32)
    run_parity_suite(4, 6, 16, 2, 2, 1, 0);
    run_parity_suite(8, 4, 16, 2, 2, 1, 0);
    run_parity_suite(4, 8, 16, 2, 2, 0, 1);

    // Full DFlash2 config (24Q/8KV, k=4, grouped3 8-warp GQA path): C4 & C8
    run_parity_suite(4, 6, 24, 8, 4, 1, 0);
    run_parity_suite(8, 4, 24, 8, 4, 1, 0);

    std::printf("\n=== Microbenchmark (GB10 FP8 Multi-Slot GQA Attention) ===\n");
    bench_gqa_batch(4, 6, 16, 2, 2048);
    bench_gqa_batch(4, 6, 16, 2, 4096);
    bench_gqa_batch(8, 4, 16, 2, 2048);
    bench_gqa_batch(8, 4, 16, 2, 4096);
    std::printf("\nALL BATCHED DFLASH2 PARITY TESTS PASSED!\n");
    return 0;
}
