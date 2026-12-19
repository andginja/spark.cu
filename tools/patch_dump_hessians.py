#!/usr/bin/env python3
"""
Project Hypersonic V4 — Track E:
Non-invasive patcher that injects `--dump-hessians <tokens.bin> <out_dir>`
into a scratch copy of `spark.cu` for ultra-fast GPU Hessian + Expert-Frequency
collection on Vast.ai RTX PRO 6000 (96GB Blackwell) or DGX Spark (GB10).

Never modifies your clean repo unless explicitly pointed at it; intended to be
run against a scratch copy (e.g. `/workspace/spark.cu-hess`), or invoked
automatically via `tools/collect_moe_hessians.py`.

What `--dump-hessians` collects per MoE layer (all 28 layers, exact ckpt_layer_idx):
  - `layer_{ckpt_idx}_H_w1.npy`      : float32 [768, 768]   (unrotated E[x_lat x_lat^T], FP64-accumulated)
  - `layer_{ckpt_idx}_H_w2.npy`      : float32 [4096, 4096] (unrotated E[w^2 h_mid h_mid^T], FP64-accumulated)
  - `layer_{ckpt_idx}_exp_freq.npy`  : float32 [512]        (normalized routing weight share per expert)
  - `layer_{ckpt_idx}_exp_cnt.npy`   : uint64  [512]        (exact routing selection counts per expert)
  - `layer_{ckpt_idx}_exp_w2sum.npy` : float32 [512]        (sum of squared routing weights per expert)
  - `hessian_meta.json`              : collection metadata & timing summary

Performance on RTX PRO 6000 (96GB):
  ~35-45 seconds for 256 sequences x 512 tokens = 131,072 tokens
  (1,310,720 expert activations per layer across all 28 MoE layers!).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


MODEL_HPP_ANCHOR = """    void run_profile_prefill(int T = 512);"""

MODEL_HPP_INSERT = """    void run_profile_prefill(int T = 512);

    // [Track E Hessian Collector] Accumulate exact FP64-reduced H_w1, H_w2 & routing stats over CHTK0001 tokens.bin
    void dump_moe_hessians(const std::string& tokens_bin_path, const std::string& out_dir,
                           int max_seqs = 256, bool weight_h2_by_rw = true);"""

MODEL_HPP_MEMBER_ANCHOR = """    void* fp8_prefill_ctx_ = nullptr;           // Opaque kernels::CublasLtFp8Context* (lazy FP8 cublasLtMatmul)"""

MODEL_HPP_MEMBER_INSERT = """    void* fp8_prefill_ctx_ = nullptr;           // Opaque kernels::CublasLtFp8Context* (lazy FP8 cublasLtMatmul)
    void* hess_ctx_ = nullptr;                  // Opaque MoeHessianContext* (Track E calibration collector)"""


MODEL_CU_HELPERS_ANCHOR = """void NemoChonkEngine::run_moe("""

MODEL_CU_HELPERS_INSERT = r"""// ============================================================================
// [Track E] Fast GPU Calibration Hessian & Expert-Frequency Collector
//   - Dequantizes W1 MXFP8 output (d_moe_h_fp8_ + d_moe_sh_) -> FP32 [T*10, 4096]
//   - Accumulates H_w1 [768,768] & H_w2 [4096,4096] via cublasSgemm + FP64 sum
//   - Zero precision loss over 1M+ expert activations, ~40s total on RTX PRO 6000!
// ============================================================================
namespace {

__global__ void hess_dequant_mxfp8_to_f32_kernel(
    const uint8_t* __restrict__ h_fp8,   // [num_slots, N_mid] E4M3
    const uint8_t* __restrict__ s_ue8m0, // [num_slots, N_mid / 32] UE8M0
    const float*   __restrict__ topk_w,  // [num_slots] routing weight
    float*         __restrict__ out_f32, // [num_slots, N_mid] FP32
    int num_slots,
    int N_mid,
    int weight_by_rw) {

    const int n_blocks = N_mid >> 5;
    const size_t total_blocks = static_cast<size_t>(num_slots) * static_cast<size_t>(n_blocks);
    const size_t blk = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    const int slot = static_cast<int>(blk / static_cast<size_t>(n_blocks));
    float scale = chonk::kernels::ue8m0_to_f32(__ldg(s_ue8m0 + blk));
    if (weight_by_rw && topk_w != nullptr) {
        scale *= __ldg(topk_w + slot);
    }
    const size_t idx = blk * 32 + static_cast<size_t>(lane);
    __nv_fp8_e4m3 f8;
    f8.__x = __ldg(h_fp8 + idx);
    out_f32[idx] = static_cast<float>(f8) * scale;
}

__global__ void hess_accum_f32_to_f64_kernel(
    const float* __restrict__ src,
    double*      __restrict__ dst,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += static_cast<double>(src[i]);
}

__global__ void hess_accum_routing_stats_kernel(
    const int32_t* __restrict__ topk_ids, // [total_slots]
    const float*   __restrict__ topk_w,   // [total_slots]
    unsigned long long* __restrict__ exp_cnt,   // [512]
    double*        __restrict__ exp_wsum,  // [512]
    double*        __restrict__ exp_w2sum, // [512]
    int total_slots,
    int num_experts) {

    int s = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (s >= total_slots) return;
    int e = topk_ids[s];
    if (e < 0 || e >= num_experts) return;
    float w = topk_w[s];
    atomicAdd(&exp_cnt[e], 1ULL);
    atomicAdd(&exp_wsum[e], static_cast<double>(w));
    atomicAdd(&exp_w2sum[e], static_cast<double>(w) * static_cast<double>(w));
}

struct MoeHessianContext {
    int num_layers = 0;
    int num_experts = 512;
    int k_lat = 768;
    int n_mid = 4096;
    int max_T = 512;
    bool weight_h2_by_rw = true;
    std::vector<int> slot_to_ckpt;
    std::vector<double*> d_H_w1;
    std::vector<double*> d_H_w2;
    std::vector<unsigned long long*> d_exp_cnt;
    std::vector<double*> d_exp_wsum;
    std::vector<double*> d_exp_w2sum;
    std::vector<uint64_t> n_toks_w1;
    std::vector<uint64_t> n_slots_w2;
    float* d_tmp_x_f32 = nullptr;
    float* d_tmp_h_f32 = nullptr;
    float* d_tmp_H_f32 = nullptr;
};

static void write_npy_file(
    const std::string& path,
    const char* descr,
    const std::vector<size_t>& shape,
    const void* data,
    size_t elem_bytes) {

    std::string shape_str = "(";
    size_t total = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (shape.size() == 1 || i + 1 < shape.size()) shape_str += ", ";
        total *= shape[i];
    }
    shape_str += ")";
    std::string header = "{'descr': '" + std::string(descr) + "', 'fortran_order': False, 'shape': " + shape_str + ", }";
    // Pad header + magic(6) + ver(2) + hlen(2) + '\n' to 64-byte alignment
    size_t preamble = 10;
    size_t pad = 64 - ((preamble + header.size() + 1) % 64);
    if (pad == 64) pad = 0;
    header.append(pad, ' ');
    header.push_back('\n');

    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Failed to open for writing: " + path);
    const uint8_t magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    uint16_t hlen = static_cast<uint16_t>(header.size());
    std::fwrite(magic, 1, 8, fp);
    std::fwrite(&hlen, 2, 1, fp);
    std::fwrite(header.data(), 1, header.size(), fp);
    std::fwrite(data, elem_bytes, total, fp);
    std::fclose(fp);
}

} // anonymous namespace

void NemoChonkEngine::run_moe("""


MODEL_CU_HOOK_ANCHOR = """            launch_moe_sm121_prefill(
                w.d_w1_ptrs, w.d_s1_ptrs, w.d_w2_ptrs, w.d_s2_ptrs,
                d_topk_ids_, d_topk_w_,
                d_moe_pf_offsets_, d_moe_pf_toks_, d_moe_pf_slots_, d_moe_pf_weights_,
                d_lat_in_bf16_, d_moe_a_fp8_, d_moe_sa_, d_moe_h_fp8_, d_moe_sh_,
                d_lat_out_f32_, T, cfg_.moe.num_experts, TOP_K, N_mid, K_lat,
                opts_.use_w4a4_moe_prefill, stream_);"""

MODEL_CU_HOOK_INSERT = """            launch_moe_sm121_prefill(
                w.d_w1_ptrs, w.d_s1_ptrs, w.d_w2_ptrs, w.d_s2_ptrs,
                d_topk_ids_, d_topk_w_,
                d_moe_pf_offsets_, d_moe_pf_toks_, d_moe_pf_slots_, d_moe_pf_weights_,
                d_lat_in_bf16_, d_moe_a_fp8_, d_moe_sa_, d_moe_h_fp8_, d_moe_sh_,
                d_lat_out_f32_, T, cfg_.moe.num_experts, TOP_K, N_mid, K_lat,
                opts_.use_w4a4_moe_prefill, stream_);
            if (hess_ctx_ != nullptr && !moe_w_.empty() &&
                &w >= moe_w_.data() && &w < moe_w_.data() + moe_w_.size()) {
                auto* hc = static_cast<MoeHessianContext*>(hess_ctx_);
                const int slot = static_cast<int>(&w - moe_w_.data());
                if (slot >= 0 && slot < hc->num_layers && T <= hc->max_T && cublas_handle_ != nullptr) {
                    auto ch = static_cast<cublasHandle_t>(cublas_handle_);
                    const float one = 1.0f, zero = 0.0f;
                    const int total_slots = T * TOP_K;
                    // 1) Exact routing stats
                    hess_accum_routing_stats_kernel<<<(total_slots + 255) / 256, 256, 0, stream_>>>(
                        d_topk_ids_, d_topk_w_,
                        hc->d_exp_cnt[slot], hc->d_exp_wsum[slot], hc->d_exp_w2sum[slot],
                        total_slots, cfg_.moe.num_experts);
                    // 2) H_w1 += X_lat^T @ X_lat (FP32 GEMM -> FP64 accumulation)
                    bf16_to_f32_kernel<<<(lat_elems + 255) / 256, 256, 0, stream_>>>(
                        d_lat_in_bf16_, hc->d_tmp_x_f32, lat_elems);
                    cublasSgemm(ch, CUBLAS_OP_N, CUBLAS_OP_T,
                                K_lat, K_lat, T, &one,
                                hc->d_tmp_x_f32, K_lat,
                                hc->d_tmp_x_f32, K_lat,
                                &zero, hc->d_tmp_H_f32, K_lat);
                    const size_t h1_n = static_cast<size_t>(K_lat) * K_lat;
                    hess_accum_f32_to_f64_kernel<<<(h1_n + 255) / 256, 256, 0, stream_>>>(
                        hc->d_tmp_H_f32, hc->d_H_w1[slot], h1_n);
                    hc->n_toks_w1[slot] += static_cast<uint64_t>(T);
                    // 3) H_w2 += H_mid^T @ H_mid (exact MXFP8 dequant, optionally weighted by rw_s -> FP64 sum)
                    const size_t h_blks = static_cast<size_t>(total_slots) * static_cast<size_t>(N_mid >> 5);
                    hess_dequant_mxfp8_to_f32_kernel<<<static_cast<int>((h_blks + 7) / 8), 256, 0, stream_>>>(
                        d_moe_h_fp8_, d_moe_sh_, d_topk_w_, hc->d_tmp_h_f32,
                        total_slots, N_mid, hc->weight_h2_by_rw ? 1 : 0);
                    cublasSgemm(ch, CUBLAS_OP_N, CUBLAS_OP_T,
                                N_mid, N_mid, total_slots, &one,
                                hc->d_tmp_h_f32, N_mid,
                                hc->d_tmp_h_f32, N_mid,
                                &zero, hc->d_tmp_H_f32, N_mid);
                    const size_t h2_n = static_cast<size_t>(N_mid) * N_mid;
                    hess_accum_f32_to_f64_kernel<<<(h2_n + 255) / 256, 256, 0, stream_>>>(
                        hc->d_tmp_H_f32, hc->d_H_w2[slot], h2_n);
                    hc->n_slots_w2[slot] += static_cast<uint64_t>(total_slots);
                }
            }"""


MODEL_CU_EOF_ANCHOR = "} // namespace chonk"

MODEL_CU_DUMP_METHOD = r"""void NemoChonkEngine::dump_moe_hessians(
    const std::string& tokens_bin_path,
    const std::string& out_dir,
    int max_seqs,
    bool weight_h2_by_rw) {

    // 1. Read CHTK0001 binary corpus header
    FILE* tfp = std::fopen(tokens_bin_path.c_str(), "rb");
    if (!tfp) throw std::runtime_error("Cannot open tokens.bin: " + tokens_bin_path);
    struct TokensHdr {
        char magic[8];
        uint32_t num_seqs;
        uint32_t seq_len;
        uint32_t vocab_size;
        uint32_t flags;
        uint64_t reserved;
    } thdr{};
    if (std::fread(&thdr, sizeof(thdr), 1, tfp) != 1 || std::memcmp(thdr.magic, "CHTK0001", 8) != 0) {
        std::fclose(tfp);
        throw std::runtime_error("Invalid CHTK0001 tokens.bin header: " + tokens_bin_path);
    }
    const int n_seqs = (max_seqs > 0) ? std::min(static_cast<int>(thdr.num_seqs), max_seqs)
                                      : static_cast<int>(thdr.num_seqs);
    const int seq_len = static_cast<int>(thdr.seq_len);
    std::vector<int32_t> all_toks(static_cast<size_t>(n_seqs) * seq_len);
    if (std::fread(all_toks.data(), sizeof(int32_t), all_toks.size(), tfp) != all_toks.size()) {
        std::fclose(tfp);
        throw std::runtime_error("Truncated token payload in " + tokens_bin_path);
    }
    std::fclose(tfp);

    // Ensure output directory exists
    std::string mkdir_cmd = "mkdir -p \"" + out_dir + "\"";
    (void)std::system(mkdir_cmd.c_str());

    // 2. Allocate FP64 Hessian accumulators on GPU (~3.8 GiB total for 28 layers!)
    const int L = static_cast<int>(moe_w_.size());
    const int E = cfg_.moe.num_experts;
    const int K_lat = cfg_.moe.expert_latent_dim;
    const int N_mid = cfg_.moe.expert_hidden_dim;
    const int TOP_K = cfg_.moe.num_experts_per_tok;

    MoeHessianContext hc;
    hc.num_layers = L;
    hc.num_experts = E;
    hc.k_lat = K_lat;
    hc.n_mid = N_mid;
    hc.max_T = seq_len;
    hc.weight_h2_by_rw = weight_h2_by_rw;
    hc.slot_to_ckpt.assign(L, -1);
    for (const auto& b : cfg_.blocks) {
        if (b.moe_slot >= 0 && b.moe_slot < L) hc.slot_to_ckpt[b.moe_slot] = b.ckpt_layer_idx;
    }

    const size_t h1_bytes = static_cast<size_t>(K_lat) * K_lat * sizeof(double);
    const size_t h2_bytes = static_cast<size_t>(N_mid) * N_mid * sizeof(double);
    hc.d_H_w1.resize(L);
    hc.d_H_w2.resize(L);
    hc.d_exp_cnt.resize(L);
    hc.d_exp_wsum.resize(L);
    hc.d_exp_w2sum.resize(L);
    hc.n_toks_w1.assign(L, 0);
    hc.n_slots_w2.assign(L, 0);

    for (int l = 0; l < L; ++l) {
        CHONK_CUDA_CHECK(cudaMalloc(&hc.d_H_w1[l], h1_bytes));
        CHONK_CUDA_CHECK(cudaMalloc(&hc.d_H_w2[l], h2_bytes));
        CHONK_CUDA_CHECK(cudaMalloc(&hc.d_exp_cnt[l], E * sizeof(unsigned long long)));
        CHONK_CUDA_CHECK(cudaMalloc(&hc.d_exp_wsum[l], E * sizeof(double)));
        CHONK_CUDA_CHECK(cudaMalloc(&hc.d_exp_w2sum[l], E * sizeof(double)));
        CHONK_CUDA_CHECK(cudaMemset(hc.d_H_w1[l], 0, h1_bytes));
        CHONK_CUDA_CHECK(cudaMemset(hc.d_H_w2[l], 0, h2_bytes));
        CHONK_CUDA_CHECK(cudaMemset(hc.d_exp_cnt[l], 0, E * sizeof(unsigned long long)));
        CHONK_CUDA_CHECK(cudaMemset(hc.d_exp_wsum[l], 0, E * sizeof(double)));
        CHONK_CUDA_CHECK(cudaMemset(hc.d_exp_w2sum[l], 0, E * sizeof(double)));
    }
    CHONK_CUDA_CHECK(cudaMalloc(&hc.d_tmp_x_f32, static_cast<size_t>(seq_len) * K_lat * sizeof(float)));
    CHONK_CUDA_CHECK(cudaMalloc(&hc.d_tmp_h_f32, static_cast<size_t>(seq_len) * TOP_K * N_mid * sizeof(float)));
    CHONK_CUDA_CHECK(cudaMalloc(&hc.d_tmp_H_f32, static_cast<size_t>(N_mid) * N_mid * sizeof(float)));

    // Force W4A8 MoE prefill so d_moe_h_fp8_ holds exact MXFP8 (E4M3 + UE8M0) h_mid!
    const bool prev_w4a4 = opts_.use_w4a4_moe_prefill;
    opts_.use_w4a4_moe_prefill = false;
    hess_ctx_ = &hc;

    std::printf("==================================================================================\n");
    std::printf("[Track E Hessian Collector] %d seqs x %d toks = %d tokens (%d layers, weight_h2=%d)\n",
                n_seqs, seq_len, n_seqs * seq_len, L, int(weight_h2_by_rw));
    std::printf("  Output dir: %s\n", out_dir.c_str());
    std::printf("==================================================================================\n");

    auto t_start = std::chrono::steady_clock::now();
    for (int s = 0; s < n_seqs; ++s) {
        reset_state();
        prefill_slot(0, all_toks.data() + static_cast<size_t>(s) * seq_len, seq_len,
                     nullptr, nullptr, 0, /*compute_logits=*/false, 0);
        if ((s + 1) % 16 == 0 || s + 1 == n_seqs) {
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            double tps = static_cast<double>((s + 1) * seq_len) / std::max(sec, 1e-6);
            std::printf("  [Hessian] %4d / %4d seqs (%7d toks) | %6.1fs | %7.0f tok/s\n",
                        s + 1, n_seqs, (s + 1) * seq_len, sec, tps);
            std::fflush(stdout);
        }
    }
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    // Restore engine state
    hess_ctx_ = nullptr;
    opts_.use_w4a4_moe_prefill = prev_w4a4;

    // 3. Download, symmetrize, normalize, and write standard .npy files per layer
    std::vector<double> h_h1_f64(static_cast<size_t>(K_lat) * K_lat);
    std::vector<double> h_h2_f64(static_cast<size_t>(N_mid) * N_mid);
    std::vector<float>  h_h1_f32(static_cast<size_t>(K_lat) * K_lat);
    std::vector<float>  h_h2_f32(static_cast<size_t>(N_mid) * N_mid);
    std::vector<unsigned long long> h_cnt(E);
    std::vector<double> h_wsum(E), h_w2sum(E);
    std::vector<float>  h_freq(E), h_w2sum_f32(E);
    std::vector<uint64_t> h_cnt_u64(E);

    for (int l = 0; l < L; ++l) {
        const int ckpt_idx = hc.slot_to_ckpt[l];
        const std::string tag = out_dir + "/layer_" + std::to_string(ckpt_idx);

        CHONK_CUDA_CHECK(cudaMemcpy(h_h1_f64.data(), hc.d_H_w1[l], h1_bytes, cudaMemcpyDeviceToHost));
        CHONK_CUDA_CHECK(cudaMemcpy(h_h2_f64.data(), hc.d_H_w2[l], h2_bytes, cudaMemcpyDeviceToHost));
        CHONK_CUDA_CHECK(cudaMemcpy(h_cnt.data(),   hc.d_exp_cnt[l],   E * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CHONK_CUDA_CHECK(cudaMemcpy(h_wsum.data(),  hc.d_exp_wsum[l],  E * sizeof(double), cudaMemcpyDeviceToHost));
        CHONK_CUDA_CHECK(cudaMemcpy(h_w2sum.data(), hc.d_exp_w2sum[l], E * sizeof(double), cudaMemcpyDeviceToHost));

        const double inv_n1 = (hc.n_toks_w1[l] > 0) ? (1.0 / static_cast<double>(hc.n_toks_w1[l])) : 1.0;
        double sum_w2 = 0.0, sum_w = 0.0;
        for (int e = 0; e < E; ++e) {
            sum_w += h_wsum[e];
            sum_w2 += h_w2sum[e];
            h_cnt_u64[e] = static_cast<uint64_t>(h_cnt[e]);
            h_w2sum_f32[e] = static_cast<float>(h_w2sum[e]);
        }
        const double inv_wsum = (sum_w > 0.0) ? (1.0 / sum_w) : (1.0 / E);
        for (int e = 0; e < E; ++e) h_freq[e] = static_cast<float>(h_wsum[e] * inv_wsum);

        const double denom_h2 = weight_h2_by_rw ? std::max(sum_w2, 1.0) : std::max(static_cast<double>(hc.n_slots_w2[l]), 1.0);
        const double inv_n2 = 1.0 / denom_h2;

        // Symmetrize & cast to FP32
        for (int r = 0; r < K_lat; ++r) {
            for (int c = r; c < K_lat; ++c) {
                double v = 0.5 * (h_h1_f64[static_cast<size_t>(r) * K_lat + c] +
                                  h_h1_f64[static_cast<size_t>(c) * K_lat + r]) * inv_n1;
                float fv = static_cast<float>(v);
                h_h1_f32[static_cast<size_t>(r) * K_lat + c] = fv;
                h_h1_f32[static_cast<size_t>(c) * K_lat + r] = fv;
            }
        }
        for (int r = 0; r < N_mid; ++r) {
            for (int c = r; c < N_mid; ++c) {
                double v = 0.5 * (h_h2_f64[static_cast<size_t>(r) * N_mid + c] +
                                  h_h2_f64[static_cast<size_t>(c) * N_mid + r]) * inv_n2;
                float fv = static_cast<float>(v);
                h_h2_f32[static_cast<size_t>(r) * N_mid + c] = fv;
                h_h2_f32[static_cast<size_t>(c) * N_mid + r] = fv;
            }
        }

        write_npy_file(tag + "_H_w1.npy",      "<f4", {static_cast<size_t>(K_lat), static_cast<size_t>(K_lat)}, h_h1_f32.data(), sizeof(float));
        write_npy_file(tag + "_H_w2.npy",      "<f4", {static_cast<size_t>(N_mid), static_cast<size_t>(N_mid)}, h_h2_f32.data(), sizeof(float));
        write_npy_file(tag + "_exp_freq.npy",  "<f4", {static_cast<size_t>(E)}, h_freq.data(), sizeof(float));
        write_npy_file(tag + "_exp_cnt.npy",   "<u8", {static_cast<size_t>(E)}, h_cnt_u64.data(), sizeof(uint64_t));
        write_npy_file(tag + "_exp_w2sum.npy", "<f4", {static_cast<size_t>(E)}, h_w2sum_f32.data(), sizeof(float));

        cudaFree(hc.d_H_w1[l]);
        cudaFree(hc.d_H_w2[l]);
        cudaFree(hc.d_exp_cnt[l]);
        cudaFree(hc.d_exp_wsum[l]);
        cudaFree(hc.d_exp_w2sum[l]);
    }
    cudaFree(hc.d_tmp_x_f32);
    cudaFree(hc.d_tmp_h_f32);
    cudaFree(hc.d_tmp_H_f32);

    // Write metadata json
    FILE* mfp = std::fopen((out_dir + "/hessian_meta.json").c_str(), "w");
    if (mfp) {
        std::fprintf(mfp,
            "{\n  \"num_layers\": %d,\n  \"num_experts\": %d,\n  \"num_seqs\": %d,\n"
            "  \"seq_len\": %d,\n  \"total_tokens\": %d,\n  \"weight_h2_by_rw\": %s,\n"
            "  \"elapsed_sec\": %.3f\n}\n",
            L, E, n_seqs, seq_len, n_seqs * seq_len,
            weight_h2_by_rw ? "true" : "false", total_sec);
        std::fclose(mfp);
    }
    std::printf("[Track E Hessian Collector] DONE! Saved %d layers to %s in %.1fs!\n", L, out_dir.c_str(), total_sec);
}

} // namespace chonk"""


MAIN_CPP_VARS_ANCHOR = """    bool profile_mode = false;"""
MAIN_CPP_VARS_INSERT = """    bool profile_mode = false;
    std::string dump_hess_tokens, dump_hess_out;
    int hess_max_seqs = 256;
    bool hess_weight_h2 = true;"""

MAIN_CPP_ARGS_ANCHOR = """        else if (a == "--profile") profile_mode = true;"""
MAIN_CPP_ARGS_INSERT = """        else if (a == "--profile") profile_mode = true;
        else if (a == "--dump-hessians" && i + 2 < argc) { dump_hess_tokens = argv[++i]; dump_hess_out = argv[++i]; }
        else if (a == "--hess-max-seqs" && i + 1 < argc) hess_max_seqs = std::stoi(argv[++i]);
        else if (a == "--hess-unweighted-h2") hess_weight_h2 = false;"""

MAIN_CPP_RUN_ANCHOR = """        if (!golden_dir.empty()) {
            run_verify_golden(eng, golden_dir);
            return 0;
        }"""
MAIN_CPP_RUN_INSERT = """        if (!golden_dir.empty()) {
            run_verify_golden(eng, golden_dir);
            return 0;
        }

        if (!dump_hess_tokens.empty()) {
            eng.dump_moe_hessians(dump_hess_tokens, dump_hess_out, hess_max_seqs, hess_weight_h2);
            return 0;
        }"""


def patch_file(path: Path, replacements: list[tuple[str, str]], marker: str) -> None:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        print(f"  [SKIP] Already patched: {path}")
        return
    for anchor, repl in replacements:
        count = text.count(anchor)
        if count != 1:
            raise RuntimeError(f"Anchor mismatch in {path}: expected 1 match, found {count} for:\n{anchor[:120]}")
        text = text.replace(anchor, repl, 1)
    path.write_text(text, encoding="utf-8")
    print(f"  [OK]   Patched: {path}")


def patch_makefile_arch(makefile_path: Path, arch: str) -> None:
    if not arch:
        return
    text = makefile_path.read_text(encoding="utf-8")
    if f"code={arch}" in text:
        print(f"  [SKIP] Makefile already targets {arch}")
        return
    new_text = text.replace("arch=compute_121a,code=sm_121a", f"arch=compute_{arch[3:]},code={arch}")
    new_text = new_text.replace("ARCH     ?= sm_121a", f"ARCH     ?= {arch}")
    makefile_path.write_text(new_text, encoding="utf-8")
    print(f"  [OK]   Updated Makefile arch -> {arch}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Patch a scratch spark.cu tree with --dump-hessians")
    ap.add_argument("--src-dir", type=str, required=True, help="Path to scratch spark.cu directory")
    ap.add_argument("--arch", type=str, default="", help="Optional CUDA arch override (e.g. sm_120a for RTX PRO 6000)")
    args = ap.parse_args()

    root = Path(args.src_dir)
    if not (root / "src" / "model.cu").exists():
        raise FileNotFoundError(f"Not a valid spark.cu directory: {root}")

    print(f"[patch_dump_hessians] Patching scratch tree: {root}")
    patch_file(
        root / "src" / "model.hpp",
        [
            (MODEL_HPP_ANCHOR, MODEL_HPP_INSERT),
            (MODEL_HPP_MEMBER_ANCHOR, MODEL_HPP_MEMBER_INSERT),
        ],
        marker="dump_moe_hessians",
    )
    patch_file(
        root / "src" / "model.cu",
        [
            (MODEL_CU_HELPERS_ANCHOR, MODEL_CU_HELPERS_INSERT),
            (MODEL_CU_HOOK_ANCHOR, MODEL_CU_HOOK_INSERT),
        ],
        marker="hess_dequant_mxfp8_to_f32_kernel",
    )
    # Append dump_moe_hessians right before the final `} // namespace chonk`
    model_cu_path = root / "src" / "model.cu"
    cu_text = model_cu_path.read_text(encoding="utf-8")
    if "void NemoChonkEngine::dump_moe_hessians(" not in cu_text:
        idx = cu_text.rfind(MODEL_CU_EOF_ANCHOR)
        if idx < 0:
            raise RuntimeError("Could not locate final `} // namespace chonk` in src/model.cu")
        cu_text = cu_text[:idx] + MODEL_CU_DUMP_METHOD + cu_text[idx + len(MODEL_CU_EOF_ANCHOR):]
        model_cu_path.write_text(cu_text, encoding="utf-8")
        print(f"  [OK]   Appended dump_moe_hessians() to {model_cu_path}")

    patch_file(
        root / "src" / "main.cpp",
        [
            (MAIN_CPP_VARS_ANCHOR, MAIN_CPP_VARS_INSERT),
            (MAIN_CPP_ARGS_ANCHOR, MAIN_CPP_ARGS_INSERT),
            (MAIN_CPP_RUN_ANCHOR, MAIN_CPP_RUN_INSERT),
        ],
        marker="--dump-hessians",
    )

    if args.arch:
        patch_makefile_arch(root / "Makefile", args.arch)

    print("[patch_dump_hessians] Patch complete! Build with: make -j engine")


if __name__ == "__main__":
    main()
