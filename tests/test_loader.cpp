#include "config.hpp"
#include "safetensors.hpp"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static void write_synthetic_shard(
    const std::string& path,
    const std::string& header_json,
    const std::vector<uint8_t>& payload) {

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("failed to create synthetic shard: " + path);
    uint64_t hlen = static_cast<uint64_t>(header_json.size());
    ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(uint64_t));
    ofs.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
    ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

static void test_synthetic_mmap_safetensors() {
    std::printf("[Test 1] Synthetic multi-shard zero-copy mmap safetensors loader...\n");
    std::string dir = "/tmp/chonk_spark_test_st_" + std::to_string(::getpid());
    ::mkdir(dir.c_str(), 0755);

    // Shard 1: BF16 [4, 8] (64 B) + F32 [4, 1] (16 B)
    std::vector<uint8_t> p1(64 + 16);
    for (size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
    std::string h1 =
        "{"
        "\"__metadata__\":{\"format\":\"pt\"},"
        "\"layers.1.ffn.ffn.w1.weight\":{\"dtype\":\"BF16\",\"shape\":[4,8],\"data_offsets\":[0,64]},"
        "\"layers.1.ffn.ffn.w1.qscale_weight\":{\"dtype\":\"F32\",\"shape\":[4,1],\"data_offsets\":[64,80]}"
        "}";
    write_synthetic_shard(dir + "/consolidated-00001-of-00002.safetensors", h1, p1);

    // Shard 2: U8 MXFP4 [4, 16] (64 B) + U8 UE8M0 [4, 1] (4 B) + F8_E4M3 [2, 32] (64 B)
    std::vector<uint8_t> p2(64 + 4 + 64);
    for (size_t i = 0; i < p2.size(); ++i) p2[i] = static_cast<uint8_t>((i * 13 + 5) & 0xFF);
    std::string h2 =
        "{"
        "\"layers.5.experts.0.w1.weight\":{\"dtype\":\"U8\",\"shape\":[4,16],\"data_offsets\":[0,64]},"
        "\"layers.5.experts.0.w1.weight_scale\":{\"dtype\":\"U8\",\"shape\":[4,1],\"data_offsets\":[64,68]},"
        "\"test.fp8.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,32],\"data_offsets\":[68,132]}"
        "}";
    write_synthetic_shard(dir + "/consolidated-00002-of-00002.safetensors", h2, p2);

    // Index file
    {
        std::ofstream idx(dir + "/consolidated.safetensors.index.json");
        idx << "{"
               "\"metadata\":{\"total_size\":212},"
               "\"weight_map\":{"
               "\"layers.1.ffn.ffn.w1.weight\":\"consolidated-00001-of-00002.safetensors\","
               "\"layers.1.ffn.ffn.w1.qscale_weight\":\"consolidated-00001-of-00002.safetensors\","
               "\"layers.5.experts.0.w1.weight\":\"consolidated-00002-of-00002.safetensors\","
               "\"layers.5.experts.0.w1.weight_scale\":\"consolidated-00002-of-00002.safetensors\","
               "\"test.fp8.weight\":\"consolidated-00002-of-00002.safetensors\""
               "}}";
    }

    chonk::SafetensorsLoader loader;
    loader.open(dir);
    assert(loader.num_shards() == 2);
    assert(loader.num_tensors() == 5);
    assert(loader.total_tensor_bytes() == 212);

    const auto& w1 = loader.require("layers.1.ffn.ffn.w1.weight");
    assert(w1.dtype == chonk::DType::BF16);
    assert(w1.ndim() == 2 && w1.dim(0) == 4 && w1.dim(1) == 8);
    assert(w1.nbytes == 64);
    assert(std::memcmp(w1.data, p1.data(), 64) == 0);

    const auto& exp = loader.require("layers.5.experts.0.w1.weight");
    assert(exp.dtype == chonk::DType::U8);
    assert(exp.dim(0) == 4 && exp.dim(1) == 16);
    assert(std::memcmp(exp.data, p2.data(), 64) == 0);

    const auto& fp8 = loader.require("test.fp8.weight");
    assert(fp8.dtype == chonk::DType::F8_E4M3);
    assert(fp8.nbytes == 64);
    assert(std::memcmp(fp8.data, p2.data() + 68, 64) == 0);

    loader.advise_sequential_shard(0);
    loader.advise_dontneed_tensor(w1);
    loader.advise_dontneed_shard(1);
    loader.print_summary();
    loader.close();

    // Cleanup temp synthetic files
    ::unlink((dir + "/consolidated-00001-of-00002.safetensors").c_str());
    ::unlink((dir + "/consolidated-00002-of-00002.safetensors").c_str());
    ::unlink((dir + "/consolidated.safetensors.index.json").c_str());
    ::rmdir(dir.c_str());
    std::printf("  -> PASS\n\n");
}

static void test_real_meta(const std::string& meta_dir) {
    const std::string params_path = meta_dir + "/params.json";
    const std::string idx_path = meta_dir + "/consolidated.safetensors.index.json";

    std::printf("[Test 2] Real NemoChonk params.json (%s)...\n", params_path.c_str());
    auto cfg = chonk::NemoChonkConfig::load_from_file(params_path);
    cfg.print_summary();

    assert(cfg.dim == 3072);
    assert(cfg.n_layers == 72);
    assert(cfg.vocab_size == 262144);
    assert(cfg.n_heads == 16);
    assert(cfg.n_kv_heads == 1);
    assert(cfg.head_dim == 256);
    assert(cfg.hidden_dim == 12288);
    assert(cfg.blocks.size() == 44);
    assert(cfg.num_gdp_layers == 32);
    assert(cfg.num_dsa_layers == 8);
    assert(cfg.num_moe_layers == 28);
    assert(cfg.num_dense_mlp_layers == 4);
    assert(cfg.moe.num_experts == 512);
    assert(cfg.moe.num_experts_per_tok == 10);
    assert(cfg.moe.expert_latent_dim == 768);
    assert(cfg.moe.expert_hidden_dim == 4096);
    assert(cfg.gdp.num_householder == 3);
    assert(cfg.wide_residual.num_residuals == 3);
    assert(cfg.mtp.enabled && cfg.mtp.depth == 3);
    assert(cfg.quant.packed_mxfp4_routed_experts);

    // Spot-check exact physical block schedule against layer_map.txt
    assert(cfg.blocks[0].ckpt_layer_idx == 0 && cfg.blocks[0].kind == chonk::BlockKind::GDP);
    assert(cfg.blocks[1].ckpt_layer_idx == 1 && cfg.blocks[1].kind == chonk::BlockKind::DENSE_MLP);
    assert(cfg.blocks[5].ckpt_layer_idx == 5 && cfg.blocks[5].kind == chonk::BlockKind::SHORTCUT_MOE_DSA);
    assert(cfg.blocks[6].ckpt_layer_idx == 7 && cfg.blocks[6].kind == chonk::BlockKind::SHORTCUT_MOE_GDP);
    assert(cfg.blocks[43].ckpt_layer_idx == 71 && cfg.blocks[43].kind == chonk::BlockKind::DENSE_MLP);
    std::printf("  -> PASS (44 physical blocks match layer_map.txt exactly)\n\n");

    std::printf("[Test 3] Real consolidated.safetensors.index.json (%s)...\n", idx_path.c_str());
    auto t0 = std::chrono::steady_clock::now();
    auto idx = chonk::SafetensorsIndex::load_from_file(idx_path);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  Parsed %zu tensors across %zu shards (total_size=%llu B / %.2f GiB) in %.1f ms\n",
                idx.weight_map.size(), idx.shard_files.size(),
                static_cast<unsigned long long>(idx.total_size),
                static_cast<double>(idx.total_size) / (1024.0 * 1024.0 * 1024.0), ms);
    assert(idx.shard_files.size() == 4);
    assert(idx.weight_map.size() == 60861);
    assert(idx.total_size == 63283851710ULL);
    std::printf("  -> PASS\n\n");
}

int main(int argc, char** argv) {
    try {
        test_synthetic_mmap_safetensors();

        if (argc >= 2) {
            std::string model_dir = argv[1];
            std::printf("[Live Checkpoint Smoke Test] Opening %s...\n", model_dir.c_str());
            auto cfg = chonk::NemoChonkConfig::load_from_file(model_dir + "/params.json");
            cfg.print_summary();
            auto t0 = std::chrono::steady_clock::now();
            chonk::SafetensorsLoader loader;
            loader.open(model_dir);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("  mmap + header parse completed in %.1f ms!\n", ms);
            loader.print_summary();
            const auto& e0 = loader.require("layers.5.experts.0.w1.weight");
            std::printf("  Verified layers.5.experts.0.w1.weight: %s [%lld, %lld] (%zu B)\n",
                        chonk::dtype_name(e0.dtype),
                        static_cast<long long>(e0.dim(0)), static_cast<long long>(e0.dim(1)), e0.nbytes);
        } else {
            // Default local meta test path
            std::string default_meta = "../meta";
            struct stat st {};
            if (::stat((default_meta + "/params.json").c_str(), &st) == 0) {
                test_real_meta(default_meta);
            }
        }
        std::printf("ALL HOST TESTS PASSED.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
