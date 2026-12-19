#pragma once

#include "json_min.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace chonk {

enum class BlockKind : uint8_t {
    GDP,              // Standalone Gated DeltaProduct ('M')
    DENSE_MLP,        // Standalone dense clamped squared-ReLU MLP ('-')
    DSA,              // Standalone Sparse MQA attention ('*')
    MOE,              // Standalone Latent MoE ('E', when shortcut_moe_pos1 == false)
    SHORTCUT_MOE_GDP, // Fused Shortcut MoE + GDP ('ME', stored under layers.<ckpt_layer_idx>.*)
    SHORTCUT_MOE_DSA  // Fused Shortcut MoE + DSA ('*E', stored under layers.<ckpt_layer_idx>.*)
};

inline const char* block_kind_name(BlockKind k) {
    switch (k) {
        case BlockKind::GDP:              return "GDP";
        case BlockKind::DENSE_MLP:        return "DENSE_MLP";
        case BlockKind::DSA:              return "DSA";
        case BlockKind::MOE:              return "MOE";
        case BlockKind::SHORTCUT_MOE_GDP: return "SHORTCUT_MOE_GDP";
        case BlockKind::SHORTCUT_MOE_DSA: return "SHORTCUT_MOE_DSA";
    }
    return "UNKNOWN";
}

enum class DsaSharingMode : uint8_t {
    Off,
    Full,
    Shared
};

struct BlockSpec {
    int block_idx = 0;         // 0 .. 43
    int ckpt_layer_idx = 0;    // Checkpoint prefix: layers.<ckpt_layer_idx>.*
    BlockKind kind = BlockKind::GDP;
    int gdp_slot = -1;         // 0 .. 31 if block contains GDP, else -1
    int dsa_slot = -1;         // 0 .. 7 if block contains DSA, else -1
    int moe_slot = -1;         // 0 .. 27 if block contains MoE, else -1
    DsaSharingMode dsa_sharing = DsaSharingMode::Off;
};

struct DsaConfig {
    bool enabled = false;
    int topk = 2048;
    int n_heads = 4;
    int head_dim = 128;
    int rope_head_dim = 0;
    bool match_nope = true;
    bool ssmax_scaling = false;
    float norm_eps = 1e-6f;
    bool fp8_indexer = true;
    bool fp8_kv_cache = true;
    std::vector<DsaSharingMode> sharing_per_sublayer;
};

struct MoeConfig {
    bool enabled = false;
    int num_experts = 512;
    int num_experts_per_tok = 10;
    int num_expert_groups = 1;
    int num_expert_groups_per_tok = 1;
    float routed_scale = 3.16f;
    int expert_hidden_dim = 4096;
    int num_shared_experts = 1;
    int expert_latent_dim = 768;
    bool expert_latent_rms_norm = true;
    bool shortcut_moe_pos1 = true;
    std::string experts_fake_quant = "mxfp4";
    std::string renorm_strategy = "NORMALIZED_SIGMOID";
    bool use_load_balancing_bias = true;
    std::string router_bias_space = "score";
};

struct GdpConfig {
    int n_qk_heads = 24;
    int n_v_heads = 24;
    int qk_head_dim = 128;
    int v_head_dim = 64;
    int conv_kernel_size = 4;
    std::string output_gate = "mamba2";
    std::string decay_activation = "softplus";
    bool has_decay_lower_bound = false;
    float decay_lower_bound = 0.0f;
    int num_householder = 3;

    int q_dim() const { return n_qk_heads * qk_head_dim; }
    int k_dim() const { return n_qk_heads * num_householder * qk_head_dim; }
    int v_dim() const { return n_v_heads * num_householder * v_head_dim; }
    int out_dim() const { return n_v_heads * v_head_dim; }
    int conv_dim() const { return q_dim() + k_dim() + v_dim(); }
};

struct WideResidualConfig {
    bool enabled = true;
    int num_residuals = 3;
    bool wide_embedding = false;
    float write_init_scale = 0.01f;
    float retention_init = 0.999f;
    float max_forget = 0.1f;
};

struct MtpConfig {
    bool enabled = false;
    int n_layers = 1;
    int depth = 3;
    bool is_moe = true;
    bool shortcut_moe = true;
    std::string norm_strategy = "megatron";
    DsaConfig dsa;
};

struct QuantConfig {
    bool enabled = false;
    std::string qscheme_act = "BLOCK";
    std::string qformat_act = "fp8_e4m3";
    bool qdynamic_act = true;
    std::string qscheme_weight = "BLOCK";
    std::string qformat_weight = "fp8_e4m3";
    bool use_ue8m0_for_qscales = true;
    int block_size_out = 1;
    int block_size_in = 32;
    bool quantize_kv_a = false;
    bool quantize_attn_projections = true;
    bool quantize_indexer_q_projection = true;
    bool packed_mxfp4_routed_experts = true;
};

struct NemoChonkConfig {
    // Core trunk dimensions
    int dim = 3072;
    int n_layers = 72;
    int head_dim = 256;
    int hidden_dim = 12288;
    int n_heads = 16;
    int n_kv_heads = 1;
    float rope_theta = 10000.0f;
    float norm_eps = 1e-5f;
    int vocab_size = 262144;
    bool tied_embeddings = false;
    int max_position_embeddings = 1048576;
    bool is_nope = true;

    // FFN & logits
    std::string hybrid_layer_pattern;
    std::string layer_naming_convention = "megatron";
    std::string ffn_type = "squared_relu";
    float squared_relu_tanh_clamp_scale = 16.0f;
    bool unemb_logits_in_fp32 = true;

    // Subsystems
    DsaConfig dsa;
    MoeConfig moe;
    GdpConfig gdp;
    WideResidualConfig wide_residual;
    MtpConfig mtp;
    QuantConfig quant;

    // Compiled execution schedule
    std::vector<BlockSpec> blocks;
    int num_gdp_layers = 0;
    int num_dsa_layers = 0;
    int num_moe_layers = 0;
    int num_dense_mlp_layers = 0;

    static DsaSharingMode parse_sharing_mode(const std::string& tok) {
        if (tok == "full") return DsaSharingMode::Full;
        if (tok == "shared") return DsaSharingMode::Shared;
        return DsaSharingMode::Off;
    }

    static DsaConfig parse_dsa(const json::Value& j) {
        DsaConfig d;
        d.enabled = true;
        if (auto* v = j.get("topk")) d.topk = static_cast<int>(v->as_int(2048));
        if (auto* v = j.get("n_heads")) d.n_heads = static_cast<int>(v->as_int(4));
        if (auto* v = j.get("head_dim")) d.head_dim = static_cast<int>(v->as_int(128));
        if (auto* v = j.get("rope_head_dim")) d.rope_head_dim = static_cast<int>(v->as_int(0));
        if (auto* v = j.get("match_nope")) d.match_nope = v->as_bool(true);
        if (auto* v = j.get("ssmax_scaling")) d.ssmax_scaling = v->as_bool(false);
        if (auto* v = j.get("norm_eps")) d.norm_eps = static_cast<float>(v->as_double(1e-6));
        if (auto* v = j.get("fp8_indexer")) d.fp8_indexer = v->as_bool(true);
        if (auto* v = j.get("fp8_kv_cache")) d.fp8_kv_cache = v->as_bool(true);
        if (auto* v = j.get("sharing"); v && v->is_string()) {
            const std::string& s = v->as_string();
            size_t start = 0;
            while (start <= s.size()) {
                size_t comma = s.find(',', start);
                std::string tok = (comma == std::string::npos)
                    ? s.substr(start)
                    : s.substr(start, comma - start);
                d.sharing_per_sublayer.push_back(parse_sharing_mode(tok));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
        return d;
    }

    void compile_schedule() {
        if (static_cast<int>(hybrid_layer_pattern.size()) != n_layers) {
            throw std::runtime_error(
                "config: hybrid_layer_pattern length (" +
                std::to_string(hybrid_layer_pattern.size()) +
                ") != n_layers (" + std::to_string(n_layers) + ")");
        }
        blocks.clear();
        num_gdp_layers = 0;
        num_dsa_layers = 0;
        num_moe_layers = 0;
        num_dense_mlp_layers = 0;

        int i = 0;
        while (i < n_layers) {
            char ch = hybrid_layer_pattern[static_cast<size_t>(i)];
            BlockSpec b;
            b.block_idx = static_cast<int>(blocks.size());
            b.ckpt_layer_idx = i;
            if (i < static_cast<int>(dsa.sharing_per_sublayer.size())) {
                b.dsa_sharing = dsa.sharing_per_sublayer[static_cast<size_t>(i)];
            }

            bool next_is_e = (i + 1 < n_layers) &&
                             (hybrid_layer_pattern[static_cast<size_t>(i + 1)] == 'E');

            if (moe.enabled && moe.shortcut_moe_pos1 && next_is_e && (ch == 'M' || ch == '*')) {
                if (ch == 'M') {
                    b.kind = BlockKind::SHORTCUT_MOE_GDP;
                    b.gdp_slot = num_gdp_layers++;
                } else {
                    b.kind = BlockKind::SHORTCUT_MOE_DSA;
                    b.dsa_slot = num_dsa_layers++;
                }
                b.moe_slot = num_moe_layers++;
                i += 2;
            } else if (ch == 'M') {
                b.kind = BlockKind::GDP;
                b.gdp_slot = num_gdp_layers++;
                i += 1;
            } else if (ch == '*') {
                b.kind = BlockKind::DSA;
                b.dsa_slot = num_dsa_layers++;
                i += 1;
            } else if (ch == '-') {
                b.kind = BlockKind::DENSE_MLP;
                num_dense_mlp_layers++;
                i += 1;
            } else if (ch == 'E') {
                b.kind = BlockKind::MOE;
                b.moe_slot = num_moe_layers++;
                i += 1;
            } else {
                throw std::runtime_error(
                    std::string("config: unknown layer symbol '") + ch + "' at index " + std::to_string(i));
            }
            blocks.push_back(b);
        }
    }

    static NemoChonkConfig load_from_file(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) {
            throw std::runtime_error("config: failed to open " + path);
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        json::Value root = json::parse(oss.str());
        return from_json(root);
    }

    static NemoChonkConfig from_json(const json::Value& j) {
        NemoChonkConfig c;
        c.dim = static_cast<int>(j.at("dim").as_int());
        c.n_layers = static_cast<int>(j.at("n_layers").as_int());
        c.head_dim = static_cast<int>(j.at("head_dim").as_int());
        c.hidden_dim = static_cast<int>(j.at("hidden_dim").as_int());
        c.n_heads = static_cast<int>(j.at("n_heads").as_int());
        c.n_kv_heads = static_cast<int>(j.at("n_kv_heads").as_int());
        if (auto* v = j.get("rope_theta")) c.rope_theta = static_cast<float>(v->as_double(10000.0));
        if (auto* v = j.get("norm_eps")) c.norm_eps = static_cast<float>(v->as_double(1e-5));
        c.vocab_size = static_cast<int>(j.at("vocab_size").as_int());
        if (auto* v = j.get("tied_embeddings")) c.tied_embeddings = v->as_bool(false);
        if (auto* v = j.get("max_position_embeddings")) {
            c.max_position_embeddings = static_cast<int>(v->as_int(1048576));
        }
        if (auto* v = j.get("nope"); v && v->is_string()) {
            c.is_nope = (v->as_string() == "nope");
        }
        c.hybrid_layer_pattern = j.at("hybrid_layer_pattern").as_string();
        if (auto* v = j.get("layer_naming_convention"); v && v->is_string()) {
            c.layer_naming_convention = v->as_string();
        }
        if (auto* v = j.get("ffn_type"); v && v->is_string()) {
            c.ffn_type = v->as_string();
        }
        if (auto* v = j.get("squared_relu_tanh_clamp_scale")) {
            c.squared_relu_tanh_clamp_scale = static_cast<float>(v->as_double(16.0));
        }
        if (auto* v = j.get("unemb_logits_in_fp32")) {
            c.unemb_logits_in_fp32 = v->as_bool(true);
        }

        if (auto* d = j.get("dsa"); d && d->is_object()) {
            c.dsa = parse_dsa(*d);
        }

        if (auto* m = j.get("moe"); m && m->is_object()) {
            c.moe.enabled = true;
            if (auto* v = m->get("num_experts")) c.moe.num_experts = static_cast<int>(v->as_int(512));
            if (auto* v = m->get("num_experts_per_tok")) c.moe.num_experts_per_tok = static_cast<int>(v->as_int(10));
            if (auto* v = m->get("num_expert_groups")) c.moe.num_expert_groups = static_cast<int>(v->as_int(1));
            if (auto* v = m->get("num_expert_groups_per_tok")) c.moe.num_expert_groups_per_tok = static_cast<int>(v->as_int(1));
            if (auto* v = m->get("routed_scale")) c.moe.routed_scale = static_cast<float>(v->as_double(3.16));
            if (auto* v = m->get("expert_hidden_dim")) c.moe.expert_hidden_dim = static_cast<int>(v->as_int(4096));
            if (auto* v = m->get("num_shared_experts")) c.moe.num_shared_experts = static_cast<int>(v->as_int(1));
            if (auto* v = m->get("expert_latent_dim")) c.moe.expert_latent_dim = static_cast<int>(v->as_int(768));
            if (auto* v = m->get("expert_latent_rms_norm")) c.moe.expert_latent_rms_norm = v->as_bool(true);
            if (auto* v = m->get("shortcut_moe_pos1")) c.moe.shortcut_moe_pos1 = v->as_bool(true);
            if (auto* v = m->get("experts_fake_quant"); v && v->is_string()) c.moe.experts_fake_quant = v->as_string();
            if (auto* v = m->get("renorm_strategy"); v && v->is_string()) c.moe.renorm_strategy = v->as_string();
            if (auto* v = m->get("use_load_balancing_bias")) c.moe.use_load_balancing_bias = v->as_bool(true);
            if (auto* v = m->get("router_bias_space"); v && v->is_string()) c.moe.router_bias_space = v->as_string();
        }

        if (auto* g = j.get("gdp"); g && g->is_object()) {
            if (auto* v = g->get("n_qk_heads")) c.gdp.n_qk_heads = static_cast<int>(v->as_int(24));
            if (auto* v = g->get("n_v_heads")) c.gdp.n_v_heads = static_cast<int>(v->as_int(24));
            if (auto* v = g->get("qk_head_dim")) c.gdp.qk_head_dim = static_cast<int>(v->as_int(128));
            if (auto* v = g->get("v_head_dim")) c.gdp.v_head_dim = static_cast<int>(v->as_int(64));
            if (auto* v = g->get("conv_kernel_size")) c.gdp.conv_kernel_size = static_cast<int>(v->as_int(4));
            if (auto* v = g->get("output_gate"); v && v->is_string()) c.gdp.output_gate = v->as_string();
            if (auto* v = g->get("num_householder")) c.gdp.num_householder = static_cast<int>(v->as_int(3));
            if (auto* d = g->get("decay"); d && d->is_object()) {
                if (auto* v = d->get("activation"); v && v->is_string()) c.gdp.decay_activation = v->as_string();
                if (auto* v = d->get("lower_bound"); v && v->is_number()) {
                    c.gdp.has_decay_lower_bound = true;
                    c.gdp.decay_lower_bound = static_cast<float>(v->as_double(0.0));
                }
            }
        }

        if (auto* r = j.get("residual"); r && r->is_object()) {
            if (auto* wr = r->get("wide_residual"); wr && wr->is_object()) {
                c.wide_residual.enabled = true;
                if (auto* v = wr->get("num_residuals")) c.wide_residual.num_residuals = static_cast<int>(v->as_int(3));
                if (auto* v = wr->get("wide_embedding")) c.wide_residual.wide_embedding = v->as_bool(false);
                if (auto* v = wr->get("write_init_scale")) c.wide_residual.write_init_scale = static_cast<float>(v->as_double(0.01));
                if (auto* ret = wr->get("retention"); ret && ret->is_object()) {
                    if (auto* v = ret->get("init")) c.wide_residual.retention_init = static_cast<float>(v->as_double(0.999));
                    if (auto* v = ret->get("max_forget")) c.wide_residual.max_forget = static_cast<float>(v->as_double(0.1));
                }
            }
        }

        if (auto* mtp = j.get("mtp"); mtp && mtp->is_object()) {
            c.mtp.enabled = true;
            if (auto* v = mtp->get("n_layers")) c.mtp.n_layers = static_cast<int>(v->as_int(1));
            if (auto* v = mtp->get("depth")) c.mtp.depth = static_cast<int>(v->as_int(3));
            if (auto* v = mtp->get("is_moe")) c.mtp.is_moe = v->as_bool(true);
            if (auto* v = mtp->get("shortcut_moe")) c.mtp.shortcut_moe = v->as_bool(true);
            if (auto* v = mtp->get("norm_strategy"); v && v->is_string()) c.mtp.norm_strategy = v->as_string();
            if (auto* d = mtp->get("dsa"); d && d->is_object()) {
                c.mtp.dsa = parse_dsa(*d);
            }
        }

        if (auto* q = j.get("quantization"); q && q->is_object()) {
            c.quant.enabled = true;
            if (auto* v = q->get("qscheme_act"); v && v->is_string()) c.quant.qscheme_act = v->as_string();
            if (auto* v = q->get("qformat_act"); v && v->is_string()) c.quant.qformat_act = v->as_string();
            if (auto* v = q->get("qdynamic_act")) c.quant.qdynamic_act = v->as_bool(true);
            if (auto* v = q->get("qscheme_weight"); v && v->is_string()) c.quant.qscheme_weight = v->as_string();
            if (auto* v = q->get("qformat_weight"); v && v->is_string()) c.quant.qformat_weight = v->as_string();
            if (auto* v = q->get("use_ue8m0_for_qscales")) c.quant.use_ue8m0_for_qscales = v->as_bool(true);
            if (auto* v = q->get("block_size_out")) c.quant.block_size_out = static_cast<int>(v->as_int(1));
            if (auto* v = q->get("block_size_in")) c.quant.block_size_in = static_cast<int>(v->as_int(32));
            if (auto* v = q->get("quantize_kv_a")) c.quant.quantize_kv_a = v->as_bool(false);
            if (auto* v = q->get("quantize_attn_projections")) c.quant.quantize_attn_projections = v->as_bool(true);
            if (auto* v = q->get("quantize_indexer_q_projection")) c.quant.quantize_indexer_q_projection = v->as_bool(true);
        }

        if (auto* conv = j.get("converted"); conv && conv->is_object()) {
            if (auto* v = conv->get("PackMxfp4RoutedExperts")) {
                c.quant.packed_mxfp4_routed_experts = v->as_bool(false);
            }
        }

        c.compile_schedule();
        return c;
    }

    void print_summary(FILE* fp = stdout) const {
        std::fprintf(fp,
            "[NemoChonkConfig] dim=%d vocab=%d max_pos=%d n_sublayers=%d -> %zu physical blocks\n"
            "  Blocks: %d GDP, %d DSA (topk=%d, kv_heads=%d, hd=%d, fp8_kv=%d), %d MoE (E=%d, k=%d, lat=%d, h=%d, shared=%d), %d DenseMLP (h=%d)\n"
            "  GDP:    qk_heads=%d(d=%d) v_heads=%d(d=%d) H=%d conv=%d\n"
            "  WideRes: streams=%d max_forget=%.3f | MTP: enabled=%d depth=%d | Quant: %s (%dx%d ue8m0=%d) mxfp4_experts=%d\n",
            dim, vocab_size, max_position_embeddings, n_layers, blocks.size(),
            num_gdp_layers, num_dsa_layers, dsa.topk, n_kv_heads, head_dim, int(dsa.fp8_kv_cache),
            num_moe_layers, moe.num_experts, moe.num_experts_per_tok, moe.expert_latent_dim, moe.expert_hidden_dim,
            moe.num_shared_experts, num_dense_mlp_layers, hidden_dim,
            gdp.n_qk_heads, gdp.qk_head_dim, gdp.n_v_heads, gdp.v_head_dim, gdp.num_householder, gdp.conv_kernel_size,
            wide_residual.num_residuals, wide_residual.max_forget,
            int(mtp.enabled), mtp.depth,
            quant.qformat_weight.c_str(), quant.block_size_out, quant.block_size_in,
            int(quant.use_ue8m0_for_qscales), int(quant.packed_mxfp4_routed_experts));
    }
};

} // namespace chonk
