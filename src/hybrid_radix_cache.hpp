#pragma once

// =============================================================================
// spark.cu v12 — Unified Hybrid Radix Tree (SGLang URC x HKV HKVR)
//               + Decoupled 256-Slot Semantic GDP Checkpoint Manager
// =============================================================================
// Pure C++17 header-only implementation (ZERO CUDA headers, macOS & Linux safe):
//   - Page-aligned (default 64-token) chained 128-bit hash Radix Tree with
//     parent-child reference counting (shared root system/tools/repo pages are
//     never evicted while children or active pins reference them) and strict
//     LRU leaf eviction.
//   - Decoupled Semantic GDP Checkpoint Pool (default 256 slots x ~15.1 MiB)
//     attached at semantic agent boundaries (`[/SYSTEM_PROMPT]`,
//     `[/AVAILABLE_TOOLS]`, `[/TOOL_RESULTS]`, `[/INST]`, `[/THINK]`,
//     Anthropic `cache_control` breakpoints) AND logarithmic depths
//     (`4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K`).
//   - `find_nearest_recurrent_ancestor(tokens, &match)`: returns
//     `(matched_kv_pages, nearest_gdp_ckpt_tok, gdp_slot_id,
//       gap_tokens_to_reprefill)` so a 120K prompt with a 116K GDP checkpoint
//     restores 116K instantly and only re-prefills the 4K gap.
//   - `first_diverge_token(tokens)`: exact single-token cache-miss forensics
//     pinpointing the first token index where a prompt diverged from the best
//     cached prefix.
// =============================================================================

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace chonk {

// ---------------------------------------------------------------------------
// 128-Bit Chained Page Hash (Zero-Dependency SplitMix64 + FNV-1a-128 Mix)
// ---------------------------------------------------------------------------

struct RadixHash128 {
    uint64_t hi = 0ull;
    uint64_t lo = 0ull;

    bool operator==(const RadixHash128& o) const noexcept {
        return hi == o.hi && lo == o.lo;
    }
    bool operator!=(const RadixHash128& o) const noexcept {
        return !(*this == o);
    }
};

struct RadixHash128Hasher {
    size_t operator()(const RadixHash128& h) const noexcept {
        const uint64_t x = h.hi ^ (h.lo * 0x9e3779b97f4a7c15ULL);
        return static_cast<size_t>(x ^ (x >> 32));
    }
};

namespace detail_radix {

inline uint64_t sm64(uint64_t z) noexcept {
    z ^= z >> 30;
    z *= 0xbf58476d1ce4e5b9ULL;
    z ^= z >> 27;
    z *= 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return z;
}

inline RadixHash128 seed_root_hash(std::string_view model_id, uint32_t page_size) noexcept {
    uint64_t h1 = 0xcbf29ce484222325ULL ^ static_cast<uint64_t>(page_size);
    uint64_t h2 = 0x84222325cbf29ce4ULL ^ (static_cast<uint64_t>(page_size) << 32);
    for (unsigned char c : model_id) {
        h1 ^= static_cast<uint64_t>(c);
        h1 *= 1099511628211ULL;
        h2 ^= static_cast<uint64_t>(c) + 0x9e3779b97f4a7c15ULL;
        h2 *= 1099511628211ULL;
    }
    return RadixHash128{sm64(h1), sm64(h2)};
}

inline RadixHash128 chain_page_hash(const RadixHash128& parent,
                                    const int32_t* page_tokens,
                                    uint32_t page_size) noexcept {
    uint64_t h1 = parent.hi ^ 0x9e3779b97f4a7c15ULL;
    uint64_t h2 = parent.lo ^ 0x517cc1b727220a95ULL;
    for (uint32_t i = 0u; i < page_size; ++i) {
        const uint64_t t = static_cast<uint64_t>(static_cast<uint32_t>(page_tokens[i]));
        h1 ^= t + (static_cast<uint64_t>(i) << 32);
        h1 *= 1099511628211ULL;
        h2 ^= (t * 0x9e3779b97f4a7c15ULL) ^ (h1 >> 29);
        h2 *= 1099511628211ULL;
    }
    return RadixHash128{sm64(h1), sm64(h2)};
}

} // namespace detail_radix

// ---------------------------------------------------------------------------
// Semantic Boundary & GDP Checkpoint Metadata
// ---------------------------------------------------------------------------

enum class GdpCheckpointKind : uint8_t {
    None                   = 0,
    LogarithmicDepth       = 1, // 4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K
    Manual                 = 2, // Explicit caller checkpoint
    ThinkEnd               = 3, // [/THINK]
    InstEnd                = 4, // [/INST]
    ToolResultsEnd         = 5, // [/TOOL_RESULTS]
    ToolsEnd               = 6, // [/AVAILABLE_TOOLS]
    SystemPromptEnd        = 7, // [/SYSTEM_PROMPT]
    CacheControlBreakpoint = 8, // Anthropic cache_control: {"type": "ephemeral"}
};

inline uint8_t default_ckpt_priority(GdpCheckpointKind kind) noexcept {
    switch (kind) {
        case GdpCheckpointKind::CacheControlBreakpoint: return 90u;
        case GdpCheckpointKind::SystemPromptEnd:        return 85u;
        case GdpCheckpointKind::ToolsEnd:               return 80u;
        case GdpCheckpointKind::ToolResultsEnd:         return 65u;
        case GdpCheckpointKind::InstEnd:                return 60u;
        case GdpCheckpointKind::ThinkEnd:               return 50u;
        case GdpCheckpointKind::Manual:                 return 55u;
        case GdpCheckpointKind::LogarithmicDepth:       return 40u;
        case GdpCheckpointKind::None:
        default:                                        return 0u;
    }
}

// Default Mistral/Tekken v15 special token IDs (overrideable per model).
struct SemanticBoundaryTokens {
    int32_t inst_end            = 4;  // [/INST]
    int32_t available_tools_end = 6;  // [/AVAILABLE_TOOLS]
    int32_t tool_results_end    = 8;  // [/TOOL_RESULTS]
    int32_t system_prompt_end   = 18; // [/SYSTEM_PROMPT]
    int32_t think_end           = 35; // [/THINK]
};

struct PlannedGdpCheckpoint {
    uint32_t          token_pos = 0u; // Number of tokens processed (inclusive of boundary token)
    GdpCheckpointKind kind      = GdpCheckpointKind::None;
    bool              pin_hint  = false;
};

struct HybridRadixCacheConfig {
    uint32_t page_size            = 64u;   // Tokens per paged-KV block
    uint32_t max_kv_pages         = 4096u; // Max resident KV pages in the Radix tree
    uint32_t max_gdp_slots        = 256u;  // Decoupled semantic GDP checkpoint pool size
    uint64_t gdp_slot_bytes       = 15833498ull; // ~15.1 MiB nominal per GDP slot (telemetry only)
    std::string model_id          = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
    SemanticBoundaryTokens boundary_tokens{};
    std::vector<uint32_t> log_depths = {
        4096u, 8192u, 16384u, 32768u, 65536u, 131072u, 262144u, 524288u
    };
};

// Result of `find_nearest_recurrent_ancestor(tokens, &match)`
struct RecurrentAncestorMatch {
    uint32_t             matched_kv_pages          = 0u;
    uint32_t             matched_kv_tokens         = 0u;
    uint32_t             nearest_gdp_ckpt_tok      = 0u;
    int32_t              gdp_slot_id               = -1;
    uint32_t             gap_tokens_to_reprefill   = 0u;
    uint32_t             kv_reuse_beyond_ckpt_toks = 0u;
    uint64_t             deepest_kv_node_id        = 0ull;
    uint64_t             ckpt_node_id              = 0ull;
    GdpCheckpointKind    ckpt_kind                 = GdpCheckpointKind::None;
    std::vector<int32_t> kv_page_ids;      // Physical KV page IDs [0..matched_kv_pages-1]
    std::vector<int32_t> ckpt_kv_page_ids; // Physical KV page IDs covering [0..nearest_gdp_ckpt_tok)
};

// Detailed zero-PII cache-miss forensics returned by `first_diverge_token`
struct DivergeForensics {
    uint32_t diverge_token_idx      = 0u;     // Exact first token index where prompt diverged (== tokens.size() if exact match)
    uint32_t matched_full_pages     = 0u;     // Full page_size pages matched prior to divergence
    int32_t  expected_cached_token  = -1;     // Token in best cached branch at diverge_token_idx (-1 if none)
    int32_t  actual_prompt_token    = -1;     // Token in prompt at diverge_token_idx (-1 if prompt shorter)
    bool     is_exact_prefix_match  = false;  // True iff entire prompt matched cached prefix
    uint32_t nearest_gdp_ckpt_tok   = 0u;     // Deepest GDP checkpoint <= diverge_token_idx
};

struct HybridRadixCacheStats {
    uint32_t page_size            = 64u;
    uint32_t resident_kv_pages    = 0u;
    uint32_t max_kv_pages         = 0u;
    uint32_t evictable_kv_leaves  = 0u;
    uint32_t pinned_kv_nodes      = 0u;
    uint32_t resident_gdp_slots   = 0u;
    uint32_t max_gdp_slots        = 0u;
    uint32_t pinned_gdp_slots     = 0u;
    uint64_t gdp_pool_used_bytes  = 0ull;
    uint64_t kv_evictions         = 0ull;
    uint64_t gdp_evictions        = 0ull;
    uint64_t lookup_hits          = 0ull;
    uint64_t lookup_misses        = 0ull;
};

// Optional callbacks invoked when physical KV pages or GDP slots are reclaimed.
struct HybridRadixEvictCallbacks {
    std::function<void(int32_t kv_page_id)>  on_evict_kv_page;
    std::function<void(int32_t gdp_slot_id)> on_evict_gdp_slot;
};

// ---------------------------------------------------------------------------
// Unified Hybrid Radix Cache (`HybridRadixCache`)
// ---------------------------------------------------------------------------

class HybridRadixCache {
public:
    explicit HybridRadixCache(HybridRadixCacheConfig cfg = HybridRadixCacheConfig{},
                              HybridRadixEvictCallbacks cbs = HybridRadixEvictCallbacks{})
        : cfg_(std::move(cfg)), cbs_(std::move(cbs)) {
        if (cfg_.page_size == 0u) cfg_.page_size = 64u;
        reset_locked();
    }

    void set_evict_callbacks(HybridRadixEvictCallbacks cbs) {
        std::lock_guard<std::mutex> lk(mu_);
        cbs_ = std::move(cbs);
    }

    const HybridRadixCacheConfig& config() const noexcept { return cfg_; }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        reset_locked();
    }

    // Generate the deterministic checkpoint plan for a prompt:
    //   - Semantic agent boundaries (`[/SYSTEM_PROMPT]`, `[/AVAILABLE_TOOLS]`,
    //     `[/TOOL_RESULTS]`, `[/INST]`, `[/THINK]`)
    //   - Explicit `cache_control` breakpoints (e.g. from Anthropic `/v1/messages`)
    //   - Logarithmic depths (`4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K`)
    std::vector<PlannedGdpCheckpoint> plan_gdp_checkpoints(
        const std::vector<int32_t>& tokens,
        const std::vector<uint32_t>& explicit_breakpoints = {},
        bool pin_system_and_tools = true) const {
        const uint32_t n = static_cast<uint32_t>(tokens.size());
        if (n == 0u) return {};

        std::unordered_map<uint32_t, PlannedGdpCheckpoint> by_pos;
        auto add = [&](uint32_t pos, GdpCheckpointKind kind, bool pin_hint) {
            if (pos == 0u || pos > n) return;
            auto it = by_pos.find(pos);
            if (it == by_pos.end()) {
                by_pos.emplace(pos, PlannedGdpCheckpoint{pos, kind, pin_hint});
            } else {
                if (default_ckpt_priority(kind) > default_ckpt_priority(it->second.kind)) {
                    it->second.kind = kind;
                }
                it->second.pin_hint = it->second.pin_hint || pin_hint;
            }
        };

        const auto& bt = cfg_.boundary_tokens;
        for (uint32_t i = 0u; i < n; ++i) {
            const int32_t tok = tokens[i];
            const uint32_t pos = i + 1u; // inclusive of closing boundary token
            if (tok == bt.system_prompt_end) {
                add(pos, GdpCheckpointKind::SystemPromptEnd, pin_system_and_tools);
            } else if (tok == bt.available_tools_end) {
                add(pos, GdpCheckpointKind::ToolsEnd, pin_system_and_tools);
            } else if (tok == bt.tool_results_end) {
                add(pos, GdpCheckpointKind::ToolResultsEnd, false);
            } else if (tok == bt.inst_end) {
                add(pos, GdpCheckpointKind::InstEnd, false);
            } else if (tok == bt.think_end) {
                add(pos, GdpCheckpointKind::ThinkEnd, false);
            }
        }

        for (uint32_t bp : explicit_breakpoints) {
            add(bp, GdpCheckpointKind::CacheControlBreakpoint, true);
        }

        for (uint32_t depth : cfg_.log_depths) {
            if (depth <= n) {
                add(depth, GdpCheckpointKind::LogarithmicDepth, false);
            }
        }

        std::vector<PlannedGdpCheckpoint> plan;
        plan.reserve(by_pos.size());
        for (auto& kv : by_pos) {
            plan.push_back(kv.second);
        }
        std::sort(plan.begin(), plan.end(),
                  [](const PlannedGdpCheckpoint& a, const PlannedGdpCheckpoint& b) {
                      return a.token_pos < b.token_pos;
                  });
        return plan;
    }

    // Insert all full `page_size`-token pages of `tokens` into the Radix tree.
    // If `provided_kv_page_ids` is non-empty, its elements are used for newly created
    // pages (length must be >= full pages of `tokens`); otherwise physical page IDs
    // are allocated from the internal `[0 .. max_kv_pages - 1]` free pool (evicting
    // unpinned LRU leaves automatically if needed).
    // Provided IDs must be in `[0 .. max_kv_pages - 1]`, unique, and not already
    // owned by another node; invalid provided IDs fail cleanly (return 0 / -1 for
    // `attach_gdp_checkpoint`) without mutating the tree or free list.
    // Returns the deepest RadixNode ID reached (0 if fewer than `page_size` tokens,
    // if provided IDs are invalid, or if KV pool is 100% pinned and cannot evict).
    uint64_t insert_prefix(const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& provided_kv_page_ids = {},
                           std::vector<int32_t>* out_kv_page_ids = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        return insert_prefix_locked(tokens.data(), tokens.size(), provided_kv_page_ids, out_kv_page_ids);
    }

    // Attach (or update) a decoupled GDP checkpoint at `prefix_tokens.size()`.
    // Supports BOTH page-aligned AND mid-page semantic boundaries!
    // Automatically inserts full pages of `prefix_tokens` into the Radix tree,
    // claims a slot from the 256-slot GDP pool (evicting lowest-priority unpinned
    // LRU GDP slot if full), and pins the anchor KV path if `pinned == true`.
    // Returns the assigned `gdp_slot_id` (>= 0), or -1 if allocation failed (e.g.
    // all GDP slots are pinned or KV pool is completely pinned).
    int32_t attach_gdp_checkpoint(const std::vector<int32_t>& prefix_tokens,
                                  GdpCheckpointKind kind = GdpCheckpointKind::Manual,
                                  bool pinned = false,
                                  const std::vector<int32_t>& provided_kv_page_ids = {}) {
        std::lock_guard<std::mutex> lk(mu_);
        return attach_gdp_checkpoint_locked(
            prefix_tokens.data(), prefix_tokens.size(), kind, pinned, provided_kv_page_ids);
    }

    int32_t attach_gdp_checkpoint(const int32_t* prefix_tokens,
                                  size_t prefix_len,
                                  GdpCheckpointKind kind = GdpCheckpointKind::Manual,
                                  bool pinned = false,
                                  const std::vector<int32_t>& provided_kv_page_ids = {}) {
        std::lock_guard<std::mutex> lk(mu_);
        return attach_gdp_checkpoint_locked(
            prefix_tokens, prefix_len, kind, pinned, provided_kv_page_ids);
    }

    // Pin / unpin a Radix tree path `[node_id -> ... -> root]` for an active slot.
    // While pinned (`active_pin_count > 0`), neither `node_id` nor any ancestor can
    // be evicted by LRU pressure.
    bool pin_path(uint64_t node_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (node_id == 0ull || nodes_.find(node_id) == nodes_.end()) return false;
        adjust_path_pin_locked(node_id, +1);
        return true;
    }

    bool unpin_path(uint64_t node_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (node_id == 0ull || nodes_.find(node_id) == nodes_.end()) return false;
        adjust_path_pin_locked(node_id, -1);
        return true;
    }

    // Pin / unpin a semantic GDP checkpoint slot (also pins/unpins its anchor KV path).
    bool set_gdp_slot_pinned(int32_t gdp_slot_id, bool pinned) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = gdp_ckpts_.find(gdp_slot_id);
        if (it == gdp_ckpts_.end()) return false;
        if (it->second.pinned == pinned) return true;
        it->second.pinned = pinned;
        if (it->second.anchor_node_id != 0ull) {
            adjust_path_pin_locked(it->second.anchor_node_id, pinned ? +1 : -1);
        }
        return true;
    }

    // Explicitly evict up to `count` unpinned LRU KV leaf pages.
    // Returns number of KV pages actually evicted.
    uint32_t evict_kv_leaves(uint32_t count) {
        std::lock_guard<std::mutex> lk(mu_);
        uint32_t evicted = 0u;
        while (evicted < count && !evictable_leaves_.empty()) {
            if (!evict_one_kv_leaf_locked()) break;
            ++evicted;
        }
        return evicted;
    }

    // Core HKVR lookup: find longest matched KV pages AND deepest valid GDP
    // checkpoint ancestor for `tokens`.
    //   - `allow_exact_length`: if false, only accepts GDP checkpoints with
    //     `token_pos < tokens.size()` so at least 1 token remains to compute logits.
    //   - Always fills `out_match->matched_kv_pages`, `kv_page_ids`, and
    //     `gap_tokens_to_reprefill`.
    //   - Returns true iff a valid recurrent GDP ancestor (`gdp_slot_id >= 0`) was found.
    bool find_nearest_recurrent_ancestor(const std::vector<int32_t>& tokens,
                                         RecurrentAncestorMatch* out_match,
                                         bool allow_exact_length = true) {
        return find_nearest_recurrent_ancestor(tokens.data(), tokens.size(), out_match, allow_exact_length);
    }

    bool find_nearest_recurrent_ancestor(const int32_t* tokens,
                                         size_t num_tokens,
                                         RecurrentAncestorMatch* out_match,
                                         bool allow_exact_length = true) {
        RecurrentAncestorMatch m{};
        m.gap_tokens_to_reprefill = static_cast<uint32_t>(num_tokens);

        std::lock_guard<std::mutex> lk(mu_);
        if (!tokens || num_tokens == 0u) {
            ++lookup_misses_;
            if (out_match) *out_match = std::move(m);
            return false;
        }

        const uint32_t max_ckpt_tok = allow_exact_length
            ? static_cast<uint32_t>(num_tokens)
            : (num_tokens > 0u ? static_cast<uint32_t>(num_tokens - 1u) : 0u);

        const uint32_t P = cfg_.page_size;
        const uint32_t full_pages = static_cast<uint32_t>(num_tokens / P);

        uint64_t cur_id = 0ull;
        std::vector<uint64_t> matched_path;
        matched_path.reserve(full_pages + 1u);
        matched_path.push_back(0ull);

        auto consider_node_ckpts = [&](uint64_t node_id, uint32_t node_token_end) {
            const auto& node = nodes_.at(node_id);
            for (int32_t slot_id : node.gdp_slots) {
                auto cit = gdp_ckpts_.find(slot_id);
                if (cit == gdp_ckpts_.end()) continue;
                const auto& ck = cit->second;
                if (ck.token_pos == 0u || ck.token_pos > max_ckpt_tok) continue;
                if (ck.token_pos < m.nearest_gdp_ckpt_tok) continue;
                if (ck.token_pos == m.nearest_gdp_ckpt_tok && m.gdp_slot_id >= 0) continue;
                // Verify any mid-page tail tokens beyond node_token_end.
                if (!ck.tail_tokens.empty()) {
                    if (node_token_end + ck.tail_tokens.size() != ck.token_pos) continue;
                    if (std::memcmp(ck.tail_tokens.data(),
                                    tokens + node_token_end,
                                    ck.tail_tokens.size() * sizeof(int32_t)) != 0) {
                        continue;
                    }
                }
                m.nearest_gdp_ckpt_tok = ck.token_pos;
                m.gdp_slot_id          = ck.slot_id;
                m.ckpt_node_id         = node_id;
                m.ckpt_kind            = ck.kind;
            }
        };

        // Check root first (handles short semantic checkpoints < page_size tokens).
        consider_node_ckpts(0ull, 0u);

        for (uint32_t p = 0u; p < full_pages; ++p) {
            const auto& cur = nodes_.at(cur_id);
            const int32_t* page_ptr = tokens + static_cast<size_t>(p) * P;
            const RadixHash128 h = detail_radix::chain_page_hash(cur.chain_hash, page_ptr, P);
            auto it = cur.children.find(h);
            if (it == cur.children.end()) break;

            const uint64_t child_id = it->second;
            const auto& child = nodes_.at(child_id);
            // Exact token verification (0% hash collision false-positive rate!)
            if (child.tokens.size() != P ||
                std::memcmp(child.tokens.data(), page_ptr, P * sizeof(int32_t)) != 0) {
                break;
            }

            cur_id = child_id;
            matched_path.push_back(cur_id);
            m.matched_kv_pages   += 1u;
            m.matched_kv_tokens   = m.matched_kv_pages * P;
            m.deepest_kv_node_id  = cur_id;
            m.kv_page_ids.push_back(child.kv_page_id);
            consider_node_ckpts(cur_id, child.token_end);
        }

        // Touch LRU ticks along matched path and matched GDP checkpoint.
        if (m.matched_kv_pages > 0u) {
            const uint64_t tick = ++lru_clock_;
            for (size_t i = 1u; i < matched_path.size(); ++i) {
                touch_node_locked(matched_path[i], tick);
            }
        }
        if (m.gdp_slot_id >= 0) {
            auto cit = gdp_ckpts_.find(m.gdp_slot_id);
            if (cit != gdp_ckpts_.end()) {
                cit->second.lru_tick = ++lru_clock_;
                cit->second.hit_count += 1ull;
            }
            const uint32_t ckpt_full_pages = m.nearest_gdp_ckpt_tok / P;
            const uint32_t copy_pages = std::min<uint32_t>(ckpt_full_pages, static_cast<uint32_t>(m.kv_page_ids.size()));
            m.ckpt_kv_page_ids.assign(m.kv_page_ids.begin(), m.kv_page_ids.begin() + copy_pages);
            m.gap_tokens_to_reprefill = static_cast<uint32_t>(num_tokens) - m.nearest_gdp_ckpt_tok;
            if (m.matched_kv_tokens > m.nearest_gdp_ckpt_tok) {
                m.kv_reuse_beyond_ckpt_toks = m.matched_kv_tokens - m.nearest_gdp_ckpt_tok;
            }
            ++lookup_hits_;
        } else {
            m.gap_tokens_to_reprefill = static_cast<uint32_t>(num_tokens);
            ++lookup_misses_;
        }

        const bool found_gdp = (m.gdp_slot_id >= 0);
        if (out_match) *out_match = std::move(m);
        return found_gdp;
    }

    // Exact single-token cache-miss forensics (`@cn_siva` style):
    // Returns the exact 0-based token index where `tokens` first diverged from
    // the best cached prefix in the Radix tree (== tokens.size() on full match).
    uint32_t first_diverge_token(const std::vector<int32_t>& tokens,
                                 DivergeForensics* out_info = nullptr) const {
        return first_diverge_token(tokens.data(), tokens.size(), out_info);
    }

    uint32_t first_diverge_token(const int32_t* tokens,
                                 size_t num_tokens,
                                 DivergeForensics* out_info = nullptr) const {
        DivergeForensics info{};
        std::lock_guard<std::mutex> lk(mu_);
        if (!tokens || num_tokens == 0u) {
            info.is_exact_prefix_match = true;
            if (out_info) *out_info = info;
            return 0u;
        }

        const uint32_t P = cfg_.page_size;
        const uint32_t full_pages = static_cast<uint32_t>(num_tokens / P);
        uint64_t cur_id = 0ull;
        uint32_t matched_pages = 0u;
        uint32_t best_gdp_tok = 0u;

        auto track_node_gdp = [&](uint64_t nid, uint32_t node_end) {
            const auto& nd = nodes_.at(nid);
            for (int32_t sid : nd.gdp_slots) {
                auto cit = gdp_ckpts_.find(sid);
                if (cit == gdp_ckpts_.end()) continue;
                const auto& ck = cit->second;
                if (ck.token_pos <= num_tokens && ck.token_pos > best_gdp_tok) {
                    if (ck.tail_tokens.empty() ||
                        (node_end + ck.tail_tokens.size() == ck.token_pos &&
                         std::memcmp(ck.tail_tokens.data(), tokens + node_end,
                                     ck.tail_tokens.size() * sizeof(int32_t)) == 0)) {
                        best_gdp_tok = ck.token_pos;
                    }
                }
            }
        };
        track_node_gdp(0ull, 0u);

        for (uint32_t p = 0u; p < full_pages; ++p) {
            const auto& cur = nodes_.at(cur_id);
            const int32_t* page_ptr = tokens + static_cast<size_t>(p) * P;
            const RadixHash128 h = detail_radix::chain_page_hash(cur.chain_hash, page_ptr, P);
            auto it = cur.children.find(h);
            if (it == cur.children.end()) break;
            const uint64_t child_id = it->second;
            const auto& child = nodes_.at(child_id);
            if (child.tokens.size() != P ||
                std::memcmp(child.tokens.data(), page_ptr, P * sizeof(int32_t)) != 0) {
                break;
            }
            cur_id = child_id;
            ++matched_pages;
            track_node_gdp(cur_id, child.token_end);
        }

        const uint32_t base_tok = matched_pages * P;
        info.matched_full_pages   = matched_pages;
        info.nearest_gdp_ckpt_tok = best_gdp_tok;

        if (base_tok >= num_tokens) {
            info.diverge_token_idx     = static_cast<uint32_t>(num_tokens);
            info.is_exact_prefix_match = true;
            if (out_info) *out_info = info;
            return info.diverge_token_idx;
        }

        // Scan all children AND mid-page checkpoint tails of `cur` to pinpoint
        // the exact single-token divergence offset inside the partial/next page!
        const auto& cur = nodes_.at(cur_id);
        const uint32_t rem = static_cast<uint32_t>(num_tokens - base_tok);
        uint32_t best_extra = 0u;
        int32_t  best_expected = -1;
        bool     found_any_branch = false;

        auto check_candidate_span = [&](const std::vector<int32_t>& cand) {
            if (cand.empty()) return;
            const uint32_t lim = std::min<uint32_t>(rem, static_cast<uint32_t>(cand.size()));
            uint32_t lcp = 0u;
            while (lcp < lim && cand[lcp] == tokens[base_tok + lcp]) {
                ++lcp;
            }
            if (!found_any_branch || lcp > best_extra) {
                found_any_branch = true;
                best_extra = lcp;
                best_expected = (lcp < cand.size()) ? cand[lcp] : -1;
            }
        };

        for (const auto& kv : cur.children) {
            const auto& child = nodes_.at(kv.second);
            check_candidate_span(child.tokens);
        }
        for (int32_t sid : cur.gdp_slots) {
            auto cit = gdp_ckpts_.find(sid);
            if (cit != gdp_ckpts_.end()) {
                check_candidate_span(cit->second.tail_tokens);
            }
        }

        info.diverge_token_idx     = base_tok + best_extra;
        info.expected_cached_token = best_expected;
        info.actual_prompt_token   = (info.diverge_token_idx < num_tokens)
                                         ? tokens[info.diverge_token_idx]
                                         : -1;
        info.is_exact_prefix_match = (info.diverge_token_idx == num_tokens);
        if (out_info) *out_info = info;
        return info.diverge_token_idx;
    }

    // Diagnostic helper: query parent-child refcount of a RadixNode.
    // Returns `active_pin_count + children.size()`, or 0 if node not found.
    uint32_t node_refcount(uint64_t node_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = nodes_.find(node_id);
        if (it == nodes_.end()) return 0u;
        return it->second.active_pin_count + static_cast<uint32_t>(it->second.children.size());
    }

    bool has_node(uint64_t node_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        return nodes_.find(node_id) != nodes_.end();
    }

    bool has_gdp_slot(int32_t slot_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        return gdp_ckpts_.find(slot_id) != gdp_ckpts_.end();
    }

    HybridRadixCacheStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        HybridRadixCacheStats s{};
        s.page_size           = cfg_.page_size;
        s.resident_kv_pages   = static_cast<uint32_t>(nodes_.size() > 0u ? nodes_.size() - 1u : 0u);
        s.max_kv_pages        = cfg_.max_kv_pages;
        s.evictable_kv_leaves = static_cast<uint32_t>(evictable_leaves_.size());
        for (const auto& kv : nodes_) {
            if (kv.first != 0ull && kv.second.active_pin_count > 0u) ++s.pinned_kv_nodes;
        }
        s.resident_gdp_slots  = static_cast<uint32_t>(gdp_ckpts_.size());
        s.max_gdp_slots       = cfg_.max_gdp_slots;
        for (const auto& kv : gdp_ckpts_) {
            if (kv.second.pinned) ++s.pinned_gdp_slots;
        }
        s.gdp_pool_used_bytes = static_cast<uint64_t>(gdp_ckpts_.size()) * cfg_.gdp_slot_bytes;
        s.kv_evictions        = kv_evictions_;
        s.gdp_evictions       = gdp_evictions_;
        s.lookup_hits         = lookup_hits_;
        s.lookup_misses       = lookup_misses_;
        return s;
    }

private:
    struct RadixNode {
        uint64_t                                                    node_id          = 0ull;
        uint64_t                                                    parent_id        = 0ull;
        RadixHash128                                                chain_hash{};
        uint32_t                                                    depth_pages      = 0u;
        uint32_t                                                    token_end        = 0u;
        int32_t                                                     kv_page_id       = -1;
        uint32_t                                                    active_pin_count = 0u;
        uint64_t                                                    lru_tick         = 0ull;
        bool                                                        in_evict_set     = false;
        std::vector<int32_t>                                        tokens;
        std::unordered_map<RadixHash128, uint64_t, RadixHash128Hasher> children;
        std::vector<int32_t>                                        gdp_slots;

        bool is_evictable_leaf() const noexcept {
            return node_id != 0ull && active_pin_count == 0u && children.empty();
        }
    };

    struct GdpCheckpoint {
        int32_t              slot_id        = -1;
        uint64_t             anchor_node_id = 0ull;
        uint32_t             token_pos      = 0u;
        GdpCheckpointKind    kind           = GdpCheckpointKind::Manual;
        uint8_t              priority       = 0u;
        bool                 pinned         = false;
        uint64_t             lru_tick       = 0ull;
        uint64_t             hit_count      = 0ull;
        std::vector<int32_t> tail_tokens;
    };

    void reset_locked() {
        nodes_.clear();
        evictable_leaves_.clear();
        gdp_ckpts_.clear();
        free_kv_pages_.clear();
        free_gdp_slots_.clear();
        kv_page_owned_.assign(cfg_.max_kv_pages, 0u);
        next_node_id_  = 1ull;
        lru_clock_     = 1ull;
        kv_evictions_  = 0ull;
        gdp_evictions_ = 0ull;
        lookup_hits_   = 0ull;
        lookup_misses_ = 0ull;

        RadixNode root{};
        root.node_id    = 0ull;
        root.parent_id  = 0ull;
        root.chain_hash = detail_radix::seed_root_hash(cfg_.model_id, cfg_.page_size);
        nodes_.emplace(0ull, std::move(root));

        free_kv_pages_.reserve(cfg_.max_kv_pages);
        for (int32_t id = static_cast<int32_t>(cfg_.max_kv_pages) - 1; id >= 0; --id) {
            free_kv_pages_.push_back(id);
        }
        free_gdp_slots_.reserve(cfg_.max_gdp_slots);
        for (int32_t id = static_cast<int32_t>(cfg_.max_gdp_slots) - 1; id >= 0; --id) {
            free_gdp_slots_.push_back(id);
        }
    }

    void update_evict_membership_locked(RadixNode& nd) {
        const bool should_be_in = nd.is_evictable_leaf();
        if (should_be_in && !nd.in_evict_set) {
            evictable_leaves_.emplace(nd.lru_tick, nd.node_id);
            nd.in_evict_set = true;
        } else if (!should_be_in && nd.in_evict_set) {
            evictable_leaves_.erase(std::make_pair(nd.lru_tick, nd.node_id));
            nd.in_evict_set = false;
        }
    }

    void touch_node_locked(uint64_t node_id, uint64_t tick) {
        auto it = nodes_.find(node_id);
        if (it == nodes_.end() || node_id == 0ull) return;
        RadixNode& nd = it->second;
        if (nd.in_evict_set) {
            evictable_leaves_.erase(std::make_pair(nd.lru_tick, nd.node_id));
            nd.lru_tick = tick;
            evictable_leaves_.emplace(nd.lru_tick, nd.node_id);
        } else {
            nd.lru_tick = tick;
        }
    }

    void adjust_path_pin_locked(uint64_t node_id, int delta) {
        uint64_t cur = node_id;
        while (cur != 0ull) {
            auto it = nodes_.find(cur);
            if (it == nodes_.end()) break;
            RadixNode& nd = it->second;
            if (delta > 0) {
                nd.active_pin_count += static_cast<uint32_t>(delta);
            } else {
                const uint32_t dec = static_cast<uint32_t>(-delta);
                nd.active_pin_count = (nd.active_pin_count >= dec) ? (nd.active_pin_count - dec) : 0u;
            }
            update_evict_membership_locked(nd);
            cur = nd.parent_id;
        }
    }

    void detach_gdp_slot_locked(int32_t slot_id, bool invoke_cb) {
        auto it = gdp_ckpts_.find(slot_id);
        if (it == gdp_ckpts_.end()) return;
        const uint64_t anchor = it->second.anchor_node_id;
        const bool was_pinned = it->second.pinned;
        if (was_pinned && anchor != 0ull) {
            adjust_path_pin_locked(anchor, -1);
        }
        auto nit = nodes_.find(anchor);
        if (nit != nodes_.end()) {
            auto& slots = nit->second.gdp_slots;
            slots.erase(std::remove(slots.begin(), slots.end(), slot_id), slots.end());
        }
        gdp_ckpts_.erase(it);
        free_gdp_slots_.push_back(slot_id);
        if (invoke_cb && cbs_.on_evict_gdp_slot) {
            cbs_.on_evict_gdp_slot(slot_id);
        }
    }

    bool evict_one_kv_leaf_locked() {
        if (evictable_leaves_.empty()) return false;
        const auto victim_pair = *evictable_leaves_.begin();
        evictable_leaves_.erase(evictable_leaves_.begin());
        const uint64_t victim_id = victim_pair.second;

        auto vit = nodes_.find(victim_id);
        if (vit == nodes_.end()) return false;
        RadixNode victim = std::move(vit->second);
        nodes_.erase(vit);

        // Recycle any unpinned GDP checkpoints anchored on this leaf so no dangling slots remain.
        for (int32_t sid : victim.gdp_slots) {
            auto cit = gdp_ckpts_.find(sid);
            if (cit != gdp_ckpts_.end()) {
                gdp_ckpts_.erase(cit);
                free_gdp_slots_.push_back(sid);
                ++gdp_evictions_;
                if (cbs_.on_evict_gdp_slot) cbs_.on_evict_gdp_slot(sid);
            }
        }

        // Remove from parent and potentially promote parent to evictable leaf.
        auto pit = nodes_.find(victim.parent_id);
        if (pit != nodes_.end()) {
            pit->second.children.erase(victim.chain_hash);
            update_evict_membership_locked(pit->second);
        }

        if (victim.kv_page_id >= 0) {
            const size_t kv_idx = static_cast<size_t>(victim.kv_page_id);
            if (kv_idx < kv_page_owned_.size() && kv_page_owned_[kv_idx] != 0u) {
                kv_page_owned_[kv_idx] = 0u;
                free_kv_pages_.push_back(victim.kv_page_id);
            }
            if (cbs_.on_evict_kv_page) cbs_.on_evict_kv_page(victim.kv_page_id);
        }
        ++kv_evictions_;
        return true;
    }

    int32_t alloc_gdp_slot_locked() {
        if (!free_gdp_slots_.empty()) {
            const int32_t sid = free_gdp_slots_.back();
            free_gdp_slots_.pop_back();
            return sid;
        }
        // Evict lowest-priority, unpinned, least-recently-used GDP checkpoint.
        // Evicting a GDP checkpoint NEVER evicts KV pages (decoupled pools!).
        int32_t victim_slot = -1;
        uint8_t victim_prio = 255u;
        uint64_t victim_tick = std::numeric_limits<uint64_t>::max();
        for (const auto& kv : gdp_ckpts_) {
            const auto& ck = kv.second;
            if (ck.pinned) continue;
            const bool better_victim =
                (victim_slot < 0) ||
                (ck.priority < victim_prio) ||
                (ck.priority == victim_prio && ck.lru_tick < victim_tick);
            if (better_victim) {
                victim_slot = ck.slot_id;
                victim_prio = ck.priority;
                victim_tick = ck.lru_tick;
            }
        }
        if (victim_slot < 0) return -1; // All GDP slots are pinned!
        detach_gdp_slot_locked(victim_slot, /*invoke_cb=*/true);
        ++gdp_evictions_;
        const int32_t sid = free_gdp_slots_.back();
        free_gdp_slots_.pop_back();
        return sid;
    }

    bool validate_provided_kv_page_ids_locked(
        const int32_t* tokens,
        uint32_t full_pages,
        const std::vector<int32_t>& provided_kv_page_ids,
        bool* out_has_provided) const {
        const bool has_provided = !provided_kv_page_ids.empty();
        if (out_has_provided) *out_has_provided = has_provided;
        if (!has_provided) return true;
        if (provided_kv_page_ids.size() < full_pages) return false;
        if (full_pages == 0u) return true;

        std::unordered_map<int32_t, uint8_t> seen;
        seen.reserve(full_pages);
        for (uint32_t p = 0u; p < full_pages; ++p) {
            const int32_t id = provided_kv_page_ids[p];
            if (id < 0 || static_cast<uint32_t>(id) >= cfg_.max_kv_pages) return false;
            if (!seen.emplace(id, 1u).second) return false;
        }

        const uint32_t P = cfg_.page_size;
        uint64_t scan_id = 0ull;
        bool still_matching = true;
        for (uint32_t p = 0u; p < full_pages; ++p) {
            const int32_t* page_ptr = tokens + static_cast<size_t>(p) * P;
            bool matched = false;
            if (still_matching) {
                const auto& cur = nodes_.at(scan_id);
                const RadixHash128 h = detail_radix::chain_page_hash(cur.chain_hash, page_ptr, P);
                auto cit = cur.children.find(h);
                if (cit != cur.children.end()) {
                    const auto& child = nodes_.at(cit->second);
                    if (child.tokens.size() == P &&
                        std::memcmp(child.tokens.data(), page_ptr, P * sizeof(int32_t)) == 0) {
                        scan_id = cit->second;
                        matched = true;
                    }
                }
            }
            if (!matched) {
                still_matching = false;
                const int32_t id = provided_kv_page_ids[p];
                if (kv_page_owned_[static_cast<size_t>(id)] != 0u) return false;
            }
        }
        return true;
    }

    uint64_t insert_prefix_locked(const int32_t* tokens,
                                  size_t num_tokens,
                                  const std::vector<int32_t>& provided_kv_page_ids,
                                  std::vector<int32_t>* out_kv_page_ids) {
        if (out_kv_page_ids) out_kv_page_ids->clear();
        if (!tokens || num_tokens == 0u) return 0ull;

        const uint32_t P = cfg_.page_size;
        const uint32_t full_pages = static_cast<uint32_t>(num_tokens / P);
        if (out_kv_page_ids) out_kv_page_ids->reserve(full_pages);

        bool has_provided = false;
        if (!validate_provided_kv_page_ids_locked(
                tokens, full_pages, provided_kv_page_ids, &has_provided)) {
            return 0ull;
        }

        uint64_t cur_id = 0ull;
        const uint64_t tick = ++lru_clock_;

        // Temporarily pin the growing ancestor chain so inserting a deep prefix
        // never evicts its own freshly-created ancestor pages under tight budgets.
        uint64_t temp_pinned_tip = 0ull;

        for (uint32_t p = 0u; p < full_pages; ++p) {
            const int32_t* page_ptr = tokens + static_cast<size_t>(p) * P;
            const RadixHash128 h = detail_radix::chain_page_hash(nodes_.at(cur_id).chain_hash, page_ptr, P);

            auto cit = nodes_.at(cur_id).children.find(h);
            if (cit != nodes_.at(cur_id).children.end()) {
                const uint64_t next_id = cit->second;
                auto& child = nodes_.at(next_id);
                if (child.tokens.size() == P &&
                    std::memcmp(child.tokens.data(), page_ptr, P * sizeof(int32_t)) == 0) {
                    touch_node_locked(next_id, tick);
                    cur_id = next_id;
                    if (out_kv_page_ids) out_kv_page_ids->push_back(child.kv_page_id);
                    continue;
                }
            }

            // Need a new KV page node.
            if (temp_pinned_tip != cur_id && cur_id != 0ull) {
                if (temp_pinned_tip != 0ull) adjust_path_pin_locked(temp_pinned_tip, -1);
                adjust_path_pin_locked(cur_id, +1);
                temp_pinned_tip = cur_id;
            }

            while (nodes_.size() - 1u >= cfg_.max_kv_pages) {
                if (!evict_one_kv_leaf_locked()) {
                    if (temp_pinned_tip != 0ull) adjust_path_pin_locked(temp_pinned_tip, -1);
                    return cur_id;
                }
            }

            int32_t kv_id = -1;
            if (has_provided) {
                kv_id = provided_kv_page_ids[p];
                // Consume the caller-provided page from the internal free pool. The
                // pre-validation above guarantees the ID is valid, unique and free.
                auto fit = std::find(free_kv_pages_.begin(), free_kv_pages_.end(), kv_id);
                if (fit != free_kv_pages_.end()) {
                    *fit = free_kv_pages_.back();
                    free_kv_pages_.pop_back();
                }
                kv_page_owned_[static_cast<size_t>(kv_id)] = 1u;
            } else {
                if (free_kv_pages_.empty()) {
                    if (!evict_one_kv_leaf_locked() || free_kv_pages_.empty()) {
                        if (temp_pinned_tip != 0ull) adjust_path_pin_locked(temp_pinned_tip, -1);
                        return cur_id;
                    }
                }
                kv_id = free_kv_pages_.back();
                free_kv_pages_.pop_back();
                if (static_cast<size_t>(kv_id) < kv_page_owned_.size()) {
                    kv_page_owned_[static_cast<size_t>(kv_id)] = 1u;
                }
            }

            const uint64_t new_id = next_node_id_++;
            RadixNode nd{};
            nd.node_id     = new_id;
            nd.parent_id   = cur_id;
            nd.chain_hash  = h;
            nd.depth_pages = p + 1u;
            nd.token_end   = (p + 1u) * P;
            nd.kv_page_id  = kv_id;
            nd.lru_tick    = tick;
            nd.tokens.assign(page_ptr, page_ptr + P);

            // Attach to parent (parent is no longer an evictable leaf!).
            auto& parent = nodes_.at(cur_id);
            parent.children.emplace(h, new_id);
            update_evict_membership_locked(parent);

            auto ins = nodes_.emplace(new_id, std::move(nd));
            update_evict_membership_locked(ins.first->second);

            cur_id = new_id;
            if (out_kv_page_ids) out_kv_page_ids->push_back(kv_id);
        }

        if (temp_pinned_tip != 0ull) {
            adjust_path_pin_locked(temp_pinned_tip, -1);
        }
        return cur_id;
    }

    int32_t attach_gdp_checkpoint_locked(const int32_t* prefix_tokens,
                                         size_t prefix_len,
                                         GdpCheckpointKind kind,
                                         bool pinned,
                                         const std::vector<int32_t>& provided_kv_page_ids) {
        if (!prefix_tokens || prefix_len == 0u || cfg_.max_gdp_slots == 0u) return -1;

        const uint32_t P = cfg_.page_size;
        const uint32_t full_pages = static_cast<uint32_t>(prefix_len / P);
        if (!validate_provided_kv_page_ids_locked(
                prefix_tokens, full_pages, provided_kv_page_ids, nullptr)) {
            return -1;
        }
        const uint64_t anchor_id = insert_prefix_locked(prefix_tokens, prefix_len, provided_kv_page_ids, nullptr);
        const auto& anchor = nodes_.at(anchor_id);
        // If KV pool was completely pinned and couldn't accommodate all full pages, fail cleanly.
        if (anchor.depth_pages < full_pages) return -1;

        const uint32_t tail_start = anchor.token_end;
        const uint32_t tail_len   = static_cast<uint32_t>(prefix_len) - tail_start;

        // Deduplicate: if an identical checkpoint already exists at this anchor & exact tail, upgrade/touch it!
        for (int32_t existing_sid : anchor.gdp_slots) {
            auto cit = gdp_ckpts_.find(existing_sid);
            if (cit == gdp_ckpts_.end()) continue;
            auto& ck = cit->second;
            if (ck.token_pos != static_cast<uint32_t>(prefix_len)) continue;
            if (ck.tail_tokens.size() != tail_len) continue;
            if (tail_len > 0u &&
                std::memcmp(ck.tail_tokens.data(), prefix_tokens + tail_start, tail_len * sizeof(int32_t)) != 0) {
                continue;
            }
            const uint8_t new_prio = default_ckpt_priority(kind);
            if (new_prio > ck.priority) {
                ck.kind     = kind;
                ck.priority = new_prio;
            }
            if (pinned && !ck.pinned) {
                ck.pinned = true;
                if (anchor_id != 0ull) adjust_path_pin_locked(anchor_id, +1);
            }
            ck.lru_tick = ++lru_clock_;
            return existing_sid;
        }

        const int32_t sid = alloc_gdp_slot_locked();
        if (sid < 0) return -1;

        GdpCheckpoint ck{};
        ck.slot_id        = sid;
        ck.anchor_node_id = anchor_id;
        ck.token_pos      = static_cast<uint32_t>(prefix_len);
        ck.kind           = kind;
        ck.priority       = default_ckpt_priority(kind);
        ck.pinned         = pinned;
        ck.lru_tick       = ++lru_clock_;
        if (tail_len > 0u) {
            ck.tail_tokens.assign(prefix_tokens + tail_start, prefix_tokens + prefix_len);
        }

        nodes_.at(anchor_id).gdp_slots.push_back(sid);
        gdp_ckpts_.emplace(sid, std::move(ck));
        if (pinned && anchor_id != 0ull) {
            adjust_path_pin_locked(anchor_id, +1);
        }
        return sid;
    }

    HybridRadixCacheConfig    cfg_;
    HybridRadixEvictCallbacks cbs_;

    mutable std::mutex mu_;
    std::unordered_map<uint64_t, RadixNode> nodes_;
    std::set<std::pair<uint64_t, uint64_t>> evictable_leaves_; // (lru_tick, node_id)
    std::unordered_map<int32_t, GdpCheckpoint> gdp_ckpts_;
    std::vector<int32_t> free_kv_pages_;
    std::vector<int32_t> free_gdp_slots_;
    std::vector<uint8_t> kv_page_owned_;

    uint64_t next_node_id_  = 1ull;
    uint64_t lru_clock_     = 1ull;
    uint64_t kv_evictions_  = 0ull;
    uint64_t gdp_evictions_ = 0ull;
    uint64_t lookup_hits_   = 0ull;
    uint64_t lookup_misses_ = 0ull;
};

} // namespace chonk
