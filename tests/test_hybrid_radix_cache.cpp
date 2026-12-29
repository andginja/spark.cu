#include "../src/hybrid_radix_cache.hpp"
#include "../src/kv_disk_store.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

using namespace chonk;

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                             \
        }                                                                         \
    } while (0)

static std::vector<int32_t> make_seq(size_t len, int32_t seed_base) {
    std::vector<int32_t> v(len);
    for (size_t i = 0; i < len; ++i) {
        v[i] = seed_base + static_cast<int32_t>((i * 2654435761u) % 100000u) + 100;
    }
    return v;
}

static int test_branching_multi_agent_and_refcount_eviction() {
    HybridRadixCacheConfig cfg;
    cfg.page_size     = 64u;
    cfg.max_kv_pages  = 24u; // tight KV budget to exercise LRU leaf eviction
    cfg.max_gdp_slots = 16u;

    std::vector<int32_t> evicted_kv_ids;
    std::vector<int32_t> evicted_gdp_ids;
    HybridRadixEvictCallbacks cbs;
    cbs.on_evict_kv_page  = [&](int32_t id) { evicted_kv_ids.push_back(id); };
    cbs.on_evict_gdp_slot = [&](int32_t id) { evicted_gdp_ids.push_back(id); };

    HybridRadixCache cache(cfg, cbs);

    // Shared root: system prompt + tools + repo summary = 8 pages (512 tokens)
    std::vector<int32_t> shared_root = make_seq(512, 1000);
    std::vector<int32_t> root_pages;
    const uint64_t root_tip = cache.insert_prefix(shared_root, {}, &root_pages);
    CHECK(root_tip != 0ull);
    CHECK(root_pages.size() == 8u);

    // Attach pinned semantic checkpoint at end of shared root (token 512)
    const int32_t root_gdp_slot = cache.attach_gdp_checkpoint(
        shared_root, GdpCheckpointKind::ToolsEnd, /*pinned=*/true);
    CHECK(root_gdp_slot >= 0);

    // Agent A branches from shared_root with 6 unique pages (384 tokens -> total 14 pages)
    std::vector<int32_t> agent_a = shared_root;
    auto a_tail = make_seq(384, 20000);
    agent_a.insert(agent_a.end(), a_tail.begin(), a_tail.end());
    std::vector<int32_t> a_pages;
    const uint64_t a_tip = cache.insert_prefix(agent_a, {}, &a_pages);
    CHECK(a_pages.size() == 14u);
    // Shared trunk pages must be IDENTICAL physical page IDs (zero-copy sharing!)
    for (size_t i = 0; i < 8u; ++i) {
        CHECK(a_pages[i] == root_pages[i]);
    }
    const int32_t a_gdp = cache.attach_gdp_checkpoint(agent_a, GdpCheckpointKind::ToolResultsEnd, false);
    CHECK(a_gdp >= 0 && a_gdp != root_gdp_slot);

    // Agent B branches from shared_root with 6 unique pages (total resident = 8 + 6 + 6 = 20 <= 24)
    std::vector<int32_t> agent_b = shared_root;
    auto b_tail = make_seq(384, 50000);
    agent_b.insert(agent_b.end(), b_tail.begin(), b_tail.end());
    std::vector<int32_t> b_pages;
    const uint64_t b_tip = cache.insert_prefix(agent_b, {}, &b_pages);
    CHECK(b_pages.size() == 14u);
    for (size_t i = 0; i < 8u; ++i) {
        CHECK(b_pages[i] == root_pages[i]);
    }
    for (size_t i = 8u; i < 14u; ++i) {
        CHECK(b_pages[i] != a_pages[i]);
    }

    // Shared root tip has 2 child branches + 1 pinned GDP checkpoint -> refcount == 3
    CHECK(cache.node_refcount(root_tip) == 3u);

    // Pin Agent A's active decoding slot, then insert Agent C (8 unique pages) to trigger eviction!
    // Total needed = 20 + 8 = 28 > max_kv_pages(24) -> MUST evict 4 leaves from unpinned Agent B,
    // NEVER from pinned Agent A and NEVER from shared_root!
    CHECK(cache.pin_path(a_tip));
    std::vector<int32_t> agent_c = shared_root;
    auto c_tail = make_seq(512, 80000);
    agent_c.insert(agent_c.end(), c_tail.begin(), c_tail.end());
    std::vector<int32_t> c_pages;
    const uint64_t c_tip = cache.insert_prefix(agent_c, {}, &c_pages);
    CHECK(c_tip != 0ull);
    CHECK(c_pages.size() == 16u);
    CHECK(evicted_kv_ids.size() == 4u);

    // Verify Agent A is 100% intact and shared_root is 100% intact!
    RecurrentAncestorMatch ma{};
    CHECK(cache.find_nearest_recurrent_ancestor(agent_a, &ma));
    CHECK(ma.matched_kv_pages == 14u);
    CHECK(ma.gdp_slot_id == a_gdp);
    CHECK(ma.nearest_gdp_ckpt_tok == 896u);
    CHECK(ma.gap_tokens_to_reprefill == 0u);

    // Agent B lost 4 leaves (14 - 4 = 10 pages remain), falls back to shared_root GDP checkpoint!
    RecurrentAncestorMatch mb{};
    CHECK(cache.find_nearest_recurrent_ancestor(agent_b, &mb));
    CHECK(mb.matched_kv_pages == 10u);
    CHECK(mb.gdp_slot_id == root_gdp_slot);
    CHECK(mb.nearest_gdp_ckpt_tok == 512u);
    CHECK(mb.gap_tokens_to_reprefill == 384u);

    // Evict everything evictable: shared_root (pinned) and Agent A (pinned) MUST survive!
    (void)b_tip;
    cache.evict_kv_leaves(100u);
    CHECK(cache.has_node(root_tip));
    CHECK(cache.has_node(a_tip));
    CHECK(cache.has_gdp_slot(root_gdp_slot));

    // Unpin Agent A -> its 6 unique leaves become evictable, while shared_root stays pinned!
    CHECK(cache.unpin_path(a_tip));
    const uint32_t ev_a = cache.evict_kv_leaves(100u);
    CHECK(ev_a == 6u);
    CHECK(!cache.has_node(a_tip));
    CHECK(cache.has_node(root_tip));
    CHECK(cache.stats().resident_kv_pages == 8u);

    // Unpin shared_root GDP slot -> now all 8 root pages can be evicted cleanly!
    CHECK(cache.set_gdp_slot_pinned(root_gdp_slot, false));
    const uint32_t ev_root = cache.evict_kv_leaves(100u);
    CHECK(ev_root == 8u);
    CHECK(cache.stats().resident_kv_pages == 0u);
    CHECK(cache.stats().resident_gdp_slots == 0u);

    std::printf("[PASS] branching multi-agent repos + parent-child refcount eviction safety\n");
    return 0;
}

static int test_120k_nearest_recurrent_ancestor_and_semantic_plan() {
    HybridRadixCacheConfig cfg;
    cfg.page_size     = 64u;
    cfg.max_kv_pages  = 4096u;
    cfg.max_gdp_slots = 256u;
    HybridRadixCache cache(cfg);

    // Build a realistic 120K-token prompt (122,880 tokens = 1920 pages) with semantic boundaries
    // and a 116K checkpoint (118,784 tokens = 1856 pages) so gap = exact 4K (4096 tokens)!
    constexpr uint32_t k116K = 116u * 1024u; // 118,784
    constexpr uint32_t k120K = 120u * 1024u; // 122,880
    std::vector<int32_t> prompt = make_seq(k120K, 777);

    // Embed Mistral v15 semantic boundary tokens at realistic mid-page & aligned offsets
    prompt[1422]  = 18; // [/SYSTEM_PROMPT] -> boundary at 1423 (mid-page!)
    prompt[3199]  = 6;  // [/AVAILABLE_TOOLS] -> boundary at 3200 (exact 50 pages)
    prompt[12050] = 8;  // [/TOOL_RESULTS] -> boundary at 12051 (mid-page!)
    prompt[25000] = 4;  // [/INST] -> boundary at 25001
    prompt[28500] = 35; // [/THINK] -> boundary at 28501

    // Plan checkpoints with an Anthropic cache_control breakpoint at 116K!
    auto plan = cache.plan_gdp_checkpoints(prompt, /*explicit_breakpoints=*/{k116K});
    auto has_plan_pos = [&](uint32_t pos, GdpCheckpointKind kind) -> bool {
        for (const auto& p : plan) {
            if (p.token_pos == pos && p.kind == kind) return true;
        }
        return false;
    };
    CHECK(has_plan_pos(1423u,  GdpCheckpointKind::SystemPromptEnd));
    CHECK(has_plan_pos(3200u,  GdpCheckpointKind::ToolsEnd));
    CHECK(has_plan_pos(12051u, GdpCheckpointKind::ToolResultsEnd));
    CHECK(has_plan_pos(25001u, GdpCheckpointKind::InstEnd));
    CHECK(has_plan_pos(28501u, GdpCheckpointKind::ThinkEnd));
    CHECK(has_plan_pos(4096u,  GdpCheckpointKind::LogarithmicDepth));
    CHECK(has_plan_pos(8192u,  GdpCheckpointKind::LogarithmicDepth));
    CHECK(has_plan_pos(16384u, GdpCheckpointKind::LogarithmicDepth));
    CHECK(has_plan_pos(32768u, GdpCheckpointKind::LogarithmicDepth));
    CHECK(has_plan_pos(65536u, GdpCheckpointKind::LogarithmicDepth));
    CHECK(has_plan_pos(k116K,  GdpCheckpointKind::CacheControlBreakpoint));

    // Populate KV + GDP checkpoints up to 116K (simulating Turn 1 completing at 116K)
    int32_t slot_116k = -1;
    int32_t slot_sys  = -1;
    for (const auto& cp : plan) {
        if (cp.token_pos > k116K) break;
        const int32_t sid = cache.attach_gdp_checkpoint(
            prompt.data(), cp.token_pos, cp.kind, cp.pin_hint);
        CHECK(sid >= 0);
        if (cp.token_pos == k116K) slot_116k = sid;
        if (cp.token_pos == 1423u) slot_sys  = sid;
    }
    CHECK(slot_116k >= 0 && slot_sys >= 0);

    // Turn 2 arrives with full 120K prompt (116K cached + 4K new tokens):
    RecurrentAncestorMatch m{};
    CHECK(cache.find_nearest_recurrent_ancestor(prompt, &m));
    CHECK(m.matched_kv_pages == k116K / 64u);
    CHECK(m.nearest_gdp_ckpt_tok == k116K);
    CHECK(m.gdp_slot_id == slot_116k);
    CHECK(m.gap_tokens_to_reprefill == 4u * 1024u); // Exact 4K gap!
    CHECK(m.ckpt_kind == GdpCheckpointKind::CacheControlBreakpoint);
    CHECK(m.kv_page_ids.size() == k116K / 64u);

    // Query with allow_exact_length = false on exact 116K prefix -> must step back to 64K ancestor!
    RecurrentAncestorMatch m_strict{};
    CHECK(cache.find_nearest_recurrent_ancestor(prompt.data(), k116K, &m_strict, /*allow_exact_length=*/false));
    CHECK(m_strict.nearest_gdp_ckpt_tok == 65536u);
    CHECK(m_strict.gap_tokens_to_reprefill == k116K - 65536u);

    // Verify mid-page semantic checkpoint recovery (prompt diverges at token 1450 > 1423 [/SYSTEM_PROMPT]):
    std::vector<int32_t> diverged_after_sys(prompt.begin(), prompt.begin() + 2048);
    diverged_after_sys[1450] ^= 0x12345;
    RecurrentAncestorMatch m_sys{};
    CHECK(cache.find_nearest_recurrent_ancestor(diverged_after_sys, &m_sys));
    CHECK(m_sys.nearest_gdp_ckpt_tok == 1423u);
    CHECK(m_sys.gdp_slot_id == slot_sys);
    CHECK(m_sys.gap_tokens_to_reprefill == 2048u - 1423u);

    std::printf("[PASS] 120K prompt -> 116K GDP restore (4K gap) + semantic/logarithmic checkpoint plan\n");
    return 0;
}

static int test_first_diverge_token_forensics() {
    HybridRadixCacheConfig cfg;
    cfg.page_size     = 64u;
    cfg.max_kv_pages  = 512u;
    cfg.max_gdp_slots = 32u;
    HybridRadixCache cache(cfg);

    // Cache two branches sharing 64 pages (4096 tokens):
    //   Branch 1: 80 pages (5120 tokens)
    //   Branch 2: 80 pages (diverges at token 4096)
    std::vector<int32_t> b1 = make_seq(5120, 100);
    std::vector<int32_t> b2 = b1;
    for (size_t i = 4096; i < b2.size(); ++i) b2[i] += 50000;
    CHECK(cache.insert_prefix(b1) != 0ull);
    CHECK(cache.insert_prefix(b2) != 0ull);
    CHECK(cache.attach_gdp_checkpoint(b1.data(), 4096u, GdpCheckpointKind::LogarithmicDepth, false) >= 0);

    // Case 1: Exact match -> returns tokens.size()
    {
        DivergeForensics f{};
        const uint32_t idx = cache.first_diverge_token(b1, &f);
        CHECK(idx == 5120u);
        CHECK(f.is_exact_prefix_match);
        CHECK(f.matched_full_pages == 80u);
    }

    // Case 2: Mid-page mutation at exact token 4113 (inside page 64 of Branch 1!)
    {
        std::vector<int32_t> q = b1;
        const int32_t expected_tok = q[4113];
        q[4113] = 999999;
        DivergeForensics f{};
        const uint32_t idx = cache.first_diverge_token(q, &f);
        CHECK(idx == 4113u);
        CHECK(!f.is_exact_prefix_match);
        CHECK(f.matched_full_pages == 64u);
        CHECK(f.expected_cached_token == expected_tok);
        CHECK(f.actual_prompt_token == 999999);
        CHECK(f.nearest_gdp_ckpt_tok == 4096u);
    }

    // Case 3: Page-0 mutation at token 5 (e.g. dynamic timestamp injected into system prompt!)
    {
        std::vector<int32_t> q = b1;
        const int32_t expected_tok = q[5];
        q[5] = 888888;
        DivergeForensics f{};
        const uint32_t idx = cache.first_diverge_token(q, &f);
        CHECK(idx == 5u);
        CHECK(f.matched_full_pages == 0u);
        CHECK(f.expected_cached_token == expected_tok);
        CHECK(f.actual_prompt_token == 888888);
    }

    std::printf("[PASS] first_diverge_token single-token forensics (page 0, mid-page 4113, exact match)\n");
    return 0;
}

static int test_decoupled_gdp_pool_eviction_and_pinning() {
    HybridRadixCacheConfig cfg;
    cfg.page_size     = 64u;
    cfg.max_kv_pages  = 256u;
    cfg.max_gdp_slots = 4u; // Small GDP pool to verify decoupled priority/LRU eviction!
    HybridRadixCache cache(cfg);

    std::vector<int32_t> seq = make_seq(64 * 20, 3000);
    CHECK(cache.insert_prefix(seq) != 0ull);

    // Slot 0: Pinned SystemPromptEnd at 128
    const int32_t s_sys = cache.attach_gdp_checkpoint(seq.data(), 128u, GdpCheckpointKind::SystemPromptEnd, /*pinned=*/true);
    // Slot 1: Unpinned LogarithmicDepth (prio 40) at 256
    const int32_t s_log1 = cache.attach_gdp_checkpoint(seq.data(), 256u, GdpCheckpointKind::LogarithmicDepth, false);
    // Slot 2: Unpinned ToolsEnd (prio 80) at 384
    const int32_t s_tools = cache.attach_gdp_checkpoint(seq.data(), 384u, GdpCheckpointKind::ToolsEnd, false);
    // Slot 3: Unpinned LogarithmicDepth (prio 40, newer) at 512
    const int32_t s_log2 = cache.attach_gdp_checkpoint(seq.data(), 512u, GdpCheckpointKind::LogarithmicDepth, false);
    CHECK(s_sys >= 0 && s_log1 >= 0 && s_tools >= 0 && s_log2 >= 0);
    CHECK(cache.stats().resident_gdp_slots == 4u);
    CHECK(cache.stats().resident_kv_pages == 20u);

    // Attaching a 5th GDP checkpoint MUST evict `s_log1` (lowest prio=40, oldest LRU),
    // preserve `s_sys` (pinned) and `s_tools` (higher prio=80), and NEVER evict any KV page!
    const int32_t s_new = cache.attach_gdp_checkpoint(seq.data(), 640u, GdpCheckpointKind::CacheControlBreakpoint, false);
    CHECK(s_new == s_log1); // Recycled slot ID!
    CHECK(cache.has_gdp_slot(s_sys));
    CHECK(cache.has_gdp_slot(s_tools));
    CHECK(cache.has_gdp_slot(s_log2));
    CHECK(cache.stats().resident_kv_pages == 20u); // Zero KV pages evicted!
    CHECK(cache.stats().kv_evictions == 0ull);
    CHECK(cache.stats().gdp_evictions == 1ull);

    std::printf("[PASS] decoupled 256-slot GDP checkpoint pool priority/LRU eviction + pinning\n");
    return 0;
}

static int test_provided_kv_page_ids_validation() {
    HybridRadixCacheConfig cfg;
    cfg.page_size     = 64u;
    cfg.max_kv_pages  = 8u;
    cfg.max_gdp_slots = 8u;
    HybridRadixCache cache(cfg);

    std::vector<int32_t> prefix = make_seq(128, 4000); // 2 pages

    // Duplicate provided IDs must be rejected cleanly and leave the cache untouched.
    {
        std::vector<int32_t> out{};
        const uint64_t tip = cache.insert_prefix(prefix, {1, 1}, &out);
        CHECK(tip == 0ull);
        CHECK(out.empty());
        CHECK(cache.stats().resident_kv_pages == 0u);
    }

    // Out-of-range IDs (negative and >= max_kv_pages) must be rejected cleanly.
    {
        std::vector<int32_t> out{};
        CHECK(cache.insert_prefix(prefix, {-1, 2}, &out) == 0ull);
        CHECK(out.empty());
        CHECK(cache.insert_prefix(prefix, {2, 8}, &out) == 0ull);
        CHECK(out.empty());
        CHECK(cache.stats().resident_kv_pages == 0u);
    }

    // A non-empty provided list shorter than the full-page count is invalid.
    {
        std::vector<int32_t> out{};
        CHECK(cache.insert_prefix(prefix, {2}, &out) == 0ull);
        CHECK(out.empty());
        CHECK(cache.stats().resident_kv_pages == 0u);
    }

    // Invalid checkpoint insertion must fail without consuming page IDs.
    {
        CHECK(cache.attach_gdp_checkpoint(prefix, GdpCheckpointKind::Manual, false, {4, 4}) == -1);
        CHECK(cache.attach_gdp_checkpoint(prefix, GdpCheckpointKind::Manual, false, {4, 99}) == -1);
        CHECK(cache.stats().resident_kv_pages == 0u);
        CHECK(cache.stats().resident_gdp_slots == 0u);
    }

    // The rejected attempts must not corrupt the free pool or consume the IDs.
    {
        std::vector<int32_t> out{};
        const uint64_t tip = cache.insert_prefix(prefix, {2, 3}, &out);
        CHECK(tip != 0ull);
        CHECK(out.size() == 2u);
        CHECK(out[0] == 2 && out[1] == 3);
        CHECK(cache.stats().resident_kv_pages == 2u);
    }

    // Extra trailing IDs beyond full_pages are ignored (free, duplicate, out-of-range).
    {
        std::vector<int32_t> out{};
        const uint64_t same_tip = cache.insert_prefix(prefix, {2, 3, 6}, &out);
        CHECK(same_tip != 0ull);
        CHECK(out.size() == 2u && out[0] == 2 && out[1] == 3);
        CHECK(cache.stats().resident_kv_pages == 2u);

        std::vector<int32_t> prefix_two = make_seq(128, 4300);
        std::vector<int32_t> out_two{};
        CHECK(cache.insert_prefix(prefix_two, {4, 5, 4, 99}, &out_two) != 0ull);
        CHECK(out_two.size() == 2u && out_two[0] == 4 && out_two[1] == 5);

        std::vector<int32_t> one_page = make_seq(64, 4900);
        std::vector<int32_t> out_one{};
        CHECK(cache.insert_prefix(one_page, {6}, &out_one) != 0ull);
        CHECK(out_one.size() == 1u && out_one[0] == 6);
    }

    // With fewer than page_size tokens there are no full pages to consume, so
    // unused trailing provided IDs must not reject checkpoint attachment.
    {
        std::vector<int32_t> short_prefix = make_seq(10, 4500);
        const int32_t sid = cache.attach_gdp_checkpoint(
            short_prefix, GdpCheckpointKind::Manual, false, {99, 99});
        CHECK(sid >= 0);
    }

    std::printf("[PASS] provided KV page ID validation (duplicates, range, short list, trailing IDs, atomic failure)\n");
    return 0;
}

static int test_provided_kv_page_ids_ownership_and_eviction() {
    HybridRadixCacheConfig cfg;
    cfg.page_size     = 64u;
    cfg.max_kv_pages  = 8u;
    cfg.max_gdp_slots = 8u;

    std::vector<int32_t> evicted_kv_ids;
    HybridRadixEvictCallbacks cbs;
    cbs.on_evict_kv_page = [&](int32_t id) { evicted_kv_ids.push_back(id); };
    HybridRadixCache cache(cfg, cbs);

    std::vector<int32_t> prefix_a = make_seq(128, 5000); // 2 pages
    std::vector<int32_t> a_pages{};
    const uint64_t a_tip = cache.insert_prefix(prefix_a, {2, 3}, &a_pages);
    CHECK(a_tip != 0ull);
    CHECK(a_pages.size() == 2u && a_pages[0] == 2 && a_pages[1] == 3);

    // Idempotent re-insertion of an existing prefix with the same IDs is accepted.
    {
        std::vector<int32_t> out{};
        const uint64_t tip = cache.insert_prefix(prefix_a, {2, 3}, &out);
        CHECK(tip == a_tip);
        CHECK(out == a_pages);
    }

    // Inserting the same prefix with an already-owned ID for a new page must fail
    // atomically (no double ownership / second node on page ID 3).
    {
        std::vector<int32_t> prefix_b = make_seq(128, 7000);
        std::vector<int32_t> out{};
        const uint64_t tip = cache.insert_prefix(prefix_b, {3, 4}, &out);
        CHECK(tip == 0ull);
        CHECK(out.empty());
        CHECK(cache.stats().resident_kv_pages == 2u);
    }

    // Shared-prefix insertion may pass the already-owned IDs of matched pages,
    // and consumes the free ID for the new tail page.
    std::vector<int32_t> prefix_long = prefix_a;
    auto tail = make_seq(64, 9000);
    prefix_long.insert(prefix_long.end(), tail.begin(), tail.end()); // 3 pages
    {
        std::vector<int32_t> out{};
        const uint64_t tip = cache.insert_prefix(prefix_long, {2, 3, 4}, &out);
        CHECK(tip != 0ull);
        CHECK(out.size() == 3u);
        CHECK(out[0] == 2 && out[1] == 3 && out[2] == 4);
        CHECK(cache.stats().resident_kv_pages == 3u);
    }

    // Another branch sharing page 0 must reject a provided ID owned by page 1.
    {
        std::vector<int32_t> prefix_d(prefix_a.begin(), prefix_a.begin() + 64);
        auto d_tail = make_seq(64, 13000);
        prefix_d.insert(prefix_d.end(), d_tail.begin(), d_tail.end());
        std::vector<int32_t> out{};
        CHECK(cache.insert_prefix(prefix_d, {2, 3}, &out) == 0ull);
        CHECK(out.empty());
        CHECK(cache.stats().resident_kv_pages == 3u);

        std::vector<int32_t> out_ok{};
        CHECK(cache.insert_prefix(prefix_d, {2, 5}, &out_ok) != 0ull);
        CHECK(out_ok.size() == 2u && out_ok[0] == 2 && out_ok[1] == 5);
        CHECK(cache.stats().resident_kv_pages == 4u);
    }

    // Extra trailing IDs owned by other nodes must also be ignored beyond full_pages.
    {
        std::vector<int32_t> prefix_e = make_seq(128, 14000);
        std::vector<int32_t> out{};
        CHECK(cache.insert_prefix(prefix_e, {6, 7, 2, 3}, &out) != 0ull);
        CHECK(out.size() == 2u && out[0] == 6 && out[1] == 7);
        CHECK(cache.stats().resident_kv_pages == 6u);
    }

    // Eviction recycles page IDs and makes them available again for provided IDs.
    HybridRadixCacheConfig tiny_cfg = cfg;
    tiny_cfg.max_kv_pages = 2u;
    HybridRadixCache tiny(tiny_cfg);
    std::vector<int32_t> tiny_evicted;
    HybridRadixEvictCallbacks tiny_cbs;
    tiny_cbs.on_evict_kv_page = [&](int32_t id) { tiny_evicted.push_back(id); };
    tiny.set_evict_callbacks(tiny_cbs);

    std::vector<int32_t> one = make_seq(128, 15000);
    std::vector<int32_t> two = make_seq(128, 17000);
    std::vector<int32_t> out{};
    CHECK(tiny.insert_prefix(one, {0, 1}, &out) != 0ull);
    CHECK(out.size() == 2u && out[0] == 0 && out[1] == 1);

    // Duplicate ownership attempt must fail and not add a duplicate free entry.
    std::vector<int32_t> dup_out{};
    CHECK(tiny.insert_prefix(two, {0, 1}, &dup_out) == 0ull);
    CHECK(dup_out.empty());
    CHECK(tiny.stats().resident_kv_pages == 2u);
    CHECK(tiny.stats().kv_evictions == 0ull);

    // Evict both pages, then re-use the recycled IDs for a new insertion.
    CHECK(tiny.evict_kv_leaves(2u) == 2u);
    CHECK(tiny.stats().resident_kv_pages == 0u);
    CHECK(tiny_evicted.size() == 2u);

    std::vector<int32_t> reused{};
    CHECK(tiny.insert_prefix(two, {1, 0}, &reused) != 0ull);
    CHECK(reused.size() == 2u && reused[0] == 1 && reused[1] == 0);
    CHECK(tiny.stats().resident_kv_pages == 2u);

    // After another full eviction, internal allocation must yield two distinct IDs
    // (no duplicate free-list entries from the earlier failed aliasing attempt).
    CHECK(tiny.evict_kv_leaves(2u) == 2u);
    CHECK(tiny.stats().resident_kv_pages == 0u);
    std::vector<int32_t> internal_out{};
    CHECK(tiny.insert_prefix(one, {}, &internal_out) != 0ull);
    CHECK(internal_out.size() == 2u);
    CHECK(internal_out[0] != internal_out[1]);
    CHECK(internal_out[0] >= 0 && internal_out[0] < 2);
    CHECK(internal_out[1] >= 0 && internal_out[1] < 2);

    std::printf("[PASS] provided KV page ID ownership, shared-prefix, and eviction reuse semantics\n");
    return 0;
}

static int test_kv_disk_store_o_direct_and_parallel_pread() {
    char tmpl[] = "/tmp/spark_skv_direct_test_XXXXXX";
    char* tmp_dir = ::mkdtemp(tmpl);
    CHECK(tmp_dir != nullptr);
    const std::string dir(tmp_dir);

    KvDiskIoOptions io_opts;
    io_opts.use_direct_io           = true;
    io_opts.read_threads            = 4u;
    io_opts.parallel_read_min_bytes = 1ULL << 20; // 1 MiB threshold so our ~6.3 MiB test payload uses 4 threads!
    io_opts.io_chunk_bytes          = 512u * 1024u;

    KvDiskStore store;
    CHECK(store.open(dir, 128ULL << 20, "mistralai/NemoChonk-Nano-95B-A7B-Preview", io_opts));

    // Create a multi-section snapshot with intentionally non-4096-aligned section sizes (>6 MiB total)
    Skv8Snapshot snap;
    snap.model_id     = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
    snap.token_ids    = make_seq(4096, 42);
    snap.num_kv_pages = 64u;
    snap.page_size    = 64u;
    snap.flags        = kSkvFlagFp8Kv | kSkvFlagHasMtp | kSkvFlagHasTaps;

    auto fill_pattern = [](std::vector<uint8_t>& buf, size_t len, uint8_t seed) {
        buf.resize(len);
        for (size_t i = 0; i < len; ++i) {
            buf[i] = static_cast<uint8_t>((i * 131u + seed) & 0xFFu);
        }
    };
    fill_pattern(snap.gdp_states,  3u * 1024u * 1024u + 137u, 0x11u); // ~3.0 MiB + odd tail
    fill_pattern(snap.conv_states, 512u * 1024u + 29u,        0x22u); // ~512 KiB + odd tail
    fill_pattern(snap.kv_pages,    2u * 1024u * 1024u + 509u, 0x33u); // ~2.0 MiB + odd tail
    fill_pattern(snap.last_hidden, 6144u,                     0x44u);
    fill_pattern(snap.last_taps,   18432u,                    0x55u);

    std::string key;
    CHECK(store.save(snap, &key));
    CHECK(key.size() == 32u);

    // Reload via O_DIRECT / F_NOCACHE + 4-thread parallel pread!
    Skv8Snapshot loaded;
    CHECK(store.load(snap.token_ids, loaded));
    CHECK(loaded.model_id == snap.model_id);
    CHECK(loaded.token_ids == snap.token_ids);
    CHECK(loaded.gdp_states == snap.gdp_states);
    CHECK(loaded.conv_states == snap.conv_states);
    CHECK(loaded.kv_pages == snap.kv_pages);
    CHECK(loaded.last_hidden == snap.last_hidden);
    CHECK(loaded.last_taps == snap.last_taps);

    // Also test a tiny unaligned snapshot (< 4096 bytes total) under direct I/O!
    Skv8Snapshot tiny;
    tiny.model_id  = snap.model_id;
    tiny.token_ids = make_seq(37, 99);
    fill_pattern(tiny.gdp_states,  777u, 0x77u);
    fill_pattern(tiny.last_hidden, 128u, 0x88u);
    CHECK(store.save(tiny));
    Skv8Snapshot tiny_loaded;
    CHECK(store.load(tiny.token_ids, tiny_loaded));
    CHECK(tiny_loaded.gdp_states == tiny.gdp_states);
    CHECK(tiny_loaded.last_hidden == tiny.last_hidden);

    const auto st = store.stats();
    CHECK(st.saves == 2ull);
    CHECK(st.hits == 2ull);
    CHECK(st.corrupt_purged == 0ull);
    // On Linux (ext4/xfs/nvme O_DIRECT) and macOS (F_NOCACHE), direct_io_reads/writes > 0!
    std::printf("[PASS] KvDiskStore O_DIRECT/aligned + 4-thread parallel pread (direct_r=%llu, direct_w=%llu)\n",
                static_cast<unsigned long long>(st.direct_io_reads),
                static_cast<unsigned long long>(st.direct_io_writes));

    store.close();
    // Cleanup temporary test files & directory
    std::string cmd = "rm -rf " + dir;
    (void)std::system(cmd.c_str());
    return 0;
}

int main() {
    if (test_branching_multi_agent_and_refcount_eviction() != 0) return 1;
    if (test_120k_nearest_recurrent_ancestor_and_semantic_plan() != 0) return 1;
    if (test_first_diverge_token_forensics() != 0) return 1;
    if (test_decoupled_gdp_pool_eviction_and_pinning() != 0) return 1;
    if (test_provided_kv_page_ids_validation() != 0) return 1;
    if (test_provided_kv_page_ids_ownership_and_eviction() != 0) return 1;
    if (test_kv_disk_store_o_direct_and_parallel_pread() != 0) return 1;
    std::printf("ALL HYBRID RADIX CACHE & O_DIRECT SKV TESTS PASSED!\n");
    return 0;
}
