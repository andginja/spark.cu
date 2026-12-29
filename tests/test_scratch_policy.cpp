#include "../src/scratch_policy.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

chonk::ScratchPlan apply_scratch(chonk::DualScratchController& ctrl, int T, int eff_chunk) {
    const auto plan = ctrl.plan_scratch(T, eff_chunk);
    ctrl.commit_scratch(plan);
    return plan;
}

chonk::HiddenPlan apply_hidden(chonk::DualScratchController& ctrl, int T, int max_seq_len, bool taps, bool mtp_only) {
    const auto plan = ctrl.plan_hidden(T, max_seq_len, taps, mtp_only);
    ctrl.commit_hidden(plan);
    return plan;
}

void test_startup_and_non_wipe() {
    chonk::DualScratchController ctrl;

    // Startup: ensure_scratch(64) + ensure_hidden_capacity(64).
    const auto s0 = apply_scratch(ctrl, 64, 32768);
    CHECK(s0.need_fixed_alloc);
    CHECK(s0.need_decode_alloc);
    CHECK(!s0.need_prefill_realloc);
    CHECK(s0.new_cap == 64);
    CHECK(s0.active_scratch_cap == 64);
    CHECK(s0.target_pool == chonk::ScratchPool::Decode);
    CHECK(s0.rebind_active_ptrs);
    CHECK(!s0.sync_before_free);

    const auto h0 = apply_hidden(ctrl, 64, 131072, true, false);
    CHECK(h0.need_decode_alloc);
    CHECK(!h0.need_decode_taps_only);
    CHECK(!h0.need_prefill_trunk_realloc);
    CHECK(!h0.need_prefill_mtp_realloc);
    CHECK(h0.new_decode_cap == 64);
    CHECK(h0.active_hidden_cap == 64);
    CHECK(h0.target_pool == chonk::ScratchPool::Decode);
    CHECK(h0.rebind_trunk_ptrs);
    CHECK(h0.rebind_mtp_out_ptr);
    CHECK(!h0.need_graph_destroy);
    CHECK(ctrl.graph_destroy_count == 0);

    // Subsequent decode at startup stays on Decode with zero allocations or pointer rebinds.
    const auto s1 = apply_scratch(ctrl, 1, 32768);
    CHECK(!s1.need_fixed_alloc);
    CHECK(!s1.need_decode_alloc);
    CHECK(!s1.need_prefill_realloc);
    CHECK(s1.active_scratch_cap == 64);
    CHECK(!s1.rebind_active_ptrs);

    const auto h1 = apply_hidden(ctrl, 1, 131072, true, false);
    CHECK(!h1.need_decode_alloc);
    CHECK(!h1.rebind_trunk_ptrs);
    CHECK(!h1.rebind_mtp_out_ptr);
    CHECK(h1.active_hidden_cap == 64);

    // Fixed / per-slot OOV & FR-Spec tier tables are never re-initialized across T=65..32768 or T<=64.
    const int seq[] = {65, 128, 32, 256, 4, 1024, 64, 4096, 16, 16384, 32768, 1};
    for (int T : seq) {
        const auto s = apply_scratch(ctrl, T, 32768);
        CHECK(!s.need_fixed_alloc);
        CHECK(!s.need_decode_alloc);
        CHECK(ctrl.fixed_allocated);
    }
    CHECK(ctrl.graph_destroy_count == 0);
    std::printf("[PASS] Test 1: Startup and fixed/OOV non-wipe invariant\n");
}

void test_geometric_growth_and_pointer_immutability() {
    chonk::DualScratchController ctrl;
    CHECK(apply_scratch(ctrl, 64, 32768).need_decode_alloc);
    CHECK(apply_hidden(ctrl, 64, 131072, true, false).need_decode_alloc);

    struct Step {
        int T;
        chonk::ScratchPool expected_pool;
        int expected_cap;
        bool expect_realloc;
        bool expect_rebind;
    };
    const Step steps[] = {
        {64, chonk::ScratchPool::Decode, 64, false, false},
        {65, chonk::ScratchPool::Prefill, 128, true, true},
        {256, chonk::ScratchPool::Prefill, 256, true, true},
        {1024, chonk::ScratchPool::Prefill, 1024, true, true},
        {4, chonk::ScratchPool::Decode, 64, false, true},
        {16, chonk::ScratchPool::Decode, 64, false, false}, // consecutive T<=64 decode skips rebind
        {4096, chonk::ScratchPool::Prefill, 4096, true, true},
        {32, chonk::ScratchPool::Decode, 64, false, true},
        {1, chonk::ScratchPool::Decode, 64, false, false}, // consecutive T<=64 decode skips rebind
        {16384, chonk::ScratchPool::Prefill, 16384, true, true},
        {32768, chonk::ScratchPool::Prefill, 32768, true, true},
        {1, chonk::ScratchPool::Decode, 64, false, true},
    };

    for (const auto& st : steps) {
        const auto s = apply_scratch(ctrl, st.T, 32768);
        CHECK(!s.need_fixed_alloc);
        CHECK(!s.need_decode_alloc);
        CHECK(s.target_pool == st.expected_pool);
        CHECK(ctrl.active_scratch_pool == st.expected_pool);
        CHECK(s.active_scratch_cap == st.expected_cap);
        CHECK(s.need_prefill_realloc == st.expect_realloc);
        CHECK(s.rebind_active_ptrs == st.expect_rebind);
        if (st.T <= 64) {
            CHECK(ctrl.active_scratch_pool == chonk::ScratchPool::Decode);
            CHECK(s.active_scratch_cap == 64);
        } else {
            CHECK(ctrl.active_scratch_pool == chonk::ScratchPool::Prefill);
            CHECK(s.active_scratch_cap == ctrl.prefill_cap);
        }
        CHECK(ctrl.graph_destroy_count == 0);
    }
    CHECK(ctrl.prefill_realloc_count == 6);
    CHECK(ctrl.prefill_realloc_count <= 9);

    // Worst-case step-by-step power-of-2 growth from 64 -> 32768 takes at most 9 reallocs (never +16 churn).
    chonk::DualScratchController worst;
    CHECK(apply_scratch(worst, 64, 32768).need_decode_alloc);
    for (int req : {65, 129, 257, 513, 1025, 2049, 4097, 8193, 16385, 32768}) {
        const auto s = apply_scratch(worst, req, 32768);
        CHECK(s.active_scratch_cap == worst.prefill_cap);
    }
    CHECK(worst.prefill_realloc_count == 9);
    std::printf("[PASS] Test 2: Geometric growth without +16 churn & CUDA Graph pointer immutability\n");
}

void test_trunk_decode_after_prefill() {
    chonk::DualScratchController ctrl;
    CHECK(apply_scratch(ctrl, 64, 32768).need_decode_alloc);
    CHECK(apply_hidden(ctrl, 64, 131072, true, false).need_decode_alloc);

    // T=2048 prefill moves active hidden pool to Prefill (cap=2048).
    const auto hp = apply_hidden(ctrl, 2048, 131072, true, false);
    CHECK(hp.target_pool == chonk::ScratchPool::Prefill);
    CHECK(hp.need_prefill_trunk_realloc);
    CHECK(hp.need_prefill_mtp_realloc);
    CHECK(hp.new_prefill_trunk_cap == 2048);
    CHECK(hp.new_prefill_mtp_cap == 2048);
    CHECK(hp.active_hidden_cap == 2048);
    CHECK(ctrl.active_hidden_pool == chonk::ScratchPool::Prefill);
    CHECK(hp.rebind_trunk_ptrs);
    CHECK(hp.rebind_mtp_out_ptr);
    CHECK(!hp.need_graph_destroy);

    // step_trunk_m1 after T=2048 prefill switches back to Decode (cap=64) with zero graph destroys.
    const auto hm1 = apply_hidden(ctrl, 1, 131072, true, false);
    CHECK(hm1.target_pool == chonk::ScratchPool::Decode);
    CHECK(ctrl.active_hidden_pool == chonk::ScratchPool::Decode);
    CHECK(hm1.active_hidden_cap == 64);
    CHECK(!hm1.need_decode_alloc);
    CHECK(hm1.rebind_trunk_ptrs);
    CHECK(hm1.rebind_mtp_out_ptr);
    CHECK(ctrl.graph_destroy_count == 0);

    // Second prefill reuses existing 2048 Prefill hidden pool without realloc, then step_trunk_m4 switches back.
    const auto hp2 = apply_hidden(ctrl, 2048, 131072, true, false);
    CHECK(!hp2.need_prefill_trunk_realloc);
    CHECK(!hp2.need_prefill_mtp_realloc);
    CHECK(ctrl.active_hidden_pool == chonk::ScratchPool::Prefill);
    CHECK(hp2.active_hidden_cap == 2048);

    const auto hm4 = apply_hidden(ctrl, 4, 131072, true, false);
    CHECK(hm4.target_pool == chonk::ScratchPool::Decode);
    CHECK(ctrl.active_hidden_pool == chonk::ScratchPool::Decode);
    CHECK(hm4.active_hidden_cap == 64);
    CHECK(hm4.rebind_trunk_ptrs);
    CHECK(hm4.rebind_mtp_out_ptr);
    CHECK(ctrl.graph_destroy_count == 0);

    // Consecutive decode requires no hidden pointer rebinds.
    const auto hm1_again = apply_hidden(ctrl, 1, 131072, true, false);
    CHECK(!hm1_again.rebind_trunk_ptrs);
    CHECK(!hm1_again.rebind_mtp_out_ptr);
    CHECK(hm1_again.active_hidden_cap == 64);

    std::printf("[PASS] Test 3: step_trunk_m1 / step_trunk_m4 hidden switch after T=2048 prefill\n");
}

void test_graph_destroy_accounting_and_lazy_taps() {
    chonk::DualScratchController ctrl;

    // Empty destroy_graphs (had_any_graph=false) is a no-op.
    ctrl.on_graphs_destroyed(false, false);
    CHECK(ctrl.graph_destroy_count == 0);

    // Teardown with live graphs does NOT increment graph_destroy_count.
    ctrl.on_graphs_destroyed(true, true);
    CHECK(ctrl.graph_destroy_count == 0);

    // Non-teardown destroy with live graphs increments once.
    ctrl.on_graphs_destroyed(true, false);
    CHECK(ctrl.graph_destroy_count == 1);
    ctrl.on_graphs_destroyed(false, false);
    CHECK(ctrl.graph_destroy_count == 1);

    // Lazy eagle3_capture_taps_ activation at Decode vs Prefill.
    chonk::DualScratchController lazy_dec;
    CHECK(apply_hidden(lazy_dec, 64, 131072, false, false).need_decode_alloc);
    CHECK(!lazy_dec.decode_has_taps);

    // Flipping need_e3_taps=true at Decode allocates decode taps and requests graph destroy.
    const auto dt = apply_hidden(lazy_dec, 1, 131072, true, false);
    CHECK(!dt.need_decode_alloc);
    CHECK(dt.need_decode_taps_only);
    CHECK(dt.need_graph_destroy);
    CHECK(dt.rebind_trunk_ptrs);
    CHECK(lazy_dec.decode_has_taps);
    lazy_dec.on_graphs_destroyed(true, false);
    CHECK(lazy_dec.graph_destroy_count == 1);

    // Flipping need_e3_taps=true at Prefill never invalidates Decode CUDA Graphs.
    chonk::DualScratchController lazy_pf;
    CHECK(apply_hidden(lazy_pf, 64, 131072, false, false).need_decode_alloc);
    const auto pf_no_taps = apply_hidden(lazy_pf, 256, 131072, false, false);
    CHECK(pf_no_taps.need_prefill_trunk_realloc);
    CHECK(!pf_no_taps.need_graph_destroy);
    CHECK(!lazy_pf.prefill_has_taps);

    const auto pf_taps = apply_hidden(lazy_pf, 256, 131072, true, false);
    CHECK(pf_taps.need_prefill_trunk_realloc);
    CHECK(pf_taps.sync_before_free_trunk);
    CHECK(!pf_taps.need_prefill_mtp_realloc); // mtp_h_out already 512, untouched!
    CHECK(!pf_taps.need_graph_destroy);
    CHECK(lazy_pf.prefill_has_taps);
    CHECK(!lazy_pf.decode_has_taps);
    CHECK(lazy_pf.graph_destroy_count == 0);

    std::printf("[PASS] Test 4: Graph destroy accounting and lazy eagle3_capture_taps_\n");
}

void test_mtp_aliasing_and_resolve_taps_offset() {
    chonk::DualScratchController ctrl;
    CHECK(apply_hidden(ctrl, 64, 131072, true, false).need_decode_alloc);

    // T=65 prefill allocates Prefill hidden pool (min 512).
    const auto pf65 = apply_hidden(ctrl, 65, 131072, true, false);
    CHECK(pf65.target_pool == chonk::ScratchPool::Prefill);
    CHECK(ctrl.active_hidden_pool == chonk::ScratchPool::Prefill);
    CHECK(pf65.active_hidden_cap == 512);
    CHECK(pf65.rebind_trunk_ptrs);
    CHECK(pf65.rebind_mtp_out_ptr);

    // forward_mtp_slot(T=64, mtp_only_write=true) keeps d_final_hidden & d_eagle3_taps on Prefill,
    // while switching d_mtp_h_out to Decode.
    const auto mtp64 = apply_hidden(ctrl, 64, 131072, true, true);
    CHECK(!mtp64.rebind_trunk_ptrs);
    CHECK(mtp64.rebind_mtp_out_ptr);
    CHECK(ctrl.active_hidden_pool == chonk::ScratchPool::Prefill);
    CHECK(ctrl.active_mtp_out_pool == chonk::ScratchPool::Decode);
    CHECK(mtp64.active_hidden_cap == 512);

    // Packed batch prefill_batch_slots(T_sum=80) rebinds d_mtp_h_out back to Prefill.
    const auto batch80 = apply_hidden(ctrl, 80, 131072, true, false);
    CHECK(!batch80.need_prefill_trunk_realloc);
    CHECK(!batch80.need_prefill_mtp_realloc);
    CHECK(!batch80.rebind_trunk_ptrs);
    CHECK(batch80.rebind_mtp_out_ptr);
    CHECK(ctrl.active_hidden_pool == chonk::ScratchPool::Prefill);
    CHECK(ctrl.active_mtp_out_pool == chonk::ScratchPool::Prefill);

    // Repeated sync_mtp_slot_from_packed_prefill(len=40, mtp_only_write=true):
    // trunk/taps stay on Prefill; d_mtp_h_out switches to Decode on first call only.
    for (int i = 0; i < 4; ++i) {
        const auto sync40 = apply_hidden(ctrl, 40, 131072, true, true);
        CHECK(!sync40.rebind_trunk_ptrs);
        CHECK(sync40.rebind_mtp_out_ptr == (i == 0));
        CHECK(ctrl.active_hidden_pool == chonk::ScratchPool::Prefill);
        CHECK(ctrl.active_mtp_out_pool == chonk::ScratchPool::Decode);
        CHECK(sync40.active_hidden_cap == 512);
    }
    CHECK(ctrl.graph_destroy_count == 0);

    // resolve_taps_offset across Decode and Prefill pools (base, offset, boundary, unrelated).
    constexpr size_t kRowBytes = 4096 * 2;
    std::vector<uint8_t> decode_hidden(64 * kRowBytes, 0);
    std::vector<uint8_t> decode_taps(64 * 3 * kRowBytes, 0);
    std::vector<uint8_t> prefill_hidden(512 * kRowBytes, 0);
    std::vector<uint8_t> prefill_taps(512 * 3 * kRowBytes, 0);
    std::vector<uint8_t> unrelated(16 * kRowBytes, 0);

    const auto m_dec_base = chonk::resolve_taps_offset(
        decode_hidden.data(), kRowBytes,
        decode_hidden.data(), 64, decode_taps.data(),
        prefill_hidden.data(), 512, prefill_taps.data());
    CHECK(m_dec_base.matched());
    CHECK(m_dec_base.base == decode_taps.data());
    CHECK(m_dec_base.row_offset == 0);

    const auto m_dec_off = chonk::resolve_taps_offset(
        decode_hidden.data() + 17 * kRowBytes, kRowBytes,
        decode_hidden.data(), 64, decode_taps.data(),
        prefill_hidden.data(), 512, prefill_taps.data());
    CHECK(m_dec_off.matched());
    CHECK(m_dec_off.base == decode_taps.data());
    CHECK(m_dec_off.row_offset == 17);

    const auto m_pf_base = chonk::resolve_taps_offset(
        prefill_hidden.data(), kRowBytes,
        decode_hidden.data(), 64, decode_taps.data(),
        prefill_hidden.data(), 512, prefill_taps.data());
    CHECK(m_pf_base.matched());
    CHECK(m_pf_base.base == prefill_taps.data());
    CHECK(m_pf_base.row_offset == 0);

    const auto m_pf_off = chonk::resolve_taps_offset(
        prefill_hidden.data() + 40 * kRowBytes, kRowBytes,
        decode_hidden.data(), 64, decode_taps.data(),
        prefill_hidden.data(), 512, prefill_taps.data());
    CHECK(m_pf_off.matched());
    CHECK(m_pf_off.base == prefill_taps.data());
    CHECK(m_pf_off.row_offset == 40);

    const auto m_pf_last = chonk::resolve_taps_offset(
        prefill_hidden.data() + 511 * kRowBytes, kRowBytes,
        decode_hidden.data(), 64, decode_taps.data(),
        prefill_hidden.data(), 512, prefill_taps.data());
    CHECK(m_pf_last.matched());
    CHECK(m_pf_last.base == prefill_taps.data());
    CHECK(m_pf_last.row_offset == 511);

    // Out-of-bounds, misaligned, nullptr, zero row_bytes, null taps, and unrelated pointer all miss.
    CHECK(!chonk::resolve_taps_offset(
        prefill_hidden.data() + 512 * kRowBytes, kRowBytes,
        decode_hidden.data(), 64, decode_taps.data(),
        prefill_hidden.data(), 512, prefill_taps.data()).matched());
    CHECK(!chonk::resolve_taps_offset(
        prefill_hidden.data() + 1, kRowBytes,
        decode_hidden.data(), 64, decode_taps.data(),
        prefill_hidden.data(), 512, prefill_taps.data()).matched());
    CHECK(!chonk::resolve_taps_offset(
        unrelated.data(), kRowBytes,
        decode_hidden.data(), 64, decode_taps.data(),
        prefill_hidden.data(), 512, prefill_taps.data()).matched());
    CHECK(!chonk::resolve_taps_offset(
        nullptr, kRowBytes,
        decode_hidden.data(), 64, decode_taps.data(),
        prefill_hidden.data(), 512, prefill_taps.data()).matched());
    CHECK(!chonk::resolve_taps_offset(
        decode_hidden.data(), 0,
        decode_hidden.data(), 64, decode_taps.data(),
        prefill_hidden.data(), 512, prefill_taps.data()).matched());
    CHECK(!chonk::resolve_taps_offset(
        decode_hidden.data(), kRowBytes,
        decode_hidden.data(), 64, nullptr,
        prefill_hidden.data(), 512, prefill_taps.data()).matched());

    std::printf("[PASS] Test 5: MTP hidden aliasing and resolve_taps_offset\n");
}

void test_grow_scratch_spec_bytes() {
    const chonk::GrowScratchSpec normal{8192, 0, false};
    const chonk::GrowScratchSpec cap256{1048576, 256, false};
    const chonk::GrowScratchSpec cap2048{4, 2048, false};
    const chonk::GrowScratchSpec cap8192{24576, 8192, false};
    const chonk::GrowScratchSpec v8_tiles{16, 0, true};
    constexpr size_t kExperts = 128;

    const size_t bs[] = {64, 256, 2048, 8192, 32768};
    for (size_t B : bs) {
        CHECK(normal.bytes_for(B, kExperts) == B * 8192ULL);
        CHECK(cap256.bytes_for(B, kExperts) == (B < 256 ? B : 256) * 1048576ULL);
        CHECK(cap2048.bytes_for(B, kExperts) == (B < 2048 ? B : 2048) * 4ULL);
        CHECK(cap8192.bytes_for(B, kExperts) == (B < 8192 ? B : 8192) * 24576ULL);
        const size_t expected_tiles = kExperts + (B * 10ULL + 127ULL) / 128ULL;
        CHECK(v8_tiles.bytes_for(B, kExperts) == expected_tiles * 16ULL);
    }

    CHECK(v8_tiles.bytes_for(64, 128) == (128ULL + 5ULL) * 16ULL);
    CHECK(v8_tiles.bytes_for(32768, 128) == (128ULL + 2560ULL) * 16ULL);

    std::printf("[PASS] Test 6: GrowScratchSpec::bytes_for exact sizing\n");
}

void test_boundary_guards() {
    // 1. total_T > max_seq_len clamping.
    {
        chonk::DualScratchController ctrl;
        const auto h = apply_hidden(ctrl, 200000, 131072, true, false);
        CHECK(h.target_pool == chonk::ScratchPool::Prefill);
        CHECK(h.new_prefill_trunk_cap == 131072);
        CHECK(h.new_prefill_mtp_cap == 131072);
        CHECK(h.active_hidden_cap == 131072);
        CHECK(ctrl.prefill_hidden_cap == 131072);
        CHECK(ctrl.prefill_mtp_out_cap == 131072);

        chonk::DualScratchController small_seq;
        const auto h_small = apply_hidden(small_seq, 100, 64, true, false);
        CHECK(h_small.target_pool == chonk::ScratchPool::Decode);
        CHECK(h_small.active_hidden_cap == 64);
    }

    // 2. eff_chunk < 64 clamping routes safely to Decode (64) without undersized Prefill allocs.
    {
        chonk::DualScratchController ctrl;
        const auto s32 = apply_scratch(ctrl, 100, 32);
        CHECK(s32.target_pool == chonk::ScratchPool::Decode);
        CHECK(s32.need_decode_alloc);
        CHECK(!s32.need_prefill_realloc);
        CHECK(s32.active_scratch_cap == 64);

        const auto s0 = apply_scratch(ctrl, 100, 0);
        CHECK(s0.target_pool == chonk::ScratchPool::Decode);
        CHECK(s0.active_scratch_cap == 64);
    }

    // 3. T <= 0 clamping.
    {
        chonk::DualScratchController ctrl;
        const auto s_zero = apply_scratch(ctrl, 0, 32768);
        CHECK(s_zero.target_pool == chonk::ScratchPool::Decode);
        CHECK(s_zero.active_scratch_cap == 64);

        const auto s_neg = apply_scratch(ctrl, -17, 32768);
        CHECK(s_neg.target_pool == chonk::ScratchPool::Decode);
        CHECK(s_neg.active_scratch_cap == 64);

        const auto h_zero = apply_hidden(ctrl, 0, 131072, true, false);
        CHECK(h_zero.target_pool == chonk::ScratchPool::Decode);
        CHECK(h_zero.active_hidden_cap == 64);

        const auto h_neg = apply_hidden(ctrl, -9, 131072, true, false);
        CHECK(h_neg.target_pool == chonk::ScratchPool::Decode);
        CHECK(h_neg.active_hidden_cap == 64);
    }

    // 4. Direct helper edge cases including INT_MAX signed-overflow protection.
    CHECK(chonk::next_geometric_scratch_cap(10, 0, 128, 0) == 0);
    CHECK(chonk::next_geometric_scratch_cap(10, 0, 512, 200) == 200);
    CHECK(chonk::next_geometric_scratch_cap(30000, 16384, 128, 32768) == 32768);
    CHECK(chonk::next_geometric_scratch_cap(INT_MAX, 0, 128, INT_MAX) == INT_MAX);
    CHECK(chonk::next_geometric_scratch_cap(INT_MAX - 5, INT_MAX - 3, 128, INT_MAX) == INT_MAX);
    CHECK(chonk::next_geometric_hidden_cap(10, 0, 512, 0) == 0);
    CHECK(chonk::next_geometric_hidden_cap(10, 0, 512, 256) == 256);
    CHECK(chonk::next_geometric_hidden_cap(90000, 65536, 512, 131072) == 131072);
    CHECK(chonk::next_geometric_hidden_cap(INT_MAX, 0, 512, INT_MAX) == INT_MAX);

    std::printf("[PASS] Test 7: Boundary guards (max_seq_len, eff_chunk < 64, T <= 0, INT_MAX)\n");
}

void test_oom_exception_safety() {
    // 1. Cold boot -> T=32768 OOM before commit leaves controller untouched on Decode (cap=64).
    chonk::DualScratchController ctrl;
    apply_scratch(ctrl, 64, 32768);
    apply_hidden(ctrl, 64, 131072, true, false);

    const auto s_oom = ctrl.plan_scratch(32768, 32768);
    CHECK(s_oom.need_prefill_realloc);
    CHECK(s_oom.new_cap == 32768);
    // Simulate cudaMalloc throw (do NOT call commit_scratch):
    CHECK(ctrl.prefill_cap == 0);
    CHECK(ctrl.active_scratch_pool == chonk::ScratchPool::Decode);
    CHECK(ctrl.prefill_realloc_count == 0);

    // Next T=512 request must still see prefill_cap == 0 and request allocation (never overflow 64-row decode).
    const auto s_retry = ctrl.plan_scratch(512, 32768);
    CHECK(s_retry.need_prefill_realloc);
    CHECK(s_retry.new_cap == 512);
    CHECK(s_retry.rebind_active_ptrs);
    ctrl.commit_scratch(s_retry);
    CHECK(ctrl.prefill_cap == 512);
    CHECK(ctrl.active_scratch_pool == chonk::ScratchPool::Prefill);

    // 2. Growth from 512 -> 32768 where old 512 pool is freed then 32768 OOMs:
    //    invalidate_prefill_scratch() rolls active_scratch_pool back to Decode and prefill_cap to 0.
    const auto s_grow = ctrl.plan_scratch(32768, 32768);
    CHECK(s_grow.need_prefill_realloc && s_grow.sync_before_free);
    ctrl.invalidate_prefill_scratch();
    // Simulate OOM throw (no commit_scratch):
    CHECK(ctrl.prefill_cap == 0);
    CHECK(ctrl.active_scratch_pool == chonk::ScratchPool::Decode);

    // Subsequent T=512 cleanly allocates a fresh 512 prefill pool.
    const auto s_after_oom = apply_scratch(ctrl, 512, 32768);
    CHECK(s_after_oom.need_prefill_realloc);
    CHECK(!s_after_oom.sync_before_free);
    CHECK(s_after_oom.new_cap == 512);

    // 3. Same OOM rollback check for prefill hidden trunk & mtp pools.
    apply_hidden(ctrl, 1024, 131072, true, false);
    CHECK(ctrl.prefill_hidden_cap == 1024 && ctrl.prefill_mtp_out_cap == 1024);
    const auto h_grow = ctrl.plan_hidden(32768, 131072, true, false);
    CHECK(h_grow.need_prefill_trunk_realloc && h_grow.need_prefill_mtp_realloc);
    ctrl.invalidate_prefill_trunk_hidden();
    // Simulate trunk alloc OOM:
    CHECK(ctrl.prefill_hidden_cap == 0);
    CHECK(!ctrl.prefill_has_taps);
    CHECK(ctrl.active_hidden_pool == chonk::ScratchPool::Decode);
    CHECK(ctrl.prefill_mtp_out_cap == 1024); // mtp untouched

    const auto h_recover = apply_hidden(ctrl, 1024, 131072, true, false);
    CHECK(h_recover.need_prefill_trunk_realloc);
    CHECK(!h_recover.need_prefill_mtp_realloc);
    CHECK(ctrl.prefill_hidden_cap == 1024);
    CHECK(ctrl.active_hidden_pool == chonk::ScratchPool::Prefill);

    std::printf("[PASS] Test 8: OOM exception safety (non-mutating plan + invalidate rollback)\n");
}

void test_cli_multiturn_mtp_no_trunk_uaf() {
    // Reproduces the exact CLI multi-turn power-of-2 boundary (main.cpp:498-795):
    // Turn 1: L=512 -> prefill_hidden_cap=512, prefill_mtp_out_cap=512.
    // Turn 2: suffix_len=512 (cached_P=512) -> forward_trunk(512) reuses 512; caller holds d_last_h & d_last_taps.
    //         forward_mtp(mtp_len = 513) calls ensure_mtp_hidden_capacity(513) -> must ONLY grow mtp_h_out to 1024,
    //         NEVER freeing or rebinding prefill_hidden_.final_hidden / eagle3_taps!
    chonk::DualScratchController ctrl;
    apply_hidden(ctrl, 64, 131072, true, false);

    // Turn 1: L=512.
    const auto t1 = apply_hidden(ctrl, 512, 131072, true, false);
    CHECK(t1.need_prefill_trunk_realloc && t1.new_prefill_trunk_cap == 512);
    CHECK(t1.need_prefill_mtp_realloc && t1.new_prefill_mtp_cap == 512);

    // Turn 2: forward_trunk(512) -> no realloc.
    const auto t2_trunk = apply_hidden(ctrl, 512, 131072, true, false);
    CHECK(!t2_trunk.need_prefill_trunk_realloc);
    CHECK(!t2_trunk.need_prefill_mtp_realloc);

    // Turn 2: forward_mtp(513, mtp_only_write=true) -> grows ONLY mtp_h_out to 1024!
    const auto t2_mtp = apply_hidden(ctrl, 513, 131072, true, true);
    CHECK(!t2_mtp.need_prefill_trunk_realloc);
    CHECK(!t2_mtp.rebind_trunk_ptrs);
    CHECK(t2_mtp.need_prefill_mtp_realloc);
    CHECK(t2_mtp.new_prefill_mtp_cap == 1024);
    CHECK(t2_mtp.sync_before_free_mtp);
    CHECK(!t2_mtp.sync_before_free_trunk);
    CHECK(t2_mtp.rebind_mtp_out_ptr);
    CHECK(t2_mtp.active_hidden_cap == 512); // matches untouched final_hidden!
    CHECK(ctrl.prefill_hidden_cap == 512);
    CHECK(ctrl.prefill_mtp_out_cap == 1024);
    CHECK(ctrl.active_hidden_pool == chonk::ScratchPool::Prefill);
    CHECK(ctrl.active_mtp_out_pool == chonk::ScratchPool::Prefill);
    CHECK(ctrl.graph_destroy_count == 0);

    std::printf("[PASS] Test 9: CLI multi-turn mtp_len=2^k+1 grows mtp_h_out without freeing trunk/taps\n");
}

void test_dflash_flush_staged_taps_after_dyn_morph() {
    // Reproduces Protocol 5 (--dflash + DynMorph):
    //   step_mtp_dyn_morph_c1 (T=5, Decode cap=64)
    //   -> dflash_flush_staged_taps (T=513, switches to Prefill cap=1024 >= 513)
    //   -> step_mtp_dyn_morph_c1 (T=5, rebinds immutable Decode cap=64)
    // Proves active_scratch_cap >= 513 during flush AND graph_destroy_count == 0.
    chonk::DualScratchController ctrl;
    CHECK(apply_scratch(ctrl, 64, 32768).need_decode_alloc);
    CHECK(apply_hidden(ctrl, 64, 131072, true, false).need_decode_alloc);

    // 1. DynMorph decode step binds Decode pool (cap=64).
    const auto dm0 = apply_scratch(ctrl, 5, 32768);
    CHECK(dm0.target_pool == chonk::ScratchPool::Decode);
    CHECK(dm0.active_scratch_cap == 64);
    CHECK(!dm0.rebind_active_ptrs);
    CHECK(ctrl.graph_destroy_count == 0);

    // 2. dflash_flush_staged_taps(T=513) calls ensure_scratch(513) -> Prefill cap=1024 >= 513.
    const auto flush0 = apply_scratch(ctrl, 513, 32768);
    CHECK(flush0.target_pool == chonk::ScratchPool::Prefill);
    CHECK(flush0.need_prefill_realloc);
    CHECK(flush0.active_scratch_cap == 1024);
    CHECK(flush0.active_scratch_cap >= 513);
    CHECK(flush0.rebind_active_ptrs);
    CHECK(ctrl.decode_cap == 64);
    CHECK(ctrl.active_scratch_pool == chonk::ScratchPool::Prefill);
    CHECK(ctrl.graph_destroy_count == 0);

    // 3. Next DynMorph decode step rebinds back to immutable Decode pool (cap=64) with zero graph destroys.
    const auto dm1 = apply_scratch(ctrl, 5, 32768);
    CHECK(dm1.target_pool == chonk::ScratchPool::Decode);
    CHECK(dm1.active_scratch_cap == 64);
    CHECK(!dm1.need_decode_alloc);
    CHECK(dm1.rebind_active_ptrs);
    CHECK(ctrl.active_scratch_pool == chonk::ScratchPool::Decode);
    CHECK(ctrl.graph_destroy_count == 0);

    // 4. Subsequent flush reuses the 1024-row Prefill pool without reallocating, then returns to Decode.
    const auto flush1 = apply_scratch(ctrl, 513, 32768);
    CHECK(flush1.target_pool == chonk::ScratchPool::Prefill);
    CHECK(!flush1.need_prefill_realloc);
    CHECK(flush1.active_scratch_cap == 1024);
    CHECK(flush1.active_scratch_cap >= 513);
    CHECK(flush1.rebind_active_ptrs);
    CHECK(ctrl.graph_destroy_count == 0);

    const auto dm2 = apply_scratch(ctrl, 5, 32768);
    CHECK(dm2.target_pool == chonk::ScratchPool::Decode);
    CHECK(dm2.active_scratch_cap == 64);
    CHECK(dm2.rebind_active_ptrs);
    CHECK(ctrl.graph_destroy_count == 0);

    // 5. Prior T=512 prefill followed by DynMorph (T=5) then flush (T=513) grows Prefill 512 -> 1024 safely.
    chonk::DualScratchController grow_ctrl;
    CHECK(apply_scratch(grow_ctrl, 64, 32768).need_decode_alloc);
    const auto pf512 = apply_scratch(grow_ctrl, 512, 32768);
    CHECK(pf512.active_scratch_cap == 512);
    const auto dm_after_pf = apply_scratch(grow_ctrl, 5, 32768);
    CHECK(dm_after_pf.active_scratch_cap == 64);
    const auto flush513 = apply_scratch(grow_ctrl, 513, 32768);
    CHECK(flush513.target_pool == chonk::ScratchPool::Prefill);
    CHECK(flush513.need_prefill_realloc);
    CHECK(flush513.sync_before_free);
    CHECK(flush513.active_scratch_cap == 1024);
    CHECK(flush513.active_scratch_cap >= 513);
    CHECK(grow_ctrl.graph_destroy_count == 0);
    const auto dm_back = apply_scratch(grow_ctrl, 5, 32768);
    CHECK(dm_back.target_pool == chonk::ScratchPool::Decode);
    CHECK(dm_back.active_scratch_cap == 64);
    CHECK(grow_ctrl.graph_destroy_count == 0);

    std::printf("[PASS] Test 10: DFlash staged tap flush (T=513) after DynMorph (T=5) grows/rebinds Prefill with 0 graph destroys\n");
}

void test_unaligned_prefill_chunk_aligned_to_16() {
    // Non-16-aligned --max-seq-len / --prefill-chunk (e.g. 5000, 8300, 1000, 70) must allocate
    // a 16-aligned Prefill scratch cap >= ((T + 15) & ~15) so padded-M cublasLt GEMMs never OOB.
    const struct {
        int T;
        int eff_chunk;
        int expected_cap;
    } cases[] = {
        {70,   70,   80},
        {1000, 1000, 1008},
        {5000, 5000, 5008},
        {8300, 8300, 8304},
        {5000, 5003, 5008},
    };
    for (const auto& tc : cases) {
        chonk::DualScratchController ctrl;
        CHECK(apply_scratch(ctrl, 64, tc.eff_chunk).need_decode_alloc);
        const auto p = apply_scratch(ctrl, tc.T, tc.eff_chunk);
        CHECK(p.target_pool == chonk::ScratchPool::Prefill);
        CHECK(p.need_prefill_realloc);
        CHECK((p.active_scratch_cap & 15) == 0);
        CHECK(p.active_scratch_cap >= ((tc.T + 15) & ~15));
        CHECK(p.active_scratch_cap == tc.expected_cap);
        CHECK(ctrl.prefill_cap == tc.expected_cap);

        // Repeat call and T > eff_chunk must be idempotent (zero redundant reallocs).
        const auto p_rep = apply_scratch(ctrl, tc.T, tc.eff_chunk);
        CHECK(!p_rep.need_prefill_realloc);
        CHECK(p_rep.active_scratch_cap == tc.expected_cap);
        const auto p_over = apply_scratch(ctrl, tc.T + 1000, tc.eff_chunk);
        CHECK(!p_over.need_prefill_realloc);
        CHECK(p_over.active_scratch_cap == tc.expected_cap);
        CHECK(ctrl.prefill_realloc_count == 1);
    }

    // Multi-step geometric growth + decode round-trip into an unaligned ceiling (eff_chunk = 5000 -> 5008).
    {
        chonk::DualScratchController ctrl;
        CHECK(apply_scratch(ctrl, 64, 5000).need_decode_alloc);
        CHECK(apply_scratch(ctrl, 65, 5000).active_scratch_cap == 128);
        CHECK(apply_scratch(ctrl, 1000, 5000).active_scratch_cap == 1024);
        CHECK(apply_scratch(ctrl, 4096, 5000).active_scratch_cap == 4096);
        const auto p_top = apply_scratch(ctrl, 4500, 5000);
        CHECK(p_top.need_prefill_realloc && p_top.active_scratch_cap == 5008);
        const auto p_same = apply_scratch(ctrl, 5000, 5000);
        CHECK(!p_same.need_prefill_realloc && p_same.active_scratch_cap == 5008);
        const auto p_dec = apply_scratch(ctrl, 4, 5000);
        CHECK(p_dec.target_pool == chonk::ScratchPool::Decode && p_dec.active_scratch_cap == 64);
        const auto p_rebind = apply_scratch(ctrl, 5000, 5000);
        CHECK(!p_rebind.need_prefill_realloc && p_rebind.rebind_active_ptrs && p_rebind.active_scratch_cap == 5008);
        CHECK(ctrl.graph_destroy_count == 0);
    }

    // Overflow-safe upper bound at INT_MAX: 16-aligned and idempotent on repeat calls.
    {
        chonk::DualScratchController ctrl;
        const auto p = apply_scratch(ctrl, INT_MAX, INT_MAX);
        CHECK(p.target_pool == chonk::ScratchPool::Prefill);
        CHECK(p.need_prefill_realloc);
        CHECK((p.active_scratch_cap & 15) == 0);
        CHECK(p.active_scratch_cap == (INT_MAX & ~15));
        const auto p2 = apply_scratch(ctrl, INT_MAX, INT_MAX);
        CHECK(!p2.need_prefill_realloc);
        CHECK(p2.active_scratch_cap == (INT_MAX & ~15));
        CHECK(ctrl.prefill_realloc_count == 1);
    }

    std::printf("[PASS] Test 11: Unaligned eff_chunk rounds Prefill scratch cap up to multiple of 16\n");
}

} // namespace

int main() {
    test_startup_and_non_wipe();
    test_geometric_growth_and_pointer_immutability();
    test_trunk_decode_after_prefill();
    test_graph_destroy_accounting_and_lazy_taps();
    test_mtp_aliasing_and_resolve_taps_offset();
    test_grow_scratch_spec_bytes();
    test_boundary_guards();
    test_oom_exception_safety();
    test_cli_multiturn_mtp_no_trunk_uaf();
    test_dflash_flush_staged_taps_after_dyn_morph();
    test_unaligned_prefill_chunk_aligned_to_16();
    std::printf("ALL SCRATCH POLICY TESTS PASSED!\n");
    return 0;
}
