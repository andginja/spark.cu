#include "prefix_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace chonk;

#define CHECK(c)                                                                       \
    do {                                                                               \
        if (!(c)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c);        \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

static std::vector<int> collect_emitted_snaps(const PrefillChunkPlan& plan) {
    std::vector<int> out;
    for (const auto& c : plan.chunks) {
        if (c.inflight_snap_pos >= 0) out.push_back(c.inflight_snap_pos);
        if (c.end_snap) out.push_back(c.offset + c.length);
    }
    return out;
}

static void verify_plan_invariants(const PrefillChunkPlan& plan, int start, int total, int eff_chunk) {
    int cur = start;
    for (const auto& c : plan.chunks) {
        CHECK(c.offset == cur);
        CHECK(c.length > 0);
        CHECK(c.length <= eff_chunk);
        if (c.inflight_snap_pos >= 0) {
            CHECK(c.inflight_snap_pos > c.offset);
            CHECK(c.inflight_snap_pos < c.offset + c.length);
            CHECK(c.inflight_snap_local == c.inflight_snap_pos - c.offset);
            CHECK((c.inflight_snap_pos % kSnapAlign) == 0);
            CHECK((c.inflight_snap_local % kSnapAlign) == 0);
        } else {
            CHECK(c.inflight_snap_local == -1);
        }
        cur += c.length;
    }
    CHECK(cur == total);

    const auto emitted = collect_emitted_snaps(plan);
    CHECK(emitted == plan.snapshot_positions);
}

int main() {
    constexpr int kEffChunk = 32768;

    // 1. Exact verification across required prompt lengths:
    //    T in {8192, 32768, 65536, 131072, 262144, 42168}
    {
        const int test_Ts[] = {8192, 32768, 65536, 131072, 262144, 42168};
        for (int T : test_Ts) {
            const auto plan = plan_prefill_chunks_and_inflight_snap(
                /*start=*/0, T, /*shared_prefix=*/0, kEffChunk,
                /*auto_snap=*/true, /*allow_inflight_snap=*/true);
            verify_plan_invariants(plan, 0, T, kEffChunk);

            const int expected_chunks = (T + kEffChunk - 1) / kEffChunk;
            CHECK(static_cast<int>(plan.chunks.size()) == expected_chunks);

            // Every non-final chunk MUST be 128-aligned (full eff_chunk = 32768).
            for (size_t i = 0; i + 1 < plan.chunks.size(); ++i) {
                CHECK(plan.chunks[i].length == kEffChunk);
                CHECK((plan.chunks[i].length % 128) == 0);
            }

            // Final chunk MUST NEVER be split into a T-64 body + 64-token runt chunk!
            const auto& last = plan.chunks.back();
            const int expected_last_len = T - (expected_chunks - 1) * kEffChunk;
            CHECK(last.length == expected_last_len);
            if ((T % 128) == 0) {
                // For 128-aligned prompts (8192, 32768, 65536, 131072, 262144),
                // EVERY chunk including the final chunk stays 128-aligned for can_wr_wht16_nv4!
                CHECK((last.length % 128) == 0);
            }

            // Exact T-64 aligned snapshot position must be captured in-flight inside the final chunk!
            const int expected_tail_snap = (T - kSnapAlign) / kSnapAlign * kSnapAlign;
            CHECK(last.inflight_snap_pos == expected_tail_snap);
            CHECK(last.inflight_snap_local == expected_tail_snap - last.offset);
            CHECK(!last.end_snap);

            // Exact match against plan_snapshot_cuts(0, T, 0, kEffChunk)
            const auto ref_cuts = plan_snapshot_cuts(0, T, 0, kEffChunk);
            CHECK(plan.snapshot_positions == ref_cuts);

            std::printf("[OK] T=%6d -> %zu chunk(s), last_len=%5d (mod128=%2d), inflight_snap=%6d (local=%5d)\n",
                        T, plan.chunks.size(), last.length, last.length % 128,
                        last.inflight_snap_pos, last.inflight_snap_local);
        }
    }

    // 2. Verify exact snapshot positions for 65536, 131072, 262144
    {
        using V = std::vector<int>;
        const auto p64 = plan_prefill_chunks_and_inflight_snap(0, 65536, 0, 32768);
        CHECK(p64.chunks.size() == 2);
        CHECK(p64.chunks[0].length == 32768 && p64.chunks[0].end_snap && p64.chunks[0].inflight_snap_pos == -1);
        CHECK(p64.chunks[1].length == 32768 && !p64.chunks[1].end_snap && p64.chunks[1].inflight_snap_pos == 65472);
        CHECK(p64.chunks[1].inflight_snap_local == 32704);
        CHECK((p64.snapshot_positions == V{32768, 65472}));

        const auto p128 = plan_prefill_chunks_and_inflight_snap(0, 131072, 0, 32768);
        CHECK(p128.chunks.size() == 4);
        CHECK(p128.chunks[0].end_snap && p128.chunks[1].end_snap && p128.chunks[2].end_snap);
        CHECK(p128.chunks[3].length == 32768 && p128.chunks[3].inflight_snap_pos == 131008);
        CHECK(p128.chunks[3].inflight_snap_local == 32704);
        CHECK((p128.snapshot_positions == V{32768, 65536, 98304, 131008}));

        const auto p256 = plan_prefill_chunks_and_inflight_snap(0, 262144, 0, 32768);
        CHECK(p256.chunks.size() == 8);
        for (const auto& c : p256.chunks) CHECK(c.length == 32768);
        CHECK(p256.chunks[2].end_snap && p256.chunks[5].end_snap);
        CHECK(p256.chunks[7].inflight_snap_pos == 262080 && p256.chunks[7].inflight_snap_local == 32704);
        CHECK((p256.snapshot_positions == V{98304, 196608, 262080}));

        const auto p42 = plan_prefill_chunks_and_inflight_snap(0, 42168, 0, 32768);
        CHECK(p42.chunks.size() == 2);
        CHECK(p42.chunks[0].length == 32768 && p42.chunks[0].end_snap);
        CHECK(p42.chunks[1].length == 9400 && p42.chunks[1].inflight_snap_pos == 42048);
        CHECK(p42.chunks[1].inflight_snap_local == 9280);
        CHECK((p42.snapshot_positions == V{32768, 42048}));
    }

    // 3. Fallback when allow_inflight_snap == false (legacy pause-at-cut behavior preserved)
    {
        const auto p64_legacy = plan_prefill_chunks_and_inflight_snap(
            0, 65536, 0, 32768, /*auto_snap=*/true, /*allow_inflight_snap=*/false);
        verify_plan_invariants(p64_legacy, 0, 65536, 32768);
        CHECK(p64_legacy.chunks.size() == 3);
        CHECK(p64_legacy.chunks[0].length == 32768 && p64_legacy.chunks[0].end_snap);
        CHECK(p64_legacy.chunks[1].length == 32704 && p64_legacy.chunks[1].end_snap);
        CHECK(p64_legacy.chunks[2].length == 64 && !p64_legacy.chunks[2].end_snap);
    }

    // 4. Snapshot budget filtering + max_chunk_override + fork cut + sweep
    {
        const auto p_bud = plan_prefill_chunks_and_inflight_snap(
            0, 65536, 0, 32768, true, true, /*snapshot_budget=*/32768);
        verify_plan_invariants(p_bud, 0, 65536, 32768);
        CHECK(p_bud.chunks.size() == 2);
        CHECK(p_bud.chunks[0].end_snap);
        CHECK(p_bud.chunks[1].inflight_snap_pos == -1);
        CHECK(p_bud.snapshot_positions.size() == 1 && p_bud.snapshot_positions[0] == 32768);

        // Two interior cuts inside one chunk (fork=1984 and tail=2880 in T=3000):
        // splits at 1984 and captures 2880 in-flight inside [1984, 3000)!
        const auto p_fork = plan_prefill_chunks_and_inflight_snap(0, 3000, 2010, 4096);
        verify_plan_invariants(p_fork, 0, 3000, 4096);
        CHECK(p_fork.chunks.size() == 2);
        CHECK(p_fork.chunks[0].offset == 0 && p_fork.chunks[0].length == 1984 && p_fork.chunks[0].end_snap);
        CHECK(p_fork.chunks[1].offset == 1984 && p_fork.chunks[1].length == 1016 &&
              p_fork.chunks[1].inflight_snap_pos == 2880 && p_fork.chunks[1].inflight_snap_local == 896);

        // Sweep across eff_chunk in {4096, 8192, 16384, 32768} and varied T
        for (int eff : {4096, 8192, 16384, 32768}) {
            for (int T : {128, 1024, 4096, 8192, 16384, 32768, 32896, 42168, 65536, 131072, 262144}) {
                const auto p = plan_prefill_chunks_and_inflight_snap(0, T, 0, eff);
                verify_plan_invariants(p, 0, T, eff);
                if ((T % 128) == 0) {
                    for (const auto& c : p.chunks) {
                        CHECK((c.length % 128) == 0);
                    }
                }
            }
        }
    }

    // 5. A scheduler span can cross the snapshot budget after a partial restore.
    {
        constexpr int pool = 2097152, budget = 524288;
        CHECK(plan_budget_cut(0, 192, 256, 15 * 64) == 192); // round down in pages
        CHECK(plan_budget_cut(0, 128, 256, 3 * 64) == 0);
        for (int total : {budget - 1, budget, budget + 1, 650000}) {
            for (int start : {0, 32704, 511354, budget, budget + 1}) {
                int saves = 0;
                for (int off = start; off < total; off += 32768) {
                    const int end = std::min(off + 32768, total);
                    if (const int cut = plan_budget_cut(off, end, total, pool)) {
                        CHECK(cut == budget && off < cut && cut <= end);
                        ++saves;
                    }
                }
                CHECK(saves == (start < budget && budget < total));
            }
        }
    }

    std::printf("[PASS] test_v12_prefix_plan: all alignment and in-flight snapshot invariants verified!\n");
    return 0;
}
