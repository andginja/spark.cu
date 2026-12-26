#include "batched_suffix.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

using chonk::BatchedSuffixPlan;
using chonk::fill_batched_suffix_override;
using chonk::plan_batched_suffix_drafts;

int main() {
    static_assert(chonk::kMaxBatchedDraftTokens == 3, "batched verify supports 3 draft slots");

    // 1. Disabled/no suffix: preserve default MTP width and do not overwrite rows.
    {
        const int lens[3] = {0, 0, 0};
        const BatchedSuffixPlan p = plan_batched_suffix_drafts(lens, 3, 3);
        assert(p.uniform_k == 3 && !p.any_suffix && p.suffix_slots == 0);
        int32_t row[4] = {111, 222, 333, 444};
        assert(fill_batched_suffix_override(row, nullptr, 0, 3) == 0);
        assert(row[0] == 111 && row[1] == 222 && row[2] == 333 && row[3] == 444);
    }

    // 2. Mixed suffix lengths + MTP-only slot: truncate all to minimum common k.
    {
        const int lens[3] = {5, 2, 0};  // slot0 long suffix, slot1 short suffix, slot2 MTP-only
        const BatchedSuffixPlan p = plan_batched_suffix_drafts(lens, 3, 3);
        assert(p.any_suffix && p.suffix_slots == 2 && p.uniform_k == 2);

        int32_t row0[4] = {10, 700, 701, 702};
        const int32_t suf0[3] = {800, 801, 802};
        assert(fill_batched_suffix_override(row0, suf0, 5, p.uniform_k) == 2);
        assert(row0[0] == 10 && row0[1] == 800 && row0[2] == 801 && row0[3] == 702);

        int32_t row1[4] = {11, 0, 0, 0};
        const int32_t suf1[3] = {900, 901, 0};
        assert(fill_batched_suffix_override(row1, suf1, 2, p.uniform_k) == 2);
        assert(row1[0] == 11 && row1[1] == 900 && row1[2] == 901);

        // MTP-only slot has n_draft_override=0 -> MTP drafts truncated to uniform_k=2.
        int32_t row2[4] = {12, 0, 0, 0};
        assert(fill_batched_suffix_override(row2, suf0, 0, p.uniform_k) == 0);
        assert(row2[0] == 12 && row2[1] == 0 && row2[2] == 0 && row2[3] == 0);
    }

    // 3. Short suffix len=1 truncates all active slots (including longer suffix/MTP) to k=1.
    {
        const int lens[2] = {1, 3};
        const BatchedSuffixPlan p = plan_batched_suffix_drafts(lens, 2, 3);
        assert(p.any_suffix && p.uniform_k == 1);
        int32_t row[4] = {50, 111, 222, 333};
        const int32_t suf[3] = {999, 888, 777};
        assert(fill_batched_suffix_override(row, suf, 1, p.uniform_k) == 1);
        assert(row[0] == 50 && row[1] == 999 && row[2] == 222 && row[3] == 333);
    }

    // 4. Long proposals clamp to MTP default width (never exceed 3 verify draft slots).
    {
        const int lens[1] = {31};
        const BatchedSuffixPlan p = plan_batched_suffix_drafts(lens, 1, 3);
        assert(p.any_suffix && p.uniform_k == 3);
        int32_t row[4] = {7, 0, 0, 0};
        const int32_t suf[3] = {41, 42, 43};
        assert(fill_batched_suffix_override(row, suf, 31, p.uniform_k) == 3);
        assert(row[0] == 7 && row[1] == 41 && row[2] == 42 && row[3] == 43);
    }

    // 5. Safe padding when caller passes a shorter proposal than uniform_k: untouched slots
    //    keep their prior valid tokens instead of writing zeros/out-of-range ids.
    {
        int32_t row[4] = {60, 123, 456, 789};
        const int32_t suf[3] = {310, 311, 312};
        assert(fill_batched_suffix_override(row, suf, 2, 3) == 2);
        assert(row[0] == 60 && row[1] == 310 && row[2] == 311 && row[3] == 789);
    }

    // 6. Edge cases: zero/negative B or mtp_k.
    {
        const int lens[1] = {2};
        assert(plan_batched_suffix_drafts(lens, 0, 3).uniform_k == 3);
        assert(plan_batched_suffix_drafts(lens, 1, 0).uniform_k == 0);
        assert(plan_batched_suffix_drafts(lens, 1, 9).uniform_k == 2);
        { const int none[1] = {0}; assert(plan_batched_suffix_drafts(none, 1, 9).uniform_k == 3); }
    }

    std::puts("test_batched_suffix: ALL PASSED");
    return 0;
}
