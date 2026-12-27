#include "draft_context.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

using chonk::draft_context_scan_begin;
using chonk::update_draft_context_ring;

static bool contains(const int32_t* buf, int cap, int32_t tok) {
    for (int i = 0; i < cap; ++i) {
        if (buf[i] == tok) return true;
    }
    return false;
}

int main() {
    static_assert(chonk::kDraftOovCap == 512, "expected 512 entry OOV ring");
    static_assert(chonk::kDraftContextScanMax == 8192, "expected 8192 token scan bound");

    const int V = 1200;
    const int cap = chonk::kDraftOovCap;
    const int base_t0 = 100;  // tokens < 100 are Tier-0 (ignored for OOV ring)
    const int lat_end = 150;  // tokens 100..149 are Latin-tier OOV
    const int band0 = 500;    // tokens >= 500 are Band-1 OOV
    std::vector<int32_t> vocab_to_pos(V);
    std::iota(vocab_to_pos.begin(), vocab_to_pos.end(), 0);

    // 1. Short calls scan the whole vector; existing ring entries are preserved.
    {
        std::vector<int32_t> buf(cap, -1);
        int cursor = 0, latin_cnt = 0, band1_cnt = 0;
        bool use_latin = false, use_band1 = false, dirty = false;
        const int32_t short_toks[] = {700, 0, 701};
        update_draft_context_ring(buf.data(), cap, cursor, short_toks, 3, V, vocab_to_pos.data(),
                                  base_t0, lat_end, band0, latin_cnt, use_latin,
                                  band1_cnt, use_band1, dirty);
        assert(contains(buf.data(), cap, 700));
        assert(contains(buf.data(), cap, 701));
        assert(!contains(buf.data(), cap, 0));  // Tier-0 token ignored
        assert(cursor == 2 && band1_cnt == 2 && dirty);

        const int32_t more[] = {702};
        update_draft_context_ring(buf.data(), cap, cursor, more, 1, V, vocab_to_pos.data(),
                                  base_t0, lat_end, band0, latin_cnt, use_latin,
                                  band1_cnt, use_band1, dirty);
        assert(contains(buf.data(), cap, 700));  // old entry not cleared
        assert(contains(buf.data(), cap, 701));
        assert(contains(buf.data(), cap, 702));
        assert(cursor == 3 && band1_cnt == 3 && use_band1);
    }

    // 2. Long calls scan only the latest 8192 tokens (indices < n-8192 are skipped).
    {
        const int n = chonk::kDraftContextScanMax + 5;  // 8197; begin = 5
        std::vector<int32_t> toks(n, 0);
        toks[0] = 600;      // skipped
        toks[1] = 750;      // skipped
        toks[4] = 751;      // skipped (just before window)
        toks[5] = 601;      // included (first scanned)
        toks[4096] = 603;   // included
        toks[n - 1] = 602;  // included (last)

        std::vector<int32_t> buf(cap, -1);
        int cursor = 0, latin_cnt = 0, band1_cnt = 0;
        bool use_latin = false, use_band1 = false, dirty = false;
        update_draft_context_ring(buf.data(), cap, cursor, toks.data(), n, V, vocab_to_pos.data(),
                                  base_t0, lat_end, band0, latin_cnt, use_latin,
                                  band1_cnt, use_band1, dirty);
        assert(!contains(buf.data(), cap, 600));
        assert(!contains(buf.data(), cap, 750));
        assert(!contains(buf.data(), cap, 751));
        assert(contains(buf.data(), cap, 601));
        assert(contains(buf.data(), cap, 603));
        assert(contains(buf.data(), cap, 602));
        assert(cursor == 3 && band1_cnt == 3 && use_band1 && dirty);
        assert(draft_context_scan_begin(100) == 0);
        assert(draft_context_scan_begin(n) == 5);
        assert(draft_context_scan_begin(chonk::kDraftContextScanMax) == 0);
    }

    // 3. Latin-tier hysteresis requires 3 distinct Latin OOV tokens in scanned context.
    {
        std::vector<int32_t> buf(cap, -1);
        int cursor = 0, latin_cnt = 0, band1_cnt = 0;
        bool use_latin = false, use_band1 = false, dirty = false;
        const int32_t t2[] = {100, 101};
        update_draft_context_ring(buf.data(), cap, cursor, t2, 2, V, vocab_to_pos.data(),
                                  base_t0, lat_end, band0, latin_cnt, use_latin,
                                  band1_cnt, use_band1, dirty);
        assert(latin_cnt == 2 && !use_latin);
        const int32_t t3[] = {102};
        update_draft_context_ring(buf.data(), cap, cursor, t3, 1, V, vocab_to_pos.data(),
                                  base_t0, lat_end, band0, latin_cnt, use_latin,
                                  band1_cnt, use_band1, dirty);
        assert(latin_cnt == 3 && use_latin);
        // Band0 non-Latin tokens are stored in ring but do not trip Latin/Band1 counters.
        const int32_t tb0[] = {200, 201};
        update_draft_context_ring(buf.data(), cap, cursor, tb0, 2, V, vocab_to_pos.data(),
                                  base_t0, lat_end, band0, latin_cnt, use_latin,
                                  band1_cnt, use_band1, dirty);
        assert(contains(buf.data(), cap, 200) && contains(buf.data(), cap, 201));
        assert(latin_cnt == 3 && band1_cnt == 0);
    }

    // 4. Ring wraps at 512 unique OOV entries and evicts the oldest entries.
    {
        std::vector<int32_t> toks(520);
        for (int i = 0; i < 520; ++i) toks[i] = 600 + i;  // all Band-1, unique
        std::vector<int32_t> buf(cap, -1);
        int cursor = 0, latin_cnt = 0, band1_cnt = 0;
        bool use_latin = false, use_band1 = false, dirty = false;
        update_draft_context_ring(buf.data(), cap, cursor, toks.data(), 520, V, vocab_to_pos.data(),
                                  base_t0, lat_end, band0, latin_cnt, use_latin,
                                  band1_cnt, use_band1, dirty);
        assert(cursor == 8);
        assert(!contains(buf.data(), cap, 600));
        assert(!contains(buf.data(), cap, 607));
        assert(contains(buf.data(), cap, 608));
        assert(contains(buf.data(), cap, 1119));
        assert(band1_cnt == 520 && use_band1);
    }

    // 5. Duplicates are not re-inserted into the ring or double-counted.
    {
        std::vector<int32_t> buf(cap, -1);
        int cursor = 0, latin_cnt = 0, band1_cnt = 0;
        bool use_latin = false, use_band1 = false, dirty = false;
        const int32_t dups[] = {900, 900, 900, 900};
        update_draft_context_ring(buf.data(), cap, cursor, dups, 4, V, vocab_to_pos.data(),
                                  base_t0, lat_end, band0, latin_cnt, use_latin,
                                  band1_cnt, use_band1, dirty);
        assert(cursor == 1 && band1_cnt == 1 && dirty);
    }

    // 6. Early non-ASCII prompt tokens (before the 8192 scan window) still trigger
    //    Latin/Band-1 tier hysteresis, while staying out of the bounded OOV ring.
    {
        const int n = chonk::kDraftContextScanMax + 6;
        std::vector<int32_t> toks(n, 0);
        toks[0] = 100; toks[1] = 101; toks[2] = 102;  // Latin tier, before window
        toks[3] = 600; toks[4] = 601; toks[5] = 602;  // Band-1, before window
        std::vector<int32_t> buf(cap, -1);
        int cursor = 0, latin_cnt = 0, band1_cnt = 0;
        bool use_latin = false, use_band1 = false, dirty = false;
        update_draft_context_ring(buf.data(), cap, cursor, toks.data(), n, V, vocab_to_pos.data(),
                                  base_t0, lat_end, band0, latin_cnt, use_latin,
                                  band1_cnt, use_band1, dirty);
        assert(use_latin && use_band1);
        assert(!dirty && cursor == 0 && latin_cnt == 0 && band1_cnt == 0);
        assert(!contains(buf.data(), cap, 100) && !contains(buf.data(), cap, 600));
    }

    // 7. Combined early + suffix distinct tokens still reach the 3-token tier threshold
    //    when neither region alone contains 3 distinct symbols of that tier.
    {
        const int n = chonk::kDraftContextScanMax + 6;
        std::vector<int32_t> toks(n, 0);
        toks[0] = 100;            // Latin, before window
        toks[1] = 600;            // Band-1, before window
        toks[n - 4] = 101;        // Latin, suffix
        toks[n - 3] = 601;        // Band-1, suffix
        toks[n - 2] = 102;        // Latin, suffix
        toks[n - 1] = 602;        // Band-1, suffix
        std::vector<int32_t> buf(cap, -1);
        int cursor = 0, latin_cnt = 0, band1_cnt = 0;
        bool use_latin = false, use_band1 = false, dirty = false;
        update_draft_context_ring(buf.data(), cap, cursor, toks.data(), n, V, vocab_to_pos.data(),
                                  base_t0, lat_end, band0, latin_cnt, use_latin,
                                  band1_cnt, use_band1, dirty);
        assert(use_latin && use_band1);
        assert(dirty && cursor == 4 && latin_cnt == 2 && band1_cnt == 2);
        assert(!contains(buf.data(), cap, 100) && !contains(buf.data(), cap, 600));
        assert(contains(buf.data(), cap, 101) && contains(buf.data(), cap, 102));
        assert(contains(buf.data(), cap, 601) && contains(buf.data(), cap, 602));
    }

    std::puts("test_draft_context: ALL PASSED");
    return 0;
}
