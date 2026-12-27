#pragma once

#include <cstdint>

namespace chonk {

// Per-slot dynamic context rare-token ring for draft-head exact rescore.
inline constexpr int kDraftOovCap = 512;
// Bound the per-call prompt/emitted context scan to the most recent N tokens.
inline constexpr int kDraftContextScanMax = 8192;

inline int draft_context_scan_begin(int n, int max_scan = kDraftContextScanMax) {
    return (n > max_scan) ? (n - max_scan) : 0;
}

// Update the per-slot OOV ring with the most recent tokens. Short calls scan everything;
// long calls scan only the latest max_scan tokens. Existing ring entries are never cleared.
inline void update_draft_context_ring(
    int32_t* buf,
    int cap,
    int& cursor,
    const int32_t* tokens,
    int n,
    int vocab_size,
    const int32_t* vocab_to_draft_pos,
    int base_t0,
    int lat_end,
    int band0,
    int& latin_cnt,
    bool& use_latin_tier,
    int& band1_cnt,
    bool& use_band1_tier,
    bool& dirty,
    int max_scan = kDraftContextScanMax) {
    if (buf == nullptr || tokens == nullptr || vocab_to_draft_pos == nullptr ||
        cap <= 0 || n <= 0 || vocab_size <= 0) {
        return;
    }
    const int begin = draft_context_scan_begin(n, max_scan);
    // Tier hysteresis must still notice non-ASCII tokens anywhere in a long prompt even
    // when ring maintenance is bounded to the latest window. Count distinct Latin/Band-1
    // tokens across the full call (early + suffix combined); only threshold flags are
    // updated here, so the ring/counters below remain scoped to the scanned suffix.
    if (begin > 0 && (!use_latin_tier || !use_band1_tier)) {
        int32_t latin_seen[3] = {-1, -1, -1};
        int32_t band1_seen[3] = {-1, -1, -1};
        int n_latin_seen = 0, n_band1_seen = 0;
        for (int i = 0; i < n && (!use_latin_tier || !use_band1_tier); ++i) {
            const int32_t tok = tokens[i];
            if (tok < 0 || tok >= vocab_size) continue;
            const int pos = vocab_to_draft_pos[tok];
            if (pos < base_t0) continue;
            if (!use_latin_tier && lat_end > base_t0 && pos < lat_end) {
                bool seen = false;
                for (int j = 0; j < n_latin_seen; ++j) {
                    if (latin_seen[j] == tok) { seen = true; break; }
                }
                if (!seen && n_latin_seen < 3) latin_seen[n_latin_seen++] = tok;
                if (n_latin_seen >= 3) use_latin_tier = true;
            } else if (!use_band1_tier && pos >= band0) {
                bool seen = false;
                for (int j = 0; j < n_band1_seen; ++j) {
                    if (band1_seen[j] == tok) { seen = true; break; }
                }
                if (!seen && n_band1_seen < 3) band1_seen[n_band1_seen++] = tok;
                if (n_band1_seen >= 3) use_band1_tier = true;
            }
        }
    }
    for (int i = begin; i < n; ++i) {
        const int32_t tok = tokens[i];
        if (tok < 0 || tok >= vocab_size) continue;
        const int pos = vocab_to_draft_pos[tok];
        if (pos < base_t0) continue;  // Already inside fast Tier-0 W2 scan.
        bool found = false;
        for (int j = 0; j < cap; ++j) {
            if (buf[j] == tok) {
                found = true;
                break;
            }
        }
        if (!found) {
            buf[cursor] = tok;
            cursor = (cursor + 1) % cap;
            dirty = true;
            if (pos < lat_end && lat_end > base_t0) {
                ++latin_cnt;
                if (latin_cnt >= 3) use_latin_tier = true;
            } else if (pos >= band0) {
                // Hysteresis: sporadic Band-1 symbols stay on DynOOV exact FP8 rescore;
                // only expand MTP W2 scan to full shortlist after >= 3 distinct Band-1 tokens.
                ++band1_cnt;
                if (band1_cnt >= 3) use_band1_tier = true;
            }
        }
    }
}

}  // namespace chonk
