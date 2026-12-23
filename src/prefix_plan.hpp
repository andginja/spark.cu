// Host-only policy for the prefix cache: where to take snapshots during prefill.
//
// GDP layers are recurrent, so a prefix can only be resumed at a position where a snapshot was taken.
#pragma once

#include <algorithm>
#include <vector>

namespace chonk {

static constexpr int kSnapAlign = 64;          // KV page size: aligned snapshots never share a half-filled page
static constexpr int kSnapMinPrompt = 256;     // shorter prompts are cheaper to prefill than to track
static constexpr int kSnapMinGenerated = 64;   // shorter replies are cheaper to prefill than to track
static constexpr int kSnapMaxBoundary = 3;     // evenly spaced snapshots inside one long prefill

// Positions strictly inside (start, total) where prefill must pause for a snapshot, ascending.
// The snapshot at `total` itself needs no pause and is not listed.
//   start:         tokens restored from the cache (0 = cold)
//   shared_prefix: longest prefix this prompt shares with any cached prompt, resumable or not
inline std::vector<int> plan_snapshot_cuts(int start, int total, int shared_prefix, int chunk) {
    std::vector<int> cuts;
    if (total < kSnapMinPrompt || chunk <= 0) return cuts;
    auto add = [&](int p) {
        if (p > start && p < total) cuts.push_back(p);
    };

    // Another prompt already diverged here (shared system prompt/tools, edited history): expect it again.
    const int fork = std::min(shared_prefix, total - 1) / kSnapAlign * kSnapAlign;
    if (fork - start >= kSnapMinPrompt) add(fork);

    // Same long prompt with a different last line.
    if (start == 0 && total >= 1024) add((total - kSnapAlign) / kSnapAlign * kSnapAlign);

    // Long prefills: a few resume points on natural chunk boundaries, not one per chunk, which would
    // evict every other conversation from the cache.
    const int chunks = (total - start - 1) / chunk;
    if (chunks > 0) {
        const int stride = (chunks + kSnapMaxBoundary - 1) / kSnapMaxBoundary * chunk;
        for (int p = start + stride; p < total; p += stride) add(p);
    }

    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    return cuts;
}

} // namespace chonk
