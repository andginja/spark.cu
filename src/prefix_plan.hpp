// Host-only policy for the prefix cache: where to take snapshots, and how images enter the cache key.
//
// GDP layers are recurrent, so a prefix can only be resumed at a position where a snapshot was taken.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace chonk {

static constexpr int kSnapAlign = 64;          // KV page size: aligned snapshots never share a half-filled page
static constexpr int kSnapMinPrompt = 256;     // shorter prompts are cheaper to prefill than to track
static constexpr int kSnapMinGenerated = 64;   // shorter replies are cheaper to prefill than to track
static constexpr int kSnapMaxBoundary = 3;     // evenly spaced snapshots inside one long prefill

// Match the quarter-pool page limit in save_prefix_snapshot_into. Only the span
// reaching that limit needs a cut, and only if the full prompt won't fit.
inline int plan_budget_cut(int start, int end, int total, int pool_tokens) {
    const int budget = (pool_tokens / kSnapAlign / 4) * kSnapAlign;
    return start < budget && budget <= end && budget < total ? budget : 0;
}

// Page-aligned position where this prompt diverges from a cached one (shared system prompt/tools, edited
// history), or 0 if a snapshot there would save too little over resuming at `start`.
inline int plan_fork_cut(int start, int total, int shared_prefix) {
    if (total < kSnapMinPrompt) return 0;
    const int fork = std::min(shared_prefix, total - 1) / kSnapAlign * kSnapAlign;
    return fork - start >= kSnapMinPrompt ? fork : 0;
}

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
    if (const int fork = plan_fork_cut(start, total, shared_prefix)) add(fork);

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

struct PrefillChunkStep {
    int  offset = 0;               // global token start offset in [start, total)
    int  length = 0;               // number of tokens in this chunk (> 0)
    int  inflight_snap_pos = -1;   // global token count to snapshot in-flight (-1 = none)
    int  inflight_snap_local = -1; // chunk-local token count (inflight_snap_pos - offset), in (0, length)
    bool end_snap = false;         // true if a planned interior snapshot cut lands at offset + length
};

struct PrefillChunkPlan {
    std::vector<PrefillChunkStep> chunks;
    std::vector<int>              snapshot_positions; // all planned interior snapshot positions (in-flight + end_snap), ascending
};

// Plan prefill chunks and in-flight mid-chunk GDP/KV snapshots without splitting the final chunk
// into an unaligned (T - 64) body + 64-token runt chunk.
//
// For multi-chunk prefills (T > eff_chunk, e.g. 65536, 131072, 262144), keeping the final chunk
// unbroken preserves `chunk % 128 == 0` required by `can_wr_wht16_nv4` while still capturing the
// exact `T - 64` (64-aligned) GDP + KV snapshot in-flight inside that chunk.
inline PrefillChunkPlan plan_prefill_chunks_and_inflight_snap(
    int  start,
    int  total,
    int  shared_prefix,
    int  eff_chunk,
    bool auto_snap = true,
    bool allow_inflight_snap = true,
    int  snapshot_budget = 0,
    int  max_chunk_override = 0) {
    PrefillChunkPlan plan;
    if (total <= start || eff_chunk <= 0) return plan;

    const int chunk_cap = (max_chunk_override > 0 && max_chunk_override < eff_chunk)
                              ? max_chunk_override
                              : eff_chunk;
    if (chunk_cap <= 0) return plan;

    std::vector<int> cuts;
    if (auto_snap) {
        cuts = plan_snapshot_cuts(start, total, shared_prefix, eff_chunk);
        if (snapshot_budget > 0) {
            cuts.erase(
                std::remove_if(cuts.begin(), cuts.end(),
                               [snapshot_budget](int cut) { return cut > snapshot_budget; }),
                cuts.end());
        }
    }
    plan.snapshot_positions = cuts;

    size_t cut_i = 0;
    int off = start;
    while (off < total) {
        while (cut_i < cuts.size() && cuts[cut_i] <= off) ++cut_i;

        const int natural_end = std::min(total, off + chunk_cap);

        size_t in_end = cut_i;
        while (in_end < cuts.size() && cuts[in_end] < natural_end) ++in_end;
        const size_t n_inside = in_end - cut_i;

        PrefillChunkStep step;
        step.offset = off;

        if (n_inside == 0) {
            step.length = natural_end - off;
            if (cut_i < cuts.size() && cuts[cut_i] == natural_end) {
                step.end_snap = true;
                ++cut_i;
            }
        } else if (allow_inflight_snap && n_inside == 1 &&
                   (cuts[cut_i] % kSnapAlign) == 0 &&
                   ((cuts[cut_i] - off) % kSnapAlign) == 0 &&
                   (cuts[cut_i] - off) >= kSnapAlign) {
            // Keep the chunk unbroken (preserving 128-token alignment) and capture this cut in-flight.
            step.length = natural_end - off;
            step.inflight_snap_pos = cuts[cut_i];
            step.inflight_snap_local = cuts[cut_i] - off;
            ++cut_i;
            if (cut_i < cuts.size() && cuts[cut_i] == natural_end) {
                step.end_snap = true;
                ++cut_i;
            }
        } else {
            // In-flight capture disabled, unaligned relative to `off`, or >= 2 interior cuts in one chunk:
            // pause at the first cut; any subsequent single interior cut folds in-flight in the next chunk.
            step.length = cuts[cut_i] - off;
            step.end_snap = true;
            ++cut_i;
        }

        plan.chunks.push_back(step);
        off += step.length;
    }

    return plan;
}

struct ImageDigest {
    uint64_t a = 0;
    uint64_t b = 0;
    bool operator<(const ImageDigest& o) const { return a != o.a ? a < o.a : b < o.b; }
};

inline ImageDigest digest_image(const std::string& encoded) {
    ImageDigest d{0xcbf29ce484222325ULL, 0x9e3779b97f4a7c15ULL ^ encoded.size()};
    for (unsigned char c : encoded) {
        d.a = (d.a ^ c) * 0x100000001b3ULL;
        d.b = (d.b + c) * 0xff51afd7ed558ccdULL;
        d.b ^= d.b >> 32;
    }
    return d;
}

// Every image expands to the same [IMG] token, so the cache key replaces each one with an id derived from
// the image content. The id is negative: it never equals a real token, and must never be fed to the model.
inline int32_t image_key_token(const ImageDigest& d, uint32_t index) {
    uint64_t x = d.a ^ (d.b + index * 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return static_cast<int32_t>(static_cast<uint32_t>(x) | 0x80000000u);
}

} // namespace chonk
