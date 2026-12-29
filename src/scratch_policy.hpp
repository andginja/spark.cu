// Host-only policy and state machine for dual-pool scratch & hidden buffer management.
//
// Keeps a fixed <=64-token decode pool at constant device addresses for the engine's lifetime so
// startup-prewarmed CUDA Graphs are never invalidated by >64-token prefill growth, while growing
// the >64-token prefill pool geometrically via standard cudaMalloc.
//
// Exception safety: plan_scratch() and plan_hidden() are const and never mutate controller state;
// callers commit state transitions only after cudaMalloc succeeds via commit_scratch() / commit_hidden(),
// and call invalidate_*() before freeing an existing prefill pool so an OOM mid-growth never leaves
// stale capacities or dangling device pointers.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace chonk {

static constexpr int kDecodeScratchCap = 64;
static constexpr int kDecodeHiddenCap = 64;
static constexpr int kPrefillHiddenMinCap = 512;

enum class ScratchPool : uint8_t {
    None = 0,
    Decode = 1,
    Prefill = 2,
};

struct GrowScratchSpec {
    size_t bytes_per_row = 0;
    int row_cap = 0;
    bool is_v8_tiles = false;

    size_t bytes_for(size_t B, size_t num_experts = 0) const {
        if (is_v8_tiles) {
            const size_t tiles = num_experts + (B * 10ULL + 127ULL) / 128ULL;
            return tiles * bytes_per_row;
        }
        const size_t rows = (row_cap > 0) ? std::min<size_t>(B, static_cast<size_t>(row_cap)) : B;
        return rows * bytes_per_row;
    }
};

// Overflow-safe round-up to a multiple of 16, clamped to max_cap.
inline int align16_clamped(int x, int max_cap) {
    if (x <= 0 || max_cap <= 0) return 0;
    const int64_t aligned = (static_cast<int64_t>(x) + 15) & ~int64_t{15};
    return static_cast<int>(std::min<int64_t>(aligned, static_cast<int64_t>(max_cap)));
}

// Exact power-of-2 growth rounded up to a multiple of 16, clamped to [min_cap, max_cap].
inline int next_geometric_scratch_cap(int req, int current_cap, int min_cap, int max_cap) {
    if (max_cap <= 0) return 0;
    if (min_cap > max_cap) return max_cap;

    const int safe_req = std::min(std::max(req, 1), max_cap);
    const int aligned_req = align16_clamped(safe_req, max_cap);
    const int target = std::clamp(aligned_req, min_cap, max_cap);

    int cap = std::max(current_cap, min_cap);
    if (cap > 0 && (cap & 15) != 0) {
        cap = align16_clamped(cap, max_cap);
    }
    while (cap < target) {
        if (cap <= 0) {
            cap = std::min(16, max_cap);
            continue;
        }
        if (cap > max_cap / 2) {
            cap = max_cap;
            break;
        }
        cap *= 2;
    }
    return std::clamp(cap, min_cap, max_cap);
}

// Exact power-of-2 growth from min_cap (512) clamped to [min_cap, max_cap].
inline int next_geometric_hidden_cap(int req, int current_cap, int min_cap, int max_cap) {
    if (max_cap <= 0) return 0;
    if (min_cap > max_cap) return max_cap;

    const int target = std::clamp(req, min_cap, max_cap);
    int cap = std::max(current_cap, min_cap);
    while (cap < target) {
        if (cap <= 0) {
            cap = std::min(1, max_cap);
            continue;
        }
        if (cap > max_cap / 2) {
            cap = max_cap;
            break;
        }
        cap *= 2;
    }
    return std::clamp(cap, min_cap, max_cap);
}

struct TapsOffsetMatch {
    const void* base = nullptr;
    size_t row_offset = 0;

    bool matched() const { return base != nullptr; }
};

// Matches a hidden pointer against either the decode or prefill hidden buffer range [base, base + cap * row_bytes)
// and returns the corresponding 3-tap pool base and token row offset.
inline TapsOffsetMatch resolve_taps_offset(
    const void* h_ptr,
    size_t hidden_row_bytes,
    const void* decode_hidden_base,
    int decode_hidden_cap,
    const void* decode_taps_base,
    const void* prefill_hidden_base,
    int prefill_hidden_cap,
    const void* prefill_taps_base) {

    if (h_ptr == nullptr || hidden_row_bytes == 0) return {};
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(h_ptr);

    auto try_pool = [&](const void* h_base, int cap, const void* t_base) -> TapsOffsetMatch {
        if (h_base == nullptr || t_base == nullptr || cap <= 0) return {};
        const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(h_base);
        const std::uintptr_t span = static_cast<std::uintptr_t>(cap) * hidden_row_bytes;
        if (addr >= base_addr && (addr - base_addr) < span) {
            const std::uintptr_t diff = addr - base_addr;
            if ((diff % hidden_row_bytes) == 0) {
                return TapsOffsetMatch{t_base, static_cast<size_t>(diff / hidden_row_bytes)};
            }
        }
        return {};
    };

    if (const auto m = try_pool(decode_hidden_base, decode_hidden_cap, decode_taps_base); m.matched()) {
        return m;
    }
    return try_pool(prefill_hidden_base, prefill_hidden_cap, prefill_taps_base);
}

struct ScratchPlan {
    bool need_fixed_alloc = false;
    bool need_decode_alloc = false;
    bool need_prefill_realloc = false;
    int new_cap = 0;
    int active_scratch_cap = 0;
    ScratchPool target_pool = ScratchPool::None;
    bool rebind_active_ptrs = false;
    bool sync_before_free = false;
};

struct HiddenPlan {
    bool need_decode_alloc = false;
    bool need_decode_taps_only = false;
    bool need_prefill_trunk_realloc = false;
    bool need_prefill_mtp_realloc = false;
    int new_decode_cap = 0;
    int new_prefill_trunk_cap = 0;
    int new_prefill_mtp_cap = 0;
    bool new_decode_has_taps = false;
    bool new_prefill_has_taps = false;
    int active_hidden_cap = 0;
    ScratchPool target_pool = ScratchPool::None;
    bool mtp_only_write = false;
    bool rebind_trunk_ptrs = false;
    bool rebind_mtp_out_ptr = false;
    bool need_graph_destroy = false;
    bool sync_before_free_trunk = false;
    bool sync_before_free_mtp = false;
};

struct DualScratchController {
    bool fixed_allocated = false;
    int decode_cap = 0;
    int prefill_cap = 0;
    ScratchPool active_scratch_pool = ScratchPool::None;

    int decode_hidden_cap = 0;
    int prefill_hidden_cap = 0;   // capacity of prefill_hidden_.final_hidden & eagle3_taps
    int prefill_mtp_out_cap = 0;  // independent capacity of prefill_hidden_.mtp_h_out
    ScratchPool active_hidden_pool = ScratchPool::None;
    ScratchPool active_mtp_out_pool = ScratchPool::None;
    bool decode_has_taps = false;
    bool prefill_has_taps = false;

    uint64_t graph_destroy_count = 0;
    uint64_t prefill_realloc_count = 0;
    uint64_t hidden_realloc_count = 0;

    // Non-mutating plan computation; caller commits via commit_scratch() after allocations succeed.
    ScratchPlan plan_scratch(int T, int eff_chunk) const {
        ScratchPlan plan;
        plan.need_fixed_alloc = !fixed_allocated;

        constexpr int kMaxAligned16 = std::numeric_limits<int>::max() & ~15;
        const int safe_eff_chunk = (eff_chunk > 0) ? std::min(eff_chunk, kMaxAligned16) : kDecodeScratchCap;
        const int req = std::min(std::max(T, 1), safe_eff_chunk);
        const ScratchPool target = (req <= kDecodeScratchCap) ? ScratchPool::Decode : ScratchPool::Prefill;
        plan.target_pool = target;

        if (target == ScratchPool::Decode) {
            if (decode_cap == 0) {
                plan.need_decode_alloc = true;
                plan.new_cap = kDecodeScratchCap;
                plan.rebind_active_ptrs = true;
                plan.active_scratch_cap = kDecodeScratchCap;
            } else {
                plan.rebind_active_ptrs = (active_scratch_pool != ScratchPool::Decode);
                plan.active_scratch_cap = decode_cap;
            }
            return plan;
        }

        if (prefill_cap == 0 || req > prefill_cap) {
            // Round the prefill upper bound up to a multiple of 16 so padded-M cublasLt GEMMs
            // (M_pad = (M + 15) & ~15) never overrun scratch rows when eff_chunk is not 16-aligned.
            const int aligned_eff_chunk = (safe_eff_chunk + 15) & ~15;
            const int min_prefill_cap = std::min(kDecodeScratchCap * 2, aligned_eff_chunk);
            const int next_cap = next_geometric_scratch_cap(req, prefill_cap, min_prefill_cap, aligned_eff_chunk);
            plan.need_prefill_realloc = true;
            plan.new_cap = next_cap;
            plan.sync_before_free = (prefill_cap > 0);
            plan.rebind_active_ptrs = true;
            plan.active_scratch_cap = next_cap;
        } else {
            plan.rebind_active_ptrs = (active_scratch_pool != ScratchPool::Prefill);
            plan.active_scratch_cap = prefill_cap;
        }
        return plan;
    }

    void commit_fixed_allocated() {
        fixed_allocated = true;
    }

    // Call before freeing prefill_scratch_ptrs_ so an OOM mid-reallocation leaves state consistent.
    void invalidate_prefill_scratch() {
        prefill_cap = 0;
        if (active_scratch_pool == ScratchPool::Prefill) {
            active_scratch_pool = (decode_cap > 0) ? ScratchPool::Decode : ScratchPool::None;
        }
    }

    void commit_scratch(const ScratchPlan& plan) {
        if (plan.need_fixed_alloc) fixed_allocated = true;
        if (plan.need_decode_alloc) decode_cap = plan.new_cap;
        if (plan.need_prefill_realloc) {
            prefill_cap = plan.new_cap;
            ++prefill_realloc_count;
        }
        active_scratch_pool = plan.target_pool;
    }

    // Non-mutating plan computation; caller commits via commit_hidden() after allocations succeed.
    // When mtp_only_write == true, prefill_hidden_.final_hidden and eagle3_taps are NEVER freed or resized,
    // preserving caller-held device pointers into prefill_hidden_ (e.g. multi-turn prefix snapshots).
    HiddenPlan plan_hidden(int total_T, int max_seq_len, bool need_e3_taps, bool mtp_only_write) const {
        HiddenPlan plan;
        plan.mtp_only_write = mtp_only_write;
        plan.new_decode_has_taps = decode_has_taps;
        plan.new_prefill_has_taps = prefill_has_taps;

        const int raw_T = std::max(total_T, 1);
        const int safe_T = (max_seq_len > 0) ? std::min(raw_T, max_seq_len) : raw_T;
        const ScratchPool target = (safe_T <= kDecodeHiddenCap) ? ScratchPool::Decode : ScratchPool::Prefill;
        plan.target_pool = target;

        if (target == ScratchPool::Decode) {
            int next_decode_cap = decode_hidden_cap;
            if (decode_hidden_cap == 0) {
                next_decode_cap = kDecodeHiddenCap;
                plan.need_decode_alloc = true;
                plan.new_decode_cap = next_decode_cap;
                plan.new_decode_has_taps = need_e3_taps;
                plan.rebind_mtp_out_ptr = true;
                if (!mtp_only_write) {
                    plan.rebind_trunk_ptrs = true;
                }
            } else if (!mtp_only_write && need_e3_taps && !decode_has_taps) {
                plan.need_decode_taps_only = true;
                plan.new_decode_cap = decode_hidden_cap;
                plan.new_decode_has_taps = true;
                plan.need_graph_destroy = true;
                plan.rebind_trunk_ptrs = true;
            }

            if (!mtp_only_write) {
                if (active_hidden_pool != ScratchPool::Decode) plan.rebind_trunk_ptrs = true;
                if (active_mtp_out_pool != ScratchPool::Decode) plan.rebind_mtp_out_ptr = true;
                plan.active_hidden_cap = next_decode_cap;
            } else {
                if (active_mtp_out_pool != ScratchPool::Decode) plan.rebind_mtp_out_ptr = true;
                plan.active_hidden_cap =
                    (active_hidden_pool == ScratchPool::Prefill) ? prefill_hidden_cap :
                    (active_hidden_pool == ScratchPool::Decode)  ? next_decode_cap : 0;
            }
            return plan;
        }

        const int upper = (max_seq_len > 0) ? max_seq_len : safe_T;
        const int min_hidden_cap = std::min(kPrefillHiddenMinCap, upper);
        int next_trunk_cap = prefill_hidden_cap;
        int next_mtp_cap = prefill_mtp_out_cap;

        if (!mtp_only_write) {
            if (prefill_hidden_cap == 0 || safe_T > prefill_hidden_cap || (need_e3_taps && !prefill_has_taps)) {
                next_trunk_cap = next_geometric_hidden_cap(safe_T, prefill_hidden_cap, min_hidden_cap, upper);
                plan.need_prefill_trunk_realloc = true;
                plan.new_prefill_trunk_cap = next_trunk_cap;
                plan.new_prefill_has_taps = prefill_has_taps || need_e3_taps;
                plan.sync_before_free_trunk = (prefill_hidden_cap > 0);
            }
        }

        if (prefill_mtp_out_cap == 0 || safe_T > prefill_mtp_out_cap) {
            next_mtp_cap = next_geometric_hidden_cap(safe_T, prefill_mtp_out_cap, min_hidden_cap, upper);
            plan.need_prefill_mtp_realloc = true;
            plan.new_prefill_mtp_cap = next_mtp_cap;
            plan.sync_before_free_mtp = (prefill_mtp_out_cap > 0);
        }

        if (!mtp_only_write) {
            plan.rebind_trunk_ptrs = (active_hidden_pool != ScratchPool::Prefill || plan.need_prefill_trunk_realloc);
            plan.rebind_mtp_out_ptr = (active_mtp_out_pool != ScratchPool::Prefill || plan.need_prefill_mtp_realloc);
            plan.active_hidden_cap = next_trunk_cap;
        } else {
            plan.rebind_trunk_ptrs = false;
            plan.rebind_mtp_out_ptr = (active_mtp_out_pool != ScratchPool::Prefill || plan.need_prefill_mtp_realloc);
            plan.active_hidden_cap =
                (active_hidden_pool == ScratchPool::Prefill) ? prefill_hidden_cap :
                (active_hidden_pool == ScratchPool::Decode)  ? decode_hidden_cap : 0;
        }
        return plan;
    }

    void invalidate_prefill_trunk_hidden() {
        prefill_hidden_cap = 0;
        prefill_has_taps = false;
        if (active_hidden_pool == ScratchPool::Prefill) {
            active_hidden_pool = (decode_hidden_cap > 0) ? ScratchPool::Decode : ScratchPool::None;
        }
    }

    void invalidate_prefill_mtp_hidden() {
        prefill_mtp_out_cap = 0;
        if (active_mtp_out_pool == ScratchPool::Prefill) {
            active_mtp_out_pool = (decode_hidden_cap > 0) ? ScratchPool::Decode : ScratchPool::None;
        }
    }

    void commit_decode_hidden(int cap, bool has_taps) {
        decode_hidden_cap = cap;
        decode_has_taps = has_taps;
    }

    void commit_prefill_trunk_hidden(int cap, bool has_taps) {
        prefill_hidden_cap = cap;
        prefill_has_taps = has_taps;
        ++hidden_realloc_count;
    }

    void commit_prefill_mtp_hidden(int cap, bool count_realloc) {
        prefill_mtp_out_cap = cap;
        if (count_realloc) ++hidden_realloc_count;
    }

    void commit_active_hidden(const HiddenPlan& plan) {
        if (!plan.mtp_only_write) {
            active_hidden_pool = plan.target_pool;
        }
        active_mtp_out_pool = plan.target_pool;
    }

    void commit_hidden(const HiddenPlan& plan) {
        if (plan.need_decode_alloc) {
            commit_decode_hidden(plan.new_decode_cap, plan.new_decode_has_taps);
        } else if (plan.need_decode_taps_only) {
            commit_decode_hidden(decode_hidden_cap, true);
        }
        if (plan.need_prefill_trunk_realloc) {
            commit_prefill_trunk_hidden(plan.new_prefill_trunk_cap, plan.new_prefill_has_taps);
        }
        if (plan.need_prefill_mtp_realloc) {
            commit_prefill_mtp_hidden(plan.new_prefill_mtp_cap, !plan.need_prefill_trunk_realloc);
        }
        commit_active_hidden(plan);
    }

    void on_graphs_destroyed(bool had_any_graph, bool is_teardown = false) {
        if (had_any_graph && !is_teardown) {
            ++graph_destroy_count;
        }
    }

    void reset_allocations() {
        fixed_allocated = false;
        decode_cap = 0;
        prefill_cap = 0;
        active_scratch_pool = ScratchPool::None;
        decode_hidden_cap = 0;
        prefill_hidden_cap = 0;
        prefill_mtp_out_cap = 0;
        active_hidden_pool = ScratchPool::None;
        active_mtp_out_pool = ScratchPool::None;
        decode_has_taps = false;
        prefill_has_taps = false;
    }
};

} // namespace chonk
