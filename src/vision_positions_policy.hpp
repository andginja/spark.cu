#pragma once

// Host-testable growth policy for the engine's temporary device buffer of vision [IMG]
// prompt positions. The buffer grows geometrically on demand instead of imposing a fixed
// 8192-token cap; typical prompts reuse the historical 8192-entry initial allocation.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace chonk {

inline constexpr size_t kVisionPositionsMinCap = 8192;

inline constexpr size_t vision_positions_max_cap() {
    constexpr size_t kMaxInt = static_cast<size_t>(std::numeric_limits<int>::max());
    constexpr size_t kMaxBytes = static_cast<size_t>(std::numeric_limits<size_t>::max() / sizeof(int32_t));
    return std::min(kMaxInt, kMaxBytes);
}

struct VisionPositionsPlan {
    bool need_realloc = false;
    bool sync_before_free = false;
    size_t new_cap = 0;
    size_t bytes = 0;
};

// Computes the next capacity for an int32 positions buffer that must hold `n_img_tokens`.
// Does not mutate engine state; callers allocate first and only then swap/free the old buffer.
// Overflow guard is effective on hosts where size_t cannot represent INT_MAX*sizeof(int32_t)
// (e.g. 32-bit targets); on 64-bit hosts max_cap == INT_MAX and the throw is defensive.
inline VisionPositionsPlan plan_vision_positions_capacity(int n_img_tokens, size_t current_cap) {
    VisionPositionsPlan plan;
    if (n_img_tokens <= 0) return plan;

    const size_t need = static_cast<size_t>(n_img_tokens);
    const size_t max_cap = vision_positions_max_cap();
    if (need > max_cap) {
        throw std::overflow_error(
            "Too many vision [IMG] tokens (" + std::to_string(n_img_tokens) +
            " > " + std::to_string(max_cap) + ")");
    }
    if (need <= current_cap) return plan;

    size_t cap = std::max(current_cap, kVisionPositionsMinCap);
    while (cap < need) {
        if (cap > max_cap / 2) {
            cap = max_cap;
            break;
        }
        cap *= 2;
    }
    if (cap > max_cap) cap = max_cap;

    plan.need_realloc = true;
    plan.sync_before_free = (current_cap > 0);
    plan.new_cap = cap;
    plan.bytes = cap * sizeof(int32_t);
    return plan;
}

} // namespace chonk
