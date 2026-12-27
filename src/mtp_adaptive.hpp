#pragma once

#include <algorithm>
#include <cstdint>

namespace chonk {

struct MtpAdaptiveConfig {
    float alpha = 0.25f;        // EMA smoothing factor for per-slot draft acceptance
    float k2_threshold = 0.30f; // accepted-fraction EMA to allow depth >= 2
    float k3_threshold = 0.55f; // accepted-fraction EMA to allow depth >= 3
    int max_k = 3;              // engine-supported batched MTP draft depth cap
};

struct MtpAcceptanceEma {
    float ema = 0.0f;
    bool valid = false;

    void reset() {
        ema = 0.0f;
        valid = false;
    }

    // observed_fraction = accepted_drafts / proposed_drafts in [0, 1].
    void update(float observed_fraction, float alpha = 0.25f) {
        const float obs = std::clamp(observed_fraction, 0.0f, 1.0f);
        if (!valid) {
            ema = obs;
            valid = true;
        } else {
            ema += alpha * (obs - ema);
        }
    }
};

inline int mtp_desired_k(float ema, int max_k, const MtpAdaptiveConfig& cfg = {}) {
    const int cap = std::max(1, std::min(max_k, cfg.max_k));
    if (cap <= 1) return 1;
    if (ema >= cfg.k3_threshold) return std::min(3, cap);
    if (ema >= cfg.k2_threshold) return std::min(2, cap);
    return 1;
}

// Uniform batched verify width decision.
// Every active slot proposes a desired depth from its EMA; slots without EMA yet anchor at
// the tuned default base_k so startup behavior matches the fixed-depth path. Shortest-slot
// gating takes the minimum proposed depth across active slots, clamped to [1, max_k]:
// a low-acceptance slot pulls the whole batch down (saving wasted verify rows), while
// raising above base_k requires every active slot to have a high enough EMA.
inline int choose_batched_mtp_k(const float* slot_emas, const bool* slot_valid, int B,
                                int base_k, int max_k, const MtpAdaptiveConfig& cfg = {}) {
    const int cap = std::max(1, std::min(max_k, cfg.max_k));
    const int anchor = std::max(1, std::min(base_k, cap));
    if (B <= 1) return anchor;
    int k = cap;
    for (int b = 0; b < B; ++b) {
        int desired = anchor;
        if (slot_valid != nullptr && slot_valid[b] && slot_emas != nullptr) {
            desired = mtp_desired_k(slot_emas[b], cap, cfg);
        }
        desired = std::max(1, std::min(desired, cap));
        k = std::min(k, desired);
    }
    return std::max(1, std::min(k, cap));
}

}  // namespace chonk
