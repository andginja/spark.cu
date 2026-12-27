#pragma once

#include <algorithm>
#include <cstdint>

namespace chonk {

struct MtpAdaptiveConfig {
    float alpha = 0.25f;        // EMA smoothing factor for per-slot draft acceptance
    float k2_threshold = 0.30f; // accepted-fraction EMA to allow depth >= 2
    float k3_threshold = 0.55f; // accepted-fraction EMA to allow depth >= 3
    int max_k = 3;              // engine-supported batched MTP draft depth cap
    int max_raise_batch = 4;    // only B<=4 may raise above tuned base_k (B>=5 stays at base)
    int max_raise_step = 1;     // raise above base_k by at most +1 (e.g. B=4 base 2 -> max 3)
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
// gating takes the minimum proposed depth across active slots:
//   - lowering below base_k is always allowed (saves wasted verify rows on low-EMA slots);
//   - raising above base_k is allowed only for B <= max_raise_batch (4) and by at most
//     max_raise_step (+1), because B>=5 default k=1 is already bandwidth-tuned and raising
//     there regressed batched throughput.
inline int choose_batched_mtp_k(const float* slot_emas, const bool* slot_valid, int B,
                                int base_k, int max_k, const MtpAdaptiveConfig& cfg = {}) {
    const int cap = std::max(1, std::min(max_k, cfg.max_k));
    const int anchor = std::max(1, std::min(base_k, cap));
    if (B <= 1) return anchor;
    const int raise_cap = (B <= cfg.max_raise_batch)
                              ? std::min(cap, anchor + std::max(0, cfg.max_raise_step))
                              : anchor;
    int k = raise_cap;
    for (int b = 0; b < B; ++b) {
        int desired = anchor;
        if (slot_valid != nullptr && slot_valid[b] && slot_emas != nullptr) {
            desired = mtp_desired_k(slot_emas[b], raise_cap, cfg);
        }
        desired = std::max(1, std::min(desired, raise_cap));
        k = std::min(k, desired);
    }
    return std::max(1, std::min(k, raise_cap));
}

}  // namespace chonk
