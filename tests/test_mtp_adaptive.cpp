#include "mtp_adaptive.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>

using chonk::MtpAcceptanceEma;
using chonk::MtpAdaptiveConfig;
using chonk::choose_batched_mtp_k;
using chonk::mtp_desired_k;

int main() {
    // EMA initialization, smoothing, clamping, reset.
    {
        MtpAcceptanceEma st;
        assert(!st.valid && st.ema == 0.0f);
        st.update(0.5f);
        assert(st.valid && std::fabs(st.ema - 0.5f) < 1e-6f);
        st.update(1.0f, 0.25f);
        assert(std::fabs(st.ema - 0.625f) < 1e-6f);
        st.update(0.0f, 0.25f);
        assert(std::fabs(st.ema - 0.46875f) < 1e-6f);
        st.update(2.0f, 0.5f);
        assert(std::fabs(st.ema - 0.734375f) < 1e-6f);  // clamped observed fraction to 1
        st.update(-1.0f, 0.5f);
        assert(std::fabs(st.ema - 0.3671875f) < 1e-6f); // clamped observed fraction to 0
        st.reset();
        assert(!st.valid && st.ema == 0.0f);
    }

    // Desired depth mapping and caps.
    {
        MtpAdaptiveConfig cfg;
        assert(mtp_desired_k(0.0f, 3, cfg) == 1);
        assert(mtp_desired_k(0.29f, 3, cfg) == 1);
        assert(mtp_desired_k(0.30f, 3, cfg) == 2);
        assert(mtp_desired_k(0.54f, 3, cfg) == 2);
        assert(mtp_desired_k(0.55f, 3, cfg) == 3);
        assert(mtp_desired_k(1.0f, 2, cfg) == 2);
        assert(mtp_desired_k(1.0f, 1, cfg) == 1);
        assert(mtp_desired_k(1.0f, 5, cfg) == 3);
    }

    // Uninitialized slots anchor at tuned base_k; no behavior change before observations.
    {
        MtpAdaptiveConfig cfg;
        const float ema[8] = {};
        const bool valid[8] = {};
        assert(choose_batched_mtp_k(ema, valid, 3, 3, 3, cfg) == 3);
        assert(choose_batched_mtp_k(ema, valid, 4, 2, 3, cfg) == 2);
        assert(choose_batched_mtp_k(ema, valid, 8, 1, 3, cfg) == 1);
        assert(choose_batched_mtp_k(ema, valid, 1, 3, 3, cfg) == 3);
    }

    // Shortest-slot gating: any low-acceptance slot pulls batch depth down.
    {
        MtpAdaptiveConfig cfg;
        const float ema[4] = {0.9f, 0.9f, 0.1f, 0.9f};
        const bool valid[4] = {true, true, true, true};
        assert(choose_batched_mtp_k(ema, valid, 4, 2, 3, cfg) == 1);

        const float ema2[4] = {0.9f, 0.9f, 0.4f, 0.9f};
        assert(choose_batched_mtp_k(ema2, valid, 4, 2, 3, cfg) == 2); // min desired(0.4)->2
    }

    // Raising above base requires all slots to be valid and high; one invalid anchors to base.
    {
        MtpAdaptiveConfig cfg;
        const float ema[8] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        const bool all_valid[8] = {true, true, true, true, true, true, true, true};
        const bool one_invalid[8] = {true, true, true, true, true, true, true, false};
        assert(choose_batched_mtp_k(ema, all_valid, 8, 1, 3, cfg) == 3);
        assert(choose_batched_mtp_k(ema, one_invalid, 8, 1, 3, cfg) == 1); // invalid anchors at base=1
        assert(choose_batched_mtp_k(ema, all_valid, 2, 3, 3, cfg) == 3);
    }

    // Cap clamping: B large / max_k=1 forces depth 1 even with perfect EMA.
    {
        MtpAdaptiveConfig cfg;
        float ema[32];
        bool valid[32];
        for (int i = 0; i < 32; ++i) { ema[i] = 1.0f; valid[i] = true; }
        assert(choose_batched_mtp_k(ema, valid, 32, 1, 1, cfg) == 1);
        assert(choose_batched_mtp_k(ema, valid, 16, 1, 3, cfg) == 3);
        assert(choose_batched_mtp_k(ema, valid, 17, 1, 2, cfg) == 2);
        assert(choose_batched_mtp_k(ema, valid, 0, 2, 3, cfg) == 2);
    }

    std::puts("test_mtp_adaptive: ALL PASSED");
    return 0;
}
