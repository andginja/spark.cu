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

    // Conservative raising: B<=4 may raise by at most +1; B>=5 stays at tuned base_k=1
    // unless lowered (not possible below 1). Uninitialized slots anchor at base.
    {
        MtpAdaptiveConfig cfg;
        float ema[32];
        bool valid[32];
        for (int i = 0; i < 32; ++i) { ema[i] = 0.95f; valid[i] = true; }
        // B=4 short-ctx base=2 -> max raise +1 => 3
        assert(choose_batched_mtp_k(ema, valid, 4, 2, 3, cfg) == 3);
        // B=4 long-ctx base=1 -> max raise +1 => 2 (not 3)
        assert(choose_batched_mtp_k(ema, valid, 4, 1, 3, cfg) == 2);
        // B>=5 base=1 stays at 1 even with perfect EMA
        assert(choose_batched_mtp_k(ema, valid, 5, 1, 3, cfg) == 1);
        assert(choose_batched_mtp_k(ema, valid, 8, 1, 3, cfg) == 1);
        assert(choose_batched_mtp_k(ema, valid, 16, 1, 3, cfg) == 1);
        assert(choose_batched_mtp_k(ema, valid, 17, 1, 2, cfg) == 1);
        assert(choose_batched_mtp_k(ema, valid, 32, 1, 1, cfg) == 1);
        // B=2/3 base=3 already max -> stays 3
        assert(choose_batched_mtp_k(ema, valid, 2, 3, 3, cfg) == 3);
        assert(choose_batched_mtp_k(ema, valid, 3, 3, 3, cfg) == 3);
        // One invalid slot anchors B=4 raise at base=2 (cannot raise to 3)
        bool one_bad[4] = {true, true, true, false};
        assert(choose_batched_mtp_k(ema, one_bad, 4, 2, 3, cfg) == 2);
        // Lowering still works for B>=5 only if base>1 or future base changes; B=4 lowers to 1
        float low[4] = {0.95f, 0.95f, 0.05f, 0.95f};
        bool all4[4] = {true, true, true, true};
        assert(choose_batched_mtp_k(low, all4, 4, 2, 3, cfg) == 1);
        assert(choose_batched_mtp_k(ema, all4, 4, 3, 3, cfg) == 3); // already max
        assert(choose_batched_mtp_k(ema, valid, 0, 2, 3, cfg) == 2); // B<=1 clamp
    }

    std::puts("test_mtp_adaptive: ALL PASSED");
    return 0;
}
