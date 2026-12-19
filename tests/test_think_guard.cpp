#include "../src/think_guard.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace chonk;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

static bool approx(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

int main() {
    // 1. Effort-to-budget defaults & 0.75 * max_tokens cap
    {
        CHECK(effort_to_thinking_budget("minimal") == 768);
        CHECK(effort_to_thinking_budget("low") == 1536);
        CHECK(effort_to_thinking_budget("medium") == 3072);
        CHECK(effort_to_thinking_budget("high") == 6144);
        CHECK(effort_to_thinking_budget("xhigh") == 6144);
        CHECK(effort_to_thinking_budget("max") == 8192);
        CHECK(effort_to_thinking_budget("HIGH") == 6144);
        CHECK(effort_to_thinking_budget("none") == 0);
        CHECK(effort_to_thinking_budget("off") == 0);

        // Uncapped by large max_tokens
        CHECK(compute_effective_thinking_budget(-1, "low", 16384) == 1536);
        CHECK(compute_effective_thinking_budget(-1, "max", 32768) == 8192);
        // Capped at 0.75 * max_tokens
        CHECK(compute_effective_thinking_budget(-1, "high", 1000) == 750);
        CHECK(compute_effective_thinking_budget(-1, "max", 2048) == 1536);
        // Explicit override respected and still capped by 0.75 * max_tokens
        CHECK(compute_effective_thinking_budget(2000, "low", 8192) == 2000);
        CHECK(compute_effective_thinking_budget(2000, "low", 1000) == 750);
        // Explicit 0 disables thinking
        CHECK(compute_effective_thinking_budget(0, "max", 8192) == 0);
        std::printf("[PASS] Effort-to-budget defaults & 0.75*max_tokens cap\n");
    }

    // 2. Soft-landing [/THINK] logit bias schedule (50%/75%/92% -> +2/+6/+14) + hard close at 100%
    {
        auto cfg = ThinkGuardState::make_config(100, "high", 1000);
        CHECK(cfg.thinking_budget == 100);
        ThinkGuardState tg(cfg);

        // Enter [THINK]
        auto a0 = tg.on_token(cfg.think_start_id);
        CHECK(tg.in_thinking());
        CHECK(!a0.force_close_think && !a0.force_stop && approx(a0.think_end_logit_bias, 0.0f));

        // Tokens 1..49 -> bias 0.0
        for (int i = 1; i <= 49; ++i) {
            auto act = tg.on_token(1000 + i);
            CHECK(approx(act.think_end_logit_bias, 0.0f));
            CHECK(!act.force_close_think && !act.force_stop);
        }
        // Tokens 50..74 -> bias +2.0 (50%)
        for (int i = 50; i <= 74; ++i) {
            auto act = tg.on_token(1000 + i);
            CHECK(approx(act.think_end_logit_bias, 2.0f));
            CHECK(act.trigger == GuardTrigger::BudgetSoft1);
            CHECK(!act.force_close_think && !act.force_stop);
        }
        // Tokens 75..91 -> bias +6.0 (75%)
        for (int i = 75; i <= 91; ++i) {
            auto act = tg.on_token(1000 + i);
            CHECK(approx(act.think_end_logit_bias, 6.0f));
            CHECK(act.trigger == GuardTrigger::BudgetSoft2);
            CHECK(!act.force_close_think && !act.force_stop);
        }
        // Tokens 92..99 -> bias +14.0 (92%)
        for (int i = 92; i <= 99; ++i) {
            auto act = tg.on_token(1000 + i);
            CHECK(approx(act.think_end_logit_bias, 14.0f));
            CHECK(act.trigger == GuardTrigger::BudgetSoft3);
            CHECK(!act.force_close_think && !act.force_stop);
        }
        // Token 100 -> hard close!
        auto hard = tg.on_token(2000);
        CHECK(hard.force_close_think);
        CHECK(!hard.force_stop);
        CHECK(hard.trigger == GuardTrigger::BudgetHardClose);

        // Emit [/THINK] -> exits thinking, bias clears to 0
        auto closed = tg.on_token(cfg.think_end_id);
        CHECK(!tg.in_thinking());
        CHECK(approx(closed.think_end_logit_bias, 0.0f));
        CHECK(!closed.force_close_think && !closed.force_stop);
        std::printf("[PASS] Soft-landing [/THINK] logit bias schedule (+2/+6/+14) & 100%% hard close\n");
    }

    // 3. Paragraph-boundary aware soft-landing
    {
        constexpr int32_t kParaBreakTok = 9999;
        auto cfg = ThinkGuardState::make_config(
            100, "high", 1000, 34, 35, 9, 32, 2, false,
            [](int32_t tok) { return tok == kParaBreakTok; });
        ThinkGuardState tg(cfg);
        tg.on_token(34);

        for (int i = 1; i <= 49; ++i) tg.on_token(3000 + i);
        // At 50%: non-boundary gets 0.0, boundary gets +2.0
        auto a50 = tg.on_token(3050);
        CHECK(approx(a50.think_end_logit_bias, 0.0f));
        auto a51 = tg.on_token(kParaBreakTok);
        CHECK(approx(a51.think_end_logit_bias, 2.0f));

        for (int i = 52; i <= 74; ++i) tg.on_token(3000 + i);
        // At 75%: non-boundary gets gentle +2.0, boundary gets full +6.0
        auto a75 = tg.on_token(3075);
        CHECK(approx(a75.think_end_logit_bias, 2.0f));
        auto a76 = tg.on_token(kParaBreakTok);
        CHECK(approx(a76.think_end_logit_bias, 6.0f));

        for (int i = 77; i <= 91; ++i) tg.on_token(3000 + i);
        // At 92%: ALWAYS +14.0 even on non-boundary token!
        auto a92 = tg.on_token(3092);
        CHECK(approx(a92.think_end_logit_bias, 14.0f));
        std::printf("[PASS] Paragraph-boundary aware soft-landing\n");
    }

    // 4. Thinking repetition loop (`think_rep` -> force_close_think + tightens visible K)
    {
        auto cfg = ThinkGuardState::make_config(4096, "high", 8192);
        ThinkGuardState tg(cfg);
        tg.on_token(34); // [THINK]

        // Emit a 10-token phrase repeated 4 times in thinking -> must fire think_rep!
        bool fired_think_rep = false;
        for (int rep = 0; rep < 5 && !fired_think_rep; ++rep) {
            for (int t = 0; t < 10; ++t) {
                auto act = tg.on_token(5000 + t);
                if (act.force_close_think && act.trigger == GuardTrigger::ThinkRepetition) {
                    fired_think_rep = true;
                    break;
                }
            }
        }
        CHECK(fired_think_rep);
        CHECK(tg.think_rep_triggered());

        // Close thinking
        tg.on_token(35); // [/THINK]
        CHECK(!tg.in_thinking());

        // Now verify tightened visible threshold (short_vis_k_tight = 4 instead of 7):
        // Emit a 6-token phrase repeated 4 times -> must stop at rep 4 (NOT wait for 7)!
        int tokens_before_stop = 0;
        bool stopped = false;
        for (int rep = 0; rep < 6 && !stopped; ++rep) {
            for (int t = 0; t < 6; ++t) {
                ++tokens_before_stop;
                auto act = tg.on_token(6000 + t);
                if (act.force_stop && act.trigger == GuardTrigger::VisibleRepetition) {
                    stopped = true;
                    break;
                }
            }
        }
        CHECK(stopped);
        CHECK(tokens_before_stop == 24); // exact 4 * 6 tokens!
        std::printf("[PASS] think_rep forces [/THINK] and tightens visible check (stopped at 4x6=24 tok)\n");
    }

    // 5. Visible short-window repetition (`_SHORT_VIS_WIN=256, K=7`)
    {
        auto cfg = ThinkGuardState::make_config(4096, "high", 8192);
        ThinkGuardState tg(cfg);
        // No thinking phase; directly emit a 5-token cycle repeated 7 times
        int count = 0;
        bool stopped = false;
        for (int rep = 0; rep < 10 && !stopped; ++rep) {
            for (int t = 0; t < 5; ++t) {
                ++count;
                auto act = tg.on_token(7000 + t);
                if (act.force_stop) {
                    CHECK(act.trigger == GuardTrigger::VisibleRepetition);
                    stopped = true;
                    break;
                }
            }
        }
        CHECK(stopped);
        CHECK(count == 35); // exact 7 * 5 tokens!
        std::printf("[PASS] Visible short-window cycle detector (K=7 -> stopped at 35 tok)\n");
    }

    // 6. Visible long n-gram repetition (`_LONG_VIS_N=64, K=8`)
    {
        auto cfg = ThinkGuardState::make_config(4096, "high", 8192);
        ThinkGuardState tg(cfg);
        // An 80-token unique paragraph repeated 8 times (period 80 > short_vis_max_period 32!)
        bool stopped = false;
        int reps_completed = 0;
        for (int rep = 0; rep < 10 && !stopped; ++rep) {
            for (int t = 0; t < 80; ++t) {
                auto act = tg.on_token(10000 + t);
                if (act.force_stop) {
                    CHECK(act.trigger == GuardTrigger::VisibleRepetition);
                    stopped = true;
                    break;
                }
            }
            if (!stopped) ++reps_completed;
        }
        CHECK(stopped);
        CHECK(reps_completed == 7); // fires during the 8th repetition (K=8)!
        std::printf("[PASS] Visible long n-gram detector (_LONG_VIS_N=64, K=8 -> fired on 8th repeat)\n");
    }

    // 7. Tool-call safety: repetitive JSON inside [TOOL_CALLS] NEVER false-triggers!
    {
        auto cfg = ThinkGuardState::make_config(4096, "high", 8192);
        ThinkGuardState tg(cfg);
        tg.on_token(9);  // [TOOL_CALLS]
        tg.on_token(1200);
        tg.on_token(32); // [ARGS]
        CHECK(tg.in_tool_calls());

        // Emit 50 repetitions of an identical 10-token JSON element!
        for (int rep = 0; rep < 50; ++rep) {
            for (int t = 0; t < 10; ++t) {
                auto act = tg.on_token(8000 + t);
                CHECK(!act.force_stop);
                CHECK(!act.force_close_think);
            }
        }
        std::printf("[PASS] Tool-call safety: 50x repetitive JSON inside [TOOL_CALLS] never false-triggered\n");
    }

    // 8. Normal prose + markdown horizontal rule (10 dashes) never false-triggers
    {
        auto cfg = ThinkGuardState::make_config(4096, "high", 8192);
        ThinkGuardState tg(cfg);
        for (int i = 0; i < 500; ++i) {
            auto act = tg.on_token(20000 + i);
            CHECK(!act.force_stop);
        }
        // Markdown horizontal rule: 12 identical dash tokens
        for (int i = 0; i < 12; ++i) {
            auto act = tg.on_token(1045);
            CHECK(!act.force_stop);
        }
        std::printf("[PASS] Normal prose & markdown dashes never false-trigger\n");
    }

    std::printf("ALL THINK-GUARD TESTS PASSED!\n");
    return 0;
}
