#include "../src/think_guard.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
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
        CHECK(effort_to_thinking_budget("high") == 8192);
        CHECK(effort_to_thinking_budget("xhigh") == 16384);
        CHECK(effort_to_thinking_budget("max") == 32768);
        CHECK(effort_to_thinking_budget("HIGH") == 8192);
        CHECK(effort_to_thinking_budget("XHIGH") == 16384);
        CHECK(effort_to_thinking_budget("MAX") == 32768);
        CHECK(effort_to_thinking_budget("") == 8192);
        CHECK(effort_to_thinking_budget("none") == 0);
        CHECK(effort_to_thinking_budget("off") == 0);
        CHECK(effort_to_thinking_budget("disabled") == 0);

        // Uncapped by large max_tokens
        CHECK(compute_effective_thinking_budget(-1, "low", 16384) == 1536);
        CHECK(compute_effective_thinking_budget(-1, "high", 32768) == 8192);
        CHECK(compute_effective_thinking_budget(-1, "xhigh", 65536) == 16384);
        CHECK(compute_effective_thinking_budget(-1, "max", 65536) == 32768);
        // Capped at 0.75 * max_tokens
        CHECK(compute_effective_thinking_budget(-1, "max", 32768) == 24576);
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

    // 4b. Repeated URL/citation-like 16-gram blocks must not force-close thinking at 4 repeats
    {
        auto cfg = ThinkGuardState::make_config(4096, "high", 8192);
        CHECK(cfg.think_rep_ngram_repeats == 6);
        ThinkGuardState tg(cfg);
        tg.on_token(34); // [THINK]

        bool fired = false;
        // Three separators create four non-contiguous occurrences of the same 16-gram.
        for (int rep = 0; rep < 4; ++rep) {
            for (int t = 0; t < 16; ++t) {
                auto act = tg.on_token(7000 + t);
                if (act.force_close_think) fired = true;
            }
            if (rep < 3) {
                auto act = tg.on_token(9000 + rep);
                if (act.force_close_think) fired = true;
            }
        }
        CHECK(!fired);
        CHECK(!tg.think_rep_triggered());

        // Two more occurrences (6 total) should still trigger the guard.
        for (int rep = 4; rep < 6 && !fired; ++rep) {
            auto sep = tg.on_token(9000 + rep);
            if (sep.force_close_think && sep.trigger == GuardTrigger::ThinkRepetition) fired = true;
            for (int t = 0; t < 16 && !fired; ++t) {
                auto act = tg.on_token(7000 + t);
                if (act.force_close_think && act.trigger == GuardTrigger::ThinkRepetition) fired = true;
            }
        }
        CHECK(fired);
        CHECK(tg.think_rep_triggered());
        std::printf("[PASS] think_rep ngram ignores 4x citation/URL repeats; fires at 6x\n");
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

    // 9. Speculative pre-entry [THINK] truncation under zero / small thinking budgets
    {
        constexpr int32_t kThink = 34;

        // (a) [THINK, t1, t2] with thinking_budget == 0 -> truncates to [THINK] (len 1)
        {
            const int32_t emitted[] = {kThink, 1001, 1002};
            CHECK(truncate_spec_emit_for_think_budget(emitted, 3, kThink, 0) == 1);
        }

        // (b) [t0, THINK, t1, t2] with thinking_budget == 0 -> truncates to [t0, THINK] (len 2)
        {
            const int32_t emitted[] = {1000, kThink, 1001, 1002};
            CHECK(truncate_spec_emit_for_think_budget(emitted, 4, kThink, 0) == 2);
        }

        // (c) [THINK, t1, t2, t3] with thinking_budget == 1 -> truncates to [THINK, t1] (len 2)
        //     and [t0, THINK, t1, t2, t3] with budget == 1 -> truncates to [t0, THINK, t1] (len 3)
        {
            const int32_t emitted1[] = {kThink, 1001, 1002, 1003};
            CHECK(truncate_spec_emit_for_think_budget(emitted1, 4, kThink, 1) == 2);
            const int32_t emitted2[] = {1000, kThink, 1001, 1002, 1003};
            CHECK(truncate_spec_emit_for_think_budget(emitted2, 5, kThink, 1) == 3);
        }

        // (d) No truncation when budget < 0 (unlimited), think_start_token_id < 0,
        //     budget >= tokens after [THINK], or [THINK] absent; also overflow/edge safety.
        {
            const int32_t with_think[] = {1000, kThink, 1001, 1002};
            CHECK(truncate_spec_emit_for_think_budget(with_think, 4, kThink, -1) == 4);
            CHECK(truncate_spec_emit_for_think_budget(with_think, 4, -1, 0) == 4);
            CHECK(truncate_spec_emit_for_think_budget(with_think, 4, kThink, 2) == 4);
            CHECK(truncate_spec_emit_for_think_budget(with_think, 4, kThink, 6144) == 4);
            CHECK(truncate_spec_emit_for_think_budget(
                      with_think, 4, kThink, std::numeric_limits<int32_t>::max()) == 4);

            const int32_t no_think[] = {1000, 1001, 1002, 1003};
            CHECK(truncate_spec_emit_for_think_budget(no_think, 4, kThink, 0) == 4);
            CHECK(truncate_spec_emit_for_think_budget(no_think, 4, kThink, 1) == 4);

            CHECK(truncate_spec_emit_for_think_budget(nullptr, 4, kThink, 0) == 4);
            CHECK(truncate_spec_emit_for_think_budget(with_think, 1, kThink, 0) == 1);
            CHECK(truncate_spec_emit_for_think_budget(with_think, 0, kThink, 0) == 0);
        }

        // (e) ThinkGuardState::remaining_think_budget_on_start() across budget states
        {
            // reasoning_effort="none" -> enforce_zero_budget=true -> 0
            ThinkGuardState tg_zero(ThinkGuardState::make_config(-1, "none", 256));
            CHECK(!tg_zero.in_thinking());
            CHECK(tg_zero.remaining_think_budget_on_start() == 0);

            // Budget disabled (enforce_zero_budget=false, thinking_budget<=0) -> -1
            ThinkGuardConfig cfg_unlim;
            cfg_unlim.thinking_budget = -1;
            cfg_unlim.enforce_zero_budget = false;
            ThinkGuardState tg_unlim(cfg_unlim);
            CHECK(tg_unlim.remaining_think_budget_on_start() == -1);
            cfg_unlim.thinking_budget = 0;
            tg_unlim.reset(cfg_unlim);
            CHECK(tg_unlim.remaining_think_budget_on_start() == -1);

            // Small finite budget + re-entry after partial/full consumption
            ThinkGuardState tg_small(ThinkGuardState::make_config(2, "high", 256));
            CHECK(tg_small.remaining_think_budget_on_start() == 2);
            tg_small.on_token(kThink);
            tg_small.on_token(2001);
            tg_small.on_token(35); // [/THINK]
            CHECK(!tg_small.in_thinking());
            CHECK(tg_small.remaining_think_budget_on_start() == 1);
            tg_small.on_token(kThink);
            tg_small.on_token(2002);
            tg_small.on_token(35); // [/THINK]
            CHECK(tg_small.remaining_think_budget_on_start() == 0);
            auto reentry = tg_small.on_token(kThink);
            CHECK(reentry.force_close_think);
        }
        std::printf("[PASS] Speculative pre-entry [THINK] truncation & remaining_think_budget_on_start\n");
    }

    // 10. Issue #71: a Markdown table whose rows differ only by row number/result must complete.
    //     The shared cell label recurs every row; that alone is no longer a loop.
    {
        auto run_table = [&](bool after_think_rep, int32_t label_tokens) {
            auto cfg = ThinkGuardState::make_config(-1, after_think_rep ? "high" : "none", 8192);
            ThinkGuardState tg(cfg);
            if (after_think_rep) {
                tg.on_token(34);
                for (int rep = 0; rep < 4 && !tg.think_rep_triggered(); ++rep) {
                    for (int t = 0; t < 10; ++t) tg.on_token(5000 + t);
                }
                tg.on_token(35);
                CHECK(tg.think_rep_triggered());
            }
            int rows = 0;
            for (int row = 1; row <= 40; ++row) {
                std::vector<int32_t> toks = {200001, 200002, 200003, 100000 + row, 200004};
                if (row % 2) toks.insert(toks.end(), {200005, 200006, 200007});
                else         toks.insert(toks.end(), {200008, 200009});
                toks.push_back(200004);
                for (int i = 0; i < label_tokens; ++i) toks.push_back(300000 + i);
                toks.push_back(200010);
                for (int32_t t : toks) {
                    CHECK(!tg.on_token(t).force_stop);
                }
                ++rows;
            }
            CHECK(rows == 40);
            CHECK(!tg.visible_rep_triggered());
            return 0;
        };
        CHECK(run_table(false, 8) == 0);
        CHECK(run_table(false, 4) == 0);
        CHECK(run_table(true, 8) == 0);
        std::printf("[PASS] Markdown table with a repeated cell completes (K=7 and tight K=4)\n");
    }

    // 10b. Issue #71: JSON records with a repeated field value and unique keys complete.
    {
        auto cfg = ThinkGuardState::make_config(-1, "none", 8192);
        ThinkGuardState tg(cfg);
        for (int rec = 0; rec < 40; ++rec) {
            std::vector<int32_t> toks = {700, 701, 100000 + rec, 702};
            toks.insert(toks.end(), {300000, 300001, 300002, 300003, 300004, 300005, 300006, 300007});
            toks.push_back(703);
            for (int32_t t : toks) CHECK(!tg.on_token(t).force_stop);
        }
        CHECK(!tg.visible_rep_triggered());
        std::printf("[PASS] JSON records with a repeated field value complete\n");
    }

    // 11. A real loop longer than the tail-cycle range (period 40 > short_vis_max_period) is
    //     still stopped by the n-gram detector, at the same token as before the novelty gate.
    {
        auto run_loop = [&](bool after_think_rep, int32_t expected_stop) {
            auto cfg = ThinkGuardState::make_config(-1, after_think_rep ? "high" : "none", 8192);
            ThinkGuardState tg(cfg);
            if (after_think_rep) {
                tg.on_token(34);
                for (int rep = 0; rep < 4 && !tg.think_rep_triggered(); ++rep) {
                    for (int t = 0; t < 10; ++t) tg.on_token(5000 + t);
                }
                tg.on_token(35);
                CHECK(tg.think_rep_triggered());
            }
            int emitted = 0;
            bool stopped = false;
            for (int rep = 0; rep < 12 && !stopped; ++rep) {
                for (int t = 0; t < 40; ++t) {
                    ++emitted;
                    auto act = tg.on_token(40000 + t);
                    if (act.force_stop) {
                        CHECK(act.trigger == GuardTrigger::VisibleRepetition);
                        stopped = true;
                        break;
                    }
                }
            }
            CHECK(stopped);
            CHECK(emitted == expected_stop); // 7th (tight: 4th) occurrence of an 8-gram
            return 0;
        };
        CHECK(run_loop(false, 248) == 0); // 6 * 40 + 8
        CHECK(run_loop(true, 128) == 0);  // 3 * 40 + 8
        std::printf("[PASS] Period-40 loop still stopped by n-gram detector (248 / tight 128 tokens)\n");
    }

    // 12. Repeated boilerplate with new content between (64-gram header per section) is not a
    //     loop: the long n-gram detector only fires on recycled content.
    {
        auto run_sections = [&](bool after_think_rep) {
            auto cfg = ThinkGuardState::make_config(-1, after_think_rep ? "high" : "none", 8192);
            ThinkGuardState tg(cfg);
            if (after_think_rep) {
                tg.on_token(34);
                for (int rep = 0; rep < 4 && !tg.think_rep_triggered(); ++rep) {
                    for (int t = 0; t < 10; ++t) tg.on_token(5000 + t);
                }
                tg.on_token(35);
                CHECK(tg.think_rep_triggered());
            }
            for (int sec = 0; sec < 16; ++sec) {
                for (int t = 0; t < 70; ++t) CHECK(!tg.on_token(60000 + t).force_stop);
                for (int t = 0; t < 30; ++t) CHECK(!tg.on_token(100000 + sec * 30 + t).force_stop);
            }
            CHECK(!tg.visible_rep_triggered());
            return 0;
        };
        CHECK(run_sections(false) == 0);
        CHECK(run_sections(true) == 0);
        std::printf("[PASS] Repeated 64-gram boilerplate sections with new content complete\n");
    }

    // 12b. After boilerplate with new content, the long n-gram detector stops once the block
    //      recurs with nothing new since the previous occurrence (verbatim repetition).
    {
        auto cfg = ThinkGuardState::make_config(-1, "none", 8192);
        ThinkGuardState tg(cfg);
        int emitted = 0;
        for (int sec = 0; sec < 10; ++sec) {
            for (int t = 0; t < 70; ++t) { ++emitted; CHECK(!tg.on_token(60000 + t).force_stop); }
            for (int t = 0; t < 30; ++t) { ++emitted; CHECK(!tg.on_token(100000 + sec * 30 + t).force_stop); }
        }
        CHECK(emitted == 1000);
        bool stopped = false;
        for (int rep = 0; rep < 6 && !stopped; ++rep) {
            for (int t = 0; t < 70; ++t) {
                ++emitted;
                if (tg.on_token(60000 + t).force_stop) {
                    stopped = true;
                    break;
                }
            }
        }
        CHECK(stopped);
        CHECK(emitted == 1000 + 2 * 70 + 64); // third identical header in a row
        std::printf("[PASS] Long n-gram detector stops on verbatim-repeated blocks\n");
    }

    // 12c. Without the window n-gram detector (short_vis_ngram = 0) the long detector is
    //      the only non-contiguous protection: a period-80 loop is still stopped.
    {
        ThinkGuardConfig cfg;
        cfg.thinking_budget = -1;
        cfg.enforce_zero_budget = false;
        cfg.short_vis_ngram = 0;
        ThinkGuardState tg(cfg);
        int emitted = 0;
        bool stopped = false;
        for (int rep = 0; rep < 12 && !stopped; ++rep) {
            for (int t = 0; t < 80; ++t) {
                ++emitted;
                if (tg.on_token(65000 + t).force_stop) {
                    stopped = true;
                    break;
                }
            }
        }
        CHECK(stopped);
        CHECK(emitted == 7 * 80 + 64); // 8th occurrence of the 64-gram
        std::printf("[PASS] Period-80 loop stopped by long n-gram detector alone\n");
    }

    // 13. The novelty tracker restarts once full; a loop that starts afterwards is still
    //     stopped at the same offset as one that starts at the beginning of the output.
    {
        auto cfg = ThinkGuardState::make_config(-1, "none", 200000);
        ThinkGuardState tg(cfg);
        int emitted = 0;
        for (int i = 0; i < 70000; ++i) {
            ++emitted;
            CHECK(!tg.on_token(500000 + i).force_stop);
        }
        bool stopped = false;
        for (int rep = 0; rep < 12 && !stopped; ++rep) {
            for (int t = 0; t < 40; ++t) {
                ++emitted;
                if (tg.on_token(600000 + t).force_stop) {
                    stopped = true;
                    break;
                }
            }
        }
        CHECK(stopped);
        CHECK(emitted - 70000 == 248);
        std::printf("[PASS] Loop after a novelty-tracker reset still stopped at the same offset\n");
    }

    std::printf("ALL THINK-GUARD TESTS PASSED!\n");
    return 0;
}
