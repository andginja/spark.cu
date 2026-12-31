#pragma once

#include <cstdint>
#include <string>

namespace chonk {

struct ContentHintState {
    bool think_ended = false;
    bool think_just_closed = false;
    int  think_tokens_seen = 0;
    bool checked = false;
    bool json_promote_pending = false;
    bool code_fence_promote_pending = false;
    std::string sniff;

    void reset() {
        think_ended = false;
        think_just_closed = false;
        think_tokens_seen = 0;
        checked = false;
        json_promote_pending = false;
        code_fence_promote_pending = false;
        sniff.clear();
    }

    void mark_forced_think_close() {
        think_ended = true;
    }

    bool consume_think_just_closed() {
        const bool v = think_just_closed;
        think_just_closed = false;
        return v;
    }

    template <typename DecodeFn>
    void observe(int32_t think_end_tok, const int32_t* emitted, int n_emit, DecodeFn&& decode) {
        if (checked) return;
        for (int j = 0; j < n_emit && !checked; ++j) {
            const int32_t tk = emitted[j];
            if (!think_ended) {
                if (tk == think_end_tok) {
                    think_ended = true;
                    // Only fire on_think_end() after a real thinking block (>= 24 tokens),
                    // never on an empty/trivial [THINK][/THINK] think-off preamble.
                    if (think_tokens_seen >= 24) {
                        think_just_closed = true;
                    }
                } else {
                    ++think_tokens_seen;
                }
                continue;
            }
            if (tk == think_end_tok) {
                continue;
            }
            const std::string piece = decode(tk);
            if (piece.empty()) continue;
            sniff += piece;
            const size_t q = sniff.find_first_not_of(" \t\r\n");
            if (q != std::string::npos) {
                const char ch = sniff[q];
                if (ch == '[' || ch == '{') {
                    checked = true;
                    json_promote_pending = true;
                } else if (ch == '`') {
                    const size_t avail = sniff.size() - q;
                    size_t ticks = 0;
                    while (q + ticks < sniff.size() && sniff[q + ticks] == '`') ++ticks;
                    if (ticks >= 3) {
                        checked = true;
                        // Never set json_promote_pending on Markdown ``` fences:
                        // dflash_json_burst=true permanently locks B=16 and disables
                        // EVICT + Measured-Rate Bandit, costing -21 tok/s on Code!
                        // Code transitions after [/THINK] are handled by on_think_end()
                        // with full EVICT + Bandit active.
                        json_promote_pending = false;
                        code_fence_promote_pending = true;
                    } else if (ticks < avail) {
                        // Inline single/double backtick (e.g. `code`), not a ``` fence.
                        checked = true;
                        json_promote_pending = false;
                    }
                } else {
                    checked = true;
                    json_promote_pending = false;
                }
            }
        }
    }
};

}  // namespace chonk
