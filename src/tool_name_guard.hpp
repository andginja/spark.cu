#pragma once

// Tool-Name Guard: keeps the span between [TOOL_CALLS] and [ARGS] on a declared tool name (#83).
//
// At temperature > 0 the model sometimes samples free text ("function_call? I need ...") or a
// decorated name ("function.get_weather") right after [TOOL_CALLS]. The parser then has to report
// that text as `function.name`. While the guard is active only tokens that extend a declared name,
// or [ARGS] once a name is complete, may be emitted.
//
// Matching is done on token bytes, so any tokenization of a name is accepted, not just the
// canonical one. Header-only, no CUDA: unit-tested in tests/test_tool_name_guard.cpp.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace chonk {

using ToolNameList = std::shared_ptr<const std::vector<std::string>>;

class ToolNameGuard {
public:
    void reset() {
        names_.reset();
        prefix_.clear();
        active_ = false;
    }

    // Feed one committed token. `piece` must be empty for special tokens.
    void observe(int32_t tok, std::string_view piece, const ToolNameList& names,
                 int32_t tool_calls_id, int32_t args_id) {
        if (tok == tool_calls_id) {
            names_ = names;
            prefix_.clear();
            active_ = names_ && !names_->empty();
            return;
        }
        if (!active_) return;
        if (tok == args_id || !extends_name(piece)) {
            active_ = false;
            return;
        }
        prefix_.append(piece.data(), piece.size());
    }

    // Commit a decode round: returns how many tokens may be kept and observes them. A round is cut
    // before the first token that leaves the declared names and the next step picks that position
    // again, so a correctly drafted name costs no extra steps. Must run before GPU GDP/KV state is
    // committed, like truncate_spec_emit_for_think_budget(). emitted[0] is always kept: when the
    // guard is active at the start of a round it was already checked.
    template <class PieceFn>
    int32_t commit_round(const int32_t* emitted, int32_t n_emit, const ToolNameList& names,
                         int32_t tool_calls_id, int32_t args_id, PieceFn&& piece_of) {
        for (int32_t j = 0; j < n_emit; ++j) {
            const std::string_view piece = piece_of(emitted[j]);
            if (j > 0 && active_ && !allows(emitted[j], piece, args_id)) return j;
            observe(emitted[j], piece, names, tool_calls_id, args_id);
        }
        return n_emit;
    }

    bool active() const { return active_; }
    const std::string& prefix() const { return prefix_; }

    bool name_complete() const {
        return active_ && std::find(names_->begin(), names_->end(), prefix_) != names_->end();
    }

    // True when prefix + piece is still a prefix of at least one declared name.
    bool extends_name(std::string_view piece) const {
        if (!active_ || piece.empty()) return false;
        for (const auto& n : *names_) {
            if (n.size() >= prefix_.size() + piece.size() &&
                n.compare(0, prefix_.size(), prefix_) == 0 &&
                n.compare(prefix_.size(), piece.size(), piece.data(), piece.size()) == 0) {
                return true;
            }
        }
        return false;
    }

    // [ARGS] may only follow a complete name; anything else has to extend one.
    bool allows(int32_t tok, std::string_view piece, int32_t args_id) const {
        return tok == args_id ? name_complete() : extends_name(piece);
    }

    // Whether an off-name token may be replaced with one that fits. Not in the middle of a name when
    // several tools are declared: a short token such as "m" can open "mcp__lamp__turn_on" by
    // accident, and completing it would turn a rejectable call into a valid call of the wrong tool.
    bool may_redirect() const {
        return active_ && (prefix_.empty() || names_->size() == 1 || name_complete());
    }

    // Most likely candidate that keeps a declared name reachable, or -1. `piece_of(id)` returns the
    // token bytes (empty for special tokens).
    template <class PieceFn>
    int32_t best(const int32_t* ids, const float* vals, int n, int32_t args_id, PieceFn&& piece_of) const {
        int k = -1;
        for (int i = 0; i < n; ++i) {
            if (ids[i] >= 0 && (k < 0 || vals[i] > vals[k]) && allows(ids[i], piece_of(ids[i]), args_id)) k = i;
        }
        return k < 0 ? -1 : ids[k];
    }

    // Remaining bytes when exactly one declared name still matches (false when ambiguous). Used only when best() finds nothing.
    bool unique_remainder(std::string& rest) const {
        if (!active_) return false;
        const std::string* match = nullptr;
        for (const auto& n : *names_) {
            if (n.compare(0, prefix_.size(), prefix_) != 0) continue;
            if (match && *match != n) return false;
            match = &n;
        }
        if (!match) return false;
        rest = match->substr(prefix_.size());
        return true;
    }

private:
    ToolNameList names_;
    std::string prefix_;
    bool active_ = false;
};

} // namespace chonk
