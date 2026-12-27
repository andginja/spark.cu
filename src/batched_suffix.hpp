#pragma once

#include <algorithm>
#include <cstdint>

namespace chonk {

inline constexpr int kMaxBatchedDraftTokens = 3;  // verify slots 1..3 in batched MTP

struct BatchedSuffixPlan {
    int uniform_k = 0;    // uniform draft count verified for every active slot
    bool any_suffix = false;
    int suffix_slots = 0;
};

// Per-slot suffix proposals may be shorter or longer than the default MTP draft count.
// Truncate every active slot to the minimum common draft length so the batched verify
// has a uniform width. suffix_len[b] == 0 means that slot keeps MTP-generated drafts.
// Note: the production B>1 gate currently accepts only full target_k suffixes, so uniform_k
// normally equals mtp_k; truncation/padding remains supported for future partial-length use.
inline BatchedSuffixPlan plan_batched_suffix_drafts(const int* suffix_len, int B, int mtp_k) {
    BatchedSuffixPlan plan;
    plan.uniform_k = (mtp_k > kMaxBatchedDraftTokens) ? kMaxBatchedDraftTokens : mtp_k;
    if (B <= 0 || suffix_len == nullptr || plan.uniform_k <= 0) {
        plan.uniform_k = std::max(0, plan.uniform_k);
        return plan;
    }
    for (int b = 0; b < B; ++b) {
        if (suffix_len[b] > 0) {
            plan.any_suffix = true;
            ++plan.suffix_slots;
        }
    }
    if (!plan.any_suffix) return plan;
    int k = plan.uniform_k;
    for (int b = 0; b < B; ++b) {
        if (suffix_len[b] > 0) {
            const int len = std::min({suffix_len[b], mtp_k, kMaxBatchedDraftTokens});
            k = std::min(k, len);
        }
    }
    plan.uniform_k = k;
    return plan;
}

// Copy up to uniform_k suffix draft tokens into verify-row slots [1..uniform_k].
// Row slot 0 (the already-verified next token) is never touched. If a proposal is shorter
// than uniform_k, the remaining slots are left as valid caller/MTP tokens (safe padding).
// Returns the number of slots written (caller passes this as n_draft_override).
inline int fill_batched_suffix_override(
    int32_t verify_row[4],
    const int32_t* suffix_tokens,
    int suffix_len,
    int uniform_k) {
    if (verify_row == nullptr || suffix_tokens == nullptr || suffix_len <= 0 || uniform_k <= 0) return 0;
    const int count = std::min({suffix_len, uniform_k, kMaxBatchedDraftTokens});
    for (int k = 1; k <= count; ++k) verify_row[k] = suffix_tokens[k - 1];
    return count;
}

}  // namespace chonk
