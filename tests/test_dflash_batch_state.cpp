#include "dflash_batch_state.hpp"
#include "graph_cache_state.hpp"
#include "mtp_adaptive.hpp"

#include <cassert>
#include <cstdio>

using chonk::batch_dflash_router_allows;
using chonk::batch_mtp_graph_key;
using chonk::dflash_fused_graph_variant;
using chonk::dflash_tree_graph_variant;
using chonk::quantize_cascade_p_common_pages;
using chonk::dflash_batch_collapse_clears_pending;
using chonk::dflash_batch_single_migration_supported;
using chonk::DualDrafterState;
using chonk::dual_drafter_on_dflash_round;

int main() {
    // High-slot C1 collapse: slots 4..7 cannot use the single-slot cache, so
    // the migration helper no-ops and host pending batch state must survive.
    {
        assert(dflash_batch_single_migration_supported(0, 4, 16));
        assert(dflash_batch_single_migration_supported(3, 16, 16));
        assert(!dflash_batch_single_migration_supported(4, 4, 16));
        assert(!dflash_batch_single_migration_supported(7, 1, 16));
        assert(!dflash_batch_single_migration_supported(-1, 4, 16));
        assert(!dflash_batch_single_migration_supported(0, 0, 16));
        assert(!dflash_batch_single_migration_supported(0, 17, 16));

        // Failed/no-op migration on a high slot -> preserve pending count/flags.
        assert(!dflash_batch_collapse_clears_pending(4, /*migrated=*/false));
        // Successful migration -> clear host mirror.
        assert(dflash_batch_collapse_clears_pending(4, /*migrated=*/true));
        // Nothing pending -> clearing is harmless.
        assert(dflash_batch_collapse_clears_pending(0, /*migrated=*/false));
    }

    // Batched hybrid routing honors on_dflash_round demotion instead of
    // remaining sticky in DFlash2.
    {
        DualDrafterState st;
        st.reset(/*start_dflash=*/false, 16);
        assert(batch_dflash_router_allows(st, /*hybrid_dflash=*/true, /*multistem=*/false));
        const bool demoted = dual_drafter_on_dflash_round(
            st, /*n_acc=*/0, /*df_B=*/8, /*df_B_cfg=*/16,
            /*e_acc=*/0.4f, /*tail_surv=*/0.1f, /*e_acc_proj15=*/0.5f,
            /*fixed_block=*/false, /*hybrid_dflash=*/true, /*probe_sum_limit=*/2);
        assert(demoted);
        assert(!st.prefer_dflash);
        assert(st.dflash_total_rounds > 0);
        assert(!batch_dflash_router_allows(st, /*hybrid_dflash=*/true, /*multistem=*/false));
        // Pure/non-hybrid DFlash is not governed by the hybrid EAGLE router.
        assert(batch_dflash_router_allows(st, /*hybrid_dflash=*/false, /*multistem=*/false));
        // Re-promotion (e.g. after C1 EAGLE) restores eligibility.
        st.prefer_dflash = true;
        st.dflash_cooldown = 0;
        assert(batch_dflash_router_allows(st, /*hybrid_dflash=*/true, /*multistem=*/false));

        // Multi-stem cooldown gate mirrors C1 allow_df_now behavior.
        DualDrafterState ms;
        ms.reset(/*start_dflash=*/true, 16);
        ms.prefer_dflash = false;
        ms.dflash_total_rounds = 3;
        ms.dflash_cooldown = 4;
        assert(!batch_dflash_router_allows(ms, /*hybrid_dflash=*/true, /*multistem=*/true));
        ms.dflash_cooldown = 0;
        assert(batch_dflash_router_allows(ms, /*hybrid_dflash=*/true, /*multistem=*/true));
    }

    // Graph cache key/index policy regression:
    // - suffix override toggles cannot change the batched MTP graph key
    // - cascade p_common buckets reduce graph churn while staying bounded
    // - DFlash fused/tree variant indices are stable and within cache bounds
    {
        const int k_greedy = batch_mtp_graph_key(true, 2, true, 3, false);
        const int k_sample = batch_mtp_graph_key(true, 2, true, 3, true);
        assert(k_greedy != k_sample);
        // No n_draft_override/any_ext input exists in this key by construction.
        assert(batch_mtp_graph_key(true, 2, true, 3, false) == k_greedy);

        assert(quantize_cascade_p_common_pages(0) == 0);
        assert(quantize_cascade_p_common_pages(3) == 0);
        assert(quantize_cascade_p_common_pages(4) == 4);
        assert(quantize_cascade_p_common_pages(5) == 4);
        assert(quantize_cascade_p_common_pages(7) == 4);
        assert(quantize_cascade_p_common_pages(8) == 8);
        assert(quantize_cascade_p_common_pages(15) == 8);
        assert(quantize_cascade_p_common_pages(16) == 16);
        // Monotonic non-increasing bucket stability as prefix grows within a bucket.
        for (int p = 4; p < 4096; ++p) {
            const int q = quantize_cascade_p_common_pages(p);
            assert(q >= 4 && q <= p && (q & (q - 1)) == 0);
        }

        const int f0 = dflash_fused_graph_variant(true, true, true, false, false, false, false);
        const int f1 = dflash_fused_graph_variant(true, true, true, true, false, false, false);
        const int f2 = dflash_fused_graph_variant(true, true, true, false, false, false, true);
        assert(f0 >= 0 && f0 < 128 && f1 >= 0 && f1 < 128 && f2 >= 0 && f2 < 128);
        assert(f0 != f1 && f0 != f2 && f1 != f2);

        for (int ms = 0; ms < 2; ++ms) {
            for (int forks = 0; forks <= 4; ++forks) {
                for (int dosa = 0; dosa < 2; ++dosa) {
                    for (int sample = 0; sample < 2; ++sample) {
                        const int v = dflash_tree_graph_variant(
                            ms != 0, forks, dosa != 0, true, true, true, false, false, sample != 0);
                        assert(v >= 0 && v < 1280);
                    }
                }
            }
        }
        assert(dflash_tree_graph_variant(false, 1, false, true, true, true, false, false, false) !=
               dflash_tree_graph_variant(false, 2, false, true, true, true, false, false, false));
        assert(dflash_tree_graph_variant(false, 1, false, true, true, true, false, false, false) !=
               dflash_tree_graph_variant(true, 1, false, true, true, true, false, false, false));
    }

    std::puts("ALL DFLASH BATCH STATE TESTS PASSED!");
    return 0;
}
