#include "dflash_batch_state.hpp"
#include "mtp_adaptive.hpp"

#include <cassert>
#include <cstdio>

using chonk::batch_dflash_router_allows;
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

    std::puts("ALL DFLASH BATCH STATE TESTS PASSED!");
    return 0;
}
