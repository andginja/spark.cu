#pragma once

namespace chonk {

// Single-slot C1 DFlash cache only covers slots 0..3; batched DFlash slots 4..7
// must retain their per-slot batch-pending state across a B==1 collapse because
// the single-slot migration helper is a no-op there.
inline bool dflash_batch_single_migration_supported(int slot, int n_tokens, int max_tap_stride) {
    return slot >= 0 && slot < 4 && n_tokens > 0 && n_tokens <= max_tap_stride;
}

// Returns true only when the C1 collapse actually consumed the pending batch
// taps (or there was nothing pending), so host-side pending mirror fields can be
// cleared without discarding live batch state for slots 4..7.
inline bool dflash_batch_collapse_clears_pending(int pending_ingest, bool migrated) {
    return pending_ingest <= 0 || migrated;
}

} // namespace chonk
