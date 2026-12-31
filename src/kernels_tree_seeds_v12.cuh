#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace chonk::kernels {

// ============================================================================
// Tree-Safe AffQ4 Stage-0 Seed Packer (`dflash_pack_tree_affq4_seeds_v12_kernel`)
// Fixes linear-chain bug (`verify_toks[m+1]`) in `dflash_pack_affq4_seeds_kernel`!
// For each node u in [0..M-1]:
//   1. Scans tree_parents[0..M-1] (or packed 4-bit parents) to find ALL true tree
//      children {c : parent[c] == u}.
//   2. Records primary_child_tok[u] = first valid child token (or -1 if leaf).
//   3. Packs distinct tree children tokens first, then fills remaining slots up to 4
//      from draft_top_i[draft_row, 0..top_scan-1], deduplicating against already-packed
//      seeds (and optionally against legacy Stage-0 slot 0 if skip_linear_slot0 is true).
// ============================================================================

template <typename ParentT = int32_t>
__global__ void dflash_pack_tree_affq4_seeds_v12_kernel(
    const int32_t* __restrict__ verify_toks,       // [M] token ID at each tree node
    const ParentT* __restrict__ tree_parents,      // optional [M] parent idx (-1 for root; nullptr -> linear chain)
    const int32_t* __restrict__ draft_top_i,       // optional [M_draft, top_stride] descending draft candidates
    const int32_t* __restrict__ node_to_draft_row, // optional [M] maps node u -> row in draft_top_i (nullptr -> u)
    int32_t*       __restrict__ seed_cands,        // [M, 4] output
    int32_t*       __restrict__ primary_child_tok, // optional [M] output: first child token (-1 if leaf)
    int                         M,
    int                         M_draft,
    int                         top_stride,
    bool                        skip_linear_slot0) // true only if caller feeds legacy Stage-0 reading verify_toks[u+1]
{
    const int u = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (u >= M) return;

    int32_t* dst = seed_cands + static_cast<size_t>(u) * 4;
    int32_t packed[4] = {-1, -1, -1, -1};
    int out_k = 0;

    const int32_t linear_skip = (skip_linear_slot0 && verify_toks != nullptr && (u + 1) < M)
                                    ? __ldg(verify_toks + u + 1)
                                    : -1;

    auto push_unique = [&](int32_t tok) {
        if (tok < 0 || out_k >= 4) return;
        if (skip_linear_slot0 && tok == linear_skip) return;
        for (int p = 0; p < out_k; ++p) {
            if (packed[p] == tok) return;
        }
        packed[out_k++] = tok;
    };

    int32_t first_child = -1;
    if (verify_toks != nullptr) {
        if (tree_parents == nullptr) {
            // Linear chain fallback: node u's sole child is u + 1
            if (u + 1 < M) {
                const int32_t ct = __ldg(verify_toks + u + 1);
                if (ct >= 0) {
                    first_child = ct;
                    push_unique(ct);
                }
            }
        } else {
            // General tree topology: collect ALL true children {c : tree_parents[c] == u}
            for (int c = 0; c < M; ++c) {
                if (c == u) continue;
                if (static_cast<int>(__ldg(tree_parents + c)) == u) {
                    const int32_t ct = __ldg(verify_toks + c);
                    if (ct >= 0) {
                        if (first_child < 0) first_child = ct;
                        push_unique(ct);
                    }
                }
            }
        }
    }

    if (primary_child_tok != nullptr) {
        primary_child_tok[u] = first_child;
    }

    // Fill remaining seed slots with top draft candidates for node u
    if (draft_top_i != nullptr && top_stride > 0 && out_k < 4) {
        const int d_row = (node_to_draft_row != nullptr) ? __ldg(node_to_draft_row + u) : u;
        if (d_row >= 0 && d_row < M_draft) {
            const int32_t* src = draft_top_i + static_cast<size_t>(d_row) * top_stride;
            const int lim = min(top_stride, 8);
            for (int i = 0; i < lim && out_k < 4; ++i) {
                push_unique(__ldg(src + i));
            }
        }
    }

    dst[0] = packed[0];
    dst[1] = packed[1];
    dst[2] = packed[2];
    dst[3] = packed[3];
}

template <typename ParentT = int32_t>
inline cudaError_t launch_dflash_pack_tree_affq4_seeds_v12(
    const int32_t* verify_toks,
    const ParentT* tree_parents,
    const int32_t* draft_top_i,
    const int32_t* node_to_draft_row,
    int32_t*       seed_cands,
    int32_t*       primary_child_tok,
    int            M,
    int            M_draft,
    int            top_stride = 32,
    bool           skip_linear_slot0 = false,
    cudaStream_t   stream = nullptr)
{
    if (M <= 0 || seed_cands == nullptr) return cudaErrorInvalidValue;
    const int blocks = (M + 31) >> 5;
    dflash_pack_tree_affq4_seeds_v12_kernel<ParentT><<<blocks, 32, 0, stream>>>(
        verify_toks, tree_parents, draft_top_i, node_to_draft_row,
        seed_cands, primary_child_tok, M, M_draft, top_stride, skip_linear_slot0);
    return cudaGetLastError();
}

} // namespace chonk::kernels
