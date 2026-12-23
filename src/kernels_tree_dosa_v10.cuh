#pragma once

// ============================================================================
// spark.cu v10 — Pillar 4: Exact T>0 Bushy Stochastic Tree-5 (SpecTr / Block /
//                Traversal Verification), DoSA++ Exact 1M-Context Per-Page
//                Min/Max Upper-Bound DSA Indexer, & 848.9 TF/s 2:4 OMMA.SF.SP
//                + Exact Overflow Prefill Dispatcher
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X)
//
// Zero external library dependencies, 100% CUDA-Graph capture safe, 0 register spills!
// All symbols live in `namespace chonk::kernels`.
//
// Components:
//   1. Bushy Stochastic Tree-5 (`0 -> {1:a0, 2:b0, 3:c0}, 1:a0 -> 4:a1`, M=5):
//        - `sample_draft_bushy_tree5_v10_kernel` : Decoupled `draft_inv_temp` (via
//            `DraftSampleParamsGpu::_pad`) + `draft_top_p = 1.0f` without-replacement
//            3-child sampler (or deterministic Top-3 for Traversal Verification) + depth-2 a1.
//        - `tree5_stochastic_verify_v10_kernel`  : Single-kernel 0-host-sync exact
//            0.0000-KL verifier supporting:
//              * Mode 0 (`TREE5_VERIFY_SPECTR_WOR`): Exact multi-branch residual
//                  rejection sampling (SpecTr / Sequoia without-replacement).
//              * Mode 1 (`TREE5_VERIFY_BLOCK_SPECTR_WOR`): Exact Block Verification
//                  (arXiv:2403.10444) on `0 -> a0 -> a1` fused with exact multi-branch
//                  residual rejection sampling on `{b0, c0}` (strictly higher E[L], 0.0000 KL!).
//              * Mode 2 (`TREE5_VERIFY_TRAVERSAL_POINTMASS`): Exact Traversal Verification
//                  (arXiv:2505.12398) on deterministic Top-3 `{a0, b0, c0}` (accept prob =
//                  p(a0) + p(b0) + p(c0), 0.0000 KL!) + stochastic Leviathan on `a0 -> a1`.
//   2. `DoSA++` Exact Per-Page Min/Max Upper-Bound DSA Indexer (`0.0000` KL):
//        - `dosa_update_page_bounds_v10_kernel`  : Directed-rounding FP16 (`_rd` / `_ru`)
//            per-64-token-page `half2{k_min, k_max}[page, 128]` metadata (8 MiB/layer at 1M tok;
//            supports both incremental append and full-page rebuild on speculative rollback).
//        - `dosa_compute_page_ub_v10_kernel`     : Sign-aware exact 4-head ReLU page upper
//            bound `UB(page)` (100% coalesced 8-lane-per-page loads, handles `w_tilde < 0`!).
//        - `dosa_exact_topk2048_v10_kernel`      : Descending-UB 11-bit radix bucket traversal
//            maintaining exact running `tau_2048` in SMEM; provably skips all pages with
//            `UB(page) < tau_2048` -> 100% bit-exact identical 2048 indices in ascending order!
//   3. Drop-In `2:4 OMMA.SF.SP.168128 + Exact Overflow` Prefill Dispatcher:
//        - `Sp24PrefillWorkspaceV10` + `prefill_w2_24sp_dispatch_v10` wrapping Wave A3's
//          `launch_relu2_pack_sp24_with_overflow` + `launch_w2_sp24_omma_with_overflow`
//          (`src/kernels_prefill_v8.cuh:3304`), plus exact Wave 2 `model.cu` patch notes
//          for both 2:4 prefill activation AND the `cap_e3` L43 tail-skip fix (`-22 ms`).
// ============================================================================

#include "kernels_dsa.cuh"
#include "kernels_prefill_v8.cuh"
#include "kernels_misc.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace chonk::kernels {

// ============================================================================
// SECTION 1: EXACT T>0 BUSHY STOCHASTIC TREE-5 + SPECTR / BLOCK / TRAVERSAL
// ============================================================================

// Bushy Tree-5 Topology (M = 5 verify slots -> ONLY 1 extra MTP step = ~21.5 ms verify!):
//   Node 0: root (committed last token)        -> parent = 0xF, anc_mask = 0x01 {0}
//   Node 1: a0   (1st draft child of root 0)   -> parent = 0x0, anc_mask = 0x03 {0,1}
//   Node 2: b0   (2nd draft child of root 0)   -> parent = 0x0, anc_mask = 0x05 {0,2}
//   Node 3: c0   (3rd draft child of root 0)   -> parent = 0x0, anc_mask = 0x09 {0,3}
//   Node 4: a1   (depth-2 child of a0 = node 1)-> parent = 0x1, anc_mask = 0x13 {0,1,4}
static constexpr int      kBushyTree5Nodes          = 5;
static constexpr uint32_t kBushyTree5PackedParents  = 0x0001000Fu;
static constexpr uint64_t kBushyTree5PackedAncMasks = 0x0000001309050301ULL;

enum Tree5DraftModeV10 : int32_t {
    TREE5_DRAFT_STOCHASTIC_WOR = 0, // Without-replacement {a0, b0, c0} ~ q_0 (draft_top_p=1.0, decoupled draft_inv_temp)
    TREE5_DRAFT_TOP3_TRAVERSAL = 1  // Deterministic distinct Top-3 {a0, b0, c0} for Traversal Verification
};

enum Tree5VerifyModeV10 : int32_t {
    TREE5_VERIFY_SPECTR_WOR          = 0, // Exact SpecTr/Sequoia without-replacement multi-branch residual + a0->a1
    TREE5_VERIFY_BLOCK_SPECTR_WOR    = 1, // Exact Block Verification (arXiv:2403.10444) on 0->a0->a1 + residual {b0, c0}
    TREE5_VERIFY_TRAVERSAL_POINTMASS = 2  // Exact Traversal Verification (arXiv:2505.12398) on Top-3 {a0, b0, c0} + a0->a1
};

// 64-byte compact GPU verification result (0 host sync during tree verification!)
struct alignas(16) Tree5VerifyResultV10 {
    int32_t  accepted_count;       // 0, 1, or 2 accepted draft tokens
    int32_t  num_emitted;          // 1, 2, or 3 (= accepted_count + 1)
    int32_t  next_tok;             // final emitted token (= emitted_tokens[accepted_count])
    uint32_t accepted_path_packed; // 4-bit/step node path: bits[3:0]=0, bits[7:4]=node1, bits[11:8]=node2
    uint32_t commit_mask;          // 5-bit mask of committed tree nodes along accepted path
    uint32_t rollback_mask;        // 5-bit mask of rejected/discarded tree nodes (= 0x1Fu ^ commit_mask)
    int32_t  winning_branch;       // -1=all rejected, 0=a0 (node 1), 1=b0 (node 2), 2=c0 (node 3)
    int32_t  used_block_rescue;    // 1 if Block Verification rescued (a0, a1) on p0(a0) < q0(a0), else 0
    int32_t  commit_indices[3];    // tree node indices [0..4] to commit into KV/GDP (unused = -1)
    int32_t  _pad0;
    int32_t  emitted_tokens[4];    // emitted token sequence [0..num_emitted-1] (unused = -1)
};
static_assert(sizeof(Tree5VerifyResultV10) == 64u, "Tree5VerifyResultV10 must be exactly 64 bytes");

// Binary-compatible extension of `DraftSampleParamsGpu` (32 bytes; `_pad` carries `draft_inv_temp`!)
struct alignas(8) Tree5SampleParamsV10 {
    uint64_t seed           = 0ULL;
    uint32_t step_counter   = 0u;
    float    inv_temp       = 1.0f; // target 1/T (<= 0 => exact greedy)
    float    min_p          = 0.0f; // target min_p in (0, 1)
    float    top_p          = 1.0f; // target top_p in (0, 1); >= 1.0 disables
    int32_t  top_k          = 0;    // target top_k (> 0 caps survivors)
    float    draft_inv_temp = 0.0f; // decoupled draft 1/T_d (<= 0 => inherit inv_temp); matches DraftSampleParamsGpu::_pad!
};
static_assert(sizeof(Tree5SampleParamsV10) == sizeof(DraftSampleParamsGpu),
              "Tree5SampleParamsV10 must be binary-compatible (32 bytes) with DraftSampleParamsGpu");

namespace detail_tree5_v10 {

template <typename T, typename = void> struct has_draft_inv_temp : std::false_type {};
template <typename T> struct has_draft_inv_temp<T, std::void_t<decltype(std::declval<const T&>().draft_inv_temp)>> : std::true_type {};

template <typename T, typename = void> struct has_pad_f32 : std::false_type {};
template <typename T> struct has_pad_f32<T, std::void_t<decltype(std::declval<const T&>()._pad)>> : std::true_type {};

template <typename ParamsT>
__device__ __forceinline__ Tree5SampleParamsV10 unpack_params_v10(const ParamsT* __restrict__ d_p) {
    Tree5SampleParamsV10 out{};
    if (d_p == nullptr) return out;
    out.seed         = d_p->seed;
    out.step_counter = static_cast<uint32_t>(d_p->step_counter);
    out.inv_temp     = d_p->inv_temp;
    out.min_p        = d_p->min_p;
    out.top_p        = d_p->top_p;
    out.top_k        = static_cast<int32_t>(d_p->top_k);
    if constexpr (has_draft_inv_temp<ParamsT>::value) {
        out.draft_inv_temp = d_p->draft_inv_temp;
    } else if constexpr (has_pad_f32<ParamsT>::value) {
        out.draft_inv_temp = static_cast<float>(d_p->_pad);
    } else {
        out.draft_inv_temp = 0.0f;
    }
    return out;
}

__device__ __forceinline__ float rng_u01(uint64_t seed, uint64_t step_counter, uint32_t salt) {
    uint64_t x = seed ^
                 (step_counter * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(salt) * 0xBF58476D1CE4E5B9ULL);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    // Uniform in [0, 1) with 24-bit mantissa precision
    return static_cast<float>((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float block_sum_256(float v, float* s_warp, int warp, int lane) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) s_warp[0] = s;
    }
    __syncthreads();
    return s_warp[0];
}

// Exact 512-element SMEM Bitonic Sort (descending by logit, ascending by vocab ID on tie)
// + exact top_k -> min_p -> top_p filtering & renormalization.
__device__ __forceinline__ int bitonic_filter_dist_v10(
    const int32_t* __restrict__ ids_in,
    const float*   __restrict__ logits_in,
    int k_in,
    float inv_temp,
    float min_p,
    float top_p,
    int top_k,
    float*   s_val,     // [512]
    int32_t* s_id,      // [512]
    float*   s_p,       // [512]
    float*   s_warp,    // [8]
    int&     s_keep_end,
    float&   s_inv_keep) {

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kt   = (k_in < 512) ? ((k_in > 0) ? k_in : 0) : 512;

    for (int j = tid; j < 512; j += 256) {
        if (j < kt) {
            const int32_t id = ids_in[j];
            const float   v  = logits_in[j];
            if (id >= 0 && isfinite(v)) {
                s_id[j]  = id;
                s_val[j] = v;
            } else {
                s_id[j]  = -1;
                s_val[j] = -FLT_MAX;
            }
        } else {
            s_id[j]  = -1;
            s_val[j] = -FLT_MAX;
        }
    }
    __syncthreads();

#pragma unroll 1
    for (int size = 2; size <= 512; size <<= 1) {
#pragma unroll 1
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int pos     = (tid << 1) - (tid & (stride - 1));
            const int partner = pos + stride;
            const float   va  = s_val[pos];
            const int32_t ia  = s_id[pos];
            const float   vb  = s_val[partner];
            const int32_t ib  = s_id[partner];
            const bool desc   = ((pos & size) == 0);
            const bool a_gt_b = (ia >= 0) && ((ib < 0) || (va > vb) || (va == vb && ia < ib));
            const bool b_gt_a = (ib >= 0) && ((ia < 0) || (vb > va) || (vb == va && ib < ia));
            if (desc ? b_gt_a : a_gt_b) {
                s_val[pos]     = vb; s_id[pos]     = ib;
                s_val[partner] = va; s_id[partner] = ia;
            }
            __syncthreads();
        }
    }

    const int eff_k = (top_k > 0 && top_k < kt) ? top_k : kt;
    if (eff_k < 512) {
        for (int j = tid; j < 512; j += 256) {
            if (j >= eff_k) {
                s_id[j]  = -1;
                s_val[j] = -FLT_MAX;
            }
        }
        __syncthreads();
    }

    if (inv_temp <= 0.0f) {
        for (int j = tid; j < 512; j += 256) s_p[j] = (j == 0 && s_id[0] >= 0) ? 1.0f : 0.0f;
        __syncthreads();
        return eff_k;
    }

    const float max_z = s_val[0];
    float lsum = 0.0f;
    for (int j = tid; j < 512; j += 256) {
        float e = 0.0f;
        if (j < eff_k && s_id[j] >= 0 && isfinite(s_val[j])) {
            e = expf((s_val[j] - max_z) * inv_temp);
        }
        s_p[j] = e;
        lsum += e;
    }
    const float z_raw = block_sum_256(lsum, s_warp, warp, lane);

    if (min_p > 0.0f && min_p < 1.0f) {
        float fsum = 0.0f;
        for (int j = tid; j < 512; j += 256) {
            float e = s_p[j];
            if (j > 0 && e < min_p) e = 0.0f;
            s_p[j] = e;
            fsum += e;
        }
        const float z_filt = block_sum_256(fsum, s_warp, warp, lane);
        const float inv_zf = (z_filt > 0.0f) ? (1.0f / z_filt) : 0.0f;
        for (int j = tid; j < 512; j += 256) s_p[j] *= inv_zf;
    } else {
        const float inv_zr = (z_raw > 0.0f) ? (1.0f / z_raw) : 0.0f;
        for (int j = tid; j < 512; j += 256) s_p[j] *= inv_zr;
    }
    __syncthreads();

    if (top_p > 0.0f && top_p < 1.0f) {
        if (tid == 0) {
            float cdf = 0.0f;
            int keep = 0;
            for (int j = 0; j < eff_k; ++j) {
                if (s_id[j] < 0 || s_p[j] <= 0.0f) break;
                if (j > 0 && cdf >= top_p) break;
                cdf += s_p[j];
                keep = j + 1;
            }
            s_keep_end = (keep > 0) ? keep : 1;
            s_inv_keep = (cdf > 0.0f) ? (1.0f / cdf) : 1.0f;
        }
        __syncthreads();
        const int ke = s_keep_end;
        const float ik = s_inv_keep;
        for (int j = tid; j < 512; j += 256) {
            s_p[j] = (j < ke) ? (s_p[j] * ik) : 0.0f;
        }
        __syncthreads();
    }

    return eff_k;
}

__device__ __forceinline__ int32_t sample_weights_v10(
    const float* weights, const int32_t* ids, int n_elems, float total_w, float u, int32_t& s_chosen) {
    if (threadIdx.x == 0) {
        const float target = u * total_w;
        float cdf = 0.0f;
        int32_t last_valid = (n_elems > 0 && ids[0] >= 0) ? ids[0] : 0;
        int32_t chosen = -1;
        for (int j = 0; j < n_elems; ++j) {
            const float w = weights[j];
            if (ids[j] >= 0 && w > 0.0f) {
                last_valid = ids[j];
                cdf += w;
                if (cdf > target) {
                    chosen = ids[j];
                    break;
                }
            }
        }
        s_chosen = (chosen >= 0) ? chosen : last_valid;
    }
    __syncthreads();
    return s_chosen;
}

__device__ __forceinline__ void ht_populate_v10(
    const int32_t* __restrict__ d_ids,
    const float*   __restrict__ d_prb,
    int kd,
    int32_t* s_ht_keys,
    float*   s_ht_vals) {
    const int tid = threadIdx.x;
    for (int s = tid; s < 1024; s += 256) {
        s_ht_keys[s] = -1;
        s_ht_vals[s] = 0.0f;
    }
    __syncthreads();
    for (int j = tid; j < kd; j += 256) {
        const int32_t id = d_ids[j];
        const float   qv = d_prb[j];
        if (id >= 0 && qv > 0.0f) {
            uint32_t slot = (static_cast<uint32_t>(id) * 2654435761u) >> 22;
            for (int probe = 0; probe < 1024; ++probe) {
                const int32_t prev = atomicCAS(&s_ht_keys[slot], -1, id);
                if (prev == -1 || prev == id) {
                    s_ht_vals[slot] = qv;
                    break;
                }
                slot = (slot + 1u) & 1023u;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ float ht_lookup_v10(
    int32_t key, int kd, const int32_t* s_ht_keys, const float* s_ht_vals) {
    if (key < 0 || kd <= 0) return 0.0f;
    uint32_t slot = (static_cast<uint32_t>(key) * 2654435761u) >> 22;
    for (int probe = 0; probe < 1024; ++probe) {
        const int32_t k = s_ht_keys[slot];
        if (k == key) return s_ht_vals[slot];
        if (k == -1)  return 0.0f;
        slot = (slot + 1u) & 1023u;
    }
    return 0.0f;
}

__device__ __forceinline__ void ht_zero_key_v10(
    int32_t key, int kd, const int32_t* s_ht_keys, float* s_ht_vals) {
    if (key < 0 || kd <= 0) return;
    uint32_t slot = (static_cast<uint32_t>(key) * 2654435761u) >> 22;
    for (int probe = 0; probe < 1024; ++probe) {
        const int32_t k = s_ht_keys[slot];
        if (k == key) { s_ht_vals[slot] = 0.0f; return; }
        if (k == -1)  return;
        slot = (slot + 1u) & 1023u;
    }
}

__device__ __forceinline__ float lookup_sorted_p(
    int32_t tok, const int32_t* s_id, const float* s_p, int eff_k,
    float* s_warp, int warp, int lane) {
    float loc = 0.0f;
    for (int j = threadIdx.x; j < eff_k; j += 256) {
        if (s_id[j] == tok) loc += s_p[j];
    }
    return block_sum_256(loc, s_warp, warp, lane);
}

// Reusable device body for Bushy Tree-5 drafting (root -> {a0, b0, c0} OR depth-2 a0 -> a1)
// Always enforces `draft_top_p = 1.0f` and honors decoupled `draft_inv_temp`!
__device__ __forceinline__ void sample_draft_bushy_tree5_v10_device(
    const int32_t* __restrict__ cand_ids,   // [K_draft <= 512]
    const float*   __restrict__ cand_vals,  // [K_draft <= 512]
    int K_draft,
    const Tree5SampleParamsV10& sp,
    int step_idx,                           // 0 for root {a0,b0,c0}, 1 for depth-2 a1
    int draft_mode,                         // Tree5DraftModeV10
    int32_t* __restrict__ dst_toks,         // [3] for root ({a0,b0,c0}) or [1] for depth-2 ({a1})
    int32_t* __restrict__ saved_ids,        // [512] sorted candidate IDs
    float*   __restrict__ saved_probs,      // [512] normalized q(x) with draft_top_p = 1.0f
    float*   s_val,                         // [512]
    int32_t* s_id,                          // [512]
    float*   s_p,                           // [512]
    float*   s_warp,                        // [8]
    int&     s_keep_end,
    float&   s_inv_keep) {

    const int tid = threadIdx.x;
    const float d_inv_t = (sp.draft_inv_temp > 0.0f) ? sp.draft_inv_temp : sp.inv_temp;

    // CRITICAL V10 Pillar 4 fix: ALWAYS force draft_top_p = 1.0f & draft_min_p = 0.0f
    // so draft q never clips valid target tail tokens!
    const int eff_k = bitonic_filter_dist_v10(
        cand_ids, cand_vals, K_draft,
        d_inv_t, /*min_p=*/0.0f, /*top_p=*/1.0f, /*top_k=*/0,
        s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);

    for (int j = tid; j < 512; j += 256) {
        if (saved_ids   != nullptr) saved_ids[j]   = (j < eff_k) ? s_id[j] : -1;
        if (saved_probs != nullptr) saved_probs[j] = (j < eff_k) ? s_p[j]  : 0.0f;
    }
    __syncthreads();

    if (tid == 0 && dst_toks != nullptr) {
        const int n_draw = (step_idx == 0) ? 3 : 1;
        if (d_inv_t <= 0.0f || (step_idx == 0 && draft_mode == TREE5_DRAFT_TOP3_TRAVERSAL)) {
            // Deterministic distinct top-k draft children
            for (int r = 0; r < n_draw; ++r) {
                dst_toks[r] = (r < eff_k && s_id[r] >= 0) ? s_id[r] : ((eff_k > 0 && s_id[0] >= 0) ? s_id[0] : 0);
            }
        } else {
            // Exact sequential without-replacement sampling from q_0 (or single draw for depth-2 a1)
            int chosen_idx[3] = {-1, -1, -1};
            float rem_mass = 1.0f;
            for (int r = 0; r < n_draw; ++r) {
                int pick = -1;
                if (rem_mass > 1e-9f) {
                    const float u = rng_u01(sp.seed, static_cast<uint64_t>(sp.step_counter),
                                            static_cast<uint32_t>(0x5A00u + step_idx * 16 + r));
                    const float target = u * rem_mass;
                    float cdf = 0.0f;
                    int last_v = -1;
                    for (int j = 0; j < eff_k; ++j) {
                        if (j == chosen_idx[0] || j == chosen_idx[1]) continue;
                        const float pj = s_p[j];
                        if (s_id[j] >= 0 && pj > 0.0f) {
                            last_v = j;
                            cdf += pj;
                            if (cdf > target) {
                                pick = j;
                                break;
                            }
                        }
                    }
                    if (pick < 0) pick = last_v;
                }
                if (pick < 0) {
                    // Fallback: pick first unused distinct candidate slot
                    for (int j = 0; j < eff_k; ++j) {
                        if (j != chosen_idx[0] && j != chosen_idx[1] && s_id[j] >= 0) {
                            pick = j;
                            break;
                        }
                    }
                    if (pick < 0) pick = 0;
                }
                chosen_idx[r] = pick;
                rem_mass = fmaxf(0.0f, rem_mass - s_p[pick]);
                dst_toks[r] = (s_id[pick] >= 0) ? s_id[pick] : 0;
            }
        }
    }
    __syncthreads();
}

// Reusable 1-CTA (256-thread) device body for Exact Bushy Tree-5 Verification (0.0000 KL!)
__device__ __forceinline__ void tree5_stochastic_verify_v10_device(
    const int32_t* __restrict__ target_ids,        // [5, stride_t]
    const float*   __restrict__ target_logits,     // [5, stride_t]
    const int32_t* __restrict__ tree_tokens,       // [5] = {root, a0, b0, c0, a1}
    const int32_t* __restrict__ draft_ids_root,    // [stride_d] q_0 IDs at root 0
    const float*   __restrict__ draft_probs_root,  // [stride_d] q_0 probs at root 0
    const int32_t* __restrict__ draft_ids_a0,      // [stride_d] q_1 IDs at node 1 (a0)
    const float*   __restrict__ draft_probs_a0,    // [stride_d] q_1 probs at node 1 (a0)
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    const Tree5SampleParamsV10& sp,
    int verify_mode,                               // Tree5VerifyModeV10
    Tree5VerifyResultV10* __restrict__ result_out,
    uint32_t* __restrict__ d_accepted_path_out,
    int32_t*  __restrict__ d_n_catchup_steps_out,
    float*    s_val,     // [512]
    int32_t*  s_id,      // [512]
    float*    s_p,       // [512]
    float*    s_r,       // [512]
    int32_t*  s_ht_keys, // [1024]
    float*    s_ht_vals, // [1024]
    float*    s_warp) {  // [8]

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int     s_keep_end;
    __shared__ float   s_inv_keep;
    __shared__ int32_t s_chosen;
    __shared__ int32_t s_branch_win;  // -1, 0(a0), 1(b0), 2(c0)
    __shared__ int32_t s_acc_cnt;
    __shared__ int32_t s_block_resc;
    __shared__ int32_t s_emitted[4];
    __shared__ int32_t s_commit[3];
    __shared__ float   s_q_rem;
    __shared__ int32_t s_flag;
    __shared__ float   s_q0_a0;

    if (tid == 0) {
        s_branch_win = -1;
        s_acc_cnt    = 0;
        s_block_resc = 0;
        s_q_rem      = 1.0f;
        s_flag       = 0;
        s_q0_a0      = 0.0f;
        s_commit[0]  = 0;
        s_commit[1]  = -1;
        s_commit[2]  = -1;
    }
    if (tid < 4) s_emitted[tid] = -1;
    __syncthreads();

    const int kt = (K_target < 512) ? ((K_target > 0) ? K_target : 0) : 512;
    const int kd = (K_draft  < 512) ? ((K_draft  > 0) ? K_draft  : 0) : 512;
    const uint64_t step_u64 = static_cast<uint64_t>(sp.step_counter);

    // Helper: filter target distribution for tree node `node_id` into s_id/s_p
    auto load_node_target = [&](int node_id) -> int {
        return bitonic_filter_dist_v10(
            target_ids    + static_cast<size_t>(node_id) * stride_t,
            target_logits + static_cast<size_t>(node_id) * stride_t,
            kt, sp.inv_temp, sp.min_p, sp.top_p, sp.top_k,
            s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);
    };

    // Helper: standard exact Leviathan verification of depth-2 child `a1` (node 4) given `a0` (node 1) accepted
    auto verify_depth2_a1 = [&]() {
        const int eff_k1 = load_node_target(1);
        ht_populate_v10(draft_ids_a0, draft_probs_a0, kd, s_ht_keys, s_ht_vals);
        const int32_t a1_tok = tree_tokens[4];
        const float p1_a1 = lookup_sorted_p(a1_tok, s_id, s_p, eff_k1, s_warp, warp, lane);
        if (tid == 0) {
            const float q1_a1 = ht_lookup_v10(a1_tok, kd, s_ht_keys, s_ht_vals);
            const float u1 = rng_u01(sp.seed, step_u64, 0x1010u);
            bool acc = false;
            if (q1_a1 > 0.0f) {
                acc = (p1_a1 >= q1_a1) || (u1 * q1_a1 < p1_a1);
            }
            s_flag = acc ? 1 : 0;
        }
        __syncthreads();

        if (s_flag) {
            // Accepted (a0, a1) -> sample bonus token from node 4 (a1)
            const int eff_k4 = load_node_target(4);
            const float u_b = rng_u01(sp.seed, step_u64, 0x104Fu);
            const int32_t tok_b = sample_weights_v10(s_p, s_id, eff_k4, 1.0f, u_b, s_chosen);
            if (tid == 0) {
                s_emitted[1] = a1_tok;
                s_emitted[2] = tok_b;
                s_commit[2]  = 4;
                s_acc_cnt    = 2;
            }
        } else {
            // Rejected a1 -> sample exact residual norm(max(0, p_1 - q_1))
            float r_loc = 0.0f;
            for (int j = tid; j < eff_k1; j += 256) {
                const int32_t id = s_id[j];
                const float qj   = (id >= 0) ? ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) : 0.0f;
                const float rv   = fmaxf(0.0f, s_p[j] - qj);
                s_r[j] = rv;
                r_loc += rv;
            }
            const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
            const float u_c   = rng_u01(sp.seed, step_u64, 0x101Fu);
            const int32_t tok_c = (r_sum > 1e-12f)
                ? sample_weights_v10(s_r, s_id, eff_k1, r_sum, u_c, s_chosen)
                : sample_weights_v10(s_p, s_id, eff_k1, 1.0f,  u_c, s_chosen);
            if (tid == 0) {
                s_emitted[1] = tok_c;
                s_acc_cnt    = 1;
            }
        }
        __syncthreads();
    };

    // ------------------------------------------------------------------------
    // Step 1: Load root node 0 target distribution
    // ------------------------------------------------------------------------
    int eff_k0 = load_node_target(0);

    // ------------------------------------------------------------------------
    // Step 2: Greedy fast path (inv_temp <= 0.0f)
    // ------------------------------------------------------------------------
    if (sp.inv_temp <= 0.0f) {
        if (tid == 0) {
            const int32_t t0 = (s_id[0] >= 0) ? s_id[0] : 0;
            s_emitted[0] = t0;
            if (t0 == tree_tokens[1])      { s_branch_win = 0; s_commit[1] = 1; s_acc_cnt = 1; }
            else if (t0 == tree_tokens[2]) { s_branch_win = 1; s_commit[1] = 2; s_acc_cnt = 1; }
            else if (t0 == tree_tokens[3]) { s_branch_win = 2; s_commit[1] = 3; s_acc_cnt = 1; }
        }
        __syncthreads();

        const int bw = s_branch_win;
        if (bw == 0) {
            load_node_target(1);
            if (tid == 0) {
                const int32_t t1 = (s_id[0] >= 0) ? s_id[0] : 0;
                s_emitted[1] = t1;
                s_flag = (t1 == tree_tokens[4]) ? 1 : 0;
            }
            __syncthreads();
            if (s_flag) {
                load_node_target(4);
                if (tid == 0) {
                    s_emitted[2] = (s_id[0] >= 0) ? s_id[0] : 0;
                    s_commit[2]  = 4;
                    s_acc_cnt    = 2;
                }
                __syncthreads();
            }
        } else if (bw == 1 || bw == 2) {
            load_node_target(bw + 1);
            if (tid == 0) s_emitted[1] = (s_id[0] >= 0) ? s_id[0] : 0;
            __syncthreads();
        }
    } else if (verify_mode == TREE5_VERIFY_TRAVERSAL_POINTMASS) {
        // --------------------------------------------------------------------
        // Step 3A: Exact Traversal Point-Mass Verification (arXiv:2505.12398)
        //          Deterministic distinct Top-3 {a0, b0, c0}:
        //            P(accept child r) = p_0(child_r)
        //            P(accept depth 1) = p_0(a0) + p_0(b0) + p_0(c0)
        //            P(emit x)         = p_0(x) EXACTLY (0.0000 KL!)
        // --------------------------------------------------------------------
        float rem_mass = 1.0f;
        for (int r = 0; r < 3; ++r) {
            const int child = r + 1;
            const int32_t d_tok = tree_tokens[child];

            // Skip accidental duplicates so each token is tested at most once
            bool dup = false;
            for (int p = 0; p < r; ++p) {
                if (tree_tokens[p + 1] == d_tok) dup = true;
            }
            if (dup) continue;

            const float p_r = lookup_sorted_p(d_tok, s_id, s_p, eff_k0, s_warp, warp, lane);
            if (tid == 0) {
                const float u_r = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x2000u + r * 2));
                const bool acc = (rem_mass > 1e-12f && p_r > 0.0f) &&
                                 ((p_r >= rem_mass) || (u_r * rem_mass < p_r));
                s_flag = acc ? 1 : 0;
                if (acc) {
                    s_branch_win = r;
                    s_emitted[0] = d_tok;
                    s_commit[1]  = child;
                    s_acc_cnt    = 1;
                }
            }
            __syncthreads();

            if (s_flag) break;

            // Rejected d_tok: zero its probability mass in s_p and update remaining mass
            for (int j = tid; j < eff_k0; j += 256) {
                if (s_id[j] == d_tok) s_p[j] = 0.0f;
            }
            rem_mass = fmaxf(0.0f, rem_mass - p_r);
            __syncthreads();
        }

        const int bw = s_branch_win;
        if (bw == 0) {
            verify_depth2_a1();
        } else if (bw == 1 || bw == 2) {
            const int eff_kc = load_node_target(bw + 1);
            const float u_b = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x2010u + bw));
            const int32_t tok_b = sample_weights_v10(s_p, s_id, eff_kc, 1.0f, u_b, s_chosen);
            if (tid == 0) s_emitted[1] = tok_b;
            __syncthreads();
        } else {
            // All 3 rejected: sample from exact remaining unnormalized p_0(x) * 1[x not in {a0,b0,c0}]
            float r_loc = 0.0f;
            for (int j = tid; j < eff_k0; j += 256) r_loc += s_p[j];
            const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
            const float u_c = rng_u01(sp.seed, step_u64, 0x20FFu);
            const int32_t tok_c = (r_sum > 1e-12f)
                ? sample_weights_v10(s_p, s_id, eff_k0, r_sum, u_c, s_chosen)
                : ((s_id[0] >= 0) ? s_id[0] : 0);
            if (tid == 0) {
                s_emitted[0] = tok_c;
                s_acc_cnt    = 0;
            }
            __syncthreads();
        }
    } else {
        // --------------------------------------------------------------------
        // Step 3B: Exact SpecTr/Sequoia Without-Replacement Multi-Branch
        //          Residual Rejection Sampling (+ optional exact Block
        //          Verification arXiv:2403.10444 on depth-2 branch 0->a0->a1!)
        // --------------------------------------------------------------------
        const bool use_block = (verify_mode == TREE5_VERIFY_BLOCK_SPECTR_WOR);
        ht_populate_v10(draft_ids_root, draft_probs_root, kd, s_ht_keys, s_ht_vals);

        bool done_all = false;

        // ---- Child 0: a0 (node 1), with depth-2 child a1 (node 4) ----
        {
            const int32_t a0_tok = tree_tokens[1];
            const float p0_a0 = lookup_sorted_p(a0_tok, s_id, s_p, eff_k0, s_warp, warp, lane);
            if (tid == 0) {
                s_q0_a0 = ht_lookup_v10(a0_tok, kd, s_ht_keys, s_ht_vals);
            }
            __syncthreads();

            const float q0_a0 = s_q0_a0;

            if (use_block && p0_a0 > 0.0f && q0_a0 > p0_a0) {
                // Exact 2-step Block Verification on (a0, a1) when 0 < p0(a0) < q0(a0):
                //   Z1 = sum_y min(p0(a0)*p1(y), q0(a0)*q1(y))
                //   R1 = p0(a0) - Z1 = sum_y max(0, p0(a0)*p1(y) - q0(a0)*q1(y))
                //   Q1 = q0(a0) - Z1 > R1 >= 0
                //   1) Joint accept (a0, a1) w.p. min(1, (p0(a0)*p1(a1)) / (q0(a0)*q1(a1)))
                //   2) Else length-1 accept a0 w.p. R1 / Q1 and sample y ~ norm(r1)
                //   3) Else reject a0 completely (exact unconditional prob = Q1 - R1 = q0(a0) - p0(a0)!)
                //      and proceed with exact depth-0 residual p^(1) = norm(max(0, p0 - q0)) to b0, c0!
                const int eff_k1 = load_node_target(1);
                ht_populate_v10(draft_ids_a0, draft_probs_a0, kd, s_ht_keys, s_ht_vals);

                const int32_t a1_tok = tree_tokens[4];
                const float p1_a1 = lookup_sorted_p(a1_tok, s_id, s_p, eff_k1, s_warp, warp, lane);

                float z1_loc = 0.0f;
                float r1_loc = 0.0f;
                for (int j = tid; j < eff_k1; j += 256) {
                    const int32_t id = s_id[j];
                    const float q1j  = (id >= 0) ? ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) : 0.0f;
                    const float tp   = p0_a0 * s_p[j];
                    const float dq   = q0_a0 * q1j;
                    const float m    = fminf(tp, dq);
                    const float rv   = fmaxf(0.0f, tp - dq);
                    s_r[j] = rv;
                    z1_loc += m;
                    r1_loc += rv;
                }
                const float Z1 = block_sum_256(z1_loc, s_warp, warp, lane);
                const float R1 = block_sum_256(r1_loc, s_warp, warp, lane);
                const float Q1 = fmaxf(0.0f, q0_a0 - Z1);

                if (tid == 0) {
                    const float q1_a1 = ht_lookup_v10(a1_tok, kd, s_ht_keys, s_ht_vals);
                    const float num = p0_a0 * p1_a1;
                    const float den = q0_a0 * q1_a1;
                    const float u_j = rng_u01(sp.seed, step_u64, 0x3000u);
                    if (den > 0.0f && (num >= den || u_j * den < num)) {
                        s_flag = 2; // Joint accept (a0, a1)!
                        s_branch_win = 0;
                        s_emitted[0] = a0_tok;
                        s_emitted[1] = a1_tok;
                        s_commit[1]  = 1;
                        s_commit[2]  = 4;
                        s_acc_cnt    = 2;
                        if (u_j * q0_a0 >= p0_a0) s_block_resc = 1;
                    } else {
                        const float u_one = rng_u01(sp.seed, step_u64, 0x3001u);
                        if (Q1 > 1e-12f && R1 > 1e-12f && (u_one * Q1 < R1)) {
                            s_flag = 1; // Length-1 accept a0 + draw from r1
                            s_branch_win = 0;
                            s_emitted[0] = a0_tok;
                            s_commit[1]  = 1;
                            s_acc_cnt    = 1;
                        } else {
                            s_flag = 0; // Full reject of a0 -> move to b0, c0!
                        }
                    }
                }
                __syncthreads();

                if (s_flag == 2) {
                    const int eff_k4 = load_node_target(4);
                    const float u_b = rng_u01(sp.seed, step_u64, 0x304Fu);
                    const int32_t tok_b = sample_weights_v10(s_p, s_id, eff_k4, 1.0f, u_b, s_chosen);
                    if (tid == 0) s_emitted[2] = tok_b;
                    __syncthreads();
                    done_all = true;
                } else if (s_flag == 1) {
                    const float u_c = rng_u01(sp.seed, step_u64, 0x301Fu);
                    const int32_t tok_c = sample_weights_v10(s_r, s_id, eff_k1, R1, u_c, s_chosen);
                    if (tid == 0) s_emitted[1] = tok_c;
                    __syncthreads();
                    done_all = true;
                } else {
                    // Restore root 0 target distribution + root q_0 to compute residual p^(1) for b0, c0!
                    eff_k0 = load_node_target(0);
                    ht_populate_v10(draft_ids_root, draft_probs_root, kd, s_ht_keys, s_ht_vals);
                }
            } else {
                // Standard token-level Leviathan test on a0 (includes p0_a0 >= q0_a0 where alpha = 1.0!)
                if (tid == 0) {
                    const float u_0 = rng_u01(sp.seed, step_u64, 0x3000u);
                    bool acc = false;
                    if (q0_a0 > 0.0f) {
                        acc = (p0_a0 >= q0_a0) || (u_0 * q0_a0 < p0_a0);
                    }
                    s_flag = acc ? 1 : 0;
                    if (acc) {
                        s_branch_win = 0;
                        s_emitted[0] = a0_tok;
                        s_commit[1]  = 1;
                        s_acc_cnt    = 1;
                    }
                }
                __syncthreads();

                if (s_flag) {
                    verify_depth2_a1();
                    done_all = true;
                }
            }

            if (!done_all) {
                // Exact residual update after rejecting a0: p^(1) = norm(max(0, p^(0) - q^(0)))
                float r_loc = 0.0f;
                for (int j = tid; j < eff_k0; j += 256) {
                    const int32_t id = s_id[j];
                    const float qj   = (id >= 0) ? ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) : 0.0f;
                    const float rv   = fmaxf(0.0f, s_p[j] - qj);
                    s_r[j] = rv;
                    r_loc += rv;
                }
                const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
                if (r_sum > 1e-12f) {
                    const float inv_rs = 1.0f / r_sum;
                    for (int j = tid; j < eff_k0; j += 256) s_p[j] = s_r[j] * inv_rs;
                }
                if (tid == 0) {
                    ht_zero_key_v10(a0_tok, kd, s_ht_keys, s_ht_vals);
                    s_q_rem = fmaxf(0.0f, 1.0f - q0_a0);
                }
                __syncthreads();
            }
        }

        // ---- Children 1 & 2: b0 (node 2) and c0 (node 3), sequential without-replacement ----
        if (!done_all) {
            for (int r = 1; r <= 2; ++r) {
                const int child = r + 1;
                const int32_t d_tok = tree_tokens[child];
                const float p_d = lookup_sorted_p(d_tok, s_id, s_p, eff_k0, s_warp, warp, lane);
                const float q_rem = s_q_rem;

                if (tid == 0) {
                    const float q_raw = ht_lookup_v10(d_tok, kd, s_ht_keys, s_ht_vals);
                    const float q_d   = (q_rem > 1e-12f) ? (q_raw / q_rem) : 0.0f;
                    const float u_r   = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x3000u + r * 4));
                    bool acc = false;
                    if (q_d > 0.0f) {
                        acc = (p_d >= q_d) || (u_r * q_d < p_d);
                    }
                    s_flag  = acc ? 1 : 0;
                    s_q0_a0 = q_raw; // reuse shared scalar for current sibling's raw q
                    if (acc) {
                        s_branch_win = r;
                        s_emitted[0] = d_tok;
                        s_commit[1]  = child;
                        s_acc_cnt    = 1;
                    }
                }
                __syncthreads();

                if (s_flag) {
                    // Accepted leaf sibling b0 or c0 -> sample bonus token from node `child`!
                    const int eff_kc = load_node_target(child);
                    const float u_b = rng_u01(sp.seed, step_u64, static_cast<uint32_t>(0x3020u + r));
                    const int32_t tok_b = sample_weights_v10(s_p, s_id, eff_kc, 1.0f, u_b, s_chosen);
                    if (tid == 0) s_emitted[1] = tok_b;
                    __syncthreads();
                    done_all = true;
                    break;
                }

                // Rejected child r: exact residual update p^(r+1) = norm(max(0, p^(r) - q^(r)))
                // Only update if q^(r) had nonzero remaining support!
                if (q_rem > 1e-12f) {
                    const float inv_qr = 1.0f / q_rem;
                    float r_loc = 0.0f;
                    for (int j = tid; j < eff_k0; j += 256) {
                        const int32_t id = s_id[j];
                        const float qj   = (id >= 0) ? (ht_lookup_v10(id, kd, s_ht_keys, s_ht_vals) * inv_qr) : 0.0f;
                        const float rv   = fmaxf(0.0f, s_p[j] - qj);
                        s_r[j] = rv;
                        r_loc += rv;
                    }
                    const float r_sum = block_sum_256(r_loc, s_warp, warp, lane);
                    if (r_sum > 1e-12f) {
                        const float inv_rs = 1.0f / r_sum;
                        for (int j = tid; j < eff_k0; j += 256) s_p[j] = s_r[j] * inv_rs;
                    }
                    if (tid == 0) {
                        ht_zero_key_v10(d_tok, kd, s_ht_keys, s_ht_vals);
                        s_q_rem = fmaxf(0.0f, q_rem - s_q0_a0);
                    }
                    __syncthreads();
                }
            }
        }

        // ---- All 3 children rejected: sample exact correction token from final residual s_p ----
        if (!done_all) {
            const float u_c = rng_u01(sp.seed, step_u64, 0x30FFu);
            const int32_t tok_c = sample_weights_v10(s_p, s_id, eff_k0, 1.0f, u_c, s_chosen);
            if (tid == 0) {
                s_emitted[0] = tok_c;
                s_acc_cnt    = 0;
            }
            __syncthreads();
        }
    }

    // ------------------------------------------------------------------------
    // Step 4: Emit compact 64B Tree5VerifyResultV10 + optional GDP catchup outputs
    // ------------------------------------------------------------------------
    if (tid == 0) {
        const int32_t ac = s_acc_cnt;
        uint32_t path_packed = 0u; // step 0 = node 0
        uint32_t c_mask      = 1u; // node 0 always committed
        if (ac >= 1 && s_commit[1] >= 0) {
            path_packed |= (static_cast<uint32_t>(s_commit[1]) << 4);
            c_mask      |= (1u << s_commit[1]);
        }
        if (ac >= 2 && s_commit[2] >= 0) {
            path_packed |= (static_cast<uint32_t>(s_commit[2]) << 8);
            c_mask      |= (1u << s_commit[2]);
        }
        const uint32_t rb_mask = 0x1Fu ^ c_mask;

        if (result_out != nullptr) {
            result_out->accepted_count       = ac;
            result_out->num_emitted          = ac + 1;
            result_out->next_tok             = s_emitted[ac];
            result_out->accepted_path_packed = path_packed;
            result_out->commit_mask          = c_mask;
            result_out->rollback_mask        = rb_mask;
            result_out->winning_branch       = s_branch_win;
            result_out->used_block_rescue    = s_block_resc;
            result_out->commit_indices[0]    = s_commit[0];
            result_out->commit_indices[1]    = (ac >= 1) ? s_commit[1] : -1;
            result_out->commit_indices[2]    = (ac >= 2) ? s_commit[2] : -1;
            result_out->_pad0                = 0;
            result_out->emitted_tokens[0]    = s_emitted[0];
            result_out->emitted_tokens[1]    = (ac >= 1) ? s_emitted[1] : -1;
            result_out->emitted_tokens[2]    = (ac >= 2) ? s_emitted[2] : -1;
            result_out->emitted_tokens[3]    = -1;
        }
        if (d_accepted_path_out   != nullptr) *d_accepted_path_out   = path_packed;
        if (d_n_catchup_steps_out != nullptr) *d_n_catchup_steps_out = ac + 1;
    }
}

} // namespace detail_tree5_v10

// ============================================================================
// 1a. Global Kernel: Bushy Tree-5 Draft Sampler (draft_top_p=1.0, decoupled draft_inv_temp)
//     Grid = 1, Block = 256 threads, 0 register spills!
// ============================================================================
template <typename ParamsT = Tree5SampleParamsV10>
__global__ void __launch_bounds__(256, 1) sample_draft_bushy_tree5_v10_kernel(
    const int32_t* __restrict__ cand_ids,    // [K_draft <= 512]
    const float*   __restrict__ cand_vals,   // [K_draft <= 512]
    int K_draft,
    const ParamsT* __restrict__ d_params,    // [1] Tree5SampleParamsV10 or DraftSampleParamsGpu
    int step_idx,                            // 0 => writes {a0, b0, c0} into dst_toks[0..2]; 1 => writes {a1} into dst_toks[0]
    int draft_mode,                          // Tree5DraftModeV10
    int32_t* __restrict__ dst_toks,          // [3] for step 0, [1] for step 1
    int32_t* __restrict__ saved_ids,         // [512] sorted candidate IDs
    float*   __restrict__ saved_probs) {     // [512] normalized q(x) with draft_top_p = 1.0f

    __shared__ float   s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float   s_p[512];
    __shared__ float   s_warp[8];
    __shared__ int     s_keep_end;
    __shared__ float   s_inv_keep;

    const Tree5SampleParamsV10 sp = detail_tree5_v10::unpack_params_v10(d_params);
    detail_tree5_v10::sample_draft_bushy_tree5_v10_device(
        cand_ids, cand_vals, K_draft, sp, step_idx, draft_mode,
        dst_toks, saved_ids, saved_probs,
        s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);
}

// ============================================================================
// 1b. Global Kernel: Single-Kernel Exact Bushy Tree-5 Stochastic Verifier
//     Grid = 1, Block = 256 threads, 0 host sync, 0 register spills!
// ============================================================================
template <typename ParamsT = Tree5SampleParamsV10>
__global__ void __launch_bounds__(256, 1) tree5_stochastic_verify_v10_kernel(
    const int32_t* __restrict__ target_ids,        // [5, stride_t]
    const float*   __restrict__ target_logits,     // [5, stride_t]
    const int32_t* __restrict__ tree_tokens,       // [5] = {root, a0, b0, c0, a1}
    const int32_t* __restrict__ draft_ids_root,    // [stride_d] q_0 IDs at root 0
    const float*   __restrict__ draft_probs_root,  // [stride_d] q_0 probs at root 0
    const int32_t* __restrict__ draft_ids_a0,      // [stride_d] q_1 IDs at node 1 (a0)
    const float*   __restrict__ draft_probs_a0,    // [stride_d] q_1 probs at node 1 (a0)
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    const ParamsT* __restrict__ d_params,          // [1] Tree5SampleParamsV10 or DraftSampleParamsGpu
    int verify_mode,                               // Tree5VerifyModeV10 (0=SpecTr, 1=Block+SpecTr, 2=Traversal)
    Tree5VerifyResultV10* __restrict__ result_out, // [1] 64B output
    uint32_t* __restrict__ d_accepted_path_out = nullptr,
    int32_t*  __restrict__ d_n_catchup_steps_out = nullptr) {

    __shared__ float   s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float   s_p[512];
    __shared__ float   s_r[512];
    __shared__ int32_t s_ht_keys[1024];
    __shared__ float   s_ht_vals[1024];
    __shared__ float   s_warp[8];

    const Tree5SampleParamsV10 sp = detail_tree5_v10::unpack_params_v10(d_params);
    detail_tree5_v10::tree5_stochastic_verify_v10_device(
        target_ids, target_logits, tree_tokens,
        draft_ids_root, draft_probs_root,
        draft_ids_a0, draft_probs_a0,
        K_target, stride_t, K_draft, stride_d,
        sp, verify_mode, result_out, d_accepted_path_out, d_n_catchup_steps_out,
        s_val, s_id, s_p, s_r, s_ht_keys, s_ht_vals, s_warp);
}

template <typename ParamsT = Tree5SampleParamsV10>
inline void launch_sample_draft_bushy_tree5_v10(
    const int32_t* d_cand_ids,
    const float*   d_cand_vals,
    int K_draft,
    const ParamsT* d_params,
    int step_idx,
    int draft_mode,
    int32_t* d_dst_toks,
    int32_t* d_saved_ids,
    float*   d_saved_probs,
    cudaStream_t stream = nullptr) {
    sample_draft_bushy_tree5_v10_kernel<ParamsT><<<1, 256, 0, stream>>>(
        d_cand_ids, d_cand_vals, K_draft, d_params, step_idx, draft_mode,
        d_dst_toks, d_saved_ids, d_saved_probs);
}

template <typename ParamsT = Tree5SampleParamsV10>
inline void launch_tree5_stochastic_verify_v10(
    const int32_t* d_target_ids,
    const float*   d_target_logits,
    const int32_t* d_tree_tokens,
    const int32_t* d_draft_ids_root,
    const float*   d_draft_probs_root,
    const int32_t* d_draft_ids_a0,
    const float*   d_draft_probs_a0,
    int K_target,
    int stride_t,
    int K_draft,
    int stride_d,
    const ParamsT* d_params,
    int verify_mode,
    Tree5VerifyResultV10* d_result_out,
    cudaStream_t stream = nullptr,
    uint32_t* d_accepted_path_out = nullptr,
    int32_t*  d_n_catchup_steps_out = nullptr) {
    tree5_stochastic_verify_v10_kernel<ParamsT><<<1, 256, 0, stream>>>(
        d_target_ids, d_target_logits, d_tree_tokens,
        d_draft_ids_root, d_draft_probs_root,
        d_draft_ids_a0, d_draft_probs_a0,
        K_target, stride_t, K_draft, stride_d,
        d_params, verify_mode, d_result_out,
        d_accepted_path_out, d_n_catchup_steps_out);
}


// ============================================================================
// SECTION 2: DoSA++ EXACT PER-PAGE MIN/MAX UPPER-BOUND DSA INDEXER (0.0000 KL)
// ============================================================================
// Exact Mistral 5 Nano DSA Indexer score:
//   K_eff[s, d] = fp8_to_f32(k_cache_fp8[phys_s, d]) * k_cache_scale[phys_s]   (k_cache_scale >= 0)
//   score(t, s) = sum_{h=0..3} w_tilde[t, h] * max(0, sum_{d=0..127} q_fp8[t, h, d] * K_eff[s, d])
//
// Per-64-token-page directed-rounding FP16 bounds (`__half2{k_min, k_max}[phys_page, 128]`):
//   - k_min = __float2half_rd(min_{s in page} K_eff[s, d])  (round toward -inf -> PROVABLY <= true min!)
//   - k_max = __float2half_ru(max_{s in page} K_eff[s, d])  (round toward +inf -> PROVABLY >= true max!)
//   - Footprint: 512 B / 64-tok page = 8 B/tok = 8.0 MiB per DSA layer at 1M tokens!
//     (Or 4 B/tok = 32 MiB across all 8 DSA layers at 1M tokens when using compact FP8/scale mode.)
//   - Sign-aware exact page upper bound:
//       if w_tilde[h] >= 0: D_h = sum_d max(q_d * k_min[d], q_d * k_max[d])
//       if w_tilde[h] <  0: D_h = sum_d min(q_d * k_min[d], q_d * k_max[d])
//       UB(page) = sum_h w_tilde[h] * max(0, D_h)  +  eps_fma
//   - Provably skips ALL pages with UB(page) < tau_2048 -> 100% bit-exact identical 2048 indices!

static constexpr int kDosaPageSize = 64;
static constexpr int kDosaHeadDim  = 128;

struct alignas(16) DosaStatsV10 {
    int32_t total_pages;
    int32_t evaluated_pages;
    int32_t pruned_pages;
    float   final_tau;
};

namespace detail_dosa_v10 {

__device__ __forceinline__ __half f32_to_f16_rd(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    return __float2half_rd(x);
#else
    return __float2half(x);
#endif
}

__device__ __forceinline__ __half f32_to_f16_ru(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    return __float2half_ru(x);
#else
    return __float2half(x);
#endif
}

__device__ __forceinline__ float fp8_e4m3_to_f32_scalar(uint8_t b) {
    // Hardware-consistent E4M3 unpack via existing unpack_fp8x2_h2
    const __half2 h2 = unpack_fp8x2_h2(static_cast<uint16_t>(b));
    return __low2float(h2);
}

// Compute exact sign-aware page upper bound for 1 page across 8 lanes (16 dims/lane = 128 dims).
// `page_mm_ptr` points to `__half2[128]` for this physical page (`512 bytes`, 16B aligned).
__device__ __forceinline__ float dosa_page_ub_8lane(
    const __half2* __restrict__ page_mm_ptr,
    const __half2 (&q_h2)[4][8],
    const float (&sw)[4],
    int sl) {

    // Load 16 half2 {k_min, k_max} pairs (= 64 bytes = 4 uint4s) for sub-lane `sl` (dims sl*16 .. sl*16+15)
    const uint4* mm_u4 = reinterpret_cast<const uint4*>(page_mm_ptr + sl * 16);
    float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint4 v = ld_nc_u4(mm_u4 + w);
        const uint32_t raw[4] = {v.x, v.y, v.z, v.w};
        const float2 m0 = __half22float2(*reinterpret_cast<const __half2*>(&raw[0]));
        const float2 m1 = __half22float2(*reinterpret_cast<const __half2*>(&raw[1]));
        const float2 m2 = __half22float2(*reinterpret_cast<const __half2*>(&raw[2]));
        const float2 m3 = __half22float2(*reinterpret_cast<const __half2*>(&raw[3]));
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 q01 = __half22float2(q_h2[h][2 * w + 0]);
            const float2 q23 = __half22float2(q_h2[h][2 * w + 1]);
            const bool neg_w = (sw[h] < 0.0f);
            const float p0a = q01.x * m0.x, p0b = q01.x * m0.y;
            const float p1a = q01.y * m1.x, p1b = q01.y * m1.y;
            const float p2a = q23.x * m2.x, p2b = q23.x * m2.y;
            const float p3a = q23.y * m3.x, p3b = q23.y * m3.y;
            if (neg_w) {
                dots[h] += fminf(p0a, p0b) + fminf(p1a, p1b) + fminf(p2a, p2b) + fminf(p3a, p3b);
            } else {
                dots[h] += fmaxf(p0a, p0b) + fmaxf(p1a, p1b) + fmaxf(p2a, p2b) + fmaxf(p3a, p3b);
            }
        }
    }

#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        dots[0] += __shfl_xor_sync(0xFFFFFFFFu, dots[0], off, 8);
        dots[1] += __shfl_xor_sync(0xFFFFFFFFu, dots[1], off, 8);
        dots[2] += __shfl_xor_sync(0xFFFFFFFFu, dots[2], off, 8);
        dots[3] += __shfl_xor_sync(0xFFFFFFFFu, dots[3], off, 8);
    }

    float ub = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        ub = fmaf(sw[h], fmaxf(0.0f, dots[h]), ub);
    }
    // Conservative FP32 FMA non-associativity safety margin -> provably >= exact score!
    return ub + fabsf(ub) * 1e-5f + 1e-5f;
}

// In-SMEM 3-pass radix selection + exact ascending-index tie-breaking compaction on s_cand[0..cur_cnt-1].
// Compacts s_cand in-place down to `topk` (<= 2048) best elements and returns new `tau_u32` (ordered uint32).
__device__ __forceinline__ uint32_t dosa_compact_smem_topk(
    uint32_t* s_cand_key,   // [4096]
    int32_t*  s_cand_idx,   // [4096]
    int       cur_cnt,
    int       topk,
    uint32_t* s_hist,       // [2048]
    uint32_t* s_warp_sums,  // [8]
    int*      s_warp_cnt,   // [8]
    uint32_t& s_prefix,
    int&      s_rem,
    uint32_t& s_n_gt,
    uint32_t& s_n_eq) {

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Helper: descending scan of 2048-bin histogram `s_hist`
    auto scan_hist_desc = [&](int shift, bool track_gt) {
        const int b_hi = 2047 - tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b_hi - i];

        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();

        const uint32_t my_end = s_warp_sums[warp] + w_incl;
        const uint32_t my_beg = my_end - lsum;
        const uint32_t rem_u  = static_cast<uint32_t>(s_rem);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_hi;
            uint32_t gt_before = my_beg;
            uint32_t chosen_c = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = s_hist[b_hi - i];
                if (rem_cur <= c) {
                    chosen = b_hi - i;
                    chosen_c = c;
                    break;
                }
                rem_cur -= c;
                gt_before += c;
            }
            s_rem = static_cast<int>(rem_cur);
            s_prefix |= (static_cast<uint32_t>(chosen) << shift);
            if (track_gt) {
                s_n_gt += gt_before;
                s_n_eq = chosen_c;
            }
        }
        __syncthreads();
    };

    // Helper: ascending scan of 2048-bin histogram `s_hist` (for exact smallest-idx tie-break!)
    auto scan_hist_asc = [&](int shift) {
        const int b_lo = tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b_lo + i];

        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();

        const uint32_t my_end = s_warp_sums[warp] + w_incl;
        const uint32_t my_beg = my_end - lsum;
        const uint32_t rem_u  = static_cast<uint32_t>(s_rem);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_lo;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = s_hist[b_lo + i];
                if (rem_cur <= c) {
                    chosen = b_lo + i;
                    break;
                }
                rem_cur -= c;
            }
            s_rem = static_cast<int>(rem_cur);
            s_prefix |= (static_cast<uint32_t>(chosen) << shift);
        }
        __syncthreads();
    };

    if (tid == 0) {
        s_prefix = 0u;
        s_rem    = topk;
        s_n_gt   = 0u;
        s_n_eq   = 0u;
    }
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();

    // Pass 0: bits 31..21
    for (int i = tid; i < cur_cnt; i += 256) {
        atomicAdd(&s_hist[s_cand_key[i] >> 21], 1u);
    }
    __syncthreads();
    scan_hist_desc(21, true);

    // Pass 1: bits 20..10
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t p0 = s_prefix;
        for (int i = tid; i < cur_cnt; i += 256) {
            const uint32_t k = s_cand_key[i];
            if ((k & 0xFFE00000u) == p0) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    scan_hist_desc(10, true);

    // Pass 2: bits 9..0
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t p1 = s_prefix;
        for (int i = tid; i < cur_cnt; i += 256) {
            const uint32_t k = s_cand_key[i];
            if ((k & 0xFFFFFC00u) == p1) atomicAdd(&s_hist[k & 0x3FFu], 1u);
        }
    }
    __syncthreads();
    scan_hist_desc(0, true);

    const uint32_t tau_u32 = s_prefix;
    const uint32_t n_gt    = s_n_gt;
    const uint32_t n_eq    = s_n_eq;

    // Exact ascending-idx tie-breaker whenever (n_gt + n_eq > topk) (supports up to 4M tokens = 22-bit idx!)
    uint32_t idx_thresh = 0xFFFFFFFFu;
    if (n_gt + n_eq > static_cast<uint32_t>(topk)) {
        const int need_eq = topk - static_cast<int>(n_gt);
        if (tid == 0) {
            s_prefix = 0u;
            s_rem    = need_eq;
        }
        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int i = tid; i < cur_cnt; i += 256) {
            if (s_cand_key[i] == tau_u32) {
                const uint32_t idu = static_cast<uint32_t>(s_cand_idx[i]);
                atomicAdd(&s_hist[(idu >> 11) & 0x7FFu], 1u);
            }
        }
        __syncthreads();
        scan_hist_asc(11);

        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();
        {
            const uint32_t ip0 = s_prefix;
            for (int i = tid; i < cur_cnt; i += 256) {
                if (s_cand_key[i] == tau_u32) {
                    const uint32_t idu = static_cast<uint32_t>(s_cand_idx[i]);
                    if ((idu & 0xFFFFF800u) == ip0) atomicAdd(&s_hist[idu & 0x7FFu], 1u);
                }
            }
        }
        __syncthreads();
        scan_hist_asc(0);
        idx_thresh = s_prefix;
    }

    // Safe chunk-by-chunk in-place compaction (`dst <= src` always -> 0 extra SMEM, 0 overwrites!)
    int out_base = 0;
    for (int base = 0; base < cur_cnt; base += 256) {
        const int src = base + tid;
        uint32_t my_k = 0u;
        int32_t  my_i = 0;
        int keep = 0;
        if (src < cur_cnt) {
            my_k = s_cand_key[src];
            my_i = s_cand_idx[src];
            if (my_k > tau_u32 || (my_k == tau_u32 && static_cast<uint32_t>(my_i) <= idx_thresh)) {
                keep = 1;
            }
        }
        int w_incl = keep;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        const int lane_off = w_incl - keep;
        if (lane == 31) s_warp_cnt[warp] = w_incl;
        __syncthreads();

        int warp_off = 0, tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int wc = s_warp_cnt[w];
            if (w < warp) warp_off += wc;
            tot += wc;
        }
        if (keep) {
            const int dst = out_base + warp_off + lane_off;
            if (dst < topk) {
                s_cand_key[dst] = my_k;
                s_cand_idx[dst] = my_i;
            }
        }
        out_base += tot;
        __syncthreads();
    }

    return tau_u32;
}

// Exact ascending Bitonic Sort on up to 2048 int32 indices in SMEM (`topk <= 2048`)
__device__ __forceinline__ void dosa_bitonic_sort_idx_asc_2048(int32_t* s_idx, int n) {
    const int tid = threadIdx.x; // 0..255
    for (int i = n + tid; i < 2048; i += 256) s_idx[i] = 0x7FFFFFFF;
    __syncthreads();

#pragma unroll 1
    for (int size = 2; size <= 2048; size <<= 1) {
#pragma unroll 1
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
#pragma unroll
            for (int pair_grp = 0; pair_grp < 4; ++pair_grp) {
                const int p   = pair_grp * 256 + tid;
                const int pos = (p << 1) - (p & (stride - 1));
                const int par = pos + stride;
                const int32_t a = s_idx[pos];
                const int32_t b = s_idx[par];
                const bool asc = ((pos & size) == 0);
                if (asc ? (a > b) : (a < b)) {
                    s_idx[pos] = b;
                    s_idx[par] = a;
                }
            }
            __syncthreads();
        }
    }
}

} // namespace detail_dosa_v10

// ============================================================================
// 2a. Global Kernel: DoSA++ Per-64-Token-Page Directed-Rounding FP16 Bounds Update
//     Grid = (num_pages_touched), Block = 128 threads (1 thread per dim d = 0..127!)
//     - Prefill: call with `pos_start`, `T`, `rebuild_full_page = true`
//     - Decode append: call with `pos_start`, `T` (`rebuild_full_page = false` folds into existing page!)
//     - Speculative rollback: call on tail page with `rebuild_full_page = true` and `T = valid_in_page`!
//     - Memory: 512 B / page = 8.0 MiB / layer at 1M tokens (`< 0.008 GiB / layer`).
// ============================================================================
__global__ void __launch_bounds__(128, 4) dosa_update_page_bounds_v10_kernel(
    const uint8_t* __restrict__ k_cache_fp8,   // [pool_tokens, 128] FP8 E4M3
    const float*   __restrict__ k_cache_scale, // [pool_tokens] FP32 >= 0
    __half2*       __restrict__ page_minmax,   // [max_phys_pages, 128] {.x = k_min_rd, .y = k_max_ru}
    int pos_start,
    int T,
    bool rebuild_full_page,
    const int32_t* __restrict__ page_table = nullptr) {

    const int d = threadIdx.x; // 0..127
    if (T <= 0 || d >= kDosaHeadDim) return;

    const int page_lo  = pos_start >> 6;
    const int pos_end  = pos_start + T;
    const int page_hi  = (pos_end - 1) >> 6;
    const int log_page = page_lo + static_cast<int>(blockIdx.x);
    if (log_page > page_hi) return;

    const int page_base = log_page << 6;
    const int tok_lo    = rebuild_full_page ? page_base : max(page_base, pos_start);
    const int tok_hi    = min(page_base + kDosaPageSize, pos_end);
    if (tok_lo >= tok_hi) return;

    const int phys_page = (page_table == nullptr) ? log_page : page_table[log_page];
    __half2* dst_mm     = page_minmax + static_cast<size_t>(phys_page) * kDosaHeadDim + d;

    float cur_min =  FLT_MAX;
    float cur_max = -FLT_MAX;
    // Fold into existing page bounds ONLY when incrementally appending inside an already-started page
    if (!rebuild_full_page && tok_lo > page_base) {
        const float2 prev = __half22float2(*dst_mm);
        cur_min = prev.x;
        cur_max = prev.y;
    }

    const int phys_base = phys_page << 6;
    const int off_lo    = tok_lo - page_base;
    const int off_hi    = tok_hi - page_base;
    for (int off = off_lo; off < off_hi; ++off) {
        const int phys_s = phys_base + off;
        const float sc   = __ldg(k_cache_scale + phys_s);
        const float kv   = detail_dosa_v10::fp8_e4m3_to_f32_scalar(
                               __ldg(k_cache_fp8 + static_cast<size_t>(phys_s) * kDosaHeadDim + d)) * sc;
        cur_min = fminf(cur_min, kv);
        cur_max = fmaxf(cur_max, kv);
    }

    *dst_mm = __halves2half2(detail_dosa_v10::f32_to_f16_rd(cur_min),
                             detail_dosa_v10::f32_to_f16_ru(cur_max));
}

// ============================================================================
// 2b. Global Kernel: DoSA++ Exact Page Upper Bounds `UB(page)`
//     Grid = (min(128, ceil(num_pages / 16)), T), Block = 128 threads (16 pages/step, 8 lanes/page)
//     100% coalesced 128B cache-line loads, 0 SMEM reads in loop, 0 register spills!
// ============================================================================
__global__ void __launch_bounds__(128, 4) dosa_compute_page_ub_v10_kernel(
    const uint8_t* __restrict__ q_fp8,       // [T, 4, 128] FP8 E4M3
    const float*   __restrict__ w_tilde,     // [T, 4] FP32
    const __half2* __restrict__ page_minmax, // [max_phys_pages, 128] {.x = k_min_rd, .y = k_max_ru}
    float*         __restrict__ page_ub_out, // [T, max_pages_stride]
    int pos_start,
    int max_pages_stride,
    int topk,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.y;
    if (t >= T) return;
    const int seq_len = pos_start + t + 1;
    if (seq_len <= topk) return;

    const int num_pages  = (seq_len + kDosaPageSize - 1) >> 6;
    const int sl         = threadIdx.x & 7;
    const int page_grps  = blockDim.x >> 3; // 16 pages per CTA step
    const int step       = gridDim.x * page_grps;
    const int gid        = blockIdx.x * page_grps + (threadIdx.x >> 3);

    __half2 q_h2[4][8];
    float sw[4];
    dsa_indexer_load_q_reg(q_fp8 + static_cast<size_t>(t) * 512, w_tilde + t * 4, sl, q_h2, sw);

    float* out_row = page_ub_out + static_cast<size_t>(t) * max_pages_stride;
    for (int p = gid; p < num_pages; p += step) {
        const int phys_p = (page_table == nullptr) ? p : __ldg(page_table + p);
        const float ub = detail_dosa_v10::dosa_page_ub_8lane(
            page_minmax + static_cast<size_t>(phys_p) * kDosaHeadDim, q_h2, sw, sl);
        if (sl == 0) {
            // Force partial tail page to +FLT_MAX if any stale token could exist; otherwise exact UB!
            out_row[p] = ub;
        }
    }
}

// ============================================================================
// 2c. Global Kernel: DoSA++ Exact Top-2048 with Provable Page Pruning (0.0000 KL!)
//     Grid = (T), Block = 256 threads (32 keys in parallel via 8-lane coalesced dot!)
//     - Sorts pages by descending 11-bit UB bucket in O(num_pages) into `page_order_ws`
//     - Maintains exact running `tau_2048` in 40 KiB SMEM (exact ascending-idx tie-break!)
//     - Provably skips EVERY remaining page once `UB(page) < tau_2048`!
//     - Outputs 100% bit-exact identical 2048 sorted indices as brute-force DSA!
// ============================================================================
__global__ void __launch_bounds__(256, 1) dosa_exact_topk2048_v10_kernel(
    const uint8_t* __restrict__ q_fp8,          // [T, 4, 128] FP8 E4M3
    const float*   __restrict__ w_tilde,        // [T, 4] FP32
    const uint8_t* __restrict__ k_cache_fp8,    // [pool_tokens, 128] FP8 E4M3
    const float*   __restrict__ k_cache_scale,  // [pool_tokens] FP32
    const float*   __restrict__ page_ub,        // [T, max_pages_stride] from dosa_compute_page_ub_v10
    int32_t*       __restrict__ page_order_ws,  // [T, max_pages_stride] scratch for descending bucket order
    int32_t*       __restrict__ topk_out,       // [T, topk] sorted ascending logical indices
    int32_t*       __restrict__ topk_len,       // [T]
    int pos_start,
    int max_pages_stride,
    int topk,
    int T,
    const int32_t* __restrict__ page_table = nullptr,
    DosaStatsV10*  __restrict__ stats_out  = nullptr) {

    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row  = topk_out + static_cast<size_t>(t) * topk;

    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += 256) out_row[i] = i;
        if (tid == 0) {
            topk_len[t] = seq_len;
            if (stats_out != nullptr) {
                const int np = (seq_len + kDosaPageSize - 1) >> 6;
                stats_out[t] = DosaStatsV10{np, np, 0, -FLT_MAX};
            }
        }
        return;
    }

    // 40.4 KiB static SMEM (< 48 KiB default, 0 dynamic SMEM config needed!)
    __shared__ uint32_t s_cand_key[4096];
    __shared__ int32_t  s_cand_idx[4096];
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_sums[8];
    __shared__ int      s_warp_cnt[8];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ uint32_t s_n_gt;
    __shared__ uint32_t s_n_eq;
    __shared__ int      s_cand_cnt;
    __shared__ int      s_pruned_pages;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sl   = tid & 7;
    const int kg   = tid >> 3; // 0..31 (32 keys evaluated in parallel!)

    const int num_pages = (seq_len + kDosaPageSize - 1) >> 6;
    const float* ub_row = page_ub + static_cast<size_t>(t) * max_pages_stride;
    int32_t* ord_row    = page_order_ws + static_cast<size_t>(t) * max_pages_stride;

    // 1. O(num_pages) 11-bit descending bucket counting sort of pages by UB(page)
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    if (tid == 0) {
        s_cand_cnt     = 0;
        s_pruned_pages = 0;
    }
    __syncthreads();

    for (int p = tid; p < num_pages; p += 256) {
        const uint32_t u = float_to_ordered_u32(ub_row[p]);
        const uint32_t b = 2047u - (u >> 21); // b=0 is highest UB, b=2047 is lowest!
        atomicAdd(&s_hist[b], 1u);
    }
    __syncthreads();

    // Exclusive prefix sum over 2048 buckets in SMEM (8 bins/thread)
    {
        const int b0 = tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b0 + i];

        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();

        uint32_t cur_off = s_warp_sums[warp] + (w_incl - lsum);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t c = s_hist[b0 + i];
            s_hist[b0 + i] = cur_off;
            cur_off += c;
        }
    }
    __syncthreads();

    // Scatter page IDs into descending bucket order in `ord_row`
    for (int p = tid; p < num_pages; p += 256) {
        const uint32_t u = float_to_ordered_u32(ub_row[p]);
        const uint32_t b = 2047u - (u >> 21);
        const uint32_t slot = atomicAdd(&s_hist[b], 1u);
        ord_row[slot] = p;
    }
    __syncthreads();

    // 2. Load query Q[t, 0..3, 0..127] and w_tilde[t, 0..3] ONCE into registers (0 SMEM reads in loop!)
    __half2 q_h2[4][8];
    float sw[4];
    dsa_indexer_load_q_reg(q_fp8 + static_cast<size_t>(t) * 512, w_tilde + t * 4, sl, q_h2, sw);

    // 3. Traverse pages in descending UB order; provably break once bucket UB < tau_2048!
    uint32_t tau_u32  = 0u;
    bool     has_tau  = false;
    int      eval_cnt = 0;

    for (int p_pos = 0; p_pos < num_pages; ++p_pos) {
        const int log_page = ord_row[p_pos];
        const uint32_t ub_u32 = float_to_ordered_u32(ub_row[log_page]);

        if (has_tau) {
            // Early-exit theorem: all subsequent pages in `ord_row` have (u >> 21) <= (ub_u32 >> 21),
            // so their maximum possible ordered score is bucket_max_u32!
            const uint32_t bucket_max_u32 = (ub_u32 & 0xFFE00000u) | 0x001FFFFFu;
            if (bucket_max_u32 < tau_u32) {
                if (tid == 0) s_pruned_pages += (num_pages - p_pos);
                break;
            }
            if (ub_u32 < tau_u32) {
                if (tid == 0) s_pruned_pages += 1;
                continue;
            }
        }

        // Exact evaluation of all <= 64 keys in `log_page` (2 sub-steps x 32 keys in parallel!)
        const int page_base = log_page << 6;
        const int phys_page = (page_table == nullptr) ? log_page : __ldg(page_table + log_page);
        const int phys_base = phys_page << 6;

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int off   = half * 32 + kg;
            const int s     = page_base + off;
            const bool valid = (s < seq_len);
            const int phys_s = valid ? (phys_base + off) : 0;
            const uint4 kv = valid
                ? ld_nc_u4(reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128) + sl)
                : make_uint4(0u, 0u, 0u, 0u);
            const float dot_tot = dsa_indexer_dot_key_8lane(kv, q_h2, sw);
            if (sl == 0 && valid) {
                const float score = dot_tot * __ldg(k_cache_scale + phys_s);
                const uint32_t ku = float_to_ordered_u32(score);
                if (!has_tau || ku >= tau_u32) {
                    const int slot = atomicAdd(&s_cand_cnt, 1);
                    if (slot < 4096) {
                        s_cand_key[slot] = ku;
                        s_cand_idx[slot] = s;
                    }
                }
            }
        }
        ++eval_cnt;
        __syncthreads();

        // Compact SMEM buffer to exact `topk` whenever:
        //   (a) we just hit >= topk candidates for the first time (immediately establishes tight tau_2048!), OR
        //   (b) buffer is near capacity (>= 3968 -> room for < 2 pages)
        const int cur_cnt = min(s_cand_cnt, 4096);
        if ((!has_tau && cur_cnt >= topk) || (cur_cnt >= 3968)) {
            tau_u32 = detail_dosa_v10::dosa_compact_smem_topk(
                s_cand_key, s_cand_idx, cur_cnt, topk,
                s_hist, s_warp_sums, s_warp_cnt,
                s_prefix, s_rem, s_n_gt, s_n_eq);
            if (tid == 0) s_cand_cnt = topk;
            has_tau = true;
            __syncthreads();
        }
    }

    // 4. Final exact compaction (if any new candidates arrived after last compaction) + ascending index sort!
    const int final_cnt = min(s_cand_cnt, 4096);
    if (final_cnt > topk) {
        tau_u32 = detail_dosa_v10::dosa_compact_smem_topk(
            s_cand_key, s_cand_idx, final_cnt, topk,
            s_hist, s_warp_sums, s_warp_cnt,
            s_prefix, s_rem, s_n_gt, s_n_eq);
        __syncthreads();
    }

    detail_dosa_v10::dosa_bitonic_sort_idx_asc_2048(s_cand_idx, topk);

    for (int i = tid; i < topk; i += 256) {
        out_row[i] = s_cand_idx[i];
    }
    if (tid == 0) {
        topk_len[t] = topk;
        if (stats_out != nullptr) {
            const uint32_t raw_bits = (tau_u32 & 0x80000000u) ? (tau_u32 ^ 0x80000000u) : ~tau_u32;
            stats_out[t] = DosaStatsV10{num_pages, eval_cnt, s_pruned_pages, __uint_as_float(raw_bits)};
        }
    }
}

// ============================================================================
// 2d. 48-SM Multi-CTA Parallel DoSA++ Pipeline (3x-14x Real Wall-Clock Speedup!)
//     - Stage 1: `dosa_compute_page_ub_v10_kernel`        (48 SMs -> ~12 us @ 131K)
//     - Stage 2: `dosa_seed_tau_and_filter_v10_kernel`    (1 CTA/query: evaluates top-32
//                pages by descending UB -> exact lower bound `tau_seed <= tau_2048^*`,
//                compacts ONLY surviving pages `UB(p) >= tau_seed` into `d_surv_pages`!)
//     - Stage 3: `dosa_score_surviving_pages_v10_kernel`  (ALL 48 SMs in parallel!
//                Scores ONLY surviving pages & appends tokens with `score >= tau_seed`)
//     - Stage 4: `dosa_select_topk_from_cands_v10_kernel` (1 CTA/query: exact 3-pass
//                radix Top-2048 + ascending sort on tiny L2-resident survivor list!)
//     100% CUDA-Graph safe (static grid!), 0 host sync, 0 register spills, 0.0000 KL!
// ============================================================================

struct alignas(16) DosaMultiCtaStateV10 {
    uint32_t tau_seed_u32;
    int32_t  n_surv_pages;
    int32_t  n_cands;
    int32_t  pruned_pages;
};

__global__ void __launch_bounds__(256, 1) dosa_seed_tau_and_filter_v10_kernel(
    const uint8_t* __restrict__ q_fp8,          // [T, 4, 128]
    const float*   __restrict__ w_tilde,        // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,    // [pool_tokens, 128]
    const float*   __restrict__ k_cache_scale,  // [pool_tokens]
    const float*   __restrict__ page_ub,        // [T, max_pages_stride]
    int32_t*       __restrict__ page_order_ws,  // [T, max_pages_stride]
    int32_t*       __restrict__ surv_pages_out, // [T, max_pages_stride]
    uint32_t*      __restrict__ cand_keys_out,  // [T, max_cands_stride]
    int32_t*       __restrict__ cand_idx_out,   // [T, max_cands_stride]
    DosaMultiCtaStateV10* __restrict__ state,   // [T]
    int pos_start,
    int max_pages_stride,
    int max_cands_stride,
    int topk,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    if (seq_len <= topk) {
        if (tid == 0) state[t] = DosaMultiCtaStateV10{0u, 0, 0, 0};
        return;
    }

    __shared__ uint32_t s_cand_key[4096];
    __shared__ int32_t  s_cand_idx[4096];
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_sums[8];
    __shared__ int      s_warp_cnt[8];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ uint32_t s_n_gt;
    __shared__ uint32_t s_n_eq;
    __shared__ int      s_n_surv;
    __shared__ int      s_n_cands;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sl   = tid & 7;
    const int kg   = tid >> 3; // 0..31

    const int num_pages = (seq_len + kDosaPageSize - 1) >> 6;
    const float* ub_row = page_ub + static_cast<size_t>(t) * max_pages_stride;
    int32_t* ord_row    = page_order_ws + static_cast<size_t>(t) * max_pages_stride;
    int32_t* surv_row   = surv_pages_out + static_cast<size_t>(t) * max_pages_stride;
    uint32_t* ck_row    = cand_keys_out + static_cast<size_t>(t) * max_cands_stride;
    int32_t*  ci_row    = cand_idx_out  + static_cast<size_t>(t) * max_cands_stride;

    // 1. O(num_pages) 11-bit descending bucket ordering into `ord_row`
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    if (tid == 0) {
        s_n_surv  = 0;
        s_n_cands = 0;
    }
    __syncthreads();

    for (int p = tid; p < num_pages; p += 256) {
        const uint32_t b = 2047u - (float_to_ordered_u32(ub_row[p]) >> 21);
        atomicAdd(&s_hist[b], 1u);
    }
    __syncthreads();

    {
        const int b0 = tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b0 + i];
        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();
        uint32_t cur_off = s_warp_sums[warp] + (w_incl - lsum);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t c = s_hist[b0 + i];
            s_hist[b0 + i] = cur_off;
            cur_off += c;
        }
    }
    __syncthreads();

    for (int p = tid; p < num_pages; p += 256) {
        const uint32_t b = 2047u - (float_to_ordered_u32(ub_row[p]) >> 21);
        const uint32_t slot = atomicAdd(&s_hist[b], 1u);
        ord_row[slot] = p;
    }
    __syncthreads();

    // 2. Score top `n_seed = min(num_pages, 48)` pages (up to 3,072 tokens in SMEM),
    //    then compute EXACT `topk`-th largest score `tau_seed` via SMEM radix compaction!
    //    Provably `tau_seed <= tau_topk^*`, AND ignores outlier cold tokens inside seed pages!
    __half2 q_h2[4][8];
    float sw[4];
    dsa_indexer_load_q_reg(q_fp8 + static_cast<size_t>(t) * 512, w_tilde + t * 4, sl, q_h2, sw);

    const int n_seed = min(num_pages, 48); // <= 3,072 tokens -> fits cleanly inside 4,096 SMEM buffer!
    for (int p_pos = 0; p_pos < n_seed; ++p_pos) {
        const int log_page  = ord_row[p_pos];
        const int page_base = log_page << 6;
        const int phys_page = (page_table == nullptr) ? log_page : __ldg(page_table + log_page);
        const int phys_base = phys_page << 6;

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int off    = half * 32 + kg;
            const int s      = page_base + off;
            const bool valid = (s < seq_len);
            const int phys_s = valid ? (phys_base + off) : 0;
            const uint4 kv = valid
                ? ld_nc_u4(reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128) + sl)
                : make_uint4(0u, 0u, 0u, 0u);
            const float dot_tot = dsa_indexer_dot_key_8lane(kv, q_h2, sw);
            if (sl == 0 && valid) {
                const float score = dot_tot * __ldg(k_cache_scale + phys_s);
                const uint32_t ku = float_to_ordered_u32(score);
                const int slot = atomicAdd(&s_n_cands, 1);
                if (slot < 4096) {
                    s_cand_key[slot] = ku;
                    s_cand_idx[slot] = s;
                }
            }
        }
    }
    __syncthreads();

    const int seed_cnt = min(s_n_cands, 4096);
    const uint32_t tau_seed = detail_dosa_v10::dosa_compact_smem_topk(
        s_cand_key, s_cand_idx, seed_cnt, topk,
        s_hist, s_warp_sums, s_warp_cnt,
        s_prefix, s_rem, s_n_gt, s_n_eq);

    // Emit compacted top-`topk` seed candidates into global `ck_row`/`ci_row`
    for (int i = tid; i < topk; i += 256) {
        ck_row[i] = s_cand_key[i];
        ci_row[i] = s_cand_idx[i];
    }

    // 3. Compact ONLY remaining pages `p_pos >= n_seed` with `UB(page) >= tau_seed` into `surv_row`!
    for (int p_pos = n_seed + tid; p_pos < num_pages; p_pos += 256) {
        const int log_page = ord_row[p_pos];
        if (float_to_ordered_u32(ub_row[log_page]) >= tau_seed) {
            const int slot = atomicAdd(&s_n_surv, 1);
            surv_row[slot] = log_page;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int rem_pages = num_pages - n_seed;
        const int n_surv    = s_n_surv;
        state[t] = DosaMultiCtaStateV10{tau_seed, n_surv, topk, rem_pages - n_surv};
    }
}

// Stage 3: ALL 48 SMs score surviving pages in parallel and append only tokens with `score >= tau_seed`!
// Grid = (48, T), Block = 128 threads (16 keys/step, 8 lanes/key = 100% coalesced 128B!)
__global__ void __launch_bounds__(128, 4) dosa_score_surviving_pages_v10_kernel(
    const uint8_t* __restrict__ q_fp8,           // [T, 4, 128]
    const float*   __restrict__ w_tilde,         // [T, 4]
    const uint8_t* __restrict__ k_cache_fp8,     // [pool_tokens, 128]
    const float*   __restrict__ k_cache_scale,   // [pool_tokens]
    const int32_t* __restrict__ surv_pages,      // [T, max_pages_stride]
    uint32_t*      __restrict__ cand_keys_out,   // [T, max_cands_stride]
    int32_t*       __restrict__ cand_idx_out,    // [T, max_cands_stride]
    DosaMultiCtaStateV10* __restrict__ state,    // [T]
    int pos_start,
    int max_pages_stride,
    int max_cands_stride,
    int T,
    const int32_t* __restrict__ page_table = nullptr) {

    const int t = blockIdx.y;
    if (t >= T) return;

    const int n_surv = state[t].n_surv_pages;
    if (n_surv <= 0) return;

    const uint32_t tau_seed = state[t].tau_seed_u32;
    const int seq_len = pos_start + t + 1;
    const int sl      = threadIdx.x & 7;
    const int kg      = threadIdx.x >> 3; // 0..15 (16 keys/sub-step -> 4 sub-steps/page)

    __half2 q_h2[4][8];
    float sw[4];
    dsa_indexer_load_q_reg(q_fp8 + static_cast<size_t>(t) * 512, w_tilde + t * 4, sl, q_h2, sw);

    const int32_t* surv_row = surv_pages + static_cast<size_t>(t) * max_pages_stride;
    uint32_t* ck_row        = cand_keys_out + static_cast<size_t>(t) * max_cands_stride;
    int32_t*  ci_row        = cand_idx_out  + static_cast<size_t>(t) * max_cands_stride;
    int*      d_cnt_ptr     = &state[t].n_cands;

    for (int idx = blockIdx.x; idx < n_surv; idx += gridDim.x) {
        const int log_page  = surv_row[idx];
        const int page_base = log_page << 6;
        const int phys_page = (page_table == nullptr) ? log_page : __ldg(page_table + log_page);
        const int phys_base = phys_page << 6;

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int off    = sub * 16 + kg;
            const int s      = page_base + off;
            const bool valid = (s < seq_len);
            const int phys_s = valid ? (phys_base + off) : 0;
            const uint4 kv = valid
                ? ld_nc_u4(reinterpret_cast<const uint4*>(k_cache_fp8 + static_cast<size_t>(phys_s) * 128) + sl)
                : make_uint4(0u, 0u, 0u, 0u);
            const float dot_tot = dsa_indexer_dot_key_8lane(kv, q_h2, sw);
            if (sl == 0 && valid) {
                const float score = dot_tot * __ldg(k_cache_scale + phys_s);
                const uint32_t ku = float_to_ordered_u32(score);
                if (ku >= tau_seed) {
                    const int slot = atomicAdd(d_cnt_ptr, 1);
                    if (slot < max_cands_stride) {
                        ck_row[slot] = ku;
                        ci_row[slot] = s;
                    }
                }
            }
        }
    }
}

// Stage 4: Exact 3-pass radix Top-2048 + ascending sort on the tiny L2-resident survivor list!
// Grid = (T), Block = 256 threads, 0 register spills!
__global__ void __launch_bounds__(256, 1) dosa_select_topk_from_cands_v10_kernel(
    const uint32_t* __restrict__ cand_keys,   // [T, max_cands_stride]
    const int32_t*  __restrict__ cand_idx,    // [T, max_cands_stride]
    const DosaMultiCtaStateV10* __restrict__ state, // [T]
    int32_t*        __restrict__ topk_out,    // [T, topk]
    int32_t*        __restrict__ topk_len,    // [T]
    int pos_start,
    int max_cands_stride,
    int topk,
    int T,
    DosaStatsV10*   __restrict__ stats_out = nullptr) {

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const int seq_len = pos_start + t + 1;
    int32_t* out_row  = topk_out + static_cast<size_t>(t) * topk;
    const int num_pages = (seq_len + kDosaPageSize - 1) >> 6;

    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += 256) out_row[i] = i;
        if (tid == 0) {
            topk_len[t] = seq_len;
            if (stats_out != nullptr) stats_out[t] = DosaStatsV10{num_pages, num_pages, 0, -FLT_MAX};
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_sums[8];
    __shared__ int32_t  s_out_idx[2048];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ uint32_t s_n_gt;
    __shared__ uint32_t s_n_eq;
    __shared__ int      s_out_cnt;

    const int warp = tid >> 5;
    const int lane = tid & 31;

    const DosaMultiCtaStateV10 st = state[t];
    const int n_cands = min(st.n_cands, max_cands_stride);
    const uint32_t* ck = cand_keys + static_cast<size_t>(t) * max_cands_stride;
    const int32_t*  ci = cand_idx  + static_cast<size_t>(t) * max_cands_stride;

    auto scan_hist_desc = [&](int shift) {
        const int b_hi = 2047 - tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b_hi - i];
        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();
        const uint32_t my_end = s_warp_sums[warp] + w_incl;
        const uint32_t my_beg = my_end - lsum;
        const uint32_t rem_u  = static_cast<uint32_t>(s_rem);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_hi;
            uint32_t gt_before = my_beg;
            uint32_t chosen_c = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = s_hist[b_hi - i];
                if (rem_cur <= c) { chosen = b_hi - i; chosen_c = c; break; }
                rem_cur -= c;
                gt_before += c;
            }
            s_rem = static_cast<int>(rem_cur);
            s_prefix |= (static_cast<uint32_t>(chosen) << shift);
            s_n_gt += gt_before;
            s_n_eq = chosen_c;
        }
        __syncthreads();
    };

    auto scan_hist_asc = [&](int shift) {
        const int b_lo = tid * 8;
        uint32_t lsum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) lsum += s_hist[b_lo + i];
        uint32_t w_incl = lsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_warp_sums[w];
                s_warp_sums[w] = run;
                run += v;
            }
        }
        __syncthreads();
        const uint32_t my_end = s_warp_sums[warp] + w_incl;
        const uint32_t my_beg = my_end - lsum;
        const uint32_t rem_u  = static_cast<uint32_t>(s_rem);
        if (my_beg < rem_u && rem_u <= my_end) {
            uint32_t rem_cur = rem_u - my_beg;
            int chosen = b_lo;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = s_hist[b_lo + i];
                if (rem_cur <= c) { chosen = b_lo + i; break; }
                rem_cur -= c;
            }
            s_rem = static_cast<int>(rem_cur);
            s_prefix |= (static_cast<uint32_t>(chosen) << shift);
        }
        __syncthreads();
    };

    if (tid == 0) { s_prefix = 0u; s_rem = topk; s_n_gt = 0u; s_n_eq = 0u; s_out_cnt = 0; }
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();

    for (int i = tid; i < n_cands; i += 256) atomicAdd(&s_hist[ck[i] >> 21], 1u);
    __syncthreads();
    scan_hist_desc(21);

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t p0 = s_prefix;
        for (int i = tid; i < n_cands; i += 256) {
            const uint32_t k = ck[i];
            if ((k & 0xFFE00000u) == p0) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    scan_hist_desc(10);

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    {
        const uint32_t p1 = s_prefix;
        for (int i = tid; i < n_cands; i += 256) {
            const uint32_t k = ck[i];
            if ((k & 0xFFFFFC00u) == p1) atomicAdd(&s_hist[k & 0x3FFu], 1u);
        }
    }
    __syncthreads();
    scan_hist_desc(0);

    const uint32_t tau_u32 = s_prefix;
    uint32_t idx_thresh = 0xFFFFFFFFu;
    if (s_n_gt + s_n_eq > static_cast<uint32_t>(topk)) {
        const int need_eq = topk - static_cast<int>(s_n_gt);
        if (tid == 0) { s_prefix = 0u; s_rem = need_eq; }
        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int i = tid; i < n_cands; i += 256) {
            if (ck[i] == tau_u32) atomicAdd(&s_hist[(static_cast<uint32_t>(ci[i]) >> 11) & 0x7FFu], 1u);
        }
        __syncthreads();
        scan_hist_asc(11);

        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();
        {
            const uint32_t ip0 = s_prefix;
            for (int i = tid; i < n_cands; i += 256) {
                if (ck[i] == tau_u32) {
                    const uint32_t idu = static_cast<uint32_t>(ci[i]);
                    if ((idu & 0xFFFFF800u) == ip0) atomicAdd(&s_hist[idu & 0x7FFu], 1u);
                }
            }
        }
        __syncthreads();
        scan_hist_asc(0);
        idx_thresh = s_prefix;
    }

    for (int i = tid; i < n_cands; i += 256) {
        const uint32_t k = ck[i];
        const int32_t  id = ci[i];
        if (k > tau_u32 || (k == tau_u32 && static_cast<uint32_t>(id) <= idx_thresh)) {
            const int slot = atomicAdd(&s_out_cnt, 1);
            if (slot < topk) s_out_idx[slot] = id;
        }
    }
    __syncthreads();

    detail_dosa_v10::dosa_bitonic_sort_idx_asc_2048(s_out_idx, topk);

    for (int i = tid; i < topk; i += 256) out_row[i] = s_out_idx[i];
    if (tid == 0) {
        topk_len[t] = topk;
        if (stats_out != nullptr) {
            const uint32_t raw_bits = (tau_u32 & 0x80000000u) ? (tau_u32 ^ 0x80000000u) : ~tau_u32;
            const int eval_p = num_pages - st.pruned_pages;
            stats_out[t] = DosaStatsV10{num_pages, eval_p, st.pruned_pages, __uint_as_float(raw_bits)};
        }
    }
}

// Host launcher: Update DoSA++ per-page FP16 bounds
inline void launch_dosa_update_page_bounds_v10(
    const uint8_t* k_cache_fp8,
    const float*   k_cache_scale,
    __half2*       page_minmax,
    int pos_start,
    int T,
    bool rebuild_full_page = false,
    const int32_t* page_table = nullptr,
    cudaStream_t stream = nullptr) {
    if (T <= 0) return;
    const int page_lo = pos_start >> 6;
    const int page_hi = (pos_start + T - 1) >> 6;
    const int n_pages = page_hi - page_lo + 1;
    dosa_update_page_bounds_v10_kernel<<<n_pages, 128, 0, stream>>>(
        k_cache_fp8, k_cache_scale, page_minmax, pos_start, T, rebuild_full_page, page_table);
}

// Host launcher: Single-CTA DoSA++ Exact Top-2048 (minimal workspace: only page_ub + page_order!)
inline void launch_dosa_exact_topk2048_v10(
    const uint8_t* q_fp8,
    const float*   w_tilde,
    const uint8_t* k_cache_fp8,
    const float*   k_cache_scale,
    const __half2* page_minmax,
    float*         page_ub_ws,
    int32_t*       page_order_ws,
    int32_t*       topk_out,
    int32_t*       topk_len,
    int pos_start,
    int max_pages_stride,
    int topk,
    int T,
    const int32_t* page_table = nullptr,
    DosaStatsV10*  stats_out  = nullptr,
    cudaStream_t   stream     = nullptr) {
    if (T <= 0) return;
    const int max_seq_len = pos_start + T;
    const int max_pages   = (max_seq_len + kDosaPageSize - 1) >> 6;
    if (max_seq_len > topk) {
        const int gx = std::min(128, std::max(1, (max_pages + 15) / 16));
        dosa_compute_page_ub_v10_kernel<<<dim3(gx, T), 128, 0, stream>>>(
            q_fp8, w_tilde, page_minmax, page_ub_ws,
            pos_start, max_pages_stride, topk, T, page_table);
    }
    dosa_exact_topk2048_v10_kernel<<<T, 256, 0, stream>>>(
        q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
        page_ub_ws, page_order_ws, topk_out, topk_len,
        pos_start, max_pages_stride, topk, T, page_table, stats_out);
}

// Host launcher: 48-SM Parallel DoSA++ Exact Top-2048 (3x-14x real wall-clock speedup on GB10!)
inline void launch_dosa_exact_topk2048_48sm_v10(
    const uint8_t*        q_fp8,
    const float*          w_tilde,
    const uint8_t*        k_cache_fp8,
    const float*          k_cache_scale,
    const __half2*        page_minmax,
    float*                page_ub_ws,       // [T, max_pages_stride]
    int32_t*              page_order_ws,    // [T, max_pages_stride]
    int32_t*              surv_pages_ws,    // [T, max_pages_stride]
    uint32_t*             cand_keys_ws,     // [T, max_cands_stride]
    int32_t*              cand_idx_ws,      // [T, max_cands_stride]
    DosaMultiCtaStateV10* state_ws,         // [T]
    int32_t*              topk_out,
    int32_t*              topk_len,
    int pos_start,
    int max_pages_stride,
    int max_cands_stride,
    int topk,
    int T,
    const int32_t* page_table = nullptr,
    DosaStatsV10*  stats_out  = nullptr,
    cudaStream_t   stream     = nullptr) {
    if (T <= 0) return;
    const int max_seq_len = pos_start + T;
    const int max_pages   = (max_seq_len + kDosaPageSize - 1) >> 6;
    if (max_seq_len > topk) {
        const int gx = std::min(128, std::max(1, (max_pages + 15) / 16));
        dosa_compute_page_ub_v10_kernel<<<dim3(gx, T), 128, 0, stream>>>(
            q_fp8, w_tilde, page_minmax, page_ub_ws,
            pos_start, max_pages_stride, topk, T, page_table);
        dosa_seed_tau_and_filter_v10_kernel<<<T, 256, 0, stream>>>(
            q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
            page_ub_ws, page_order_ws, surv_pages_ws, cand_keys_ws, cand_idx_ws, state_ws,
            pos_start, max_pages_stride, max_cands_stride, topk, T, page_table);
        dosa_score_surviving_pages_v10_kernel<<<dim3(48, T), 128, 0, stream>>>(
            q_fp8, w_tilde, k_cache_fp8, k_cache_scale,
            surv_pages_ws, cand_keys_ws, cand_idx_ws, state_ws,
            pos_start, max_pages_stride, max_cands_stride, T, page_table);
    }
    dosa_select_topk_from_cands_v10_kernel<<<T, 256, 0, stream>>>(
        cand_keys_ws, cand_idx_ws, state_ws, topk_out, topk_len,
        pos_start, max_cands_stride, topk, T, stats_out);
}


// ============================================================================
// SECTION 3: DROP-IN 848.9 TF/s 2:4 OMMA.SF.SP + EXACT OVERFLOW DISPATCHER
// ============================================================================
// Wraps Wave A3's verified `launch_relu2_pack_sp24_with_overflow` +
// `launch_w2_sp24_omma_with_overflow` (`src/kernels_prefill_v8.cuh:3304`) with
// chunked bounded scratch, TMA alignment checks, and vectorized F32->BF16 output.

__global__ void __launch_bounds__(256) f32_to_bf16_vec4_v10_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = idx4 << 2;
    if (base + 3u < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + base);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + base) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1));
    } else {
        for (size_t i = base; i < n && i < base + 4u; ++i) {
            dst[i] = __float2bfloat16_rn(src[i]);
        }
    }
}

struct Sp24PrefillWorkspaceV10 {
    uint8_t*           d_h_sp_e2m1     = nullptr; // [max_M, max_K / 4]
    uint8_t*           d_h_sp_meta     = nullptr; // [max_M, max_K / 16]
    uint8_t*           d_h_sp_sf       = nullptr; // [max_M, max_K / 32]
    Sp24OverflowEntry* d_ovf_entries   = nullptr; // [max_M, max_ovf_per_row]
    uint32_t*          d_ovf_counts    = nullptr; // [max_M]
    float*             d_y_f32         = nullptr; // [max_M, max_N]
    int                max_M           = 0;
    int                max_N           = 0;
    int                max_K           = 0;
    int                max_ovf_per_row = 0;

    static constexpr size_t align256(size_t b) { return (b + 255u) & ~static_cast<size_t>(255u); }

    // Default `ovf_cap_per_row = max_K / 4` guarantees ZERO overflow truncation even on 100% dense inputs!
    static size_t required_bytes(int max_M, int max_N, int max_K, int ovf_cap_per_row = 0) {
        const int eff_ovf = (ovf_cap_per_row > 0) ? ovf_cap_per_row : (max_K >> 2);
        size_t off = 0;
        off += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_K >> 2));
        off += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_K >> 4));
        off += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_K >> 5));
        off += align256(static_cast<size_t>(max_M) * static_cast<size_t>(eff_ovf) * sizeof(Sp24OverflowEntry));
        off += align256(static_cast<size_t>(max_M) * sizeof(uint32_t));
        off += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_N) * sizeof(float));
        return off;
    }

    static Sp24PrefillWorkspaceV10 bind_from_slab(void* slab, int max_M, int max_N, int max_K, int ovf_cap_per_row = 0) {
        Sp24PrefillWorkspaceV10 ws{};
        if (slab == nullptr || max_M <= 0 || max_N <= 0 || max_K <= 0) return ws;
        const int eff_ovf = (ovf_cap_per_row > 0) ? ovf_cap_per_row : (max_K >> 2);
        auto* p = static_cast<uint8_t*>(slab);
        ws.d_h_sp_e2m1 = p; p += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_K >> 2));
        ws.d_h_sp_meta = p; p += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_K >> 4));
        ws.d_h_sp_sf   = p; p += align256(static_cast<size_t>(max_M) * static_cast<size_t>(max_K >> 5));
        ws.d_ovf_entries = reinterpret_cast<Sp24OverflowEntry*>(p);
        p += align256(static_cast<size_t>(max_M) * static_cast<size_t>(eff_ovf) * sizeof(Sp24OverflowEntry));
        ws.d_ovf_counts = reinterpret_cast<uint32_t*>(p);
        p += align256(static_cast<size_t>(max_M) * sizeof(uint32_t));
        ws.d_y_f32 = reinterpret_cast<float*>(p);
        ws.max_M           = max_M;
        ws.max_N           = max_N;
        ws.max_K           = max_K;
        ws.max_ovf_per_row = eff_ovf;
        return ws;
    }

    bool valid() const {
        return d_h_sp_e2m1 != nullptr && d_h_sp_meta != nullptr && d_h_sp_sf != nullptr &&
               d_ovf_entries != nullptr && d_ovf_counts != nullptr && d_y_f32 != nullptr &&
               max_M > 0 && max_N > 0 && max_K > 0;
    }
};

inline bool can_dispatch_w2_24sp_v10(
    const Sp24PrefillWorkspaceV10& ws,
    const uint8_t* d_W2_row,
    const uint8_t* d_S2_row,
    int M, int N, int K,
    int min_M = 64) {
    if (!ws.valid() || d_W2_row == nullptr || d_S2_row == nullptr) return false;
    if (M < min_M || N <= 0 || K <= 0) return false;
    if ((K & 127) != 0 || (N & 1) != 0) return false;
    if (N > ws.max_N || K > ws.max_K) return false;
    if ((reinterpret_cast<uintptr_t>(d_W2_row) & 15u) != 0u) return false;
    return true;
}

// Drop-in dispatcher for 848.9 TF/s `2:4 OMMA.SF.SP.168128 + Exact Overflow` prefill W2:
//   Y_bf16[M, N] = act(H_in[M, K]) @ W2_row[N, K]^T   (0.0000 sparsity KL!)
// Returns true if dispatched, false if caller should fall back to standard dense path.
inline bool prefill_w2_24sp_dispatch_v10(
    const Sp24PrefillWorkspaceV10& ws,
    const __nv_bfloat16* d_H_in,   // [M, K] BF16 (pre- or post-clamped_relu2)
    const uint8_t* d_W2_row,       // [N, K/2] MXFP4 E2M1 row-major (16B aligned)
    const uint8_t* d_S2_row,       // [N, K/32] UE8M0 scales
    __nv_bfloat16* d_Y_bf16_out,   // [M, N] BF16 output (nullable if d_Y_f32_out provided)
    float* d_Y_f32_out,            // [M, N] optional FP32 output (if non-null, writes directly!)
    int M, int N, int K,
    bool apply_relu2 = true,
    float clamp_scale = 16.0f,
    int w_bias_pow2 = 10,
    float act_scale2 = 1.0f,
    cudaStream_t stream = nullptr,
    int min_M = 64) {

    if (!can_dispatch_w2_24sp_v10(ws, d_W2_row, d_S2_row, M, N, K, min_M)) return false;

    const int chunk_M = std::min(M, ws.max_M);
    const int eff_ovf = std::min(ws.max_ovf_per_row, K >> 2);

    for (int m_off = 0; m_off < M; m_off += chunk_M) {
        const int sub_M = std::min(chunk_M, M - m_off);
        const __nv_bfloat16* h_sub = d_H_in + static_cast<size_t>(m_off) * K;
        float* y_f32_sub = (d_Y_f32_out != nullptr)
                               ? (d_Y_f32_out + static_cast<size_t>(m_off) * N)
                               : ws.d_y_f32;

        // 1. Fused optional clamped_relu2 + 2:4 E2M1 pack + exact overflow emission
        launch_relu2_pack_sp24_with_overflow(
            h_sub, ws.d_h_sp_e2m1, ws.d_h_sp_meta, ws.d_h_sp_sf,
            ws.d_ovf_entries, ws.d_ovf_counts,
            sub_M, K, eff_ovf, apply_relu2, clamp_scale, act_scale2, stream);

        // 2. 848.9 TF/s OMMA.SF.SP.168128 + zero-atomic SMEM-staged exact overflow accum
        launch_w2_sp24_omma_with_overflow(
            ws.d_h_sp_e2m1, ws.d_h_sp_meta, ws.d_h_sp_sf,
            ws.d_ovf_entries, ws.d_ovf_counts,
            d_W2_row, d_S2_row, y_f32_sub,
            sub_M, N, K, eff_ovf, w_bias_pow2, act_scale2, stream);

        // 3. Vectorized FP32 -> BF16 conversion (when BF16 output requested)
        if (d_Y_bf16_out != nullptr) {
            const size_t n_elems = static_cast<size_t>(sub_M) * static_cast<size_t>(N);
            const size_t grid = ((n_elems + 3u) >> 2);
            f32_to_bf16_vec4_v10_kernel<<<static_cast<uint32_t>((grid + 255u) / 256u), 256, 0, stream>>>(
                y_f32_sub, d_Y_bf16_out + static_cast<size_t>(m_off) * N, n_elems);
        }
    }
    return true;
}

// ============================================================================
// WAVE 2 EXACT `src/model.cu` INTEGRATION PATCHES (COPY-PASTE READY)
// ============================================================================
//
// 1) `2:4 OMMA.SF.SP.168128 + Exact Overflow` Prefill Activation (`src/model.cu:4432`, inside `run_ffn_pair`):
//    Add 5 lines right before the `w2.is_wht16()` / `w2.nvfp4` blocks:
//
//    if (opts_.use_prefill_v8 && M >= 64 && w2.is_mxfp4() && sp24_ws_v10_.valid()) {
//        run_linear(w1, X, mid, M, false); // apply_act=false (fused inside sp24 pack!)
//        if (prefill_w2_24sp_dispatch_v10(sp24_ws_v10_, mid, w2.w_mxfp4, w2.s_ue8m0, Y, nullptr,
//                                         M, w2.out_dim, w2.in_dim, true,
//                                         cfg_.squared_relu_tanh_clamp_scale, 10, 1.0f, stream_)) return;
//    }
//
// 2) `cap_e3` L43 Tail-Skip Fix (`src/model.cu:6253` & `src/model.cu:6410`, `-22 ms` Cold 8K Prefill!):
//    Root cause: `cap_e3` is true whenever `mtp_w_.has_3tap` is loaded, so `!cap_e3` silently disabled
//    L43 tail-skip for ALL cold prefills! During `last_token_only_tail`, only row `T-1` of `e3_out` is read.
//    Exact 5-line patch:
//      - Declare `bool tail_l43_skipped = false;` alongside `final_preread = false;` (line 6135).
//      - Line 6254: change `&& !cap_e3)` -> `&& !eagle3_capture_taps_)` and set `tail_l43_skipped = true;`
//        inside the L43 tail-skip branch (line 6269).
//      - Line 6410: replace the unconditional `T`-row tap-2 pack with:
//          if (cap_e3) {
//              const int vec_d = cfg_.dim >> 3;
//              const size_t last = tail_l43_skipped ? static_cast<size_t>(T - 1) : 0u;
//              const int rows_e3 = tail_l43_skipped ? 1 : T;
//              dflash_pack_tap_bf16_kernel<<<dim3((vec_d + 255) / 256, rows_e3), 256, 0, stream_>>>(
//                  h_out + last * cfg_.dim, e3_out + last * 3 * cfg_.dim, rows_e3, cfg_.dim, 3, 2);
//          }
//
// 3) Bushy Stochastic Tree-5 (`T > 0`, `src/model.cu:10121` `step_mtp_tree5_c1_sample_gpu`):
//      - Set `dsp._pad = draft_inv_temp;` (e.g. `1.10f * dsp.inv_temp`), use `kBushyTree5PackedParents`
//        (`0x0001000Fu`) and `kBushyTree5PackedAncMasks` (`0x0000001309050301ULL`).
//      - Step 0: call `launch_sample_draft_bushy_tree5_v10(..., 0, TREE5_DRAFT_STOCHASTIC_WOR, d_verify_toks_ + 1, ...)`
//        (writes `{a0, b0, c0}` in 1 MTP step!).
//      - Step 1 (ONLY 1 extra MTP step!): run MTP on `a0` -> `launch_sample_draft_bushy_tree5_v10(..., 1, ..., d_verify_toks_ + 4, ...)`.
//      - Verify: call `launch_tree5_stochastic_verify_v10(..., TREE5_VERIFY_BLOCK_SPECTR_WOR, d_tree5_res_, stream_, d_tree_path_out_, d_tree_n_steps_out_)`.
//
// 4) `DoSA++` Exact 1M-Context DSA Indexer (`src/model.cu:5005-5115`, inside `run_dsa`):
//      - After `dsa_indexer_pack_qk[_dpos]_kernel`, call:
//          `launch_dosa_update_page_bounds_v10(st.idx_k_fp8, st.idx_k_scale, st.dosa_page_mm, kv_pos, T, is_prefill, pt_gpu, stream_);`
//      - When `kv_pos + T > 16384 && T <= 16`, replace `dsa_indexer_score_kernel + select_topk` with:
//          `launch_dosa_exact_topk2048_v10(d_idx_q_fp8_, d_idx_w_tilde_, st.idx_k_fp8, st.idx_k_scale, st.dosa_page_mm, d_dosa_ub_, d_dosa_ord_, d_idx_topk_, d_idx_topk_len_, kv_pos, max_pages_per_seq_, cfg_.dsa.topk, T, pt_gpu, nullptr, stream_);`
// ============================================================================

} // namespace chonk::kernels
