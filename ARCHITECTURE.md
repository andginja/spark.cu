# `spark.cu` Architecture (v12.0) & GB10 `sm_121a` Roofline

`spark.cu` is a bare-metal C++17 + CUDA 13 (`sm_121a`, `aarch64`) inference engine engineered from scratch specifically for **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B-Preview`) on a single **NVIDIA DGX Spark (GB10)**.

- **Target Hardware:** NVIDIA GB10 (`sm_121a`, Blackwell architecture), 128 GB unified LPDDR5X @ **273 GB/s** peak memory bandwidth, **24 MiB L2 cache**, 48 SMs, 20-core Grace ARMv9 CPU. `make ARCH=sm_120a` builds for RTX 50 / RTX PRO 6000 Blackwell.
- **Target Model:** `NemoChonk-Nano-95B-A7B-Preview` (`95.2B` total / `~6.7B` active params, `63,283,851,710` bytes / `58.94 GiB` across 4 safetensors shards, `60,861` tensors, 1M context window, MTP speculative head, native Pixtral vision encoder).
- **Design Ethos:** Zero Python/PyTorch/vLLM runtime overhead, zero external C++ bloat (pure POSIX + C++17 + CUDA 13), deterministic layer-by-layer mathematical verification before optimization, and bounded-variant CUDA Graph caching with prewarm for common execution shapes.

This document describes the `v12.0` engine on `main`. Benchmark figures are the project's self-reported measurements on 1× DGX Spark (TP=1, strict `--no-global-sam`) as published in the `README.md`; roofline figures are analytic and labelled as such.

---

## 1. Exact Model Geometry (from `params.json` & `consolidated.safetensors.index.json`)

| Parameter | Value | Notes |
|---|---|---|
| Hidden dimension (`dim`) | `3,072` | Backbone width |
| Wide residual streams | `3` | `3 × 3,072 = 9,216` active residual width (`max_forget = 0.1`) |
| Vocabulary size (`vocab_size`) | `262,144` | Untied `tok_embeddings` & `output` (BF16; `unemb_logits_in_fp32 = true`) |
| Logical sublayers (`n_layers`) | `72` | Pattern: `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-` (`32` GDP `M`, `28` MoE `E`, `4` Dense MLP `-`, plus `8` DSA at the `*` boundaries) |
| Physical execution blocks | `44` + `1` MTP | `12` standalone GDP (`M`), `4` Dense MLP (`-`), `8` Shortcut-MoE+DSA (`*E`), `20` Shortcut-MoE+GDP (`ME`), `1` MTP block (`*E`) |
| **GDP** (Gated DeltaProduct, `32` layers) | `24` QK/V heads, `d_qk=128`, `d_v=64`, `H=3` Householders, `conv=4` | `wq [3072,3072]`, `wk [9216,3072]`, `wv [4608,3072]`, `wo_gate [1536,3072]`, `wo [3072,1536]`, `w_decay [24,3072]`, `w_beta [72,3072]`. **BF16 in checkpoint.** State: `[24, 64, 128]` FP32 (`768 KiB/layer`) + conv `[16896, 3]` BF16 (`99 KiB/layer`). |
| **DSA** (Sparse MQA + Indexer, `8` + `1` MTP) | `16` Q heads, `1` KV head, `head_dim=256`, **NoPE**, `topk=2048` | Indexer: `4` heads, `dim=128`, FP8 indexer cache (`fp8_indexer=true`), FP8 KV cache (`fp8_kv_cache=true`, trunk). All 8 trunk DSA layers have `sharing=full` (layers `5, 12, 21, 30, 39, 48, 57, 64`). |
| **Dense MLP** (`4` layers: `1, 3, 69, 71`) | `hidden_dim = 12,288` | Non-gated clamped squared-ReLU: `w2(relu(16 * tanh(w1(x)/16))^2)`. **MXFP8 + UE8M0 block-32.** |
| **Latent Shortcut MoE** (`28` + `1` MTP) | `512` routed experts, `top_k = 10`, `latent = 768`, `expert_h = 4,096` | `routed_expert_down_proj [768, 3072]` (BF16) -> 10 active **MXFP4 E2M1 + UE8M0 block-32** experts (`w1 [4096, 768]`, `w2 [768, 4096]`, clamped `relu^2`) -> `routed_expert_norm` -> `routed_expert_up_proj [3072, 768]` (BF16) + 1 shared expert (`h=4096`, MXFP8). Score-space `NORMALIZED_SIGMOID` + `router_biases`, `routed_scale = 3.16`. |
| **MTP Draft Head** (`1` repeated block) | `mtp_linear [3072, 6144]` (MXFP8) + 1 Shortcut-MoE+DSA block + shared `output.weight` | Runs outside wide residual streams (plain residual, `mtp_norm_e`, `mtp_norm_h`, `mtp_norm`). Draft depth is a runtime flag (`--mtp`, clamped to `3..6`). |
| **Vision Encoder** (`vision_encoder.*`, `patch_merger.*`, `vision_language_adapter.*`) | 276-tensor Pixtral Vision encoder + patch merger + vision-language adapter | Loaded and executed natively (`src/vision.cu`, `--vision-fp8`); `--no-vision` skips it. |

### Checkpoint Storage and v12 Runtime Formats (Shard Headers: `BF16=1328`, `F32=141`, `U8=59392`, `total_size = 63,283,851,710 B`)

| Weight Group | On-Disk Checkpoint Format | Runtime Format (v12) | Total Footprint (29 MoE + Trunk) |
|---|---|---|---|
| Routed MoE Experts (`29 × 512`) | Packed `U8` MXFP4 E2M1 + `U8` UE8M0 (`1 × 32`) | `w2` zero-copy MXFP4; `w1` repacked bijectively into MXFP4 bit-planes (`kernels_bitplane_w1_v10.cuh`) | `49.63 GB` (`46.22 GiB`) |
| GDP Linear Attention (`32` layers) | Pure `BF16` (no `qscale_weight`; `A_log`/`dt_bias`/`o_norm` also `BF16`) | `BF16` (default) / load-time MXFP8 (`--quant-gdp fp8`) | `3.95 GB` |
| Latent Projs & Routers (`29` layers) | `BF16` weights + `F32` `router_biases (512,)` | `BF16` | `0.36 GB` |
| Shared Experts (`29`), Dense MLP (`4`), DSA (`9`), `mtp_linear` | `BF16` `.weight` + `F32` `.qscale_weight` | Quantized on load to FP8 E4M3 + `U8` UE8M0 (`1 × 32`) | `1.34 GB` |
| `tok_embeddings` + `output` (`lm_head`) | `BF16` (`2 × 262,144 × 3,072`) | Certified `AffQ4` LM head (`v12-lossless`, 0-ULP against the reference top-k) or shortlist LM head (`v12-crown`, `v12-turbo`); `--quant-lm-head fp8` and the optional `--cs-lm-head` Cauchy-Schwarz pruner are available as flags | `3.22 GB` (`3.00 GiB`) |
| Vision Encoder | `BF16` | Native FP8 (`--vision-fp8`) | `~1.7 GB` |
| Non-MoE Hessian-FITQ patch (`v12-turbo` only) | External `FITQ11V1` file (`FITQ_EORA_FILE`) | Fractional-trellis 2.0–3.5 bpw for non-MoE weights; routed experts stay native MXFP4 | `1.15 GiB` |

> **Memory:** With the default bit-plane `w1` copy the engine holds ~77 GiB of weights; `SPARK_BITPLANE_INPLACE=1` repacks `w1` in place and brings this down to ~55 GiB. The default FP8 KV pool (`SPARK_KV_TOKENS=2097152`, 2M tokens at ~5.8 KiB/token) adds `11.6 GiB`. Both fit in the 128 GB unified pool. `src/kv_budget.hpp` warns at startup when the pool cannot cover `max_batch × max_seq` plus prefix snapshots.

---

## 2. GB10 `sm_121a` Roofline

Decode on GB10 is **memory-bandwidth bound**:

- GB10 peak LPDDR5X bandwidth: **273 GB/s** (`254.25 GiB/s`).
- Arithmetic intensity of an `M=1` MXFP4 GEMV is `~3.8 FLOPs/B`, FP8 `~1.9 FLOPs/B`, BF16 `~1.0 FLOPs/B`, far below the compute ridge point. Bytes read from LPDDR5X determine tok/s.
- The FP8 GEMV kernels report `>220 GB/s` on `M=1` and `M=4` (`src/kernels_fp8.cuh`). Treat `225 GB/s` as the practical ceiling when converting the byte budget below into tokens per second.

### 2.1 Per-Token LPDDR5X Byte Budget (Short Context, No KV Read)

| Component | Default | % Share | All-FP8 |
|---|---:|---:|---:|
| **GDP Weights** (32L, BF16 vs MXFP8) | **3,949.07 MB** | **48.2%** | **2,043.65 MB** |
| **LM Head** (`262,144 × 3,072`, BF16 vs MXFP8) | **1,610.61 MB** | **19.7%** | **830.47 MB** |
| **Routed MoE** (28L × 10 active experts, MXFP4+UE8M0) | 935.85 MB | 11.4% | 935.85 MB |
| **Shared Experts** (28L, MXFP8+UE8M0) | 726.66 MB | 8.9% | 726.66 MB |
| **Latent Projs + Router** (28L, BF16 vs MXFP8 + BF16 router) | 352.32 MB | 4.3% | 222.58 MB |
| **Dense MLP** (4L, MXFP8+UE8M0) | 311.43 MB | 3.8% | 311.43 MB |
| **DSA Attention + Indexer** (8L, MXFP8) | 240.06 MB | 2.9% | 240.06 MB |
| **GDP Recurrent + Conv State R/W** (32L, FP32+BF16) | 56.82 MB | 0.7% | 56.82 MB |
| **Misc** (RMSNorms, wide-residual streams, embedding) | 2.00 MB | 0.0% | 2.00 MB |
| **TOTAL / TOKEN** | **8,184.82 MB** | **100.0%** | **5,369.52 MB** |
| **Single MTP Draft Step** (1 block `121.43 MB` + `lm_head`) | `1,732.04 MB` | — | `951.90 MB` |

Column headers: **Default** is checkpoint precision for GDP, `lm_head` and latent projections. **All-FP8** is `--quant-gdp fp8 --quant-lm-head fp8 --quant-latent fp8`. The engine stores GDP state in FP16 by default (`--gdp-state-fp32` restores FP32), which halves the state row.

This is the budget for one trunk pass. A speculative decoding round costs one trunk pass over all draft tokens, plus one draft step per drafted token, plus the extra routed experts that additional draft tokens activate.

> **Long-Context KV Scaling (DSA `topk=2048`, 1 KV head, FP8):**
> - Sparse attention KV read (capped at `2048` tokens across all 8 DSA layers): `8 × 2048 × 528 B` = **8.65 MB**, constant for any context up to 1M.
> - FP8 Lightning Indexer K-scan (`4` heads, `dim=128`, FP8 + scales): `8 × seq_len × 132 B` = **4.33 MB @ 4K**, **34.6 MB @ 32K**, **138.4 MB @ 128K**, **1,107 MB @ 1M**. At 1M tokens the scan alone is about 14% of the default-precision per-token budget and 21% of the all-FP8 budget.
> - `--dosa-v10` (DoSA++) prunes DSA pages with per-page min/max upper bounds when `kv_pos + T > 16384` and `T <= 16`.

### 2.2 What v12 Measures

The original single-stream projection assumed one MTP-3 draft head per round. v12 drafts from several sources at once (Section 4.3), so a round can accept far more than three tokens. The measured numbers below are self-reported in `README.md` (1× DGX Spark, TP=1, strict `--no-global-sam`).

| Preset | Extra Files | Tech2Wild C1 `temp=0` | Tech2Wild C1 `temp=1.0` | P5 Decode Code / Prose / Structured | Cold Prefill 8K / 32K / 128K (tok/s) | Fidelity ΔNLL Short / 32K | Quality / Needles / GSM8K-100 |
|---|---:|---:|---:|---|---|---|---|
| `v12-crown` | `0 B` | `138.7` | `120.0` | `111.5 / 103.4 / 254.3` | `10,293 / 11,171 / 10,549` | `+0.0119 / +0.0102` | `12/12` · `24/24` · `98/100` |
| `v12-turbo` | `1.15 GiB` | `132.3` | `121.2` | `111.7 / 117.5 / 235.5` | `10,341 / 11,212 / 10,589` | `+0.0110 / +0.0113` | `12/12` · `24/24` · `97/100` |
| `v12-lossless` | `0 B` | `122.2` | `112.9` | `104.2 / 81.0 / 200.1` | `10,372 / 11,065 / 10,434` | `+0.0120 / +0.0129` | `12/12` · `24/24` · `98/100` |

Aggregate throughput scales with concurrency: `v12-crown` reports `105.5 / 242.5 / 354.9` tok/s at C1 / C4 / C8 on Protocol 5. Warm prefix-cache replay takes `6 ms` @ 8K, `9 ms` @ 32K and `29 ms` @ 262K. The acceptance rate (`<ns>_mtp_acceptance_rate`) and throughput gauges are exported live from `/metrics` (Section 4.7).

---

## 3. Build & Source Layout

Zero third-party framework bloat: POSIX / C++17 / CUDA 13, one static binary (`build/spark-cu`).

- `make -j` builds with `ARCH=sm_121a` by default. The default build is IEEE-accurate (`-O3`, no `--use_fast_math`, so `tanhf` in `clamped_relu2` stays exact).
- `make EXACT=1` builds the strict non-FMA verification mode (`-DCHONK_EXACT_MATH=1 --fmad=false`).
- Kernel changes must compile with `nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a --ptxas-options=-v` with zero register spills where possible (`CONTRIBUTING.md`).

```text
spark.cu/
├── Makefile, ARCHITECTURE.md, README.md, CONTRIBUTING.md
├── .env.example                  # Profile, paths, batch/context/KV and feature toggles
├── scripts/
│   ├── launch.sh                 # Maps SPARK_PROFILE to CLI flags and starts build/spark-cu --serve
│   └── download_mistral5_nano.sh
├── src/
│   ├── main.cpp                  # CLI (serve / bench / verify-golden / eval), preset resolution
│   ├── config.hpp                # NemoChonkConfig from params.json + 72 -> 44 physical block compiler
│   ├── model.hpp, model.cu       # NemoChonkEngine: weights, forward pass, draft/verify, CUDA Graphs
│   ├── scheduler.hpp, scheduler.cpp   # ContinuousBatchScheduler, IBatchBackend, chunked prefill, cancel
│   ├── http_server.hpp, http_server.cpp  # HTTP/1.1 + SSE server, Prometheus metrics
│   ├── safetensors.hpp, safetensors.cpp # mmap multi-shard loader + page-cache eviction
│   ├── json_min.hpp              # Zero-dependency JSON parser
│   ├── tekken.hpp, tekken.cpp    # tekken.json v15 tokenizer, chat template, tools, image attachments
│   ├── vision.hpp, vision.cu     # Native Pixtral vision tower
│   ├── image_decode.hpp          # Base64/URI decoding and PNG/JPEG/BMP/GIF/... decoders
│   ├── hybrid_radix_cache.hpp    # Unified radix tree + GDP checkpoint manager (host-only)
│   ├── kv_disk_store.hpp         # .skv persistent KV + GDP prefix store (host-only; tests only, not wired into serving)
│   ├── kv_budget.hpp, prefix_plan.hpp, graph_cache_state.hpp
│   ├── mtp_adaptive.hpp          # Adaptive draft depth, EVICT block selector, drafter bandit (host-only)
│   ├── suffix_automaton.hpp, batched_suffix.hpp, draft_context.hpp, dflash_batch_state.hpp
│   ├── think_guard.hpp, stop_sequences.hpp, content_hint.hpp
│   ├── sleep_supervisor.hpp      # --sleep-idle-seconds: runs the engine as a child, stops it when idle (host-only)
│   ├── scratch_policy.hpp, scratch_vram_budget.hpp, vmm_slab.hpp
│   ├── cpu_affinity.hpp, env_utils.hpp, mxfp8_chunk.hpp, prefill_chunk.hpp, vision_positions_policy.hpp
│   ├── v10_qtip_eora_format.hpp, v11_fitq_eora_format.hpp   # Binary formats for optional quant patches
│   └── kernels_*.cuh             # CUDA kernels, grouped by role in Section 4.5
├── tests/                        # Host unit tests (test_*.cpp) and GPU tests / benchmarks (test_*.cu, bench_*.cu)
├── benchmarks/                   # eval_suite.py, test_parity.py, test_agentic_kv_cache.py
└── tools/                        # Offline Python: quantization calibration and drafter distillation
```

The `tools/` scripts are offline only; serving needs no Python.

---

## 4. v12 System Architecture

### 4.1 Serving Stack

- **HTTP (`http_server.cpp`):** POSIX epoll server with streaming SSE. Routes: `/v1/chat/completions`, `/v1/completions`, `/v1/messages` (Anthropic), `/v1/models`, `/v1/tokenize`, `/tokenize`, `/health`, `/metrics`. It handles `[THINK]` reasoning streams, `[TOOL_CALLS]` and client disconnects.
- **Scheduler (`scheduler.cpp`):** `ContinuousBatchScheduler` drives `NemoChonkEngine` through the `IBatchBackend` interface with continuous batching and chunked prefill. Defaults: `--max-batch 8 --batch-mtp 8`; the engine supports up to 64 slots (`kMaxBatchSlots`).
- **Cancellation:** while a request is queued, prefilling or decoding, the server polls the client socket (`POLLRDHUP`/`POLLHUP` and a non-blocking `MSG_PEEK` EOF check). A dropped client calls `RequestHandle::cancel()`, which frees the slot and returns the scheduler to an idle wait within 100 ms.
- **CPU affinity (`cpu_affinity.hpp`):** pins the serving thread to a Grace Cortex-X925 P-core with real-time priority on Linux; no-op elsewhere.

### 4.2 KV Cache and Prefix Cache

- **Paged KV pool:** 64-token pages (`kKvPageSize`) mapped from logical to physical position by a page table. The default pool holds 2M tokens (`11.6 GiB`).
- **Layout:** each trunk DSA layer stores a 528-byte FP8 row per token (`Fp8KvRow528`: FP8 K[256], FP8 V[256], four FP32 scales). The MTP DSA layer uses FP8 K/V in the v12 presets (`mtp_fp8_kv=true` inherited from v7/v8-lossless); `--no-mtp-fp8-kv` restores BF16 K/V. The indexer keeps FP8 K plus scales (`132 B` per token per layer).
- **Hybrid radix cache (`hybrid_radix_cache.hpp`):** page-aligned chained 128-bit hash radix tree with parent-child reference counting and LRU leaf eviction. Shared system-prompt and tools pages are never evicted while referenced.
- **GDP checkpoints:** GDP layers are recurrent, so a prefix can only resume where a state snapshot exists. The cache keeps a decoupled pool of 256 checkpoint slots (about `15.1 MiB` each) at semantic boundaries (`[/SYSTEM_PROMPT]`, `[/AVAILABLE_TOOLS]`, `[/TOOL_RESULTS]`, `[/INST]`, `[/THINK]`, Anthropic `cache_control` breakpoints) and at logarithmic depths (`4K` … `512K`). `prefix_plan.hpp` chooses where prefill pauses to snapshot.
- **Disk store (`kv_disk_store.hpp`):** optional `.skv` persistent KV and GDP prefix store keyed by a 128-bit FNV-1a + SplitMix64 content hash of `(model_id, token_ids)`; currently exercised by host tests but not wired into serving.
- `--no-prefix-cache` disables the radix cache, `--no-vmm-kv` backs the KV pool with ordinary allocations instead of the VMM slab, and `--no-mtp-fp8-kv` restores BF16 MTP KV (the v12 presets default to FP8 MTP KV; `--mtp-fp8-kv` explicitly enables it).

### 4.3 Speculative Decoding

Every accepted token is verified by the target model, so the output distribution matches the target. When enabled, `--gpu-leviathan` runs the rejection sampling on the GPU at `temp > 0`.

| Drafter | Size | Role |
|---|---|---|
| Native MTP head | in checkpoint | `--mtp N` drafts `N` tokens (clamped to `3..6`) |
| DFlash2 block drafter (`kernels_dflash2.cuh`) | `1.1 GB` (`andginja/NemoChonk-Nano-95B-A7B-DFlash2-v12`) | 5-layer bidirectional block-diffusion drafter, default block `--dflash-block 16` |
| 3-Tap EAGLE-3 (`kernels_peagle3_v9.cuh`) | `209 MB` (`eagle3_v10_crown.safetensors`) | Sequential drafter; used alone on fine-tunes, where `DFLASH_DIR` is empty |
| Suffix automaton (`suffix_automaton.hpp`) | none | Per-request online suffix automaton (drafts up to 32 tokens, multi-branch tree `M <= 16`); optional cross-request global SAM |

v12 adds three controllers on top:

- **Adaptive depth (`mtp_adaptive.hpp`):** each slot tracks the fraction of accepted drafts and proposes a depth from that history. The batched verify width is the minimum across active slots, so slow slots never waste verify rows.
- **EVICT:** a MoE-cost-aware dynamic block selector (`B ∈ {4, 6, 8, 12, 16}`) that skips low-confidence DFlash blocks (`v12-crown`, `v12-turbo`).
- **Measured-rate bandit:** a 3-round bandit that switches between DFlash2 and 3-Tap EAGLE-3 on measured accepted tokens per second.

`v12-crown` also enables **PA-MoE-Spec**, which budgets routed experts by token position (`64` edge / `44` interior experts). `v12-lossless` runs with EVICT and PA-MoE-Spec off.

### 4.4 Presets and Quantization

| Preset | Routed experts | Non-MoE weights | LM head | Routing | Extra files / feature flags |
|---|---|---|---|---|---|
| `v12-lossless` | Native MXFP4 + bit-plane `w1` (`c=0.45`) | FP8 (checkpoint scales) | Certified `AffQ4` (0-ULP) | Exact `k=10` | None (PA-MoE-Spec/EVICT off) |
| `v12-crown` (default) | Native MXFP4 + bit-plane `w1` (`c=0.45`) | FP8 (checkpoint scales) | Shortlist (not certified) | Adaptive (`k_min=6`) | None; PA-MoE-Spec, EVICT, bandit |
| `v12-turbo` | Native MXFP4 + bit-plane `w1` (`c=0.45`) | Hessian-FITQ 2.0–3.5 bpw | Shortlist (not certified) | Adaptive (`k_min=6`) | `FITQ_EORA_FILE` (`1.15 GiB`); EVICT, bandit |

All three presets share the bit-plane `w1` repack and DoSA++. DFlash2 with block size 16 is drafter configuration (loaded when `DFLASH_DIR` is populated), not a preset property. `v12-lossless` is the reference-accuracy configuration. `v12-crown` and `v12-turbo` trade exact routing and (in turbo) non-MoE precision for speed; all three report `12/12` quality and `lossy: null` in the `README.md` tables.

Lower-precision non-MoE weights remain available as flags rather than presets: `--quant-gdp fp8`, `--quant-lm-head fp8`, `--quant-latent fp8`, `--quant-shared fp8`, `--quant-dense`, `--quant-dsa`, `--quant-mtp`.

### 4.5 Kernels (`src/kernels_*.cuh`)

| Area | Files | Notes |
|---|---|---|
| GDP decode | `kernels_gdp.cuh`, `kernels_pdl_gdp_v8.cuh` | Per-head `[64, 128]` FP32 state held in registers, 3 Householder updates in one launch; PDL and 48-CTA ping-pong variants |
| GDP projections | `kernels_gdp_proj_v10.cuh` | Fused `wq/wk/wv/w_gate` projection kernels for `M = 1..12` |
| GDP prefill | `kernels_pdl_gdp_v8.cuh`, `prefill_mxfp8.cuh` | Chunked WY-representation prefill with an L2 ring. GDP state is FP16 by default; `--gdp-state-fp32` stores it in FP32 |
| DSA | `kernels_dsa.cuh` | Single-kernel sparse MQA for all 16 Q heads over one KV head; FP8 lightning indexer with `u8`-rank streaming top-2048 (`SPARK_LEGACY_INDEXER=1` restores the materialised score-row path) |
| MoE | `kernels_mxfp4.cuh`, `kernels_bitplane_w1_v10.cuh`, `kernels_moe_v10_fast.cuh`, `kernels_moe_adaptive.cuh`, `kernels_sparse_w2.cuh`, `kernels_silicon_v10.cuh` | MXFP4 GEMV with hardware `cvt.rn.f16x2.e2m1x2`; bit-plane `w1`; fused router + latent down + dedup; adaptive `top-k` (`6..10`); sparse-list `w2` for `M <= 32` |
| FP8 / BF16 GEMV | `kernels_fp8.cuh` | Weight-stationary `M = 1..4` FP8 E4M3 + UE8M0 and BF16 GEMV; load-time BF16 + `qscale_weight` to MXFP8 conversion |
| Prefill tensor cores | `kernels_sm121_prefill.cuh`, `kernels_prefill_v8.cuh` | Native W4A4 MXFP4 MoE prefill (`m16n8k64`) with a W4A8 fallback; `--no-w4a4-prefill` and `--no-nvfp4-prefill` disable the FP4 paths, `--fp8-prefill` selects the FP8 path |
| Utility kernels | `kernels_misc.cuh` | RMSNorm / LayerNorm, 3-stream wide residual, embedding broadcast, normalized-sigmoid top-10 router, clamped squared-ReLU |
| Alternative codecs | `kernels_int4.cuh`, `kernels_mxfp4_w25.cuh`, `kernels_q3nl_linear.cuh`, `kernels_qtip_eora_w1_v10.cuh`, `kernels_fitq_eora_v11.cuh`, `kernels_nvfp4_wht16.cuh`, `kernels_spectral_w1_v9.cuh`, `kernels_tree_dosa_v10.cuh`, `kernels_dflash_dspark_v10.cuh` | INT4/W3, Q2/Q3 NL, QTIP, FITQ, WHT-16 NVFP4, spectral `w1`, tree verification and earlier DFlash generations; opt-in via flags |

`v12-turbo` uses `kernels_fitq_eora_v11.cuh` and `kernels_bitplane_w1_v10.cuh` supplies the bit-plane `w1` repack used by all three presets. `kernels_nvfp4_wht16.cuh` provides the certified `AffQ4` LM head and the sparse-survivor rejection sampler.

### 4.6 CUDA Graphs and Memory

- **Bounded-variant CUDA graph caches with prewarm:** decode, draft/verify and sampling graphs are cached per batch shape and execution variant (slot, prompt flags, sampler/tier flags) and prewarmed for common defaults. Per-GDP-layer device pointer tables indexed by slot (`[kMaxBatchSlots]`) let one graph serve any active batch without slot-specific recapture. Cache capacities are bounded, so rare variant turnover can evict and re-capture a graph. `--no-cuda-graph` disables graphs.
- **Scratch policy (`scratch_policy.hpp`):** the decode scratch pool is fixed at `<= 64` tokens for the engine's lifetime so graph addresses never move. Prefill scratch above 64 tokens grows through ordinary `cudaMalloc` and is bounded by `scratch_vram_budget.hpp` and `SPARK_PREFILL_PREALLOC_CAP`.
- **VMM slab (`vmm_slab.hpp`):** a contiguous virtual range is reserved up front so graphs bind stable device pointers; physical 2 MiB granules are committed on demand.
- **Shared-prefix graphs (`graph_cache_state.hpp`):** common-prefix pages are quantized to power-of-two buckets so small prompt edits reuse one graph.
- **Programmatic dependent launch (`--pdl`, `kernels_pdl_gdp_v8.cuh`):** lets a dependent kernel start before its predecessor finishes.

### 4.7 Application Layer

- **Tokenizer and chat template (`tekken.cpp`):** native byte-level BPE over `tekken.json` v15, with Mistral v15 `[MODEL_SETTINGS]` and tool-call serialization.
- **Think-Guard (`think_guard.hpp`):** a `[/THINK]` logit-bias schedule that lands reasoning inside a budget, with repetition-loop protection. Budgets follow `reasoning_effort`: `none 0`, `minimal 768`, `low 1,536`, `medium 3,072`, `high 8,192` (default), `xhigh 16,384`, `max 32,768`. Each is capped at `floor(0.75 × max_tokens)`; per-request overrides are accepted as Anthropic `thinking.budget_tokens`, OpenAI/extra-body top-level `thinking_budget`, or `reasoning_effort`, and `--no-think-guard` disables it. The visible-output repetition guard only counts a non-contiguous repeated n-gram once no novel content has been produced since its previous occurrence, so structured output with repeated cells (Markdown tables, JSON records) is not cut short; a guard stop is reported as the choice field `stop_reason: "repetition_guard"` alongside `finish_reason: "stop"`.
- **Vision:** `vision.cu` runs the Pixtral tower in FP8. `image_decode.hpp` accepts base64/data-URI images; the core stb decoders are bounded by `STBI_MAX_DIMENSIONS` (`1 << 24` per side), while optional WebP/HEIF codecs reject images over 64 megapixels or 16,384 pixels per side. Optional WebP, AVIF and HEIC input builds with `IMAGE_CODECS=1`.
- **Metrics:** `GET /metrics` (Prometheus text or `?format=json`) exposes request, scheduler, prefill, decode, KV-pool and prefix-cache counters under a configurable namespace (`--metrics-namespace`, default `spark_cu`) plus `vllm:*` aliases, including `spec_decode_draft_acceptance_rate`. `README.md` maps every metric to its source field.

---

## 5. Verification Discipline

1. **Build modes:** the default build is IEEE-accurate with no `--use_fast_math`; `make EXACT=1` adds `--fmad=false` for strict non-FMA comparison.
2. **Golden references:** `--verify-golden <dir>` checks layer activations against PyTorch/vLLM reference dumps and reports draft-token parity; `--verify-vision` does the same for the vision tower. `--eval-kl-cmp` compares full-vocabulary log-probabilities against a reference file.
3. **Kernel tests (`tests/*.cu`, `make test_*`):** each kernel family has a GPU test, including MXFP4 and FP8 GEMV against a CPU reference (`bench_mxfp4_fp8.cu`), GDP (`test_gdp_v8.cu`), prefill (`test_prefill_v8.cu`, `test_v11_prefill_12k.cu`, `test_v11_prefill_125k.cu`), DSA (`test_v12_dsa_g4_mqa.cu`), the certified LM head (`test_affq4_lm_head.cu`) and scheduler/speculation paths (`test_v12_*`, `test_v11_*`).
4. **Host tests (`make test_host`):** the host-only headers (scheduler, radix cache, suffix automaton, Think-Guard, HTTP parsing, JSON, tokenizer) compile without CUDA on ARM64 and macOS and have CPU tests that run in GitHub Actions.
5. **Fidelity gates (`CONTRIBUTING.md`):** changes touching kernels, quantization, speculative decoding, KV caching or prefill must include measured before/after numbers. Changes targeting the lossless presets must hold `262K` full-vocabulary KL divergence at `MeanKL <= 0.010` and `Top-5 = 100.00%`, and pass the production parity suite (`benchmarks/test_parity.py`).
6. **Benchmarks:** `benchmarks/eval_suite.py` (Tech2Wild and SparkDash C1..C32) and `benchmarks/test_agentic_kv_cache.py`.
