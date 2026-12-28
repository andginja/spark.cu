# spark.cu

![spark.cu v10 — Bare-Metal CUDA 13 Inference Engine for NVIDIA DGX Spark](assets/benchmark_card.png)

**Standalone Bare-Metal C++17 / CUDA 13 LLM Inference Engine Engineered for NVIDIA DGX Spark (`GB10 sm_121a`)**

No Python. No PyTorch. No Docker. No vLLM. One static CUDA 13 binary (`build/spark-cu`) written from scratch (`base_engine: null`) to saturate GB10's `273 GB/s` unified LPDDR5X bus and Blackwell `sm_121a` `W4A4` NVFP4/MXFP4 Tensor Cores.

> **🏆 `spark.cu v10.7` (`v10-crown`) is `#1` on [SparkModelBench Ranked Protocol 5](https://github.com/Enntity/sparkmodelbench/pull/217) (`SparkIndex 97.7`) for `NemoChonk-Nano-95B-A7B-Preview` on 1× DGX Spark** — beating every other Protocol 5 engine (including 2× Spark TP=2 setups), holding the **board record in Staggered C4 (`14.76s`, `0.04s` max gap)** and **1× Spark record in Concurrency (`234.2` C4 / `343.2` C8)**, with **`12/12` Quality**, **`24/24` Needles**, **`20/20` Fidelity**, and **`6/6` Capabilities** — with **zero extra quant files and zero custom env vars**.

---

## Official SparkModelBench Ranked Protocol 5 Scoreboard (1× DGX Spark, TP=1)

Verified, merged uninterrupted single-session 7-lane + 6-capability run on `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`--no-global-sam`, [PR #217](https://github.com/Enntity/sparkmodelbench/pull/217), [v10.7 release](https://github.com/andginja/spark.cu/releases/tag/v10.7)):

| Engine (Protocol 5) | Hardware | SparkIndex | Quality | Fidelity (NLL / Needles) | Staggered C4 (Wall / Gap) | Concurrency (C1 / C4 / C8) | Cold Prefill (32K / 131K) | Decode (Code / Prose / Struct) |
|---|---|---:|---:|---|---|---|---|---|
| **`spark.cu v10.7` (`v10-crown`)** | **1× DGX Spark** | **`97.7`** (`97.68`) | **`12/12`** (`25.0`) | **`1.4604 / 0.6560` · `24/24` (`64.1s`)** | **`14.76s` / `0.04s`** (`20.0`) | **`99.2 / 234.2 / 343.2`** (`8.0`) | `10,474 / 9,912` (`14.2`) | **`112.0` / `91.1`** / `206.1` |
| `SparkChonk 0.8.0` (P5) | 1× DGX Spark | `97.6` (`97.65`) | `12/12` | `1.4609 / 0.6568` · `24/24` (`90.5s`) | `15.23s` / `0.51s` | `86.8 / 217.8 / 324.3` | **`11,620 / 10,527`** | `105.1 / 89.1` / **`237.0`** |
| `Sparkles v3.23.0` | 1× DGX Spark | `93.9` (`93.87`) | `12/12` | — | — | — | — | — |
| `PlusTen v1.1.7` | **2× Spark (TP=2)** | `93.9` (`93.87`) | `12/12` | — | — | — | — | — |

- **Capabilities (`6/6` PASS):** `text`, `chat`, `tools`, `reasoning`, `context` (`1,048,576` tokens), `vision` (native FP8 Pixtral).
- **Warm Prefix-Cache Replay:** `0.005s` @ 8K · `0.008s` @ 32K · `0.012s` @ 64K · `0.015s` @ 131K · **`0.026s` @ 262K** (`10.11M tok/s`, `391×` replay speedup).
- **Exact `v10.7` Release Provenance:** Commit `e218fb01ca5bb485f6c12b165455c400220c2015` · Tree `a1718c93ac23e47eab2d6933c1f2430c8f15663a` · ARM64 CUDA 13.0 binary SHA-256 `49e51afff49c22e8ee9f3a5828534ec7ec78ca6d5e553c0014763728070d211d` (`0` odd UR descriptors).

---

## Quickstart (3 Commands to Run the `#1` Protocol 5 Setup on 1× DGX Spark)

### 1. Build (Zero Python Dependencies — CUDA 13 + `g++`)

```bash
git clone https://github.com/andginja/spark.cu.git
cd spark.cu
make -j
```

> **Arch target:** Defaults to `ARCH=sm_121a` (NVIDIA DGX Spark GB10, native Blackwell `W4A4` Tensor Cores). For RTX 50 / RTX PRO 6000 Blackwell (`sm_120a`), pass `make -j ARCH=sm_120a`.

### 2. Download Model + Drafters (Recommended `v10-crown` Setup · `0 B` Extra Quant Files)

`spark.cu` is a single standalone engine that natively runs both **DFlash2** (`1.1 GB` parallel block-diffusion drafter) and **3-Tap EAGLE-3** (`209 MB` sequential drafter) inside our own CUDA 13 kernels, dynamically morphing between them token-by-token with exact target verification:

```bash
# Official Mistral 5 Nano 95B-A7B checkpoint
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir ./models/NemoChonk-Nano-95B-A7B-Preview

# Public DFlash2 block drafter (recommended for Stock NemoChonk-Nano)
hf download tlwu/NemoChonk-Nano-95B-A7B-DFlash2 \
  --local-dir ./models/NemoChonk-Nano-95B-A7B-DFlash2

# Public 100K-trace 3-Tap EAGLE-3 drafter
hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap \
  eagle3_v10_crown.safetensors --local-dir ./models
```

### 3. Launch

```bash
./scripts/launch.sh
```

Out of the box (`.env.example`), `./scripts/launch.sh` launches **`v10-crown`** with **DFlash2 (`B=16`) + 3-Tap EAGLE-3**, **1M context (`--max-seq 1048576`)**, **2M paged FP8 KV pool (`11.6 GiB`)**, **`--max-batch 8 --batch-mtp 8`**, and **FP8 Pixtral Vision** on port `8080`.

> **Important — Fine-tunes & Uncensored Checkpoints (e.g., `Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked`):**
> `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` was distilled on the **Stock** checkpoint's hidden states. When serving a fine-tune like `Blackfrost-Derisked`, disable DFlash2 (`DFLASH_DIR=` in `.env`) so `spark.cu` uses **3-Tap EAGLE-3 + SAM** (`~95–105 tok/s` thinking / `125+ tok/s` direct `:fast`, plus full `10.5K tok/s` prefill and `234–343 tok/s` concurrency).

---

## Presets & Configuration (`.env`)

Copy `.env.example` to `.env` (gitignored) to customize paths or flags. Precedence: exported shell env > `SPARK_ENV_FILE` > `.env.local` > `.env` > `.env.example` > built-in defaults.

| Preset | What It Runs | Extra Files | Best For |
|---|---|---:|---|
| **`v10-crown`** *(Default)* | Native MXFP4 + Bit-Plane W1 (`c=0.45`) + Adaptive Routing (`k_min=6`) + Hybrid DFlash2/EAGLE-3 | `0 B` | **Recommended daily driver & `#1` Protocol 5 (`97.7`)** |
| **`v10-lossless`** | Strict exact `k=10` Native MXFP4 + Bit-Plane W1 (`c=0.45`) + Hybrid DFlash2/EAGLE-3 | `0 B` | Strict `k=10` exact routing (`0.0089 KL`, `100%` Top-5) |
| **`v10-turbo`** / `v10-turbo-adaptive` | Optional `QTIP-2b + SVD-EoRA r=16` W1 on 22 deep layers (100% native MXFP4 W2) | `10.31 GiB` | Optional max raw decode speed (`QTIP_W1_FILE=...`) |
| **`v10-exact`** | Bit-exact W1 (`c=1.0`) + exact `k=10` (add `--gdp-state-fp32` for FP32 GDP state) | `0 B` | Reference debugging / exact-math verification |

| Key `.env` Variable | Default | Meaning |
|---|---|---|
| `SPARK_PROFILE` / `SPARK_PORT` / `SPARK_HOST` | `v10-crown` / `8080` / `0.0.0.0` | Preset, bind port, bind host |
| `MODEL_DIR` / `DFLASH_DIR` / `EAGLE3_FILE` | `./models/...` | Base model, DFlash2 dir (clear for fine-tunes), EAGLE-3 file |
| `SPARK_MAX_BATCH` / `SPARK_BATCH_MTP` | `8` / `8` | Tuned `v10.7` CUDA graph batch size & batched MTP |
| `SPARK_MAX_SEQ` / `SPARK_KV_TOKENS` | `1048576` / `2097152` | 1M max sequence length, 2M FP8 KV pool (`11.6 GiB`) |
| `SPARK_NO_GLOBAL_SAM` | `0` | Set `1` (`--no-global-sam`) for strict isolated benchmarks |
| `SPARK_BITPLANE_INPLACE` | `0` | Set `1` for lower VRAM (`~55 GiB` instead of `~76.4 GiB`) |
| `SPARK_NO_VISION` / `SPARK_EXTRA_FLAGS` | `0` / *(empty)* | Disable Pixtral Vision / pass extra CLI flags verbatim |
| `SPARK_SAM_MIN_MATCH` / `SPARK_SAM_MIN_DRAFT` | `8` / `6` | Minimum SAM match/draft lengths during EAGLE/MTP decode |
| `SPARK_SAM_GLOBAL_MIN_MATCH` | `8` | Separate minimum match length for the global SAM |
| `SPARK_HYBRID_START_DFLASH` | `0` | Set `1` to start hybrid DFlash2/EAGLE decode in DFlash mode instead of EAGLE-first |
| `SPARK_HYBRID_PROMOTE_MIN_ACC` / `SPARK_HYBRID_PROMOTE_STREAK` | `8` / `2` | Promote DFlash after consecutive rounds accepting at least this many tokens |
| `SPARK_HYBRID_PROBE_SUM` | `2` | 3-round DFlash probe: demote when cumulative accepted tokens are at or below this |
| `SPARK_MX_CHUNK_M` | `0` | Opt-in: chunk wide MXFP8 prefill GEMMs to this many rows (rounded down to a multiple of 16; values `<16` disable); off by default, stock A/B was neutral with slight NLL drift |

### Recommended `.env` configurations (KV headroom)

The FP8 KV pool uses ~5.8 KiB/token (~11.6 GiB per 2M tokens) and also holds prefix snapshots. Keep `SPARK_KV_TOKENS` above `SPARK_MAX_BATCH * SPARK_MAX_SEQ` for your expected full-length workload; otherwise startup logs warn that few full-length chats fit, and long bursts can evict snapshots or exhaust the pool.

| Workload | `SPARK_MAX_BATCH` / `SPARK_BATCH_MTP` | `SPARK_MAX_SEQ` | `SPARK_KV_TOKENS` | Full-length slots | KV VRAM |
|---|---:|---:|---:|---:|---:|
| Single user / manual long-context | 2 / 2 | 1,048,576 | 3,145,728 | 3 | ~17.4 GiB |
| Balanced 4-way | 4 / 4 | 1,048,576 | 6,291,456 | 6 | ~34.8 GiB |
| 8-way 512K (SparkStack-style) | 8 / 8 | 524,288 | 5,242,880 | 10 | ~29.0 GiB |
| 8-way 256K | 8 / 8 | 262,144 | 3,145,728 | 12 | ~17.4 GiB |

Start with the row matching your expected concurrent long-context workload; lower `SPARK_MAX_BATCH` or `SPARK_MAX_SEQ` if unified memory is tight, or set `SPARK_BITPLANE_INPLACE=1` to free VRAM. SparkStack maps these to `SPARK_CU_MAX_BATCH`, `SPARK_CU_MAX_SEQ`, and `SPARK_CU_KV_TOKENS`.

---

## Core Engineering Breakthroughs (`v10.0` -> `v10.7`)

1. **L2-Resident `u8`-Rank DSA Indexer + 8-Warp `uint4` Histogram Top-2048 (`v10.7`, `src/kernels_sm121_prefill.cuh`)**
   - Compacts DSA indexer ranks 4× into L2 and selects Top-2048 via a 16-copy SMEM histogram (`-125 to -180 ms` @ 32K, `-500 ms` @ 64K, `-1.2s` @ 131K, pushing 24-needle 131K retrieval to `64.1s`).
2. **3-Stage `cp.async.ca` + 48×3 Swizzled FP8 Sparse-MQA (`v10.7`, `src/kernels_sm121_prefill.cuh`)**
   - L1+L2 cached circular pipeline (`wait<2>`), single 16B scale loads, and single-warp softmax (`-38 to -59 ms` @ 32K, `-110 ms` on Staggered C4).
3. **Pre-Packed WHT16-NVFP4 `w_decay_beta` & `DFlash2.fc` + Persistent WideResid (`v10.7`, `src/model.cu`, `src/prefill_nvfp4.cuh`, `src/kernels_misc.cuh`)**
   - Pre-packs `[96, 3072]` `w_decay_beta` reusing `wqkv_gate`'s L2-warm activations (`-63 ms` @ 32K), moves `DFlash2.fc` (`K=15360`) onto CUTLASS NVFP4 (`-23 ms` every depth), and uses reverse wave-striped persistent WideResid + 1-term MoE W1 prefill while keeping exact MXFP8 on all 132 FP8 trunk projections (`1.4604 / 0.6560` Fidelity).
4. **Adaptive `B=5/8/16` Hybrid DFlash2 + 3-Tap EAGLE-3 + Local SAM (`v10.7`, `src/main.cpp`, `src/model.cu`)**
   - Runs `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` (`1.1 GB`) alongside our 100K-trace `eagle3_v10_crown.safetensors` (`209 MB`, `WHT16-NVFP4` QAT, UTF-8-safe 3-tier `FR-Spec 32K` + `DynOOV-64`), dynamically switching token-by-token (`B=1`) plus tuned `B=4/B=8` batched MTP (`234.2` C4 / `343.2` C8) and 16K-chunked C4 interleaving (`14.76s`, `0.04s` max gap).
5. **Bijective MXFP4 Bit-Plane `W1` & Full Production Serving Stack (`src/kernels_bitplane_w1_v10.cuh`, `src/http_server.cpp`, `src/vision.cu`)**
   - Exploits ReLU²'s ~85% MoE sparsity (`-41.7%` W1 DRAM, `0 B` spills, `0` odd UR descriptors), paired with native CUDA 13 FP8 Pixtral Vision (`1.67 GiB`), OpenAI + Anthropic `/v1/messages`, `[TOOL_CALLS]`, Think-Guard, and `0.00 ms` in-flight prefix-cache snapshots (`5–26 ms` warm replay up to 262K).

---

## Additional Verified Benchmarks (962-Problem Quality & Tech2Wild 10-Category Mix)

### 962-Problem Multi-Domain Quality Certification (`v10` Presets vs Native BF16 + MXFP4 `k=10`)

Full 262,144-vocab KL-divergence measured against unmodified **Native `BF16 Non-MoE + MXFP4 top-10`**, alongside **GPQA-Diamond (`n=198`)**, **MMLU-Pro (`n=500`)**, **HumanEval (`n=164`)**, and **LiveCodeBench (`n=100`)** (`effort=low`, `temp=0.0`, `C=16`, `0` crashes):

| Configuration | Mean KL (262K) | Top-5 Match | GPQA-D (`198`) | MMLU-Pro (`500`) | HumanEval (`164`) | LCB (`100`) | **4-Bench Avg** | Δ vs Native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Native Reference (`BF16 + MXFP4 k=10`)** | `0.00000` | `100.00%` | `78.28%` | `81.20%` | `93.90%` | `65.00%` | **`79.60%`** | `0.00 pp` |
| **`v10-lossless`** *(Exact `k=10`)* | **`0.00891`** | **`100.00%`** | **`79.29%`** | `80.20%` | **`94.51%`** | `59.00%` | **`78.25%`** | `-1.35 pp` |
| **`v10-crown`** *(Recommended Default)* | **`0.01003`** | **`100.00%`** | `77.78%` | **`80.60%`** | **`94.51%`** | **`65.00%`** | **`79.47%`** | **`-0.13 pp`** |
| **`v10-turbo`** *(QTIP-2b+EoRA, exact `k=10`)* | `0.0340` | `99.8%` | `77.78%` | `79.20%` | **`94.51%`** | **`65.00%`** | **`79.12%`** | `-0.48 pp` |
| **`v10-turbo-adaptive`** *(QTIP-2b+EoRA)* | `0.0377` | `99.7%` | **`81.82%`** | `80.00%` | **`95.73%`** | **`65.00%`** | **`80.64%`** | **`+1.04 pp`** |

### Tech2Wild 10-Category C1 Baseline (`v10.0` EAGLE-3, `temp=0`, `effort=low`, `max_tokens=600`)

| Engine / Profile | Tech2Wild C1 Median | Coding | Prose | Math | HTML / Format | Extra Quant Files |
|---|---:|---:|---:|---:|---:|---|
| Stock vLLM | `29.0 tok/s` | — | — | — | — | None |
| TensorFold (MXFP4) | `61.2 tok/s` | — | — | — | — | None |
| Tech2Wild E32 (vLLM) | `71.9 tok/s` | `76.1` | `62.9` | `73.6` | `73.7 / 74.6` | None |
| **`spark.cu v10-lossless`** *(EAGLE-3)* | **`131.1 tok/s`** | `136.6` | `127.7` | `153.7` | `148.6 / 169.9` | **None (`0 B`)** |
| **`spark.cu v10-crown`** *(EAGLE-3)* | **`137.6 tok/s`** | `137.6` | `139.2` | **`176.2`** | **`160.1`** / `155.2` | **None (`0 B`)** |
| **`spark.cu v10-turbo`** *(QTIP-2b+EoRA)* | **`144.1 tok/s`** | **`144.1`** | **`144.2`** | `168.0` | `164.5 / 157.6` | `10.31 GiB` W1 pack |

*(Note: Protocol 5's `varied-v1` prompts are 1,000–3,300 tokens long with `--no-global-sam`, whereas Tech2Wild's 10-category mix uses shorter 600-token prompts — both suites are reported separately above for apples-to-apples clarity.)*

---

## Reproducing Benchmarks & Unit Tests

```bash
# 1. Host & CUDA unit tests
make test_suffix_automaton && ./build/test_suffix_automaton
make test_spec_tree && ./build/test_spec_tree
make test_topk_equiv

# 2. Tech2Wild 10-Category & SparkDash C1..C32
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite tech2wild --levels 1
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite sparkdash --levels 1,4,8,16,32 --prefill-tokens 8192

# 3. 7/7 Production Parity Suite (OpenClaw usage, HTTP 400 overflow, Tool Calls, Think-Guard, Vision, 35K Needle)
python3 benchmarks/test_parity.py --base-url http://127.0.0.1:8080 --needle-tokens 35000
```

---

## Credits & Acknowledgments

- **Mistral AI** for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (hybrid GDP + DSA + 512-expert LatentMoE + MTP-3 + Pixtral Vision).
- **`tlwu`** for training and releasing the public `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` block-diffusion drafter.
- **Enntity (`SparkModelBench` / `sparkgov`)** & **Alex Ellis (`RigMark` / `RigMark Quality`)** for the open Ranked Protocol 5 benchmark suite.
- **[@Tech2Wild](https://x.com/Tech2Wild)** and **[@MiaAI_lab](https://x.com/MiaAI_lab)** for pioneering DGX Spark benchmarks.
- **Blackfrost Research** for `NemoChonk-Nano-95B-A7B-Preview-Derisked`.
- **EAGLE-3 / DFlash / HASS / QuIP# / QTIP / EoRA / FR-Spec / LExI** authors for foundational speculative decoding, quantization, and adaptive routing research.

## License

`spark.cu` engine source code is licensed under the **MIT License** ([LICENSE](LICENSE)). Model and drafter weights remain subject to their respective upstream licenses.
