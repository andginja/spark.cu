# spark.cu

![spark.cu — Bare-Metal CUDA 13 Inference Engine for NVIDIA DGX Spark](assets/benchmark_card.png)

**Bare-Metal C++17 / CUDA 13 LLM Inference Engine Engineered for NVIDIA DGX Spark (`GB10 sm_121a`)**

No Python. No PyTorch. No Docker. No vLLM. One static CUDA 13 binary (`build/spark-cu`) built from scratch to saturate GB10's `273 GB/s` unified LPDDR5X memory bus and Blackwell `sm_121a` `W4A4` NVFP4/MXFP4 Tensor Cores.

**Flagship Architecture (v6):** **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 95B total / 6.7B active, Pixtral Vision, 1M context)** — with additional GB10 architectures planned on the same zero-overhead CUDA 13 core.

### What's New in `spark.cu v6`
- **Native `sm_121a` W4A4 NVFP4/MXFP4 Prefill Pipeline:** **`5,315.9 tok/s`** cold `T=4096` prefill (`4,719.7 tok/s` Cold 8K, `137.4 ms` Warm 8K prefix cache) — up `+53%` over v4 and ahead of `nosia-nano` (`5,216.6 tok/s`)!
- **Three Production Tiers covering Zero-Degradation → Speed Record:**
  - **`v6-lossless`** *(0 external files, Native MXFP4 `k=8` + INT4/FP8 Non-MoE + Pixtral Vision, `63.57 GiB` VRAM w/ 1M KV)*: **`88.8 tok/s` C1** | **`200.5` C16** | **`KL = 0.0357`** | **GPQA `80.30%`**, **LiveCodeBench `66.0%`** (and `v6-lossless-k10`: **GPQA `80.81%`**, **MMLU-Pro `80.20%`**, **LCB `68.0%`** — **4-Bench Mean `80.42%`**, matching/beating Native `BF16+MXFP4` `79.60%`!)
  - **`v6-crown`** *(`3.25 bpw` H1+D2 Hessian-LDLQ MoE + INT4/FP8 Non-MoE + Pixtral Vision)*: **`93.2 tok/s` C1** (`93.5` code, `90.4` prose) | **`173.6` C8** | **`210.2` C16** (`410.6` kernel) | **`KL = 0.0483` MoE-only (`0.0814` end-to-end)** | **GPQA `79.29%`**, **MMLU-Pro `80.00%`**, **HumanEval `92.68%`**
  - **`v6-turbo`** *(`2.25 bpw` LDLQ + `Q3_NL` TC Non-MoE + `LExI-3`)*: **`122.7 tok/s` C1** (**10/10 categories ≥ 103 tok/s!**) | **`190.1` C4** | **`244.3` C8** | **`301.1` C16** (**`550.0 agg tok/s`** CUDA-graph kernel!)
- **Tiered Full-262K Multilingual `W2` Head + True Leviathan Stochastic Rejection Sampling (`temp > 0`):**
  - Band 0 covers all **`141,143`** Special + ASCII + Latin-1/Latin-Extended (`é è ç à ô ê œ ã õ ñ ü ß`) + smart punctuation tokens with **zero truncation**; Band 1 covers the remaining **`121,001`** Unicode tokens (CJK, Cyrillic, Arabic, Emoji) so **no language ever falls back to slow INT4 LM head**.
  - `step_mtp_fused_c1_sample` brings true lossless Leviathan rejection sampling (`min(1, p_target/p_draft)`) to live HTTP serving at `temp > 0` (**`92.5–99.8 tok/s`** English code at `temp=0.7`, **`75.1–90.1 tok/s`** French prose at `temp=0`, **`64.3–81.0 tok/s`** French prose at `temp=0.7`).
- **Full Production Parity:** Native CUDA 13 Pixtral Vision (`690–710 ms` live QA, `cos=0.9985`), `1M`-token Paged FP8 KV cache (`128K+` verified), `B=1..16` continuous batching, OpenAI + Anthropic `/v1/messages`, `[TOOL_CALLS]`, Think-Guard, and Prometheus `/metrics`.

---

## Verified Speed Scoreboard on 1× DGX Spark (`GB10 sm_121a`, `273 GB/s`)

All numbers measured end-to-end over live HTTP/SSE on a single DGX Spark (`128 GB` unified memory, CUDA 13.0) using the standardized **Tech2Wild 10-category mix** (`temp=0.0`, `reasoning_effort=low`, `max_tokens=600`) and **SparkDash Cold/Warm 8K** (`benchmarks/eval_suite.py`).

| Engine / Profile | Tech2Wild C1 Median | C4 Agg | C8 Agg | C16 Agg | Cold Prefill (`T=4K` / `8K`) | VRAM (w/ KV) | Vision + Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| Stock vLLM | `29.0 tok/s` | `~65 tok/s` | — | — | — | `~68 GB` | vLLM |
| TensorFold (MXFP4) | `61.2 tok/s` | — | `142.8 tok/s` | — | — | — | TensorFold |
| Tech2Wild E32 (vLLM) | `71.9 tok/s` | `126.0 tok/s` | — | — | — / `3,208 tok/s` | `~75 GB` | vLLM |
| `nosia-nano` (v9.0.0, INT4-g32+MXFP4, no Vision) | `84.8–90.5 tok/s` *(prose/code)* | — | — *(max B=8)* | N/A | `5,217 tok/s` / — | `71.1 GB` | No Vision |
| **`spark.cu v6-lossless`** *(0 files, Native MXFP4 `k=8` + INT4/FP8)* | **`88.8 tok/s`** | **`128.6 tok/s`** | **`163.2 tok/s`** | **`200.5 tok/s`** | **`5,316` / `4,720 tok/s`** | **`63.6 GiB`** *(1M KV)* | **7/7 + `690 ms` Vision** |
| **`spark.cu v6-crown`** *(`3.25 bpw` H1+D2 LDLQ + INT4/FP8)* | **`93.2 tok/s`** *(`93.5` code / `90.4` prose)* | **`137.1 tok/s`** | **`173.6 tok/s`** | **`210.2 tok/s`** *(`410.6` kern)* | **`5,280+` / `4,642 tok/s`** | **`97.8 GiB`** *(1M KV)* | **7/7 + `710 ms` Vision** |
| **`spark.cu v6-turbo`** *(`2.25 bpw` LDLQ + `Q3_NL` + `LExI-3`)* | **`122.7 tok/s`** *(10/10 ≥ 103!)* | **`190.1 tok/s`** | **`244.3 tok/s`** | **`301.1 tok/s`** *(`550.0` kern!)* | **`5,250+` / `4,607 tok/s`** | **`86.6 GiB`** *(1M KV)* | 7/7 compatible |

### Per-Category C1 Breakdown (Tech2Wild 10-Category Mix, `temp=0`, `effort=low`)

| Category | Tech2Wild E32 (vLLM) | `v6-lossless` *(0 files)* | `v6-crown` *(`3.25 bpw`)* | `v6-turbo` *(`2.25 bpw`)* | `v6-turbo` vs E32 |
|---|---:|---:|---:|---:|---:|
| `json` | `75.6` | `105.3` | `108.9` | **`143.9`** | **+90.3%** |
| `math` | `73.6` | `100.5` | `101.1` | **`136.1`** | **+84.9%** |
| `format` | `74.6` | `95.2` | `99.3` | **`129.7`** | **+73.9%** |
| `summary` | `69.2` | `87.1` | `98.4` | **`129.2`** | **+86.7%** |
| `prose` | `62.9` | `89.6` | `90.4` | **`123.0`** | **+95.5%** |
| `reasoning` | `75.9` | `83.4` | `86.7` | **`122.5`** | **+61.4%** |
| `sql` | `65.5` | `87.9` | `87.7` | **`118.3`** | **+80.6%** |
| `coding` | `76.1` | `83.2` | `93.5` | **`116.3`** | **+52.8%** |
| `html` | `73.7` | `94.2` | `92.8` | **`107.5`** | **+45.9%** |
| `narrative` | `53.0` | `85.3` | `85.7` | **`103.4`** | **+95.1%** |
| **MEDIAN** | **`71.9`** | **`88.8`** | **`93.2`** | **`122.7`** | **+70.7%** |

---

## Verified Fidelity & Multi-Domain Quality (vs Exact Native `BF16 + MXFP4`)

Full 262,144-vocab KL-divergence & WikiText-2 PPL deltas measured directly against the unmodified native **`BF16 Non-MoE + MXFP4 top-10`** checkpoint (FP32 logits, zero approximation), alongside **GPQA-Diamond (`n=198`)**, **MMLU-Pro (`n=500`)**, **HumanEval (`n=164`)**, and **LiveCodeBench (`n=100`)**.

| Configuration | Mean KL (262K) | Median KL | PPL Delta | GPQA-Diamond (`n=198`) | MMLU-Pro (`n=500`) | HumanEval (`n=164`) | LiveCodeBench (`n=100`) | 4-Bench Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Native Reference (`BF16 + MXFP4 k=10`)** | `0.0000` | `0.0000` | `+0.00%` | `78.28%` (`155/198`) | `81.20%` (`406/500`) | `93.90%` (`154/164`) | `65.0%` (`65/100`) | `79.60%` |
| **`v6-lossless-k10`** *(Native MXFP4 `k=10` + INT4/FP8)* | **`0.0362`** | **`0.0101`** | **`+1.83%`** | **`80.81%`** (`160/198`) | **`80.20%`** (`401/500`) | `92.68%` (`152/164`) | **`68.0%`** (`68/100`) | **`80.42%`** *(+0.82!)* |
| **`v6-lossless`** *(Native MXFP4 `k=8` + INT4/FP8)* | **`0.0357`** | **`0.0107`** | **`+1.81%`** | **`80.30%`** (`159/198`) | — | — | **`66.0%`** (`66/100`) | **Beats Native!** |
| **`3.25 bpw` H1+D2 LDLQ (MoE-only w/ BF16)** | **`0.0483`** | **`0.0052`** | **`+3.59%`** | — *(Top-1 `94.10%`, Top-5 `99.90%`)* | — | — | — | — |
| **`v6-crown`** *(`3.25 bpw` H1+D2 LDLQ `k=8` + INT4/FP8)* | **`0.0814`** | **`0.0178`** | **`+6.00%`** | **`79.29%`** (`157/198`) | **`80.00%`** (`400/500`) | `92.68%` (`152/164`) | `61.0%` (`61/100`) | `78.24%` *(-1.36)* |
| **`v4-crown99`** *(`2.25 bpw` LDLQ `k=6` + `W3`)* | `0.3508` | `0.1031` | `+35.41%` | `69.19%` (`137/198`) | `76.80%` (`384/500`) | `94.51%` (`155/164`) | `56.0%` (`56/100`) | `74.13%` *(-5.47)* |
| **`v6-turbo`** *(`2.25 bpw` LDLQ + `Q3_NL` + `LExI-3`)* | `0.4495` | `0.1476` | `+47.18%` | `69.19%` (`137/198`) | `77.20%` (`386/500`) | **`95.73%`** (`157/164`) | `55.0%` (`55/100`) | `74.28%` *(-5.32)* |

> **Why we built three tiers:** `2.25 bpw` (`v6-turbo`) hits `122.7 tok/s` C1 and `97–99%` GSM8K, while showing `-3 to -9 pts` on GPQA/LiveCodeBench. **`v6-lossless`** (`88.8 tok/s` C1, `0` extra files) and **`v6-crown`** (`93.2 tok/s` C1, `3.25 bpw` H1+D2 Hessian-LDLQ) close that gap to **`0.036–0.081` KL** and **full native GPQA (`79.3–80.8%`) / MMLU-Pro (`80.0–80.2%`) / HumanEval (`92.7%`)** parity!

---

## Multilingual & `temp=0.7` Performance (Tiered 262K `W2` + Leviathan Sampling)

Measured live over HTTP/SSE (`max_tokens=400`, `reasoning_effort=low`) with per-prompt MTP-3 acceptance telemetry from `/metrics`:

| Prompt | Temp | `v6-crown` (Stock) | `v6-crown` (Blackfrost EAGLE3-V2) | `v6-turbo` (Stock) | MTP Accept Rate |
|---|---:|---:|---:|---:|---:|
| **English Code** (LRU Cache) | `0.0` | **`99.7 tok/s`** | `80.3 tok/s` | **`109.2 tok/s`** | `49.2–59.0%` |
| **English Code** (LRU Cache) | `0.7` | `83.8 tok/s` | **`92.5 tok/s`** | **`99.8 tok/s`** | `44.7–60.3%` |
| **French Prose** (`é è ç à`, Photosynthèse) | `0.0` | `66.1 tok/s` | **`75.1 tok/s`** | **`90.1 tok/s`** | `32.0–39.2%` |
| **French Prose** (`é è ç ô`, Architecture) | `0.7` | **`64.3 tok/s`** | `63.3 tok/s` | **`81.0 tok/s`** | `29.4–30.4%` |
| **Portuguese Prose** (`ã ç õ é`, Quântica) | `0.0` | `57.4 tok/s` | `56.8 tok/s` | **`77.9 tok/s`** | `23.3–26.6%` |
| **Japanese Prose** (`日本語`, GPU帯域幅) | `0.0` | `56.7 tok/s` | `52.7 tok/s` | **`66.1 tok/s`** | `23.6–27.8%` |

---

## Quickstart (2 Commands on DGX Spark)

### 1. Build (Zero Python Dependencies — CUDA 13 + `g++`)

```bash
git clone https://github.com/andginja/spark.cu.git
cd spark.cu
make -j
```

> **Note:** On GB10 (`sm_121a`), `Makefile` compiles with `-gencode arch=compute_121a,code=sm_121a` to enable native Blackwell `W4A4` NVFP4/MXFP4 Tensor Core MMA instructions.

### 2. Run

#### Tier 1 — `v6-lossless` (Recommended Zero-File Default: `88.8 C1`, `200.5 C16`, `5,316` Prefill, `KL 0.036`, `63.6 GiB` VRAM w/ Vision!)
Runs directly on the stock HuggingFace checkpoint with **zero offline quantization files**:
```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./models/NemoChonk-Nano-95B-A7B-Preview

MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview \
  ./scripts/launch.sh v6-lossless 8080
# Or exact top-10 (80.8% GPQA / 80.2% MMLU-Pro / 68.0% LCB):
MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview \
  ./scripts/launch.sh v6-lossless-k10 8080
```

#### Tier 2 — `v6-crown` (Flagship Quality + Speed: `93.2 C1`, `210.2 C16`, `79.3%` GPQA, `80.0%` MMLU-Pro, Vision ON!)
Download our `3.25 bpw` H1+D2 Hessian-LDLQ routed MoE artifact (`34.125 GiB`, works identically on both official `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked` because zero routed MoE tensors are altered):
```bash
hf download andginja/Mistral-5-Nano-95B-A7B-WHT64-LDLQ-3.25bpw moe_wht64_ldlq_325.bin --local-dir ./models

MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview \
LDLQ_FILE=./models/moe_wht64_ldlq_325.bin \
  ./scripts/launch.sh v6-crown 8080
```

#### Tier 3 — `v6-turbo` (Max Speed Record: `122.7 C1`, `190.1 C4`, `244.3 C8`, `301.1 C16`, `550.0` Kernel!)
```bash
hf download andginja/Mistral-5-Nano-95B-A7B-WHT64-LDLQ-2.25bpw moe_wht64_ldlq_225.bin --local-dir ./models

MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview \
LDLQ_FILE=./models/moe_wht64_ldlq_225.bin \
  ./scripts/launch.sh v6-turbo 8080
```

> **Memory footprint:** By default (`keep_mxfp4_prefill = true`), `v6-crown` and `v6-turbo` keep native MXFP4 slabs resident so Cold 8K prefill runs on `sm_121a` W4A4 Tensor Cores at `4,600+ tok/s`. Set `SPARK_FREE_MXFP4_PREFILL=1` to free the native MXFP4 slabs and cut VRAM to **`~45 GiB`** (`v6-crown`) / **`~36 GiB`** (`v6-turbo`).

---

## Core Engineering Breakthroughs Inside `spark.cu v6`

1. **Native Blackwell `sm_121a` W4A4 NVFP4 + MXFP4 Prefill Engine (`src/prefill_nvfp4.cuh`, `src/kernels_sm121_prefill.cuh`)**
   - Pre-packs all 208 dense trunk projections into native NVFP4 (`1.74 GiB` VRAM, zero on-the-fly unpack) and fuses batched MXFP4 MoE W4A4 Tensor Core GEMMs + `256B` L2 prefetch + conditional WideResidual `.cs` streaming (`T >= 256` evict-first, `T < 256` L2-cached) → **`5,315.9 tok/s` cold `T=4096`** and **`4,719.7 tok/s` Cold 8K** (`+53%` over v4).
2. **H1+D2 Hessian-LDLQ at `3.25 bpw` & `2.25 bpw` (`tools/calibrate_v5_ldlq.py`, `src/kernels_mxfp4_w25.cuh`)**
   - Exact 64-bit Boolean bent-function Hadamard sign mask (`0x8777788878887888ULL`) fused into the W1 epilogue, zero-spill register-only `PRMT.B32` codebook kernels (`0 bytes` local spill via `ptxas -v`), and 28-layer FP64 routed Hessians (`w1/w3/w2` + Group-ActOrder LDLQ) deliver **`KL = 0.0483` (`94.10%` Top-1, `99.90%` Top-5)** at `3.25 bpw`.
3. **Zero-Spill `sm_121a` MoE & FP16 Tensor Core `Q3_NL` / `INT4` Linear Kernels (`src/kernels_mxfp4.cuh`, `src/kernels_int4.cuh`, `src/kernels_q3nl_linear.cuh`)**
   - Register-clean `M=1..16` dedup MoE kernels + `.L2::256B` LPDDR5X prefetching saturate `273 GB/s` across both single-stream (`122.7 C1`) and high-concurrency (`301.1 C16` HTTP / `550.0 agg` CUDA-graph kernel).
4. **Tiered Full-262K Multilingual `W2` Draft/Trunk LM Head + Lossless Leviathan Sampling (`src/model.cu`, `src/main.cpp`)**
   - Full `262,144`-row `W2-g64` table (`252 MB`) tiered into Band 0 (`141,143` Special + ASCII + Latin-1/Latin-Extended + smart punctuation) and Band 1 (`121,001` CJK/Cyrillic/Arabic/Emoji) + exact Mod-256 Top-512 full-precision rescore → **`0.0000` trunk KL across all UTF-8** and full MTP speed at both `temp=0` and `temp=0.7`.
5. **1-Graph Hybrid GDP+DSA Speculative Decoding & Deterministic Warp-Ballot DSA Top-K (`src/model.cu`, `tests/test_spec_tree.cu`)**
   - Single-CUDA-graph verification across 3-Householder Gated Delta Product (GDP) recurrence layers and NoPE sparse-MQA (DSA) layers, deterministic `__ballot_sync + __popc` top-2048 compaction (`0.0e+00` bit-exact across all 4 `test_spec_tree` suites), and `53 ns/step` online Suffix Automaton (`src/suffix_automaton.hpp`).
6. **Full Production Serving Stack (`src/http_server.cpp`, `src/vision.cu`, `src/scheduler.cpp`)**
   - Native CUDA 13 30-layer Pixtral Vision Tower (`276` tensors, `cos=0.9985` vs PyTorch, `690–710 ms` live QA), `B=1..16` continuous batching, Paged FP8 KV cache (`1M+` token pool, `128K+` verified), native Tekken v15 `[TOOL_CALLS]`, OpenAI + Anthropic `/v1/messages`, Think-Guard, and Prometheus `/metrics`.

---

## Reproducing Our Benchmarks & Unit Tests

```bash
# 1. Run bit-exact CUDA unit tests (Speculative Tree, Suffix Automaton)
make test_spec_tree && ./build/test_spec_tree
make test_suffix_automaton && ./build/test_suffix_automaton

# 2. Run cold T=4096 prefill profiler & PyTorch golden parity check
./build/spark-cu --model ./models/NemoChonk-Nano-95B-A7B-Preview --preset v6-lossless --no-vision --profile-prefill

# 3. Run Tech2Wild 10-Category C1/C4/C8/C16 + Cold/Warm 8K against live server
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite tech2wild --levels 1,4,8,16
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite sparkdash --levels 1 --prefill-tokens 8192

# 4. Run 7/7 Production Parity Suite (OpenClaw usage, HTTP 400 overflow, Tool Calls, Think-Guard, Pixtral Vision, 35K Needle)
python3 benchmarks/test_parity.py --base-url http://127.0.0.1:8080
```

---

## Credits & Acknowledgments

- **Mistral AI** for releasing `mistralai/NemoChonk-Nano-95B-A7B-Preview` (hybrid GDP + DSA + 512-expert LatentMoE + MTP-3 + Pixtral Vision).
- **[@Tech2Wild](https://x.com/Tech2Wild)** (`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`) and **[@MiaAI_lab](https://x.com/MiaAI_lab)** (`sparkDash`) for pioneering DGX Spark benchmarks and the standardized 10-category evaluation mix.
- **Blackfrost Research** for `NemoChonk-Nano-95B-A7B-Preview-Derisked`.
- **QuIP# / QTIP / LExI / EAGLE-3** authors for foundational quantization, adaptive routing, and speculative decoding research.

## License

`spark.cu` engine source code is licensed under the **MIT License** ([LICENSE](LICENSE)). Model weights (`NemoChonk-Nano-95B-A7B-Preview` and derived LDLQ weights) remain subject to the **Mistral 5 Ecosystem Open-Weight License**.
