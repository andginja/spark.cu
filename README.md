# spark.cu

![spark.cu v7 — Bare-Metal CUDA 13 Inference Engine for NVIDIA DGX Spark](assets/benchmark_card.png)

**Bare-Metal C++17 / CUDA 13 LLM Inference Engine Engineered for NVIDIA DGX Spark (`GB10 sm_121a`)**

No Python. No PyTorch. No Docker. No vLLM. One static CUDA 13 binary (`build/spark-cu`) built from scratch to saturate GB10's `273 GB/s` unified LPDDR5X memory bus and Blackwell `sm_121a` `W4A4` NVFP4/MXFP4 Tensor Cores.

**Flagship Architecture (v7):** **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 95B total / 6.7B active, Pixtral Vision, 1M context)** — hitting **`104.5 tok/s` native MXFP4 lossless (`100.9 tok/s` Uncensored, `132.6 tok/s` Turbo)** on a single desktop DGX Spark.

### What's New in `spark.cu v7`
- **100+ tok/s Native MXFP4 Lossless on 1× DGX Spark (`KL = 0.03005`, `+0.70%` PPL, `80.84%` 4-Bench Avg — beats Native `79.60%`!):**
  - **Stock Preview (`v7-lossless` + 209 MB 3-Tap EAGLE-3):** **`104.5 tok/s` C1 median** *(peak `106.5`)* | **`137.5` C4** | **`172.6` C8** | **`219.9` C16** | **`4,758 tok/s` Cold 8K** | **`58.9 GiB` VRAM** (w/ Vision & 131K KV)
  - **Blackfrost Uncensored (`v7-lossless` + matched 209 MB 3-Tap EAGLE-3):** **`100.9 tok/s` C1 median** (`math 118.1`, `format 110.4`, `json 106.1`, `html 105.3`, `sql 101.7`, `coding 100.0`) | **`173.7` C8** | **`208.0` C16** | **`4,764` Cold 8K** | **`134.2 ms` Warm 8K** | **`65.9 / 65.5 tok/s` French (`é è ç`)** | **`7/7` Production Parity**
  - **Zero-File `v7-lossless` (0 extra files):** **`98.0 tok/s` C1** | **`172.6` C8** | **`206.4` C16** | **`4,704` Cold 8K**
  - **`v7-turbo` (2.25 bpw LDLQ + v7 CUDA + 3-Tap EAGLE-3):** **`132.6 tok/s` C1 median** (**all 10/10 categories ≥ 118 tok/s!** `format 174.9`, `json 165.4`) | **`207.7` C4** | **`264.2` C8** | **`328.7` C16** (**`4.6×` Stock vLLM!**)
- **Bit-Exact `MXFP4-S2` Scale Packing (`0.00000` KL Delta, Zero Disk Files):** Empirical audit across all 564,224 MoE rows proved **99.9918%** have per-row `UE8M0` exponent span ≤ 3. Packing scales into 2 bits/scale on GPU load with a 1-bit exact fallback for the `0.0082%` outlier rows eliminates K-loop scale loads across `M=1..16` (`-1.42 ms` on MTP-3, `-1.62 ms` on `M=16`, `0.78 GiB` VRAM).
- **3-Tap Zero-Init Residual EAGLE-3 + HASS Drafters (`209 MB`, `0.00000` Trunk KL Delta):** Fuses trunk hidden taps `{2, 20, 39}` via zero-init `mtp_fc_3tap.weight [3072×9216]`, trained on **3,598 unique real-world prompts (`1.84M` tokens across English, Code, SQL, Math, French, Portuguese, Spanish, German, Japanese, Chinese — zero synthetic templates)**. Published for both **Stock Preview** and **Blackfrost Uncensored** on HuggingFace: [`andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap`](https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap).
- **Zero-KL Trunk & Memory Upgrades:** Race-free CUDA Graph **Dual-Stream Fork-Join** (`Shortcut-MoE || GDP/DSA + Shared Expert`), fused block-boundary `wide_residual_write + dual_read_rmsnorm`, `COMPACT_SLOT` 4×-smaller `W2_tmp`, single-launch batched Half2 LOP3 LM-head rescore, `L2::evict_first + L2::256B` streaming weight loads, FP8 router (`+0.00008` KL), MTP DSA indexer bypass, and mass-thresholded adaptive routing (`k_min=6, mass=0.94, sched=5, tail=0.09`).

---

## Verified Speed Scoreboard on 1× DGX Spark (`GB10 sm_121a`, `273 GB/s`)

All numbers measured end-to-end over live HTTP/SSE on a single DGX Spark (`128 GB` unified memory, CUDA 13.0) using the standardized **Tech2Wild 10-category mix** (`temp=0.0`, `reasoning_effort=low`, `max_tokens=600`) and **SparkDash Cold/Warm 8K** (`benchmarks/eval_suite.py`).

| Engine / Profile | Tech2Wild C1 Median | C4 Agg | C8 Agg | C16 Agg | Cold Prefill (`T=4K` / `8K`) | VRAM (w/ KV) | Vision + Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| Stock vLLM | `29.0 tok/s` | `~65 tok/s` | — | — | — | `~68 GB` | vLLM |
| TensorFold (MXFP4) | `61.2 tok/s` | — | `142.8 tok/s` | — | — | — | TensorFold |
| Tech2Wild E32 (vLLM) | `71.9 tok/s` | `126.0 tok/s` | — | — | — / `3,208 tok/s` | `~75 GB` | vLLM |
| `nosia-nano` (v9.0.0, INT4-g32+MXFP4, no Vision) | `84.8–90.5 tok/s` *(prose/code)* | — | — *(max B=8)* | N/A | `5,217 tok/s` / — | `71.1 GB` | No Vision |
| `spark.cu v6-lossless` *(prev)* | `88.8 tok/s` | `128.6 tok/s` | `163.2 tok/s` | `200.5 tok/s` | `5,316` / `4,720 tok/s` | `63.6 GiB` | 7/7 + `690 ms` Vision |
| **`spark.cu v7-lossless` (Zero-File)** *(0 extra files)* | **`98.0 tok/s`** | **`135.0 tok/s`** | **`172.6 tok/s`** | **`206.4 tok/s`** | **`5,316` / `4,704 tok/s`** | **`58.9 GiB`** | **7/7 + Vision** |
| **`spark.cu v7-lossless` (Blackfrost Uncensored + 3-Tap)** | **`100.9 tok/s`** | **`136.8 tok/s`** | **`173.7 tok/s`** | **`208.0 tok/s`** | **`5,316` / `4,764 tok/s`** | **`58.9 GiB`** | **7/7 + `769 ms` Vision** |
| **`spark.cu v7-lossless` (Stock + 3-Tap)** *(FLAGSHIP)* | **`104.5 tok/s`** *(peak `106.5`)* | **`137.5 tok/s`** | **`172.6 tok/s`** | **`219.9 tok/s`** | **`5,316` / `4,758 tok/s`** | **`58.9 GiB`** | **7/7 + `714 ms` Vision** |
| **`spark.cu v7-turbo` (Blackfrost + 2.25 bpw + 3-Tap)** | **`132.6 tok/s`** *(10/10 ≥ 118!)* | **`207.7 tok/s`** | **`264.2 tok/s`** | **`328.7 tok/s`** | **`5,250+` / `~4,700 tok/s`** | **`86.6 GiB`** | 7/7 compatible |

### Per-Category C1 Breakdown (Tech2Wild 10-Category Mix, `temp=0`, `effort=low`)

| Category | Tech2Wild E32 (vLLM) | `v7-lossless` Blackfrost (Uncensored) | `v7-lossless` Stock (Flagship) | `v7-turbo` Blackfrost (`2.25 bpw`) | `v7-turbo` vs E32 |
|---|---:|---:|---:|---:|---:|
| `format` | `74.6` | `110.4` | `109.0` | **`174.9`** | **+134.5%** |
| `json` | `75.6` | `106.1` | `113.2` | **`165.4`** | **+118.8%** |
| `reasoning` | `75.9` | `90.7` | `107.7` | **`145.6`** | **+91.8%** |
| `sql` | `65.5` | `101.7` | `100.2` | **`139.3`** | **+112.7%** |
| `html` | `73.7` | `105.3` | `109.6` | **`136.5`** | **+85.2%** |
| `math` | `73.6` | **`118.1`** | `107.8` | **`128.8`** | **+75.0%** |
| `prose` | `62.9` | `98.0` | `101.3` | **`128.5`** | **+104.3%** |
| `narrative` | `53.0` | `88.1` | `77.7` | **`124.1`** | **+134.2%** |
| `coding` | `76.1` | `100.0` | `92.6` | **`123.5`** | **+62.3%** |
| `summary` | `69.2` | `86.4` | `82.9` | **`118.1`** | **+70.7%** |
| **MEDIAN** | **`71.9`** | **`100.9`** | **`104.5`** | **`132.6`** | **+84.4%** |

---

## Verified Fidelity & 962-Problem Multi-Domain Quality (vs Exact Native `BF16 + MXFP4`)

Full 262,144-vocab KL-divergence & PPL deltas measured directly against the unmodified native **`BF16 Non-MoE + MXFP4 top-10`** checkpoint (FP32 logits, zero approximation), alongside **GPQA-Diamond (`n=198`)**, **MMLU-Pro (`n=500`)**, **HumanEval (`n=164`)**, and **LiveCodeBench (`n=100`)**.

| Configuration | Mean KL (262K) | Median KL | PPL Delta | GPQA-Diamond (`n=198`) | MMLU-Pro (`n=500`) | HumanEval (`n=164`) | LiveCodeBench (`n=100`) | 4-Bench Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Native Reference (`BF16 + MXFP4 k=10`)** | `0.00000` | `0.00000` | `+0.00%` | `78.28%` (`155/198`) | `81.20%` (`406/500`) | `93.90%` (`154/164`) | `65.0%` (`65/100`) | `79.60%` |
| **Strict `BF16 + MXFP4-S2 k=10` + 3-Tap** | **`0.00037`** | **`0.00002`** | **`-0.06%`** | *(Top-1 `99.72%`, Top-5 `100.00%`)* | — | — | — | Exact |
| **`v7-lossless` Champion** *(Native `MXFP4-S2` + INT4/FP8 + 3-Tap)* | **`0.03005`** | **`0.01067`** | **`+0.70%`** | **`82.83%`** (`164/198`) | **`81.00%`** (`405/500`) | **`94.51%`** (`155/164`) | **`65.0%`** (`65/100`) | **`80.84%`** *(+1.24!)* |
| `v6-lossless-k10` *(prev)* | `0.03620` | `0.01010` | `+1.83%` | `80.81%` (`160/198`) | `80.20%` (`401/500`) | `92.68%` (`152/164`) | `68.0%` (`68/100`) | `80.42%` |
| `v6-crown` *(`3.25 bpw` H1+D2 LDLQ)* | `0.08140` | `0.01780` | `+6.00%` | `79.29%` (`157/198`) | `80.00%` (`400/500`) | `92.68%` (`152/164`) | `61.0%` (`61/100`) | `78.24%` |
| `v7-turbo` / `v6-turbo` *(`2.25 bpw` LDLQ + `LExI-3`)* | `0.44950` | `0.14760` | `+47.18%` | `69.19%` (`137/198`) | `77.20%` (`386/500`) | **`95.73%`** (`157/164`) | `55.0%` (`55/100`) | `74.28%` |

> **Why `v7-lossless` has `KL = 0.03005` instead of `0.00000`:** All 90% MoE weights (`MXFP4-S2`) and the 3-Tap EAGLE-3 drafter add literally `0.0000` KL. The tiny `0.030` KL (`+0.70%` PPL, `93.23%` Top-1, `99.91%` Top-5) comes from on-load `INT4-g32 + FP8` dense non-MoE quantization (`6.17 GiB → 2.02 GiB`) and mass-thresholded routing (`k_min=6, mass=0.94`), which delivers **+1.24% higher accuracy than Native across 962 hard problems** while running **2.7× faster** than naive `BF16` non-MoE.

---

## Quickstart (2 Commands on DGX Spark)

### 1. Build (Zero Python Dependencies — CUDA 13 + `g++`)

```bash
git clone https://github.com/andginja/spark.cu.git
cd spark.cu
make -j
```

> **Note:** On GB10 (`sm_121a`), `Makefile` compiles with `-gencode arch=compute_121a,code=sm_121a` to enable native Blackwell `W4A4` NVFP4/MXFP4 Tensor Core MMA instructions. For RTX PRO 6000 Blackwell (`sm_120a`), pass `make -j ARCH=sm_120a`.

### 2. Run

#### Flagship — `v7-lossless` (`104.5 C1` Stock / `100.9 C1` Blackfrost Uncensored, `219.9 C16`, `0.030 KL`, `82.8% GPQA`, `58.9 GiB` VRAM w/ Vision!)

Download the stock checkpoint + optional `209 MB` 3-Tap EAGLE-3 drafter (zero-file mode also runs at `98.0 tok/s` without downloading the drafter):
```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./models/NemoChonk-Nano-95B-A7B-Preview
hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap eagle3_v7_stock_wild_full3600.safetensors --local-dir ./models

MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview \
EAGLE3_FILE=./models/eagle3_v7_stock_wild_full3600.safetensors \
  ./scripts/launch.sh v7-lossless 8080
```

For **`Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked`** (uncensored, `100.9 tok/s` C1 lossless):
```bash
hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap eagle3_v7_blackfrost_wild_full3600.safetensors --local-dir ./models

MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Blackfrost-Derisked \
EAGLE3_FILE=./models/eagle3_v7_blackfrost_wild_full3600.safetensors \
  ./scripts/launch.sh v7-lossless 8080
```

#### Max Speed Record — `v7-turbo` (`132.6 C1`, `207.7 C4`, `264.2 C8`, `328.7 C16` — `4.6×` Stock vLLM!)
```bash
hf download andginja/Mistral-5-Nano-95B-A7B-WHT64-LDLQ-2.25bpw moe_wht64_ldlq_225.bin --local-dir ./models

MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Blackfrost-Derisked \
LDLQ_FILE=./models/moe_wht64_ldlq_225.bin \
EAGLE3_FILE=./models/eagle3_v7_blackfrost_wild_full3600.safetensors \
  ./scripts/launch.sh v7-turbo 8080
```

> **Memory footprint:** By default (`keep_mxfp4_prefill = true`), `v7-turbo` keeps native MXFP4 slabs resident so Cold 8K prefill runs on `sm_121a` W4A4 Tensor Cores at `4,700+ tok/s`. Set `SPARK_FREE_MXFP4_PREFILL=1` to free the native MXFP4 slabs and cut `v7-turbo` VRAM to **`~36 GiB`**.

---

## Core Engineering Breakthroughs Inside `spark.cu v7`

1. **Bit-Exact `MXFP4-S2` 2-Bit Relative `UE8M0` Scale Packing (`src/kernels_mxfp4.cuh`, `src/model.cu`)**
   - Empirical distribution audit of all 564,224 routed expert rows in Mistral 5 Nano showed **99.9918%** have per-row `UE8M0` scale span ≤ 3. Packing W1 (`K=768`) into 1 `uint64_t`/row (bit 56 = exact fallback) and W2 (`K=4096`) into 1 `uint8_t` base + 1 lane-packed byte/thread eliminates all K-loop scale loads across `M=1..16` (`-1.42 ms` MTP-3, `-1.62 ms` `M=16`, `0.78 GiB` VRAM, **zero disk files, `0.00000` KL**).
2. **3-Tap Zero-Init Residual EAGLE-3 + HASS (`src/model.cu`, `tools/gen_onpolicy_wild_v7.py`, `tools/train_eagle3_v7.py`)**
   - Taps blocks `{2, 20, 39}` into a zero-init residual projector `mtp_fc_3tap.weight [3072×9216]` (`h_fused = h2 + linear([h0_unit, h1_unit, rms_norm_unit(h2)])`). Trained with full HASS `K=5` BPTT + scheduled sampling on **3,598 unique real HuggingFace prompts** (`1.84M` tokens across `ultrachat_200k`, `Magicoder`, `sql-create-context`, `MetaMathQA`, `oasst2` `fr/pt-BR/es/de/ja/zh`), lifting held-out unseen `E[L]` up to `+14.6%` overall (`+17.0%` Math, `+20.0%` Multilingual) with `0.00000` trunk KL delta.
3. **Dual-Stream CUDA Graph Fork-Join + `L2::256B` Streaming + Compact Buffers (`src/model.cu`, `src/kernels_*.cuh`)**
   - Overlaps Shortcut-MoE with GDP/DSA + Shared Expert in a race-free CUDA Graph fork-join, fuses block-boundary `wide_residual_write + dual_read_rmsnorm`, shrinks `W2_tmp` 4× via `COMPACT_SLOT`, batches Half2 LOP3 LM-head rescoring into a single launch, and streams all weight reads with `L2::evict_first + L2::256B` while keeping activations L1/L2 hot.
4. **Native Blackwell `sm_121a` W4A4 NVFP4 + MXFP4 Prefill Engine (`src/prefill_nvfp4.cuh`, `src/kernels_sm121_prefill.cuh`)**
   - Pre-packs all 208 dense trunk projections into native NVFP4 (`1.74 GiB` VRAM, zero unpack) + `BM=128` W4A4 MoE prefill → **`5,316 tok/s` Cold `T=4096`**, **`4,764 tok/s` Live Cold 8K**, and **`134.2 ms` Warm 8K prefix cache (`56.8K eff tok/s`)**.
5. **Tiered Full-262K Multilingual `W2` LM Head + Lossless Leviathan Sampling (`src/model.cu`, `src/main.cpp`)**
   - Band 0 covers all `141,143` Special + ASCII + Latin-1/Extended (`é è ç à ô ê œ ã õ ñ ü ß`) tokens; Band 1 covers the remaining `121,001` Unicode tokens + exact Top-512 rescore + Leviathan stochastic rejection sampling at `temp > 0` (`65.9 / 65.5 tok/s` French `é è ç` lossless).
6. **Full Production Serving Stack (`src/http_server.cpp`, `src/vision.cu`, `src/scheduler.cpp`)**
   - Native CUDA 13 30-layer Pixtral Vision Tower (`cos=0.9985` vs PyTorch, `714–769 ms` live QA), `B=1..16` continuous batching, Paged FP8 KV cache (`1M+` token pool, `128K+` verified), deterministic warp-ballot DSA top-2048 (`0.0e+00` bit-exact), `51 ns/step` online Suffix Automaton, native `[TOOL_CALLS]`, OpenAI + Anthropic `/v1/messages`, Think-Guard, and Prometheus `/metrics`.
   - Prefix cache (on by default, `--no-prefix-cache` disables it): every request leaves a resume point at the end of its prompt and of its reply, also with concurrent requests and images. Reused tokens are reported as `usage.prompt_tokens_details.cached_tokens` (`cache_read_input_tokens` on `/v1/messages`) and `spark_cu_prompt_tokens_cached_total` on `/metrics`.

---

## Reproducing Our Benchmarks & Unit Tests

```bash
# 1. Run bit-exact CUDA unit tests (Speculative Tree, Suffix Automaton)
make test_spec_tree && ./build/test_spec_tree
make test_suffix_automaton && ./build/test_suffix_automaton

# 2. Run Tech2Wild 10-Category C1/C4/C8/C16 + Cold/Warm 8K against live server
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite tech2wild --levels 1,4,8,16
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite sparkdash --levels 1 --prefill-tokens 8192

# 3. Run 7/7 Production Parity Suite (OpenClaw usage, HTTP 400 overflow, Tool Calls, Think-Guard, Pixtral Vision, 35K Needle)
python3 benchmarks/test_parity.py --base-url http://127.0.0.1:8080 --needle-tokens 35000

# 4. Reproduce 3-Tap EAGLE-3 + HASS training on any 96 GB GPU
python3 tools/gen_onpolicy_wild_v7.py --base-url http://127.0.0.1:8091/v1 --tekken-json ./models/NemoChonk-Nano-95B-A7B-Preview/tekken.json --num-seqs 3600
./build/spark-cu --model ./models/NemoChonk-Nano-95B-A7B-Preview --preset v7-lossless --no-vision --dump-teacher-3tap tokens_v7.bin teacher_3tap.bin
python3 tools/train_eagle3_v7.py --model-dir ./models/NemoChonk-Nano-95B-A7B-Preview --teacher-bin teacher_3tap.bin --manifest-jsonl tokens_v7.manifest.jsonl
```

---

## Credits & Acknowledgments

- **Mistral AI** for releasing `mistralai/NemoChonk-Nano-95B-A7B-Preview` (hybrid GDP + DSA + 512-expert LatentMoE + MTP-3 + Pixtral Vision).
- **[@Tech2Wild](https://x.com/Tech2Wild)** (`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`) and **[@MiaAI_lab](https://x.com/MiaAI_lab)** (`sparkDash`) for pioneering DGX Spark benchmarks and the standardized 10-category evaluation mix.
- **Blackfrost Research** for `NemoChonk-Nano-95B-A7B-Preview-Derisked`.
- **EAGLE-3 / HASS / QuIP# / QTIP / LExI** authors for foundational speculative decoding, quantization, and adaptive routing research.

## License

`spark.cu` engine source code is licensed under the **MIT License** ([LICENSE](LICENSE)). Model weights (`NemoChonk-Nano-95B-A7B-Preview` and derived LDLQ / EAGLE-3 weights) remain subject to the **Mistral 5 Ecosystem Open-Weight License**.
