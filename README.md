# spark.cu

![spark.cu — Bare-Metal CUDA 13 Inference Engine for NVIDIA DGX Spark](assets/benchmark_card.png)

**Bare-Metal C++17 / CUDA 13 LLM Inference Engine Engineered for NVIDIA DGX Spark (`GB10 sm_121a`)**

No Python. No PyTorch. No Docker. No vLLM. One static CUDA 13 binary (`build/spark-cu`) built from scratch to saturate GB10's `273 GB/s` unified LPDDR5X memory bus.

**Flagship Architecture (v1):** **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 95B total / 6.7B active, Pixtral Vision, 1M context)** — with additional GB10 architectures (Qwen 4, DeepSeek V4.1, Mistral 5 Flash) planned on the same zero-overhead CUDA 13 core.

- **Up to `109.9 tok/s` single-user decode** (`+52.9%` vs best vLLM recipe, **`3.8×`** stock vLLM)
- **`107.6 tok/s` C1 at `99/100 (99.0%)` GSM8K-100** — matching exact full-precision FP8/MXFP4 accuracy via custom **`2.25 bpw` Bent-Hadamard Group-ActOrder Hessian-LDLQ**
- **Up to `299.4 agg tok/s` at C16** (`164.8` @ C4, `218.9` @ C8; **`482.1 agg tok/s`** CUDA-graph kernel)
- **`3,472 tok/s` Cold 8K prefill** & **`121.9 ms` Warm 8K prefix cache** (`62,628 eff tok/s`)
- **Native CUDA 13 Pixtral Vision** (`633 ms` live multimodal QA, `cos=0.9985` vs PyTorch)
- **Live `128K` (`138,841`-token) Needle-in-a-Haystack verified** + full OpenAI & Anthropic API parity (`[TOOL_CALLS]`, `stream_options.include_usage`, `reasoning_effort`, Think-Guard, Prometheus `/metrics`)

---

## Verified Scoreboard on 1× DGX Spark (`GB10 sm_121a`, `273 GB/s`)

All numbers measured end-to-end over live HTTP/SSE on a single DGX Spark (`128 GB` unified memory, CUDA 13.0) using the standardized **Tech2Wild 10-category mix** (`temp=0.0`, `reasoning_effort=low`, `max_tokens=600`), **SparkDash Cold/Warm 8K**, and **`openai/gsm8k` first-100 test split** (`benchmarks/eval_suite.py`).

| Engine / Profile | Tech2Wild C1 Median | C4 Agg | C8 Agg | C16 Agg | Cold 8K / Warm 8K | Native Spark GSM8K-100 | Vision + Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| Stock vLLM | `29.0 tok/s` | `~65 tok/s` | — | — | — | `~97%` | vLLM |
| Mia vLLM WIP | `56.0 tok/s` | `124.1 tok/s` | — | — | — | — | vLLM |
| Tech2Wild E32 (vLLM) | `71.9 tok/s` | `126.0 tok/s` | — | — | `3,208 tok/s` / — | `48/50 (96.0%)` | vLLM |
| **`spark.cu-zerofile`** *(0 extra files, on-GPU `Q3_NL 3.25 bpw`)* | `96.4–97.7 tok/s` | `147.1 tok/s` | `185.2 tok/s` | `240.2 tok/s` | `3,424` / `135.7 ms` | `49/50` (`99/100` RTX6K) | **7/7 + 128K Needle** |
| **`spark.cu-crown99`** *(Recommended Default: `W3-g32` + `2.25 bpw` LDLQ + `k=6` + `BF16 MTP`)* | **`103.7–107.6 tok/s`** | **`150.4 tok/s`** | **`201.0 tok/s`** | **`263.1 tok/s`** | **`3,472` / `121.9 ms`** | **`99/100 (99.0%)`** *(FP8 parity!)* | **7/7 + `633 ms` Vision** |
| **`spark.cu-lexi3`** *(`W3-g32` + `2.25 bpw` LDLQ + `LExI-3`)* | **`106.2 tok/s`** *(9/10 cats ≥105)* | **`159.0 tok/s`** | **`207.5 tok/s`** | — | `3,472` / `121.9 ms` | **`98/100 (98.0%)`** | 7/7 compatible |
| **`spark.cu-turbo`** *(Max Speed: `Q3_NL` TC + `2.25 bpw` LDLQ + `LExI-3`)* | **`109.9 tok/s`** *(+52.9% vs E32!)* | **`164.8 tok/s`** | **`218.9 tok/s`** | **`299.4 tok/s`** *(`482.1` kern!)* | `3,472` / `121.9 ms` | **`97/100 (97.0%)`** *(+1 pt vs E32)* | 7/7 compatible |

### Per-Category C1 Breakdown (Tech2Wild 10-Category Mix, `temp=0`, `effort=low`)

| Category | Tech2Wild E32 (vLLM) | `v4-crown99` (`99/100` GSM8K) | `v4-turbo` (`97/100` GSM8K) | Speedup vs E32 |
|---|---:|---:|---:|---:|
| `format` | `74.6` | **`129.9–131.6`** | **`141.1`** | **+89.1%** |
| `json` | `75.6` | **`123.4–123.6`** | **`128.7`** | **+70.2%** |
| `math` | `73.6` | **`119.5–120.1`** | **`114.8`** | **+63.2%** |
| `reasoning` | `75.9` | **`99.4–104.3`** | **`114.2`** | **+50.5%** |
| `coding` | `76.1` | **`103.1–108.8`** | **`110.2`** | **+44.8%** |
| `prose` | `62.9` | **`100.9–106.4`** | **`109.5`** | **+74.1%** |
| `summary` | `69.2` | **`107.9–108.9`** | **`99.4`** | **+57.4%** |
| `html` | `73.7` | **`88.4–100.3`** | **`105.3`** | **+42.9%** |
| `sql` | `65.5` | **`92.6–96.5`** | **`98.8`** | **+50.8%** |
| `narrative` | `53.0` | **`81.2–89.0`** | **`98.7`** | **+86.2%** |
| **MEDIAN** | **`71.9`** | **`103.7–107.6`** | **`109.9`** | **+52.9%** |

---

## Quickstart (2 Commands on DGX Spark)

### 1. Build (Zero Python Dependencies — CUDA 13 + `g++`)

```bash
git clone https://github.com/andginja/spark.cu.git
cd spark.cu
make -j
```

> **Note:** On GB10 (`sm_121a`), `Makefile` compiles with `-gencode arch=compute_121a,code=sm_121a` to enable native Blackwell OCP-MXFP4/FP8 Tensor Core MMA instructions.

### 2. Run

#### Option A — Zero-File Mode (`97.7 tok/s` C1, `240 tok/s` C16, works immediately on stock HF checkpoint!)
Converts routed MXFP4 experts to `3.25 bpw` Bent-Hadamard `Q3_NL` on GPU in ~7.7 seconds at boot:
```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./models/NemoChonk-Nano-95B-A7B-Preview

MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview \
  ./scripts/launch.sh v4-zerofile 8080
```

#### Option B — Crown-99 / Turbo Mode (`107.6–109.9 tok/s` C1, `99/100` GSM8K, `299 tok/s` C16!)
Download our `2.25 bpw` Group-ActOrder Hessian-LDLQ routed MoE artifact (`23.63 GiB`, works identically on both official `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked`):
```bash
hf download andginja/Mistral-5-Nano-95B-A7B-WHT64-LDLQ-2.25bpw moe_wht64_ldlq_225.bin --local-dir ./models

# 99/100 GSM8K exact FP8 parity + 103.7-107.6 C1 + Pixtral Vision:
MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview \
LDLQ_FILE=./models/moe_wht64_ldlq_225.bin \
  ./scripts/launch.sh v4-crown99 8080

# Or Max-Speed Turbo (109.9 C1 / 164.8 C4 / 218.9 C8 / 299.4 C16 / 97/100 GSM8K):
MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview \
LDLQ_FILE=./models/moe_wht64_ldlq_225.bin \
  ./scripts/launch.sh v4-turbo 8080
```

> **Memory footprint:** By default (`keep_mxfp4_prefill = true`), `spark.cu` retains the native MXFP4 slabs alongside the `23.63 GiB` LDLQ decode weights (`~84 GiB` total on 128 GB Spark, leaving `~44 GiB` free) so Cold 8K prefill runs on native `sm_121a` W4A4 Tensor Cores at `3,472 tok/s`. Set `SPARK_FREE_MXFP4_PREFILL=1` to drop total VRAM to **`~36 GiB`**.

---

## Six Engineering Breakthroughs Inside `spark.cu`

1. **Bent-Hadamard (`WHT-64`) Group-ActOrder Hessian-LDLQ at `2.25 bpw` (`tools/quantize_moe_hadamard.py`, `src/kernels_mxfp4_w25.cuh`)**
   - Exact 64-bit Boolean bent-function sign mask (`0x8777788878887888ULL`) flattens non-negative `clamped_relu2` activations with Walsh spectrum `== 1.0`, fused directly into the W1 epilogue (0 extra kernel launches).
   - Register-only `PRMT.B32` codebook lookup (`0` constant-cache LDC stalls, **`0 bytes` register spill** verified via `ptxas -v`).
   - Exact 28-layer FP64 routed Hessians (`1.31M` expert activations/layer) + intra-group `ActOrder` LDLQ (`+1.62 dB` SQNR over plain LDLQ) jump `2.25 bpw` (`-47.1%` DRAM vs MXFP4) from `90%` RTN to **`99/100 (99.0%)` native Spark GSM8K-100**.
2. **Zero-Spill FP16 Tensor Core `mma.sync.m16n8k16` `Q3_NL` Non-MoE Linear Engine (`src/kernels_q3nl_linear.cuh`)**
   - Unpacks `3.25 bpw` WHT-64 `Q3_NL` weights directly into FP16 Tensor Core registers with `0 bytes` spill, saturating **`273.0 GB/s = 100.0%` of GB10 peak memory bandwidth** on GDP projections at `M=16`.
   - Paired with rotated-domain FP8 `cublasLt` prefill (`src/prefill_fp8.cuh`) for `3,472 tok/s` Cold 8K and `121.9 ms` Warm 8K prefix cache.
3. **1-Graph 5- & 6-Node Hybrid GDP+DSA Speculative Tree + Deterministic Warp-Ballot DSA Top-K (`src/model.cu`, `tests/test_spec_tree.cu`)**
   - World-first single-CUDA-graph tree verification across both 3-Householder Gated Delta Product (GDP) recurrence layers and NoPE sparse-MQA (DSA) attention layers (`--spec-tree 5|6`).
   - Replaced racing `atomicAdd` in DSA top-2048 compaction with deterministic `__ballot_sync + __popc` warp prefix sums → **`0.0e+00` bit-exact** across all 4 `test_spec_tree` verification suites (including `kv=2500`).
4. **Batch-Union Adaptive MoE + `LExI` Layer-Wise `k_min[28]` + Zero-Atomic `M=6..16` Dedup MoE (`src/kernels_moe_adaptive.cuh`, `src/kernels_mxfp4_w25.cuh`)**
   - Warp-level 4-pass batch-union dedup keeps any tail expert already fetched by another token in the batch for **0 extra DRAM bytes** and renormalizes energy.
   - `LExI` layer-wise schedule (`--moe-k-schedule 3`, `avg k_min=4.50`, `-73.7%` total MoE DRAM vs MXFP4 top-10) drives `g_batch_m1[16]` to **`33.19 ms = 482.1 agg tok/s`**.
5. **2-Stage Coarse-to-Fine Trunk LM Head + `51 ns/step` Online Suffix Automaton (`src/suffix_automaton.hpp`)**
   - `0.61 ms` `W2-123K` shortlist + exact Top-512 rescore (`0.000` trunk KL, auto-bypassed on non-ASCII / `temp > 0` / Think-Guard logit bias).
   - O(1) amortized online Suffix Automaton (`sa_spec`) runs at `51 ns/step` on Spark's Grace ARMv9 cores (`0.179 ms` for 8K prompts) for instant zero-cost prompt-lookup speculation.
6. **Full Production Serving Stack (`src/http_server.cpp`, `src/vision.cu`, `src/scheduler.cpp`)**
   - Native CUDA 13 30-layer Pixtral Vision Tower (`276` tensors, `cos=0.9985` vs PyTorch, `633 ms` live QA).
   - Continuous batching `B=1..16`, Paged FP8 KV cache (`1M+` token pool, `128K+` live verified), native Tekken v15 `[TOOL_CALLS]` streaming, OpenAI + Anthropic `/v1/messages` endpoints, Think-Guard soft-landing, and vLLM-compatible Prometheus `/metrics` for `sparkDash`.

---

## Reproducing Our Benchmarks & Unit Tests

```bash
# 1. Run GPU micro-profiler (--profile)
./build/spark-cu --model ./models/NemoChonk-Nano-95B-A7B-Preview \
  --preset v4 --moe-wht64-file ./models/moe_wht64_ldlq_225.bin \
  --moe-k-min 6 --moe-tail-thresh 1.0 --mtp 3 --batch-mtp 2 \
  --fast-lm-head --prompt-lookup --max-batch 16 --no-vision --profile

# 2. Run bit-exact CUDA unit tests (Speculative Tree, Suffix Automaton, Non-MoE MMA)
make test_spec_tree && ./build/test_spec_tree
make test_suffix_automaton && ./build/test_suffix_automaton

# 3. Run Tech2Wild 10-Category C1/C4/C8/C16 + Cold/Warm 8K + GSM8K-100 against live server
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite tech2wild --levels 1,4,8,16
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite sparkdash --levels 1 --prefill-tokens 8192
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite gsm8k --gsm8k-limit 100 --gsm8k-concurrency 16

# 4. Run 7/7 Production Parity Suite (OpenClaw usage, HTTP 400 overflow, Tool Calls, Think-Guard, Pixtral Vision, 35K Needle)
python3 benchmarks/test_parity.py --base-url http://127.0.0.1:8080
```

---

## Credits & Acknowledgments

- **Mistral AI** for releasing `mistralai/NemoChonk-Nano-95B-A7B-Preview` (hybrid GDP + DSA + 512-expert LatentMoE + MTP-3 + Pixtral Vision).
- **[@Tech2Wild](https://x.com/Tech2Wild)** (`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`) and **[@MiaAI_lab](https://x.com/MiaAI_lab)** (`sparkDash`) for pioneering DGX Spark benchmarks and the standardized 10-category evaluation mix we used for apples-to-apples comparisons.
- **Blackfrost Research** for `NemoChonk-Nano-95B-A7B-Preview-Derisked`.
- **QuIP# / QTIP / LExI / EAGLE-3** authors for foundational quantization, adaptive routing, and speculative decoding research.

## License

`spark.cu` engine source code is licensed under the **MIT License** ([LICENSE](LICENSE)). Model weights (`NemoChonk-Nano-95B-A7B-Preview` and derived LDLQ weights) remain subject to the **Mistral 5 Ecosystem Open-Weight License**.
