# spark.cu

![spark.cu v12.1.1 — Bare-Metal CUDA 13 Inference Engine for NVIDIA DGX Spark](assets/benchmark_card.png)

**Standalone Bare-Metal C++17 / CUDA 13 LLM Inference Engine Engineered for NVIDIA DGX Spark (`GB10 sm_121a`)**

No Python. No PyTorch. No Docker. No vLLM. One static CUDA 13 binary (`build/spark-cu`) written from scratch (`base_engine: null`) to saturate GB10's `273 GB/s` unified LPDDR5X bus and Blackwell `sm_121a` `W4A4` NVFP4/MXFP4 Tensor Cores.

> **🏆 `spark.cu v12.1.1` / `v12.2.0` (`v12-crown`) is `#1` Overall on BOTH SparkIndex 2.3 (`99.6`) and SparkIndex 2.4 (`99.4*`) on 1× DGX Spark** — certified single-session **Protocol 6** (`answers-v3` `1.0 / 1.0`, `6/6` capabilities, [PR #311](https://github.com/Enntity/sparkmodelbench/pull/311)) on official Stock `NemoChonk-Nano-95B-A7B-Preview`: **`146.0 tok/s` C1 P6 GM** (`273.7` JSON, `5×` Stock vLLM), **`14.11 s` Staggered C4 `#1`** (`14.21 s` on `v12.1.1`) with **`4×` faster TTFT (`1.48–3.11 s`)**, **`363.4 tok/s` C8 `#1`** (`372.4` peak; **`391.3 tok/s` C8 / `99.44` P5** on uncensored `Blackfrost-Derisked`), **`12/12` Quality in `325 s`**, **`24/24` needles**, **`195–196/200 (97.5–98.0%)` GSM8K-200**, **`169/198 (85.35%)` GPQA-Diamond** (`96.5%` Physics), **`119–124 tok/s` real `temp=1.0`** (`DFlash2-v13-Soup50`), **`100%` multi-turn prefix cache reuse up to 300K with thinking ON or OFF** (`0.07–0.10 s` Turn-2 TTFT, PR #89), **`>524K` chunked prefill checkpointing** (`100 s → 28 s`, PR #86), and **zero extra quant files**.
>
> **⚡ New in `v12.2.0` — Upgraded Opt-In `v12-turbo` (`NonMoE FITQ` + `2.5b QTIP W1` Stack, `v12-crown` 100% Untouched):** Powered by PR `#84` Dense MMA `M<=16` + V11 QTIP HMMA `M<=16`, PA-MoE-Spec (`T>=8`), and ping-pong GDP swap — **`155.9–161.1 tok/s` Decode GM** (`123.6` Code / `117.4` Prose / `277.4` Struct), **`13.18–13.29 s` Staggered C4**, **`104.4 tok/s` `temp=1.0` GM (`+18.4%`)**, **`72.89 GiB` VRAM (`-5.03 GiB`)**, **`12/12` Quality in `249 s`**, **`24/24` Needles**, **`1.0/1.0` `answers-v3`**, **`97.0%` GSM8K-200** (`194/200`), and **`81.31%` GPQA-Diamond** (`161/198`, trading `~4 pp` on PhD Chemistry vs `v12-crown`'s `85.35%`). We intentionally keep pure stock-weight **`v12-crown`** as our sole official SparkModelBench board entry.

---

## Official SparkModelBench Ranked Protocol 6 Scoreboard (1× DGX Spark, TP=1)

Verified uninterrupted single-session 7-lane runs on `mistralai/NemoChonk-Nano-95B-A7B-Preview` (strict `--no-global-sam`, 1M context + FP8 Pixtral Vision, `v12.1.1` certified build):

| Engine (1× DGX Spark, TP=1) | Protocol | SI 2.3 / SI 2.4 | Quality | Fidelity (NLL · Needles) | Staggered C4 (Wall / TTFT / Gap) | Concurrency (C1 / C4 / C8) | Cold Prefill (8K / 32K / 131K) | Decode (Code / Prose / Struct · GM) |
|---|---|---:|---:|---|---|---|---|---|
| **`spark.cu v12.1.1` (`v12-crown`, Official Stock)** | **P6 (`--no-global-sam`)** | **`99.6` / `99.4*`** 🏆 | **`12/12` (`340.3 s`)** | `1.46110` short (`lossy: null`) · **`24/24` (`58.4 s`)** | **`14.21 s` / `1.48–3.11 s` / `1.54 s`** (`20.0`) | `93.6 / 246.4 /` **`363.4`** (`8.0`) | `10,371 /` **`11,144`** `/ 10,438` (`14.7`) | `110.6 / 102.8 /` **`273.7`** (**`146.0` GM**) |
| **`spark.cu v12.1` (`v12-crown`, Uncensored Blackfrost)** | **P5 (`--no-global-sam`)** | **`99.44`** / — | **`12/12` (`332.7 s`)** | `1.46166` short (`lossy: null`) · `24/24` (`57.2 s`) | `14.30 s` / — / `0.04 s` (`20.0`) | **`100.6 / 244.3 / 391.3`** (`8.0`) | `10,497 / 11,181 / 10,664` (`14.8`) | `113.6 / 96.7 /` **`265.9`** (`142.9` GM) |
| `spark.cu v12.0` (`v12-crown`, Official Stock) | P5 (`--no-global-sam`) | `98.9` / `98.1` | `12/12` (`428.3 s`) | `1.46050` short (`lossy: null`) · `24/24` (`57.9 s`) | `14.41 s` / `6.06–3.09 s` / `0.04 s` | `101.7 / 243.1 / 353.8` (`7.8`) | `10,250 / 11,067 / 10,435` (`14.6`) | `117.7 / 92.6 / 264.6` (`142.3` GM) |
| `SparkChonk 0.8.0` (Spark) | Legacy (P4) | `98.3` / `98.5` | `12/12` (`25.0`) | `+0.0127` (`lossy: null`) · `24/24` | `15.21 s` / `1.46–4.28 s` | `— / — / 330.9` | `— /` **`11,646`** `/ —` | `110.3 / 114.4 / 252.7` (`147.2` P4) |
| `SparkChonk 0.8.3` (Spark) | P6 | `96.6` / `97.1` | `12/12` (`25.0`) | `lossy: null` · `24/24` | `15.52 s` / `1.52–4.57 s` / `0.53 s` | `— / — / 321.4` | `— / — / —` | `104.3 / 105.7 / 238.5` (`138.0` GM) |
| `spark.cu v12.0` (`v12-lossless`) | P5 (`--no-global-sam`) | `95.8` / — | `12/12` (`25.0`) | `+0.0120 / +0.0129` (`lossy: null`) · `24/24` | `15.24 s` / — / `0.057 s` | `94.7 / 215.0 / 319.1` | `10,372 / 11,065 / 10,434` | `104.2 / 81.0 / 200.1` (`119.1`) |
| `Sparkles v3.23.0` | P4 | `93.0` / — | `12/12` | `+0.007` (`lossy: null`) · `24/24` | `16.4 s` | `— / — / 318.5` | `— / 8,866 / —` | `101.8 / 113.5 / 157.9` |

*`*` SparkIndex 2.4 (`99.4203`) reflects `+12.0` generation credit upon maintainer `answers-v3` review (`1.0` agreement & `1.0` repeatability at C=1 and C=4, `0` errors; `87.4203` pre-review).*

- **Capabilities (`6/6` PASS):** `text`, `chat`, `tools`, `reasoning`, `context` (`1,048,576` tokens), `vision` (native FP8 Pixtral).
- **Warm Prefix-Cache Replay (`v12.1`):** `5–6 ms` @ 8K · `8–9 ms` @ 32K · `12 ms` @ 64K · `16 ms` @ 131K · **`28–30 ms` @ 262K** (`8.7M+ tok/s`).
- **262K Cold Prefill:** **`9,256 tok/s`** (`v12.1-crown`, `+157 tok/s` vs `v12.0.0`).
- **Real-World `v12.1` Throughput (`DFlash2-v13-Soup50`):** Tech2Wild C1 **`118.7–124.1 tok/s`** at real `temp=1.0` (`152–158` Math, `130–134` Reasoning/Prose, `121–124` Coding), **`134.9–137.3 tok/s`** at `temp=0.0`, **`196/200 (98.0%)` GSM8K-200**, and **`~30 s` cold startup** on Spark (`~10 s` on Gen5 NVMe).

### 3-Tier `v12.0` Certified Matrix (Protocol 5 + Tech2Wild `temp=0.0` & Real `temp=1.0` + GSM8K-100)

All numbers below are measured with strict `--no-global-sam` (enable default Global SAM for even higher real-world coding/agent speeds):

| `v12.0` Preset | Extra Files | SparkIndex (P5) | T2W C1 (`temp=0.0`) | T2W C1 (**REAL `temp=1.0`**) | T2W C4 / C8 (`temp=0.0`) | P5 Decode (Code / Prose / Struct · GM) | P5 C4 Wall / C8 Agg | Fidelity ΔNLL (Short / 32K) | Quality · Needles · GSM8K-100 |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| **`v12-crown`** *(Recommended Default)* | **`0 B`** | **`99.4`** | **`138.7 tok/s`** | **`120.0 tok/s`** | **`232.6 / 292.3`** | `111.5 / 103.4 /` **`254.3`** (`143.2`) | **`14.25s`** / **`354.9`** | `+0.0119` / **`+0.0102`** (`null`) | **`12/12`** · **`24/24`** · **`98/100`** |
| **`v12-turbo`** *(NonMoE FITQ)* | `1.15 GiB` | **`99.0`** | `132.3 tok/s` | **`121.2 tok/s`** | `218.0 / 277.9` | **`111.7 / 117.5`** `/ 235.5` (**`145.7`**) | `14.64s` / `336.7` | **`+0.0110`** / `+0.0113` (`null`) | **`12/12`** · **`24/24`** · **`97/100`** |
| **`v12-lossless`** *(Exact `k=10`, 0-ULP LM)* | **`0 B`** | **`95.8`** | `122.2 tok/s` | `112.9 tok/s` | `201.4 / 261.1` | `104.2 / 81.0 / 200.1` (`119.1`) | `15.24s` / `319.1` | `+0.0120` / `+0.0129` (`null`) | **`12/12`** · **`24/24`** · **`98/100`** |

*(For reference, on the exact same Tech2Wild 10-category mix at `temp=0`: Stock vLLM runs `29.0 tok/s`, Mia vLLM WIP `56.0 tok/s`, TensorFold `61.2 tok/s`, Tech2Wild E32 `71.9 tok/s` C1 / `126.0 tok/s` C4. Want ultra-low `+0.0069` short-context drift in pure native FP8? Pass `--preset v12-lossless --quant-gdp fp8 --quant-shared fp8 --no-nvfp4-prefill`.)*

---

## Quickstart (3 Commands to Run the `#1` Protocol 5 Setup on 1× DGX Spark)

### 1. Build (Zero Python Dependencies — CUDA 13 + `g++`)

```bash
git clone https://github.com/andginja/spark.cu.git
cd spark.cu
make -j
```

> **Arch target:** Defaults to `ARCH=sm_121a` (NVIDIA DGX Spark GB10 and RTX Spark N1X, native Blackwell `W4A4` Tensor Cores; validated on N1X with CUDA 13.4 + 1M context + Pixtral Vision). For RTX 50 / RTX PRO 6000 Blackwell (`sm_120a`), pass `make -j ARCH=sm_120a`.

**Optional WebP, AVIF and HEIC input:** Install `pkg-config`, `libwebp-dev`, `libheif-dev`
(libheif 1.13+), and the libheif AV1 and HEVC decoders (Ubuntu 24.04:
`libheif-plugin-aomdec` and `libheif-plugin-libde265`). Run `make IMAGE_CODECS=1 test_vision_host`
and `make -B IMAGE_CODECS=1 engine` (force a rebuild when switching modes).
Detection uses the image bytes, not the URL or MIME label. This supports still WebP
and the primary HEIF image, up to 64 Mi pixels and 16,384 pixels per side.
Without this option, the bundled stb decoder needs no additional libraries.

### 2. Download Model + Drafters (Recommended `v12-crown` Setup · `0 B` Extra Quant Files)

`spark.cu` is a single standalone engine that natively runs both **DFlash2** (`1.1 GB` parallel block-diffusion drafter) and **3-Tap EAGLE-3** (`209 MB` sequential drafter) inside our own CUDA 13 kernels, dynamically morphing between them token-by-token with exact target verification:

```bash
# Official Mistral 5 Nano 95B-A7B checkpoint
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir ./models/NemoChonk-Nano-95B-A7B-Preview

# Recommended v12.1 DFlash2-v13-Soup50 block drafter (18.5M on-policy Thinking-ON/OFF soup; 119–124 tok/s @ temp=1.0)
hf download andginja/NemoChonk-Nano-95B-A7B-DFlash2-v13 \
  --local-dir ./models/NemoChonk-Nano-95B-A7B-DFlash2-v13

# Public 100K-trace 3-Tap EAGLE-3 drafter
hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap \
  eagle3_v10_crown.safetensors --local-dir ./models
```

### 3. Launch

```bash
./scripts/launch.sh
```

Out of the box (`.env.example`), `./scripts/launch.sh` launches **`v12-crown`** with **DFlash2 (`B=16`) + 3-Tap EAGLE-3**, **1M context (`--max-seq 1048576`)**, **2M paged FP8 KV pool (`11.6 GiB`)**, **`--max-batch 8 --batch-mtp 8`**, and **FP8 Pixtral Vision** on port `8080`.

> **Long Context (`>64K` up to `1M`) — Runtime Flags, No Rebuild Required:**
> Context length and KV pool capacity are **pure runtime flags** — you never need to recompile `spark-cu` for `>64K` jobs. Either set `SPARK_MAX_SEQ` / `SPARK_KV_TOKENS` in `.env` (used by `./scripts/launch.sh`, which defaults to `1048576` / `2097152`) or pass `--max-seq 1048576 --kv-tokens 2097152` directly to `./build/spark-cu --serve` (direct `--serve` defaults to `--max-seq 131072` when omitted).

> **Uncensored / Derisked Checkpoint (`Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked`):**
> `spark.cu v12.1` + **`DFlash2-v13-Soup50`** + **3-Tap EAGLE-3** works at full speed on **both** official `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked` (exact same `1M` context, FP8 Vision, `99.44` SparkIndex, `391 tok/s` C8, and `11.2K` cold prefill).
>
> ```bash
> # 1. Download the uncensored/derisked checkpoint + DFlash2-v13 + EAGLE-3
> hf download Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked \
>   --local-dir ./models/NemoChonk-Nano-95B-A7B-Blackfrost-Derisked
> hf download andginja/NemoChonk-Nano-95B-A7B-DFlash2-v13 \
>   --local-dir ./models/NemoChonk-Nano-95B-A7B-DFlash2-v13
> hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap \
>   eagle3_v10_crown.safetensors --local-dir ./models
>
> # 2. Point .env at the derisked checkpoint and launch
> cp .env.example .env
> sed -i 's|NemoChonk-Nano-95B-A7B-Preview|NemoChonk-Nano-95B-A7B-Blackfrost-Derisked|' .env
> ./scripts/launch.sh
> ```
>
> *(For other heavily fine-tuned checkpoints whose hidden states diverge from Stock/Derisked, leave `DFLASH_DIR=` empty in `.env` so `spark.cu` uses **3-Tap EAGLE-3 + SAM** automatically.)*

---

## Presets & Configuration (`.env`)

Copy `.env.example` to `.env` (gitignored) to customize paths or flags. Precedence: exported shell env > `SPARK_ENV_FILE` > `.env.local` > `.env` > `.env.example` > built-in defaults.

| Preset | What It Runs | Extra Files | Best For |
|---|---|---:|---|
| **`v12-crown`** *(Default)* | 100% Official Stock Weights + Bit-Plane W1 (`c=0.45`) + Adaptive Routing (`k_min=6`) + `PA_MIN_T=8` + Unbroken 28L SM121a PDL + EVICT + Measured-Rate Bandit + M≤32 Sparse-List W2 + `ban_tool_calls` | **`0 B`** | **Recommended daily driver & `#1` Protocol 6 (`99.6` SI2.3 / `99.4` SI2.4, `14.11 s` C4, `363–391` C8, `12/12` Quality in `325 s`, `97.5–98.0%` GSM8K-200, `85.35%` GPQA-Diamond, `lossy: null`)** |
| **`v12-turbo`** *(Opt-In Speed / Low-VRAM)* | Non-MoE Hessian-FITQ (`1.15 GiB`) + optional 2.5-bit QTIP MoE W1 (`10.31 GiB`, 6L MXFP4-protected) + Dense MMA & V11 QTIP HMMA `M<=16` (PR #84) + PA-MoE-Spec (`T>=8`) + ping-pong GDP (`FITQ_EORA_FILE=...`, optional `QTIP_W1_FILE=...`) | `1.15 GiB` *(+`10.31 GiB` opt)* | **Maximum decode speed & `-5.03 GiB` VRAM (`72.89 GiB`, `155.9–161.1` Decode GM, `13.18–13.29 s` C4, `104.4` `temp=1.0` GM, `12/12` Quality in `249 s`, `24/24` Needles, `1.0/1.0` `answers-v3`, `97.0%` GSM8K-200, `81.31%` GPQA-Diamond)** |
| **`v12-lossless`** | Strict exact `k=10` Native MXFP4 + 0-ULP `AffQ4Cert` LM Head + GDP PTX 8.10 ring fix + M≤32 Sparse-List W2 | **`0 B`** | **Strict exact `k=10` routing (`95.8` SparkIndex, `12/12` Quality, `98/100` GSM8K, `112.9 tok/s` @ `temp=1.0`, `lossy: null`)** |
| `v11-crown` / `v11-lossless` / `v11-turbo` | Legacy `v11.0.3` presets preserved for A/B comparison | `0 B` / `1.15 GiB` | Reproducibility / A/B benchmarking |

> **`v12-crown` vs `v12-turbo` (`v12.2.0` Head-to-Head, Same Binary, `temp=0`):** Both pass **`12/12` Quality**, **`24/24` Needles**, **`6/6` Capabilities**, and **`1.0/1.0` `answers-v3`**, and `v12-crown` is 100% untouched (`0` shared CUDA kernel changes vs `v12.1.1`). **`v12-crown`** uses pure stock Mistral weights (`0 B` extra downloads), holds our sole `#1` official SparkModelBench entry (`99.6` SI2.3 / `99.4` SI2.4), and keeps the frontier intelligence edge (**`85.35%` GPQA-Diamond** `169/198` vs `81.31%` `161/198`, **`97.5%` GSM8K-200** `195/200` vs `97.0%` `194/200`). Stacked **`v12-turbo`** (`FITQ_EORA_FILE` + `QTIP_W1_FILE`) trades `~4 pp` on PhD Chemistry (`77.4% → 69.9%`) to save **`5.03 GiB` VRAM (`72.89 GiB`)** and push decode to **`155.9–161.1` GM**, Staggered C4 to **`13.18–13.29 s`**, and `temp=1.0` GM to **`104.4 tok/s` (`+18.4%`)**.
>
> ```bash
> # Optional: download the v12.2.0 turbo decode patches (1.15 GiB FITQ + 10.31 GiB QTIP W1)
> hf download andginja/NemoChonk-Nano-95B-A7B-v12-Turbo-Patches \
>   --local-dir ./models/v12-turbo-patches
>
> FITQ_EORA_FILE=./models/v12-turbo-patches/v11_fitq_nonmoe_hessian_patch.bin \
> QTIP_W1_FILE=./models/v12-turbo-patches/v10_turbo_qtip2b_eora16_6lprot.bin \
> ./scripts/launch.sh v12-turbo
> ```

| Key `.env` Variable | Default | Meaning |
|---|---|---|
| `SPARK_PROFILE` / `SPARK_PORT` / `SPARK_HOST` | `v12-crown` / `8080` / `0.0.0.0` | Preset, bind port, bind host |
| `MODEL_DIR` / `DFLASH_DIR` / `EAGLE3_FILE` | `./models/...` | Base model, DFlash2 dir (clear for fine-tunes), EAGLE-3 file |
| `SPARK_MAX_BATCH` / `SPARK_BATCH_MTP` | `8` / `8` | Tuned CUDA graph batch size & batched MTP |
| `SPARK_MAX_SEQ` / `SPARK_KV_TOKENS` | `1048576` / `2097152` | Runtime 1M max sequence length & 2M FP8 KV pool (`11.6 GiB`) — no rebuild required |
| `SPARK_NO_THINK_GUARD` | `0` | Set `1` (`--no-think-guard`) to disable Think-Guard globally (see [Think-Guard & Idle-GPU Reliability](#think-guard--idle-gpu-reliability-v1103)) |
| `SPARK_TOOL_NAME_GUARD` | `1` | Keep the `[TOOL_CALLS]`…`[ARGS]` span on a tool name declared in the request (#83); set `0` to disable. With the guard on, a name that still does not match a declared tool is repaired when it is a declared name under a `.` / `::` prefix (`function.get_weather`), and otherwise returned as text instead of an unknown tool call; such turns add `tool_calls_rejected=<n>` to the `SPARK_REQUEST_LOG=1` request line |
| `SPARK_REASONING_REPLAY_TURNS` | `0` | Replay the reasoning of only the most recent N assistant turns that carry reasoning (0 = every turn). Older reasoning is left out of the prompt; a mitigation for the verbatim reasoning and tool-call loops reported in very long agent sessions (not yet verified against such a session) |
| `SPARK_NO_GLOBAL_SAM` | `0` | Set `1` (`--no-global-sam`) for strict isolated benchmarks |
| `SPARK_BITPLANE_INPLACE` | `0` | Set `1` for lower VRAM (`~55 GiB` instead of `~77 GiB`) |
| `SPARK_NO_VISION` / `SPARK_EXTRA_FLAGS` | `0` / *(empty)* | Disable Pixtral Vision / pass extra CLI flags verbatim |
| `SPARK_API_KEY` | *(empty)* | Optional API key (`--api-key`) checked via `Authorization: Bearer` or `x-api-key` (`/health`, `/metrics`, `OPTIONS` exempt; kept in env, never on `argv`) |
| `SPARK_METRICS_NAMESPACE` | `spark_cu` | Prometheus prefix for spark-specific metrics (matches the direct binary default) — see [Observability — `/metrics`](#observability--metrics) |
| `SPARK_ENABLE_STREAM_TELEMETRY` | `0` | Set `1` to enable the loopback-only `GET /v1/streams` diagnostic endpoint (`--enable-stream-telemetry`) |
| `SPARK_SLEEP_IDLE_SECONDS` | `0` | Unload the model after this many seconds without an inference request and load it again at the next one (`--sleep-idle-seconds`); `0` keeps it loaded. See [Sleep When Idle](#sleep-when-idle) |
| `SPARK_SAM_MIN_MATCH` / `SPARK_SAM_MIN_DRAFT` | `8` / `6` | Minimum SAM match/draft lengths during EAGLE/MTP decode |
| `SPARK_SAM_GLOBAL_MIN_MATCH` | `8` | Separate minimum match length for the global SAM |
| `SPARK_HYBRID_START_DFLASH` | `0` | Set `1` to start hybrid DFlash2/EAGLE decode in DFlash mode instead of EAGLE-first |
| `SPARK_HYBRID_PROMOTE_MIN_ACC` / `SPARK_HYBRID_PROMOTE_STREAK` | `8` / `2` | Promote DFlash after consecutive rounds accepting at least this many tokens |
| `SPARK_HYBRID_PROBE_SUM` | `2` | 3-round DFlash probe: demote when cumulative accepted tokens are at or below this |
| `SPARK_MX_CHUNK_M` | `0` | Opt-in: chunk wide MXFP8 prefill GEMMs to this many rows (rounded down to a multiple of 16; `<16` disables); off by default |
| `SPARK_V11_TREE_DFLASH` | `0` | Legacy 3-branch Tree-DFlash2 off by default (`1` enables); `SPARK_V11_TREE_STRUCT_BYPASS_EMA` default `6.0` |
| `SPARK_V11_DFLASH_ROUTER` / `SPARK_V11_DFLASH_FAST` | `1` / `1` | Unified `{8,12,16}` dual-drafter router / FastNV4 DFlash decode path |
| `SPARK_V11_DFLASH_FUSED_NV4` / `SPARK_V11_DFLASH_GRAPH_INGEST` | `1` / `1` | Fused NV4 DFlash / graphed tap ingest (empty env values keep defaults) |
| `SPARK_V11_DOSA_DPOS` / `SPARK_V11_DOSA_SUPERBOX` / `SPARK_V11_DOSA_MIN_SEQ` | `1` / `1` / `8192` | DoSA++ runtime gates (long-context threshold in tokens) |
| `SPARK_PREFILL_PREALLOC_CAP` / `SPARK_SKIP_PREFILL_WARMUP` | *(auto)* / `0` | Prefill scratch preallocation cap / skip load-time prefill warmup |
| `SPARK_V11_PF_*` | *(preset)* | v11 prefill A/B toggles (Split-2 GDP, DSA MQA MXFP8, W2 T128 TMA, exact tap skip, dual-stream, `WHT16_SHW2/GDPWO` ...; empty string means default) |

### Recommended `.env` Configurations (GB10 128 GB UMA Headroom)

The FP8 KV pool uses **`6,004 B/token`** (`5.59 GiB` per 1M tokens; `11.18 GiB` per 2M tokens) and also holds prefix snapshots. On a **128 GB DGX Spark / GB10**, stock `v12-crown` (`SPARK_BITPLANE_INPLACE=0`) uses `~76.4 GiB` weights + workspace, leaving **`~18.5 GiB` `MemAvailable`** at `SPARK_KV_TOKENS=2097152`. Setting **`SPARK_BITPLANE_INPLACE=1`** frees **`~22 GiB`** so you can scale the KV pool to 4M–6M tokens safely.

| Workload | `SPARK_MAX_BATCH` / `BATCH_MTP` | `SPARK_MAX_SEQ` | `SPARK_KV_TOKENS` | KV Pool | Est. GB10 `MemAvailable` (`INPLACE=0` / `INPLACE=1`) |
|---|---:|---:|---:|---:|---:|
| Default 8-agent (`2M` pool) | 8 / 8 | 1,048,576 | 2,097,152 | 11.2 GiB | **~18.5 GiB** / ~40 GiB |
| Single user / 3× 1M | 2 / 2 | 1,048,576 | 3,145,728 | 16.8 GiB | ~13 GiB / **~35 GiB** |
| 8-way 256K–450K agents | 8 / 8 | 524,288 | 4,194,304 | 22.4 GiB | ~7 GiB (tight) / **~29 GiB** |
| Balanced 4-way 1M (`INPLACE=1`) | 4 / 4 | 1,048,576 | 6,291,456 | 33.6 GiB | OOM (`INPLACE=0`) / **~18 GiB** |

Start with the row matching your expected concurrent long-context workload; set `SPARK_BITPLANE_INPLACE=1` whenever `SPARK_KV_TOKENS >= 3,145,728` on 128 GB GB10.

---

## Think-Guard & Idle-GPU Reliability (`v11.0.3`)

### Think-Guard Effort Budgets (Long-Horizon Reasoning Ready)

Think-Guard applies a soft-landing `[/THINK]` logit-bias schedule (`50% -> +2.0`, `75% -> +6.0`, `92% -> +14.0`, hard close at `100%`) plus repetition-loop protection (automatically disabled inside `[TOOL_CALLS]` JSON arguments):

| `reasoning_effort` | Default Thinking Budget | Notes |
|---|---:|---|
| `none` / `off` / `disabled` | `0` | Immediate `[THINK]` close (direct answer) |
| `minimal` | `768` | Fast lightweight reasoning |
| `low` | `1,536` | Short reasoning |
| `medium` | `3,072` | Balanced reasoning |
| `high` *(default when unspecified)* | `8,192` | Standard deep reasoning |
| `xhigh` | `16,384` | Long multi-step coding & analysis |
| `max` | `32,768` | Extended 20K–60K+ reasoning jobs |

- **Automatic Answer Headroom:** Budgets are capped at `floor(0.75 * max_tokens)` so small `max_tokens` requests always retain at least `25%` room for the final visible answer.
- **Per-Request Override:** Pass Anthropic `thinking: {"type": "enabled", "budget_tokens": N}` or OpenAI `thinking_budget: N` (top-level, `sampling_params`, or `extra_body`) to override the budget per request.
- **Global Disable:** Pass `--no-think-guard` (or `SPARK_NO_THINK_GUARD=1` in `.env`) to disable Think-Guard completely.

### Repetition Guard & Structured Output

The visible-output repetition guard stops a response when generation loops: a contiguous cycle repeated `7` times (`4` after a thinking-repetition trigger), a single token repeated `32` times, a short phrase repeated `7` times (`4` tight) within 256 tokens, or a 64-token block repeated `8` times (`4` tight).

The last two detectors also apply to non-contiguous repeats, so they only end generation when no new content has been produced since the previous occurrence of the repeated n-gram. A shared cell label in Markdown table rows or a repeated field value in JSON records therefore does not end the response, and neither does a boilerplate header that introduces new content each time. The trade-off: a loop that emits new tokens on every iteration (an endlessly growing numbered list, the same sentence with a new detail each time) is only bounded by `max_tokens`.

A guard stop keeps `finish_reason: "stop"` for OpenAI compatibility and is reported on `/v1/chat/completions` as the vLLM-style choice field `"stop_reason": "repetition_guard"`, on the final non-streaming choice and the final streaming chunk. `/v1/messages` keeps its Anthropic `stop_reason` values unchanged. The per-request log line marks the stop with `rep_guard=stop`, `/metrics` counts guard stops in `<ns>_rep_guard_stops_total` and thinking-phase closes in `<ns>_think_guard_closes_total`.

### Idle-GPU Client Disconnect Cancellation

All generation endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/completions` — both `stream: true` and `stream: false`, as well as `/v1/completions` prompt logprobs) continuously monitor client TCP socket liveness (`POLLRDHUP` / `POLLHUP` / `POLLERR` + non-blocking `MSG_PEEK` EOF detection) while queued, during chunked prefill, while buffering tool calls/UTF-8, and during decode:

- If a client cancels, times out, or drops its TCP connection, `RequestHandle::cancel()` triggers within `<= 100 ms`, immediately aborting remaining prefill chunks or decode steps, freeing the GPU slot (`free_slot`), and returning `ContinuousBatchScheduler` directly to idle `condition_variable::wait()` with **0% GPU utilization** and idle power draw.

---

## Sleep When Idle

A loaded model holds 55 to 90 GiB of the Spark's unified memory, also while nobody uses it. With `SPARK_SLEEP_IDLE_SECONDS=900` (or `--sleep-idle-seconds 900`) the model is unloaded after 15 minutes without an inference request, and the next request loads it again. That request waits for the load, so give clients a timeout above your cold start time.

- The process on the public port runs the engine as a child process. To sleep it ends the child, so the driver returns all of its memory.
- `GET /health`, `GET /v1/models` and `GET /metrics` neither wake the model nor keep it awake. Asleep, `/health` reports `"status":"asleep"`, and the other two return their last answer from before the sleep.
- A running request is never cut off: the idle time starts when the last one has ended.
- Sleeping drops the prefix cache and restarts the counters in `/metrics`, like any restart.
- `--enable-stream-telemetry` cannot be combined with it, because `/v1/streams` trusts loopback clients and every forwarded client would look like one.

---

## Observability — `/metrics`

The server exposes Prometheus metrics at `GET /metrics` (default, `text/plain; version=0.0.4`) and the same counters/gauges as JSON at `GET /metrics?format=json` (or with `Accept: application/json`):

```bash
curl http://127.0.0.1:8080/metrics
curl 'http://127.0.0.1:8080/metrics?format=json'
```

`vllm:*` histograms (`time_to_first_token_seconds`, `e2e_request_latency_seconds`, `request_queue_time_seconds`, `request_decode_time_seconds`, `request_prompt_tokens`, `request_generation_tokens`), `request_success`, and `kv_cache_usage_perc` use the served `model_name` label, as does the per-request prefill histogram under `<ns>_request_prefill_time_seconds`. The unlabelled SparkDash metrics `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:prompt_tokens_total`, `vllm:prompt_tokens_cached_total`, `vllm:request_prefill_kv_computed_tokens_sum`, `vllm:generation_tokens_total`, and `vllm:spec_decode_draft_acceptance_rate` are emitted bare only (single form, so `sum()` queries don't double-count). The upstream unlabelled `vllm:request_prefill_time_seconds` `summary` (`_count`/`_sum` from live timed prefills) is kept under its own name; the completed-request prefill histogram lives under `<ns>_request_prefill_time_seconds`, so each family has a single `# TYPE`. TTFT and e2e histograms only count successful requests, so their `_count` values stay paired on errors. Spark-specific gauges/counters (requests, scheduler slots, MTP, KV pool, throughput) use the configurable namespace prefix below. `--metrics-model-label` adds `model_name` to those bare `vllm:*` series (off by default).

The namespace is set with `--metrics-namespace <name>` (or `SPARK_METRICS_NAMESPACE` in `.env` / `launch.sh`, default `spark_cu`); it prefixes only spark-specific metrics (`<name>_requests_total`, `<name>_scheduler_active_slots`, …), never `vllm:*`. Names are sanitized: characters other than `[A-Za-z0-9_:]` become `_`, trailing `_` are stripped, and an empty or leading-digit name falls back to `spark_cu` (the default). When the namespace is `vllm`, the five `vllm:*` aliases that report the same values as `vllm_*` spark metrics (`num_requests_running`, `num_requests_waiting`, `prompt_tokens_total`, `generation_tokens_total`, `spec_decode_draft_acceptance_rate`) and the legacy bare `kv_pool_used_tokens` / `chonk_uptime_seconds` aliases are hidden, so each value has one name; `vllm:*` histograms, `request_success`, and `kv_cache_usage_perc` are always emitted.

### Per-request stream telemetry — `GET /v1/streams`

Per-request telemetry is **opt-in** because it exposes operational metadata for every request, including requests made by other clients. Start the server with `--enable-stream-telemetry`, or set `SPARK_ENABLE_STREAM_TELEMETRY=1` when using `scripts/launch.sh`. The flag defaults to off; when it is off, no per-request telemetry is collected and the route returns `404 Not Found`.

The route is available only to loopback peers, even when the HTTP server itself binds to `0.0.0.0`. Remote peers also receive `404 Not Found`. Browser requests must use a loopback `Host` and matching `Origin` (when present), with `Sec-Fetch-Site` limited to `none` or `same-origin`; stream preflights are rejected and CORS headers are omitted. This blocks malicious-page and DNS-rebinding reads, but is not authentication against another local process.

```bash
./build/spark-cu --serve --enable-stream-telemetry ...
# Or: SPARK_ENABLE_STREAM_TELEMETRY=1 ./scripts/launch.sh
curl http://127.0.0.1:8080/v1/streams
```

The JSON response contains `streams`, the currently executing requests, and `last_stream`, the most recently completed, cancelled, or failed request (or `null`). Final state is captured after HTTP post-processing and response-delivery attempts, so stop-sequence, tool-call, cancellation, disconnect, and error outcomes match the response. `/metrics` records generation completion before the final response send; a disconnect during that send can therefore make `/v1/streams` report `cancelled` while the generation metric remains complete. Each entry has an opaque `id` that remains stable for that request, plus `model`, `state` (`prefill`, `decode`, `complete`, `cancelled`, or `error`), `active`, `streaming`, token counts, `max_tokens`, `ttft_ms`, `decode_tok_s`, `prefill_ms`, `decode_ms`, `queue_ms`, `e2e_ms`, timestamps, and `finish_reason`. Unmeasured durations and rates are `null`.

The payload never includes prompt or generated text, engine request IDs, user/session identifiers, or raw error messages. By default, at most 128 records are retained; inactive records expire after five minutes and are evicted when the bound is reached. Telemetry collection is skipped for new requests if the active-record bound is reached.

### Metric mapping

The values below come from the `MetricsSnapshot` returned by `metrics_snapshot()` in `src/http_server.cpp`. `<ns>` is the configured metrics namespace (`spark_cu` by default). Names in the same row report the same value, subject to the namespace rules above. Histograms are listed by their base name; each exports `_bucket`, `_sum`, and `_count` series.

| Metric | Source |
|---|---|
| `<ns>_active_requests` | `m.active_requests` |
| `<ns>_waiting_requests`, `vllm:num_requests_waiting` | `m.waiting_requests` |
| `<ns>_requests_total` | `m.total_requests` |
| `<ns>_prompt_tokens_total`, `vllm:prompt_tokens_total` | `m.total_prompt_tokens` |
| `vllm:prompt_tokens_cached_total`, `<ns>_cached_prefix_tokens_total` | `m.total_cached_prefix_tokens` |
| `vllm:request_prefill_time_seconds_count` | `m.timed_prefills` |
| `vllm:request_prefill_time_seconds_sum` | `m.total_prefill_ms / 1000.0` |
| `vllm:request_prefill_kv_computed_tokens_sum` | `m.computed_prefill_tokens` |
| `<ns>_completion_tokens_total`, `vllm:generation_tokens_total` | `m.total_completion_tokens` |
| `<ns>_decode_tokens_per_second` | `m.last_decode_tok_s` |
| `<ns>_avg_decode_tokens_per_second` | `m.avg_decode_tok_s` |
| `<ns>_prefill_tokens_per_second` | `m.last_prefill_tok_s` |
| `<ns>_avg_prefill_tokens_per_second` | `m.avg_prefill_tok_s` |
| `<ns>_mtp_acceptance_rate`, `vllm:spec_decode_draft_acceptance_rate` | `m.mtp_acceptance_rate` |
| `<ns>_mtp_accepted_total` | `m.total_mtp_accepted` |
| `<ns>_mtp_proposed_total` | `m.total_mtp_proposed` |
| `<ns>_kv_pool_used_tokens`, `kv_pool_used_tokens` | `m.kv_pool_used_tokens` |
| `<ns>_kv_pool_total_tokens` | `m.kv_pool_total_tokens` |
| `<ns>_prefix_cache_entries` | `m.prefix_cache_entries` |
| `<ns>_uptime_seconds`, `chonk_uptime_seconds` | `m.uptime_seconds` |
| `<ns>_prompt_seconds_total` | `m.total_prefill_seconds` |
| `<ns>_generation_seconds_total` | `m.total_decode_seconds` |
| `<ns>_request_success_total`, `vllm:request_success` | `m.request_success_total` |
| `<ns>_scheduler_active_slots` | `m.scheduler.active_slots` |
| `<ns>_scheduler_prefilling_slots` | `m.scheduler.prefilling_slots` |
| `vllm:num_requests_running` | `m.scheduler.active_slots + m.scheduler.prefilling_slots` with a scheduler, otherwise `m.active_requests` |
| `<ns>_scheduler_total_completed` | `m.scheduler.total_completed` |
| `<ns>_scheduler_total_failed` | `m.scheduler.total_failed` |
| `<ns>_scheduler_total_cancelled` | `m.scheduler.total_cancelled` |
| `<ns>_scheduler_total_admitted` | `m.scheduler.total_admitted` |
| `<ns>_scheduler_total_batch_steps` | `m.scheduler.total_batch_steps` |
| `<ns>_scheduler_max_concurrent_batch` | `m.scheduler.max_concurrent_batch_observed` |
| `<ns>_think_guard_closes_total` | `m.scheduler.total_think_guard_closes` |
| `<ns>_rep_guard_stops_total` | `m.scheduler.total_rep_guard_stops` |
| `vllm:kv_cache_usage_perc` | `m.kv_pool_used_tokens / m.kv_pool_total_tokens`; 0 if the denominator is 0 |
| `<ns>_prefix_cache_hit_rate` | `m.total_cached_prefix_tokens / m.total_prompt_tokens`; 0 if the denominator is 0 |
| `<ns>_requests_by_finish_reason` | `m.finish_reason_counts` |
| `vllm:time_to_first_token_seconds` | `m.ttft_seconds` |
| `vllm:e2e_request_latency_seconds` | `m.e2e_seconds` |
| `vllm:request_queue_time_seconds` | `m.queue_seconds` |
| `<ns>_request_prefill_time_seconds` | `m.prefill_seconds` |
| `vllm:request_decode_time_seconds` | `m.decode_seconds` |
| `vllm:request_prompt_tokens` | `m.request_prompt_tokens` |
| `vllm:request_generation_tokens` | `m.request_generation_tokens` |


Per-request stderr logging is opt-in only (off by default, to keep the request hot path clean): set `SPARK_REQUEST_LOG=1` to print one `[spark.cu] req …` line per request.

## Core Engineering Breakthroughs (`v11.0` -> `v12.0`)

1. **Deterministic GDP PTX §8.10 Cross-SM Ring Barrier & Zero-Variance Fidelity (`v12.0`, `src/kernels_pdl_gdp_v8.cuh`, `src/prefill_mxfp8.cuh`)**
   - Eliminated a subtle cross-SM `__syncwarp()` + L1-cached `ld_na_f2_hint` race on `d_ssq_buf0/1` via single-thread ordered `ssq_w` writes before `st_rel_gpu_u32` + `ld.global.cg` L2-coherent loads, paired with cuBLASLt `NONE | COMPUTE_TYPE` reduction masking and deterministic cold-W prefill autotuning. Cut run-to-run NLL variance from `±0.028` to `0.0005` and tightened fidelity to **`+0.0110–0.0119` short / `+0.0102` 32K ΔNLL** (cleaner than SparkChonk 0.8.0's `+0.0127`) with contiguous split-2 `FUSED_GDP_BD=2` and `DSA_DROP_NORM=1` baked in natively.
2. **PA-MoE-Spec + EVICT Confidence-Gated Speculation + Measured-Rate Bandit (`v12.0`, `src/model.cu`, `src/mtp_adaptive.hpp`, `src/main.cpp`)**
   - Position-Aware MoE Speculation (`64` edge / `44` interior experts with zero-overhead no-op elimination on `B=4/6`), PA-aware EVICT confidence-gated skip (`80 B` `DFlashConfOut`), and a `118 tok/s` 3-round measured-rate bandit between DFlash2 and 3-Tap EAGLE-3 — pushing `v12-crown` to **`103.4 tok/s` Prose** (`+9 tok/s` over `v11.0.1`), **`254.3 tok/s` Structured**, **`14.25s` C4**, and **`99.4` SparkIndex**, while `v12-turbo` hits **`117.5 tok/s` Prose** and **`12/12` Quality** (`99.0` SparkIndex).
3. **`M <= 32` Fast Sparse-List MoE W2 + `tau_eff` NZ-Mask & Real `temp=1.0` Acceleration (`v12.0`, `src/kernels_mxfp4.cuh`, `src/model.cu`, PR #37)**
   - Widened the fast sparse-list MoE W2 kernel across `M <= 32` (eliminating the `4×` latency cliff at C4/C8), paired with PR #37's `top_k=512` sampling fix (`256 -> 512`), `seed=-1/0`, and `stop`/`stop_sequences` support — pushing **real `temp=1.0` C1 throughput to `120.0 tok/s` (`v12-crown`) / `121.2 tok/s` (`v12-turbo`)** and C8 aggregate to **`354.9 tok/s`**.
4. **Full Production Reliability, Observability & Community Hardening (`v11.0.3`–`v12.0`, PRs #24–#43)**
   - Idle-GPU TCP disconnect cancellation (`0% GPU` / `~13W` within `<= 100 ms`), Think-Guard long-horizon effort budgets (`high=8K / xhigh=16K / max=32K`), full vLLM-compatible `/metrics` histograms & metric-to-source mapping (`#24`, `#39`, `#42`), hardened JSON/HTTP parser (`#38`), order-independent `--preset` & DFlash slot invalidation (`#40`, `#41`), `--no-nvfp4-prefill` `WHT16_NVFP4` `kDecodeScratchCap` chunking fix (`5b7c025`), and 20 ARM64/macOS host test suites (`#43`).
5. **Bijective MXFP4 Bit-Plane `W1`, L2 `u8`-Rank DSA Indexer, 0-ULP `AffQ4Cert` LM Head & Native FP8 Pixtral Vision**
   - Exploits ReLU²'s ~85% MoE sparsity (`-41.7%` W1 DRAM, `0 B` spills, `0` odd UR descriptors), 4× L2-compacted DSA Top-2048 (`57.4s` for `24/24` needles up to 131K), 0-ULP certified LM head (`v12-lossless`), OpenAI + Anthropic `/v1/messages`, `[TOOL_CALLS]`, and `6–29 ms` warm prefix-cache replay up to 262K.

---

## SparkDash metrics

With the continuous batching scheduler, `GET /metrics` exposes live token counters.
`vllm:generation_tokens_total` advances as the scheduler emits tokens, including
accepted speculative tokens. Divide its change by elapsed wall time for aggregate
decode tokens per second. The native `spark_cu_decode_tokens_per_second` gauge
still describes the last completed request.

When a prefill finishes, `vllm:prompt_tokens_total` includes the entire prompt and
`vllm:prompt_tokens_cached_total` counts its reused prefix. For prefill throughput,
divide the change in `vllm:request_prefill_kv_computed_tokens_sum` by the change in
`vllm:request_prefill_time_seconds_sum` when `vllm:request_prefill_time_seconds_count`
advances. These sums exclude untimed prefills. The native prefill gauges also
exclude cached tokens. Request usage in API responses is unchanged.

Run the CPU regression test with the model's tokenizer. It scrapes the HTTP
server between decode steps and checks the counters after the stream closes.

```bash
make test_scheduler
./build/test_scheduler /path/to/tekken.json --metrics-only
```

## Reproducing Benchmarks & Unit Tests

```bash
# 1. Host & CUDA unit tests (all pass with 0 warnings on GB10)
#    Non-tokenizer host tests: `make test_host` (skips tokenizer tests unless TEKKEN_JSON is set)
TEKKEN_JSON=/path/to/tekken.json make test_host
make test_scratch_policy && ./build/test_scratch_policy
make test_mtp_adaptive && ./build/test_mtp_adaptive
make test_v11_env_chunk && ./build/test_v11_env_chunk
make test_suffix_automaton && ./build/test_suffix_automaton
make test_prefix_plan && ./build/test_prefix_plan
make test_kv_headroom && ./build/test_kv_headroom
make test_router_bias_fix && ./build/test_router_bias_fix

# 2. Tech2Wild 10-Category & SparkDash C1..C32
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite tech2wild --levels 1,2,3,4
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite sparkdash --levels 1,4,8,16,32 --prefill-tokens 8192

# 3. 7/7 Production Parity Suite (OpenClaw usage, HTTP 400 overflow, Tool Calls, Think-Guard, Vision, 35K Needle)
python3 benchmarks/test_parity.py --base-url http://127.0.0.1:8080 --needle-tokens 35000
```

---

## Commercial Support, Sponsorships & Custom Model Bring-Up

Using `spark.cu` in production on DGX Spark or Blackwell clusters, or looking for Day-1 native SM121a/SM120a bring-up for new open-weight architectures, multi-Spark TP2/TP4 deployments, or hardware/lab sponsorships? Reach out via **[@andginja on X](https://x.com/andginja)** or open a GitHub issue.

---

## Credits & Acknowledgments

- **Community Contributors:** **[@malvavisc0](https://github.com/malvavisc0)** (PRs #28, #37, #38, #40–#43: adaptive DFlash2 JSON hint, `top_k=512` & stop sequences, HTTP/JSON hardening, order-independent `--preset`, `/metrics` accounting, CI expansion & reviews), **[@cnsiva](https://github.com/cnsiva)** (PR #24: vLLM-compatible `/metrics` histograms & configurable namespace), **[@shuenrui](https://github.com/shuenrui)** (PR #39: Prometheus metric-to-source mapping docs), **[@WIVEB](https://github.com/WIVEB)** (PRs #25 & #26: DFlash scratch capacity/chunking, MoE Split-K router RAW fence, chunked Think-Guard `row_off`), **[@zolotas4](https://github.com/zolotas4)** (Issue #21 deep 1M-context diagnostics), **[@davidkinnes](https://github.com/davidkinnes)** (SparkDash live metrics), and **[@walterra](https://github.com/walterra)** / **[@Just1n12354](https://github.com/Just1n12354)** (production observability & schema/stability feedback).
- **Mistral AI** for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (hybrid GDP + DSA + 512-expert LatentMoE + MTP-3 + Pixtral Vision).
- **`tlwu`** for training and releasing the public `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` block-diffusion drafter.
- **Enntity (`SparkModelBench` / `sparkgov`)** & **Alex Ellis (`RigMark` / `RigMark Quality`)** for the open Ranked Protocol 5 benchmark suite.
- **[@Tech2Wild](https://x.com/Tech2Wild)** and **[@MiaAI_lab](https://x.com/MiaAI_lab)** for pioneering DGX Spark benchmarks.
- **Blackfrost Research** for `NemoChonk-Nano-95B-A7B-Preview-Derisked`.
- **EAGLE-3 / DFlash / HASS / QuIP# / QTIP / EoRA / FR-Spec / LExI** authors for foundational speculative decoding, quantization, and adaptive routing research.

## License

`spark.cu` engine source code is licensed under the **MIT License** ([LICENSE](LICENSE)). Model and drafter weights remain subject to their respective upstream licenses.
