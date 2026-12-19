# `spark.cu` Architecture & GB10 `sm_121a` Roofline Specification

`spark.cu` is a bare-metal C++17 + CUDA 13 (`sm_121a`, `aarch64`) inference engine engineered from scratch specifically for **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B-Preview`) on a single **NVIDIA DGX Spark (GB10)**.

- **Target Hardware:** NVIDIA GB10 (`sm_121a`, Blackwell architecture), 128 GB unified LPDDR5X @ **273 GB/s** peak memory bandwidth, **24 MiB L2 cache**, 20-core Grace ARMv9 CPU.
- **Target Model:** `NemoChonk-Nano-95B-A7B-Preview` (`95.2B` total / `~6.7B` active params, `63,283,851,710` bytes / `58.94 GiB` across 4 safetensors shards, `60,861` tensors, 1M context window, 3-token MTP speculative head, vision encoder excluded on text-only path).
- **Design Ethos:** Zero Python/PyTorch/vLLM runtime overhead, zero external C++ bloat (pure POSIX + C++17 + CUDA 13 + optional `cublasLt` for large prefill GEMMs), deterministic layer-by-layer mathematical verification before optimization, and full-graph CUDA Graph execution.

---

## 1. Exact Model Geometry (from `params.json` & `consolidated.safetensors.index.json`)

| Parameter | Value | Notes |
|---|---|---|
| Hidden dimension (`dim`) | `3,072` | Backbone width |
| Wide residual streams | `3` | `3 × 3,072 = 9,216` active residual width (`max_forget = 0.1`) |
| Vocabulary size (`vocab_size`) | `262,144` | Untied `tok_embeddings` & `output` (BF16; `unemb_logits_in_fp32 = true`) |
| Logical sublayers (`n_layers`) | `72` | Pattern: `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-` |
| Physical execution blocks | `44` + `1` MTP | `12` standalone GDP (`M`), `4` Dense MLP (`-`), `8` Shortcut-MoE+DSA (`*E`), `20` Shortcut-MoE+GDP (`ME`), `1` MTP block (`*E`, depth=3) |
| **GDP** (Gated DeltaProduct, `32` layers) | `24` QK/V heads, `d_qk=128`, `d_v=64`, `H=3` Householders, `conv=4` | `wq [3072,3072]`, `wk [9216,3072]`, `wv [4608,3072]`, `wo_gate [1536,3072]`, `wo [3072,1536]`, `w_decay [24,3072]`, `w_beta [72,3072]`. **BF16 in checkpoint.** State: `[24, 64, 128]` FP32 (`768 KiB/layer`) + conv `[16896, 3]` BF16 (`99 KiB/layer`). |
| **DSA** (Sparse MQA + Indexer, `8` + `1` MTP) | `16` Q heads, `1` KV head, `head_dim=256`, **NoPE**, `topk=2048` | Indexer: `4` heads, `dim=128`, FP8 indexer cache (`fp8_indexer=true`), FP8 KV cache (`fp8_kv_cache=true`, trunk). All 8 trunk DSA layers have `sharing=full` (layers `5, 12, 21, 30, 39, 48, 57, 64`). |
| **Dense MLP** (`4` layers: `1, 3, 69, 71`) | `hidden_dim = 12,288` | Non-gated clamped squared-ReLU: `w2(relu(16 * tanh(w1(x)/16))^2)`. **MXFP8 + UE8M0 block-32.** |
| **Latent Shortcut MoE** (`28` + `1` MTP) | `512` routed experts, `top_k = 10`, `latent = 768`, `expert_h = 4,096` | `routed_expert_down_proj [768, 3072]` (BF16) -> 10 active **MXFP4 E2M1 + UE8M0 block-32** experts (`w1 [4096, 768]`, `w2 [768, 4096]`, clamped `relu^2`) -> `routed_expert_norm` -> `routed_expert_up_proj [3072, 768]` (BF16) + 1 shared expert (`h=4096`, MXFP8). Score-space `NORMALIZED_SIGMOID` + `router_biases`, `routed_scale = 3.16`. |
| **MTP-3 Draft Head** (`1` repeated block, `depth = 3`) | `mtp_linear [3072, 6144]` (MXFP8) + 1 Shortcut-MoE+DSA block + shared `output.weight` | Runs outside wide residual streams (plain residual, `mtp_norm_e`, `mtp_norm_h`, `mtp_norm`). |

### Checkpoint Storage Reality (Verified Against Actual Shard Headers: `BF16=1328`, `F32=141`, `U8=59392`, `total_size = 63,283,851,710 B`)

| Weight Group | On-Disk Checkpoint Format | Runtime Format (Exact Mode) | Total Footprint (29 MoE + Trunk) |
|---|---|---|---|
| Routed MoE Experts (`29 × 512`) | Packed `U8` MXFP4 E2M1 + `U8` UE8M0 (`1 × 32`) | Zero-copy `U8` MXFP4 + `U8` UE8M0 | `49.63 GB` (`46.22 GiB`) |
| GDP Linear Attention (`32` layers) | Pure `BF16` (`no qscale_weight`; `A_log`/`dt_bias`/`o_norm` also `BF16`) | `BF16` (Exact) / Load-time `MXFP8` (`--quant-gdp fp8`, Speed Mode) | `3.95 GB` (`2.04 GB` in FP8) |
| Latent Projs & Routers (`29` layers) | `BF16` weights + `F32` `router_biases (512,)` | `BF16` (Exact) / Load-time `MXFP8` latent + `BF16` router | `0.36 GB` |
| Shared Experts (`29`), Dense MLP (`4`), DSA (`9`), `mtp_linear` | `BF16` `.weight` + `F32` `.qscale_weight (out, in/32)` | Quantized on load to `F8_E4M3` + `U8` UE8M0 (`1 × 32`) | `1.34 GB` (`F8+UE8M0`) |
| `tok_embeddings` + `output` (`lm_head`) | `BF16` (`2 × 262,144 × 3,072`) | `BF16` (Exact) / Exact Cauchy-Schwarz 2-pass pruned + FP8 | `3.22 GB` (`3.00 GiB`) |
| Vision Encoder (`vision_encoder.*`, `patch_merger.*`) | `BF16` (`274` tensors) | **Skipped** on text-only load (`0 B` in GPU memory) | `~1.7 GB` (not loaded) |

> **Key Memory Win:** Because `spark.cu` skips the vision tower on text-only serving and converts `qscale_weight` pairs directly to native 1-byte FP8 + UE8M0 during streaming load (while evicting OS page cache via `POSIX_FADV_DONTNEED`), total active model resident footprint is **~55.4 GiB** out of 128 GB unified RAM — leaving **>70 GiB** completely free for 1M-context FP8 KV cache, GDP state pools, and OS headroom!

---

## 2. Exact GB10 `sm_121a` Roofline & Per-Token Bandwidth Budget

Single-stream decode (`M=1`) and MTP-3 speculative verification (`M=4`) on GB10 are **strictly memory-bandwidth bound**:
- GB10 peak LPDDR5X bandwidth: **273 GB/s** (`254.25 GiB/s`).
- Practical sustained GEMV bandwidth on GB10 (80–84% efficiency with vectorized `uint4` loads and L2-aware scheduling): **~220–230 GB/s** (we use **225 GB/s** practical and **200 GB/s** conservative in our projections).
- Arithmetic intensity of `M=1` MXFP4 GEMV is `~3.8 FLOPs/B`, FP8 GEMV is `~1.9 FLOPs/B`, BF16 GEMV is `~1.0 FLOPs/B` — far below GB10's compute ridge point (`>100 FLOPs/B`). Therefore, **bytes read from LPDDR5X directly determine tok/s**.

### 2.1 Per-Token LPDDR5X Byte Budget (Short Context, No KV Read)

| Component | Exact Checkpoint Precision | % Share | Opt-FP8 Mode (`--quant-gdp fp8 --quant-lm-head fp8`) |
|---|---:|---:|---:|
| **GDP Weights** (32L, BF16 vs MXFP8) | **3,949.07 MB** | **48.2%** | **2,043.65 MB** |
| **LM Head** (`262,144 × 3,072`, BF16 vs MXFP8) | **1,610.61 MB** | **19.7%** | **830.47 MB** |
| **Routed MoE** (28L × 10 active experts, MXFP4+UE8M0) | 935.85 MB | 11.4% | 935.85 MB |
| **Shared Experts** (28L, MXFP8+UE8M0) | 726.66 MB | 8.9% | 726.66 MB |
| **Latent Projs + Router** (28L, BF16 vs MXFP8+BF16 router) | 352.32 MB | 4.3% | 222.58 MB |
| **Dense MLP** (4L, MXFP8+UE8M0) | 311.43 MB | 3.8% | 311.43 MB |
| **DSA Attention + Indexer** (8L, MXFP8+BF16) | 240.06 MB | 2.9% | 240.06 MB |
| **GDP Recurrent + Conv State R/W** (32L, FP32+BF16) | 56.82 MB | 0.7% | 56.82 MB |
| **Misc** (RMSNorms, wide-residual streams, embedding) | 2.00 MB | 0.0% | 2.00 MB |
| **TOTAL / TOKEN (No MTP)** | **8,184.82 MB (8.185 GB)** | **100.0%** | **5,375.10 MB (5.375 GB)** |
| **MTP-3 Single Draft Step** (1L body `121.43 MB` + `lm_head`) | `1,732.04 MB` (`~360 MB` pruned/draft-FP4 head) | — | `947.33 MB` (`~280 MB` pruned draft head) |

> **Long-Context KV Scaling (DSA `topk=2048`, 1 KV head, FP8):**
> - Sparse attention KV read (capped at `2048` tokens across all 8 DSA layers): `8 × 2048 × (256 + 256) × 1.03125 B` = **8.65 MB** (constant for any context up to 1M!).
> - FP8 Lightning Indexer K-scan (`4` heads, `dim=128`, 1-byte FP8 + scale): `8 × seq_len × 132 B` = **4.2 MB @ 4K**, **33.8 MB @ 32K**, **135 MB @ 128K** — negligible until >128K tokens!

### 2.2 Theoretical & Practical Single-Stream Throughput Ceilings

In **MTP-3 Speculative Decoding** (`depth = 3`), each round verifies **4 tokens in parallel (`M=4`)** through the 44-block trunk (reading ALL dense weights — GDP, DSA, Shared, Dense MLP, Latent, LM Head — **ONCE** for all 4 tokens, and ~30 unique routed experts/layer due to inter-token expert overlap, i.e. `+1.87 GB`), followed by **3 sequential MTP draft steps** (`1` block + draft LM head).

> **Critical Architectural Insight:** On a 262,144-vocab model, a naive BF16 LM head accounts for **93.0%** of every MTP draft step (`1,610.6 MB` out of `1,732.0 MB` -> `4.83 GB` wasted across 3 draft steps!). Because speculative verification guarantees **100% mathematically lossless** target-model output distribution regardless of how draft tokens are proposed, using a **2-pass Cauchy-Schwarz pruned / quantized draft LM head** (`~15%` read volume = `~240 MB/step`) cuts MTP-3 draft overhead by **6×** with **zero** accuracy loss!

| Configuration | Bytes / Round | Peak Roofline (`273 GB/s`) | Practical (`225 GB/s`, 82%) | Conservative (`200 GB/s`, 73%) |
|---|---:|---:|---:|---:|
| **Exact Mode — No MTP** (`1.0 tok/rnd`) | `8.185 GB` | **33.4 tok/s** | **27.5 tok/s** | 24.4 tok/s |
| **Exact Mode — MTP-3 (naive BF16 draft head)**, `2.5–3.2` acc | `15.253 GB` | **44.7 – 57.3 tok/s** | **36.9 – 47.2 tok/s** | 32.8 – 42.0 tok/s |
| **Exact Mode — MTP-3 + Lossless Pruned Draft Head**, `2.5–3.2` acc | `11.147 GB` | **61.2 – 78.4 tok/s** | **50.5 – 64.6 tok/s** | 44.9 – 57.4 tok/s |
| **Opt-FP8 Mode — No MTP** (`1.0 tok/rnd`) | `5.375 GB` | **50.8 tok/s** | **41.9 tok/s** | 37.2 tok/s |
| **Opt-FP8 Mode — MTP-3 (FP8 draft head)**, `2.5–3.2` acc | `10.089 GB` | **67.6 – 86.6 tok/s** | **55.8 – 71.4 tok/s** | 49.6 – 63.4 tok/s |
| **Opt-FP8 Mode — MTP-3 + Pruned Draft Head**, `2.5–3.2` acc | `8.090 GB` | **84.4 – 108.0 tok/s** | **69.5 – 89.0 tok/s** | 61.8 – 79.1 tok/s |
| **Speed Crown-Jewel — FP8 GDP + Pruned Trunk & Draft `lm_head` + MTP-3**, `2.5–3.2` acc | `~7.20 GB` (`~2.3 GB/tok`) | **94.8 – 121.3 tok/s** | **78.1 – 100.0 tok/s** | 69.4 – 88.9 tok/s |

**Bottom line:** On a single GB10 (273 GB/s), `spark.cu` targets **50–65 tok/s** in 100% Exact Checkpoint Precision, **78–100+ tok/s** in Load-Time FP8-GDP + Pruned `lm_head` + MTP-3 mode (and up to **130+ tok/s** if exploring MXFP4/INT4 GDP projections for decode)!

---

## 3. Clean C++17 / CUDA 13 Module Layout

Zero third-party framework bloat — pure POSIX/C++17 + CUDA 13 (`nvcc`, `cudart`, optional `cublasLt` for `M >= 16` prefill GEMMs):

```text
spark.cu/
├── Makefile                        # sm_121a build: fast (-O3 --use_fast_math) & exact (-DCHONK_EXACT_MATH=1 --fmad=false)
├── ARCHITECTURE.md                 # This document
├── src/
│   ├── json_min.hpp                # Zero-dependency fast recursive-descent JSON parser (~250 LOC)
│   ├── config.hpp                  # NemoChonkConfig parsed from params.json + 72->44 physical block compiler
│   ├── safetensors.hpp/.cpp        # Zero-copy mmap multi-shard loader + POSIX_FADV_DONTNEED + dtype metadata
│   ├── weights.hpp/.cu             # Unified-memory weight binder + streaming BF16+qscale -> MXFP8+UE8M0 pack
│   ├── state.hpp/.cu               # GDP FP32/conv state pool, DSA FP8 KV + indexer K cache, wide-residual buffers
│   ├── engine.hpp/.cu              # 44-block forward, MTP-3 draft/verify loop, CUDA Graph capture & replay
│   ├── tokenizer.hpp/.cpp          # Native ARMv9 C++17 tekken.json v15 BPE + special tokens ([THINK], tool calls)
│   ├── server.hpp/.cpp             # Native POSIX epoll HTTP/1.1 + SSE server (/v1/chat/completions, /v1/messages, /health, /models, /metrics)
│   ├── main.cpp                    # CLI entrypoint (serve / bench / verify-layer)
│   └── kernels/
│       ├── common.cuh              # sm_121a PTX helpers (cvt.rn.f16x2.e2m1x2, fp8x2, UE8M0, warp reductions, uint4 loads)
│       ├── gemv_mxfp4.cuh          # Warp-cooperative MXFP4 block-32 GEMV + fused MoE w1->clamped_relu2->w2->accum
│       ├── gemv_fp8.cuh            # Warp-cooperative FP8 E4M3 + UE8M0 block-32 GEMV (M=1..4) + cuBLASLt prefill bridge
│       ├── gemv_bf16.cuh           # Vectorized BF16 GEMV for GDP, latent projs, router, LM head + 2-pass pruned LM head
│       ├── wide_residual.cuh       # Fused 3-stream wide-residual write + next-read + RMSNorm
│       ├── gdp_fused.cuh           # Single-kernel 3-Householder GDP decode & MTP-3 multi-token verify (state in regs/SMEM)
│       ├── dsa_sparse_mqa.cuh      # Single-kernel 1-KV-head FP8 sparse-MQA + fused FP8 lightning indexer top-2048
│       └── moe_router.cuh          # Fused FP32 sigmoid + router_biases top-10 selection & normalization
└── tests/
    ├── test_loader.cpp             # Pure host C++17 unit test (params.json, index.json, synthetic mmap safetensors)
    ├── bench_mxfp4_fp8.cu          # Standalone sm_121a microbenchmark + CPU-FP32 exactness verifier (MXFP4 & FP8 GEMV)
    └── verify_golden.cu            # Layer-by-layer cosine-sim & max-abs-diff verifier vs PyTorch/vLLM reference dumps
```

---

## 4. GB10 `sm_121a` Optimization Roadmap (8 Core Pillars)

### Pillar 1: Zero-Copy Unified Memory Safetensors Loader (`src/safetensors.{hpp,cpp}`)
- **No double-buffering 59 GiB in RAM:** GB10 has a single 128 GB physical LPDDR5X pool shared by CPU and GPU. Copying 59 GiB from `mmap` page cache into `cudaMalloc` would peak at `~118 GiB` and trigger OOM thrashing!
- **Strategy:**
  1. `mmap(PROT_READ, MAP_PRIVATE)` each shard (`consolidated-0000{1..4}-of-00004.safetensors`) and parse its JSON header directly in memory.
  2. For weights consumed as-is (**MXFP4 routed experts = 46.22 GiB**, **BF16 GDP/latent/lm_head**): register the `mmap` regions directly with `cudaHostRegister(..., cudaHostRegisterReadOnly | cudaHostRegisterMapped)` (or stream-copy chunk-by-chunk into `cudaMallocManaged`/device allocations while calling `posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED)` + `madvise(..., MADV_DONTNEED)` after every 256 MiB chunk so OS page cache stays `<512 MiB`!).
  3. For `BF16 + qscale_weight` tensors (shared experts, dense MLPs, DSA, `mtp_linear`): stream-quantize on GPU in 64 MiB tiles directly into compact `F8_E4M3` + `U8` UE8M0 buffers, then immediately `DONTNEED` the source shard pages.
  4. Skip all `vision_encoder.*`, `patch_merger.*`, `vision_language_adapter.*` tensors completely on text-only launch (never fault those pages in!).

### Pillar 2: Warp-Cooperative MXFP4 E2M1 + UE8M0 Block-32 Fused MoE (`gemv_mxfp4.cuh`)
- **Data Layout (native checkpoint format — zero repacking!):**
  - `w1`: `[4096, 384]` `uint8_t` (each byte = 2 E2M1 nibbles: low nibble = even `k`, high nibble = odd `k`), `w1_scale`: `[4096, 24]` `uint8_t` (UE8M0: `2^(e - 127)` per 32 elements).
  - `w2`: `[768, 2048]` `uint8_t`, `w2_scale`: `[768, 128]` `uint8_t`.
- **128-bit Vectorized Inner Loop:**
  - One `uint4` (`ld.global.nc.v4.u32`) loads **16 bytes = 32 FP4 weights = EXACTLY ONE UE8M0 scale block**!
  - One `uint8_t` load fetches its UE8M0 exponent -> `float scale = __uint_as_float(uint32_t(e) << 23)`.
  - Unpack 16 bytes -> 32 weights using Blackwell hardware instruction **`cvt.rn.f16x2.e2m1x2`** (`__nv_cvt_fp4x2_to_halfraw2`), accumulate dot product across the 32 elements, multiply **once** by `scale`, and accumulate into FP32!
- **Fused Latent MoE Execution (10 Active Experts):**
  - For `M=1` decode: cache the tiny `[768]` latent activation vector (`1.5 KiB` BF16 / `3 KiB` FP32) in shared memory once per CTA.
  - **Pass 1 (Fused `w1` + Clamped Squared-ReLU):** Grid launches across `(10 active experts × 4096 output rows)`. Each warp computes `4` rows of `w1`, applies `y = (max(0, 16 * tanh(val / 16)))^2`, writes compact `[10, 4096]` intermediate (`80 KiB` total — stays **100% resident in GB10's 24 MiB L2 cache**!).
  - **Pass 2 (Fused `w2` + Weighted Reduce across 10 experts):** Each CTA owns rows of `[768]` output, loops over all `10` active experts reading `[10, 4096]` straight out of L2, multiplies by `topk_weight[e]`, and reduces in registers before writing `[768]` FP32 once (zero `atomicAdd` contention!).
  - For `M=4` (MTP-3 verify): deduplicate/sort `(expert_id, token_idx)` pairs so any expert shared by 2–4 tokens reads its MXFP4 weights **ONCE** from LPDDR5X!

### Pillar 3: Custom FP8 E4M3 + UE8M0 Block-32 GEMV (`M=1..4`) & Prefill Tensor Cores (`M>=16`)
- **Decode (`M=1..4`):**
  - Two `uint4` loads (`32 bytes = 32 FP8 E4M3 weights`) = **EXACTLY ONE UE8M0 scale block**.
  - Convert pairs via hardware `__nv_cvt_fp8x2_to_halfraw2` (`cvt.rn.f16x2.e4m3x2`), dot with shared-memory cached input vector(s) `x[0..M-1]`, multiply once per 32-element block by UE8M0 scale, accumulate in FP32.
  - For `M=4` verify, load each `uint4` weight chunk **once** and multiply-accumulate against all 4 token vectors in registers (`4×` effective bandwidth amplification!).
- **Prefill (`M >= 16`):**
  - Dynamically quantize activations into block-32 MXFP8 (`F8_E4M3` + `UE8M0`), dispatch to Blackwell `mma.sync.aligned.m16n8k32` / `cublasLtMatmul` FP8 Tensor Cores (>100 TFLOPS FP8 on GB10 -> 10K-token prefill in `<2` seconds!).

### Pillar 4: Single-Kernel Fused 3-Householder GDP Decode & MTP-3 Verify (`gdp_fused.cuh`)
- **Why Fusion Matters:** Each GDP layer has `24` heads with recurrent state `S_h` of shape `[v_dim=64, k_dim=128]` in FP32 = **`32 KiB` per head** (`768 KiB` per layer).
- **Zero-Spill Register/SMEM Resident Design:**
  - Launch `grid = 24` CTAs (1 CTA per head, `256` threads = 8 warps per CTA).
  - Each thread owns `32` FP32 state elements (`256 × 32 = 8,192` floats = entire `64 × 128` matrix resident in registers, or `32 KiB` in SMEM double-buffered!).
  - In **ONE kernel launch** per GDP layer (and across all `M=4` verify tokens in MTP-3!):
    1. Update `conv1d` (`k=4`) ring buffer for `q, k[0..2], v[0..2]` + `SiLU`.
    2. L2-normalize `q` and `k[0..2]` via warp butterfly reduction (`__shfl_xor_sync`).
    3. Compute softplus decay `g = exp(-exp(A_log) * softplus(decay + dt_bias))` and `beta[0..2] = sigmoid(...)`.
    4. Execute **all 3 Householder delta-rule updates** sequentially on the in-register `S_h`:
       - Apply decay `S_h *= g` (on step 0 or per-step per exact spec — verified against `gdp.py`).
       - For `h = 0, 1, 2`: `v_pred = S_h @ k_h`, `delta = beta_h * (v_h - v_pred)`, `S_h += outer(delta, k_h)`.
    5. Compute output `o = S_h @ q`, apply Mamba-2 gated RMSNorm (`o_norm(o) * silu(wo_gate)`).
    6. Write updated `S_h` back to global memory **ONCE** (for MTP-3 verify, checkpoint per-token slots or only commit accepted slot `S_h`!).
  - Result: `S_h` traffic is strictly `1×` read + `1×` write (`56.8 MB` total across all 32 layers = `<0.25 ms`!).

### Pillar 5: Single-Kernel 8-Layer 1-KV-Head DSA Sparse-MQA + FP8 Lightning Indexer (`dsa_sparse_mqa.cuh`)
- Only **8 trunk layers + 1 MTP layer** have attention, ALL with **1 KV head** (`head_dim=256`, **NoPE**, `16` Q heads).
- **FP8 Lightning Indexer (`4` heads, `dim=128`):**
  - Single fused kernel scans the per-layer FP8 indexer K cache (`[seq_len, 128]` FP8 + UE8M0 scales) in vectorized `uint4` bursts, computes `sum_{h=0..3} w_h * relu(q_h · k_t)`, and maintains a warp-parallel top-`2048` bitonic/radix heap directly in shared memory (no separate sort launch when `seq_len <= 2048`, skip indexer completely and attend densely!).
- **Single-Kernel Sparse-MQA Decode:**
  - All `16` Q heads share the **exact same 1 KV head** (`[2048, 256]` FP8 K + `[2048, 256]` FP8 V)!
  - One CTA group loads each selected `(K_t, V_t)` pair **ONCE** and computes online-softmax attention for all `16` Q heads simultaneously in registers (`16×` KV bandwidth reuse!).

### Pillar 6: Full-Graph CUDA Graph Capture (Decode + MTP-3 Verify)
- 44 trunk blocks × ~8–10 kernels/block = ~400 kernel launches per token. At ~5 µs CPU launch overhead each, eager launching wastes `~2 ms/tok` (and stalls on Grace ARMv9).
- **Zero-Overhead Graph Architecture:**
  - Capture two static CUDA Graphs once at startup:
    1. `graph_decode_m1`: full 44-block forward + LM head (for `M=1` / fallback).
    2. `graph_mtp3_round`: `M=4` trunk verify + device-side acceptance/state-commit kernel + `3×` MTP draft step!
  - All dynamic metadata (`token_ids`, `seq_len`, `kv_write_pos`, `accepted_count`) live in fixed device-resident control structs updated via a single `cudaMemcpyAsync` before `cudaGraphLaunch` — **zero CPU-GPU syncs** inside a decode round!

### Pillar 7: L2-Friendly & Lossless Pruned `lm_head` (`vocab = 262,144`)
- `output.weight` (`262,144 × 3,072` BF16 = `1.61 GB`) is the #2 bandwidth consumer (19.7% of trunk decode, **93%** of every MTP draft step!).
- **Three progressive optimizations:**
  1. **Batched `M=4` Verify GEMV:** Read `output.weight` ONCE for all 4 verified tokens (`4×` amortization -> `402 MB/tok`).
  2. **Lossless Draft LM Head for MTP-3:** Maintain a compact draft projection (MXFP4 `0.43 GB` or 2-stage coarse-norm/top-K shortlist `~0.20 GB`) used ONLY to propose draft tokens during the 3 MTP steps. Target verification uses the full exact LM head, so output distribution is **100% mathematically identical**!
  3. **Optional Exact Cauchy-Schwarz 2-Pass Pruning (`M=1` greedy/top-p):** Precompute row L2 norms `||W_v||_2` (`1 MB`, L2-resident) + 128-dim SVD/random-projection sketch (`64 MB`) to provably prune >80% of vocabulary rows that cannot enter top-k — exact to the last bit!

### Pillar 8: Native C++17 HTTP/SSE Server + ARMv9 `tekken.json` v15 Tokenizer
- Single static binary `spark.cu` serving OpenAI (`/v1/chat/completions`, `/v1/models`) and Anthropic (`/v1/messages`) streaming SSE endpoints + `/health` + `/metrics` (Prometheus tok/s, MTP acceptance rate, KV utilization, GB/s achieved).
- Native ARMv9 NEON-accelerated `tekken.json` v15 byte-level BPE tokenizer with full special-token handling (`[THINK]` / `[/THINK]` reasoning stream separation and `[TOOL_CALLS]` JSON parser).

---

## 5. Verification Discipline (Zero-Tolerance Correctness First)

1. **Exact Build Mode (`make EXACT=1`):** Compiles with `-DCHONK_EXACT_MATH=1 --fmad=false` (no `--use_fast_math`).
2. **Micro-Kernel Unit Proofs (`tests/bench_mxfp4_fp8.cu`):** Every MXFP4 and FP8 GEMV kernel is verified element-by-element against a CPU FP64/FP32 reference (`max_abs_err < 1e-4`, `cosine_sim > 0.999999`) BEFORE benchmarking GB/s.
3. **Layer-by-Layer Golden Reference Verification:** Dump intermediate tensors from PyTorch/vLLM on a fixed prompt for Layer 0 (GDP), Layer 1 (Dense MLP), Layer 5 (Shortcut-MoE + DSA), Layer 7 (Shortcut-MoE + GDP), full 72-layer logits, and MTP-3 draft logits. Assert cosine similarity `> 0.9999` and identical greedy argmax tokens before enabling `--use_fast_math`, CUDA Graphs, or Opt-FP8.
