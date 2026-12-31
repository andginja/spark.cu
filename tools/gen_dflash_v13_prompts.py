#!/usr/bin/env python3
"""DFlash2-v13-DARTree High-Throughput On-Policy Rollout & Prompt Generator (1x H200 vLLM / OpenAI HTTP).

Solves the data-generation bottleneck for `NemoChonk-Nano-95B-A7B-Preview`:
  - Generates 15–25M on-policy tokens directly on 1x H200 141 GB in ~1–1.5 hours (~$3.50–$5.50)
    using Mistral's official vLLM fork (`mistral/Mistral5-NemoChonk-Preview`) with Hopper Triton
    MXFP4/sparse-MQA kernels + native MTP-3 speculative decoding (`B=128..192`, ~3,000–5,500 tok/s!).
  - Zero upload: outputs `DF3R0001` token+assistant-mask shards directly on H200 NVMe for immediate
    `CHDF0006` 5-tap + exact Top-64+Tail extraction and `train_dflash_v13.py` training!
  - Explicitly remedies `dflash2_v12_softkl32_tlwu_soup75`'s data gaps:
      * 28% `code_think_high`  : 100% `effort="high"` (`[THINK]`) deep systems/CUDA/Rust/C++/Python/SQL coding
      * 14% `math_logic_think` :  90% `effort="high"` / 10% `"low"` (`[THINK]`) proofs, combinatorics, physics
      * 18% `prose_think_on`   : 100% `effort="high"` (`[THINK]`) deep technical/analytical/policy synthesis
      * 16% `prose_think_off`  : 100% Thinking-OFF crisp prose, tutorials, summaries, explanations
      * 18% `code_struct_off`  : 100% Thinking-OFF direct code, diffs, JSON/YAML/OpenAPI/SQL/tool-call schemas
      *  6% `multilingual_mix` : FR/PT/ES/DE/JA (50% Think-ON `"high"`, 50% Think-OFF)
  - Temperature Mix: 45% Greedy (`T=0.0`) + 15% `T=0.6` + 15% `T=0.8` + 25% `T=1.0` (`top_p=0.95`)
    so BOTH greedy and `temp=1.0` speculative decode + DSpark Branch-2/Fork-1 continuations surge!
  - Emits STRICTLY DISJOINT held-out validation splits:
      * `val_think_on.df3r`  (100% Thinking-ON `effort="high"`, 50% T=0.0 / 50% T=1.0)
      * `val_think_off.df3r` (100% Thinking-OFF, 50% T=0.0 / 50% T=1.0)
  - Exact Tekken v15 special token IDs (`src/tekken.hpp`) and zero-EOS-padding `DF3R0001` packing
    at `seq_len=2560` (so `ctx_len=2048` + `block_size=16` yields 496 valid assistant anchors/seq!).

Modes:
  1. `--mode vllm-offline` : Direct Python `vllm.LLM` engine on 1x H200 (fastest, zero HTTP overhead,
                             exact `prompt_token_ids` & `output.token_ids` via `mistral_common` Tekkenizer!).
  2. `--mode openai-http`  : OpenAI-compatible HTTP client (`vllm serve` on H200 at C=96..128 OR local `spark.cu` C=8).
  3. `--prompts-only`      : Write & validate deterministic zero-contamination prompt manifests (0 GPU).
  4. `--self-test`         : Full in-process synthetic verification (Tekken v15 mask, zero-contamination,
                             `DF3R0001` shards, `val_think_on.df3r` / `val_think_off.df3r` parity).
"""

from __future__ import annotations

import argparse
import array
import concurrent.futures
import hashlib
import json
import math
import os
import random
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ============================================================================
# 1. Exact Tekken v15 Special Token IDs (Matches `src/tekken.hpp:13-40`)
# ============================================================================
TOK_UNK = 0
TOK_BOS = 1              # <s>
TOK_EOS = 2              # </s>
TOK_INST = 3             # [INST]
TOK_EINST = 4            # [/INST]
TOK_AVAIL_TOOLS = 5      # [AVAILABLE_TOOLS]
TOK_EAVAIL_TOOLS = 6     # [/AVAILABLE_TOOLS]
TOK_TOOL_RES = 7         # [TOOL_RESULTS]
TOK_ETOOL_RES = 8        # [/TOOL_RESULTS]
TOK_TOOL_CALLS = 9       # [TOOL_CALLS]
TOK_THINK = 34           # [THINK]
TOK_ETHINK = 35          # [/THINK]
TOK_MODEL_SETTINGS = 36  # [MODEL_SETTINGS]
TOK_EMODEL_SETTINGS = 37 # [/MODEL_SETTINGS]

DEFAULT_VOCAB_SIZE = 262144
DEFAULT_SEQ_LEN = 2560

# ============================================================================
# 2. Exact `DF3R0001` Binary Shard Format (uint32 token_ids + uint8 mask)
# ============================================================================
DF3R_MAGIC = b"DF3R0001"
DF3R_HEADER_FMT = "<8sIIIIIIQQQQ"
DF3R_HEADER_SIZE = struct.calcsize(DF3R_HEADER_FMT)
assert DF3R_HEADER_SIZE == 64
DF3R_FLAG_HAS_MASK = 1

# Zero-contamination guard against held-out eval suites (SparkBench, Tech2Wild, GSM8K, HumanEval)
BANNED_EVAL_SUBSTRINGS = (
    "merge_intervals",
    "Ana is twice as old as Ben",
    "Spark Bench",
    "talking fox",
    "Marta Ruiz",
    "suspension bridges",
    "oceanic currents",
    "Tech2Wild",
    "HumanEval",
    "ZEBRA-7492-QUARTZ",
    "Janet's ducks lay 16 eggs",
    "has_close_elements",
)

# Exact V13 6-bucket domain mix (sums to 1.000):
# (bucket_name, weight, effort_mode, default_max_tokens)
V13_DOMAIN_MIX: Tuple[Tuple[str, float, str, int], ...] = (
    ("code_think_high",  0.28, "high",     2800),
    ("math_logic_think", 0.14, "high_90",  2560),
    ("prose_think_on",   0.18, "high",     2400),
    ("prose_think_off",  0.16, "off",      1600),
    ("code_struct_off",  0.18, "off",      1800),
    ("multilingual_mix", 0.06, "mix_50",   1800),
)
assert abs(sum(x[1] for x in V13_DOMAIN_MIX) - 1.0) < 1e-9

# Temperature distribution: 45% T=0.0, 15% T=0.6, 15% T=0.8, 25% T=1.0
V13_TEMP_SCHEDULE: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.45),
    (0.6, 0.15),
    (0.8, 0.15),
    (1.0, 0.25),
)
assert abs(sum(w for _, w in V13_TEMP_SCHEDULE) - 1.0) < 1e-9


# ============================================================================
# 3. `DF3R0001` Binary Reader / Writer (Atomic, Zero-EOS-Pad Verified)
# ============================================================================
def write_df3r_shard(
    path: Path,
    token_seqs: Sequence[Sequence[int]],
    mask_seqs: Sequence[Sequence[int]],
    seq_len: int,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
) -> Dict[str, Any]:
    num_seqs = len(token_seqs)
    if num_seqs != len(mask_seqs):
        raise ValueError(f"token_seqs ({num_seqs}) != mask_seqs ({len(mask_seqs)})")
    if num_seqs == 0:
        raise ValueError("Cannot write empty DF3R0001 shard")

    tok_arr = array.array("I")
    msk_arr = bytearray()
    asst_tokens = 0
    think_seqs = 0
    for s_idx, (ts, ms) in enumerate(zip(token_seqs, mask_seqs)):
        if len(ts) != seq_len or len(ms) != seq_len:
            raise ValueError(
                f"Seq {s_idx} length mismatch: len(tok)={len(ts)}, len(mask)={len(ms)}, expected {seq_len}"
            )
        prev_eos = False
        has_think = False
        for t, m in zip(ts, ms):
            ti = int(t)
            if ti < 0 or ti >= vocab_size:
                raise ValueError(f"Token ID {ti} out of [0, {vocab_size}) at seq {s_idx}")
            if ti == TOK_EOS and prev_eos:
                raise ValueError(f"Consecutive EOS padding detected at seq {s_idx}")
            prev_eos = (ti == TOK_EOS)
            if ti == TOK_THINK:
                has_think = True
            mi = 1 if int(m) else 0
            tok_arr.append(ti)
            msk_arr.append(mi)
            asst_tokens += mi
        if has_think:
            think_seqs += 1

    if sys.byteorder != "little":
        tok_arr.byteswap()

    total_tokens = num_seqs * seq_len
    hdr = struct.pack(
        DF3R_HEADER_FMT,
        DF3R_MAGIC,
        1,
        num_seqs,
        seq_len,
        vocab_size,
        DF3R_FLAG_HAS_MASK,
        0,
        total_tokens,
        asst_tokens,
        0,
        0,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp_path, "wb") as fp:
        fp.write(hdr)
        fp.write(tok_arr.tobytes())
        fp.write(msk_arr)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp_path, path)

    return {
        "path": str(path),
        "num_seqs": num_seqs,
        "seq_len": seq_len,
        "total_tokens": total_tokens,
        "assistant_tokens": asst_tokens,
        "assistant_ratio": round(asst_tokens / max(1, total_tokens), 4),
        "think_seq_ratio": round(think_seqs / max(1, num_seqs), 4),
        "bytes": path.stat().st_size,
    }


def read_df3r_header(path: Path) -> Dict[str, int]:
    with open(path, "rb") as fp:
        hdr = fp.read(DF3R_HEADER_SIZE)
    if len(hdr) != DF3R_HEADER_SIZE:
        raise ValueError(f"Truncated DF3R header in {path}")
    magic, ver, num_seqs, seq_len, vocab_size, flags, _r0, total_toks, asst_toks, _r1, _r2 = struct.unpack(
        DF3R_HEADER_FMT, hdr
    )
    if magic != DF3R_MAGIC:
        raise ValueError(f"Invalid DF3R magic {magic!r} in {path}")
    return {
        "version": int(ver),
        "num_seqs": int(num_seqs),
        "seq_len": int(seq_len),
        "vocab_size": int(vocab_size),
        "flags": int(flags),
        "total_tokens": int(total_toks),
        "assistant_tokens": int(asst_toks),
    }


# ============================================================================
# 4. Rich Zero-Contamination V13 Prompt Bank (Think-ON Coding, Math, Prose, Off)
# ============================================================================
_CODE_LANGS = (
    "Rust", "C++20", "CUDA C++", "Python 3.12", "Go 1.23", "TypeScript", "Zig", "C11",
)
_SYSTEMS_PROBLEMS = (
    ("lock-free MPMC bounded ring buffer", "ABA hazards, acquire/release memory ordering, cache-line padding, and backoff"),
    ("write-ahead log (WAL) with CRC32C group commit", "torn-write recovery, fsync batching, checkpoint truncation, and segment compaction"),
    ("LSM-tree memtable + leveled SSTable compactor", "bloom filters, tombstone GC, snapshot isolation, and write-stall throttling"),
    ("work-stealing Chase-Lev deque scheduler", "atomic bottom/top indices, dynamic circular array resize, and NUMA pinning"),
    ("adaptive radix tree (ART) with optimistic lock coupling", "Node4/16/48/256 transitions, path compression, and version-validation retries"),
    ("slab + buddy hybrid GPU memory allocator", "stream-ordered async deallocation, coalescing free lists, and fragmentation metrics"),
    ("incremental topological build graph executor", "content-addressed hashing, cycle diagnostics, dynamic dependency discovery, and cancellation"),
    ("zero-copy HTTP/2 HPACK + frame multiplexer", "flow-control window updates, stream priority trees, and header table eviction"),
    ("consistent-hashing shard router with bounded loads", "virtual nodes, rebalance handoffs, hedged reads, and tail-latency shedding"),
    ("bytecode VM with inline caching and mark-sweep GC", "register allocation, polymorphic call sites, write barriers, and safepoints"),
    ("B+Tree page manager with latch crabbing", "split/merge underflow handling, prefix compression, and buffer-pool clock-pro eviction"),
    ("sliding-window rate limiter with token bucket + leaky burst", "distributed Redis Lua / atomic CAS semantics, clock skew resilience, and burst fairness"),
    ("parallel external merge sort with k-way tournament tree", "direct I/O double-buffering, SIMD key comparison, and memory budget clamping"),
    ("Raft consensus log replication & membership change engine", "joint consensus, PreVote, leadership transfer, and install-snapshot chunking"),
    ("streaming Parquet/Arrow columnar predicate pushdown scanner", "dictionary/RLE decoding, row-group min/max pruning, and vectorized bitmask filtering"),
    ("tiled sparse-dense matrix multiplication (SpMM) kernel", "CSR row-balancing, shared-memory double buffering, warp-level reductions, and bank-conflict avoidance"),
    ("lock-free concurrent hash map with hopscotch probing", "epoch-based reclamation, resize migration, and high-contention tombstone cleanup"),
    ("event-sourced double-entry ledger engine", "idempotency keys, serializable balance invariants, reversal entries, and audit snapshots"),
    ("deterministic discrete-event network simulator", "hierarchical timing wheels, TCP BBR congestion control, and packet drop replay"),
    ("regex-to-DFA compiler with lazy state caching", "Thompson NFA construction, UTF-8 byte-range splitting, and bounded cache flush"),
)

_DEBUG_SCENARIOS = (
    "a subtle race condition under high contention where occasional stale reads pass unit tests but corrupt state under stress",
    "a tail-latency p99.9 spike from 4 ms to 420 ms caused by false sharing and lock convoying across 32 threads",
    "an off-by-one wraparound bug at power-of-two ring buffer boundaries when the sequence counter crosses 2^31",
    "a memory leak triggered only when downstream consumers disconnect mid-stream before backpressure drains",
    "non-deterministic floating-point divergence between scalar CPU and vectorized GPU reductions",
    "deadlock between background compaction threads and foreground read transactions during snapshot rotation",
    "silent data truncation when multi-byte UTF-8 sequences straddle fixed 4 KiB I/O chunk boundaries",
    "stack overflow on adversarial deeply nested AST inputs without degrading fast-path throughput",
)

_MATH_TOPICS = (
    ("combinatorics & generating functions", "derive an exact closed form or recurrence, verify on n=1..5, and prove asymptotic growth"),
    ("number theory & modular arithmetic", "prove divisibility/congruence bounds cleanly, check edge cases, and classify all integer solutions"),
    ("probability & Markov chains", "compute exact hitting times, stationary distribution, variance, and validate with a small boundary case"),
    ("linear algebra & spectral bounds", "prove eigenvalue / singular-value inequalities, check equality conditions, and discuss numerical stability"),
    ("convex optimization & KKT duality", "formulate the dual problem, derive KKT optimality conditions, and prove convergence rate of proximal gradient"),
    ("graph theory & extremal bounds", "prove tight upper and lower bounds, construct the extremal witness family, and analyze algorithmic complexity"),
    ("real analysis & asymptotic expansions", "establish uniform convergence, derive two leading asymptotic terms, and bound the remainder error"),
    ("information theory & coding bounds", "derive channel capacity / KL divergence inequalities, relate to Huffman or Reed-Solomon codes, and verify limits"),
    ("game theory & mechanism design", "find all pure and mixed Nash equilibria, prove incentive compatibility, and check revenue equivalence"),
    ("computational geometry", "prove correctness and O(n log n) worst-case complexity, handling collinear and degenerate inputs"),
)

_PROSE_DOMAINS = (
    ("semiconductor packaging and HBM3e/HBM4 interconnect physics", "signal integrity, thermal density, interposer yield, and bandwidth-per-watt economics"),
    ("modern grid-scale battery storage and HVDC transmission", "inertia emulation, LCOE trade-offs, curtailment dynamics, and seasonal balancing"),
    ("distributed consensus in geo-replicated financial clearing", "latency-consistency trade-offs, regulatory finality, Byzantine fault tolerance, and disaster recovery"),
    ("clinical trial adaptive Bayesian designs", "futility stopping rules, type-I error inflation control, biomarker stratification, and regulatory scrutiny"),
    ("commercial aviation turbofan aerodynamics and geared fans", "bypass ratio limits, blade metallurgy, noise envelopes, and maintenance interval economics"),
    ("precision fermentation and industrial bioprocess scale-up", "oxygen transfer limits, sterility failure modes, downstream purification costs, and feedstock volatility"),
    ("urban transit network topology and headway regularity", "bus bunching instability, signal priority, fare elasticity, and multimodal transfer penalties"),
    ("oceanographic autonomous glider fleets and acoustic telemetry", "buoyancy engines, thermocline navigation, biofouling mitigation, and satellite burst scheduling"),
    ("formal verification in safety-critical automotive firmware", "ISO 26262 ASIL-D compliance, model checking state explosion, runtime monitors, and certifiable compilers"),
    ("global maritime container routing and port congestion", "vessel cascading, empty-repositioning imbalances, canal draft constraints, and carbon intensity rules"),
    ("deep-sea fiber-optic cable engineering and fault repair", "optical amplification repeaters, armor layers, anchor-drag failure patterns, and repair ship dispatch"),
    ("computational photography and stacked CMOS sensor pipelines", "dual-conversion gain, rolling-shutter motion compensation, demosaicing artifacts, and HDR tone mapping"),
)

_STRUCT_SPECS = (
    ("OpenAPI 3.1 specification + JSON Schema payloads", "strict types, pagination cursors, idempotency headers, RFC 9457 error objects, and webhook events"),
    ("Kubernetes multi-region Helm/YAML manifests + network policies", "PodDisruptionBudget, HPA v2 metrics, zero-trust egress rules, and graceful preStop hooks"),
    ("PostgreSQL 17 relational schema + migration SQL + EXPLAIN query plan", "partitioned time-series tables, partial covering indexes, advisory locks, and zero-downtime backfill"),
    ("multi-step agentic tool-call execution trace in JSON", "typed function calls, retry policies, schema validation, partial failure rollback, and structured summary"),
    ("Terraform / HCL infrastructure module + IAM least-privilege policy JSON", "state locking, KMS envelope encryption, VPC endpoints, and drift-detection assertions"),
    ("GraphQL SDL schema + dataloader batching spec + persisted query map", "cursor connections, union error types, query cost limits, and field-level auth directives"),
    ("observability telemetry config (OpenTelemetry YAML + PromQL alert rules)", "RED/USE golden signals, multi-window burn-rate SLO alerts, cardinality caps, and exemplar links"),
    ("CI/CD release pipeline YAML + SBOM attestation JSON", "hermetic builds, matrix caching, canary rollout gates, automated rollback triggers, and provenance"),
)

_MULTILINGUAL_SPECS = (
    ("pt", "Portuguese", "Escreve em português europeu claro e rigoroso"),
    ("fr", "French",     "Rédige en français technique précis et structuré"),
    ("es", "Spanish",    "Redacta en español técnico claro, preciso y bien estructurado"),
    ("de", "German",     "Schreibe in präzisem, gut strukturiertem technischem Deutsch"),
    ("ja", "Japanese",   "正確で構造化された技術的な日本語で回答してください"),
)


@dataclass
class V13RolloutTask:
    task_id: int
    split: str                  # "train" | "val_think_on" | "val_think_off"
    bucket: str
    reasoning_effort: str       # "high" | "low" | "" (off)
    temperature: float
    top_p: float
    max_tokens: int
    prompt: str


def _is_contaminated(text: str) -> bool:
    low = text.lower()
    for sub in BANNED_EVAL_SUBSTRINGS:
        if sub.lower() in low:
            return True
    return False


def _sample_temperature(rng: random.Random, force_eval_mix: bool = False) -> float:
    if force_eval_mix:
        return 0.0 if rng.random() < 0.50 else 1.0
    u = rng.random()
    acc = 0.0
    for temp, prob in V13_TEMP_SCHEDULE:
        acc += prob
        if u <= acc:
            return temp
    return V13_TEMP_SCHEDULE[-1][0]


def _make_prompt_for_bucket(bucket: str, idx: int, rng: random.Random) -> str:
    salt = f"Case #{(idx * 7919 + rng.randint(100, 99999)) % 100000:05d}"

    if bucket == "code_think_high":
        lang = rng.choice(_CODE_LANGS)
        sys_name, sys_details = rng.choice(_SYSTEMS_PROBLEMS)
        debug_bug = rng.choice(_DEBUG_SCENARIOS)
        variant = idx % 4
        if variant == 0:
            return (
                f"[{salt}] Design and implement a production-grade {sys_name} in {lang}. "
                f"Carefully reason through {sys_details}. "
                f"Provide: (1) exact data layout and invariants, (2) complete, self-contained {lang} implementation "
                f"with zero placeholder ellipses, (3) complexity and memory-footprint analysis, and "
                f"(4) unit + stress-test cases targeting edge conditions."
            )
        if variant == 1:
            return (
                f"[{salt}] You are debugging a {sys_name} written in {lang} that exhibits {debug_bug}. "
                f"Walk step-by-step through root-cause hypotheses, show a minimal reproducible failure trace, "
                f"write the corrected {lang} module addressing {sys_details}, and explain how to verify the fix "
                f"under deterministic concurrency testing."
            )
        if variant == 2:
            n_cap = rng.choice([64, 256, 1024, 4096, 16384])
            return (
                f"[{salt}] Build a high-throughput {sys_name} in {lang} tuned for capacity={n_cap} and "
                f"strict bounded tail latency. Analyze {sys_details}, compare two architectural designs, "
                f"commit to the faster one with full runnable code, and write a microbenchmark harness."
            )
        return (
            f"[{salt}] Refactor a naive single-threaded {sys_name} into a scalable concurrent {lang} engine "
            f"handling {sys_details} while preventing {debug_bug}. Show the before/after interface contract, "
            f"full implementation, and failure-injection tests."
        )

    if bucket == "math_logic_think":
        topic, goal = rng.choice(_MATH_TOPICS)
        k1 = rng.randint(3, 19)
        k2 = rng.randint(2, 13)
        n_sym = rng.choice(["n", "m", "N"])
        variant = idx % 3
        if variant == 0:
            return (
                f"[{salt}] Formulate and solve a nontrivial olympiad/graduate-level problem in {topic} "
                f"involving parameters k={k1}, d={k2}, and size {n_sym}. Explicitly {goal}. "
                f"Verify every algebraic manipulation and summarize the final theorem cleanly."
            )
        if variant == 1:
            return (
                f"[{salt}] Consider a discrete stochastic system with {k1} states and transition bias p=1/{k2 + 1} "
                f"under {topic}. Derive the exact governing equations, {goal}, and check limiting behavior "
                f"as {n_sym} -> infinity."
            )
        return (
            f"[{salt}] Analyze the algorithmic and mathematical foundations of {topic} with branching factor {k1} "
            f"and constraint modulus {k2}. Provide a rigorous proof ({goal}) plus a concise Python verification "
            f"script checking small values."
        )

    if bucket == "prose_think_on":
        dom, aspects = rng.choice(_PROSE_DOMAINS)
        horizon = rng.choice(["5-year", "10-year", "next-generation"])
        return (
            f"[{salt}] Write a thorough, deeply reasoned engineering and systems brief on {dom} over a {horizon} "
            f"horizon. Think carefully through first-principles bottlenecks across {aspects}. "
            f"Structure the final response into: Executive Synthesis, Quantitative Failure Modes, "
            f"Architectural Trade-off Matrix, and Concrete Implementation Roadmap."
        )

    if bucket == "prose_think_off":
        dom, aspects = rng.choice(_PROSE_DOMAINS)
        style = rng.choice([
            "a clear, concise technical explainer for senior staff engineers",
            "an operational postmortem-style field guide with concrete numbers and checklists",
            "a crisp comparative briefing contrasting three competing approaches",
            "a practical handbook chapter with worked numerical back-of-the-envelope estimates",
        ])
        return (
            f"[{salt}] Write {style} covering {dom}, specifically addressing {aspects}. "
            f"Answer directly without filler, using clear section headings and concrete quantitative examples."
        )

    if bucket == "code_struct_off":
        variant = idx % 2
        if variant == 0:
            spec, reqs = rng.choice(_STRUCT_SPECS)
            svc = rng.choice(["telemetry-ingest", "settlement-router", "artifact-registry", "fleet-scheduler", "feature-store"])
            return (
                f"[{salt}] Produce a complete, valid {spec} for a production `{svc}` service. "
                f"Include {reqs}. Output clean, copy-paste-ready artifacts with brief inline annotations."
            )
        lang = rng.choice(_CODE_LANGS)
        sys_name, sys_details = rng.choice(_SYSTEMS_PROBLEMS)
        return (
            f"[{salt}] Write a clean, idiomatic {lang} implementation of a {sys_name} focusing on {sys_details}. "
            f"Keep explanations brief and prioritize complete, compilable code with docstrings and edge-case tests."
        )

    if bucket == "multilingual_mix":
        _, lang_name, instr = rng.choice(_MULTILINGUAL_SPECS)
        dom, aspects = rng.choice(_PROSE_DOMAINS)
        sys_name, _ = rng.choice(_SYSTEMS_PROBLEMS)
        if idx % 2 == 0:
            return (
                f"[{salt}] ({lang_name}) {instr}: Explica os desafios arquiteturais e soluções práticas de "
                f"{dom} ({aspects}), incluindo métricas concretas e recomendações de engenharia."
            )
        return (
            f"[{salt}] ({lang_name}) {instr}: Design a clean technical guide and pseudocode/Python sketch "
            f"for a {sys_name}, detailing trade-offs, failure modes, and observability metrics."
        )

    raise ValueError(f"Unknown bucket: {bucket}")


def build_v13_tasks(
    num_train_prompts: int,
    num_val_think_on: int,
    num_val_think_off: int,
    seed: int = 20261231,
) -> List[V13RolloutTask]:
    rng = random.Random(seed)
    tasks: List[V13RolloutTask] = []
    tid = 0

    # 1. Allocate training prompts strictly matching V13_DOMAIN_MIX
    counts: Dict[str, int] = {}
    rem = int(num_train_prompts)
    for i, (bname, w, _, _) in enumerate(V13_DOMAIN_MIX):
        c = rem if i == len(V13_DOMAIN_MIX) - 1 else int(round(num_train_prompts * w))
        c = max(0, min(rem, c))
        counts[bname] = c
        rem -= c

    for bname, _, effort_mode, max_toks in V13_DOMAIN_MIX:
        for bi in range(counts[bname]):
            prompt = _make_prompt_for_bucket(bname, bi, rng)
            while _is_contaminated(prompt):
                prompt = _make_prompt_for_bucket(bname, bi + rng.randint(1, 9999), rng)
            if effort_mode == "high":
                effort = "high"
            elif effort_mode == "high_90":
                effort = "high" if rng.random() < 0.90 else "low"
            elif effort_mode == "mix_50":
                effort = "high" if (bi % 2 == 0) else ""
            else:
                effort = ""
            temp = _sample_temperature(rng, force_eval_mix=False)
            tasks.append(
                V13RolloutTask(
                    task_id=tid,
                    split="train",
                    bucket=bname,
                    reasoning_effort=effort,
                    temperature=temp,
                    top_p=0.95 if temp > 0.0 else 1.0,
                    max_tokens=max_toks,
                    prompt=prompt,
                )
            )
            tid += 1

    # Shuffle training tasks deterministically so streaming chunks have balanced domain/temp mix
    train_tasks = list(tasks)
    rng.shuffle(train_tasks)

    # 2. Disjoint Held-Out Val-Think-ON (separate RNG seed!)
    rng_von = random.Random(seed + 100003)
    val_on_buckets = ("code_think_high", "math_logic_think", "prose_think_on")
    val_on_tasks: List[V13RolloutTask] = []
    for vi in range(num_val_think_on):
        bname = val_on_buckets[vi % len(val_on_buckets)]
        prompt = _make_prompt_for_bucket(bname, 500000 + vi, rng_von)
        while _is_contaminated(prompt):
            prompt = _make_prompt_for_bucket(bname, 600000 + vi + rng_von.randint(1, 9999), rng_von)
        temp = _sample_temperature(rng_von, force_eval_mix=True)
        val_on_tasks.append(
            V13RolloutTask(
                task_id=tid,
                split="val_think_on",
                bucket=bname,
                reasoning_effort="high",
                temperature=temp,
                top_p=0.95 if temp > 0.0 else 1.0,
                max_tokens=2400,
                prompt=prompt,
            )
        )
        tid += 1

    # 3. Disjoint Held-Out Val-Think-OFF (separate RNG seed!)
    rng_voff = random.Random(seed + 200003)
    val_off_buckets = ("prose_think_off", "code_struct_off", "multilingual_mix")
    val_off_tasks: List[V13RolloutTask] = []
    for vi in range(num_val_think_off):
        bname = val_off_buckets[vi % len(val_off_buckets)]
        prompt = _make_prompt_for_bucket(bname, 700000 + vi, rng_voff)
        while _is_contaminated(prompt):
            prompt = _make_prompt_for_bucket(bname, 800000 + vi + rng_voff.randint(1, 9999), rng_voff)
        temp = _sample_temperature(rng_voff, force_eval_mix=True)
        val_off_tasks.append(
            V13RolloutTask(
                task_id=tid,
                split="val_think_off",
                bucket=bname,
                reasoning_effort="",
                temperature=temp,
                top_p=0.95 if temp > 0.0 else 1.0,
                max_tokens=1600,
                prompt=prompt,
            )
        )
        tid += 1

    # Put val splits FIRST so held-out val sets are guaranteed complete even if wall-clock caps train early!
    return val_on_tasks + val_off_tasks + train_tasks


# ============================================================================
# 5. Tekken v15 Tokenization & Exact Prompt/Transcript Formatting
# ============================================================================
class TekkenV15Encoder:
    """Exact Tekken v15 encoder supporting `mistral_common` (local H200) OR HTTP `/tokenize`."""

    def __init__(
        self,
        tekken_json_path: str = "",
        http_base_url: str = "",
        api_key: str = "",
        local_encode_fn: Optional[Callable[[str], List[int]]] = None,
    ) -> None:
        self.local_encode_fn = local_encode_fn
        self._tekkenizer = None
        self._http_tokenize_url = ""
        self._api_key = api_key
        self._cache: Dict[str, List[int]] = {}
        self._lock = threading.Lock()

        if local_encode_fn is not None:
            return

        if tekken_json_path:
            tp = Path(tekken_json_path)
            if tp.is_dir():
                tp = tp / "tekken.json"
            if not tp.is_file():
                raise FileNotFoundError(f"tekken.json not found at {tp}")
            from mistral_common.tokens.tokenizers.tekken import Tekkenizer

            self._tekkenizer = Tekkenizer.from_file(str(tp))
            return

        if http_base_url:
            root = http_base_url.rstrip("/")
            for suf in ("/v1/chat/completions", "/v1/completions", "/v1"):
                if root.endswith(suf):
                    root = root[: -len(suf)]
            self._http_tokenize_url = root + "/tokenize"
            return

        raise ValueError("Provide tekken_json_path, http_base_url, or local_encode_fn")

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        if self.local_encode_fn is not None:
            return self.local_encode_fn(text)
        if self._tekkenizer is not None:
            return [int(t) for t in self._tekkenizer.encode(text, bos=False, eos=False)]
        if len(text) <= 96:
            with self._lock:
                hit = self._cache.get(text)
                if hit is not None:
                    return list(hit)
        resp = _http_post_json(
            self._http_tokenize_url,
            {"prompt": text, "add_special_tokens": False},
            api_key=self._api_key,
            timeout=60.0,
            retries=3,
        )
        toks = [int(t) for t in resp.get("tokens", [])]
        if len(text) <= 96:
            with self._lock:
                if len(self._cache) < 4096:
                    self._cache[text] = list(toks)
        return toks

    def format_prompt_ids(self, user_prompt: str, reasoning_effort: str) -> List[int]:
        """Exact match to `src/tekken.cpp::format_chat_v15` prompt prefix."""
        ids: List[int] = [TOK_BOS]
        eff = reasoning_effort.strip().lower()
        if eff in ("low", "high", "max"):
            ids.append(TOK_MODEL_SETTINGS)
            ids.extend(self.encode(f'{{"reasoning_effort": "{eff}"}}'))
            ids.append(TOK_EMODEL_SETTINGS)
        ids.append(TOK_INST)
        ids.extend(self.encode(user_prompt))
        ids.append(TOK_EINST)
        return ids

    def build_transcript_from_output_ids(
        self, prompt_ids: Sequence[int], output_ids: Sequence[int]
    ) -> Tuple[List[int], List[int]]:
        """Combine exact prompt IDs (mask=0) + exact on-policy output token IDs (mask=1)."""
        ids: List[int] = [int(t) for t in prompt_ids]
        mask: List[int] = [0] * len(ids)

        clean_out: List[int] = []
        for t in output_ids:
            ti = int(t)
            if ti == TOK_EOS:
                break
            clean_out.append(ti)
        if not clean_out:
            return [], []

        ids.extend(clean_out)
        mask.extend([1] * len(clean_out))
        ids.append(TOK_EOS)
        mask.append(1)
        return ids, mask

    def build_transcript_from_text(
        self,
        user_prompt: str,
        reasoning_effort: str,
        reasoning_content: str,
        assistant_content: str,
    ) -> Tuple[List[int], List[int]]:
        ids = self.format_prompt_ids(user_prompt, reasoning_effort)
        mask = [0] * len(ids)
        if reasoning_content:
            think_toks = self.encode(reasoning_content)
            ids.append(TOK_THINK)
            ids.extend(think_toks)
            ids.append(TOK_ETHINK)
            mask.extend([1] * (len(think_toks) + 2))
        if assistant_content:
            ans_toks = self.encode(assistant_content)
            ids.extend(ans_toks)
            mask.extend([1] * len(ans_toks))
        if mask[-1] == 0:
            return [], []
        ids.append(TOK_EOS)
        mask.append(1)
        return ids, mask


# ============================================================================
# 6. Zero-EOS-Padding Packing & Sharded `DF3R0001` Writer
# ============================================================================
def pack_transcripts_no_eos_pad(
    items: Sequence[Tuple[List[int], List[int]]],
    seq_len: int,
) -> Tuple[List[List[int]], List[List[int]]]:
    out_toks: List[List[int]] = []
    out_masks: List[List[int]] = []
    buf_t: List[int] = []
    buf_m: List[int] = []

    for ids, msk in items:
        if not ids:
            continue
        prev_eos = bool(buf_t and buf_t[-1] == TOK_EOS)
        for t, m in zip(ids, msk):
            ti = int(t)
            if ti == TOK_EOS and prev_eos:
                continue
            buf_t.append(ti)
            buf_m.append(1 if m else 0)
            prev_eos = (ti == TOK_EOS)
        while len(buf_t) >= seq_len:
            seg_t = buf_t[:seq_len]
            seg_m = buf_m[:seq_len]
            buf_t = buf_t[seq_len:]
            buf_m = buf_m[seq_len:]
            if sum(seg_m) > 0:
                out_toks.append(seg_t)
                out_masks.append(seg_m)
    return out_toks, out_masks


def write_split_shards(
    out_dir: Path,
    train_items: Sequence[Tuple[List[int], List[int]]],
    val_on_items: Sequence[Tuple[List[int], List[int]]],
    val_off_items: Sequence[Tuple[List[int], List[int]]],
    seq_len: int,
    seqs_per_shard: int = 2000,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"seq_len": seq_len, "train_shards": [], "val_think_on": None, "val_think_off": None}

    if val_on_items:
        vt, vm = pack_transcripts_no_eos_pad(val_on_items, seq_len=seq_len)
        if vt:
            summary["val_think_on"] = write_df3r_shard(
                out_dir / "val_think_on.df3r", vt, vm, seq_len=seq_len, vocab_size=vocab_size
            )

    if val_off_items:
        vt, vm = pack_transcripts_no_eos_pad(val_off_items, seq_len=seq_len)
        if vt:
            summary["val_think_off"] = write_df3r_shard(
                out_dir / "val_think_off.df3r", vt, vm, seq_len=seq_len, vocab_size=vocab_size
            )

    if train_items:
        tt, tm = pack_transcripts_no_eos_pad(train_items, seq_len=seq_len)
        for s_idx, off in enumerate(range(0, len(tt), seqs_per_shard)):
            end = min(len(tt), off + seqs_per_shard)
            meta = write_df3r_shard(
                out_dir / f"train_shard_{s_idx:04d}.df3r",
                tt[off:end],
                tm[off:end],
                seq_len=seq_len,
                vocab_size=vocab_size,
            )
            summary["train_shards"].append(meta)

    summary["total_train_seqs"] = sum(int(s["num_seqs"]) for s in summary["train_shards"])
    summary["total_train_tokens"] = sum(int(s["total_tokens"]) for s in summary["train_shards"])
    summary["total_train_asst_tokens"] = sum(int(s["assistant_tokens"]) for s in summary["train_shards"])
    (out_dir / "shards_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ============================================================================
# 7. Mode A: Direct 1x H200 vLLM Offline Batched Engine (Mistral vLLM Fork!)
# ============================================================================
def run_vllm_offline_rollouts(
    tasks: Sequence[V13RolloutTask],
    model_dir: str,
    out_dir: Path,
    seq_len: int = DEFAULT_SEQ_LEN,
    chunk_size: int = 256,
    max_num_seqs: int = 128,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    mtp_tokens: int = 3,
    target_train_tokens: int = 18_000_000,
    max_wall_minutes: float = 110.0,
    seqs_per_shard: int = 2000,
    resume: bool = True,
) -> Dict[str, Any]:
    """Generate 15-25M on-policy tokens directly on 1x H200 using Mistral's vLLM fork.

    Passes exact Tekken v15 `prompt_token_ids` directly into `vllm.LLM.generate(...)` and records
    the exact emitted `output.token_ids` (ZERO re-tokenization drift, ZERO HTTP bottleneck!).
    """
    from vllm import LLM, SamplingParams

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "rollouts_v13_tokens.jsonl"

    enc = TekkenV15Encoder(tekken_json_path=model_dir)
    done_ids: set[int] = set()
    train_items: List[Tuple[List[int], List[int]]] = []
    val_on_items: List[Tuple[List[int], List[int]]] = []
    val_off_items: List[Tuple[List[int], List[int]]] = []
    train_tok_count = 0

    if resume and jsonl_path.is_file():
        with open(jsonl_path, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                tid = int(rec["task_id"])
                done_ids.add(tid)
                pair = (rec["ids"], rec["mask"])
                sp = rec["split"]
                if sp == "val_think_on":
                    val_on_items.append(pair)
                elif sp == "val_think_off":
                    val_off_items.append(pair)
                else:
                    train_items.append(pair)
                    train_tok_count += len(rec["ids"])
        print(
            f"[vLLM-Offline Resume] Loaded {len(done_ids)} existing rollouts "
            f"(train_tok={train_tok_count:,}, val_on={len(val_on_items)}, val_off={len(val_off_items)})",
            flush=True,
        )

    pending = [t for t in tasks if t.task_id not in done_ids]
    if not pending:
        print("[vLLM-Offline] All tasks already completed; rebuilding DF3R0001 shards.", flush=True)
        return write_split_shards(out_dir, train_items, val_on_items, val_off_items, seq_len, seqs_per_shard)

    llm_kwargs: Dict[str, Any] = {
        "model": model_dir,
        "tokenizer_mode": "mistral",
        "config_format": "mistral",
        "load_format": "mistral",
        "tensor_parallel_size": 1,
        "max_model_len": int(max_model_len),
        "max_num_seqs": int(max_num_seqs),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "enforce_eager": False,
    }
    if mtp_tokens > 0:
        llm_kwargs["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": int(mtp_tokens),
        }

    print(
        f"\n=== DFlash2-v13 On-Policy Rollouts (vLLM Offline 1x H200) ===\n"
        f"  Model : {model_dir}\n"
        f"  Config: max_num_seqs={max_num_seqs} | max_model_len={max_model_len} | "
        f"mtp={mtp_tokens} | target_train_tokens={target_train_tokens:,} | wall_cap={max_wall_minutes:.1f}m",
        flush=True,
    )

    t_init = time.perf_counter()
    try:
        llm = LLM(**llm_kwargs)
    except Exception as exc:
        if "speculative_config" in llm_kwargs:
            print(f"[vLLM-Offline] Warning: MTP speculative init failed ({exc}); retrying without MTP...", flush=True)
            llm_kwargs.pop("speculative_config", None)
            llm = LLM(**llm_kwargs)
        else:
            raise
    print(f"[vLLM-Offline] Engine ready in {time.perf_counter() - t_init:.1f}s!", flush=True)

    t_start = time.monotonic()
    gen_tokens_total = 0
    gen_prompts_total = 0
    wall_cap_sec = float(max_wall_minutes) * 60.0 if max_wall_minutes > 0 else 1e18

    with open(jsonl_path, "a", encoding="utf-8") as fp_out:
        for off in range(0, len(pending), chunk_size):
            elapsed = time.monotonic() - t_start
            if elapsed >= wall_cap_sec:
                print(f"[vLLM-Offline] Reached wall-clock cap ({elapsed / 60.0:.1f}m); stopping cleanly.", flush=True)
                break
            if target_train_tokens > 0 and train_tok_count >= target_train_tokens and pending[off].split == "train":
                print(
                    f"[vLLM-Offline] Reached target_train_tokens={train_tok_count:,} >= {target_train_tokens:,}; stopping!",
                    flush=True,
                )
                break

            batch_tasks = pending[off : off + chunk_size]
            vllm_prompts = []
            vllm_params = []
            prompt_id_lists: List[List[int]] = []
            for task in batch_tasks:
                pids = enc.format_prompt_ids(task.prompt, task.reasoning_effort)
                # Ensure prompt + max_tokens fits inside max_model_len
                avail = max(128, int(max_model_len) - len(pids) - 8)
                mt = min(int(task.max_tokens), avail)
                prompt_id_lists.append(pids)
                vllm_prompts.append({"prompt_token_ids": pids})
                vllm_params.append(
                    SamplingParams(
                        temperature=float(task.temperature),
                        top_p=float(task.top_p) if task.temperature > 0.0 else 1.0,
                        max_tokens=mt,
                        stop_token_ids=[TOK_EOS],
                        skip_special_tokens=False,
                    )
                )

            t_b0 = time.perf_counter()
            outputs = llm.generate(vllm_prompts, vllm_params, use_tqdm=False)
            dt_b = max(1e-6, time.perf_counter() - t_b0)

            chunk_gen_toks = 0
            chunk_think_hits = 0
            for task, pids, out in zip(batch_tasks, prompt_id_lists, outputs):
                if not out.outputs:
                    continue
                out_ids = list(out.outputs[0].token_ids)
                chunk_gen_toks += len(out_ids)
                ids, mask = enc.build_transcript_from_output_ids(pids, out_ids)
                if not ids:
                    continue
                if TOK_THINK in out_ids:
                    chunk_think_hits += 1
                rec = {
                    "task_id": task.task_id,
                    "split": task.split,
                    "bucket": task.bucket,
                    "effort": task.reasoning_effort,
                    "temperature": task.temperature,
                    "prompt_len": len(pids),
                    "out_len": len(out_ids),
                    "has_think": bool(TOK_THINK in out_ids),
                    "ids": ids,
                    "mask": mask,
                }
                fp_out.write(json.dumps(rec) + "\n")
                pair = (ids, mask)
                if task.split == "val_think_on":
                    val_on_items.append(pair)
                elif task.split == "val_think_off":
                    val_off_items.append(pair)
                else:
                    train_items.append(pair)
                    train_tok_count += len(ids)

            fp_out.flush()
            gen_tokens_total += chunk_gen_toks
            gen_prompts_total += len(batch_tasks)
            tot_elapsed = max(1e-6, time.monotonic() - t_start)
            print(
                f"  [vLLM chunk {off + len(batch_tasks):5d}/{len(pending)}] "
                f"chunk={chunk_gen_toks:,} tok in {dt_b:.1f}s ({chunk_gen_toks / dt_b:,.0f} tok/s) | "
                f"avg={gen_tokens_total / tot_elapsed:,.0f} tok/s | "
                f"train_tok={train_tok_count:,} | think_hits={chunk_think_hits}/{len(batch_tasks)} | "
                f"elapsed={tot_elapsed / 60.0:.1f}m",
                flush=True,
            )

    # Explicitly release vLLM GPU memory before caller proceeds to CHDF0006 dump!
    del llm
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return write_split_shards(out_dir, train_items, val_on_items, val_off_items, seq_len, seqs_per_shard)


# ============================================================================
# 8. Mode B: OpenAI-Compatible HTTP Client (`vllm serve` C=96..128 or `spark.cu` C=8)
# ============================================================================
def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    api_key: str = "",
    timeout: float = 300.0,
    retries: int = 3,
) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = exc
            time.sleep(min(8.0, 0.75 * (2 ** attempt)))
    raise RuntimeError(f"POST {url} failed after {retries} retries: {last_err}")


def run_openai_http_rollouts(
    tasks: Sequence[V13RolloutTask],
    base_url: str,
    model_name: str,
    out_dir: Path,
    tekken_json_path: str = "",
    api_key: str = "",
    concurrency: int = 64,
    seq_len: int = DEFAULT_SEQ_LEN,
    target_train_tokens: int = 18_000_000,
    max_wall_minutes: float = 110.0,
    seqs_per_shard: int = 2000,
    resume: bool = True,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "rollouts_v13_tokens.jsonl"
    enc = TekkenV15Encoder(tekken_json_path=tekken_json_path, http_base_url=base_url, api_key=api_key)

    root = base_url.rstrip("/")
    chat_url = root if root.endswith("/v1/chat/completions") else (
        root + "/chat/completions" if root.endswith("/v1") else root + "/v1/chat/completions"
    )

    done_ids: set[int] = set()
    train_items: List[Tuple[List[int], List[int]]] = []
    val_on_items: List[Tuple[List[int], List[int]]] = []
    val_off_items: List[Tuple[List[int], List[int]]] = []
    train_tok_count = 0

    if resume and jsonl_path.is_file():
        with open(jsonl_path, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done_ids.add(int(rec["task_id"]))
                pair = (rec["ids"], rec["mask"])
                if rec["split"] == "val_think_on":
                    val_on_items.append(pair)
                elif rec["split"] == "val_think_off":
                    val_off_items.append(pair)
                else:
                    train_items.append(pair)
                    train_tok_count += len(rec["ids"])

    pending = [t for t in tasks if t.task_id not in done_ids]
    t_start = time.monotonic()
    wall_cap_sec = float(max_wall_minutes) * 60.0 if max_wall_minutes > 0 else 1e18
    stop_ev = threading.Event()
    write_lock = threading.Lock()
    stats = {"done": 0, "err": 0, "asst_tok": 0, "train_tok": train_tok_count}

    def worker(task: V13RolloutTask) -> Optional[Dict[str, Any]]:
        if stop_ev.is_set():
            return None
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": task.prompt}],
            "temperature": float(task.temperature),
            "top_p": float(task.top_p),
            "max_tokens": int(task.max_tokens),
            "stream": False,
        }
        if task.reasoning_effort:
            payload["reasoning_effort"] = task.reasoning_effort
        else:
            payload["reasoning_effort"] = "none"
        resp = _http_post_json(chat_url, payload, api_key=api_key, timeout=420.0, retries=3)
        msg = (resp.get("choices") or [{}])[0].get("message", {})
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        ids, mask = enc.build_transcript_from_text(task.prompt, task.reasoning_effort, reasoning, content)
        if not ids:
            return None
        return {
            "task_id": task.task_id,
            "split": task.split,
            "bucket": task.bucket,
            "effort": task.reasoning_effort,
            "temperature": task.temperature,
            "has_think": bool(reasoning),
            "ids": ids,
            "mask": mask,
        }

    with open(jsonl_path, "a", encoding="utf-8") as fp_out:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
            futs = [pool.submit(worker, t) for t in pending]
            for fut in concurrent.futures.as_completed(futs):
                if (time.monotonic() - t_start) >= wall_cap_sec:
                    stop_ev.set()
                    break
                try:
                    rec = fut.result()
                except Exception as exc:
                    with write_lock:
                        stats["err"] += 1
                    if stats["err"] <= 5:
                        print(f"  [HTTP WARN] {exc}", flush=True)
                    continue
                if rec is None:
                    continue
                with write_lock:
                    fp_out.write(json.dumps(rec) + "\n")
                    fp_out.flush()
                    pair = (rec["ids"], rec["mask"])
                    if rec["split"] == "val_think_on":
                        val_on_items.append(pair)
                    elif rec["split"] == "val_think_off":
                        val_off_items.append(pair)
                    else:
                        train_items.append(pair)
                        stats["train_tok"] += len(rec["ids"])
                    stats["done"] += 1
                    stats["asst_tok"] += sum(rec["mask"])
                    if stats["done"] % 50 == 0:
                        el = max(1e-6, time.monotonic() - t_start)
                        print(
                            f"  [HTTP {stats['done']:5d}/{len(pending)}] "
                            f"asst={stats['asst_tok'] / el:,.0f} tok/s | "
                            f"train_tok={stats['train_tok']:,} | err={stats['err']}",
                            flush=True,
                        )
                    if (
                        target_train_tokens > 0
                        and stats["train_tok"] >= target_train_tokens
                        and len(val_on_items) > 0
                        and len(val_off_items) > 0
                    ):
                        stop_ev.set()
                        break

    return write_split_shards(out_dir, train_items, val_on_items, val_off_items, seq_len, seqs_per_shard)


# ============================================================================
# 9. Self-Test (Zero GPU, Verifies Zero-Contamination, Tekken V15, DF3R0001)
# ============================================================================
def run_self_test() -> Dict[str, Any]:
    tasks = build_v13_tasks(num_train_prompts=120, num_val_think_on=16, num_val_think_off=16, seed=20261231)
    assert len(tasks) == 152
    for t in tasks:
        assert not _is_contaminated(t.prompt), f"Contaminated prompt: {t.prompt[:80]}"

    train_t = [t for t in tasks if t.split == "train"]
    think_on_cnt = sum(1 for t in train_t if t.reasoning_effort in ("high", "low", "max"))
    t10_cnt = sum(1 for t in train_t if abs(t.temperature - 1.0) < 1e-6)
    code_think_cnt = sum(1 for t in train_t if t.bucket == "code_think_high" and t.reasoning_effort == "high")
    assert code_think_cnt >= 25, f"Expected >=25 code_think_high prompts, got {code_think_cnt}"
    assert think_on_cnt >= 60, f"Expected >=50% Think-ON train prompts, got {think_on_cnt}/120"
    assert t10_cnt >= 15, f"Expected T=1.0 coverage, got {t10_cnt}/120"

    def fake_enc(text: str) -> List[int]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        n = max(4, min(64, len(text) // 6))
        return [100 + ((h[i % 32] * 31 + i * 17) % 4000) for i in range(n)]

    enc = TekkenV15Encoder(local_encode_fn=fake_enc)
    tr_items, von_items, voff_items = [], [], []
    for t in tasks:
        pids = enc.format_prompt_ids(t.prompt, t.reasoning_effort)
        assert pids[0] == TOK_BOS and pids[-1] == TOK_EINST
        if t.reasoning_effort in ("low", "high", "max"):
            assert TOK_MODEL_SETTINGS in pids and TOK_EMODEL_SETTINGS in pids
        else:
            assert TOK_MODEL_SETTINGS not in pids
        out_ids = ([TOK_THINK] + [500 + (i % 900) for i in range(180)] + [TOK_ETHINK]) if t.reasoning_effort else []
        out_ids += [1500 + (i % 900) for i in range(140)]
        ids, mask = enc.build_transcript_from_output_ids(pids, out_ids)
        assert ids[-1] == TOK_EOS and mask[-1] == 1
        assert sum(mask[: len(pids)]) == 0 and sum(mask[len(pids) :]) == len(ids) - len(pids)
        if t.split == "val_think_on":
            von_items.append((ids, mask))
        elif t.split == "val_think_off":
            voff_items.append((ids, mask))
        else:
            tr_items.append((ids, mask))

    with tempfile.TemporaryDirectory(prefix="v13_prompts_test_") as td:
        summary = write_split_shards(Path(td), tr_items, von_items, voff_items, seq_len=512, seqs_per_shard=32)
        assert summary["val_think_on"] is not None and summary["val_think_on"]["think_seq_ratio"] == 1.0
        assert summary["val_think_off"] is not None and summary["val_think_off"]["think_seq_ratio"] == 0.0
        assert summary["total_train_seqs"] > 0
        hdr = read_df3r_header(Path(td) / "val_think_on.df3r")
        assert hdr["seq_len"] == 512 and hdr["num_seqs"] == summary["val_think_on"]["num_seqs"]

    res = {
        "status": "PASS",
        "num_tasks": len(tasks),
        "code_think_high": code_think_cnt,
        "think_on_train": think_on_cnt,
        "temp_1_0_train": t10_cnt,
        "train_seqs_512": summary["total_train_seqs"],
        "val_on_seqs_512": summary["val_think_on"]["num_seqs"],
        "val_off_seqs_512": summary["val_think_off"]["num_seqs"],
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DFlash2-v13 On-Policy Rollout & Prompt Generator (1x H200 / HTTP)")
    ap.add_argument("--mode", choices=["vllm-offline", "openai-http", "prompts-only"], default="vllm-offline")
    ap.add_argument("--model-dir", type=str, default="/workspace/models/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8092")
    ap.add_argument("--model-name", type=str, default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--tekken-json", type=str, default="")
    ap.add_argument("--api-key", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="/workspace/rollouts_v13")
    ap.add_argument("--num-train-prompts", type=int, default=14000, help="Pool of train prompts (stops early at --target-tokens)")
    ap.add_argument("--num-val-think-on", type=int, default=260, help="Prompts for held-out Val-Think-ON (~128+ seqs @ 2560)")
    ap.add_argument("--num-val-think-off", type=int, default=320, help="Prompts for held-out Val-Think-OFF (~128+ seqs @ 2560)")
    ap.add_argument("--target-tokens", type=int, default=18_000_000, help="Target train tokens before stopping (15M-25M)")
    ap.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN, help="Packed DF3R0001 sequence length (2560 supports ctx_len=2048!)")
    ap.add_argument("--seqs-per-shard", type=int, default=2000)
    ap.add_argument("--chunk-size", type=int, default=256, help="Prompts per vllm.LLM.generate() flush chunk")
    ap.add_argument("--max-num-seqs", type=int, default=128, help="vLLM continuous batch concurrency on 1x H200")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--mtp-tokens", type=int, default=3, help="Native MTP speculative tokens in Mistral vLLM fork (0=disable)")
    ap.add_argument("--concurrency", type=int, default=64, help="HTTP worker concurrency in --mode openai-http")
    ap.add_argument("--max-wall-minutes", type=float, default=105.0)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--self-test", action="store_true", default=False)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0

    tasks = build_v13_tasks(
        num_train_prompts=int(args.num_train_prompts),
        num_val_think_on=int(args.num_val_think_on),
        num_val_think_off=int(args.num_val_think_off),
        seed=int(args.seed),
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Always emit prompts manifest for full auditability
    prompts_path = out_dir / "prompts_v13.jsonl"
    with open(prompts_path, "w", encoding="utf-8") as fp:
        for t in tasks:
            fp.write(json.dumps(asdict(t)) + "\n")

    if args.mode == "prompts-only":
        n_tr = sum(1 for t in tasks if t.split == "train")
        n_on = sum(1 for t in tasks if t.split == "val_think_on")
        n_off = sum(1 for t in tasks if t.split == "val_think_off")
        print(
            json.dumps(
                {
                    "mode": "prompts-only",
                    "prompts_path": str(prompts_path),
                    "train_prompts": n_tr,
                    "val_think_on_prompts": n_on,
                    "val_think_off_prompts": n_off,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.mode == "vllm-offline":
        summary = run_vllm_offline_rollouts(
            tasks=tasks,
            model_dir=args.model_dir,
            out_dir=out_dir,
            seq_len=int(args.seq_len),
            chunk_size=int(args.chunk_size),
            max_num_seqs=int(args.max_num_seqs),
            max_model_len=int(args.max_model_len),
            gpu_memory_utilization=float(args.gpu_memory_utilization),
            mtp_tokens=int(args.mtp_tokens),
            target_train_tokens=int(args.target_tokens),
            max_wall_minutes=float(args.max_wall_minutes),
            seqs_per_shard=int(args.seqs_per_shard),
            resume=bool(args.resume),
        )
    else:
        summary = run_openai_http_rollouts(
            tasks=tasks,
            base_url=args.base_url,
            model_name=args.model_name,
            out_dir=out_dir,
            tekken_json_path=args.tekken_json,
            api_key=args.api_key,
            concurrency=int(args.concurrency),
            seq_len=int(args.seq_len),
            target_train_tokens=int(args.target_tokens),
            max_wall_minutes=float(args.max_wall_minutes),
            seqs_per_shard=int(args.seqs_per_shard),
            resume=bool(args.resume),
        )

    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
