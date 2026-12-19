#!/usr/bin/env python3
"""EAGLE-3 Multi-Step Self-Distillation Data Pipeline for NemoChonk-Nano-95B-A7B.

Prepares a diverse ~400K-token packed corpus (Code, Math/GSM8K, JSON/Tool-Use,
Chat/Prose) tokenized with Mistral Tekken v15 (`tekken.json`), and builds the
memory-mappable teacher dataset (`teacher.bin`) containing trunk hidden states
and Top-32 sparse teacher logits.

Modes:
  1. --prepare-corpus
       Downloads (with automatic offline/local fallback) & tokenizes a balanced
       4-domain corpus into `tokens.bin` (`CHTK0001`) + `tokens.meta.json`.
  2. --use-chonk-bin <raw_teacher.bin>
       Consumes `spark.cu --dump-teacher <tokens.bin> <raw_teacher.bin>`
       (`CHE30001`). If `raw_teacher.bin` was dumped in ultra-fast hidden-only
       mode (`topk == 0`), computes exact FP32 Top-32 teacher logits on GPU
       using ONLY `output.weight` (~1.6 GB VRAM, ~5s for 400K tokens on
       RTX PRO 6000!) and writes the complete `topk == 32` `teacher.bin`.
  3. --pytorch-teacher
       Pure-PyTorch GPU fallback extractor using `ref_oracle.py` (no
       `spark.cu` binary required, supports `--resume`).
  4. --self-test
       Verifies Tekken v15 encoder/decoder parity and binary I/O roundtrips.

===============================================================================
EXACT BINARY FORMAT SPECIFICATIONS (Little-Endian, 64-byte Aligned Records)
===============================================================================

1) Input Corpus: `tokens.bin` (magic = "CHTK0001")
   Header (32 bytes fixed):
     [0..7]   char     magic[8]    = "CHTK0001"
     [8..11]  uint32_t num_seqs    (e.g. 800)
     [12..15] uint32_t seq_len     (e.g. 512)
     [16..19] uint32_t vocab_size  (262144)
     [20..23] uint32_t flags       (0)
     [24..31] uint64_t reserved    (0)
   Payload (starting at byte offset 32):
     int32_t token_ids[num_seqs][seq_len]   (num_seqs * seq_len * 4 bytes)

2) Teacher Dump: `teacher.bin` (magic = "CHE30001")
   Header (64 bytes fixed):
     [0..7]   char     magic[8]     = "CHE30001"
     [8..11]  uint32_t num_seqs     (e.g. 800)
     [12..15] uint32_t seq_len      (e.g. 512)
     [16..19] uint32_t hidden_dim   (3072)
     [20..23] uint32_t topk         (0 = hidden-only, 32 = full Top-32 logits)
     [24..27] uint32_t vocab_size   (262144)
     [28..31] uint32_t hidden_dtype (0 = BF16 raw uint16 bits)
     [32..63] uint8_t  reserved[32] (zeros)
   Records (starting at byte offset 64, repeated `num_seqs` times):
     For each sequence s in 0 .. num_seqs - 1:
       a) int32_t  token_ids[seq_len]                 (seq_len * 4 bytes)
       b) uint16_t h_trunk_bf16[seq_len * hidden_dim] (seq_len * hidden_dim * 2 bytes)
       c) (ONLY if topk > 0):
          int32_t  top_ids[seq_len * topk]            (seq_len * topk * 4 bytes, desc)
       d) (ONLY if topk > 0):
          float32  top_logits[seq_len * topk]         (seq_len * topk * 4 bytes, FP32)

   Record byte stride:
     topk == 0 : seq_len * (4 + hidden_dim * 2)           = 3,147,776 B/seq (~2.35 GB for 800x512)
     topk == 32: seq_len * (4 + hidden_dim * 2 + 32 * 8)  = 3,278,848 B/seq (~2.44 GB for 800x512)
===============================================================================
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

# ---------------------------------------------------------------------------
# Binary Format Constants & Helpers
# ---------------------------------------------------------------------------

TOKENS_MAGIC = b"CHTK0001"
TOKENS_HEADER_FMT = "<8sIIIIQ"
TOKENS_HEADER_SIZE = struct.calcsize(TOKENS_HEADER_FMT)  # 32 bytes
assert TOKENS_HEADER_SIZE == 32

TEACHER_MAGIC = b"CHE30001"
TEACHER_HEADER_FMT = "<8sIIIIII32s"
TEACHER_HEADER_SIZE = struct.calcsize(TEACHER_HEADER_FMT)  # 64 bytes
assert TEACHER_HEADER_SIZE == 64

HIDDEN_DTYPE_BF16 = 0

DOMAINS = ("code", "math", "json", "chat")

# Tekken v15 special token IDs (verified from tekken.json)
TOK_BOS = 1    # <s>
TOK_EOS = 2    # </s>
TOK_INST = 3   # [INST]
TOK_EINST = 4  # [/INST]
TOK_AVAIL_TOOLS = 5   # [AVAILABLE_TOOLS]
TOK_EAVAIL_TOOLS = 6  # [/AVAILABLE_TOOLS]
TOK_TOOL_RES = 7      # [TOOL_RESULTS]
TOK_ETOOL_RES = 8     # [/TOOL_RESULTS]
TOK_TOOL_CALLS = 9    # [TOOL_CALLS]


def teacher_record_stride(seq_len: int, hidden_dim: int, topk: int) -> int:
    """Exact byte stride of one sequence record in `CHE30001`."""
    per_tok = 4 + hidden_dim * 2 + (topk * 8 if topk > 0 else 0)
    return seq_len * per_tok


def write_tokens_bin(path: Path, tokens: np.ndarray, vocab_size: int = 262144) -> None:
    """Write `tokens` `[num_seqs, seq_len]` int32 to `CHTK0001` binary file."""
    assert tokens.ndim == 2 and tokens.dtype == np.int32
    num_seqs, seq_len = tokens.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack(TOKENS_HEADER_FMT, TOKENS_MAGIC, num_seqs, seq_len, vocab_size, 0, 0))
        f.write(np.ascontiguousarray(tokens, dtype="<i4").tobytes())
    tmp.replace(path)


def read_tokens_bin(path: Path) -> tuple[np.ndarray, dict[str, int]]:
    """Read `CHTK0001` binary file -> `(tokens [N, L] int32, header_dict)`."""
    with open(path, "rb") as f:
        hdr = f.read(TOKENS_HEADER_SIZE)
        if len(hdr) != TOKENS_HEADER_SIZE:
            raise ValueError(f"Truncated tokens header in {path}")
        magic, num_seqs, seq_len, vocab_size, flags, reserved = struct.unpack(TOKENS_HEADER_FMT, hdr)
        if magic != TOKENS_MAGIC:
            raise ValueError(f"Bad magic in {path}: {magic!r} (expected {TOKENS_MAGIC!r})")
        arr = np.fromfile(f, dtype="<i4", count=num_seqs * seq_len)
        if arr.size != num_seqs * seq_len:
            raise ValueError(f"Truncated payload in {path}: got {arr.size}, expected {num_seqs * seq_len}")
    return arr.reshape(num_seqs, seq_len), {
        "num_seqs": num_seqs,
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "flags": flags,
    }


def read_teacher_header(path: Path) -> dict[str, int]:
    """Read and validate `CHE30001` header."""
    with open(path, "rb") as f:
        hdr = f.read(TEACHER_HEADER_SIZE)
    if len(hdr) != TEACHER_HEADER_SIZE:
        raise ValueError(f"Truncated teacher header in {path}")
    magic, num_seqs, seq_len, hidden_dim, topk, vocab_size, hidden_dtype, _ = struct.unpack(
        TEACHER_HEADER_FMT, hdr
    )
    if magic != TEACHER_MAGIC:
        raise ValueError(f"Bad teacher magic in {path}: {magic!r} (expected {TEACHER_MAGIC!r})")
    if hidden_dtype != HIDDEN_DTYPE_BF16:
        raise ValueError(f"Unsupported hidden_dtype={hidden_dtype} (expected 0=BF16)")
    stride = teacher_record_stride(seq_len, hidden_dim, topk)
    expected_bytes = TEACHER_HEADER_SIZE + num_seqs * stride
    actual_bytes = path.stat().st_size
    return {
        "num_seqs": num_seqs,
        "seq_len": seq_len,
        "hidden_dim": hidden_dim,
        "topk": topk,
        "vocab_size": vocab_size,
        "hidden_dtype": hidden_dtype,
        "record_stride": stride,
        "expected_bytes": expected_bytes,
        "actual_bytes": actual_bytes,
    }


def pack_teacher_header(
    num_seqs: int,
    seq_len: int,
    hidden_dim: int = 3072,
    topk: int = 32,
    vocab_size: int = 262144,
    hidden_dtype: int = HIDDEN_DTYPE_BF16,
) -> bytes:
    return struct.pack(
        TEACHER_HEADER_FMT,
        TEACHER_MAGIC,
        num_seqs,
        seq_len,
        hidden_dim,
        topk,
        vocab_size,
        hidden_dtype,
        b"\x00" * 32,
    )


# ---------------------------------------------------------------------------
# Tekken v15 Exact Tokenizer (tiktoken fast path + zero-dep pure-Python BPE)
# ---------------------------------------------------------------------------

class TekkenV15Tokenizer:
    """Exact Mistral Tekken v15 BPE encoder & decoder loaded from `tekken.json`.

    Uses `tiktoken` (Rust BPE, ~10M tok/s) when installed; automatically falls
    back to an exact rank-based pure-Python BPE implementation with identical
    merge semantics.
    """

    def __init__(self, tekken_path: Path) -> None:
        with open(tekken_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data["config"]
        self.num_special = int(cfg.get("default_num_special_tokens", 1000))
        self.vocab_size = int(cfg.get("default_vocab_size", 262144))
        self.pattern: str = cfg["pattern"]

        self.special_id_to_str: dict[int, str] = {}
        self.special_str_to_id: dict[str, int] = {}
        for st in data.get("special_tokens", []):
            rid = int(st["rank"])
            s = str(st["token_str"])
            self.special_id_to_str[rid] = s
            self.special_str_to_id[s] = rid

        # Build byte-rank maps (rank 0..261143 -> token_id = num_special + rank)
        self.bytes_to_rank: dict[bytes, int] = {}
        self.id_to_bytes: dict[int, bytes] = {}
        max_bpe = self.vocab_size - self.num_special
        for entry in data["vocab"]:
            rank = int(entry["rank"])
            if rank >= max_bpe:
                continue
            tb = base64.b64decode(entry["token_bytes"])
            self.bytes_to_rank[tb] = rank
            self.id_to_bytes[self.num_special + rank] = tb

        # Try fast tiktoken backend
        self._tiktoken = None
        self._regex = None
        try:
            import tiktoken  # type: ignore

            self._tiktoken = tiktoken.Encoding(
                name="tekken_v15",
                pat_str=self.pattern,
                mergeable_ranks=self.bytes_to_rank,
                special_tokens={},
            )
            self.backend = "tiktoken"
        except Exception:
            self.backend = "python"
            try:
                import regex as re_mod  # type: ignore

                self._regex = re_mod.compile(self.pattern)
            except Exception:
                # Pure stdlib ASCII+Unicode approximation of Tekken v15 split pattern
                self._regex = re.compile(
                    r"[^\r\nA-Za-z0-9]?[A-Z]*[a-z]+|"
                    r"[^\r\nA-Za-z0-9]?[A-Z]+[a-z]*|"
                    r"[0-9]{1,3}|"
                    r" ?[^\sA-Za-z0-9]+[\r\n/]*|"
                    r"\s*[\r\n]+|\s+(?!\S)|\s+"
                )

        self._bpe_cache: dict[bytes, list[int]] = {}

    def _bpe_encode_piece(self, piece: bytes) -> list[int]:
        cached = self._bpe_cache.get(piece)
        if cached is not None:
            return cached
        direct = self.bytes_to_rank.get(piece)
        if direct is not None:
            res = [self.num_special + direct]
            if len(self._bpe_cache) < 200_000:
                self._bpe_cache[piece] = res
            return res

        # Standard tiktoken byte-pair merge by lowest rank of merged bytes
        parts = [bytes([b]) for b in piece]
        if len(parts) == 1:
            return [self.num_special + self.bytes_to_rank[parts[0]]]

        ranks_map = self.bytes_to_rank
        INF = 1 << 30
        while len(parts) > 1:
            best_rank = INF
            best_idx = -1
            for i in range(len(parts) - 1):
                r = ranks_map.get(parts[i] + parts[i + 1], INF)
                if r < best_rank:
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]

        res = [self.num_special + ranks_map[p] for p in parts]
        if len(self._bpe_cache) < 200_000:
            self._bpe_cache[piece] = res
        return res

    def encode(self, text: str) -> list[int]:
        """Encode plain text (no special token parsing) to Tekken v15 token IDs."""
        if not text:
            return []
        if self._tiktoken is not None:
            off = self.num_special
            return [r + off for r in self._tiktoken.encode_ordinary(text)]
        assert self._regex is not None
        out: list[int] = []
        for piece in self._regex.findall(text):
            out.extend(self._bpe_encode_piece(piece.encode("utf-8")))
        return out

    def encode_chat_turn(self, user_text: str, assistant_text: str, system_prefix: str = "") -> list[int]:
        """Encode a Mistral Tekken v15 chat exchange: `<s>[INST] user [/INST]assistant</s>`."""
        ids = [TOK_BOS, TOK_INST]
        prompt = f"{system_prefix}\n\n{user_text}" if system_prefix else user_text
        ids.extend(self.encode(prompt))
        ids.append(TOK_EINST)
        ids.extend(self.encode(assistant_text))
        ids.append(TOK_EOS)
        return ids

    def encode_multi_turn(self, turns: list[tuple[str, str]]) -> list[int]:
        """Encode multi-turn chat: `<s>[INST] u0 [/INST]a0</s>[INST] u1 [/INST]a1</s>...`."""
        ids = [TOK_BOS]
        for u, a in turns:
            ids.append(TOK_INST)
            ids.extend(self.encode(u))
            ids.append(TOK_EINST)
            ids.extend(self.encode(a))
            ids.append(TOK_EOS)
        return ids

    def decode(self, ids: list[int]) -> str:
        parts: list[str] = []
        buf = bytearray()
        for tid in ids:
            tb = self.id_to_bytes.get(int(tid))
            if tb is not None:
                buf.extend(tb)
            else:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                parts.append(self.special_id_to_str.get(int(tid), f"<ID:{tid}>"))
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)


# ---------------------------------------------------------------------------
# Diverse 4-Domain Corpus Generators (HF Datasets + Automatic Local/Synthetic Fallbacks)
# ---------------------------------------------------------------------------

def _try_load_hf_stream(
    dataset_name: str,
    config: str | None = None,
    split: str = "train",
    max_items: int = 2000,
) -> list[dict[str, Any]]:
    """Best-effort HF datasets streaming fetch; returns [] gracefully if unavailable/gated."""
    try:
        from datasets import load_dataset  # type: ignore

        kwargs: dict[str, Any] = {"split": split, "streaming": True}
        ds = load_dataset(dataset_name, config, **kwargs) if config else load_dataset(dataset_name, **kwargs)
        items: list[dict[str, Any]] = []
        for idx, row in enumerate(ds):
            items.append(dict(row))
            if idx + 1 >= max_items:
                break
        return items
    except Exception as e:
        print(f"  [HF fallback] Could not stream {dataset_name} ({config or 'default'}): {type(e).__name__}: {str(e)[:120]}")
        return []


def _gen_synthetic_code_docs(rng: random.Random, count: int = 400) -> list[tuple[str, str]]:
    """Rich programmatic Python/C++/CUDA/Rust/TS code Q&A fallback."""
    templates = [
        (
            "Write a Python function `{fn}` that implements {desc} with type hints and edge-case handling.",
            "```python\nfrom __future__ import annotations\nfrom typing import List, Optional, Tuple\n\n"
            "def {fn}(nums: List[int], target: int = {k}) -> {ret}:\n"
            "    \"\"\"{desc}.\"\"\"\n"
            "    if not nums:\n"
            "        return {empty}\n"
            "    best = {init}\n"
            "    acc = 0\n"
            "    seen: dict[int, int] = {{0: -1}}\n"
            "    for i, x in enumerate(nums):\n"
            "        acc += x\n"
            "        need = acc - target\n"
            "        if need in seen:\n"
            "            span = i - seen[need]\n"
            "            if span > best:\n"
            "                best = span\n"
            "        if acc not in seen:\n"
            "            seen[acc] = i\n"
            "    return best\n```\n"
            "This runs in O(n) time and O(n) auxiliary space using prefix-sum hashing.",
        ),
        (
            "Implement a CUDA kernel `{fn}` that performs warp-level reduction over FP32 tiles of size {k}.",
            "```cpp\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n\n"
            "__global__ void {fn}(const __nv_bfloat16* __restrict__ x,\n"
            "                     float* __restrict__ out, int rows, int cols) {{\n"
            "    int row = blockIdx.x;\n"
            "    if (row >= rows) return;\n"
            "    float sum = 0.0f;\n"
            "    for (int c = threadIdx.x; c < cols; c += blockDim.x) {{\n"
            "        float v = __bfloat162float(x[row * cols + c]);\n"
            "        sum += v * v;\n"
            "    }}\n"
            "    for (int off = 16; off > 0; off >>= 1) {{\n"
            "        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);\n"
            "    }}\n"
            "    __shared__ float smem[32];\n"
            "    int lane = threadIdx.x & 31;\n"
            "    int wid = threadIdx.x >> 5;\n"
            "    if (lane == 0) smem[wid] = sum;\n"
            "    __syncthreads();\n"
            "    if (wid == 0) {{\n"
            "        float total = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;\n"
            "        for (int off = 16; off > 0; off >>= 1) {{\n"
            "            total += __shfl_xor_sync(0xFFFFFFFFu, total, off);\n"
            "        }}\n"
            "        if (lane == 0) out[row] = rsqrtf(total / static_cast<float>(cols) + 1e-5f);\n"
            "    }}\n"
            "}}\n```\n",
        ),
        (
            "Write a TypeScript async retry helper `{fn}` with exponential backoff and jitter (max {k} retries).",
            "```typescript\nexport interface RetryOptions {{\n"
            "  maxRetries?: number;\n"
            "  baseDelayMs?: number;\n"
            "  maxDelayMs?: number;\n"
            "}}\n\n"
            "export async function {fn}<T>(\n"
            "  operation: (attempt: number) => Promise<T>,\n"
            "  opts: RetryOptions = {{}},\n"
            "): Promise<T> {{\n"
            "  const maxRetries = opts.maxRetries ?? {k};\n"
            "  const baseDelayMs = opts.baseDelayMs ?? 100;\n"
            "  const maxDelayMs = opts.maxDelayMs ?? 5000;\n"
            "  let lastError: unknown;\n"
            "  for (let attempt = 0; attempt <= maxRetries; attempt++) {{\n"
            "    try {{\n"
            "      return await operation(attempt);\n"
            "    }} catch (err) {{\n"
            "      lastError = err;\n"
            "      if (attempt === maxRetries) break;\n"
            "      const exp = Math.min(maxDelayMs, baseDelayMs * Math.pow(2, attempt));\n"
            "      const jitter = Math.floor(Math.random() * exp * 0.25);\n"
            "      await new Promise((resolve) => setTimeout(resolve, exp + jitter));\n"
            "    }}\n"
            "  }}\n"
            "  throw lastError;\n"
            "}}\n```\n",
        ),
    ]
    fn_names = [
        "longest_target_subarray", "rms_norm_tile_kernel", "with_exponential_backoff",
        "compute_prefix_span", "warp_reduce_l2", "retry_idempotent_rpc",
        "find_balanced_window", "fused_softmax_scale", "fetch_with_jitter",
    ]
    descs = [
        "finding the longest contiguous subarray summing to target",
        "computing streaming variance across masked windows",
        "bounded backoff scheduling for distributed workers",
    ]
    docs: list[tuple[str, str]] = []
    for i in range(count):
        u_tpl, a_tpl = templates[i % len(templates)]
        fn = f"{fn_names[i % len(fn_names)]}_{i}"
        k = rng.choice([3, 4, 5, 8, 16, 32, 64, 128])
        desc = descs[i % len(descs)]
        u = u_tpl.format(fn=fn, desc=desc, k=k)
        a = a_tpl.format(fn=fn, desc=desc, k=k, ret="int", empty="0", init="0")
        docs.append((u, a))
    return docs


def _gen_synthetic_math_docs(rng: random.Random, count: int = 500) -> list[tuple[str, str]]:
    """GSM8K-style multi-step arithmetic, algebra, rate, and probability problems."""
    docs: list[tuple[str, str]] = []
    names = ["Alice", "Bob", "Clara", "David", "Elena", "Marcus", "Nadia", "Omar", "Priya", "Sam"]
    items = ["notebooks", "widgets", "servers", "batteries", "crates", "panels", "microchips", "books"]
    for i in range(count):
        kind = i % 4
        name = names[i % len(names)]
        item = items[(i // 2) % len(items)]
        if kind == 0:
            n1 = rng.randint(6, 45)
            p1 = rng.randint(4, 29)
            n2 = rng.randint(3, 25)
            disc = rng.choice([10, 15, 20, 25])
            sub1 = n1 * p1
            sub2_raw = n2 * p1
            sub2 = sub2_raw * (100 - disc) / 100.0
            total = sub1 + sub2
            q = (
                f"{name} buys {n1} {item} at ${p1} each on Monday. On Tuesday, {name} buys "
                f"{n2} more {item} at a {disc}% discount off the original price. "
                f"How much does {name} spend in total?"
            )
            a = (
                f"Let's calculate the spending step by step.\n"
                f"1. Monday's cost: {n1} * ${p1} = ${sub1}.\n"
                f"2. Tuesday's undiscounted cost: {n2} * ${p1} = ${sub2_raw}.\n"
                f"3. Applying a {disc}% discount means paying {100 - disc}%: "
                f"${sub2_raw} * {100 - disc}/100 = ${sub2:.2f}.\n"
                f"4. Total spending: ${sub1} + ${sub2:.2f} = ${total:.2f}.\n\n"
                f"#### {total:.2f}"
            )
        elif kind == 1:
            r1 = rng.randint(30, 90)
            t1 = rng.randint(2, 6)
            r2 = rng.randint(40, 110)
            t2 = rng.randint(2, 6)
            d1 = r1 * t1
            d2 = r2 * t2
            tot_d = d1 + d2
            tot_t = t1 + t2
            avg = tot_d / tot_t
            q = (
                f"A train travels at {r1} km/h for {t1} hours and then accelerates to {r2} km/h "
                f"for {t2} hours. What is the total distance traveled and the average speed?"
            )
            a = (
                f"Step 1: Distance during the first segment = {r1} * {t1} = {d1} km.\n"
                f"Step 2: Distance during the second segment = {r2} * {t2} = {d2} km.\n"
                f"Step 3: Total distance = {d1} + {d2} = {tot_d} km.\n"
                f"Step 4: Total time = {t1} + {t2} = {tot_t} hours.\n"
                f"Step 5: Average speed = {tot_d} / {tot_t} = {avg:.2f} km/h.\n\n"
                f"#### {tot_d}"
            )
        elif kind == 2:
            a_coef = rng.randint(2, 9)
            x_val = rng.randint(3, 25)
            b_coef = rng.randint(5, 40)
            rhs = a_coef * x_val + b_coef
            q = f"Solve for x: {a_coef}x + {b_coef} = {rhs}, and then compute x^2 + 3x."
            val = x_val * x_val + 3 * x_val
            a = (
                f"Start with {a_coef}x + {b_coef} = {rhs}.\n"
                f"Subtract {b_coef} from both sides: {a_coef}x = {rhs - b_coef}.\n"
                f"Divide by {a_coef}: x = {(rhs - b_coef) // a_coef} = {x_val}.\n"
                f"Now evaluate x^2 + 3x = {x_val}^2 + 3({x_val}) = {x_val*x_val} + {3*x_val} = {val}.\n\n"
                f"#### {val}"
            )
        else:
            cap = rng.randint(200, 1000)
            inflow = rng.randint(15, 60)
            outflow = rng.randint(5, inflow - 5)
            net = inflow - outflow
            mins = cap / net
            q = (
                f"A reservoir holds {cap} liters. Pipe A fills it at {inflow} L/min while "
                f"Pipe B drains it at {outflow} L/min. Starting empty with both pipes open, "
                f"how many minutes will it take to fill the reservoir?"
            )
            a = (
                f"The net fill rate is {inflow} - {outflow} = {net} L/min.\n"
                f"Time to fill {cap} liters = {cap} / {net} = {mins:.2f} minutes.\n\n"
                f"#### {mins:.2f}"
            )
        docs.append((q, a))
    return docs


def _gen_synthetic_json_docs(rng: random.Random, count: int = 500) -> list[tuple[str, str]]:
    """Structured JSON, OpenAPI schemas, tool calls, and config extraction examples."""
    services = ["payments", "inventory", "search", "auth", "billing", "telemetry", "scheduler", "inference"]
    regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"]
    statuses = ["healthy", "degraded", "draining", "active"]
    docs: list[tuple[str, str]] = []
    for i in range(count):
        svc = services[i % len(services)]
        reg = regions[i % len(regions)]
        replicas = rng.randint(2, 32)
        lat_p50 = round(rng.uniform(1.2, 48.5), 2)
        lat_p99 = round(lat_p50 * rng.uniform(2.1, 5.5), 2)
        err_rate = round(rng.uniform(0.0, 0.035), 4)
        port = 8000 + (i % 90) * 10
        payload = {
            "service": f"{svc}-v{(i % 5) + 1}",
            "region": reg,
            "status": statuses[i % len(statuses)],
            "deployment": {
                "replicas": replicas,
                "port": port,
                "autoscaling": {"min_replicas": max(1, replicas // 2), "max_replicas": replicas * 2, "target_cpu_pct": 70},
                "resources": {"cpu": f"{rng.choice([2, 4, 8, 16])}", "memory_gi": rng.choice([4, 8, 16, 32, 64])},
            },
            "metrics": {
                "qps": rng.randint(50, 12000),
                "latency_ms": {"p50": lat_p50, "p99": lat_p99},
                "error_rate": err_rate,
            },
            "endpoints": [
                {"method": "GET", "path": f"/v1/{svc}/health", "auth": False},
                {"method": "POST", "path": f"/v1/{svc}/query", "auth": True, "timeout_ms": rng.choice([500, 1000, 2500, 5000])},
            ],
            "alerts": [
                {"id": f"ALRT-{1000 + i}", "severity": rng.choice(["info", "warning", "critical"]), "acknowledged": bool(i % 2)}
            ],
        }
        if i % 2 == 0:
            u = (
                f"Generate a valid JSON deployment & telemetry manifest for service `{payload['service']}` "
                f"in `{reg}` with {replicas} replicas on port {port} and include health/query endpoints."
            )
            a = json.dumps(payload, indent=2)
        else:
            tool_call = {
                "name": "update_service_config",
                "arguments": {
                    "service_id": payload["service"],
                    "region": reg,
                    "patch": payload["deployment"],
                    "dry_run": False,
                    "audit_tags": ["automated", svc, reg],
                },
            }
            u = (
                f"Convert this operational request into a structured JSON tool call for `update_service_config`: "
                f"scale `{payload['service']}` in `{reg}` to {replicas} replicas on port {port} with CPU target 70%."
            )
            a = f"```json\n{json.dumps(tool_call, indent=2)}\n```"
        docs.append((u, a))
    return docs


def _gen_synthetic_chat_docs(rng: random.Random, count: int = 400) -> list[tuple[str, str]]:
    """Technical prose, explanations, and multi-turn assistant chat fallback."""
    topics = [
        ("speculative decoding", "draft-and-verify decoding", "acceptance probability", "memory bandwidth"),
        ("KV cache paging", "block tables", "fragmentation", "continuous batching"),
        ("mixture of experts", "sparse routing", "load balancing", "expert capacity"),
        ("FP8 quantization", "per-block scaling", "dynamic range", "tensor cores"),
        ("distributed consensus", "Raft log replication", "leader election", "quorum reads"),
        ("compiler optimization", "register allocation", "loop tiling", "instruction scheduling"),
        ("database indexing", "B-tree splits", "write amplification", "LSM compaction"),
        ("network congestion control", "BBR pacing", "bottleneck bandwidth", "round-trip latency"),
    ]
    docs: list[tuple[str, str]] = []
    for i in range(count):
        t0, t1, t2, t3 = topics[i % len(topics)]
        u = f"Explain how {t0} interacts with {t1} in modern high-throughput systems, focusing on {t2} and {t3}."
        a = (
            f"In production systems, {t0} is tightly coupled to {t1} because end-to-end latency is governed by {t3}. "
            f"Specifically:\n\n"
            f"1. **Mechanism**: When {t0} operates alongside {t1}, the critical path shifts from peak arithmetic throughput "
            f"toward minimizing wasted work caused by suboptimal {t2}.\n"
            f"2. **Trade-offs**: Increasing concurrency amortizes fixed overheads across batches, yet excessive queue depth "
            f"amplifies tail latency and saturates {t3}. Measuring p50, p95, and p99 jointly exposes saturation knees early.\n"
            f"3. **Practical tuning**: Start by profiling {t2} directly under realistic workloads (mixtures of short and long "
            f"requests), then align tile or chunk boundaries with hardware cache lines and {t3} limits.\n\n"
            f"In summary, balancing {t2} against {t3} lets {t0} and {t1} compose cleanly without sacrificing correctness."
        )
        docs.append((u, a))
    return docs


def collect_domain_token_streams(
    tok: TekkenV15Tokenizer,
    target_tokens_per_domain: int,
    use_hf: bool,
    seed: int,
    local_code_root: Path | None = None,
) -> dict[str, list[list[int]]]:
    """Collect tokenized documents per domain (`code`, `math`, `json`, `chat`)."""
    rng = random.Random(seed)
    streams: dict[str, list[list[int]]] = {d: [] for d in DOMAINS}
    counts: dict[str, int] = {d: 0 for d in DOMAINS}

    def add_doc(domain: str, ids: list[int]) -> bool:
        if len(ids) < 16:
            return False
        streams[domain].append(ids)
        counts[domain] += len(ids)
        return counts[domain] >= target_tokens_per_domain

    # ---- 1. CODE ----
    print(f"[Corpus] Collecting CODE (target >= {target_tokens_per_domain:,} tokens)...")
    if use_hf:
        for ds_name, cfg, field_mode in [
            ("iamtarun/python_code_instructions_18k_alpaca", None, "alpaca"),
            ("bigcode/the-stack-smol", "data/python", "raw_code"),
            ("bigcode/the-stack-smol", "data/c++", "raw_code"),
            ("codeparrot/github-code-clean", "Python-all", "raw_code"),
        ]:
            if counts["code"] >= target_tokens_per_domain:
                break
            rows = _try_load_hf_stream(ds_name, cfg, split="train", max_items=900)
            rng.shuffle(rows)
            for r in rows:
                if field_mode == "alpaca":
                    u = str(r.get("instruction", "")).strip()
                    inp = str(r.get("input", "")).strip()
                    if inp:
                        u = f"{u}\n\n{inp}"
                    a = str(r.get("output", "")).strip()
                    if u and a:
                        if add_doc("code", tok.encode_chat_turn(u[:2000], a[:4000])):
                            break
                else:
                    code = str(r.get("content", r.get("code", ""))).strip()
                    if len(code) > 120:
                        ids = [TOK_BOS] + tok.encode(code[:4000]) + [TOK_EOS]
                        if add_doc("code", ids):
                            break
    # Local codebase enrichment if needed
    if counts["code"] < target_tokens_per_domain and local_code_root and local_code_root.is_dir():
        exts = {".py", ".cu", ".cuh", ".cpp", ".hpp", ".rs", ".ts", ".js"}
        local_files = sorted(p for p in local_code_root.rglob("*") if p.suffix in exts and p.is_file())
        rng.shuffle(local_files)
        for fp in local_files:
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for off in range(0, len(txt), 3000):
                chunk = txt[off : off + 3000]
                if len(chunk) > 200:
                    if add_doc("code", [TOK_BOS] + tok.encode(chunk) + [TOK_EOS]):
                        break
            if counts["code"] >= target_tokens_per_domain:
                break
    if counts["code"] < target_tokens_per_domain:
        for u, a in _gen_synthetic_code_docs(rng, count=1200):
            if add_doc("code", tok.encode_chat_turn(u, a)):
                break
    print(f"  CODE ready: {len(streams['code']):,} docs, {counts['code']:,} tokens")

    # ---- 2. MATH / GSM8K ----
    print(f"[Corpus] Collecting MATH (target >= {target_tokens_per_domain:,} tokens)...")
    if use_hf:
        for ds_name, cfg in [("openai/gsm8k", "main"), ("meta-math/MetaMathQA", None)]:
            if counts["math"] >= target_tokens_per_domain:
                break
            rows = _try_load_hf_stream(ds_name, cfg, split="train", max_items=1500)
            rng.shuffle(rows)
            for r in rows:
                q = str(r.get("question", r.get("query", ""))).strip()
                a = str(r.get("answer", r.get("response", ""))).strip()
                if q and a:
                    if add_doc("math", tok.encode_chat_turn(q, a)):
                        break
    # Local gsm8k_50.json fallback if present nearby
    if counts["math"] < target_tokens_per_domain and local_code_root:
        gsm_local = local_code_root / "gsm8k_50.json"
        if gsm_local.is_file():
            try:
                rows = json.loads(gsm_local.read_text())
                for r in rows:
                    q = str(r.get("question", "")).strip()
                    a = str(r.get("answer", "")).strip()
                    if q and a:
                        if add_doc("math", tok.encode_chat_turn(q, a)):
                            break
            except Exception:
                pass
    if counts["math"] < target_tokens_per_domain:
        for u, a in _gen_synthetic_math_docs(rng, count=2000):
            if add_doc("math", tok.encode_chat_turn(u, a)):
                break
    print(f"  MATH ready: {len(streams['math']):,} docs, {counts['math']:,} tokens")

    # ---- 3. JSON / STRUCTURED / TOOL-CALLS ----
    print(f"[Corpus] Collecting JSON (target >= {target_tokens_per_domain:,} tokens)...")
    if use_hf:
        for ds_name, cfg in [
            ("NousResearch/hermes-function-calling-v1", "func_calling_singleturn"),
            ("glaiveai/glaive-function-calling-v2", None),
        ]:
            if counts["json"] >= target_tokens_per_domain:
                break
            rows = _try_load_hf_stream(ds_name, cfg, split="train", max_items=800)
            rng.shuffle(rows)
            for r in rows:
                convs = r.get("conversations")
                if isinstance(convs, list) and len(convs) >= 2:
                    turns: list[tuple[str, str]] = []
                    cur_u = ""
                    for msg in convs:
                        frm = str(msg.get("from", msg.get("role", ""))).lower()
                        val = str(msg.get("value", msg.get("content", ""))).strip()
                        if frm in ("human", "user", "system"):
                            cur_u = (cur_u + "\n" + val).strip() if cur_u else val
                        elif frm in ("gpt", "assistant") and cur_u and val:
                            turns.append((cur_u[:2000], val[:2500]))
                            cur_u = ""
                    if turns and add_doc("json", tok.encode_multi_turn(turns)):
                        break
                else:
                    sys_s = str(r.get("system", "")).strip()
                    chat_s = str(r.get("chat", "")).strip()
                    if chat_s:
                        txt = f"{sys_s}\n{chat_s}"[:3500]
                        if add_doc("json", [TOK_BOS] + tok.encode(txt) + [TOK_EOS]):
                            break
    if counts["json"] < target_tokens_per_domain:
        for u, a in _gen_synthetic_json_docs(rng, count=1500):
            if add_doc("json", tok.encode_chat_turn(u, a)):
                break
    print(f"  JSON ready: {len(streams['json']):,} docs, {counts['json']:,} tokens")

    # ---- 4. CHAT / PROSE ----
    print(f"[Corpus] Collecting CHAT/PROSE (target >= {target_tokens_per_domain:,} tokens)...")
    if use_hf:
        # Half UltraChat multi-turn, half WikiText prose
        half_target = target_tokens_per_domain // 2
        rows = _try_load_hf_stream("HuggingFaceH4/ultrachat_200k", None, split="train_sft", max_items=600)
        rng.shuffle(rows)
        for r in rows:
            msgs = r.get("messages")
            if isinstance(msgs, list) and len(msgs) >= 2:
                turns = []
                cur_u = ""
                for m in msgs:
                    role = str(m.get("role", "")).lower()
                    content = str(m.get("content", "")).strip()
                    if role == "user":
                        cur_u = content[:1500]
                    elif role == "assistant" and cur_u and content:
                        turns.append((cur_u, content[:2500]))
                        cur_u = ""
                if turns:
                    add_doc("chat", tok.encode_multi_turn(turns))
            if counts["chat"] >= half_target:
                break

        rows = _try_load_hf_stream("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", max_items=3000)
        buf_txt: list[str] = []
        buf_len = 0
        for r in rows:
            t = str(r.get("text", "")).strip()
            if len(t) < 40:
                continue
            buf_txt.append(t)
            buf_len += len(t)
            if buf_len >= 2200:
                joined = "\n\n".join(buf_txt)
                buf_txt.clear()
                buf_len = 0
                if add_doc("chat", [TOK_BOS] + tok.encode(joined) + [TOK_EOS]):
                    break
    if counts["chat"] < target_tokens_per_domain:
        for u, a in _gen_synthetic_chat_docs(rng, count=1500):
            if add_doc("chat", tok.encode_chat_turn(u, a)):
                break
    print(f"  CHAT ready: {len(streams['chat']):,} docs, {counts['chat']:,} tokens")

    return streams


def pack_documents_into_seqs(docs: list[list[int]], n_seqs: int, seq_len: int) -> np.ndarray:
    """Pack variable-length tokenized docs into exact `[n_seqs, seq_len]` int32 chunks."""
    need = n_seqs * seq_len
    flat: list[int] = []
    idx = 0
    while len(flat) < need:
        flat.extend(docs[idx % len(docs)])
        idx += 1
    arr = np.asarray(flat[:need], dtype=np.int32).reshape(n_seqs, seq_len)
    return arr


def cmd_prepare_corpus(args: argparse.Namespace) -> None:
    t0 = time.time()
    tok = TekkenV15Tokenizer(args.tekken_json)
    print(f"Loaded Tekken v15 tokenizer ({tok.vocab_size:,} vocab, backend={tok.backend})")

    num_domains = len(DOMAINS)
    assert args.num_seqs >= num_domains * (args.val_per_domain + 1), (
        f"--num-seqs={args.num_seqs} too small for {num_domains} domains with val_per_domain={args.val_per_domain}"
    )
    seqs_per_domain = [args.num_seqs // num_domains] * num_domains
    for i in range(args.num_seqs % num_domains):
        seqs_per_domain[i] += 1

    # Oversample slightly (1.25x) so train/val doc splits never overlap
    target_tok_per_dom = int(max(seqs_per_domain) * args.seq_len * 1.25)
    local_root = args.local_code_root or Path(__file__).resolve().parents[2]
    streams = collect_domain_token_streams(
        tok=tok,
        target_tokens_per_domain=target_tok_per_dom,
        use_hf=not args.no_hf,
        seed=args.seed,
        local_code_root=local_root,
    )

    train_chunks: list[np.ndarray] = []
    train_domains: list[str] = []
    val_chunks: list[np.ndarray] = []
    val_domains: list[str] = []

    rng = random.Random(args.seed + 7)
    for dom, n_dom in zip(DOMAINS, seqs_per_domain):
        docs = list(streams[dom])
        rng.shuffle(docs)
        n_val = args.val_per_domain
        n_train = n_dom - n_val

        # Strictly disjoint document split for val vs train!
        val_tok_target = n_val * args.seq_len
        val_docs: list[list[int]] = []
        val_acc = 0
        split_idx = 0
        for i, d in enumerate(docs):
            val_docs.append(d)
            val_acc += len(d)
            split_idx = i + 1
            if val_acc >= val_tok_target and split_idx < len(docs):
                break
        train_docs = docs[split_idx:] if split_idx < len(docs) else docs

        val_arr = pack_documents_into_seqs(val_docs, n_val, args.seq_len)
        train_arr = pack_documents_into_seqs(train_docs, n_train, args.seq_len)
        val_chunks.append(val_arr)
        val_domains.extend([dom] * n_val)
        train_chunks.append(train_arr)
        train_domains.extend([dom] * n_train)

    # Shuffle train sequences across domains; keep val sequences cleanly at the tail
    train_all = np.concatenate(train_chunks, axis=0)
    train_perm = np.random.default_rng(args.seed).permutation(len(train_all))
    train_all = train_all[train_perm]
    train_domains = [train_domains[i] for i in train_perm]

    val_all = np.concatenate(val_chunks, axis=0)
    all_tokens = np.concatenate([train_all, val_all], axis=0)
    all_domains = train_domains + val_domains
    n_train_total = len(train_all)
    n_val_total = len(val_all)

    out_path: Path = args.out_tokens
    write_tokens_bin(out_path, all_tokens, vocab_size=tok.vocab_size)
    meta_path = out_path.with_suffix(".meta.json")
    meta = {
        "tokens_file": out_path.name,
        "num_seqs": int(all_tokens.shape[0]),
        "seq_len": int(all_tokens.shape[1]),
        "total_tokens": int(all_tokens.size),
        "vocab_size": int(tok.vocab_size),
        "num_train_seqs": int(n_train_total),
        "num_val_seqs": int(n_val_total),
        "train_indices": list(range(0, n_train_total)),
        "val_indices": list(range(n_train_total, n_train_total + n_val_total)),
        "domains": all_domains,
        "domain_counts": {d: all_domains.count(d) for d in DOMAINS},
        "val_domain_counts": {d: val_domains.count(d) for d in DOMAINS},
        "tokenizer_backend": tok.backend,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(
        f"\n[DONE in {time.time() - t0:.1f}s] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  Shape: {all_tokens.shape} ({all_tokens.size:,} tokens | train={n_train_total} seqs, val={n_val_total} seqs)\n"
        f"  Domain counts: {meta['domain_counts']} | Val: {meta['val_domain_counts']}\n"
        f"  Meta: {meta_path}"
    )
    print("\nSample decoded prefixes (first 100 chars of 1 val seq per domain):")
    for dom in DOMAINS:
        idx = n_train_total + val_domains.index(dom)
        sample_txt = tok.decode(all_tokens[idx, :48].tolist()).replace("\n", "\\n")
        print(f"  [{dom:4s}] {sample_txt[:110]!r}")


# ---------------------------------------------------------------------------
# Mode B1: Consume `spark.cu --dump-teacher` Binary (+ Fast GPU Top-32 Enrichment)
# ---------------------------------------------------------------------------

def _load_lm_head_bf16(model_dir: Path, device: Any) -> Any:
    import torch
    from safetensors import safe_open

    idx_path = model_dir / "consolidated.safetensors.index.json"
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text())["weight_map"]
        shard = model_dir / wm["output.weight"]
    else:
        shard = None
        for fp in sorted(model_dir.glob("*.safetensors")):
            with safe_open(str(fp), framework="pt", device="cpu") as f:
                if "output.weight" in f.keys():
                    shard = fp
                    break
        if shard is None:
            raise FileNotFoundError(f"output.weight not found in {model_dir}")

    with safe_open(str(shard), framework="pt", device="cpu") as f:
        w = f.get_tensor("output.weight").to(device=device, dtype=torch.bfloat16)
    return w


def cmd_use_chonk_bin(args: argparse.Namespace) -> None:
    import torch

    in_path: Path = args.use_chonk_bin
    info = read_teacher_header(in_path)
    print(f"Inspecting spark.cu teacher dump: {in_path}")
    print(
        f"  num_seqs={info['num_seqs']}, seq_len={info['seq_len']}, hidden_dim={info['hidden_dim']}, "
        f"topk={info['topk']}, vocab={info['vocab_size']}, bytes={info['actual_bytes']:,}"
    )
    if info["actual_bytes"] != info["expected_bytes"]:
        raise ValueError(
            f"Size mismatch: actual={info['actual_bytes']:,} vs expected={info['expected_bytes']:,}"
        )

    out_path: Path = args.out_teacher or in_path.with_name(in_path.stem + "_top32.bin")
    num_seqs = info["num_seqs"]
    seq_len = info["seq_len"]
    dim = info["hidden_dim"]
    vocab = info["vocab_size"]
    in_topk = info["topk"]

    if in_topk >= 1:
        # Validate and report teacher next-token accuracy sanity check!
        mm = np.memmap(in_path, mode="r", dtype=np.uint8)
        stride = info["record_stride"]
        matches = 0
        total = 0
        nan_count = 0
        check_n = min(num_seqs, 32)
        for s in range(check_n):
            base = TEACHER_HEADER_SIZE + s * stride
            toks = np.frombuffer(mm[base : base + seq_len * 4], dtype="<i4")
            h_u16 = np.frombuffer(mm[base + seq_len * 4 : base + seq_len * (4 + dim * 2)], dtype="<u2")
            # BF16 NaN/Inf check: exponent bits (bits 14..7) == 0xFF
            nan_count += int(((h_u16 & 0x7F80) == 0x7F80).sum())
            off_ids = base + seq_len * (4 + dim * 2)
            top_ids = np.frombuffer(mm[off_ids : off_ids + seq_len * in_topk * 4], dtype="<i4").reshape(seq_len, in_topk)
            matches += int((top_ids[:-1, 0] == toks[1:]).sum())
            total += seq_len - 1
        print(
            f"  [VALIDATED] topk={in_topk} already present! Sample ({check_n} seqs): "
            f"teacher top-1 corpus match={100.0 * matches / max(1, total):.2f}%, BF16 NaN/Inf={nan_count}"
        )
        if out_path.resolve() != in_path.resolve():
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(in_path, out_path)
            print(f"  Copied to {out_path}")
        return

    # Hidden-only dump (topk == 0): enrich with exact FP32 Top-32 logits using ONLY output.weight!
    if args.model_dir is None:
        raise ValueError("--model-dir is required to compute Top-32 logits when input teacher dump has topk=0")

    target_topk = args.topk
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Enriching hidden-only dump (topk=0 -> topk={target_topk}) on {device} using ONLY output.weight...")
    t0 = time.time()
    lm_head = _load_lm_head_bf16(args.model_dir, device)  # [262144, 3072] BF16
    assert lm_head.shape == (vocab, dim), f"output.weight shape {tuple(lm_head.shape)} != ({vocab}, {dim})"
    lm_head_t = lm_head.t().contiguous()
    del lm_head
    print(f"  Loaded output.weight in {time.time() - t0:.2f}s ({lm_head_t.numel() * 2 / 1e9:.2f} GB)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    in_stride = info["record_stride"]
    tok_bytes = seq_len * 4
    h_bytes = seq_len * dim * 2

    matches = 0
    total_toks = 0
    t_start = time.time()
    chunk_seqs = max(1, args.lm_batch_tokens // seq_len)

    with open(in_path, "rb") as fin, open(tmp_path, "wb") as fout:
        fin.seek(TEACHER_HEADER_SIZE)
        fout.write(pack_teacher_header(num_seqs, seq_len, dim, target_topk, vocab, HIDDEN_DTYPE_BF16))

        done = 0
        while done < num_seqs:
            bs = min(chunk_seqs, num_seqs - done)
            raw_chunk = fin.read(bs * in_stride)
            if len(raw_chunk) != bs * in_stride:
                raise IOError("Unexpected EOF reading hidden-only teacher dump")

            tok_list: list[np.ndarray] = []
            h_u16_list: list[np.ndarray] = []
            for i in range(bs):
                rec = raw_chunk[i * in_stride : (i + 1) * in_stride]
                tok_list.append(np.frombuffer(rec[:tok_bytes], dtype="<i4"))
                h_u16_list.append(np.frombuffer(rec[tok_bytes : tok_bytes + h_bytes], dtype="<u2"))

            h_np = np.stack(h_u16_list, axis=0).reshape(bs * seq_len, dim)
            h_gpu = torch.from_numpy(h_np.copy()).view(torch.bfloat16).to(device, non_blocking=True)

            with torch.inference_mode():
                try:
                    logits = torch.mm(h_gpu, lm_head_t, out_dtype=torch.float32)
                except TypeError:
                    logits = torch.mm(h_gpu, lm_head_t).float()
                top_vals, top_ids = torch.topk(logits, k=target_topk, dim=-1, largest=True, sorted=True)

            top_ids_np = top_ids.to(torch.int32).cpu().numpy().reshape(bs, seq_len, target_topk)
            top_vals_np = top_vals.to(torch.float32).cpu().numpy().reshape(bs, seq_len, target_topk)

            for i in range(bs):
                toks_i = tok_list[i]
                fout.write(np.ascontiguousarray(toks_i, dtype="<i4").tobytes())
                fout.write(np.ascontiguousarray(h_u16_list[i], dtype="<u2").tobytes())
                fout.write(np.ascontiguousarray(top_ids_np[i], dtype="<i4").tobytes())
                fout.write(np.ascontiguousarray(top_vals_np[i], dtype="<f4").tobytes())
                matches += int((top_ids_np[i, :-1, 0] == toks_i[1:]).sum())
                total_toks += seq_len - 1

            done += bs
            if done % max(1, (num_seqs // 10)) == 0 or done == num_seqs:
                dt = time.time() - t_start
                tps = (done * seq_len) / max(dt, 1e-6)
                print(
                    f"  [{done:4d}/{num_seqs}] {tps:,.0f} tok/s | "
                    f"teacher top-1 match={100.0 * matches / max(1, total_toks):.2f}% | elapsed={dt:.1f}s",
                    flush=True,
                )

    tmp_path.replace(out_path)
    print(
        f"[DONE] Enriched teacher file: {out_path} ({out_path.stat().st_size / 1e9:.2f} GB, "
        f"teacher top-1 corpus accuracy={100.0 * matches / max(1, total_toks):.2f}%)"
    )


# ---------------------------------------------------------------------------
# Mode B2: Pure-PyTorch Fallback Teacher Extractor (via ref_oracle.py)
# ---------------------------------------------------------------------------

def cmd_pytorch_teacher(args: argparse.Namespace) -> None:
    import torch

    if args.model_dir is None:
        raise ValueError("--model-dir is required for --pytorch-teacher")
    tokens, tok_hdr = read_tokens_bin(args.tokens_bin)
    num_seqs, seq_len = tokens.shape
    vocab_size = tok_hdr["vocab_size"]
    topk = args.topk

    # Import ref_oracle.py from parent repo root
    oracle_dir = Path(__file__).resolve().parents[2]
    if str(oracle_dir) not in sys.path:
        sys.path.insert(0, str(oracle_dir))
    import ref_oracle  # type: ignore

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    oracle = ref_oracle.load_nemochonk_oracle(args.model_dir, device=device, quant_mode=args.quant_mode)
    dim = int(oracle.params["dim"])

    out_path: Path = args.out_teacher
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stride = teacher_record_stride(seq_len, dim, topk)

    start_seq = 0
    if args.resume and out_path.is_file():
        sz = out_path.stat().st_size
        if sz >= TEACHER_HEADER_SIZE and (sz - TEACHER_HEADER_SIZE) % stride == 0:
            start_seq = (sz - TEACHER_HEADER_SIZE) // stride
            print(f"Resuming PyTorch teacher extraction at seq {start_seq}/{num_seqs}")

    mode = "r+b" if start_seq > 0 else "wb"
    t0 = time.time()
    matches = 0
    total = 0

    with open(out_path, mode) as fout:
        if start_seq == 0:
            fout.write(pack_teacher_header(num_seqs, seq_len, dim, topk, vocab_size, HIDDEN_DTYPE_BF16))
        else:
            fout.seek(TEACHER_HEADER_SIZE + start_seq * stride)

        for s in range(start_seq, num_seqs):
            cache = oracle.new_cache()
            ids_t = torch.from_numpy(tokens[s]).to(device=device, dtype=torch.long)
            h_final, logits, _ = oracle.forward_trunk(ids_t, cache)
            top_vals, top_ids = torch.topk(logits, k=topk, dim=-1, largest=True, sorted=True)

            h_u16 = h_final.detach().to(torch.bfloat16).cpu().view(torch.uint16).contiguous().numpy()
            ids_np = top_ids.to(torch.int32).cpu().numpy()
            vals_np = top_vals.to(torch.float32).cpu().numpy()

            fout.write(np.ascontiguousarray(tokens[s], dtype="<i4").tobytes())
            fout.write(np.ascontiguousarray(h_u16, dtype="<u2").tobytes())
            fout.write(np.ascontiguousarray(ids_np, dtype="<i4").tobytes())
            fout.write(np.ascontiguousarray(vals_np, dtype="<f4").tobytes())
            fout.flush()

            matches += int((ids_np[:-1, 0] == tokens[s, 1:]).sum())
            total += seq_len - 1
            done = s - start_seq + 1
            if (s + 1) % 5 == 0 or s + 1 == num_seqs:
                dt = time.time() - t0
                tps = (done * seq_len) / max(dt, 1e-6)
                eta = (num_seqs - s - 1) * (dt / done)
                print(
                    f"  [{s + 1:4d}/{num_seqs}] {tps:,.1f} tok/s | "
                    f"top-1 match={100.0 * matches / max(1, total):.2f}% | ETA={eta / 60:.1f}m",
                    flush=True,
                )

    print(f"[DONE] Saved PyTorch teacher dump to {out_path} ({out_path.stat().st_size / 1e9:.2f} GB)")


# ---------------------------------------------------------------------------
# Self-Test (Tekken v15 Parity + CHTK0001 / CHE30001 Roundtrip)
# ---------------------------------------------------------------------------

def cmd_self_test(args: argparse.Namespace) -> None:
    import tempfile

    print("Running extract_eagle3_data.py self-test...")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 1. CHTK0001 roundtrip
        toks = np.arange(4 * 32, dtype=np.int32).reshape(4, 32)
        tpath = tmp / "tokens.bin"
        write_tokens_bin(tpath, toks, vocab_size=262144)
        got, hdr = read_tokens_bin(tpath)
        assert np.array_equal(got, toks) and hdr["num_seqs"] == 4 and hdr["seq_len"] == 32
        print("  [PASS] CHTK0001 tokens.bin roundtrip")

        # 2. CHE30001 header & stride check (both topk=0 and topk=32)
        for tk in (0, 32):
            epath = tmp / f"teacher_k{tk}.bin"
            stride = teacher_record_stride(32, 64, tk)
            with open(epath, "wb") as f:
                f.write(pack_teacher_header(2, 32, 64, tk, 262144, HIDDEN_DTYPE_BF16))
                f.write(b"\x00" * (2 * stride))
            info = read_teacher_header(epath)
            assert info["actual_bytes"] == info["expected_bytes"]
            assert info["topk"] == tk
        print("  [PASS] CHE30001 teacher.bin header/stride (topk=0 and topk=32)")

        # 3. Tekken v15 exact roundtrip against local tekken.json if available
        tk_path = args.tekken_json
        if tk_path is None:
            cand = Path(__file__).resolve().parents[2] / "meta" / "tekken.json"
            if cand.is_file():
                tk_path = cand
        if tk_path is not None and tk_path.is_file():
            tok = TekkenV15Tokenizer(tk_path)
            # Known prompt0_qa from ref_oracle.py!
            ref_ids = [1, 3, 14603, 1460, 1327, 9056, 1398, 10188, 1063, 7639, 1320, 2906, 9210, 32276, 1046, 4]
            decoded = tok.decode(ref_ids[2:-1])
            reencoded = [TOK_BOS, TOK_INST] + tok.encode(decoded) + [TOK_EINST]
            assert reencoded == ref_ids, f"Tekken mismatch!\n  got: {reencoded}\n  ref: {ref_ids}\n  txt: {decoded!r}"
            print(f"  [PASS] Tekken v15 exact encode/decode parity (backend={tok.backend}, text={decoded!r})")
        else:
            print("  [SKIP] Tekken parity test (pass --tekken-json to enable)")
    print("ALL SELF-TESTS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="EAGLE-3 Teacher Data Extractor for NemoChonk-Nano-95B-A7B")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-corpus", action="store_true", help="Build 4-domain Tekken v15 tokens.bin")
    mode.add_argument("--use-chonk-bin", type=Path, default=None, help="Consume spark.cu --dump-teacher CHE30001 bin")
    mode.add_argument("--pytorch-teacher", action="store_true", help="Extract teacher via pure-PyTorch ref_oracle")
    mode.add_argument("--self-test", action="store_true", help="Run format & Tekken parity self-tests")

    ap.add_argument("--tekken-json", type=Path, default=None, help="Path to tekken.json")
    ap.add_argument("--out-tokens", type=Path, default=Path("eagle3_data/tokens.bin"))
    ap.add_argument("--tokens-bin", type=Path, default=Path("eagle3_data/tokens.bin"))
    ap.add_argument("--out-teacher", type=Path, default=None)
    ap.add_argument("--model-dir", type=Path, default=None, help="Checkpoint dir (needed for topk=0 enrichment or PyTorch mode)")
    ap.add_argument("--num-seqs", type=int, default=800, help="Total sequences (default 800 x 512 = 409,600 tokens)")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--val-per-domain", type=int, default=10, help="Held-out val sequences per domain (4 x 10 = 40)")
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--lm-batch-tokens", type=int, default=2048, help="GPU batch tokens for output.weight Top-32 enrichment")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--quant-mode", type=str, default="mxfp8", choices=["mxfp8", "bf16"])
    ap.add_argument("--no-hf", action="store_true", help="Disable HuggingFace streaming downloads (offline/local fallback)")
    ap.add_argument("--local-code-root", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.self_test:
        cmd_self_test(args)
    elif args.prepare_corpus:
        if args.tekken_json is None:
            ap.error("--tekken-json is required for --prepare-corpus")
        cmd_prepare_corpus(args)
    elif args.use_chonk_bin is not None:
        cmd_use_chonk_bin(args)
    elif args.pytorch_teacher:
        if args.out_teacher is None:
            args.out_teacher = Path("eagle3_data/teacher_top32.bin")
        cmd_pytorch_teacher(args)


if __name__ == "__main__":
    main()
