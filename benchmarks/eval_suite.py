#!/usr/bin/env python3
"""Automated Quality & Speed Eval Suite for Mistral 5 Nano (NemoChonk-95B-A7B) on 1x DGX Spark.

Zero external dependencies (Python 3 stdlib only). Works against any OpenAI-compatible
endpoint (spark.cu, Hibana, vLLM, etc.):

Suites:
  --suite gsm8k      : GSM8K-50 accuracy + throughput (concurrent workers, exact numeric match)
  --suite sparkdash  : SparkDash + Tech2Wild comparable speed suite:
                         - Prose 256t (C1 streaming, temp=1.0 matching Mia's SparkDash)
                         - Code 512t (C1 streaming, temp=0.0)
                         - C1 / C2 / C3 / C4 Concurrency Sweep (per-stream & aggregate tok/s + TTFT)
                         - Cold 8K Prefill (2 unique nonce-prefixed 8K prompts, max_tokens=1)
                         - Warm 8K Prefix Cache (reused 8K prefix + new question, max_tokens=1)
  --suite tech2wild  : Exact 10-category Tech2Wild apples-to-apples mix (coding, reasoning, json,
                         html, prose, narrative, summary, format, sql, math; temp=0, effort=low,
                         max_tokens=600) at C=1 (and C4/etc. via --levels), printing per-category
                         tok/s side-by-side against Tech2Wild E32 (71.9 C1 / 126.0 C4)!
  --suite all        : Runs sparkdash + tech2wild + gsm8k + head-to-head scoreboard!

Example:
  python3 eval_suite.py --url http://127.0.0.1:8091 --model nemochonk --suite all --out results.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import random
import re
import statistics
import sys
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GSM8K_PATH = SCRIPT_DIR / "gsm8k_50.json"

# Reference public records on 1x DGX Spark (GB10 sm_121a)
RECORDS = {
    "Tech2Wild E32": {
        "c1_decode": 71.5,
        "c1_prose": 62.9,
        "c1_code": 76.1,
        "c4_agg": 126.0,
        "c4_per_stream": 36.8,
        "cold_8k": 3208.0,
        "gsm8k_50": "48/50 (96.0%) [294/300=98.0%]",
    },
    "Mia vLLM WIP": {
        "c1_decode": 56.0,
        "c1_prose": 56.0,
        "c4_agg": 124.1,
        "c4_per_stream": 31.9,
    },
}

FILLER_WORDS = (
    "the model reads a long document about distributed systems memory bandwidth cache coherence scheduling "
    "kernels tokens experts routing attention sparse indexer state recurrence latency throughput server request "
    "queue batch prefill decode graph capture driver firmware rack cable power thermal fan sensor log metric "
    "blackwell tensor microscaling quantization precision matrix vector pipeline warp thread block register"
).split()

SPARKDASH_PROSE_PROMPTS = [
    "Write a vivid, engaging essay about how oceanic currents shape global climate patterns and coastal ecosystems over centuries. Aim for clear, flowing prose without bullet lists.",
    "Describe the architectural and engineering evolution of suspension bridges from the nineteenth century to modern mega-spans, explaining how materials and aerodynamics changed design.",
    "Write a detailed narrative essay exploring how ancient astronomical observatories influenced calendar systems, maritime navigation, and early scientific methodology.",
    "Explain the history of mechanical timekeeping from medieval water clocks to marine chronometers and how accurate longitude measurement transformed global trade.",
]

SPARKDASH_CODE_PROMPTS = [
    "Write a complete, well-structured Python module implementing an in-memory LRU cache with TTL expiration, thread safety via RLock, O(1) get/put using a custom doubly-linked list, and a clean unit test suite.",
    "Write a complete Python implementation of an A* pathfinding library for weighted 2D grids supporting diagonal movement, obstacle layers, custom heuristics, path smoothing, and comprehensive tests.",
    "Write a complete Python implementation of a lock-free-style ring buffer simulator and a concurrent producer-consumer pipeline with backpressure metrics, graceful shutdown, and unit tests.",
    "Write a complete Python B+ tree implementation supporting insert, range scan, point lookup, node splitting, and validation assertions verifying tree invariants.",
]

# Exact published Tech2Wild E32 per-category C1 / C4 medians (ref-tonyd2wild/results/concurrency/tables.md)
TECH2WILD_E32_CAT_C1 = {
    "coding": 76.1,
    "reasoning": 75.9,
    "json": 75.6,
    "html": 73.7,
    "prose": 62.9,
    "narrative": 53.0,
    "summary": 69.2,
    "format": 74.6,
    "sql": 65.5,
    "math": 73.6,
}

TECH2WILD_E32_CAT_C4 = {
    "coding": 37.6,
    "reasoning": 40.5,
    "json": 41.3,
    "html": 40.5,
    "prose": 33.3,
    "narrative": 27.8,
    "summary": 36.9,
    "format": 38.1,
    "sql": 34.6,
    "math": 38.2,
}

_T2W_SQL_SCHEMA = (
    "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL);\n"
    "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id), "
    "order_date TEXT NOT NULL, amount REAL NOT NULL);\n"
    "CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT NOT NULL, dept TEXT NOT NULL, salary INTEGER NOT NULL);\n"
    "CREATE TABLE sales (id INTEGER PRIMARY KEY, sale_date TEXT NOT NULL, amount REAL NOT NULL);"
)

_T2W_SUMMARY_DOC = (
    "Technical Architecture Report: Hybrid Linear-Attention and Sparse-MQA Inference on Unified Memory Workstations.\n"
    + (
        "Modern 95B-parameter sparse Mixture-of-Experts models with 6.7B active parameters shift single-user "
        "inference into a strictly memory-bandwidth-bound regime on 273 GB/s unified LPDDR5X systems. "
        "Combining 32 Gated DeltaProduct linear-attention blocks with 8 Sparse-MQA blocks keeps per-token KV cache "
        "growth small enough to fit multiple million-token sessions in 128 GB of memory, while routed MXFP4 experts "
        "and selective asymmetric INT4-g32 quantization with MSE range clipping cut per-token weight traffic from "
        "8.21 GB down to under 3.9 GB without degrading GSM8K accuracy. Retaining Sparse-MQA attention and MoE "
        "latent projections in 8-bit MXFP8 halves KL divergence relative to full 4-bit quantization. "
        "Multi-token prediction (MTP) drafts 3 speculative tokens per verification round, achieving ~2.4 mean "
        "accepted tokens per step when fused into a single CUDA graph with in-place metadata updates. "
    ) * 14
)

# Exact 10-category Tech2Wild prompt mix (verbatim from ref-tonyd2wild/results/concurrency/scripts/bench_sweep.py)
TECH2WILD_PROMPTS: list[tuple[str, str, str]] = [
    ("code1", "coding",
     "Write a Python function merge_intervals(intervals) that merges overlapping [start, end] intervals "
     "and returns the merged list sorted by start. Return only one ```python code block."),
    ("reason1", "reasoning",
     "Ana is twice as old as Ben. In 6 years Ana will be 1.5 times Ben's age. How old is Ben now?"
     "\n\nGive your final answer on the last line exactly as: ANSWER: <answer>"),
    ("json1", "json",
     "Extract into a JSON object with keys invoice_id (integer), customer (string), issued (ISO date string), "
     "amount (number), due_days (integer):\n\n\"Invoice 4471 was issued to Marta Ruiz on 2026-03-14 for $1,250.50, due in 30 days.\""
     "\n\nOutput only the JSON, no prose, no code fences."),
    ("html1", "html",
     "Write a complete HTML5 page: a <header> containing an <h1> that reads Spark Bench and a <nav> with three links "
     "(Home, Results, Method), then a <main> containing a <section id=\"summary\"> with one paragraph."
     "\n\nOutput only the HTML."),
    ("prose2", "prose",
     "Write a product description of 80 to 120 words for a compact AI workstation with 128 GB of unified memory. "
     "Do not use the words revolutionary, game-changing, or unleash."),
    ("story2", "narrative",
     "Write a 120 to 200 word fable with a talking fox. State the moral in the final sentence, starting with the word Moral:"),
    ("sum1", "summary",
     "Summarize the following notes in exactly 3 bullet points, each one sentence.\n\n---\n" + _T2W_SUMMARY_DOC),
    ("fmt2", "format",
     "Output a markdown table with the columns Lane | Context | KV pool and two rows: NVFP4 with 262,144 and 295,230; "
     "EXL3 with 1,048,576 and 1,396,551. Output nothing else."),
    ("sql1", "sql",
     "SQLite schema:\n\n" + _T2W_SQL_SCHEMA + "\n\n"
     "Write one query that returns, for each city, the number of orders and the total order amount, keeping only cities "
     "whose total is greater than 500. Columns in this order: city, order_count, total_amount. Sort by total_amount descending. "
     "Return only one ```sql code block containing a single SELECT statement."),
    ("math1", "math",
     "Maya buys 7 notebooks at $3.40 each and pays with a $50 bill. With her change she then buys 3 pens at $1.25 each. "
     "How many dollars does she have left?\n\nGive your final answer on the last line exactly as: ANSWER: <answer>"),
]


# ---------------------------------------------------------------------------
# HTTP / Streaming SSE Client (Zero Dependencies)
# ---------------------------------------------------------------------------

def parse_url(base_url: str) -> tuple[str, str, int, str]:
    u = urllib.parse.urlsplit(base_url.rstrip("/"))
    scheme = u.scheme or "http"
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if scheme == "https" else 80)
    prefix = u.path.rstrip("/")
    return scheme, host, port, prefix


def make_conn(scheme: str, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    return http.client.HTTPConnection(host, port, timeout=timeout)


def post_json(base_url: str, path: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_text(base_url: str, path: str, timeout: float = 5.0) -> str | None:
    url = base_url.rstrip("/") + path
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None


def scrape_mtp_counters(base_url: str) -> dict[str, float] | None:
    """Read Prometheus /metrics counters (works for both vLLM and spark.cu)."""
    txt = get_text(base_url, "/metrics", timeout=3.0)
    if not txt:
        return None
    out: dict[str, float] = {}
    patterns = {
        "drafts": r"^(?:vllm:spec_decode_num_drafts|chonk_mtp_drafts_total)(?:\{[^}]*\})?\s+([-0-9.eE+]+)$",
        "draft_tokens": r"^(?:vllm:spec_decode_num_draft_tokens|chonk_mtp_draft_tokens_total)(?:\{[^}]*\})?\s+([-0-9.eE+]+)$",
        "accepted": r"^(?:vllm:spec_decode_num_accepted_tokens|chonk_mtp_accepted_tokens_total)(?:\{[^}]*\})?\s+([-0-9.eE+]+)$",
    }
    for key, pat in patterns.items():
        m = re.search(pat, txt, re.M)
        if m:
            out[key] = float(m.group(1))
    return out if out else None


def mtp_delta_summary(before: dict[str, float] | None, after: dict[str, float] | None) -> dict[str, float] | None:
    if not before or not after:
        return None
    d_drafts = after.get("drafts", 0.0) - before.get("drafts", 0.0)
    d_dtok = after.get("draft_tokens", 0.0) - before.get("draft_tokens", 0.0)
    d_acc = after.get("accepted", 0.0) - before.get("accepted", 0.0)
    if d_drafts <= 0 or d_dtok <= 0:
        return None
    return {
        "drafts": d_drafts,
        "draft_tokens": d_dtok,
        "accepted": d_acc,
        "accept_rate": d_acc / d_dtok,
        "mean_accept_len": 1.0 + d_acc / d_drafts,
    }


def stream_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    min_p: float | None = None,
    effort: str = "low",
    cache_salt: str | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Send one streaming /v1/chat/completions request and capture exact TTFT & decode tok/s."""
    scheme, host, port, prefix = parse_url(base_url)
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if min_p is not None:
        body["min_p"] = min_p
    if effort and effort != "omit":
        body["reasoning_effort"] = effort
    if cache_salt is not None:
        body["cache_salt"] = cache_salt

    raw = json.dumps(body).encode("utf-8")
    conn = make_conn(scheme, host, port, timeout=timeout)
    t_start = time.perf_counter()
    t_first: float | None = None
    t_first_content: float | None = None
    t_last: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunk_tokens = 0
    usage: dict[str, Any] = {}
    finish_reason: str | None = None

    try:
        conn.request(
            "POST",
            f"{prefix}/v1/chat/completions",
            body=raw,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"HTTP {resp.status}: {err_body}")

        while True:
            line_b = resp.readline()
            if not line_b:
                break
            line = line_b.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            c_txt = delta.get("content") or ""
            r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if c_txt or r_txt:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                if c_txt and t_first_content is None:
                    t_first_content = now
                t_last = now
                chunk_tokens += 1
                if c_txt:
                    content_parts.append(c_txt)
                if r_txt:
                    reasoning_parts.append(r_txt)
    finally:
        conn.close()

    t_end = time.perf_counter()
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0)) or chunk_tokens
    ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
    ttfa = (t_first_content - t_start) if t_first_content is not None else None
    gen_dur = (t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else 0.0
    decode_tps = ((completion_tokens - 1) / gen_dur) if (completion_tokens > 1 and gen_dur > 0) else 0.0
    wall = t_end - t_start
    e2e_tps = completion_tokens / wall if wall > 0 else 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": ttft,
        "ttfa_s": ttfa,
        "wall_s": wall,
        "gen_dur_s": gen_dur,
        "decode_tps": decode_tps,
        "e2e_tps": e2e_tps,
        "finish_reason": finish_reason,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


# ---------------------------------------------------------------------------
# Suite 1: GSM8K-50 Quality & Speed Eval
# ---------------------------------------------------------------------------

def extract_numeric_answer(text: str) -> str | None:
    """Extract final numeric answer matching Tech2Wild's GSM8K parser + safe fallbacks."""
    if not text:
        return None
    # Primary: explicit "ANSWER: <number>"
    m = re.findall(r"ANSWER:\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.IGNORECASE)
    if m:
        return m[-1].replace(",", "")
    # Secondary: GSM8K "#### <number>" or LaTeX \boxed{<number>}
    m = re.findall(r"(?:####|\\boxed\{)\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if m:
        return m[-1].replace(",", "")
    # Fallback: last number in final 250 chars
    m = re.findall(r"-?[\d,]*\.?\d+", text[-250:])
    if m:
        return m[-1].replace(",", "")
    return None


def num_equal(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= 1e-6
    except ValueError:
        return a.strip() == b.strip()


def run_gsm8k(
    base_url: str,
    model: str,
    gsm8k_path: Path,
    limit: int,
    concurrency: int,
    effort: str,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    with open(gsm8k_path) as f:
        items = json.load(f)[:limit]

    print(f"\n=== [GSM8K-{len(items)}] url={base_url} model={model} effort={effort} C={concurrency} temp={temperature} ===")
    m_before = scrape_mtp_counters(base_url)
    t0 = time.perf_counter()

    def eval_one(item: dict[str, Any]) -> dict[str, Any]:
        q = item.get("question") or item.get("q") or ""
        gold = str(item.get("gold") if "gold" in item else item.get("a", "")).replace(",", "").strip()
        prompt = q + "\n\nGive the final answer on the last line exactly as: ANSWER: <number>"
        r = stream_chat_completion(
            base_url=base_url,
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            effort=effort,
            cache_salt=uuid.uuid4().hex,
        )
        got = extract_numeric_answer(r["content"])
        if got is None and r["reasoning"]:
            got = extract_numeric_answer(r["reasoning"])
        ok = num_equal(got, gold)
        return {
            "idx": item.get("idx"),
            "ok": ok,
            "got": got,
            "gold": gold,
            "completion_tokens": r["completion_tokens"],
            "decode_tps": r["decode_tps"],
            "wall_s": r["wall_s"],
            "finish_reason": r["finish_reason"],
            "tail": r["content"][-160:],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = list(ex.map(eval_one, items))

    wall = time.perf_counter() - t0
    m_after = scrape_mtp_counters(base_url)
    mtp = mtp_delta_summary(m_before, m_after)

    n_ok = sum(1 for r in results if r["ok"])
    acc = n_ok / len(results) if results else 0.0
    total_tok = sum(r["completion_tokens"] for r in results)
    agg_tps = total_tok / wall if wall > 0 else 0.0
    med_stream_tps = statistics.median(r["decode_tps"] for r in results if r["decode_tps"] > 0) if results else 0.0
    wrong = [(r["idx"], r["got"], r["gold"], r["finish_reason"]) for r in results if not r["ok"]]

    print(
        f"  GSM8K-{len(results)}: {n_ok}/{len(results)} ({100.0 * acc:.1f}%) | "
        f"wall={wall:.1f}s | total_tok={total_tok} | agg={agg_tps:.1f} tok/s | med_stream={med_stream_tps:.1f} tok/s"
    )
    if mtp:
        print(f"  MTP acceptance: rate={mtp['accept_rate']:.3f}, mean_len={mtp['mean_accept_len']:.2f}")
    if wrong:
        print(f"  Wrong items (idx, got, gold, finish): {wrong}")

    return {
        "n": len(results),
        "correct": n_ok,
        "accuracy": acc,
        "effort": effort,
        "concurrency": concurrency,
        "wall_s": round(wall, 2),
        "total_tokens": total_tok,
        "agg_tps": round(agg_tps, 2),
        "median_stream_tps": round(med_stream_tps, 2),
        "mtp": mtp,
        "wrong": wrong,
    }


# ---------------------------------------------------------------------------
# Suite 2: SparkDash + Tech2Wild Comparable Speed Benchmarks
# ---------------------------------------------------------------------------

def build_filler_prompt(base_url: str, model: str, target_tokens: int, nonce: str) -> tuple[str, int]:
    """Generate a ~target_tokens prompt; calibrates via /tokenize if server supports it."""
    rnd = random.Random(hash(nonce) & 0xFFFFFFFF)
    # Check if /tokenize exists
    has_tokenize = True
    try:
        post_json(base_url, "/tokenize", {"model": model, "messages": [{"role": "user", "content": "hi"}]}, timeout=5.0)
    except Exception:
        has_tokenize = False

    n_words = int(target_tokens / 1.28)
    for _ in range(5):
        words = [rnd.choice(FILLER_WORDS) for _ in range(n_words)]
        sents = [" ".join(words[i : i + 12]).capitalize() + "." for i in range(0, len(words), 12)]
        text = f"[doc {nonce}] " + " ".join(sents) + "\n\nIn one word, what is the main topic of this document?"
        if not has_tokenize:
            return text, target_tokens
        res = post_json(
            base_url, "/tokenize", {"model": model, "messages": [{"role": "user", "content": text}]}, timeout=60.0
        )
        cnt = int(res.get("count", target_tokens))
        if abs(cnt - target_tokens) / target_tokens < 0.02:
            return text, cnt
        n_words = max(64, int(n_words * target_tokens / max(1, cnt)))
    return text, target_tokens


def run_single_bench(
    label: str,
    base_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
    temperature: float,
    effort: str,
) -> dict[str, Any]:
    m_before = scrape_mtp_counters(base_url)
    rows = []
    for p in prompts:
        r = stream_chat_completion(
            base_url=base_url,
            model=model,
            prompt=p,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=1.0,
            min_p=0.005 if temperature > 0 else None,
            effort=effort,
            cache_salt=uuid.uuid4().hex,
        )
        rows.append(r)
    m_after = scrape_mtp_counters(base_url)
    mtp = mtp_delta_summary(m_before, m_after)

    med_tps = statistics.median(r["decode_tps"] for r in rows)
    med_ttft = statistics.median(r["ttft_s"] for r in rows)
    tot_tok = sum(r["completion_tokens"] for r in rows)
    mtp_str = f" | mtp_len={mtp['mean_accept_len']:.2f}" if mtp else ""
    print(
        f"  [{label:16s}] med_decode={med_tps:6.1f} tok/s | med_ttft={med_ttft*1000:5.0f} ms | "
        f"tokens={tot_tok:4d} ({len(rows)} runs, temp={temperature}){mtp_str}"
    )
    return {
        "label": label,
        "median_decode_tps": round(med_tps, 2),
        "median_ttft_ms": round(med_ttft * 1000.0, 1),
        "total_tokens": tot_tok,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "mtp": mtp,
    }


def run_concurrency_level(
    base_url: str,
    model: str,
    conc: int,
    max_tokens: int,
    temperature: float,
    effort: str,
    reps_per_worker: int = 2,
) -> dict[str, Any]:
    """Run C simultaneous closed-loop workers and report aggregate + per-stream median tok/s."""
    pool = SPARKDASH_PROSE_PROMPTS + SPARKDASH_CODE_PROMPTS
    m_before = scrape_mtp_counters(base_url)
    t_wall_start = time.perf_counter()

    def worker(wid: int) -> list[dict[str, Any]]:
        out = []
        for k in range(reps_per_worker):
            p = pool[(wid + k * conc) % len(pool)]
            r = stream_chat_completion(
                base_url=base_url,
                model=model,
                prompt=p,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=1.0,
                min_p=0.005 if temperature > 0 else None,
                effort=effort,
                cache_salt=uuid.uuid4().hex,
            )
            out.append(r)
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        worker_lists = list(ex.map(worker, range(conc)))

    wall = time.perf_counter() - t_wall_start
    m_after = scrape_mtp_counters(base_url)
    mtp = mtp_delta_summary(m_before, m_after)

    all_rows = [r for wl in worker_lists for r in wl]
    tot_tok = sum(r["completion_tokens"] for r in all_rows)
    agg_tps = tot_tok / wall if wall > 0 else 0.0
    med_stream = statistics.median(r["decode_tps"] for r in all_rows)
    med_ttft = statistics.median(r["ttft_s"] for r in all_rows)
    mtp_str = f" | mtp_len={mtp['mean_accept_len']:.2f}" if mtp else ""
    print(
        f"  [C{conc} sweep        ] agg={agg_tps:6.1f} tok/s | per_stream_med={med_stream:5.1f} tok/s | "
        f"ttft_med={med_ttft*1000:5.0f} ms | tot_tok={tot_tok:5d} in {wall:.1f}s{mtp_str}"
    )
    return {
        "concurrency": conc,
        "requests": len(all_rows),
        "agg_tps": round(agg_tps, 2),
        "per_stream_median_tps": round(med_stream, 2),
        "ttft_median_ms": round(med_ttft * 1000.0, 1),
        "total_tokens": tot_tok,
        "wall_s": round(wall, 2),
        "mtp": mtp,
    }


def run_prefill_bench(base_url: str, model: str, prefill_tokens: int, effort: str) -> dict[str, Any]:
    """Cold 8K Prefill (2 unique runs) + Warm 8K Prefix Cache hit test."""
    cold_runs = []
    last_prompt_prefix = ""
    for rep in range(2):
        nonce = f"cold-{prefill_tokens}-{rep}-{time.time_ns()}"
        text, est_cnt = build_filler_prompt(base_url, model, prefill_tokens, nonce)
        t0 = time.perf_counter()
        r = stream_chat_completion(
            base_url=base_url,
            model=model,
            prompt=text,
            max_tokens=1,
            temperature=0.0,
            effort=effort,
            cache_salt=uuid.uuid4().hex if rep == 0 else None,
        )
        dt = time.perf_counter() - t0
        pt = r["prompt_tokens"] or est_cnt
        tps = pt / dt if dt > 0 else 0.0
        cold_runs.append({"rep": rep + 1, "prompt_tokens": pt, "wall_s": round(dt, 3), "prefill_tps": round(tps, 1)})
        print(f"  [Cold {prefill_tokens//1024}K run {rep+1} ] prompt={pt:6d} tok | wall={dt:6.3f} s | {tps:7.1f} tok/s")
        # Save exact prefix from rep 2 (which had no cache_salt so it populated prefix cache!)
        if rep == 1:
            last_prompt_prefix = text.rsplit("\n\nIn one word,", 1)[0]

    # Warm prefix cache test: exact same 8K prefix, slightly different final question, no cache_salt
    warm_text = last_prompt_prefix + "\n\nGive two words summarizing this document."
    t0 = time.perf_counter()
    rw = stream_chat_completion(
        base_url=base_url,
        model=model,
        prompt=warm_text,
        max_tokens=1,
        temperature=0.0,
        effort=effort,
        cache_salt=None,
    )
    dt_warm = time.perf_counter() - t0
    pt_warm = rw["prompt_tokens"] or cold_runs[-1]["prompt_tokens"]
    tps_warm = pt_warm / dt_warm if dt_warm > 0 else 0.0
    print(f"  [Warm {prefill_tokens//1024}K cache ] prompt={pt_warm:6d} tok | wall={dt_warm*1000:6.1f} ms | eff={tps_warm:7.0f} tok/s")

    best_cold = max(x["prefill_tps"] for x in cold_runs)
    return {
        "target_tokens": prefill_tokens,
        "cold_runs": cold_runs,
        "best_cold_tps": best_cold,
        "warm_cache": {
            "prompt_tokens": pt_warm,
            "wall_ms": round(dt_warm * 1000.0, 1),
            "effective_tps": round(tps_warm, 1),
        },
    }


def run_sparkdash(
    base_url: str,
    model: str,
    effort: str,
    levels: list[int],
    prefill_tokens: int,
    reps_per_worker: int,
    conc_max_tokens: int,
    conc_temp: float,
) -> dict[str, Any]:
    print(f"\n=== [SparkDash Benchmark Suite] url={base_url} model={model} effort={effort} ===")
    prose_res = run_single_bench(
        "Prose 256t (t=1)", base_url, model, SPARKDASH_PROSE_PROMPTS[:2], max_tokens=256, temperature=1.0, effort=effort
    )
    code_res = run_single_bench(
        "Code 512t (t=0)", base_url, model, SPARKDASH_CODE_PROMPTS[:2], max_tokens=512, temperature=0.0, effort=effort
    )
    sweep_res = {}
    for c in levels:
        sweep_res[f"C{c}"] = run_concurrency_level(
            base_url=base_url,
            model=model,
            conc=c,
            max_tokens=conc_max_tokens,
            temperature=conc_temp,
            effort=effort,
            reps_per_worker=reps_per_worker,
        )
    prefill_res = run_prefill_bench(base_url, model, prefill_tokens=prefill_tokens, effort=effort)
    return {
        "prose_256t": prose_res,
        "code_512t": code_res,
        "concurrency": sweep_res,
        "prefill": prefill_res,
    }


# ---------------------------------------------------------------------------
# Suite 3: Exact Tech2Wild 10-Category Apples-to-Apples Suite
# ---------------------------------------------------------------------------

def run_tech2wild(
    base_url: str,
    model: str,
    levels: list[int],
    effort: str = "low",
    max_tokens: int = 600,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Run Tech2Wild's 10-category mix (temp=0, effort=low, max_tokens=600) at C=1 and requested levels."""
    # Ensure C1 is always included for per-category headline comparison
    run_levels = sorted(set([1] + [c for c in levels if c >= 1]))
    print(
        f"\n=== [Tech2Wild 10-Category Apples-to-Apples] url={base_url} model={model} "
        f"temp={temperature} effort={effort} max_tokens={max_tokens} levels={run_levels} ==="
    )

    out_levels: dict[str, Any] = {}
    for conc in run_levels:
        m_before = scrape_mtp_counters(base_url)
        t_wall0 = time.perf_counter()

        def worker(wid: int) -> list[dict[str, Any]]:
            n = len(TECH2WILD_PROMPTS)
            offset = (wid * n) // conc
            rows = []
            for i in range(n):
                pid, cat, prompt = TECH2WILD_PROMPTS[(offset + i) % n]
                r = stream_chat_completion(
                    base_url=base_url,
                    model=model,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=1.0,
                    effort=effort,
                    cache_salt=uuid.uuid4().hex,
                )
                r["id"] = pid
                r["category"] = cat
                rows.append(r)
            return rows

        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            worker_lists = list(ex.map(worker, range(conc)))

        wall = time.perf_counter() - t_wall0
        m_after = scrape_mtp_counters(base_url)
        mtp = mtp_delta_summary(m_before, m_after)

        all_rows = [r for wl in worker_lists for r in wl]
        tot_tok = sum(r["completion_tokens"] for r in all_rows)
        agg_tps = tot_tok / wall if wall > 0 else 0.0
        med_stream = statistics.median(r["decode_tps"] for r in all_rows)
        med_ttft = statistics.median(r["ttft_s"] for r in all_rows)

        by_cat: dict[str, float] = {}
        for _, cat, _ in TECH2WILD_PROMPTS:
            vals = [r["decode_tps"] for r in all_rows if r["category"] == cat]
            if vals:
                by_cat[cat] = round(statistics.median(vals), 2)

        mtp_str = f" | mtp_len={mtp['mean_accept_len']:.2f}" if mtp else ""
        print(
            f"  [Tech2Wild C{conc:<2d}] per_stream_med={med_stream:6.1f} tok/s | "
            f"agg={agg_tps:6.1f} tok/s | ttft_med={med_ttft*1000:5.0f} ms | "
            f"tot_tok={tot_tok:5d} in {wall:.1f}s{mtp_str}"
        )
        out_levels[f"C{conc}"] = {
            "concurrency": conc,
            "requests": len(all_rows),
            "per_stream_median_tps": round(med_stream, 2),
            "agg_tps": round(agg_tps, 2),
            "ttft_median_ms": round(med_ttft * 1000.0, 1),
            "total_tokens": tot_tok,
            "wall_s": round(wall, 2),
            "by_category_tps": by_cat,
            "mtp": mtp,
        }

    # Print exact per-category comparison table vs Tech2Wild E32
    c1_cats = (out_levels.get("C1") or {}).get("by_category_tps") or {}
    c4_cats = (out_levels.get("C4") or {}).get("by_category_tps") or {}
    print("\n  Per-Category Decode tok/s (Tech2Wild 10-Category Mix, temp=0, effort=low, max_tokens=600):")
    print(f"  {'Category':12s} | {'This C1':10s} | {'E32 C1':10s} | {'Delta C1':10s} | {'This C4':10s} | {'E32 C4':10s}")
    print("  " + "-" * 74)
    for _, cat, _ in TECH2WILD_PROMPTS:
        v1 = c1_cats.get(cat)
        e1 = TECH2WILD_E32_CAT_C1[cat]
        v4 = c4_cats.get(cat)
        e4 = TECH2WILD_E32_CAT_C4[cat]
        s1 = f"{v1:6.1f}" if v1 is not None else "     —"
        d1 = f"{(v1 - e1):+6.1f}" if v1 is not None else "     —"
        s4 = f"{v4:6.1f}" if v4 is not None else "     —"
        print(f"  {cat:12s} | {s1:10s} | {e1:6.1f}     | {d1:10s} | {s4:10s} | {e4:6.1f}")
    c1_med = (out_levels.get("C1") or {}).get("per_stream_median_tps")
    c4_agg = (out_levels.get("C4") or {}).get("agg_tps")
    c4_med = (out_levels.get("C4") or {}).get("per_stream_median_tps")
    print("  " + "-" * 74)
    c1_str = f"{c1_med:6.1f}" if c1_med is not None else "     —"
    c1_d = f"{(c1_med - 71.9):+6.1f}" if c1_med is not None else "     —"
    c4_str = f"{c4_med:6.1f}" if c4_med is not None else "     —"
    print(f"  {'MEDIAN':12s} | {c1_str:10s} | {'  71.9':10s} | {c1_d:10s} | {c4_str:10s} | {'  36.8':10s}")
    if c4_agg is not None:
        print(f"  {'C4 AGG':12s} | {'     —':10s} | {'     —':10s} | {'     —':10s} | {c4_agg:6.1f}     | {' 126.0':10s}  (delta {c4_agg - 126.0:+.1f} tok/s)")

    return {
        "temperature": temperature,
        "effort": effort,
        "max_tokens": max_tokens,
        "levels": out_levels,
    }


# ---------------------------------------------------------------------------
# Summary Comparison Table
# ---------------------------------------------------------------------------

def print_scoreboard(report: dict[str, Any]) -> None:
    print("\n" + "=" * 86)
    print("  1x DGX SPARK (GB10 sm_121a) SCOREBOARD — MISTRAL 5 NANO (95B-A7B)")
    print("=" * 86)
    sd = report.get("sparkdash") or {}
    t2w = (report.get("tech2wild") or {}).get("levels") or {}
    g = report.get("gsm8k") or {}
    conc = sd.get("concurrency") or {}

    our_prose = (sd.get("prose_256t") or {}).get("median_decode_tps")
    our_code = (sd.get("code_512t") or {}).get("median_decode_tps")
    our_c1 = (t2w.get("C1") or {}).get("per_stream_median_tps") or (conc.get("C1") or {}).get("per_stream_median_tps")
    our_c4_agg = (t2w.get("C4") or {}).get("agg_tps") or (conc.get("C4") or {}).get("agg_tps")
    our_c4_per = (t2w.get("C4") or {}).get("per_stream_median_tps") or (conc.get("C4") or {}).get("per_stream_median_tps")
    our_8k = (sd.get("prefill") or {}).get("best_cold_tps")
    our_warm_ms = ((sd.get("prefill") or {}).get("warm_cache") or {}).get("wall_ms")
    our_gsm = f"{g['correct']}/{g['n']} ({100*g['accuracy']:.1f}%)" if g else "—"

    def fmt(v: Any, unit: str = " tok/s") -> str:
        return f"{v:.1f}{unit}" if isinstance(v, (int, float)) else "—"

    print(f"  {'Metric':26s} | {'This Server':18s} | {'Tech2Wild E32':18s} | {'Mia vLLM WIP':14s}")
    print("-" * 86)
    print(f"  {'Prose 256t (C1, t=1)':26s} | {fmt(our_prose):18s} | {'62.9 tok/s':18s} | {'56.0 tok/s':14s}")
    print(f"  {'Code 512t (C1, t=0)':26s} | {fmt(our_code):18s} | {'76.1 tok/s':18s} | {'—':14s}")
    print(f"  {'C1 Sweep (per-stream)':26s} | {fmt(our_c1):18s} | {'71.5-71.9 tok/s':18s} | {'56.0 tok/s':14s}")
    print(f"  {'C4 Aggregate':26s} | {fmt(our_c4_agg):18s} | {'126.0 tok/s':18s} | {'124.1 tok/s':14s}")
    print(f"  {'C4 Per-Stream':26s} | {fmt(our_c4_per):18s} | {'36.8 tok/s':18s} | {'31.9 tok/s':14s}")
    print(f"  {'Cold 8K Prefill':26s} | {fmt(our_8k):18s} | {'3208.0 tok/s':18s} | {'—':14s}")
    print(f"  {'Warm 8K Prefix Cache':26s} | {fmt(our_warm_ms, ' ms'):18s} | {'—':18s} | {'—':14s}")
    print(f"  {'GSM8K-50':26s} | {our_gsm:18s} | {'48/50 (96.0%)':18s} | {'—':14s}")
    print("=" * 86)


def main() -> None:
    ap = argparse.ArgumentParser(description="NemoChonk 95B-A7B Eval & SparkDash Benchmark Suite")
    ap.add_argument("--url", default="http://127.0.0.1:8091", help="OpenAI-compatible base URL")
    ap.add_argument("--model", default="nemochonk", help="Model ID sent in API requests")
    ap.add_argument("--suite", choices=["gsm8k", "sparkdash", "tech2wild", "all"], default="all")
    ap.add_argument("--effort", default="low", choices=["low", "high", "max", "omit"],
                    help="reasoning_effort (low matches Tech2Wild; omit skips the field)")
    ap.add_argument("--gsm8k-file", type=Path, default=DEFAULT_GSM8K_PATH)
    ap.add_argument("--gsm8k-limit", type=int, default=50)
    ap.add_argument("--gsm8k-concurrency", type=int, default=8)
    ap.add_argument("--gsm8k-max-tokens", type=int, default=4096)
    ap.add_argument("--gsm8k-temp", type=float, default=0.0)
    ap.add_argument("--levels", default="1,2,3,4", help="Concurrency sweep levels (e.g. 1,2,3,4)")
    ap.add_argument("--reps-per-worker", type=int, default=2, help="Prompts per worker in concurrency sweep")
    ap.add_argument("--conc-max-tokens", type=int, default=256, help="max_tokens in concurrency sweep")
    ap.add_argument("--conc-temp", type=float, default=0.0, help="temperature in concurrency sweep")
    ap.add_argument("--prefill-tokens", type=int, default=8192)
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output report path")
    args = ap.parse_args()

    # Quick health check
    models_txt = get_text(args.url, "/v1/models", timeout=5.0)
    if models_txt is None:
        print(f"WARNING: GET {args.url}/v1/models failed (continuing anyway...)", file=sys.stderr)

    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": args.url,
        "model": args.model,
        "effort": args.effort,
    }

    if args.suite in ("sparkdash", "all"):
        levels = [int(x) for x in args.levels.split(",") if x.strip()]
        report["sparkdash"] = run_sparkdash(
            base_url=args.url,
            model=args.model,
            effort=args.effort,
            levels=levels,
            prefill_tokens=args.prefill_tokens,
            reps_per_worker=args.reps_per_worker,
            conc_max_tokens=args.conc_max_tokens,
            conc_temp=args.conc_temp,
        )

    if args.suite in ("tech2wild", "all"):
        levels = [int(x) for x in args.levels.split(",") if x.strip()]
        report["tech2wild"] = run_tech2wild(
            base_url=args.url,
            model=args.model,
            levels=levels,
            effort=args.effort,
            max_tokens=600,
            temperature=0.0,
        )

    if args.suite in ("gsm8k", "all"):
        report["gsm8k"] = run_gsm8k(
            base_url=args.url,
            model=args.model,
            gsm8k_path=args.gsm8k_file,
            limit=args.gsm8k_limit,
            concurrency=args.gsm8k_concurrency,
            effort=args.effort,
            max_tokens=args.gsm8k_max_tokens,
            temperature=args.gsm8k_temp,
        )

    print_scoreboard(report)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved full JSON report to {args.out}")


if __name__ == "__main__":
    main()
