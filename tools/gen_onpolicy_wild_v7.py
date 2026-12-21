#!/usr/bin/env python3
"""Real-World Wild HuggingFace On-Policy Rollout Generator for spark.cu v7 EAGLE-3 + HASS.

Replaces synthetic templates with 100% unique real human prompts streamed from:
  - HuggingFaceH4/ultrachat_200k           (English chat/prose/narrative/summary)
  - ise-uiuc/Magicoder-Evol-Instruct-110K  (Real coding, HTML, JSON, systems)
  - b-mc2/sql-create-context               (Real SQL schema + query)
  - meta-math/MetaMathQA                   (Real math & step-by-step reasoning)
  - OpenAssistant/oasst2                   (Real multilingual: fr, pt, es, de, ja, zh)

Outputs drop-in `tokens_v7.bin` (`CHTK0001`) + `tokens_v7.manifest.jsonl` for
`spark-cu --dump-teacher-3tap` and `train_eagle3_v7.py`.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from gen_onpolicy_v7 import (
    RolloutTask,
    TekkenV15Tokenizer,
    build_tokens_and_manifest,
    run_live_rollouts,
)

BANNED_EVAL_SUBSTRINGS = (
    "merge_intervals",
    "Ana is twice as old as Ben",
    "Spark Bench",
    "talking fox",
    "Marta Ruiz",
    "suspension bridges",
    "oceanic currents",
)


def _clean_prompt(text: str, max_chars: int = 1200) -> str | None:
    if not isinstance(text, str):
        return None
    s = text.strip()
    if len(s) < 25 or len(s) > max_chars:
        return None
    for bad in BANNED_EVAL_SUBSTRINGS:
        if bad in s:
            return None
    return s


def build_wild_rollout_tasks(
    num_seqs: int = 2400,
    val_ratio: float = 0.05,
    seed: int = 20261221,
) -> list[RolloutTask]:
    from datasets import load_dataset

    rng = random.Random(seed)
    seen: set[str] = set()

    # Exact target domain quotas summing to num_seqs
    n_en = int(round(num_seqs * 0.25))      # 600 English chat/prose/narrative
    n_code = int(round(num_seqs * 0.23))    # 552 Magicoder
    n_sql = int(round(num_seqs * 0.06))     # 144 SQL
    n_math = int(round(num_seqs * 0.21))    # 504 MetaMathQA
    n_multi = num_seqs - (n_en + n_code + n_sql + n_math)  # 600 Multilingual (oasst2)

    raw_items: list[tuple[str, str, str, str, str]] = []
    # tuple: (domain, eval_group, fine_group, language, prompt)

    def add_item(domain: str, eval_group: str, fine_group: str, lang: str, p: str | None) -> bool:
        if p is None:
            return False
        key = p[:200].lower()
        if key in seen:
            return False
        seen.add(key)
        raw_items.append((domain, eval_group, fine_group, lang, p))
        return True

    # 1. English Chat / Prose / Narrative / Summary (HuggingFaceH4/ultrachat_200k)
    print(f"[Wild] Streaming {n_en} English prompts from HuggingFaceH4/ultrachat_200k...", flush=True)
    got = 0
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    for idx, row in enumerate(ds):
        if idx % 3 != 0:
            continue
        p = _clean_prompt(row.get("prompt", ""))
        if add_item("prose", "English", "prose", "en", p):
            got += 1
            if got >= n_en:
                break
    print(f"  -> collected {got}/{n_en} English", flush=True)

    # 2. Coding / Algorithms / Systems (ise-uiuc/Magicoder-Evol-Instruct-110K)
    print(f"[Wild] Streaming {n_code} Coding prompts from ise-uiuc/Magicoder-Evol-Instruct-110K...", flush=True)
    got = 0
    ds = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train", streaming=True)
    for idx, row in enumerate(ds):
        if idx % 2 != 0:
            continue
        p = _clean_prompt(row.get("instruction", ""), max_chars=1400)
        if add_item("coding", "Code", "code", "en", p):
            got += 1
            if got >= n_code:
                break
    print(f"  -> collected {got}/{n_code} Coding", flush=True)

    # 3. SQL Schema + Query (b-mc2/sql-create-context)
    print(f"[Wild] Streaming {n_sql} SQL prompts from b-mc2/sql-create-context...", flush=True)
    got = 0
    ds = load_dataset("b-mc2/sql-create-context", split="train", streaming=True)
    for idx, row in enumerate(ds):
        if idx % 5 != 0:
            continue
        q = str(row.get("question", "")).strip()
        ctx = str(row.get("context", "")).strip()
        if not q or not ctx:
            continue
        p = _clean_prompt(
            f"Given the SQL table schema:\n```sql\n{ctx}\n```\n"
            f"Write an optimized SQL query to answer: {q}\n"
            f"Briefly explain the query logic and edge cases."
        )
        if add_item("sql", "Code", "code", "en", p):
            got += 1
            if got >= n_sql:
                break
    print(f"  -> collected {got}/{n_sql} SQL", flush=True)

    # 4. Math & Step-by-Step Reasoning (meta-math/MetaMathQA)
    print(f"[Wild] Streaming {n_math} Math prompts from meta-math/MetaMathQA...", flush=True)
    got = 0
    ds = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
    for idx, row in enumerate(ds):
        if idx % 7 != 0:
            continue
        p = _clean_prompt(row.get("query", ""))
        if add_item("math", "JSON/Math", "math", "en", p):
            got += 1
            if got >= n_math:
                break
    print(f"  -> collected {got}/{n_math} Math", flush=True)

    # 5. Multilingual Real Human Prompts (OpenAssistant/oasst2: fr, pt, es, de, ja, zh)
    lang_targets = {
        "fr": int(round(n_multi * 0.35)),  # Heavy French (fixes @ElBesto37 French é è ç!)
        "pt-BR": int(round(n_multi * 0.15)),
        "es": int(round(n_multi * 0.20)),
        "de": int(round(n_multi * 0.15)),
        "ja": int(round(n_multi * 0.08)),
        "zh": max(1, n_multi - (
            int(round(n_multi * 0.35))
            + int(round(n_multi * 0.15))
            + int(round(n_multi * 0.20))
            + int(round(n_multi * 0.15))
            + int(round(n_multi * 0.08))
        )),
    }
    lang_counts = {k: 0 for k in lang_targets}
    print(f"[Wild] Streaming {n_multi} Multilingual prompts from OpenAssistant/oasst2...", flush=True)
    got = 0
    ds = load_dataset("OpenAssistant/oasst2", split="train", streaming=True)
    for row in ds:
        if row.get("role") != "prompter":
            continue
        lang = str(row.get("lang", ""))
        if lang not in lang_targets:
            continue
        if lang_counts[lang] >= lang_targets[lang]:
            continue
        p = _clean_prompt(row.get("text", ""))
        fine = "french" if lang == "fr" else "multilingual"
        dom = "french" if lang == "fr" else f"multi_{lang}"
        short_lang = "pt" if lang.startswith("pt") else lang
        if add_item(dom, "French/Multilingual", fine, short_lang, p):
            lang_counts[lang] += 1
            got += 1
            if got >= n_multi:
                break
    print(f"  -> collected {got}/{n_multi} Multilingual: {lang_counts}", flush=True)

    # If oasst2 ran slightly short on rare langs, backfill with ultrachat
    if len(raw_items) < num_seqs:
        need = num_seqs - len(raw_items)
        print(f"[Wild] Backfilling {need} prompts from ultrachat_200k...", flush=True)
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for idx, row in enumerate(ds):
            if idx < 3000:
                continue
            p = _clean_prompt(row.get("prompt", ""))
            if add_item("prose", "English", "prose", "en", p):
                if len(raw_items) >= num_seqs:
                    break

    rng.shuffle(raw_items)
    raw_items = raw_items[:num_seqs]

    # Stratified train/val split by eval_group (ZERO prompt overlap!)
    by_group: dict[str, list[int]] = {}
    for i, item in enumerate(raw_items):
        by_group.setdefault(item[1], []).append(i)

    val_set: set[int] = set()
    for g, idxs in by_group.items():
        n_val_g = max(1, int(round(len(idxs) * val_ratio)))
        for idx in idxs[:n_val_g]:
            val_set.add(idx)

    tasks: list[RolloutTask] = []
    for tid, (domain, eval_group, fine_group, lang, prompt) in enumerate(raw_items):
        split = "val" if tid in val_set else "train"
        # 70% reasoning_effort="low", 30% "none"; 65% temp=0.0, 35% temp=0.7
        effort = "low" if (tid % 10) < 7 else "none"
        temp = 0.0 if (tid % 20) < 13 else 0.7
        tasks.append(
            RolloutTask(
                task_id=tid,
                domain=domain,
                eval_group=eval_group,
                fine_group=fine_group,
                language=lang,
                split=split,
                reasoning_effort=effort,
                temperature=temp,
                prompt=prompt,
            )
        )

    print(
        f"[Wild] Built {len(tasks)} unique real-world tasks "
        f"(train={sum(t.split=='train' for t in tasks)}, val={sum(t.split=='val' for t in tasks)})",
        flush=True,
    )
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-World Wild On-Policy Generator for spark.cu v7 EAGLE-3 + HASS")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8091/v1")
    ap.add_argument("--model", type=str, default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--api-key", type=str, default=os.environ.get("SPARK_API_KEY", ""))
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=560)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=32)
    ap.add_argument("--tekken-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/e3_wild_data"))
    ap.add_argument("--num-seqs", type=int, default=2400)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()

    tok = TekkenV15Tokenizer(args.tekken_json)
    print(f"Loaded Tekken v15 tokenizer ({tok.vocab_size:,} vocab, backend={tok.backend})", flush=True)

    tasks = build_wild_rollout_tasks(num_seqs=args.num_seqs, val_ratio=args.val_ratio, seed=args.seed)
    cache_jsonl = args.out_dir / "rollouts_v7.jsonl"
    completed = run_live_rollouts(
        tasks=tasks,
        cache_jsonl=cache_jsonl,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        timeout=args.timeout,
        retries=args.retries,
        resume=args.resume,
        log_every=args.log_every,
    )
    records = [completed[t.task_id] for t in tasks if t.task_id in completed]
    build_tokens_and_manifest(
        records=records,
        tok=tok,
        num_seqs=args.num_seqs,
        seq_len=args.seq_len,
        out_dir=args.out_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
