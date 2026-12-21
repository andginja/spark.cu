#!/usr/bin/env python3
"""Fast On-Policy Multi-Domain Rollout Generator for spark.cu v7 EAGLE-3 + HASS.

Generates diverse on-policy token rollouts directly against a live `spark.cu`
OpenAI-compatible server at high concurrency (default C=16, ~215 tok/s on 1x
NVIDIA DGX Spark GB10 for $0), tokenizes the exact Mistral Tekken v15 chat
transcript (including `[MODEL_SETTINGS]` and `[THINK]...[/THINK]` tags) using
`TekkenV15Tokenizer` from `tools/extract_eagle3_data.py`, and writes:

  1. `tokens_v7.bin`            — Exact `CHTK0001` binary compatible with
                                  `spark-cu --dump-teacher-3tap`.
  2. `tokens_v7.manifest.jsonl` — Per-sequence JSONL manifest with fine domain,
                                  eval group (`English`, `Code`, `JSON/Math`,
                                  `French/Multilingual`), language, split,
                                  reasoning effort, temperature, and stats.
  3. `tokens_v7.meta.json`      — Summary split metadata for `train_eagle3_v7.py`.
  4. `rollouts_v7.jsonl`        — Resumable raw rollout cache (crash-safe).

Distribution (default 1,200 sequences x 512 tokens = 614,400 tokens):
  - 75% English 10-Category Tech2Wild mix (7.5% = 90 seqs each):
      coding, math, json, format, html, sql, reasoning, prose, summary, narrative
      (100% fresh combinatorial prompts — zero overlap with benchmarks/eval_suite.py!)
  - 25% Multilingual on-policy rollouts (300 seqs):
      French (10%), Portuguese (5%), Spanish (2.5%), German (2.5%), Japanese (5%)
  - Stratified 50% `reasoning_effort=low` (`[THINK]...[/THINK]`) / 50% direct
  - Stratified 60% `temperature=0.0` (greedy) / 40% `temperature=0.7` (diverse)

Usage:
  # 1. Live on-policy generation against spark.cu server at C=16:
  python3 spark.cu/tools/gen_onpolicy_v7.py \\
    --base-url http://127.0.0.1:8080/v1 \\
    --model nemochonk \\
    --tekken-json /path/to/tekken.json \\
    --out-dir eagle3_v7_data \\
    --num-seqs 1200 --seq-len 512 --concurrency 16 --resume

  # 2. Rebuild tokens_v7.bin from an existing rollouts_v7.jsonl cache:
  python3 spark.cu/tools/gen_onpolicy_v7.py \\
    --offline-from-jsonl eagle3_v7_data/rollouts_v7.jsonl \\
    --tekken-json /path/to/tekken.json \\
    --out-dir eagle3_v7_data --num-seqs 1200 --seq-len 512

  # 3. Verify prompt diversity, Tekken v15 encoding, and CHTK0001 roundtrip:
  python3 spark.cu/tools/gen_onpolicy_v7.py --self-test [--tekken-json /path/to/tekken.json]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Ensure sibling tools are importable
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from extract_eagle3_data import (  # noqa: E402
    TOK_BOS,
    TOK_EINST,
    TOK_EOS,
    TOK_INST,
    TekkenV15Tokenizer,
    read_tokens_bin,
    write_tokens_bin,
)

# Tekken v15 special token IDs (verified in src/tekken.hpp:29-42)
TOK_THINK_DEFAULT = 34
TOK_ETHINK_DEFAULT = 35
TOK_MODEL_SETTINGS_DEFAULT = 36
TOK_EMODEL_SETTINGS_DEFAULT = 37


# ---------------------------------------------------------------------------
# Domain Specification (75% EN 10-Category Tech2Wild + 25% Multilingual)
# ---------------------------------------------------------------------------

# (domain_name, target_weight, eval_group, fine_group, language)
DOMAIN_SPECS: tuple[tuple[str, float, str, str, str], ...] = (
    # 75% English 10-Category Tech2Wild (7.5% each)
    ("coding",     0.075, "Code",                "code",         "en"),
    ("math",       0.075, "JSON/Math",           "math",         "en"),
    ("json",       0.075, "JSON/Math",           "json",         "en"),
    ("format",     0.075, "JSON/Math",           "json",         "en"),
    ("html",       0.075, "Code",                "code",         "en"),
    ("sql",        0.075, "Code",                "code",         "en"),
    ("reasoning",  0.075, "English",             "prose",        "en"),
    ("prose",      0.075, "English",             "prose",        "en"),
    ("summary",    0.075, "English",             "prose",        "en"),
    ("narrative",  0.075, "English",             "prose",        "en"),
    # 25% Multilingual (10% FR, 5% PT, 2.5% ES, 2.5% DE, 5% JA)
    ("french",     0.100, "French/Multilingual", "french",       "fr"),
    ("portuguese", 0.050, "French/Multilingual", "multilingual", "pt"),
    ("spanish",    0.025, "French/Multilingual", "multilingual", "es"),
    ("german",     0.025, "French/Multilingual", "multilingual", "de"),
    ("japanese",   0.050, "French/Multilingual", "multilingual", "ja"),
)

DOMAIN_TO_META: dict[str, dict[str, str]] = {
    name: {"eval_group": eg, "fine_group": fg, "language": lang}
    for name, _, eg, fg, lang in DOMAIN_SPECS
}

EVAL_GROUPS: tuple[str, ...] = ("English", "Code", "JSON/Math", "French/Multilingual")
FINE_GROUPS: tuple[str, ...] = ("code", "math", "json", "prose", "french", "multilingual")


def allocate_domain_counts(num_seqs: int) -> dict[str, int]:
    """Exact Hamilton (largest-remainder) apportionment summing to `num_seqs`."""
    raw = [(name, weight * num_seqs) for name, weight, _, _, _ in DOMAIN_SPECS]
    floors = {name: int(math.floor(val)) for name, val in raw}
    rem = num_seqs - sum(floors.values())
    order = sorted(raw, key=lambda kv: (kv[1] - math.floor(kv[1])), reverse=True)
    for name, _ in order[:rem]:
        floors[name] += 1
    return floors


# ---------------------------------------------------------------------------
# Combinatorial Prompt Generators (Zero Benchmark Contamination!)
# ---------------------------------------------------------------------------

def _prompt_coding(idx: int, rng: random.Random) -> str:
    langs = ["Python 3.12", "TypeScript", "Rust", "C++20", "Go"]
    problems = [
        ("sliding-window rate limiter using a token bucket with burst capacity and monotonic timestamps",
         "allow(client_id, now_ms) -> bool"),
        ("persistent immutable trie for prefix autocomplete returning the top-k weighted suggestions",
         "insert(term, weight) and suggest(prefix, k)"),
        ("streaming median tracker over a rolling window of the last W measurements using two heaps",
         "push(value) and median() -> float"),
        ("cron expression parser and next-run calculator supporting ranges, steps, and weekday names",
         "next_occurrence(expr, after_utc)"),
        ("topological task scheduler with dependency cycle reporting and maximum parallelism cap",
         "schedule(tasks, max_workers)"),
        ("incremental Merkle tree builder with inclusion proof generation and verification",
         "append(leaf), root(), prove(index), verify(proof)"),
        ("zero-copy CSV line parser handling escaped quotes, embedded newlines, and typed column decoding",
         "parse_records(stream)"),
        ("consistent hashing ring with virtual nodes, weighted backends, and minimal key movement",
         "add_node(name, weight), remove_node(name), route(key)"),
        ("bounded priority work queue with deadline expiration and starvation prevention via aging",
         "enqueue(job, priority, deadline_ms), pop_ready(now_ms)"),
        ("binary diff / delta encoder for sorted integer posting lists using varint + gap encoding",
         "encode_postings(ids) and decode_postings(buf)"),
        ("finite-state lexer for an INI/TOML-like config format with line/column diagnostics",
         "tokenize(source) -> list[Token]"),
        ("event-bus dispatcher with wildcard topic subscriptions, async fan-out, and dead-letter hooks",
         "subscribe(pattern, handler), publish(topic, payload)"),
        ("interval calendar availability finder returning free meeting slots across multiple timezones",
         "find_free_slots(calendars, duration_min, window)"),
        ("circuit breaker state machine (Closed/Open/HalfOpen) with rolling error-rate window",
         "call(fn) and snapshot_metrics()"),
        ("compact bitset matrix for sparse graph reachability queries with bitwise BFS",
         "add_edge(u, v) and reachable(src, dst)"),
        ("adaptive exponential backoff scheduler with decorrelated jitter and retry budget tracking",
         "next_delay_ms(attempt, rng_seed)"),
        ("in-memory columnar table supporting vectorized predicate pushdown and group-by aggregations",
         "filter(pred).aggregate(group_col, agg_col)"),
        ("hierarchical configuration merger supporting layered overrides, env interpolation, and schema checks",
         "merge_configs(layers, env)"),
    ]
    extras = [
        "Include complete type annotations, docstrings, edge-case validation, and 4 concise unit tests.",
        "Keep it self-contained using only the standard library, and explain time/space complexity briefly afterward.",
        "Design clean modular helpers, handle malformed inputs gracefully, and include a runnable usage example.",
        "Focus on idiomatic error handling, clear invariants, and deterministic test cases.",
    ]
    lang = langs[(idx + rng.randint(0, len(langs) - 1)) % len(langs)]
    desc, sig = problems[idx % len(problems)]
    extra = extras[(idx // len(problems)) % len(extras)]
    variant_k = rng.choice([8, 16, 32, 64, 128, 256])
    return (
        f"Implement a {lang} module for a {desc} (default capacity/window={variant_k}). "
        f"Expose a clean API centered around `{sig}`. {extra}"
    )


def _prompt_math(idx: int, rng: random.Random) -> str:
    kind = idx % 8
    names = ["Helena", "Tariq", "Kenji", "Sofia", "Mateo", "Priya", "Lukas", "Amara", "Dario", "Noor"]
    n1 = names[idx % len(names)]
    n2 = names[(idx + 3) % len(names)]

    if kind == 0:
        a = rng.randint(12, 48)
        b = rng.randint(7, 29)
        c = rng.randint(15, 65)
        pct = rng.choice([8, 12, 15, 18, 22, 25])
        tax = rng.choice([5, 7, 8, 10])
        return (
            f"{n1} orders {a} acoustic panels at ${b} each and {c} mounting brackets at $6 each for a studio remodel. "
            f"The supplier applies a {pct}% bulk discount to the panels only, then adds {tax}% sales tax to the "
            f"entire discounted subtotal, plus a flat $45 freight fee. Calculate the itemized breakdown and final total."
        )
    if kind == 1:
        v1 = rng.randint(42, 88)
        v2 = rng.randint(54, 106)
        dist = rng.randint(240, 680)
        head = rng.choice([0.5, 0.75, 1.0, 1.25, 1.5])
        return (
            f"Two freight ferries depart from ports {dist} km apart heading directly toward each other. "
            f"Ferry A leaves first at {v1} km/h. {head} hours later, Ferry B departs from the opposite port at {v2} km/h. "
            f"Show all algebraic steps to determine when they meet and how far from Ferry A's port the meeting occurs."
        )
    if kind == 2:
        p = rng.randint(3, 9)
        q = rng.randint(2, 8)
        r = rng.randint(4, 11)
        x = rng.randint(2, 14)
        y = rng.randint(3, 15)
        rhs1 = p * x + q * y
        rhs2 = r * x - y
        return (
            f"Solve the linear system step by step:\n"
            f"  {p}x + {q}y = {rhs1}\n"
            f"  {r}x - y = {rhs2}\n"
            f"Then verify the solution by substitution and evaluate the quadratic expression 2x^2 - 3xy + y^2."
        )
    if kind == 3:
        red = rng.randint(4, 9)
        blue = rng.randint(5, 10)
        green = rng.randint(3, 7)
        return (
            f"A crate contains {red} amber glass marbles, {blue} cobalt marbles, and {green} emerald marbles. "
            f"Three marbles are drawn at random without replacement. Compute exact fractions and decimal probabilities "
            f"for: (a) all three having the same color, (b) all three having different colors, and (c) at least two cobalt marbles."
        )
    if kind == 4:
        p0 = rng.randint(1200, 8500)
        rate = rng.choice([4.5, 5.2, 6.0, 6.8, 7.5])
        years = rng.randint(4, 12)
        contrib = rng.choice([150, 200, 250, 300, 400])
        return (
            f"{n1} invests ${p0} into a bond fund yielding {rate}% annual interest compounded quarterly, "
            f"and compares it against an account paying {rate - 0.4:.1f}% compounded monthly with an extra ${contrib} "
            f"deposited at the end of each year for {years} years. Write out the formulas, intermediate values, "
            f"and find which option yields more and by how much."
        )
    if kind == 5:
        r_cyl = rng.randint(4, 14)
        h_cyl = rng.randint(10, 30)
        r_cone = rng.randint(3, r_cyl)
        h_cone = rng.randint(6, 18)
        return (
            f"A cylindrical rainwater tank has radius {r_cyl} m and height {h_cyl} m, topped by a conical roof "
            f"of radius {r_cone} m and height {h_cone} m. Compute the exact total volume in terms of pi, "
            f"the external surface area (excluding the flat base), and a 3-decimal numerical approximation."
        )
    if kind == 6:
        t_a = rng.randint(4, 12)
        t_b = rng.randint(6, 15)
        t_c = rng.randint(8, 20)
        solo_h = rng.choice([1, 2, 3])
        return (
            f"Pump A fills an irrigation basin in {t_a} hours, Pump B fills it in {t_b} hours, and drain valve C "
            f"empties a full basin in {t_c} hours. Pump A runs alone for {solo_h} hour(s), after which Pump B and "
            f"valve C are both opened simultaneously. Determine the exact total time to fill the basin completely."
        )
    n_seq = rng.randint(12, 30)
    a1 = rng.randint(3, 19)
    d = rng.randint(4, 11)
    r_num = rng.choice([2, 3])
    return (
        f"Consider an arithmetic progression with first term a_1 = {a1} and common difference d = {d}, "
        f"and a geometric progression with first term g_1 = 2 and common ratio r = {r_num}. "
        f"Compute S_{n_seq} for the arithmetic series, find the smallest index k where g_k exceeds a_k, "
        f"and show all verification arithmetic clearly."
    )


def _prompt_json(idx: int, rng: random.Random) -> str:
    schemas = [
        ("logistics shipment manifest",
         "shipment_id, origin_hub, destination_hub, carrier, parcels (array of sku, weight_kg, fragile, dimensions_cm), customs_declaration, estimated_arrival_utc"),
        ("cloud Kubernetes cluster audit",
         "cluster_name, region, k8s_version, node_pools (array of pool_id, instance_type, count, gpu_model), compliance_checks, remediation_actions"),
        ("clinical trial intake record",
         "study_code, site_id, cohort, enrollment_window, eligibility_criteria (min_age, max_age, biomarkers), milestones, safety_contacts"),
        ("e-commerce order fulfillment webhook payload",
         "event_id, event_type, occurred_at, order (order_no, currency, items array, tax_breakdown, discount_codes), shipping_address, payment_settlement"),
        ("IoT agricultural sensor telemetry batch",
         "gateway_id, farm_zone, firmware_rev, readings (array of sensor_id, timestamp, soil_moisture_pct, temp_c, battery_mv), anomalies, alert_routing"),
        ("software release bill-of-materials (SBOM)",
         "artifact, version, commit_sha, build_env, dependencies (array of name, version, license, sha256), security_scan_summary, provenance"),
        ("energy microgrid dispatch schedule",
         "grid_id, date_iso, timezone, intervals (array of hour, solar_kw, battery_kw, grid_import_kw, tariff_usd_kwh), reserve_margin_pct, peak_cap_kw"),
        ("OpenAPI 3.1 tool-call schema bundle",
         "toolkit_name, version, tools (array of name, description, parameters with properties/required, rate_limit_rpm, idempotent)"),
    ]
    sc_name, fields = schemas[idx % len(schemas)]
    region = rng.choice(["eu-west-3", "us-central-1", "ap-southeast-1", "ca-central-1", "sa-east-1"])
    n_items = rng.randint(3, 6)
    seed_id = 10000 + idx * 17 + rng.randint(1, 9)
    return (
        f"Generate a realistic, strictly valid JSON document representing a {sc_name} "
        f"(identifier suffix `{seed_id}`, region `{region}`, with {n_items} detailed array entries). "
        f"Include these top-level keys: {fields}. Output only valid JSON with 2-space indentation and no commentary."
    )


def _prompt_format(idx: int, rng: random.Random) -> str:
    formats = [
        ("YAML deployment specification", "a multi-region microservice with health probes, HPA scaling, secrets references, and canary rollout stages"),
        ("TOML workspace configuration", "a polyglot monorepo containing 4 packages, lint profiles, feature flags, and CI matrix targets"),
        ("Markdown comparison table + executive checklist", "5 open-source time-series databases evaluated across ingestion rate, compression, query language, clustering, and license"),
        ("RFC-style numbered technical specification", "a lightweight binary framing protocol with header layout, checksum rules, backpressure frames, and error codes"),
        ("Structured CSV dataset (12 rows) + schema legend", "quarterly renewable energy generation by region, source, capacity factor, curtailment MWh, and wholesale price"),
        ("GitHub Actions CI/CD workflow YAML", "matrix builds, caching, SBOM generation, signed container publishing, and staged environment approvals"),
        ("Markdown Architecture Decision Record (ADR)", "migrating an event pipeline from polling workers to partitioned append-only logs with idempotent consumers"),
        ("Structured incident postmortem template (filled)", "a 28-minute DNS TTL misconfiguration during an active-active regional failover, including timeline, root cause, and 5 action items"),
    ]
    fmt, topic = formats[idx % len(formats)]
    proj = rng.choice(["Helios", "Valkyrie", "Kestrel", "Boreal", "Meridian", "Cobalt", "Aether", "Solstice"])
    ver = f"{rng.randint(1, 4)}.{rng.randint(0, 9)}.{rng.randint(0, 15)}"
    return (
        f"Produce a clean, production-ready {fmt} for Project {proj} v{ver} covering {topic}. "
        f"Follow strict syntactic formatting conventions and include concrete, realistic values throughout."
    )


def _prompt_html(idx: int, rng: random.Random) -> str:
    apps = [
        ("interactive climate station telemetry dashboard", "metric cards, station selector, SVG sparkline, and alert log table"),
        ("developer API changelog & deprecation portal", "version filter pills, semantic diff badges, migration snippet block, and RSS signup form"),
        ("municipal library event calendar & room booking page", "accessible grid calendar, filter sidebar, room capacity table, and reservation modal markup"),
        ("artisan coffee roastery harvest traceability page", "origin map summary, tasting notes radar bars, roast batch table, and subscription tier cards"),
        ("SaaS billing & usage invoice overview", "plan usage meters, downloadable invoice table, payment method panel, and seat allocation summary"),
        ("scientific conference schedule & abstract browser", "track tabs, keynote spotlight, speaker cards, and poster session filterable list"),
        ("open-source hardware kit assembly guide", "bill-of-materials table, numbered step cards with safety callouts, troubleshooting accordion, and pinout diagram table"),
        ("real-time transit departure board interface", "route status badges, live countdown rows, service advisory banner, and accessibility legend"),
    ]
    app, parts = apps[idx % len(apps)]
    theme = rng.choice(["warm editorial light theme", "high-contrast slate dark theme", "minimalist Swiss typographic theme", "soft botanical green palette"])
    brand = rng.choice(["NordicPulse", "CinderLab", "Verbena", "Trackline", "StrataGrid", "KinoDocs", "AtelierIO", "Wayfinder"])
    return (
        f"Create a complete, self-contained HTML5 page with embedded modern CSS (flexbox/grid, responsive layout, {theme}) "
        f"for `{brand}`, an {app}. Include semantic landmarks, ARIA attributes, and {parts}. Output only the HTML document."
    )


def _prompt_sql(idx: int, rng: random.Random) -> str:
    schemas = [
        (
            "CREATE TABLE warehouses (id INT PRIMARY KEY, region TEXT, capacity_units INT);\n"
            "CREATE TABLE inventory_events (id BIGINT PRIMARY KEY, warehouse_id INT, sku TEXT, delta_qty INT, event_ts TIMESTAMP);\n"
            "CREATE TABLE shipments (id BIGINT PRIMARY KEY, warehouse_id INT, sku TEXT, qty INT, shipped_ts TIMESTAMP, cost_usd NUMERIC);",
            "Compute per-warehouse 7-day rolling net inventory change, identify the top 3 SKUs by shipping cost in each region, "
            "and flag warehouses where cumulative stock dropped below 15% of capacity."
        ),
        (
            "CREATE TABLE accounts (id INT PRIMARY KEY, plan TEXT, created_at DATE, country TEXT);\n"
            "CREATE TABLE invoices (id INT PRIMARY KEY, account_id INT, billing_month DATE, amount_usd NUMERIC, status TEXT);\n"
            "CREATE TABLE usage_daily (account_id INT, day DATE, api_calls BIGINT, gpu_seconds NUMERIC);",
            "Write PostgreSQL queries using CTEs and window functions to calculate monthly Net Revenue Retention (NRR) by signup cohort, "
            "detect accounts whose 14-day moving average GPU usage spiked >2.5x, and rank top countries by paid ARR."
        ),
        (
            "CREATE TABLE flights (flight_id INT PRIMARY KEY, carrier TEXT, origin TEXT, dest TEXT, sched_dep TIMESTAMP, actual_dep TIMESTAMP, cancelled BOOLEAN);\n"
            "CREATE TABLE aircraft (tail_no TEXT PRIMARY KEY, model TEXT, seat_count INT);\n"
            "CREATE TABLE legs (flight_id INT, tail_no TEXT, load_factor NUMERIC);",
            "Compute on-time departure rates (<=15 min delay) per carrier and aircraft model, find the worst 5 origin-destination pairs "
            "by p95 departure delay, and identify tail numbers with >=3 consecutive delayed legs."
        ),
        (
            "CREATE TABLE sensors (sensor_id INT PRIMARY KEY, facility TEXT, zone TEXT, installed_at DATE);\n"
            "CREATE TABLE readings (sensor_id INT, ts TIMESTAMP, temp_c DOUBLE PRECISION, vibration_rms DOUBLE PRECISION);\n"
            "CREATE TABLE maintenance (ticket_id INT PRIMARY KEY, sensor_id INT, opened_at TIMESTAMP, closed_at TIMESTAMP, severity TEXT);",
            "Write SQL (PostgreSQL) to find hourly temperature anomalies exceeding 3 standard deviations from each zone's 30-day baseline, "
            "correlate anomalies with maintenance tickets opened within 48 hours, and compute mean time to repair (MTTR) by severity."
        ),
        (
            "CREATE TABLE courses (course_id INT PRIMARY KEY, department TEXT, credits INT);\n"
            "CREATE TABLE enrollments (student_id INT, course_id INT, term TEXT, grade_pts NUMERIC, dropped BOOLEAN);\n"
            "CREATE TABLE students (student_id INT PRIMARY KEY, major TEXT, entry_year INT);",
            "Compute weighted cumulative GPA per student per term using window functions, find courses with the highest drop rate "
            "that have >=30 enrollments, and list the top 5% students in each department by term GPA."
        ),
    ]
    schema, task = schemas[idx % len(schemas)]
    min_n = rng.choice([10, 20, 30, 50])
    return (
        f"Given the following PostgreSQL schema:\n```sql\n{schema}\n```\n\n"
        f"{task} (Apply minimum sample threshold >= {min_n} where relevant.) "
        f"Provide clean, well-commented SQL queries with appropriate indexes recommended at the end."
    )


def _prompt_reasoning(idx: int, rng: random.Random) -> str:
    kind = idx % 6
    if kind == 0:
        n_boxes = rng.choice([4, 5])
        colors = ["crimson", "ivory", "teal", "ochre", "slate"][:n_boxes]
        return (
            f"Logic puzzle: {n_boxes} sealed crates colored {', '.join(colors)} stand in a row numbered 1 to {n_boxes} "
            f"from left to right. Each crate contains a distinct instrument (compass, barometer, sextant, chronometer"
            f"{', astrolabe' if n_boxes == 5 else ''}).\n"
            f"Clues:\n"
            f"1. The {colors[0]} crate is immediately to the left of the crate holding the barometer.\n"
            f"2. The chronometer is in an even-numbered position, and is not in the {colors[1]} crate.\n"
            f"3. The {colors[2]} crate is at one of the two ends and holds neither the compass nor the sextant.\n"
            f"4. The compass is somewhere to the right of the {colors[1]} crate.\n"
            f"5. Crate 2 is {colors[0]}.\n"
            f"Analyze the constraints systematically, identify every valid assignment (or the unique one if forced), and verify each clue."
        )
    if kind == 1:
        servers = rng.choice([5, 7, 9])
        faults = (servers - 1) // 2
        return (
            f"A distributed key-value cluster runs {servers} replicas across 3 availability zones (distribution: "
            f"{servers // 3 + (servers % 3 > 0)}, {servers // 3 + (servers % 3 > 1)}, {servers // 3}). "
            f"It uses quorum writes (W) and quorum reads (R) with strict linearizability requirement W + R > N. "
            f"Analyze what happens during: (1) loss of the largest availability zone, (2) a symmetric network partition "
            f"isolating {faults} nodes, and (3) a slow disk causing one leader lease to drift by 400ms. "
            f"Recommend exact (W, R) values and prove why they satisfy or fail availability in each scenario."
        )
    if kind == 2:
        cap = rng.choice([12, 15, 18, 20])
        return (
            f"Decision analysis: A regional bakery can bake at most {cap} dozen sourdough loaves per morning. "
            f"Each dozen costs $18 in ingredients and labor, sells for $42 before noon, and unsold loaves are donated "
            f"for a $6 tax credit per dozen. Historical daily demand follows a discrete distribution: "
            f"20% chance of {cap - 6} dozen, 35% chance of {cap - 3} dozen, 30% chance of {cap - 1} dozen, and 15% chance of {cap} dozen. "
            f"Compute the exact expected profit for baking {cap - 6}, {cap - 3}, {cap - 1}, and {cap} dozen, and identify the optimal policy."
        )
    if kind == 3:
        n_coins = rng.choice([9, 12, 13])
        return (
            f"Information-theoretic weighing puzzle: You have {n_coins} identical-looking bronze tokens and a two-pan balance scale. "
            f"Exactly one token is counterfeit, and you know it is heavier than the others (case A) vs. you do NOT know whether it is "
            f"heavier or lighter (case B). Derive the information-theoretic lower bound on weighings for both cases, "
            f"and write out an explicit optimal decision tree for case A."
        )
    if kind == 4:
        p_prev = rng.choice([0.5, 1.0, 2.0, 4.0])
        sens = rng.choice([92, 95, 97, 98])
        spec = rng.choice([90, 94, 96, 99])
        return (
            f"Bayesian reasoning: A manufacturing optical scanner checks micro-welds where the true defect prevalence is {p_prev}%. "
            f"The scanner has sensitivity {sens}% and specificity {spec}%. "
            f"(1) If a single scan flags a weld as defective, what is the posterior probability it is truly defective? "
            f"(2) If an independent second scan (same specs) also flags it, what is the updated posterior? "
            f"(3) Explain intuitively why base-rate neglect causes engineering teams to miscalibrate alarm thresholds."
        )
    tasks = rng.choice([6, 8, 10])
    return (
        f"Scheduling paradox analysis: Suppose you have {tasks} independent compute jobs with durations "
        f"[2, 3, 4, 5, 6, 7, 8, 9, 10, 11][:{tasks}] minutes running on 3 identical GPUs with no preemption. "
        f"Compare Longest Processing Time first (LPT) vs Shortest Processing Time first (SPT) for BOTH makespan "
        f"and average completion time. Show the exact schedules, compute both objectives, and explain the fundamental trade-off."
    )


def _prompt_prose(idx: int, rng: random.Random) -> str:
    topics = [
        "how acoustic engineers design concert halls to balance clarity, warmth, and reverberation across seating tiers",
        "the craft of typographic grid systems and how micro-spacing shapes reading comprehension on high-DPI displays",
        "why coastal salt marshes act as natural storm buffers and long-term blue-carbon reservoirs",
        "the engineering challenges of deep-sea fiber optic cable laying, repeaters, and shark-resistant armoring",
        "how traditional dry-stone masonry walls remain structurally sound for centuries without mortar",
        "the logistics and refrigeration science behind transporting fresh cut flowers across continents overnight",
        "why urban tree canopies measurably reduce summer street-level temperatures and stormwater runoff",
        "how precision lens grinding and anti-reflective multi-coatings transformed modern astrophotography",
        "the evolution of alpine railway tunneling from hand-drilled granite bores to laser-guided TBMs",
        "how sourdough fermentation microbiology balances wild yeasts and lactic acid bacteria across flour types",
        "the physics of sail trim, apparent wind, and hydrofoil lift on modern racing catamarans",
        "why archival paper conservation depends on deacidification, relative humidity, and iron-gall ink chemistry",
        "how air traffic flow management coordinates departure metering and holding patterns during convective storms",
        "the metallurgy and heat-treatment behind Japanese laminated kitchen knives versus European forged blades",
    ]
    styles = [
        "Write an engaging, lucid 300-400 word essay in flowing prose with concrete sensory and technical detail.",
        "Write a clear magazine-style explainer (~350 words) structured in four cohesive paragraphs without bullet lists.",
        "Write an informative long-form editorial piece (~350 words) tailored for curious engineers and designers.",
    ]
    topic = topics[idx % len(topics)]
    style = styles[(idx // len(topics)) % len(styles)]
    angle = rng.choice(["historical context", "modern instrumentation", "material trade-offs", "human craftsmanship"])
    return f"{style} Topic: {topic}, paying special attention to {angle}."


def _prompt_summary(idx: int, rng: random.Random) -> str:
    docs = [
        (
            "Quarterly Grid Modernization Briefing (North Atlantic Interconnect):\n"
            "Over the past eighteen months, utility operators across four coastal provinces installed 1.4 GW of utility-scale "
            "lithium-iron-phosphate battery storage co-located with offshore wind substations. Previously, high-wind nocturnal "
            "periods forced operators to curtail up to 19% of available generation because mainland transmission corridors hit "
            "thermal limits. Following commissioning of dynamic line rating sensors on 420 km of 345 kV overhead lines, "
            "curtailment fell to 6.2% while spinning reserve costs dropped by $38 million annually. However, interconnection "
            "queues for new solar-plus-storage projects still average 41 months due to transformer manufacturing backlogs "
            "(grain-oriented electrical steel lead times now exceed 90 weeks) and sequential cluster-study bottlenecks. "
            "The working group recommends three immediate policy shifts: pre-approved substation blueprints, pooled spare "
            "autotransformer inventories across neighboring utilities, and automated fast-track screening for batteries "
            "operating strictly in grid-forming, zero-export absorption mode during peak congestion windows."
        ),
        (
            "Field Engineering Report — High-Altitude Optical Telescope Upgrade (Atacama Ridge):\n"
            "During the October maintenance window at 5,050 meters elevation, the instrumentation team replaced the legacy "
            "cryogenic closed-cycle coolers on the near-infrared spectrograph with vibration-isolated pulse-tube units. "
            "Microphonic jitter measured on the detector focal plane dropped from 42 milliarcseconds RMS down to 6.8 "
            "milliarcseconds, directly improving faint-galaxy radial-velocity precision by 24%. Power consumption at the "
            "summit generator plant also fell by 11.5 kW, extending diesel autonomy during winter snowstorms from 9 days "
            "to 13 days. Two unforeseen complications emerged: low ambient air density caused two commercial rack switches "
            "to exceed thermal thresholds until baffled intake fans were retrofitted, and dry static discharge corrupted "
            "an unshielded RS-485 dome-encoder bus, requiring optical galvanic isolators on all exterior telemetry runs. "
            "Full science operations resumed 18 hours ahead of the revised contingency schedule."
        ),
        (
            "Urban Transit Electrification Audit — Metro Bus Fleet Phase II:\n"
            "The municipal transit authority evaluated 85 articulated battery-electric buses over twelve months of mixed "
            "seasonal service spanning -12 C winter mornings and +34 C August afternoons. Average drivetrain energy efficiency "
            "reached 1.38 kWh/km in mild weather but rose to 2.19 kWh/km in sub-zero conditions primarily due to resistive "
            "cabin heating during frequent door openings. Retrofitting 30 vehicles with CO2 heat-pump HVAC modules cut winter "
            "auxiliary draw by 37% and restored single-charge route coverage on all hillside trunk lines without midday depot "
            "swaps. Depot charger uptime averaged 98.4%, though 62% of downtime stemmed from a single liquid-cooled cable "
            "connector revision that suffered gasket fatigue after 4,000 mating cycles. Maintenance labor per 10,000 km fell "
            "by 28% compared with legacy diesel-hybrid coaches thanks to regenerative braking quadrupling brake-pad life."
        ),
        (
            "Software Platform Migration Retrospective — Multi-Tenant Search Cluster:\n"
            "Between January and July, the core infrastructure team migrated 14 billion indexed product documents from a "
            "320-node JVM search cluster onto a Rust-based memory-mapped inverted-index engine backed by local NVMe RAID. "
            "Tail query latency (p99) improved from 184 ms to 29 ms under peak 45,000 QPS traffic, while total cloud compute "
            "spend declined 54% by eliminating GC stop-the-world pauses and cutting memory footprint per shard by 3.1x. "
            "During dual-write shadow testing, engineers uncovered subtle Unicode normalization mismatches (NFC vs NFD) "
            "affecting 0.4% of French and German diacritic queries, as well as a rare compaction race when incremental "
            "deletes overlapped segment merges. Both bugs were fixed prior to traffic cutover via deterministic replay tests "
            "against 72 hours of anonymized production queries. Remaining follow-up work focuses on online shard rebalancing "
            "and automated canary rollback triggered by zero-result rate drift."
        ),
        (
            "Marine Aquaculture Sustainability Review — Cold-Water Kelp & Bivalve Co-Culture:\n"
            "A three-year pilot across six sheltered fjords paired suspended sugar-kelp longlines with adjacent blue-mussel "
            "lantern nets to test integrated multi-trophic aquaculture (IMTA). Water-column sampling showed dissolved inorganic "
            "nitrogen down 18% immediately downstream of the kelp curtains during spring runoff, while mussel shell growth "
            "rates rose 14% due to reduced local ocean acidification during daytime photosynthesis. Harvesting required "
            "redesigned hydraulic reels capable of stripping 8 tons of wet biomass per hour without tearing holdfast ropes "
            "used for next season's seeded twine. Post-harvest stabilization remains the main economic bottleneck: convective "
            "hot-air drying consumes 42% of farm gate revenue, prompting trials with enzymatic ensiling for animal feed "
            "additives and cold-pressed liquid biostimulants for regional orchards."
        ),
    ]
    tasks = [
        "Produce: (1) a 2-sentence executive summary, (2) 4 quantified key findings, (3) top 2 technical risks, and (4) prioritized next actions.",
        "Rewrite this report into a concise briefing memo for a VP of Engineering with clear section headings and preserved numerical figures.",
        "Extract a structured summary covering Outcomes, Root Bottlenecks, Quantitative Gains, and Recommended Interventions in ~280 words.",
    ]
    doc = docs[idx % len(docs)]
    task = tasks[(idx // len(docs)) % len(tasks)]
    audience = rng.choice(["technical leadership", "operations committee", "board review packet", "cross-functional engineering team"])
    return f"Audience: {audience}.\n{task}\n\n---\n{doc}"


def _prompt_narrative(idx: int, rng: random.Random) -> str:
    settings = [
        ("a fog-bound lighthouse keeper on a basalt island in 1924", "an unmarked brass telegraph cylinder washed ashore after a gale"),
        ("a retired cartographer aboard a night sleeper train crossing the Carpathians", "a hand-drawn valley missing from every official railway atlas"),
        ("two apprentice clockmakers in a snowy mountain workshop", "a pendulum escapement that ticks slightly slower whenever snow begins to fall"),
        ("a botanist cataloging lichens in an abandoned glass conservatory", "a locked copper seed vault dated sixty years in the future"),
        ("a harbor tugboat captain guiding a rusted research vessel through winter ice", "a faint acoustic ping repeating every forty-seven seconds beneath the hull"),
        ("an archivist restoring water-damaged maritime logbooks in Lisbon", "marginal notes written in two different centuries by the same handwriting"),
        ("a radio astronomer working the midnight shift at a desert dish array", "an unexpected narrowband echo bouncing off an uncharted metallic fragment"),
        ("a violin luthier selecting spruce timber in a high alpine sawmill", "a resonant board whose grain hums in sympathy with distant thunder"),
        ("a stonecutter repairing gargoyles high above a rain-slicked cathedral square", "a hollow copper tube sealed behind a fourteenth-century cornice"),
        ("a solo glider pilot riding mountain lee waves at dusk", "an untouched stone cairn glowing faintly on an unreachable ridge"),
    ]
    tones = [
        "Write a richly textured 320-420 word short story with vivid concrete imagery, natural dialogue, and a resonant closing image.",
        "Write an atmospheric literary vignette (~350 words) in close third-person perspective focusing on quiet tension and sensory detail.",
        "Write a self-contained short story (~380 words) with clear pacing from discovery to a surprising but earned resolution.",
    ]
    protag, hook = settings[idx % len(settings)]
    tone = tones[(idx // len(settings)) % len(tones)]
    weather = rng.choice(["crisp frost", "salt spray", "late-autumn drizzle", "amber twilight", "still pre-dawn haze"])
    return f"{tone} Protagonist: {protag}. Inciting detail: {hook}. Atmosphere: {weather}."


def _prompt_french(idx: int, rng: random.Random) -> str:
    prompts = [
        "Expliquez en français clair et précis (environ 350 mots) comment fonctionnent les réseaux électriques intelligents (smart grids), l'équilibrage de la fréquence à 50 Hz et le rôle du stockage par batterie face à l'intermittence éolienne et solaire.",
        "Rédigez une note technique détaillée en français présentant les différences entre le chiffrement symétrique (AES-GCM), le chiffrement asymétrique (Ed25519 / X25519) et l'échange de clés hybride post-quantique dans TLS 1.3.",
        "Écrivez un essai nuancé en français (~350 mots) sur la rénovation énergétique du bâti ancien en Europe : isolation thermique par l'intérieur, gestion de l'hygrométrie, matériaux biosourcés (chanvre, fibre de bois) et préservation patrimoniale.",
        "Résolvez étape par étape en français : une coopérative viticole en Bourgogne produit {a} hectolitres de vin rouge et {b} hectolitres de vin blanc. Elle met 75 % de la récolte en bouteilles de 75 cL et le reste en magnums de 1,5 L. Calculez le nombre exact de contenants et le chiffre d'affaires si une bouteille se vend {p1} € et un magnum {p2} €.",
        "Écrivez une fonction Python bien commentée en français qui analyse un journal de transactions bancaires (CSV), détecte les doublons dans une fenêtre de {w} minutes, agrège les dépenses par catégorie et génère un résumé formaté en euros.",
        "Rédigez un courriel professionnel structuré en français adressé à un comité de direction pour proposer la migration d'une base de données PostgreSQL critique vers une architecture haute disponibilité avec réplication synchrone et plan de reprise d'activité.",
        "Racontez une courte nouvelle littéraire en français (~350 mots) se déroulant dans une librairie ancienne de Lyon un soir d'automne pluvieux, lorsqu'un relieur découvre une lettre pliée entre deux cahiers non coupés d'un ouvrage du XIXe siècle.",
        "Expliquez en français les principes clés de la cuisine de fermentation (levain naturel, lacto-fermentation des légumes, affinage fromager) : température, salinité, flore microbienne et développement des arômes complexes.",
        "Comparez en français (avec un tableau Markdown puis une analyse) trois architectures logicielles modernes : monolithe modulaire, microservices événementiels et architecture hexagonale, en précisant leurs compromis opérationnels.",
        "Rédigez un guide pratique en français pour optimiser les performances d'une requête SQL lente sur une table de 80 millions de lignes : plan d'exécution EXPLAIN ANALYZE, index composites B-tree, partitionnement temporel et vacuum.",
        "Écrivez un article de vulgarisation scientifique en français sur les courants marins profonds de l'Atlantique Nord (circulation thermohaline), leur mesure par les flotteurs Argo et leur influence sur le climat tempéré européen.",
        "Proposez un plan de projet structuré en français pour déployer une plateforme d'observabilité open source (métriques, journaux, traces distribuées) au sein d'une PME technologique de {n} ingénieurs, avec jalons, risques et indicateurs de succès.",
    ]
    tpl = prompts[idx % len(prompts)]
    return tpl.format(
        a=rng.randint(180, 520),
        b=rng.randint(120, 360),
        p1=rng.randint(14, 28),
        p2=rng.randint(32, 64),
        w=rng.choice([5, 10, 15, 30]),
        n=rng.choice([25, 40, 65, 90]),
    )


def _prompt_portuguese(idx: int, rng: random.Random) -> str:
    prompts = [
        "Explique em português claro e bem estruturado (~350 palavras) como funciona a arquitetura de bancos de dados distribuídos com consenso Raft, detalhando eleição de líder, replicação de log e recuperação após partições de rede.",
        "Escreva um ensaio informativo em português sobre a evolução da arquitetura sustentável em cidades costeiras lusófonas: ventilação cruzada, sombreamento passivo, reaproveitamento de águas pluviais e redução de ilhas de calor.",
        "Resolva passo a passo em português: uma oficina de torrefação artesanal compra {a} kg de café verde a R$ {p1}/kg. Durante a torra, o grão perde 18% de massa por evaporação. O café torrado é embalado em pacotes de 250 g vendidos a R$ {p2} cada. Calcule o número de pacotes, a receita bruta e a margem percentual.",
        "Escreva uma função em Python documentada em português que valide e normalize registos de faturação eletrónica, calcule totais com IVA diferenciado (6%, 13% e 23%) e devolva um relatório estruturado em JSON.",
        "Redija uma comunicação executiva em português para apresentar os resultados trimestrais de uma equipa de engenharia de plataformas: redução de latência p99, automação de deploys, controlo de custos em nuvem e prioridades para o próximo trimestre.",
        "Escreva um conto curto em português (~350 palavras) ambientado num observatório meteorológico nos Açores durante a aproximação de uma frente atlântica, explorando detalhes sensoriais e uma descoberta inesperada nos registos antigos.",
        "Compare em português (com tabela e análise prática) estratégias de cache em aplicações web de elevado tráfego: cache-aside, write-through, invalidação por eventos e proteção contra cache stampede.",
        "Explique em português os fundamentos da agricultura regenerativa em solos mediterrânicos: rotação de culturas, cobertura vegetal permanente, retenção de humidade e sequestro de carbono orgânico.",
    ]
    tpl = prompts[idx % len(prompts)]
    return tpl.format(
        a=rng.randint(120, 450),
        p1=rng.randint(24, 42),
        p2=rng.randint(28, 48),
    )


def _prompt_spanish(idx: int, rng: random.Random) -> str:
    prompts = [
        "Explica en español claro y técnico (~350 palabras) cómo operan los sistemas de refrigeración líquida directa al chip en centros de datos modernos, comparando placas frías, bucles de distribución y eficiencia energética (PUE).",
        "Resuelve paso a paso en español: un taller ferroviario renueva {a} km de vía en dos fases. En la primera fase avanza a {v1} km por semana y en la segunda aumenta el ritmo en un 25%. Si el presupuesto asignado es de {b} millones de euros, calcula el tiempo total de obra y el coste medio por kilómetro.",
        "Escribe un artículo divulgativo en español sobre la ingeniería hidráulica histórica en Andalucía y el Levante español: acequias, qanats, gestión comunitaria del riego y lecciones aplicables a la escasez hídrica actual.",
        "Diseña en español una guía práctica con código Python comentado para procesar ficheros JSONL de telemetría en streaming, calcular percentiles móviles (p50, p95, p99) y detectar anomalías sin cargar el archivo completo en memoria.",
        "Redacta un relato breve en español (~350 palabras) situado en un taller de restauración de mapas náuticos en Cádiz durante una tormenta nocturna, cuando aparece una isla trazada con tinta ferrogálica en una carta del siglo XVIII.",
        "Compara en español (incluyendo tabla Markdown) las ventajas y limitaciones de REST, gRPC y GraphQL para APIs internas de baja latencia entre microservicios, con criterios concretos de selección.",
    ]
    tpl = prompts[idx % len(prompts)]
    return tpl.format(
        a=rng.randint(60, 180),
        v1=rng.randint(4, 12),
        b=rng.randint(18, 54),
    )


def _prompt_german(idx: int, rng: random.Random) -> str:
    prompts = [
        "Erkläre auf klarem, präzisem Deutsch (~350 Wörter), wie moderne Wärmepumpen in Kombination mit Fußbodenheizungen und dynamischen Stromtarifen arbeiten, und erläutere den Unterschied zwischen COP und Jahresarbeitszahl (JAZ).",
        "Löse Schritt für Schritt auf Deutsch: Ein mittelständischer Maschinenbaubetrieb fertigt {a} Präzisionszahnräder pro Schicht bei einer Ausschussquote von 2,5 %. Nach dem Einbau einer optischen Inline-Prüfung sinkt der Ausschuss auf 0,8 %, während die Taktzeit um 4 % steigt. Berechne die Netto-Stückzahl pro Woche (10 Schichten) vor und nach der Umstellung.",
        "Schreibe einen technischen Leitfaden auf Deutsch (mit Python-Beispiel) zum sicheren Umgang mit Zeitstempeln, Zeitzonen (IANA/UTC), Sommerzeitumstellungen und deterministischen Tests in verteilten Systemen.",
        "Verfasse eine strukturierte Zusammenfassung auf Deutsch über Vor- und Nachteile von Speicher-Hierarchien (L1/L2/L3-Cache, HBM, LPDDR5X) für datenintensive numerische Simulationen und KI-Inferenz.",
        "Schreibe eine atmosphärische Kurzgeschichte auf Deutsch (~350 Wörter) über einen Uhrmacher in einer kleinen Werkstatt im Schwarzwald, der beim Restaurieren einer alten Bahnhofsuhr eine verborgene Gravur entdeckt.",
        "Erstelle eine übersichtliche Gegenüberstellung auf Deutsch (Markdown-Tabelle + Fazit) zwischen Event Sourcing, CRUD mit Audit-Log und CQRS für regulierte Finanzanwendungen.",
    ]
    tpl = prompts[idx % len(prompts)]
    return tpl.format(a=rng.randint(320, 960))


def _prompt_japanese(idx: int, rng: random.Random) -> str:
    prompts = [
        "日本語で分かりやすく詳しく解説してください（600〜800字程度）：分散システムにおける一貫性モデル（強い一貫性、結果整合性、因果一貫性）の違いと、現実のWebサービス設計での使い分けについて具体例を交えて説明してください。",
        "日本語で手順を示しながら計算してください：ある精密部品工場では1時間あたり{a}個のセンサーを生産しており、良品率は96.5%です。1日{h}時間稼働を{d}日間続けた場合の良品数と、歩留まりを98.5%に改善した際に増える利益（1個あたり純利益{p}円）を求めてください。",
        "日本語のコメント付きでPythonコードを書いてください：大規模なアクセスログ（JSONL形式）をストリーム処理で読み込み、エンドポイントごとの平均応答時間・p95レイテンシ・HTTPエラー率を集計してMarkdown表として出力するスクリプトを実装してください。",
        "日本語で解説記事を書いてください（700字程度）：日本の伝統的な木造建築における継手・仕口（釘を使わない接合技術）の構造的な合理性、地震時のエネルギー吸収メカニズム、および現代の耐震設計への応用について。",
        "日本語で技術比較を行ってください（Markdownの表と考察を含む）：コンテナオーケストレーションにおけるローリングアップデート、ブルーグリーンデプロイ、カナリアリリースの仕組み、障害時のロールバック速度、コスト面のトレードオフ。",
        "日本語で短編小説を書いてください（700字前後）：冬の早朝、海沿いの小さな無人駅の待合室で始発列車を待つ古書店主が、忘れ物の革製ノートに記された不思議な地図とメモを見つけたことから始まる静かな物語。",
        "日本語でビジネスメールと移行計画書を作成してください：社内の基幹データベースを夜間メンテナンス枠（3時間以内）で無停止に近い形でアップグレードするための事前検証項目、切り戻し基準、関係者への連絡フロー。",
        "日本語で詳しく説明してください：最新GPUにおける低ビット量子化（FP8やFP4）とブロック単位スケーリングの基本原理、メモリ帯域幅ボトルネックの緩和効果、および精度劣化を抑えるためのキャリブレーション手法。",
    ]
    tpl = prompts[idx % len(prompts)]
    return tpl.format(
        a=rng.randint(140, 420),
        h=rng.choice([8, 12, 16]),
        d=rng.choice([20, 22, 25]),
        p=rng.choice([350, 480, 620, 800]),
    )


_PROMPT_BUILDERS = {
    "coding": _prompt_coding,
    "math": _prompt_math,
    "json": _prompt_json,
    "format": _prompt_format,
    "html": _prompt_html,
    "sql": _prompt_sql,
    "reasoning": _prompt_reasoning,
    "prose": _prompt_prose,
    "summary": _prompt_summary,
    "narrative": _prompt_narrative,
    "french": _prompt_french,
    "portuguese": _prompt_portuguese,
    "spanish": _prompt_spanish,
    "german": _prompt_german,
    "japanese": _prompt_japanese,
}


@dataclass
class RolloutTask:
    task_id: int
    domain: str
    eval_group: str
    fine_group: str
    language: str
    split: str                  # "train" or "val"
    reasoning_effort: str       # "low" or "none"
    temperature: float          # 0.0 or 0.7
    prompt: str


def build_rollout_tasks(
    num_seqs: int,
    val_ratio: float = 0.05,
    seed: int = 202607,
) -> list[RolloutTask]:
    """Build `num_seqs` stratified, domain-balanced, zero-contamination rollout tasks."""
    rng = random.Random(seed)
    counts = allocate_domain_counts(num_seqs)
    tasks: list[RolloutTask] = []
    tid = 0

    for domain, _, eval_group, fine_group, language in DOMAIN_SPECS:
        n_dom = counts[domain]
        if n_dom <= 0:
            continue
        # Ensure held-out val gets >=2 sequences per domain when n_dom >= 10 (else >=1 if n_dom >= 4)
        if val_ratio <= 0.0:
            n_val = 0
        else:
            n_val = max(1 if n_dom >= 4 else 0, int(round(n_dom * val_ratio)))
            if n_dom >= 20:
                n_val = max(2, n_val)
            n_val = min(n_val, max(0, n_dom - 1))
        n_train = n_dom - n_val

        # Exact 2x2 stratified schedule: 50% low / 50% none, 60% t=0.0 / 40% t=0.7
        # 10-slot pattern: 3x(low,0.0), 2x(low,0.7), 3x(none,0.0), 2x(none,0.7)
        strat_cycle = [
            ("low", 0.0), ("none", 0.0), ("low", 0.7), ("none", 0.7), ("low", 0.0),
            ("none", 0.0), ("low", 0.7), ("none", 0.7), ("low", 0.0), ("none", 0.0),
        ]
        builder = _PROMPT_BUILDERS[domain]

        # Generate unique prompts per domain
        dom_prompts: list[str] = []
        seen: set[str] = set()
        attempt = 0
        while len(dom_prompts) < n_dom:
            p = builder(attempt, rng)
            attempt += 1
            if p not in seen:
                seen.add(p)
                dom_prompts.append(p)
            elif attempt > n_dom * 8:
                # Guarantee uniqueness with light context qualifier
                p_u = f"[Case #{len(dom_prompts) + 1}] {p}"
                seen.add(p_u)
                dom_prompts.append(p_u)

        rng.shuffle(dom_prompts)
        for i, prompt in enumerate(dom_prompts):
            split = "val" if i >= n_train else "train"
            effort, temp = strat_cycle[i % len(strat_cycle)]
            tasks.append(
                RolloutTask(
                    task_id=tid,
                    domain=domain,
                    eval_group=eval_group,
                    fine_group=fine_group,
                    language=language,
                    split=split,
                    reasoning_effort=effort,
                    temperature=temp,
                    prompt=prompt,
                )
            )
            tid += 1

    return tasks


# ---------------------------------------------------------------------------
# Exact Mistral Tekken v15 Transcript Encoding (Matches src/tekken.cpp:2170-2330)
# ---------------------------------------------------------------------------

def encode_v15_rollout(
    tok: TekkenV15Tokenizer,
    user_prompt: str,
    assistant_content: str,
    reasoning_content: str,
    reasoning_effort: str,
) -> tuple[list[int], int]:
    """Encode an exact Tekken v15 chat transcript including `[MODEL_SETTINGS]` & `[THINK]`.

    Matches `spark.cu/src/tekken.cpp` (`TekkenTokenizer::format_chat_v15`) bit-for-bit:
      <s> [MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]
      [INST] user_prompt [/INST]
      [THINK] reasoning_content [/THINK] assistant_content </s>
    """
    sp = tok.special_str_to_id
    bos = sp.get("<s>", TOK_BOS)
    eos = sp.get("</s>", TOK_EOS)
    inst = sp.get("[INST]", TOK_INST)
    inst_end = sp.get("[/INST]", TOK_EINST)
    think = sp.get("[THINK]", TOK_THINK_DEFAULT)
    think_end = sp.get("[/THINK]", TOK_ETHINK_DEFAULT)
    ms_start = sp.get("[MODEL_SETTINGS]", TOK_MODEL_SETTINGS_DEFAULT)
    ms_end = sp.get("[/MODEL_SETTINGS]", TOK_EMODEL_SETTINGS_DEFAULT)

    ids: list[int] = [bos]

    norm_effort = reasoning_effort.strip().lower()
    if norm_effort in ("low", "high", "max"):
        settings_json = f'{{"reasoning_effort": "{norm_effort}"}}'
        ids.append(ms_start)
        ids.extend(tok.encode(settings_json))
        ids.append(ms_end)

    ids.append(inst)
    ids.extend(tok.encode(user_prompt))
    ids.append(inst_end)
    prompt_len = len(ids)

    if reasoning_content:
        ids.append(think)
        ids.extend(tok.encode(reasoning_content))
        ids.append(think_end)

    if assistant_content:
        ids.extend(tok.encode(assistant_content))

    ids.append(eos)
    return ids, prompt_len


# ---------------------------------------------------------------------------
# Live C=16 HTTP Rollout Worker (Zero External Dependencies)
# ---------------------------------------------------------------------------

def _call_chat_completion(
    base_url: str,
    model: str,
    api_key: str,
    task: RolloutTask,
    max_tokens: int,
    timeout: float,
    retries: int,
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": task.prompt}],
        "max_tokens": max_tokens,
        "temperature": task.temperature,
        "top_p": 1.0 if task.temperature == 0.0 else 0.95,
        "reasoning_effort": task.reasoning_effort,
        "stream": False,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            elapsed = time.perf_counter() - t0
            data = json.loads(raw)
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"Empty choices in response: {raw[:240]}")
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            finish_reason = choices[0].get("finish_reason") or "unknown"
            usage = data.get("usage") or {}
            return {
                **asdict(task),
                "content": content,
                "reasoning_content": reasoning,
                "finish_reason": finish_reason,
                "prompt_tokens_srv": int(usage.get("prompt_tokens", 0)),
                "completion_tokens_srv": int(usage.get("completion_tokens", 0)),
                "latency_s": round(elapsed, 3),
            }
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError, RuntimeError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(min(15.0, (1.5 ** attempt) + random.uniform(0.1, 0.6)))
            else:
                break

    raise RuntimeError(f"Task {task.task_id} ({task.domain}) failed after {retries + 1} attempts: {last_err}")


def run_live_rollouts(
    tasks: list[RolloutTask],
    cache_jsonl: Path,
    base_url: str,
    model: str,
    api_key: str,
    max_tokens: int,
    concurrency: int,
    timeout: float,
    retries: int,
    resume: bool,
    log_every: int,
) -> dict[int, dict[str, Any]]:
    """Execute live rollouts at concurrency `concurrency` with crash-safe JSONL caching."""
    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[int, dict[str, Any]] = {}

    if resume and cache_jsonl.is_file():
        with open(cache_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    tid = int(rec["task_id"])
                    if rec.get("content") or rec.get("reasoning_content"):
                        completed[tid] = rec
                except Exception:
                    continue
        if completed:
            print(f"[Resume] Loaded {len(completed):,}/{len(tasks):,} completed rollouts from {cache_jsonl}", flush=True)
    elif cache_jsonl.is_file() and not resume:
        cache_jsonl.unlink()

    pending = [t for t in tasks if t.task_id not in completed]
    if not pending:
        print(f"[Live] All {len(tasks):,} rollouts already present in cache!", flush=True)
        return completed

    # Interleave domains during live rollout so C=16 batches stay diverse & progress is balanced
    pending_sorted = sorted(pending, key=lambda t: (t.task_id % 64, t.domain, t.task_id))

    print(
        f"[Live] Starting {len(pending_sorted):,} on-policy rollouts against {base_url} "
        f"(model={model}, C={concurrency}, max_tokens={max_tokens})...",
        flush=True,
    )

    write_lock = threading.Lock()
    t_start = time.perf_counter()
    done_now = 0
    failed_now = 0
    compl_tok_sum = 0
    think_cnt = 0

    with open(cache_jsonl, "a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            fut_map = {
                pool.submit(
                    _call_chat_completion,
                    base_url,
                    model,
                    api_key,
                    t,
                    max_tokens,
                    timeout,
                    retries,
                ): t
                for t in pending_sorted
            }
            for fut in concurrent.futures.as_completed(fut_map):
                t = fut_map[fut]
                try:
                    rec = fut.result()
                    with write_lock:
                        completed[t.task_id] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done_now += 1
                        ctok = int(rec.get("completion_tokens_srv", 0))
                        if ctok <= 0:
                            ctok = max(1, (len(rec.get("content", "")) + len(rec.get("reasoning_content", ""))) // 4)
                        compl_tok_sum += ctok
                        if rec.get("reasoning_content"):
                            think_cnt += 1

                        if done_now % log_every == 0 or done_now == len(pending_sorted):
                            dt = max(1e-6, time.perf_counter() - t_start)
                            agg_tps = compl_tok_sum / dt
                            avg_ctok = compl_tok_sum / max(1, done_now)
                            rem = len(pending_sorted) - done_now - failed_now
                            eta_s = rem * (dt / max(1, done_now))
                            print(
                                f"  [{len(completed):4d}/{len(tasks)}] "
                                f"agg={agg_tps:6.1f} tok/s | avg_compl={avg_ctok:5.1f}t | "
                                f"think={100.0 * think_cnt / max(1, done_now):4.1f}% | "
                                f"elapsed={dt / 60:4.1f}m | ETA={eta_s / 60:4.1f}m",
                                flush=True,
                            )
                except Exception as e:
                    with write_lock:
                        failed_now += 1
                        print(f"  [WARN] {e}", file=sys.stderr, flush=True)

    if failed_now > 0:
        print(
            f"[WARN] {failed_now} rollouts failed; re-run with --resume to retry missing tasks "
            f"(completed={len(completed)}/{len(tasks)}).",
            file=sys.stderr,
            flush=True,
        )
    return completed


# ---------------------------------------------------------------------------
# Tokenize, Domain-Pure Pack & Emit `tokens_v7.bin` + Manifest JSONL
# ---------------------------------------------------------------------------

def build_tokens_and_manifest(
    records: list[dict[str, Any]],
    tok: TekkenV15Tokenizer,
    num_seqs: int,
    seq_len: int,
    out_dir: Path,
    seed: int = 202607,
) -> dict[str, Any]:
    """Tokenize exact Tekken v15 transcripts, pack domain-pure `[num_seqs, seq_len]`, write files."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Group tokenized rollouts strictly by (split, domain) so train/val NEVER leak and every seq is domain-pure
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        domain = str(rec["domain"])
        split = str(rec.get("split", "train"))
        effort = str(rec.get("reasoning_effort", "none"))
        content = str(rec.get("content", ""))
        reasoning = str(rec.get("reasoning_content", ""))
        prompt = str(rec.get("prompt", ""))
        if not content and not reasoning:
            continue
        ids, prompt_len = encode_v15_rollout(tok, prompt, content, reasoning, effort)
        if len(ids) < 24:
            continue
        item = {
            "task_id": int(rec.get("task_id", -1)),
            "domain": domain,
            "eval_group": str(rec.get("eval_group", DOMAIN_TO_META.get(domain, {}).get("eval_group", "English"))),
            "fine_group": str(rec.get("fine_group", DOMAIN_TO_META.get(domain, {}).get("fine_group", "prose"))),
            "language": str(rec.get("language", DOMAIN_TO_META.get(domain, {}).get("language", "en"))),
            "split": split,
            "reasoning_effort": effort,
            "temperature": float(rec.get("temperature", 0.0)),
            "has_think": bool(reasoning),
            "prompt_len": int(prompt_len),
            "raw_tokens": int(len(ids)),
            "ids": ids,
        }
        buckets.setdefault((split, domain), []).append(item)

    def pack_bucket(items: list[dict[str, Any]], target_n: int) -> list[tuple[list[int], dict[str, Any]]]:
        """Produce `target_n` domain-pure sequences of exact length `seq_len`."""
        if not items or target_n <= 0:
            return []
        out_seqs: list[tuple[list[int], dict[str, Any]]] = []
        cursor = 0
        n_items = len(items)
        for s_i in range(target_n):
            primary = items[cursor % n_items]
            cursor += 1
            buf = list(primary["ids"])
            packed_ids = [primary["task_id"]]
            has_think = primary["has_think"]
            # If shorter than seq_len, seamlessly append another same-domain, same-split rollout
            while len(buf) < seq_len:
                nxt = items[cursor % n_items]
                cursor += 1
                buf.extend(nxt["ids"])
                packed_ids.append(nxt["task_id"])
                has_think = has_think or nxt["has_think"]
            seq = buf[:seq_len]
            meta = {
                "split": primary["split"],
                "domain": primary["domain"],
                "eval_group": primary["eval_group"],
                "fine_group": primary["fine_group"],
                "language": primary["language"],
                "reasoning_effort": primary["reasoning_effort"],
                "temperature": primary["temperature"],
                "has_think": bool(has_think),
                "prompt_len": int(min(primary["prompt_len"], seq_len)),
                "assistant_tokens": int(max(0, seq_len - min(primary["prompt_len"], seq_len))),
                "raw_tokens": int(primary["raw_tokens"]),
                "source_task_ids": packed_ids,
            }
            out_seqs.append((seq, meta))
        return out_seqs

    # Pack ALL domains present in buckets (preserves 100% of wild multi-language domains
    # and never drops rollouts when callers pass custom domain names outside DOMAIN_SPECS!)
    train_pairs: list[tuple[list[int], dict[str, Any]]] = []
    val_pairs: list[tuple[list[int], dict[str, Any]]] = []

    present_domains = sorted({dom for (_, dom) in buckets.keys()})
    total_avail = sum(len(v) for v in buckets.values())
    scale_factor = float(num_seqs) / float(max(1, total_avail)) if total_avail > 0 else 1.0
    for domain in present_domains:
        t_items = buckets.get(("train", domain), [])
        v_items = buckets.get(("val", domain), [])
        n_avail_dom = len(t_items) + len(v_items)
        if n_avail_dom == 0:
            continue
        # If caller generated ~num_seqs rollouts, keep exact 1:1 count; otherwise scale proportionally
        if abs(total_avail - num_seqs) <= max(16, int(0.05 * num_seqs)):
            n_train = len(t_items)
            n_val = len(v_items)
        else:
            n_dom_target = max(1, int(round(n_avail_dom * scale_factor)))
            if v_items:
                n_val = min(len(v_items), max(1, int(round(n_dom_target * len(v_items) / n_avail_dom))))
                n_val = min(n_val, max(0, n_dom_target - 1)) if t_items else n_dom_target
            else:
                n_val = 0
            n_train = max(0, n_dom_target - n_val)
        train_pairs.extend(pack_bucket(t_items, n_train))
        val_pairs.extend(pack_bucket(v_items, n_val))

    # Shuffle train sequences deterministically; keep held-out val cleanly at the tail
    rng = random.Random(seed)
    rng.shuffle(train_pairs)

    all_pairs = train_pairs + val_pairs
    if not all_pairs:
        raise RuntimeError("No valid tokenized sequences produced from rollouts!")

    tokens_arr = np.asarray([p[0] for p in all_pairs], dtype=np.int32)
    n_train_total = len(train_pairs)
    n_val_total = len(val_pairs)
    n_total = len(all_pairs)

    tokens_path = out_dir / "tokens_v7.bin"
    manifest_path = out_dir / "tokens_v7.manifest.jsonl"
    meta_path = out_dir / "tokens_v7.meta.json"

    write_tokens_bin(tokens_path, tokens_arr, vocab_size=tok.vocab_size)

    manifest_rows: list[dict[str, Any]] = []
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for seq_idx, (_, m) in enumerate(all_pairs):
            row = {"seq_idx": seq_idx, **m}
            manifest_rows.append(row)
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")

    domains_list = [r["domain"] for r in manifest_rows]
    eval_groups_list = [r["eval_group"] for r in manifest_rows]
    fine_groups_list = [r["fine_group"] for r in manifest_rows]
    val_rows = manifest_rows[n_train_total:]

    meta_summary = {
        "format": "CHTK0001",
        "version": "v7-onpolicy",
        "tokens_file": tokens_path.name,
        "manifest_jsonl": manifest_path.name,
        "num_seqs": n_total,
        "seq_len": seq_len,
        "total_tokens": int(tokens_arr.size),
        "vocab_size": int(tok.vocab_size),
        "num_train_seqs": n_train_total,
        "num_val_seqs": n_val_total,
        "train_indices": list(range(0, n_train_total)),
        "val_indices": list(range(n_train_total, n_total)),
        "domains": domains_list,
        "eval_groups": eval_groups_list,
        "fine_groups": fine_groups_list,
        "domain_counts": {d: domains_list.count(d) for d, _, _, _, _ in DOMAIN_SPECS if domains_list.count(d) > 0},
        "eval_group_counts": {g: eval_groups_list.count(g) for g in EVAL_GROUPS},
        "val_eval_group_counts": {g: sum(1 for r in val_rows if r["eval_group"] == g) for g in EVAL_GROUPS},
        "val_fine_group_counts": {g: sum(1 for r in val_rows if r["fine_group"] == g) for g in FINE_GROUPS},
        "think_pct": round(100.0 * sum(1 for r in manifest_rows if r["has_think"]) / max(1, n_total), 2),
        "temp0_pct": round(100.0 * sum(1 for r in manifest_rows if r["temperature"] == 0.0) / max(1, n_total), 2),
        "avg_assistant_tokens_per_seq": round(
            sum(r["assistant_tokens"] for r in manifest_rows) / max(1, n_total), 1
        ),
        "tokenizer_backend": tok.backend,
    }
    meta_path.write_text(json.dumps(meta_summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[DONE in {time.time() - t0:.1f}s] On-policy v7 dataset written to {out_dir}\n"
        f"  tokens_v7.bin:            {tokens_arr.shape} ({tokens_arr.size:,} tokens, {tokens_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  train / val split:        {n_train_total} train / {n_val_total} held-out val\n"
        f"  eval_group counts:        {meta_summary['eval_group_counts']}\n"
        f"  val eval_group counts:    {meta_summary['val_eval_group_counts']}\n"
        f"  [THINK] / temp=0.0 share: {meta_summary['think_pct']:.1f}% think | {meta_summary['temp0_pct']:.1f}% greedy\n"
        f"  avg assistant tok/seq:    {meta_summary['avg_assistant_tokens_per_seq']:.1f} / {seq_len}\n"
        f"  manifest:                 {manifest_path}\n"
        f"  meta:                     {meta_path}",
        flush=True,
    )
    return meta_summary


# ---------------------------------------------------------------------------
# Self-Test (Prompt Distribution, Zero-Contamination, Tekken v15 & CHTK0001)
# ---------------------------------------------------------------------------

class _MockTekkenTokenizer:
    """Zero-file fallback tokenizer for offline self-test when tekken.json is absent."""

    vocab_size = 262144
    backend = "mock"
    special_str_to_id = {
        "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4,
        "[THINK]": 34, "[/THINK]": 35, "[MODEL_SETTINGS]": 36, "[/MODEL_SETTINGS]": 37,
    }

    def encode(self, text: str) -> list[int]:
        return [1000 + b for b in text.encode("utf-8")]


def cmd_self_test(args: argparse.Namespace) -> None:
    import tempfile

    print("Running gen_onpolicy_v7.py self-test...")

    # 1. Verify exact 75% EN 10-category + 25% Multilingual allocation at N=1200
    tasks = build_rollout_tasks(num_seqs=1200, val_ratio=0.05, seed=202607)
    assert len(tasks) == 1200
    en_cnt = sum(1 for t in tasks if t.language == "en")
    fr_cnt = sum(1 for t in tasks if t.language == "fr")
    pt_cnt = sum(1 for t in tasks if t.language == "pt")
    es_de_cnt = sum(1 for t in tasks if t.language in ("es", "de"))
    ja_cnt = sum(1 for t in tasks if t.language == "ja")
    assert en_cnt == 900, f"Expected 900 EN (75%), got {en_cnt}"
    assert fr_cnt == 120, f"Expected 120 FR (10%), got {fr_cnt}"
    assert pt_cnt == 60, f"Expected 60 PT (5%), got {pt_cnt}"
    assert es_de_cnt == 60, f"Expected 60 ES+DE (5%), got {es_de_cnt}"
    assert ja_cnt == 60, f"Expected 60 JA (5%), got {ja_cnt}"

    # Verify 50% low / 50% none and 60% temp=0.0 / 40% temp=0.7
    low_pct = 100.0 * sum(1 for t in tasks if t.reasoning_effort == "low") / len(tasks)
    t0_pct = 100.0 * sum(1 for t in tasks if t.temperature == 0.0) / len(tasks)
    assert abs(low_pct - 50.0) < 1.0, f"Expected 50% low effort, got {low_pct:.1f}%"
    assert abs(t0_pct - 60.0) < 1.0, f"Expected 60% temp=0.0, got {t0_pct:.1f}%"

    # Verify prompt uniqueness & zero benchmark contamination against eval_suite.py signatures
    prompts = [t.prompt for t in tasks]
    assert len(set(prompts)) == len(prompts), "Duplicate prompts generated!"
    banned_eval_substrings = (
        "merge_intervals", "Ana is twice as old as Ben", "Spark Bench",
        "talking fox", "Marta Ruiz", "suspension bridges", "oceanic currents",
    )
    for p in prompts:
        for bad in banned_eval_substrings:
            assert bad not in p, f"Benchmark contamination detected ({bad!r}) in prompt: {p[:120]}"
    print(
        f"  [PASS] 1,200 unique prompts: EN={en_cnt} (75%), FR={fr_cnt} (10%), PT={pt_cnt} (5%), "
        f"ES+DE={es_de_cnt} (5%), JA={ja_cnt} (5%) | effort_low={low_pct:.1f}%, temp0={t0_pct:.1f}% | zero contamination"
    )

    # 2. Verify Tekken v15 chat transcript encoding + CHTK0001 + manifest roundtrip
    tk_path = args.tekken_json
    if tk_path is None:
        cand = Path(__file__).resolve().parents[2] / "meta" / "tekken.json"
        if cand.is_file():
            tk_path = cand
    tok: Any = TekkenV15Tokenizer(tk_path) if (tk_path is not None and tk_path.is_file()) else _MockTekkenTokenizer()

    ids_think, plen = encode_v15_rollout(
        tok, "Test prompt é è ç 日本語", "Final answer.", "Let me verify step by step.", "low"
    )
    assert ids_think[0] == 1
    assert 36 in ids_think and 37 in ids_think, "Missing [MODEL_SETTINGS] tokens for effort=low!"
    assert 34 in ids_think and 35 in ids_think, "Missing [THINK]/[/THINK] tokens!"
    assert ids_think[-1] == 2
    assert ids_think[plen - 1] == 4 and ids_think[plen] == 34

    ids_direct, plen_d = encode_v15_rollout(tok, "Direct prompt", "Direct answer.", "", "none")
    assert 36 not in ids_direct and 34 not in ids_direct
    assert ids_direct[0] == 1 and ids_direct[plen_d - 1] == 4 and ids_direct[-1] == 2
    print(f"  [PASS] Exact Tekken v15 transcript encoding ([MODEL_SETTINGS] + [THINK]/[/THINK], backend={tok.backend})")

    # 3. End-to-end synthetic packing + CHTK0001 + manifest JSONL check
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mini_tasks = build_rollout_tasks(num_seqs=60, val_ratio=0.10, seed=7)
        synth_recs = []
        for t in mini_tasks:
            synth_recs.append({
                **asdict(t),
                "reasoning_content": ("Step 1: analyze requirements. Step 2: check edge cases. " * 6)
                if t.reasoning_effort == "low" else "",
                "content": f"Detailed on-policy response for {t.domain} ({t.language}) é è ç ã õ ñ ü ß 日本語. " * 18,
            })
        meta = build_tokens_and_manifest(synth_recs, tok, num_seqs=60, seq_len=128, out_dir=tmp, seed=7)
        arr, hdr = read_tokens_bin(tmp / "tokens_v7.bin")
        assert arr.shape == (60, 128) and hdr["num_seqs"] == 60 and hdr["seq_len"] == 128
        mlines = (tmp / "tokens_v7.manifest.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(mlines) == 60
        first_m = json.loads(mlines[0])
        assert set(("seq_idx", "split", "domain", "eval_group", "fine_group", "language", "has_think")).issubset(first_m)
        assert meta["num_train_seqs"] + meta["num_val_seqs"] == 60
    print("  [PASS] CHTK0001 tokens_v7.bin + tokens_v7.manifest.jsonl + tokens_v7.meta.json roundtrip")
    print("ALL SELF-TESTS PASSED!")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fast On-Policy Multi-Domain Rollout Generator for spark.cu v7 EAGLE-3 + HASS"
    )
    ap.add_argument("--self-test", action="store_true", help="Run self-tests (prompt distribution, Tekken v15, CHTK0001)")
    ap.add_argument("--offline-from-jsonl", type=Path, default=None, help="Skip HTTP server and tokenize/pack existing rollouts_v7.jsonl")

    # Server / rollout controls
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1", help="spark.cu OpenAI API base URL")
    ap.add_argument("--model", type=str, default="nemochonk", help="Model name sent to /v1/chat/completions")
    ap.add_argument("--api-key", type=str, default=os.environ.get("SPARK_API_KEY", ""), help="Optional Bearer API key")
    ap.add_argument("--concurrency", type=int, default=16, help="Concurrent HTTP requests (default C=16 on Spark)")
    ap.add_argument("--max-tokens", type=int, default=560, help="Max completion tokens per rollout (default 560 for seq_len=512)")
    ap.add_argument("--timeout", type=float, default=240.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--retries", type=int, default=4, help="Retries per failed request")
    ap.add_argument("--resume", action="store_true", help="Resume from existing rollouts_v7.jsonl cache")
    ap.add_argument("--log-every", type=int, default=16, help="Progress print interval (requests)")

    # Dataset / tokenization controls
    ap.add_argument("--tekken-json", type=Path, default=None, help="Path to Mistral Tekken v15 tekken.json")
    ap.add_argument("--out-dir", type=Path, default=Path("eagle3_v7_data"), help="Output directory for tokens_v7.bin & manifest")
    ap.add_argument("--num-seqs", type=int, default=1200, help="Total sequences to generate (default 1200 x 512 = 614,400 tokens)")
    ap.add_argument("--seq-len", type=int, default=512, help="Tokens per sequence (default 512)")
    ap.add_argument("--val-ratio", type=float, default=0.05, help="Stratified held-out validation ratio (default 0.05 = 60 seqs)")
    ap.add_argument("--seed", type=int, default=202607)

    args = ap.parse_args()
    if args.self_test:
        cmd_self_test(args)
        return

    if args.tekken_json is None or not args.tekken_json.is_file():
        ap.error("--tekken-json pointing to a valid tekken.json is required (or pass --self-test)")

    tok = TekkenV15Tokenizer(args.tekken_json)
    print(f"Loaded Tekken v15 tokenizer ({tok.vocab_size:,} vocab, backend={tok.backend})", flush=True)

    if args.offline_from_jsonl is not None:
        if not args.offline_from_jsonl.is_file():
            ap.error(f"--offline-from-jsonl not found: {args.offline_from_jsonl}")
        records: list[dict[str, Any]] = []
        with open(args.offline_from_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        print(f"Loaded {len(records):,} rollouts from {args.offline_from_jsonl}", flush=True)
    else:
        tasks = build_rollout_tasks(num_seqs=args.num_seqs, val_ratio=args.val_ratio, seed=args.seed)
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
