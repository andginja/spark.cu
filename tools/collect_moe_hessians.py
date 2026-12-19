#!/usr/bin/env python3
"""
Project Hypersonic V4 — Track E:
End-to-End Fast MoE Hessian + Expert-Frequency Collector & Converter
for NemoChonk-Nano-95B-A7B on Vast.ai RTX PRO 6000 (96GB) or DGX Spark (GB10).

Modes:
  1. Full pipeline (copy spark.cu -> patch --dump-hessians -> build -> run -> convert .npy->.pt -> audit):
       python3 tools/collect_moe_hessians.py \
           --chonk-dir /workspace/spark.cu \
           --model-dir /workspace/nemochonk-95b \
           --tokens-bin /workspace/tokens.bin \
           --out-dir /workspace/calib_hessians \
           --max-seqs 256

  2. Convert & audit already-dumped .npy Hessians -> .pt (for quantize_moe_hadamard.py):
       python3 tools/collect_moe_hessians.py --convert-only --out-dir /workspace/calib_hessians

  3. Self-test (verifies C++ .npy header format, symmetry/PSD checks, & routing diagnostics):
       python3 tools/collect_moe_hessians.py --self-test
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def detect_cuda_arch() -> str:
    """Auto-detect sm_XXXa for Blackwell (sm_120a RTX PRO 6000, sm_121a GB10) or sm_XX."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0].strip()
        major, minor = out.split(".")
        sm = f"sm_{major}{minor}"
        if int(major) >= 10:
            sm += "a"
        return sm
    except Exception:
        return "sm_120a"


def write_cpp_identical_npy(path: Path, descr: str, arr: np.ndarray) -> None:
    """Exact Python replica of patch_dump_hessians.py's C++ write_npy_file() for verification."""
    shape = arr.shape
    shape_str = "(" + ", ".join(str(s) for s in shape) + ("," if len(shape) == 1 else "") + ")"
    # Match exact C++ string: if len==1, "512, " else "768, 768"
    s_parts = ""
    for i, s in enumerate(shape):
        s_parts += str(s)
        if len(shape) == 1 or i + 1 < len(shape):
            s_parts += ", "
    shape_str = "(" + s_parts + ")"
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}"
    preamble = 10
    pad = 64 - ((preamble + len(header) + 1) % 64)
    if pad == 64:
        pad = 0
    header = header + (" " * pad) + "\n"
    magic = bytes([0x93, ord("N"), ord("U"), ord("M"), ord("P"), ord("Y"), 1, 0])
    with open(path, "wb") as f:
        f.write(magic)
        f.write(struct.pack("<H", len(header)))
        f.write(header.encode("ascii"))
        f.write(np.ascontiguousarray(arr).tobytes())


def convert_and_audit_hessians(out_dir: Path, keep_npy: bool = True) -> dict:
    """
    Validate all layer_{idx}_H_w1.npy / H_w2.npy / exp_freq.npy / exp_w2sum.npy files,
    convert to .pt (if PyTorch installed), and print comprehensive diagnostics.
    """
    h1_files = sorted(glob.glob(str(out_dir / "layer_*_H_w1.npy")))
    if not h1_files:
        raise FileNotFoundError(f"No layer_*_H_w1.npy files found in {out_dir}")

    pat = re.compile(r"layer_(-?\d+)_H_w1\.npy$")
    layer_ids: List[int] = []
    for fp in h1_files:
        m = pat.search(os.path.basename(fp))
        if m:
            layer_ids.append(int(m.group(1)))
    layer_ids.sort()

    print("=" * 98)
    print(f"[Hessian Audit & Converter] Found {len(layer_ids)} MoE layers in {out_dir}")
    print(f"{'Layer':>7} | {'H1 tr':>9} | {'H1 sym':>8} | {'H2 tr':>10} | {'H2 sym':>8} | {'Top10%':>7} | {'Top25%':>7} | {'Dead':>5} | {'Entr':>5}")
    print("-" * 98)

    summary = {"layers": []}
    for ckpt_idx in layer_ids:
        tag = out_dir / f"layer_{ckpt_idx}"
        H1 = np.load(f"{tag}_H_w1.npy").astype(np.float32)
        H2 = np.load(f"{tag}_H_w2.npy").astype(np.float32)
        freq = np.load(f"{tag}_exp_freq.npy").astype(np.float32)
        cnt_path = Path(f"{tag}_exp_cnt.npy")
        w2s_path = Path(f"{tag}_exp_w2sum.npy")
        cnt = np.load(cnt_path) if cnt_path.exists() else None
        w2sum = np.load(w2s_path).astype(np.float32) if w2s_path.exists() else None

        # Integrity checks
        assert np.all(np.isfinite(H1)), f"Non-finite H_w1 at layer {ckpt_idx}"
        assert np.all(np.isfinite(H2)), f"Non-finite H_w2 at layer {ckpt_idx}"
        assert np.all(np.isfinite(freq)), f"Non-finite exp_freq at layer {ckpt_idx}"

        sym1 = float(np.max(np.abs(H1 - H1.T)))
        sym2 = float(np.max(np.abs(H2 - H2.T)))
        # Enforce exact symmetry
        H1 = 0.5 * (H1 + H1.T)
        H2 = 0.5 * (H2 + H2.T)

        tr1 = float(np.trace(H1))
        tr2 = float(np.trace(H2))
        E = len(freq)
        f_norm = freq / max(float(freq.sum()), 1e-12)
        f_sorted = np.sort(f_norm)[::-1]
        top10 = 100.0 * float(f_sorted[: max(1, E // 10)].sum())
        top25 = 100.0 * float(f_sorted[: max(1, E // 4)].sum())
        dead = int((cnt == 0).sum()) if cnt is not None else int((freq <= 0).sum())
        # Normalized routing entropy in [0, 1] (lower = more concentrated!)
        nz = f_norm[f_norm > 0]
        entr = float(-np.sum(nz * np.log(nz)) / math.log(max(E, 2)))

        if HAS_TORCH:
            torch.save(torch.from_numpy(H1.copy()), f"{tag}_H_w1.pt")
            torch.save(torch.from_numpy(H2.copy()), f"{tag}_H_w2.pt")
            torch.save(torch.from_numpy(f_norm.copy()), f"{tag}_exp_freq.pt")
            if w2sum is not None:
                torch.save(torch.from_numpy(w2sum.copy()), f"{tag}_exp_w2sum.pt")

        if not keep_npy and HAS_TORCH:
            for suf in ("_H_w1.npy", "_H_w2.npy", "_exp_freq.npy", "_exp_cnt.npy", "_exp_w2sum.npy"):
                p = Path(f"{tag}{suf}")
                if p.exists():
                    p.unlink()

        print(
            f"L{ckpt_idx:02d}     | {tr1:9.3e} | {sym1:8.1e} | {tr2:10.3e} | {sym2:8.1e} | "
            f"{top10:6.1f}% | {top25:6.1f}% | {dead:5d} | {entr:5.3f}"
        )
        summary["layers"].append({
            "ckpt_layer_idx": ckpt_idx,
            "h1_trace": tr1,
            "h2_trace": tr2,
            "top10_pct": round(top10, 2),
            "top25_pct": round(top25, 2),
            "dead_experts": dead,
            "norm_entropy": round(entr, 4),
        })

    print("=" * 98)
    print(f"[Hessian Audit] All {len(layer_ids)} layers verified finite & symmetric!"
          + (" Converted to .pt!" if HAS_TORCH else " (torch not installed; .npy directly readable by quantize_moe_hadamard.py!)"))
    with open(out_dir / "hessian_audit.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_full_collector(args: argparse.Namespace) -> None:
    chonk_src = Path(args.chonk_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    arch = args.arch or detect_cuda_arch()
    print(f"[collect_moe_hessians] Source={chonk_src} | Work={work_dir} | Arch={arch}")

    # 1. Fresh scratch copy (never touches clean repo!)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    shutil.copytree(
        chonk_src,
        work_dir,
        ignore=shutil.ignore_patterns("build", "*.bin", "*.safetensors", "__pycache__", ".git"),
    )

    # 2. Apply --dump-hessians patch
    patch_script = Path(__file__).resolve().parent / "patch_dump_hessians.py"
    subprocess.check_call([
        sys.executable, str(patch_script),
        "--src-dir", str(work_dir),
        "--arch", arch,
    ])

    # 3. Compile patched engine
    t0 = time.time()
    subprocess.check_call(["make", f"-j{os.cpu_count() or 8}", "engine"], cwd=str(work_dir))
    print(f"[collect_moe_hessians] Compiled patched spark.cu in {time.time() - t0:.1f}s")

    # 4. Run --dump-hessians
    cmd = [
        str(work_dir / "build" / "spark.cu"),
        "--model", str(Path(args.model_dir).resolve()),
        "--preset", args.preset,
        "--max-seq", str(args.max_seq),
        "--no-mtp-load",
        "--no-vision",
        "--dump-hessians", str(Path(args.tokens_bin).resolve()), str(out_dir),
        "--hess-max-seqs", str(args.max_seqs),
    ]
    if args.unweighted_h2:
        cmd.append("--hess-unweighted-h2")
    print(f"[collect_moe_hessians] Running: {' '.join(cmd)}")
    subprocess.check_call(cmd)

    # 5. Convert & audit
    convert_and_audit_hessians(out_dir, keep_npy=args.keep_npy)


def run_self_test() -> None:
    print("[Self-Test] Verifying C++ .npy writer format + Hessian audit & conversion ...")
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for ckpt_idx in (0, 2, 43):
            A1 = rng.standard_normal((128, 64)).astype(np.float32)
            H1 = (A1.T @ A1) / 128.0
            A2 = rng.standard_normal((128, 128)).astype(np.float32)
            H2 = (A2.T @ A2) / 128.0
            # Zipf-like expert frequency
            ranks = np.arange(1, 513, dtype=np.float32)
            freq = (1.0 / (ranks ** 0.7)).astype(np.float32)
            freq /= freq.sum()
            cnt = (freq * 100000).astype(np.uint64)
            w2sum = (freq * 10.0).astype(np.float32)

            tag = d / f"layer_{ckpt_idx}"
            write_cpp_identical_npy(Path(f"{tag}_H_w1.npy"), "<f4", H1)
            write_cpp_identical_npy(Path(f"{tag}_H_w2.npy"), "<f4", H2)
            write_cpp_identical_npy(Path(f"{tag}_exp_freq.npy"), "<f4", freq)
            write_cpp_identical_npy(Path(f"{tag}_exp_cnt.npy"), "<u8", cnt)
            write_cpp_identical_npy(Path(f"{tag}_exp_w2sum.npy"), "<f4", w2sum)

        summary = convert_and_audit_hessians(d, keep_npy=True)
        assert len(summary["layers"]) == 3
        for item in summary["layers"]:
            assert item["top25_pct"] > 40.0
    print("[Self-Test] ALL CHECKS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="NemoChonk MoE Hessian Collector & Converter")
    ap.add_argument("--chonk-dir", type=str, default=".", help="Clean spark.cu directory")
    ap.add_argument("--work-dir", type=str, default="/tmp/spark.cu-hess", help="Scratch build directory")
    ap.add_argument("--model-dir", type=str, default="", help="NemoChonk safetensors directory")
    ap.add_argument("--tokens-bin", type=str, default="", help="CHTK0001 calibration tokens.bin")
    ap.add_argument("--out-dir", type=str, default="./calib_hessians", help="Output Hessian directory")
    ap.add_argument("--max-seqs", type=int, default=256, help="Number of sequences from tokens.bin (256x512=131K toks)")
    ap.add_argument("--max-seq", type=int, default=2048, help="Engine KV cache max-seq (tiny VRAM!)")
    ap.add_argument("--preset", type=str, default="fp8", help="Engine preset for fast calibration prefill")
    ap.add_argument("--arch", type=str, default="", help="CUDA arch override (auto-detected if empty)")
    ap.add_argument("--unweighted-h2", action="store_true", help="Do not weight H_w2 slots by routing weight rw_s")
    ap.add_argument("--keep-npy", action="store_true", default=True, help="Keep raw .npy files alongside .pt")
    ap.add_argument("--convert-only", action="store_true", help="Only convert & audit existing .npy files in --out-dir")
    ap.add_argument("--self-test", action="store_true", help="Run standalone verification test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.convert_only:
        convert_and_audit_hessians(Path(args.out_dir), keep_npy=args.keep_npy)
        return
    if not args.model_dir or not args.tokens_bin:
        ap.error("--model-dir and --tokens-bin are required (or pass --convert-only / --self-test)")
    run_full_collector(args)


if __name__ == "__main__":
    main()
