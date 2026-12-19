#!/usr/bin/env python3
"""Zero-waste, bit-exact drop-in checkpoint grafter for EAGLE-3 fine-tuned `mtp_layers.0`.

Creates a clean side-by-side NemoChonk checkpoint directory containing:
  - symlinks to every existing `.safetensors` shard in `--base-dir` (works on BOTH
    stock `NemoChonk-Nano-95B-A7B-Preview` AND `Blackfrost-Derisked`!)
  - symlinks to `params.json` and `tekken.json`
  - `model-eagle3-mtp-patch.safetensors` (copied or symlinked)
  - updated `consolidated.safetensors.index.json` pointing ONLY the patched
    `mtp_*` / `mtp_layers.0.*` keys to `model-eagle3-mtp-patch.safetensors`
  - `eagle3_graft_receipt.json` with SHA-256, verified shapes/dtypes, and provenance

Zero kernel changes required in `spark.cu`, `Hibana`, or `vLLM`.
Never modifies the base checkpoint directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
from pathlib import Path
from typing import Any


def read_safetensors_header(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(hlen).decode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def graft_eagle3_checkpoint(
    base_dir: Path,
    patch_path: Path,
    out_dir: Path,
    symlink_patch: bool = False,
) -> dict[str, Any]:
    base_dir = base_dir.resolve()
    patch_path = patch_path.resolve()
    out_dir = out_dir.resolve()

    if base_dir == out_dir:
        raise ValueError("--out-dir must be distinct from --base-dir (base checkpoint is never modified)")
    if not patch_path.is_file():
        raise FileNotFoundError(f"Patch file not found: {patch_path}")

    idx_path = base_dir / "consolidated.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing consolidated.safetensors.index.json in {base_dir}")

    base_idx = json.loads(idx_path.read_text())
    base_wm: dict[str, str] = base_idx["weight_map"]
    patch_hdr = read_safetensors_header(patch_path)
    patch_meta = patch_hdr.get("__metadata__", {})
    patch_keys = sorted(k for k in patch_hdr if k != "__metadata__")

    if not patch_keys:
        raise ValueError(f"No tensors found in {patch_path}")

    # Strict schema verification against base checkpoint shards
    base_shard_hdrs: dict[str, dict[str, Any]] = {}
    verified: list[dict[str, Any]] = []
    for k in patch_keys:
        if k not in base_wm:
            raise KeyError(f"Patch tensor {k!r} does not exist in base checkpoint index!")
        if not (k.startswith("mtp_") or k.startswith("mtp_layers.0.")):
            raise ValueError(f"Refusing to patch non-MTP tensor {k!r}!")
        bsh = base_wm[k]
        if bsh not in base_shard_hdrs:
            sh_path = base_dir / bsh
            if not sh_path.is_file():
                raise FileNotFoundError(f"Base shard referenced by index not found: {sh_path}")
            base_shard_hdrs[bsh] = read_safetensors_header(sh_path)
        bi = base_shard_hdrs[bsh][k]
        pi = patch_hdr[k]
        if bi["shape"] != pi["shape"]:
            raise ValueError(f"Shape mismatch for {k}: patch={pi['shape']} vs base={bi['shape']}")
        if bi["dtype"] != pi["dtype"]:
            raise ValueError(f"Dtype mismatch for {k}: patch={pi['dtype']} vs base={bi['dtype']}")
        verified.append({"key": k, "dtype": pi["dtype"], "shape": pi["shape"]})

    # Safety check: if a `.weight` was patched and base has a paired `.qscale_weight`,
    # verify the paired `.qscale_weight` was ALSO patched so spark.cu never uses stale scales!
    patch_key_set = set(patch_keys)
    stale_qscales = []
    for k in patch_keys:
        if k.endswith(".weight"):
            qs = k[: -len(".weight")] + ".qscale_weight"
            if qs in base_wm and qs not in patch_key_set:
                stale_qscales.append(qs)
    if stale_qscales:
        raise ValueError(
            f"Patch modifies weights that have paired qscale_weight in base, but patch is missing: {stale_qscales}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    # Symlink all base safetensors shards + params.json + tekken.json
    base_shards = sorted(set(base_wm.values()))
    link_names = list(base_shards) + ["params.json", "tekken.json"]
    for extra in ("graft_receipt.json",):
        if (base_dir / extra).is_file():
            link_names.append(extra)

    patch_name = patch_path.name
    if patch_name in base_shards:
        patch_name = "model-eagle3-mtp-patch.safetensors"

    for fname in link_names:
        src = base_dir / fname
        if not src.exists():
            continue
        dst = out_dir / fname
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src, dst)

    dst_patch = out_dir / patch_name
    if dst_patch.exists() or dst_patch.is_symlink():
        dst_patch.unlink()
    if symlink_patch:
        os.symlink(patch_path, dst_patch)
    else:
        shutil.copyfile(patch_path, dst_patch)

    new_wm = dict(base_wm)
    for k in patch_keys:
        new_wm[k] = patch_name
    new_idx = {
        "metadata": dict(base_idx.get("metadata", {})),
        "weight_map": new_wm,
    }
    (out_dir / "consolidated.safetensors.index.json").write_text(json.dumps(new_idx, indent=2) + "\n")

    sha = sha256_file(dst_patch)
    receipt = {
        "base_dir": str(base_dir),
        "patch_file": patch_name,
        "patch_bytes": dst_patch.stat().st_size,
        "patch_sha256": sha,
        "num_patched_tensors": len(verified),
        "patch_metadata": patch_meta,
        "patched_tensors": verified,
    }
    (out_dir / "eagle3_graft_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    print(
        f"[GRAFTED] {out_dir}\n"
        f"  Base:    {base_dir}\n"
        f"  Patch:   {patch_name} ({dst_patch.stat().st_size / 1e6:.2f} MB, sha256={sha[:16]})\n"
        f"  Tensors: {len(verified)} verified MTP tensors (exact shape & dtype match, fresh qscale_weight!)"
    )
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="Graft EAGLE-3 MTP safetensors patch onto a NemoChonk checkpoint")
    ap.add_argument("--base-dir", type=Path, required=True, help="Base checkpoint (stock or Blackfrost DERISKED)")
    ap.add_argument("--patch", type=Path, required=True, help="Path to model-eagle3-mtp-patch.safetensors")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output grafted checkpoint directory")
    ap.add_argument("--symlink-patch", action="store_true", help="Symlink patch instead of copying it")
    args = ap.parse_args()
    graft_eagle3_checkpoint(args.base_dir, args.patch, args.out_dir, symlink_patch=args.symlink_patch)


if __name__ == "__main__":
    main()
