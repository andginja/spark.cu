#!/usr/bin/env python3
"""
Golden Reference & Verification Suite for spark.cu Pixtral Vision Tower
(mistralai/NemoChonk-Nano-95B-A7B-Preview — 276 BF16 vision tensors).

Modes:
  1. Generate deterministic synthetic test PNGs (zero external deps):
       python3 tests/test_vision_golden.py --gen-only /tmp/vision_test

  2. Run exact PyTorch Pixtral Vision reference on real checkpoint tensors & dump golden:
       python3 tests/test_vision_golden.py \
         --model-dir /path/to/nemochonk/models/NemoChonk-Nano-95B-A7B-Blackfrost-Derisked \
         --out-dir   /path/to/nemochonk/golden_vision \
         --device    cpu

  3. Compare CUDA BF16 output against golden BF16 output:
       python3 tests/test_vision_golden.py \
         --compare /path/to/nemochonk/golden_vision/vision_golden_embeds.bin \
                   /tmp/cuda_vision_embeds.bin
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import struct
import sys
import zlib
from pathlib import Path
from typing import List, Tuple

# Exact CLIP / Pixtral constants from mistral_common/tokens/tokenizers/image.py
DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
DATASET_STD = (0.26862954, 0.26130258, 0.27577711)


# =============================================================================
# Zero-dependency PNG encoder (RGB & RGBA) + Deterministic Synthetic Test Images
# =============================================================================

def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png(width: int, height: int, pixels: bytes, channels: int = 3) -> bytes:
    """Encode raw row-major RGB (channels=3) or RGBA (channels=4) bytes as a valid PNG."""
    assert channels in (3, 4)
    assert len(pixels) == width * height * channels
    color_type = 2 if channels == 3 else 6
    stride = width * channels
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0 (None)
        raw.extend(pixels[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def make_synthetic_shapes_rgb(width: int = 336, height: int = 224) -> bytes:
    """
    Deterministic high-contrast geometric pattern (RGB):
      - Navy-to-slate gradient background
      - Bright red filled rectangle (top-left)
      - Bright green filled circle (center)
      - Bright yellow filled triangle (bottom-right)
      - Black/white checkerboard (top-right)
      - Cyan/magenta diagonal stripes (bottom-left)
    """
    buf = bytearray(width * height * 3)
    cx, cy = width * 0.5, height * 0.5
    rad2 = (min(width, height) * 0.22) ** 2

    for y in range(height):
        for x in range(width):
            # Subtle navy-slate gradient background
            r = int(18 + 30 * (x / max(width - 1, 1)))
            g = int(24 + 40 * (y / max(height - 1, 1)))
            b = int(52 + 60 * (x / max(width - 1, 1)))

            # Top-left bright red rectangle
            if int(0.06 * width) <= x < int(0.32 * width) and int(0.08 * height) <= y < int(0.42 * height):
                r, g, b = 235, 35, 45

            # Top-right black/white checkerboard (14px cells)
            elif x >= int(0.66 * width) and y < int(0.42 * height):
                chk = ((x // 14) + (y // 14)) & 1
                r, g, b = (248, 248, 248) if chk else (12, 12, 12)

            # Bottom-left cyan/magenta diagonal stripes
            elif x < int(0.36 * width) and y >= int(0.58 * height):
                stripe = ((x + y) // 10) & 1
                r, g, b = (0, 220, 235) if stripe else (215, 30, 195)

            # Bottom-right yellow triangle
            elif x >= int(0.62 * width) and y >= int(0.56 * height):
                tx = (x - 0.62 * width) / (0.32 * width)
                ty = (y - 0.56 * height) / (0.36 * height)
                if 0.0 <= ty <= 1.0 and abs(tx - 0.5) <= 0.5 * ty:
                    r, g, b = 250, 215, 20

            # Center bright green circle (drawn on top)
            dx = x - cx
            dy = y - cy
            if dx * dx + dy * dy <= rad2:
                r, g, b = 30, 210, 75

            idx = (y * width + x) * 3
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b

    return bytes(buf)


def make_synthetic_rgba_test(width: int = 56, height: int = 56) -> bytes:
    """Deterministic RGBA image with transparent (alpha=0), semi-transparent (alpha=128), and opaque pixels."""
    buf = bytearray(width * height * 4)
    for y in range(height):
        for x in range(width):
            idx = (y * width + x) * 4
            if x < width // 3:
                # Fully transparent red -> must composite over white to (255, 255, 255)
                buf[idx : idx + 4] = bytes((255, 0, 0, 0))
            elif x < (2 * width) // 3:
                # Semi-transparent pure blue (0, 0, 255, 128) over white -> ~(127, 127, 255)
                buf[idx : idx + 4] = bytes((0, 0, 255, 128))
            else:
                # Opaque orange
                buf[idx : idx + 4] = bytes((240, 120, 20, 255))
    return bytes(buf)


# =============================================================================
# Exact Pixtral Grid & Placeholder Tokens (mistral_common/tokens/tokenizers/image.py)
# =============================================================================

def compute_pixtral_grid(
    src_w: int,
    src_h: int,
    patch_size: int = 14,
    spatial_merge_size: int = 2,
    max_image_size: int = 1540,
) -> dict:
    w, h = max(src_w, 1), max(src_h, 1)
    ratio = max(h / max_image_size, w / max_image_size)
    if ratio > 1.0:
        w = max(round(w / ratio), 1)
        h = max(round(h / ratio), 1)
    block = patch_size * spatial_merge_size
    grid_w = (w - 1) // block + 1
    grid_h = (h - 1) // block + 1
    patch_w = grid_w * spatial_merge_size
    patch_h = grid_h * spatial_merge_size
    return {
        "src_w": src_w,
        "src_h": src_h,
        "grid_w": grid_w,
        "grid_h": grid_h,
        "patch_w": patch_w,
        "patch_h": patch_h,
        "resized_w": patch_w * patch_size,
        "resized_h": patch_h * patch_size,
        "n_tokens": grid_w * grid_h,
        "n_patches": patch_w * patch_h,
    }


def build_placeholder_tokens(
    grid_h: int,
    grid_w: int,
    img_id: int = 10,
    break_id: int = 12,
    end_id: int = 13,
) -> List[int]:
    toks: List[int] = []
    for r in range(grid_h):
        toks.extend([img_id] * grid_w)
        toks.append(break_id if r + 1 < grid_h else end_id)
    return toks


# =============================================================================
# Exact Pure-PyTorch Pixtral Vision Reference Forward Pass
# Matches pixtral.py + mistral_large5/nvidia/model.py + mistral_common 100%
# =============================================================================

def run_pytorch_golden(model_dir: Path, out_dir: Path, device_str: str, img_w: int, img_h: int) -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    out_dir.mkdir(parents=True, exist_ok=True)
    params = json.loads((model_dir / "params.json").read_text())
    ve = params["vision_encoder"]
    text_dim = int(params["dim"])
    norm_eps = float(params.get("norm_eps", 1e-5))

    hidden_size = int(ve["hidden_size"])
    num_layers = int(ve["num_hidden_layers"])
    num_heads = int(ve["num_attention_heads"])
    head_dim = hidden_size // num_heads
    patch_size = int(ve["patch_size"])
    merge_size = int(ve["spatial_merge_size"])
    max_image_size = int(ve["max_image_size"])
    rope_theta = float(ve["rope_theta"])
    use_pre_proj_norm = bool(ve.get("add_pre_mm_projector_layer_norm", True))
    use_gelu_tanh = bool(ve.get("projector_gelu_tanh_approximate", True))
    img_id = int(ve["image_token_id"])
    break_id = int(ve["image_break_token_id"])
    end_id = int(ve["image_end_token_id"])

    # 1. Generate and save deterministic PNG
    rgb_bytes = make_synthetic_shapes_rgb(img_w, img_h)
    png_bytes = encode_png(img_w, img_h, rgb_bytes, channels=3)
    png_path = out_dir / "test_image.png"
    png_path.write_bytes(png_bytes)
    data_uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    (out_dir / "test_image_data_uri.txt").write_text(data_uri)

    # 2. Preprocess image matching mistral_common/tokens/tokenizers/image.py
    grid = compute_pixtral_grid(img_w, img_h, patch_size, merge_size, max_image_size)
    placeholder_tokens = build_placeholder_tokens(grid["grid_h"], grid["grid_w"], img_id, break_id, end_id)

    arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(img_h, img_w, 3).astype(np.float32)
    if (grid["resized_w"], grid["resized_h"]) != (img_w, img_h):
        try:
            import cv2
            arr = cv2.resize(arr, (grid["resized_w"], grid["resized_h"]), interpolation=cv2.INTER_AREA)
        except ImportError:
            t_in = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            arr = F.interpolate(t_in, size=(grid["resized_h"], grid["resized_w"]), mode="area")[0].permute(1, 2, 0).numpy()

    mean = np.asarray(DATASET_MEAN, dtype=np.float32)
    std = np.asarray(DATASET_STD, dtype=np.float32)
    arr_norm = (arr / np.float32(255.0) - mean) / std  # [H, W, 3] FP32
    chw_norm = np.transpose(arr_norm, (2, 0, 1)).copy()  # [3, H, W] FP32

    # 3. Locate and load only the 276 vision tensors via index
    idx_path = model_dir / "consolidated.safetensors.index.json"
    weight_map = json.loads(idx_path.read_text())["weight_map"]
    vision_keys = sorted(
        k for k in weight_map
        if k.startswith(("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter."))
    )
    print(f"[golden] Found {len(vision_keys)} vision tensors in index")
    assert len(vision_keys) == 276, f"Expected 276 vision tensors, got {len(vision_keys)}"

    device = torch.device(device_str)
    shards_needed = sorted({weight_map[k] for k in vision_keys})
    weights = {}
    for shard_name in shards_needed:
        with safe_open(str(model_dir / shard_name), framework="pt", device=str(device)) as f:
            for k in vision_keys:
                if weight_map[k] == shard_name:
                    weights[k] = f.get_tensor(k)

    def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = norm_eps) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * inv_rms * w.float()).to(torch.bfloat16)

    def precompute_freqs_cis_2d(h_p: int, w_p: int, dim: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
        # Exact match to pixtral.py:precompute_freqs_cis_2d
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32)[: dim // 2] / dim))
        h_idx = torch.arange(h_p, device=device, dtype=torch.float32)
        w_idx = torch.arange(w_p, device=device, dtype=torch.float32)
        freqs_h = torch.outer(h_idx, freqs[0::2])  # [H_p, dim//4] (even freq indices)
        freqs_w = torch.outer(w_idx, freqs[1::2])  # [W_p, dim//4] (odd  freq indices)
        # Broadcast to [H_p, W_p, dim//2] -> [H_p * W_p, dim//2]
        fh = freqs_h[:, None, :].expand(h_p, w_p, -1)
        fw = freqs_w[None, :, :].expand(h_p, w_p, -1)
        angles = torch.cat([fh, fw], dim=-1).reshape(h_p * w_p, dim // 2)
        return torch.cos(angles), torch.sin(angles)

    def apply_rope_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [N, H, D] BF16 -> interleaved pairs (2j, 2j+1)
        xf = x.float().reshape(x.shape[0], x.shape[1], x.shape[2] // 2, 2)
        x0, x1 = xf[..., 0], xf[..., 1]
        c = cos[:, None, :]
        s = sin[:, None, :]
        out0 = x0 * c - x1 * s
        out1 = x0 * s + x1 * c
        return torch.stack([out0, out1], dim=-1).reshape_as(x).to(torch.bfloat16)

    stage_norms = {}

    with torch.no_grad():
        # 4. Patch Conv2d (stride=14, no bias) -> [N_patches, 2048] BF16
        img_t = torch.from_numpy(chw_norm).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        x = F.conv2d(img_t, weights["vision_encoder.patch_conv.weight"], stride=patch_size)
        # [1, 2048, H_p, W_p] -> [H_p * W_p, 2048]
        assert x.shape[2] == grid["patch_h"] and x.shape[3] == grid["patch_w"]
        x = x[0].permute(1, 2, 0).reshape(-1, hidden_size).contiguous()
        stage_norms["post_patch_conv"] = float(x.float().norm().item())

        # 5. ln_pre RMSNorm
        x = rms_norm(x, weights["vision_encoder.ln_pre.weight"])
        stage_norms["post_ln_pre"] = float(x.float().norm().item())

        # 6. 2D RoPE cos/sin
        cos, sin = precompute_freqs_cis_2d(grid["patch_h"], grid["patch_w"], head_dim, rope_theta)
        scale = 1.0 / math.sqrt(head_dim)

        # 7. 30-layer Bidirectional ViT
        for l in range(num_layers):
            p = f"vision_encoder.transformer.layers.{l}."
            xn = rms_norm(x, weights[p + "attention_norm.weight"])
            q = F.linear(xn, weights[p + "attention.wq.weight"]).view(-1, num_heads, head_dim)
            k = F.linear(xn, weights[p + "attention.wk.weight"]).view(-1, num_heads, head_dim)
            v = F.linear(xn, weights[p + "attention.wv.weight"]).view(-1, num_heads, head_dim)

            q = apply_rope_2d(q, cos, sin)
            k = apply_rope_2d(k, cos, sin)

            # Full bidirectional multi-head attention (FP32 softmax)
            qf = q.permute(1, 0, 2).float()  # [H, N, D]
            kf = k.permute(1, 0, 2).float()
            vf = v.permute(1, 0, 2).float()
            attn_scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
            attn_probs = torch.softmax(attn_scores, dim=-1)
            attn_out = torch.matmul(attn_probs, vf).permute(1, 0, 2).reshape(-1, hidden_size).to(torch.bfloat16)

            x = (x.float() + F.linear(attn_out, weights[p + "attention.wo.weight"]).float()).to(torch.bfloat16)

            hn = rms_norm(x, weights[p + "ffn_norm.weight"])
            gate = F.linear(hn, weights[p + "feed_forward.w1.weight"])
            up = F.linear(hn, weights[p + "feed_forward.w3.weight"])
            mid = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
            x = (x.float() + F.linear(mid, weights[p + "feed_forward.w2.weight"]).float()).to(torch.bfloat16)

            if l in (0, 14, num_layers - 1):
                stage_norms[f"post_layer_{l}"] = float(x.float().norm().item())

        # 8. Pre-projector RMSNorm (BEFORE PatchMerger!)
        if use_pre_proj_norm:
            x = rms_norm(x, weights["pre_mm_projector_norm.weight"])
            stage_norms["post_pre_mm_projector_norm"] = float(x.float().norm().item())

        # 9. Channel-major 2x2 Spatial PatchMerger (pixtral.py:1513-1518)
        # x: [H_p * W_p, D] -> [D, H_p, W_p] -> Unfold(2, stride=2) -> [grid_h*grid_w, D*4]
        x_d_hw = x.view(grid["patch_h"], grid["patch_w"], hidden_size).permute(2, 0, 1).unsqueeze(0)
        unfolded = F.unfold(x_d_hw, kernel_size=merge_size, stride=merge_size)[0].transpose(0, 1).contiguous()
        assert unfolded.shape == (grid["n_tokens"], hidden_size * merge_size * merge_size)
        merged = F.linear(unfolded, weights["patch_merger.merging_layer.weight"])
        stage_norms["post_patch_merger"] = float(merged.float().norm().item())

        # 10. VisionLanguageAdapter (2048 -> 3072 -> GELU_tanh -> 3072, no bias)
        z = F.linear(merged, weights["vision_language_adapter.w_in.weight"])
        z = F.gelu(z.float(), approximate="tanh" if use_gelu_tanh else "none").to(torch.bfloat16)
        embeds = F.linear(z, weights["vision_language_adapter.w_out.weight"]).contiguous()
        assert embeds.shape == (grid["n_tokens"], text_dim)
        stage_norms["final_embeds"] = float(embeds.float().norm().item())

    # 11. Save golden binaries & metadata
    embeds_bf16_u16 = embeds.cpu().view(torch.uint16).numpy()
    embeds_f32 = embeds.cpu().float().numpy()

    bf16_path = out_dir / "vision_golden_embeds.bin"
    f32_path = out_dir / "vision_golden_embeds_f32.bin"
    embeds_bf16_u16.tofile(bf16_path)
    embeds_f32.tofile(f32_path)

    meta = {
        "png_sha256": hashlib.sha256(png_bytes).hexdigest(),
        "grid": grid,
        "text_hidden_size": text_dim,
        "n_tokens": grid["n_tokens"],
        "placeholder_tokens": placeholder_tokens,
        "placeholder_count": len(placeholder_tokens),
        "stage_l2_norms": stage_norms,
        "first_16_values": [float(v) for v in embeds_f32.reshape(-1)[:16]],
        "token0_l2": float(np.linalg.norm(embeds_f32[0])),
        "token_last_l2": float(np.linalg.norm(embeds_f32[-1])),
    }
    meta_path = out_dir / "vision_golden_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(f"[golden] Saved PNG:    {png_path} ({len(png_bytes):,} bytes)")
    print(f"[golden] Saved BF16:   {bf16_path} shape={list(embeds.shape)} ({bf16_path.stat().st_size:,} bytes)")
    print(f"[golden] Saved Meta:   {meta_path}")
    print(f"[golden] Stage L2 norms: {json.dumps(stage_norms, indent=2)}")
    print(f"[golden] First 8 values: {meta['first_16_values'][:8]}")


def bf16_bytes_to_f32(raw: bytes):
    """Decode raw little-endian uint16 BF16 buffer to float32 numpy array (or Python list)."""
    import numpy as np
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def compare_bf16_files(golden_path: Path, test_path: Path, min_cos: float, hidden: int = 3072) -> int:
    import numpy as np

    g = bf16_bytes_to_f32(golden_path.read_bytes())
    t = bf16_bytes_to_f32(test_path.read_bytes())
    if g.shape != t.shape:
        print(f"FAIL: shape mismatch golden={g.shape} vs test={t.shape}")
        return 1
    if not np.all(np.isfinite(t)):
        print("FAIL: non-finite values (NaN/Inf) found in test output!")
        return 1

    dot = float(np.dot(g.astype(np.float64), t.astype(np.float64)))
    ng = float(np.linalg.norm(g.astype(np.float64)))
    nt = float(np.linalg.norm(t.astype(np.float64)))
    global_cos = dot / max(ng * nt, 1e-12)

    diff = np.abs(g - t)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())

    g2 = g.reshape(-1, hidden).astype(np.float64)
    t2 = t.reshape(-1, hidden).astype(np.float64)
    tok_dots = np.sum(g2 * t2, axis=1)
    tok_norms = np.linalg.norm(g2, axis=1) * np.linalg.norm(t2, axis=1)
    tok_cos = tok_dots / np.maximum(tok_norms, 1e-12)

    print(f"[compare] Elements:       {g.size:,} ({g2.shape[0]} tokens x {hidden})")
    print(f"[compare] Global cosine:  {global_cos:.6f}")
    print(f"[compare] Per-token cos:  min={tok_cos.min():.6f}, mean={tok_cos.mean():.6f}")
    print(f"[compare] Abs error:      mean={mean_abs:.6f}, max={max_abs:.6f}")
    print(f"[compare] L2 norm:        golden={ng:.4f}, test={nt:.4f}")

    if global_cos >= min_cos and tok_cos.min() >= min_cos - 0.002:
        print(f"PASS: cosine {global_cos:.6f} >= {min_cos:.6f}")
        return 0
    print(f"FAIL: cosine {global_cos:.6f} < {min_cos:.6f}")
    return 1


def gen_only(out_dir: Path, img_w: int, img_h: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Exact 28-aligned test PNG (336x224 -> 12x8 = 96 tokens)
    rgb_bytes = make_synthetic_shapes_rgb(img_w, img_h)
    png_bytes = encode_png(img_w, img_h, rgb_bytes, channels=3)
    (out_dir / "test_image.png").write_bytes(png_bytes)
    (out_dir / "test_image_data_uri.txt").write_text(
        "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    )

    # 2. Non-28-aligned resize test PNG (400x275 -> 15x10 = 150 tokens, 420x280)
    rgb_resize = make_synthetic_shapes_rgb(400, 275)
    (out_dir / "test_image_resize.png").write_bytes(encode_png(400, 275, rgb_resize, channels=3))

    # 3. RGBA alpha-over-white test PNG (56x56 -> 2x2 = 4 tokens)
    rgba_bytes = make_synthetic_rgba_test(56, 56)
    (out_dir / "test_image_rgba.png").write_bytes(encode_png(56, 56, rgba_bytes, channels=4))

    grid = compute_pixtral_grid(img_w, img_h)
    toks = build_placeholder_tokens(grid["grid_h"], grid["grid_w"])
    meta = {
        "png_sha256": hashlib.sha256(png_bytes).hexdigest(),
        "grid": grid,
        "placeholder_tokens": toks,
        "placeholder_count": len(toks),
    }
    (out_dir / "test_image_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[gen-only] Wrote synthetic PNGs + metadata to {out_dir}")
    print(f"[gen-only] Primary PNG: {img_w}x{img_h} -> grid {grid['grid_h']}x{grid['grid_w']} ({grid['n_tokens']} [IMG] tokens, {len(toks)} total placeholders)")


def main() -> int:
    ap = argparse.ArgumentParser(description="spark.cu Pixtral Vision Golden Generator & Verifier")
    ap.add_argument("--gen-only", type=Path, default=None, help="Generate synthetic test PNGs only (no torch needed)")
    ap.add_argument("--model-dir", type=Path, default=None, help="NemoChonk checkpoint directory")
    ap.add_argument("--out-dir", type=Path, default=Path("golden_vision"), help="Output directory for golden dumps")
    ap.add_argument("--device", type=str, default="cpu", help="PyTorch device (cpu or cuda)")
    ap.add_argument("--width", type=int, default=336, help="Synthetic image width (default 336)")
    ap.add_argument("--height", type=int, default=224, help="Synthetic image height (default 224)")
    ap.add_argument("--compare", nargs=2, metavar=("GOLDEN_BIN", "TEST_BIN"), default=None,
                    help="Compare two raw BF16 embedding files")
    ap.add_argument("--min-cos", type=float, default=0.999, help="Minimum cosine similarity threshold")
    args = ap.parse_args()

    if args.compare:
        return compare_bf16_files(Path(args.compare[0]), Path(args.compare[1]), args.min_cos)
    if args.gen_only is not None:
        gen_only(args.gen_only, args.width, args.height)
        return 0
    if args.model_dir is not None:
        run_pytorch_golden(args.model_dir, args.out_dir, args.device, args.width, args.height)
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
