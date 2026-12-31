#!/usr/bin/env python3
"""DFlash2-v13-DARTree 5L Backbone + 9.85 MiB L2 Beam-3 Refiner Trainer & Fast H200 CHDF0006 Dumper.

Designed specifically for stock `NemoChonk-Nano-95B-A7B-Preview` (`v12-crown` & `v12-lossless`,
100% lossless 0.0000 KL speculative decoding) to push:
  - Thinking-ON  : 113 -> 165–185+ tok/s
  - Thinking-OFF : 157 -> 195–210+ tok/s
  - temp = 1.0   : 120 -> 165+ tok/s

Key v13 Upgrades over `train_dflash3_v12.py`:
  1. Full 5L Warm-Start (`dflash2_v12_softkl32_tlwu_soup75`, NO pruning to 3L!) with exact
     `is_causal`, `sliding_window`, `layer_types`, `no_rope_layers`, `target_layer_ids`,
     and optional `candidate_selector.*` inheritance from `config.json`.
  2. Streak-Weighted Hybrid Divergence over ALL 15 block positions (`pos 0..14`):
       w_k ∝ 0.84^k with 1.8x early boost on pos 0..3, applied to BOTH KL and CE!
       L = 0.55 * FKL_Top64+Tail(p || q) + 0.25 * RKL_Top64(q~ || p~) + 0.20 * CE(y_1, q)
     Implemented as an exact chunked BF16-GEMM / FP32-math `torch.autograd.Function`
     (never materializes [N, 262144] logits!).
  3. Differentiable `WHT16-NVFP4` STE QAT on `fc` + ALL 5 layers + `DSpark` from step 0 (`fc_nv4=1` ready!).
  4. Context Curriculum up to `ctx_len=1536..2048` + 15% Sliding-Window Wraparound Augmentation
     (large RoPE position shift `pos_shift in [2048, 65536]` + left-edge ring-eviction jitter).
  5. Separate Held-Out `Val-Think-ON` and `Val-Think-OFF` metrics (`val_loss`, `val_fkl`, `val_rkl`,
     `val_e_streak`, `val_tree16_acc`), `best_val/` checkpointing, optional early stopping, and
     end-of-stage EMA Soup Grid (`alpha in {0.0, 0.25, 0.50, 0.75, 1.0}`) picking the empirical winner.
  6. Stage 2 `DSpark` (9.85 MiB L2 2L Causal Refiner) + `EVICTSurvivalHead` trained jointly on:
       - Beam 0: Primary spine (65% TF + 35% SS)
       - Beam 1: Explicit Branch-2 (`top-2@pos0`) continuations
       - Beam 2: Explicit Fork-1 (`top-2@pos1`) continuations
  7. Ultra-fast On-H200 `CHDF0006` Dumper (`--dump-chdf0006`):
       - Contiguous `argsort`/`bincount` MoE routing + BF16 TensorCore MXFP4 dequant GEMMs (~5-8x faster!)
       - Exact Triton 3-Householder GDP scan (`tools/triton_gdp_scan.py`)
       - Stores exact Top-64 full-vocab logprobs (`z_k - lse`) for exact Top-64+Tail FKL & Top-64 RKL
       - Supports compact `hidden_dtype=2` (FP8_E4M3 per-tap-vector scaled: 15.8 KiB/tok -> 20M tok = 315 GB!)
         AND legacy `hidden_dtype=1` (BF16 taps, 100% backward compatible).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import signal
import struct
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    from safetensors import safe_open as st_safe_open
    from safetensors.torch import load_file as st_load_file
    from safetensors.torch import save_file as st_save_file

    HAS_SAFETENSORS = True
except ImportError:
    st_safe_open = None
    st_load_file = None
    st_save_file = None
    HAS_SAFETENSORS = False

# Ensure sibling tools/ (e.g. triton_gdp_scan.py) are importable
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)


# ============================================================================
# 1. Constants, Binary Headers & Exact 72-Layer Tap Alignment
# ============================================================================
DF3R_MAGIC = b"DF3R0001"
DF3R_HEADER_FMT = "<8sIIIIIIQQQQ"
DF3R_HEADER_SIZE = struct.calcsize(DF3R_HEADER_FMT)
assert DF3R_HEADER_SIZE == 64

CHDF_MAGIC_V5 = b"CHDF0005"
CHDF_MAGIC_V6 = b"CHDF0006"
CHDF_HDR_FMT = "<8sIIIIIII28s"
CHDF_HDR_SIZE = struct.calcsize(CHDF_HDR_FMT)
assert CHDF_HDR_SIZE == 64

# hidden_dtype codes in CHDF0006 header:
#   1 => BF16 taps [L, 5*D] (<u2) + topk_ids [L, K] (<i4) + topk_vals [L, K] (<f2)
#   2 => FP8_E4M3 taps [L, 5*D] (uint8) + tap_scales [L, 8] (<f2, first 5 valid, 3 pad = 16B aligned)
#        + topk_ids [L, K] (<i4) + topk_vals [L, K] (<f2)
CHDF_DTYPE_BF16 = 1
CHDF_DTYPE_FP8_SCALED = 2
FP8_SCALE_SLOTS = 8  # 8 * 2B = 16B aligned per token (first 5 hold per-tap scales)

TOK_BOS = 1
TOK_EOS = 2
TOK_INST = 3
TOK_EINST = 4
TOK_THINK = 34
TOK_ETHINK = 35

NEMOCHONK_HYBRID_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)
assert len(NEMOCHONK_HYBRID_PATTERN) == 72
DEFAULT_NEMOCHONK_READOUT_TAPS: Tuple[int, ...] = (5, 21, 39, 57, 72)


def compile_nemochonk_blocks(
    pattern: str = NEMOCHONK_HYBRID_PATTERN,
    shortcut_moe_pos1: bool = True,
) -> List[Dict[str, Any]]:
    """Compile exact 44 physical NemoChonk blocks matching `src/config.hpp:185-232`."""
    blocks: List[Dict[str, Any]] = []
    n = len(pattern)
    i = 0
    gdp_slot = 0
    dsa_slot = 0
    moe_slot = 0
    dense_slot = 0
    mixer_idx = 0
    while i < n:
        ch = pattern[i]
        next_is_e = (i + 1 < n) and (pattern[i + 1] == "E")
        b: Dict[str, Any] = {
            "block_idx": len(blocks),
            "ckpt_layer_idx": i,
            "mixer_idx": -1,
            "gdp_slot": -1,
            "dsa_slot": -1,
            "moe_slot": -1,
            "dense_slot": -1,
        }
        if shortcut_moe_pos1 and next_is_e and ch in ("M", "*"):
            if ch == "M":
                b["kind"] = "SHORTCUT_MOE_GDP"
                b["gdp_slot"] = gdp_slot
                gdp_slot += 1
            else:
                b["kind"] = "SHORTCUT_MOE_DSA"
                b["dsa_slot"] = dsa_slot
                dsa_slot += 1
            b["moe_slot"] = moe_slot
            moe_slot += 1
            b["mixer_idx"] = mixer_idx
            mixer_idx += 1
            i += 2
        elif ch == "M":
            b["kind"] = "GDP"
            b["gdp_slot"] = gdp_slot
            gdp_slot += 1
            b["mixer_idx"] = mixer_idx
            mixer_idx += 1
            i += 1
        elif ch == "*":
            b["kind"] = "DSA"
            b["dsa_slot"] = dsa_slot
            dsa_slot += 1
            b["mixer_idx"] = mixer_idx
            mixer_idx += 1
            i += 1
        elif ch == "-":
            b["kind"] = "DENSE_MLP"
            b["dense_slot"] = dense_slot
            dense_slot += 1
            i += 1
        elif ch == "E":
            b["kind"] = "MOE"
            b["moe_slot"] = moe_slot
            moe_slot += 1
            i += 1
        else:
            raise ValueError(f"Unknown hybrid_layer_pattern symbol {ch!r} at index {i}")
        blocks.append(b)
    return blocks


def _compile_mixer_ckpt_indices(pattern: str = NEMOCHONK_HYBRID_PATTERN) -> Tuple[int, ...]:
    return tuple(
        int(b["ckpt_layer_idx"])
        for b in compile_nemochonk_blocks(pattern, shortcut_moe_pos1=True)
        if b["mixer_idx"] >= 0
    )


MIXER_CKPT_INDICES: Tuple[int, ...] = _compile_mixer_ckpt_indices()


def resolve_spark_tap_alignment(
    target_layer_ids: Sequence[int],
    num_target_layers: int = 72,
    tap_mode: str = "readout",
) -> Tuple[bool, List[int]]:
    tids = [int(x) for x in target_layer_ids]
    if len(tids) != 5:
        raise ValueError(f"Expected 5 target_layer_ids, got {tids}")
    tap_by_ckpt = (tap_mode == "readout") or (tids[-1] == num_target_layers)
    resolved: List[int] = []
    for x in tids:
        if tap_by_ckpt:
            resolved.append(int(x))
        else:
            if x >= len(MIXER_CKPT_INDICES):
                resolved.append(num_target_layers)
            else:
                resolved.append(MIXER_CKPT_INDICES[x])
    return tap_by_ckpt, resolved


@dataclass
class DFlashV13Config:
    # Full 5L DFlash2-v13 backbone (NO pruning to 3L!)
    num_hidden_layers: int = 5
    hidden_size: int = 3072
    intermediate_size: int = 6144
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    block_size: int = 16  # Strictly <= 16 so src/model.cu:17254 parses cleanly!
    mask_token_id: int = 999
    vocab_size: int = 262144
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    sliding_window: int = 2048
    all_sliding: bool = True
    is_causal: bool = True  # Inherited from warm-start config.json (soup75 has is_causal=True!)
    num_target_layers: int = 72
    tap_mode: str = "readout"
    target_layer_ids: List[int] = field(default_factory=lambda: list(DEFAULT_NEMOCHONK_READOUT_TAPS))
    no_rope_layers: List[int] = field(default_factory=list)
    layer_types: List[str] = field(default_factory=lambda: ["sliding_attention"] * 5)

    # 9.85 MiB Persisting-L2 Batched-Beam-3 Causal Refiner (exact DSparkL2RefinerV10 match)
    dspark_dim: int = 768
    dspark_layers: int = 2
    dspark_q_heads: int = 6
    dspark_kv_heads: int = 2
    dspark_head_dim: int = 128
    dspark_ff: int = 1536
    dspark_max_slots: int = 24
    dspark_rms_eps: float = 1e-5
    dspark_init_alpha: float = 0.0
    survival_hidden: int = 64

    selector_rank: int = 0
    export_dspark: bool = True

    # WHT16-NVFP4 STE QAT on fc + ALL 5 layers from step 0 (fc_nv4=1 ready!)
    qat_wht16_nvfp4: bool = True
    qat_fc_only: bool = False

    @property
    def num_taps(self) -> int:
        return len(self.target_layer_ids)

    def sync_layer_types(self) -> None:
        if len(self.layer_types) < self.num_hidden_layers:
            self.layer_types = list(self.layer_types) + ["sliding_attention"] * (
                self.num_hidden_layers - len(self.layer_types)
            )
        elif len(self.layer_types) > self.num_hidden_layers:
            self.layer_types = list(self.layer_types[: self.num_hidden_layers])
        self.all_sliding = all(t == "sliding_attention" for t in self.layer_types)

    def inherit_from_config_json(self, src_cfg: Dict[str, Any]) -> None:
        """Inherit exact 5L architecture, `is_causal`, `sliding_window`, taps & `layer_types`."""
        merged = dict(src_cfg)
        if isinstance(src_cfg.get("dflash_config"), dict):
            for k, v in src_cfg["dflash_config"].items():
                merged.setdefault(k, v)

        for key in (
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "conv_kernel_size",
            "conv_group_size",
            "mask_token_id",
            "vocab_size",
            "sliding_window",
            "num_target_layers",
        ):
            if key in merged and merged[key] is not None:
                setattr(self, key, int(merged[key]))

        if "block_size" in merged and merged["block_size"] is not None:
            self.block_size = min(16, max(2, int(merged["block_size"])))
        if "rope_theta" in merged and merged["rope_theta"] is not None:
            self.rope_theta = float(merged["rope_theta"])
        if "rms_norm_eps" in merged and merged["rms_norm_eps"] is not None:
            self.rms_norm_eps = float(merged["rms_norm_eps"])
        if "is_causal" in merged:
            self.is_causal = bool(merged["is_causal"])
        if "tap_mode" in merged and merged["tap_mode"]:
            self.tap_mode = str(merged["tap_mode"])
        if "target_layer_ids" in merged and isinstance(merged["target_layer_ids"], list) and len(merged["target_layer_ids"]) == 5:
            self.target_layer_ids = [int(x) for x in merged["target_layer_ids"]]
        if "no_rope_layers" in merged and isinstance(merged["no_rope_layers"], list):
            self.no_rope_layers = [int(x) for x in merged["no_rope_layers"]]
        if "layer_types" in merged and isinstance(merged["layer_types"], list) and len(merged["layer_types"]) > 0:
            self.layer_types = [str(x) for x in merged["layer_types"]]
        if "selector_rank" in merged and merged["selector_rank"]:
            self.selector_rank = int(merged["selector_rank"])
        self.sync_layer_types()

    def to_config_dict(self) -> Dict[str, Any]:
        self.sync_layer_types()
        dflash_sub: Dict[str, Any] = {
            "block_size": int(self.block_size),
            "mask_token_id": int(self.mask_token_id),
            "target_layer_ids": [int(x) for x in self.target_layer_ids],
            "tap_mode": str(self.tap_mode),
            "conv_kernel_size": int(self.conv_kernel_size),
            "conv_group_size": int(self.conv_group_size),
            "arch": "DFlash2-v13-DARTree" if self.export_dspark else "DFlash2-v13-5L",
        }
        if self.selector_rank > 0:
            dflash_sub["selector_rank"] = int(self.selector_rank)
            dflash_sub["selector_top_k"] = 32
        out: Dict[str, Any] = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "num_hidden_layers": int(self.num_hidden_layers),
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "num_attention_heads": int(self.num_attention_heads),
            "num_key_value_heads": int(self.num_key_value_heads),
            "head_dim": int(self.head_dim),
            "conv_kernel_size": int(self.conv_kernel_size),
            "conv_group_size": int(self.conv_group_size),
            "block_size": int(self.block_size),
            "mask_token_id": int(self.mask_token_id),
            "vocab_size": int(self.vocab_size),
            "rope_theta": float(self.rope_theta),
            "rms_norm_eps": float(self.rms_norm_eps),
            "sliding_window": int(self.sliding_window),
            "use_sliding_window": True,
            "max_window_layers": int(self.num_hidden_layers),
            "is_causal": bool(self.is_causal),
            "all_sliding": bool(self.all_sliding),
            "num_target_layers": int(self.num_target_layers),
            "target_layer_ids": [int(x) for x in self.target_layer_ids],
            "no_rope_layers": [int(x) for x in self.no_rope_layers],
            "layer_types": list(self.layer_types[: self.num_hidden_layers]),
            "dflash_config": dflash_sub,
            "dflash_v13": {
                "loss": "0.55*FKL_Top64+Tail + 0.25*RKL_Top64 + 0.20*CE (streak gamma=0.84, 1.8x pos 0..3)",
                "qat_wht16_nvfp4": bool(self.qat_wht16_nvfp4),
                "qat_fc_only": bool(self.qat_fc_only),
                "export_dspark": bool(self.export_dspark),
                "dspark_dim": int(self.dspark_dim),
                "dspark_layers": int(self.dspark_layers),
                "dspark_q_heads": int(self.dspark_q_heads),
                "dspark_kv_heads": int(self.dspark_kv_heads),
                "dspark_head_dim": int(self.dspark_head_dim),
                "dspark_ff": int(self.dspark_ff),
                "dspark_max_slots": int(self.dspark_max_slots),
                "survival_hidden": int(self.survival_hidden),
            },
        }
        if self.selector_rank > 0:
            out["selector_rank"] = int(self.selector_rank)
        return out


# ============================================================================
# 2. Exact WHT16-NVFP4 STE QAT (Matches `kernels_nvfp4_wht16.cuh` & `DSpark`)
# ============================================================================
def make_hadamard_16(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h * 0.25).to(device=device, dtype=dtype).contiguous()


def _quantize_e2m1_signed(x_norm: torch.Tensor) -> torch.Tensor:
    ax = x_norm.abs()
    q = torch.zeros_like(ax)
    q = torch.where(ax >= 0.25, torch.full_like(ax, 0.5), q)
    q = torch.where(ax >= 0.75, torch.full_like(ax, 1.0), q)
    q = torch.where(ax >= 1.25, torch.full_like(ax, 1.5), q)
    q = torch.where(ax >= 1.75, torch.full_like(ax, 2.0), q)
    q = torch.where(ax >= 2.50, torch.full_like(ax, 3.0), q)
    q = torch.where(ax >= 3.50, torch.full_like(ax, 4.0), q)
    q = torch.where(ax >= 5.00, torch.full_like(ax, 6.0), q)
    return torch.copysign(q, x_norm)


def wht16_nvfp4_fake_quant_ste(w: torch.Tensor, h16: torch.Tensor, enabled: bool = True) -> torch.Tensor:
    if not enabled:
        return w
    n_out, k_in = w.shape
    if (k_in % 16) != 0:
        return w
    wf = w.float()
    h16_f = h16.to(device=w.device, dtype=torch.float32)
    with torch.no_grad():
        w_blk = wf.view(n_out, k_in // 16, 16)
        w_rot = torch.matmul(w_blk, h16_f)
        amax = w_rot.abs().amax(dim=-1, keepdim=True)
        tensor_scale = amax.amax().clamp_min(1e-8) / 2688.0

        s0 = (amax / 6.0).clamp_min(1e-8)
        q1 = _quantize_e2m1_signed(w_rot / s0)
        s1 = (
            (w_rot * q1).sum(dim=-1, keepdim=True)
            / (q1 * q1).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        ).clamp_min(1e-8)
        s1_u = (s1 / tensor_scale).clamp(0.0, 448.0)
        if hasattr(torch, "float8_e4m3fn"):
            s1_q = s1_u.to(torch.float8_e4m3fn).to(torch.float32) * tensor_scale
        else:
            s1_q = s1
        s1_q = s1_q.clamp_min(1e-8)
        q2 = _quantize_e2m1_signed(w_rot / s1_q)
        w_q = torch.matmul(q2 * s1_q, h16_f).view(n_out, k_in)
    return (wf + (w_q - wf).detach()).to(w.dtype)


# ============================================================================
# 3. 5L DFlash2 Backbone + 9.85 MiB L2 Beam-3 Refiner + EVICT Survival Head
# ============================================================================
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.float()).to(x.dtype)


def apply_qwen3_half_rope(
    x: torch.Tensor,      # [..., S, H, D]
    pos_ids: torch.Tensor,  # [..., S] int64
    theta: float = 10000.0,
) -> torch.Tensor:
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half)))
    freqs = pos_ids.to(torch.float32).unsqueeze(-1) * inv_freq
    cos = torch.cos(freqs).unsqueeze(-2)
    sin = torch.sin(freqs).unsqueeze(-2)
    xf = x.float()
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


def grouped_dynamic_causal_conv(
    hidden: torch.Tensor,      # [B, M, D]
    dyn: torch.Tensor,         # [B, M, 2, K, G]
    base_kernel: torch.Tensor, # [2, K, D]
    group_size: int,
    side: int,
) -> torch.Tensor:
    """Exact grouped dynamic causal conv matching `src/kernels_dflash2.cuh` & `soup75`."""
    bsz, seq_len, dim = hidden.shape
    k_sz = int(base_kernel.shape[1])
    n_groups = dim // int(group_size)
    hf = hidden.float()
    base_s = base_kernel[side].float()  # [K, D]
    dyn_s = dyn[:, :, side, :, :].float()  # [B, M, K, G]
    dyn_exp = dyn_s.unsqueeze(-1).expand(bsz, seq_len, k_sz, n_groups, int(group_size)).reshape(bsz, seq_len, k_sz, dim)
    out = torch.zeros_like(hf)
    for off in range(k_sz):
        if off >= seq_len:
            break
        w_off = base_s[off].view(1, 1, dim) + dyn_exp[:, off:, off, :]
        out[:, off:, :] = out[:, off:, :] + w_off * hf[:, : seq_len - off, :]
    return out.to(hidden.dtype)


class DFlashV13Layer(nn.Module):
    """Exact 5L DFlash2 layer with `is_causal` support, 2-sided dynamic causal conv, and WHT16-NVFP4 QAT."""

    def __init__(self, cfg: DFlashV13Config, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        d = cfg.hidden_size
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        n_groups = d // cfg.conv_group_size
        conv_out = 2 * cfg.conv_kernel_size * n_groups

        self.input_layernorm = nn.Parameter(torch.ones(d))
        self.post_attention_layernorm = nn.Parameter(torch.ones(d))
        self.q_norm = nn.Parameter(torch.ones(cfg.head_dim))
        self.k_norm = nn.Parameter(torch.ones(cfg.head_dim))

        self.q_proj = nn.Linear(d, q_dim, bias=False)
        self.k_proj = nn.Linear(d, kv_dim, bias=False)
        self.v_proj = nn.Linear(d, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, d, bias=False)

        self.attn_conv_base = nn.Parameter(torch.zeros(2, cfg.conv_kernel_size, d))
        self.attn_conv_base.data[:, 0, :] = 1.0
        self.attn_conv_proj = nn.Linear(d, conv_out, bias=False)
        self.mlp_conv_base = nn.Parameter(torch.zeros(2, cfg.conv_kernel_size, d))
        self.mlp_conv_base.data[:, 0, :] = 1.0
        self.mlp_conv_proj = nn.Linear(d, conv_out, bias=False)

        self.gate_proj = nn.Linear(d, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(d, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, d, bias=False)

    def _use_rope(self) -> bool:
        return self.layer_idx not in self.cfg.no_rope_layers

    def _lin(self, x: torch.Tensor, mod: nn.Linear, h16: torch.Tensor) -> torch.Tensor:
        w = wht16_nvfp4_fake_quant_ste(
            mod.weight, h16, enabled=bool(self.cfg.qat_wht16_nvfp4 and not self.cfg.qat_fc_only)
        )
        return F.linear(x, w.to(x.dtype))

    def project_ctx_kv(
        self, c_all: torch.Tensor, pos_ids: torch.Tensor, h16: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project target context KV ONCE per sequence (`pos_ids` is `[B, L]` or `[L]`)."""
        bsz, l_full, _ = c_all.shape
        n_kvh = self.cfg.num_key_value_heads
        dh = self.cfg.head_dim
        k = self._lin(c_all, self.k_proj, h16).view(bsz, l_full, n_kvh, dh)
        v = self._lin(c_all, self.v_proj, h16).view(bsz, l_full, n_kvh, dh)
        k = rms_norm(k, self.k_norm, self.cfg.rms_norm_eps)
        if self._use_rope():
            p = pos_ids.unsqueeze(0).expand(bsz, -1) if pos_ids.ndim == 1 else pos_ids
            k = apply_qwen3_half_rope(k, p, theta=self.cfg.rope_theta)
        return k, v

    def forward(
        self,
        h: torch.Tensor,          # [N_blk, B_blk, D]
        k_ctx: torch.Tensor,      # [N_blk, L_ctx, n_kvh, dh]
        v_ctx: torch.Tensor,      # [N_blk, L_ctx, n_kvh, dh]
        blk_pos_2d: torch.Tensor, # [N_blk, B_blk]
        h16: torch.Tensor,
        ctx_valid_mask: Optional[torch.Tensor] = None,  # optional [N_blk, L_ctx] bool (True = attend)
    ) -> torch.Tensor:
        cfg = self.cfg
        n_blk, blk_len, dim = h.shape
        n_qh = cfg.num_attention_heads
        n_kvh = cfg.num_key_value_heads
        dh = cfg.head_dim
        k_sz = cfg.conv_kernel_size
        n_groups = dim // cfg.conv_group_size
        l_ctx = k_ctx.shape[1]

        xn = rms_norm(h, self.input_layernorm, cfg.rms_norm_eps)
        dyn_a = self._lin(xn, self.attn_conv_proj, h16).view(n_blk, blk_len, 2, k_sz, n_groups)
        xc = grouped_dynamic_causal_conv(xn, dyn_a, self.attn_conv_base, cfg.conv_group_size, side=0)

        q = self._lin(xc, self.q_proj, h16).view(n_blk, blk_len, n_qh, dh)
        kn = self._lin(xc, self.k_proj, h16).view(n_blk, blk_len, n_kvh, dh)
        vn = self._lin(xc, self.v_proj, h16).view(n_blk, blk_len, n_kvh, dh)

        q = rms_norm(q, self.q_norm, cfg.rms_norm_eps)
        kn = rms_norm(kn, self.k_norm, cfg.rms_norm_eps)
        if self._use_rope():
            q = apply_qwen3_half_rope(q, blk_pos_2d, theta=cfg.rope_theta)
            kn = apply_qwen3_half_rope(kn, blk_pos_2d, theta=cfg.rope_theta)

        k_cat = torch.cat([k_ctx, kn], dim=1)
        v_cat = torch.cat([v_ctx, vn], dim=1)

        rep = n_qh // n_kvh
        q_t = q.transpose(1, 2)
        k_t = k_cat.transpose(1, 2).repeat_interleave(rep, dim=1)
        v_t = v_cat.transpose(1, 2).repeat_interleave(rep, dim=1)

        # Build exact combined attention mask (respects BOTH `is_causal` AND sliding-window eviction!)
        attn_mask: Optional[torch.Tensor] = None
        if cfg.is_causal or ctx_valid_mask is not None:
            if ctx_valid_mask is not None:
                # [N_blk, 1, B_blk, L_ctx + B_blk]
                m_ctx = ctx_valid_mask[:, None, None, :].expand(n_blk, 1, blk_len, l_ctx)
                if cfg.is_causal:
                    m_blk = torch.tril(torch.ones((blk_len, blk_len), dtype=torch.bool, device=h.device))
                    m_blk = m_blk[None, None, :, :].expand(n_blk, 1, blk_len, blk_len)
                else:
                    m_blk = torch.ones((n_blk, 1, blk_len, blk_len), dtype=torch.bool, device=h.device)
                attn_mask = torch.cat([m_ctx, m_blk], dim=-1)
            else:
                m_ctx = torch.ones((blk_len, l_ctx), dtype=torch.bool, device=h.device)
                m_blk = torch.tril(torch.ones((blk_len, blk_len), dtype=torch.bool, device=h.device))
                attn_mask = torch.cat([m_ctx, m_blk], dim=-1)[None, None, :, :]

        attn = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, is_causal=False)
        attn_flat = attn.transpose(1, 2).contiguous().view(n_blk, blk_len, n_qh * dh)
        ao = self._lin(attn_flat, self.o_proj, h16)
        h = h + grouped_dynamic_causal_conv(ao, dyn_a, self.attn_conv_base, cfg.conv_group_size, side=1)

        mn = rms_norm(h, self.post_attention_layernorm, cfg.rms_norm_eps)
        dyn_m = self._lin(mn, self.mlp_conv_proj, h16).view(n_blk, blk_len, 2, k_sz, n_groups)
        xc_m = grouped_dynamic_causal_conv(mn, dyn_m, self.mlp_conv_base, cfg.conv_group_size, side=0)
        g = F.silu(self._lin(xc_m, self.gate_proj, h16).float())
        u = self._lin(xc_m, self.up_proj, h16).float()
        mo = self._lin((g * u).to(h.dtype), self.down_proj, h16)
        h = h + grouped_dynamic_causal_conv(mo, dyn_m, self.mlp_conv_base, cfg.conv_group_size, side=1)
        return h


class DSparkL2RefinerLayer(nn.Module):
    """Single causal 6Q/2KV (hd=128) + SwiGLU 1536 layer inside the 9.85 MiB Persisting-L2 Refiner."""

    def __init__(self, cfg: DFlashV13Config) -> None:
        super().__init__()
        self.cfg = cfg
        dh = cfg.dspark_dim
        q_dim = cfg.dspark_q_heads * cfg.dspark_head_dim
        kv_dim = cfg.dspark_kv_heads * cfg.dspark_head_dim
        ff = cfg.dspark_ff

        self.attn_norm = nn.Parameter(torch.ones(dh, dtype=torch.float32))
        self.wqkv = nn.Linear(dh, q_dim + 2 * kv_dim, bias=False)
        self.wo = nn.Linear(q_dim, dh, bias=False)
        self.ffn_norm = nn.Parameter(torch.ones(dh, dtype=torch.float32))
        self.w_gate = nn.Linear(dh, ff, bias=False)
        self.w_up = nn.Linear(dh, ff, bias=False)
        self.w_down = nn.Linear(ff, dh, bias=False)

    def _lin(self, x: torch.Tensor, mod: nn.Linear, h16: torch.Tensor) -> torch.Tensor:
        w = wht16_nvfp4_fake_quant_ste(
            mod.weight, h16, enabled=bool(self.cfg.qat_wht16_nvfp4 and not self.cfg.qat_fc_only)
        )
        return F.linear(x, w.to(x.dtype))

    def forward(self, x: torch.Tensor, h16: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        n, m, _ = x.shape
        q_dim = cfg.dspark_q_heads * cfg.dspark_head_dim
        kv_dim = cfg.dspark_kv_heads * cfg.dspark_head_dim

        h_n = rms_norm(x, self.attn_norm, cfg.dspark_rms_eps)
        qkv = self._lin(h_n, self.wqkv, h16)
        q = qkv[..., :q_dim].view(n, m, cfg.dspark_q_heads, cfg.dspark_head_dim).transpose(1, 2)
        k = qkv[..., q_dim : q_dim + kv_dim].view(n, m, cfg.dspark_kv_heads, cfg.dspark_head_dim).transpose(1, 2)
        v = qkv[..., q_dim + kv_dim :].view(n, m, cfg.dspark_kv_heads, cfg.dspark_head_dim).transpose(1, 2)

        rep = cfg.dspark_q_heads // cfg.dspark_kv_heads
        attn = F.scaled_dot_product_attention(
            q.float(), k.repeat_interleave(rep, dim=1).float(), v.repeat_interleave(rep, dim=1).float(), is_causal=True
        )
        attn_flat = attn.transpose(1, 2).contiguous().view(n, m, q_dim).to(x.dtype)
        x = (x.float() + self._lin(attn_flat, self.wo, h16).float()).to(x.dtype)

        f_n = rms_norm(x, self.ffn_norm, cfg.dspark_rms_eps)
        g = F.silu(self._lin(f_n, self.w_gate, h16).float())
        u = self._lin(f_n, self.w_up, h16).float()
        x = (x.float() + self._lin((g * u).to(x.dtype), self.w_down, h16).float()).to(x.dtype)
        return x


class EVICTSurvivalHead(nn.Module):
    """Calibrated per-(beam, slot) EVICT survival head (`768 -> 64 -> 1`)."""

    def __init__(self, d_head: int, hidden: int = 64) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_head, hidden, bias=True)
        self.w2 = nn.Linear(hidden, 1, bias=True)
        self.logit_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.zeros_(self.w1.bias)
        nn.init.normal_(self.w2.weight, std=0.02)
        nn.init.zeros_(self.w2.bias)

    def forward(self, s_norm: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.w1(s_norm.float()))
        z = self.w2(h).squeeze(-1)
        return self.logit_scale * z + self.logit_bias


class DSparkL2BeamRefiner(nn.Module):
    """9.85 MiB Persisting-L2 2-Layer Causal Beam-3 Refiner + EVICT Survival Head."""

    def __init__(self, cfg: DFlashV13Config) -> None:
        super().__init__()
        self.cfg = cfg
        dt = cfg.hidden_size
        dh = cfg.dspark_dim

        self.in_norm = nn.Parameter(torch.ones(dt, dtype=torch.float32))
        self.proj_in = nn.Linear(dt, dh, bias=False)
        self.emb_norm = nn.Parameter(torch.ones(dt, dtype=torch.float32))
        self.emb_proj = nn.Linear(dt, dh, bias=False)
        self.slot_pos = nn.Parameter(torch.zeros(cfg.dspark_max_slots, dh, dtype=torch.float32))
        self.layers = nn.ModuleList([DSparkL2RefinerLayer(cfg) for _ in range(cfg.dspark_layers)])
        self.out_norm = nn.Parameter(torch.ones(dh, dtype=torch.float32))
        self.proj_out = nn.Linear(dh, dt, bias=False)
        self.dspark_alpha = nn.Parameter(torch.full((dt,), float(cfg.dspark_init_alpha), dtype=torch.float32))
        self.survival = EVICTSurvivalHead(dh, hidden=cfg.survival_hidden)
        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * max(1, self.cfg.dspark_layers))
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear) and not name.startswith("survival."):
                std = resid_std if (name.endswith(".wo") or name.endswith(".w_down") or name == "proj_out") else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)

    def _lin(self, x: torch.Tensor, mod: nn.Linear, h16: torch.Tensor) -> torch.Tensor:
        w = wht16_nvfp4_fake_quant_ste(
            mod.weight, h16, enabled=bool(self.cfg.qat_wht16_nvfp4 and not self.cfg.qat_fc_only)
        )
        return F.linear(x, w.to(x.dtype))

    def forward(
        self,
        h_bb: torch.Tensor,
        cond_tok_emb: Optional[torch.Tensor],
        h16: torch.Tensor,
        detach_survival_in: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        _, m_len, dt_dim = h_bb.shape
        dtype = h_bb.dtype

        s = self._lin(rms_norm(h_bb, self.in_norm, cfg.dspark_rms_eps), self.proj_in, h16).float()
        if cond_tok_emb is not None:
            e = self._lin(rms_norm(cond_tok_emb.to(dtype), self.emb_norm, cfg.dspark_rms_eps), self.emb_proj, h16).float()
            s = s + e
        s = (s + self.slot_pos[:m_len].float().unsqueeze(0)).to(dtype)

        for ly in self.layers:
            s = ly(s, h16)

        s_norm = rms_norm(s, self.out_norm, cfg.dspark_rms_eps)
        surv_logits = self.survival(s_norm.detach() if detach_survival_in else s_norm)
        delta = self._lin(s_norm, self.proj_out, h16).float()
        h_out = h_bb.float() + self.dspark_alpha.float().view(1, 1, dt_dim) * delta
        return h_out.to(dtype), surv_logits


class DFlashV13Model(nn.Module):
    """Full 5L DFlash2-v13 Backbone + 9.85 MiB Persisting-L2 Beam-3 Refiner + EVICT Survival Head."""

    def __init__(self, cfg: DFlashV13Config, use_grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        d = cfg.hidden_size
        self.register_buffer("h16", make_hadamard_16(torch.device("cpu"), torch.float32))

        self.fc = nn.Linear(cfg.num_taps * d, d, bias=False)
        self.hidden_norm = nn.Parameter(torch.ones(d))
        self.layers = nn.ModuleList([DFlashV13Layer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = nn.Parameter(torch.ones(d))
        self.dspark = DSparkL2BeamRefiner(cfg)

        self.embed_tokens = nn.Embedding(cfg.vocab_size, d)
        self.embed_tokens.weight.requires_grad_(False)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight.requires_grad_(False)

        self.preserved_selector_sd: Dict[str, torch.Tensor] = {}

    def preserve_candidate_selector(self, src_sd: Dict[str, torch.Tensor]) -> int:
        count = 0
        for k, v in src_sd.items():
            if k.startswith("candidate_selector."):
                self.preserved_selector_sd[k] = v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                count += 1
        hp = self.preserved_selector_sd.get("candidate_selector.hidden_projection.weight")
        if hp is not None and hp.ndim == 2:
            self.cfg.selector_rank = int(hp.shape[0])
        return count

    def bind_teacher_io(self, embed_weight: torch.Tensor, lm_head_weight: torch.Tensor) -> None:
        dev = self.embed_tokens.weight.device
        io_dtype = torch.bfloat16 if dev.type == "cuda" else self.embed_tokens.weight.dtype
        with torch.no_grad():
            self.embed_tokens.weight = nn.Parameter(
                embed_weight.detach().to(device=dev, dtype=io_dtype).contiguous(), requires_grad=False
            )
            self.lm_head.weight = nn.Parameter(
                lm_head_weight.detach().to(device=dev, dtype=io_dtype).contiguous(), requires_grad=False
            )
        self.embed_tokens.weight.requires_grad_(False)
        self.lm_head.weight.requires_grad_(False)

    def project_taps(self, taps: torch.Tensor) -> torch.Tensor:
        w_fc = wht16_nvfp4_fake_quant_ste(self.fc.weight, self.h16, enabled=self.cfg.qat_wht16_nvfp4)
        return rms_norm(F.linear(taps, w_fc.to(taps.dtype)), self.hidden_norm, self.cfg.rms_norm_eps)

    def forward_backbone_multi_anchor(
        self,
        seq_taps: torch.Tensor,                        # [B, L_full, 5 * D]
        anchor_positions: torch.Tensor,                # [B, A] int64
        anchor_ids: torch.Tensor,                      # [B, A] int64
        ctx_len: int,
        block_size: int,
        pos_shift: Optional[torch.Tensor] = None,      # optional [B] int64 sliding-window RoPE shift!
        ctx_left_drop: Optional[torch.Tensor] = None,  # optional [B*A] int64 left-boundary eviction count!
    ) -> torch.Tensor:
        bsz, l_full = seq_taps.shape[:2]
        if seq_taps.ndim == 4:
            seq_taps = seq_taps.reshape(bsz, l_full, -1)
        n_anc = int(anchor_positions.shape[1])
        l_ctx = min(int(ctx_len), int(self.cfg.sliding_window))
        blk_len = int(block_size)
        device = seq_taps.device

        c_all = self.project_taps(seq_taps)
        base_full_pos = torch.arange(0, l_full, dtype=torch.int64, device=device)
        if pos_shift is not None:
            shift_b = pos_shift.to(device=device, dtype=torch.int64).view(bsz, 1)
            full_pos = base_full_pos[None, :] + shift_b
            shift_ba = shift_b.expand(bsz, n_anc).reshape(bsz * n_anc, 1)
        else:
            full_pos = base_full_pos
            shift_ba = None

        anc_pos = anchor_positions.to(device=device, dtype=torch.int64)
        ctx_offsets = torch.arange(-l_ctx, 0, dtype=torch.int64, device=device)
        gather_idx = (anc_pos.unsqueeze(-1) + ctx_offsets[None, None, :]).clamp(0, l_full - 1)
        b_idx = torch.arange(bsz, dtype=torch.int64, device=device)[:, None, None]

        blk_pos_2d = anc_pos.reshape(bsz * n_anc, 1) + torch.arange(0, blk_len, dtype=torch.int64, device=device)[None, :]
        if shift_ba is not None:
            blk_pos_2d = blk_pos_2d + shift_ba

        ctx_valid_mask: Optional[torch.Tensor] = None
        if ctx_left_drop is not None:
            drops = ctx_left_drop.to(device=device, dtype=torch.int64).view(bsz * n_anc, 1)
            ctx_idx = torch.arange(0, l_ctx, dtype=torch.int64, device=device)[None, :]
            ctx_valid_mask = ctx_idx >= drops

        block_ids = torch.full((bsz * n_anc, blk_len), int(self.cfg.mask_token_id), dtype=torch.int64, device=device)
        block_ids[:, 0] = anchor_ids.reshape(bsz * n_anc).to(device=device, dtype=torch.int64)
        h = self.embed_tokens(block_ids).to(c_all.dtype)

        n_kvh = self.cfg.num_key_value_heads
        dh = self.cfg.head_dim
        for layer in self.layers:
            k_all, v_all = layer.project_ctx_kv(c_all, full_pos, self.h16)
            k_ctx = k_all[b_idx, gather_idx].reshape(bsz * n_anc, l_ctx, n_kvh, dh)
            v_ctx = v_all[b_idx, gather_idx].reshape(bsz * n_anc, l_ctx, n_kvh, dh)
            if self.use_grad_checkpoint and self.training:
                h = grad_checkpoint(
                    lambda h_in, kc, vc, _l=layer: _l(h_in, kc, vc, blk_pos_2d, self.h16, ctx_valid_mask),
                    h, k_ctx, v_ctx, use_reentrant=False,
                )
            else:
                h = layer(h, k_ctx, v_ctx, blk_pos_2d, self.h16, ctx_valid_mask)

        return rms_norm(h[:, 1:, :], self.norm, self.cfg.rms_norm_eps)

    def refine_beam(
        self,
        h_bb: torch.Tensor,
        cond_token_ids: torch.Tensor,
        detach_survival_in: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = cond_token_ids < 0
        c_emb = self.embed_tokens(cond_token_ids.clamp_min(0)).to(h_bb.dtype)
        c_emb = torch.where(mask.unsqueeze(-1), torch.zeros_like(c_emb), c_emb)
        return self.dspark(h_bb, c_emb, self.h16, detach_survival_in=detach_survival_in)

    def export_state_dict(
        self,
        dtype: torch.dtype = torch.bfloat16,
        include_selector: bool = True,
    ) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {
            "fc.weight": self.fc.weight.detach().to(dtype).cpu().contiguous(),
            "hidden_norm.weight": self.hidden_norm.detach().to(dtype).cpu().contiguous(),
            "norm.weight": self.norm.detach().to(dtype).cpu().contiguous(),
        }
        for l_idx, ly in enumerate(self.layers):
            p = f"layers.{l_idx}"
            sd[f"{p}.input_layernorm.weight"] = ly.input_layernorm.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.post_attention_layernorm.weight"] = ly.post_attention_layernorm.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.self_attn.q_norm.weight"] = ly.q_norm.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.self_attn.k_norm.weight"] = ly.k_norm.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.self_attn.q_proj.weight"] = ly.q_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.self_attn.k_proj.weight"] = ly.k_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.self_attn.v_proj.weight"] = ly.v_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.self_attn.o_proj.weight"] = ly.o_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.attention_conv.base_kernel"] = ly.attn_conv_base.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.attention_conv.kernel_projection.weight"] = ly.attn_conv_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.mlp_conv.base_kernel"] = ly.mlp_conv_base.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.mlp_conv.kernel_projection.weight"] = ly.mlp_conv_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.mlp.gate_proj.weight"] = ly.gate_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.mlp.up_proj.weight"] = ly.up_proj.weight.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.mlp.down_proj.weight"] = ly.down_proj.weight.detach().to(dtype).cpu().contiguous()

        if self.cfg.export_dspark:
            ds = self.dspark
            sd["dspark.in_norm.weight"] = ds.in_norm.detach().to(dtype).cpu().contiguous()
            sd["dspark.emb_norm.weight"] = ds.emb_norm.detach().to(dtype).cpu().contiguous()
            sd["dspark.out_norm.weight"] = ds.out_norm.detach().to(dtype).cpu().contiguous()
            sd["dspark.alpha"] = ds.dspark_alpha.detach().to(dtype).cpu().contiguous()
            sd["dspark.slot_pos"] = ds.slot_pos.detach().to(dtype).cpu().contiguous()
            sd["dspark.proj_in.weight"] = ds.proj_in.weight.detach().to(dtype).cpu().contiguous()
            sd["dspark.emb_proj.weight"] = ds.emb_proj.weight.detach().to(dtype).cpu().contiguous()
            sd["dspark.proj_out.weight"] = ds.proj_out.weight.detach().to(dtype).cpu().contiguous()
            for li, dl in enumerate(ds.layers):
                dp = f"dspark.layers.{li}"
                sd[f"{dp}.attn_norm.weight"] = dl.attn_norm.detach().to(dtype).cpu().contiguous()
                sd[f"{dp}.ffn_norm.weight"] = dl.ffn_norm.detach().to(dtype).cpu().contiguous()
                sd[f"{dp}.wqkv.weight"] = dl.wqkv.weight.detach().to(dtype).cpu().contiguous()
                sd[f"{dp}.wo.weight"] = dl.wo.weight.detach().to(dtype).cpu().contiguous()
                sd[f"{dp}.w_gate.weight"] = dl.w_gate.weight.detach().to(dtype).cpu().contiguous()
                sd[f"{dp}.w_up.weight"] = dl.w_up.weight.detach().to(dtype).cpu().contiguous()
                sd[f"{dp}.w_down.weight"] = dl.w_down.weight.detach().to(dtype).cpu().contiguous()

            sv = ds.survival
            sd["survival.w1.weight"] = sv.w1.weight.detach().to(dtype).cpu().contiguous()
            sd["survival.w1.bias"] = sv.w1.bias.detach().to(torch.float32).cpu().contiguous()
            sd["survival.w2.weight"] = sv.w2.weight.detach().to(torch.float32).cpu().contiguous()
            sd["survival.w2.bias"] = sv.w2.bias.detach().to(torch.float32).cpu().contiguous()
            sd["survival.logit_scale"] = sv.logit_scale.detach().to(torch.float32).cpu().contiguous()
            sd["survival.logit_bias"] = sv.logit_bias.detach().to(torch.float32).cpu().contiguous()

        if include_selector and self.preserved_selector_sd:
            for sk, sv_t in self.preserved_selector_sd.items():
                sd[sk] = sv_t.detach().to(dtype).cpu().contiguous()
        return sd

    def load_exported_state_dict(self, sd: Dict[str, torch.Tensor]) -> int:
        loaded = 0
        with torch.no_grad():
            def cp(dst: torch.Tensor, key: str) -> None:
                nonlocal loaded
                if key in sd:
                    if tuple(sd[key].shape) != tuple(dst.shape):
                        raise ValueError(
                            f"Shape mismatch loading {key}: src={tuple(sd[key].shape)} vs dst={tuple(dst.shape)}"
                        )
                    dst.copy_(sd[key].to(device=dst.device, dtype=dst.dtype))
                    loaded += 1

            cp(self.fc.weight, "fc.weight")
            cp(self.hidden_norm, "hidden_norm.weight")
            cp(self.norm, "norm.weight")
            for l_idx, ly in enumerate(self.layers):
                p = f"layers.{l_idx}"
                cp(ly.input_layernorm, f"{p}.input_layernorm.weight")
                cp(ly.post_attention_layernorm, f"{p}.post_attention_layernorm.weight")
                cp(ly.q_norm, f"{p}.self_attn.q_norm.weight")
                cp(ly.k_norm, f"{p}.self_attn.k_norm.weight")
                cp(ly.q_proj.weight, f"{p}.self_attn.q_proj.weight")
                cp(ly.k_proj.weight, f"{p}.self_attn.k_proj.weight")
                cp(ly.v_proj.weight, f"{p}.self_attn.v_proj.weight")
                cp(ly.o_proj.weight, f"{p}.self_attn.o_proj.weight")
                cp(ly.attn_conv_base, f"{p}.attention_conv.base_kernel")
                cp(ly.attn_conv_proj.weight, f"{p}.attention_conv.kernel_projection.weight")
                cp(ly.mlp_conv_base, f"{p}.mlp_conv.base_kernel")
                cp(ly.mlp_conv_proj.weight, f"{p}.mlp_conv.kernel_projection.weight")
                cp(ly.gate_proj.weight, f"{p}.mlp.gate_proj.weight")
                cp(ly.up_proj.weight, f"{p}.mlp.up_proj.weight")
                cp(ly.down_proj.weight, f"{p}.mlp.down_proj.weight")

            ds = self.dspark
            cp(ds.in_norm, "dspark.in_norm.weight")
            cp(ds.emb_norm, "dspark.emb_norm.weight")
            cp(ds.out_norm, "dspark.out_norm.weight")
            cp(ds.dspark_alpha, "dspark.alpha")
            cp(ds.slot_pos, "dspark.slot_pos")
            cp(ds.proj_in.weight, "dspark.proj_in.weight")
            cp(ds.emb_proj.weight, "dspark.emb_proj.weight")
            cp(ds.proj_out.weight, "dspark.proj_out.weight")
            for li, dl in enumerate(ds.layers):
                dp = f"dspark.layers.{li}"
                cp(dl.attn_norm, f"{dp}.attn_norm.weight")
                cp(dl.ffn_norm, f"{dp}.ffn_norm.weight")
                cp(dl.wqkv.weight, f"{dp}.wqkv.weight")
                cp(dl.wo.weight, f"{dp}.wo.weight")
                cp(dl.w_gate.weight, f"{dp}.w_gate.weight")
                cp(dl.w_up.weight, f"{dp}.w_up.weight")
                cp(dl.w_down.weight, f"{dp}.w_down.weight")

            sv = ds.survival
            cp(sv.w1.weight, "survival.w1.weight")
            cp(sv.w1.bias, "survival.w1.bias")
            cp(sv.w2.weight, "survival.w2.weight")
            cp(sv.w2.bias, "survival.w2.bias")
            cp(sv.logit_scale, "survival.logit_scale")
            cp(sv.logit_bias, "survival.logit_bias")

        self.preserve_candidate_selector(sd)
        return loaded

    def save_pretrained(
        self,
        out_dir: str | Path,
        extra_meta: Optional[Dict[str, str]] = None,
        dtype: torch.dtype = torch.bfloat16,
        state_dict_override: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        with open(out_p / "config.json", "w", encoding="utf-8") as fp:
            json.dump(self.cfg.to_config_dict(), fp, indent=2)
            fp.write("\n")

        if state_dict_override is not None:
            sd = {k: v.detach().cpu().contiguous() for k, v in state_dict_override.items()}
            if self.preserved_selector_sd:
                for sk, sv_t in self.preserved_selector_sd.items():
                    if sk not in sd:
                        sd[sk] = sv_t.detach().to(dtype).cpu().contiguous()
        else:
            sd = self.export_state_dict(dtype=dtype, include_selector=True)

        total_params = sum(t.numel() for t in sd.values())
        est_nvfp4_mb = (total_params * 0.5625) / (1024 * 1024)
        meta = {
            "format": "pt",
            "trainer": "train_dflash_v13",
            "arch": "DFlash2-v13-DARTree-5L",
            "is_causal": str(self.cfg.is_causal).lower(),
            "sliding_window": str(self.cfg.sliding_window),
            "qat_wht16_nvfp4": str(self.cfg.qat_wht16_nvfp4).lower(),
            "total_params": str(total_params),
            "est_nvfp4_mb": f"{est_nvfp4_mb:.2f}",
        }
        if extra_meta:
            meta.update({k: str(v) for k, v in extra_meta.items()})

        st_path = out_p / "model.safetensors"
        tmp_path = out_p / f"model.safetensors.tmp.{os.getpid()}"
        if HAS_SAFETENSORS:
            st_save_file(sd, str(tmp_path), metadata=meta)
        else:
            torch.save({"state_dict": sd, "metadata": meta}, tmp_path)
        os.replace(tmp_path, st_path)
        return {
            "dir": str(out_p),
            "safetensors_path": str(st_path),
            "num_tensors": len(sd),
            "total_params": total_params,
            "disk_mb": round(st_path.stat().st_size / (1024 * 1024), 2),
            "est_nvfp4_gpu_mb": round(est_nvfp4_mb, 2),
        }


# ============================================================================
# 4. Streak-Weighted Hybrid Divergence (0.55 FKL + 0.25 Top64-RKL + 0.20 CE)
#    Applied to ALL 15 positions (`w_k ∝ 0.84^k`, `1.8x` boost on pos 0..3)
#    on BOTH KL (FKL + RKL) AND CE!
# ============================================================================
def compute_v13_streak_weights(
    num_positions: int,
    gamma: float = 0.84,
    early_positions: int = 4,
    early_boost: float = 1.80,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    pos = torch.arange(num_positions, dtype=torch.float32, device=device)
    w = torch.pow(torch.full_like(pos, float(gamma)), pos)
    if early_positions > 0 and early_boost > 1.0:
        w = torch.where(pos < int(early_positions), w * float(early_boost), w)
    return w / w.mean().clamp_min(1e-8)


class _ChunkedDFlashV13HybridDivergence(torch.autograd.Function):
    """Exact chunked Streak-Weighted `0.55 FKL_Top64+Tail + 0.25 RKL_Top64 + 0.20 CE` over V=262,144.

    Analytical gradient verified against pure PyTorch autograd to <1e-5:
      - FKL(p || q) grad w.r.t. z_j:
          q_j * (1 - r_tail)  +  1_{j in S} * (q_j * r_tail - p_j),  r_tail = p_tail / q_tail
      - RKL_Top64(q~ || p~) grad w.r.t. z_j (where q~ = softmax(z_S), p~ = norm(p_S + eps)):
          1_{j in S} * q~_j * (r_j - sum_{m in S} q~_m * r_m),       r_j = log(q~_j) - log(p~_j)
      - CE(y_1, q) grad w.r.t. z_j:
          q_j - 1_{j == y_1}
    """

    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,            # [N, D]
        lm_head_w: torch.Tensor,    # [V, D] frozen
        top_ids: torch.Tensor,      # [N, K] int64
        top_probs: torch.Tensor,    # [N, K] float32
        p_tail: torch.Tensor,       # [N] float32
        log_p_tail: torch.Tensor,   # [N] float32
        y_top1: torch.Tensor,       # [N] int64
        fkl_weights: torch.Tensor,  # [N] float32 (streak-weighted & normalized)
        rkl_weights: torch.Tensor,  # [N] float32 (streak-weighted & normalized)
        ce_weights: torch.Tensor,   # [N] float32 (streak-weighted & normalized)
        chunk_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tok, dim = h.shape
        device = h.device
        need_grad = h.requires_grad

        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        total_fkl = torch.zeros((), dtype=torch.float32, device=device)
        total_rkl = torch.zeros((), dtype=torch.float32, device=device)
        total_ce = torch.zeros((), dtype=torch.float32, device=device)
        argmax_ids = torch.empty(n_tok, dtype=torch.int64, device=device)
        grad_h = torch.zeros((n_tok, dim), dtype=h.dtype, device=device) if need_grad else None

        use_bf16_gemm = (
            device.type == "cuda"
            or h.dtype == torch.bfloat16
            or lm_head_w.dtype == torch.bfloat16
        )
        gemm_dtype = torch.bfloat16 if use_bf16_gemm else torch.float32
        lm_gemm = lm_head_w if lm_head_w.dtype == gemm_dtype else lm_head_w.to(gemm_dtype)

        for off in range(0, n_tok, chunk_size):
            end = min(n_tok, off + chunk_size)
            hc = h[off:end]
            ids_c = top_ids[off:end]
            probs_c = top_probs[off:end]
            pt_c = p_tail[off:end]
            lpt_c = log_p_tail[off:end]
            y1_c = y_top1[off:end]
            wf_c = fkl_weights[off:end]
            wr_c = rkl_weights[off:end]
            wc_c = ce_weights[off:end]

            with torch.amp.autocast(device_type=device.type, enabled=False):
                hc_g = hc if hc.dtype == gemm_dtype else hc.to(gemm_dtype)
                logits = F.linear(hc_g, lm_gemm).float()
                argmax_ids[off:end] = logits.argmax(dim=-1)

                lse_s = torch.logsumexp(logits, dim=-1)
                z_top = logits.gather(-1, ids_c)
                log_q_top = z_top - lse_s.unsqueeze(-1)
                q_top = torch.exp(log_q_top.clamp_max(0.0))

                # 1. Exact CE on teacher top-1
                z_y1 = logits.gather(-1, y1_c.unsqueeze(-1)).squeeze(-1)
                ce_c = lse_s - z_y1

                # 2. Exact Forward KL (Top-64 + Exact Residual Tail)
                q_tail = (1.0 - q_top.sum(dim=-1)).clamp_min(1e-7)
                log_q_tail = q_tail.log()
                fkl_top = (probs_c * (probs_c.clamp_min(1e-30).log() - log_q_top)).sum(dim=-1)
                fkl_tail = torch.where(pt_c > 1e-7, pt_c * (lpt_c - log_q_tail), torch.zeros_like(pt_c))
                fkl_c = (fkl_top + fkl_tail).clamp_min(0.0)

                # 3. Exact Mode-Seeking Reverse KL restricted to Teacher Top-64 support S
                #    p~ = renormalized(p_S + 1e-7), q~ = softmax(z_S)
                p_smooth = probs_c + 1e-7
                p_cond = p_smooth / p_smooth.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                log_p_cond = p_cond.log()
                log_q_cond = F.log_softmax(z_top, dim=-1)
                q_cond = torch.exp(log_q_cond)
                r_diff = (log_q_cond - log_p_cond).clamp(-20.0, 20.0)
                rkl_c = (q_cond * r_diff).sum(dim=-1).clamp_min(0.0)

                total_fkl = total_fkl + (wf_c * fkl_c).sum()
                total_rkl = total_rkl + (wr_c * rkl_c).sum()
                total_ce = total_ce + (wc_c * ce_c).sum()
                total_loss = total_loss + (wf_c * fkl_c + wr_c * rkl_c + wc_c * ce_c).sum()

                if need_grad and grad_h is not None:
                    logits.sub_(lse_s.unsqueeze(-1))
                    dq = torch.exp_(logits)
                    tail_ratio = torch.where(
                        pt_c > 1e-7,
                        (pt_c / q_tail).clamp_max(1e4),
                        torch.zeros_like(pt_c),
                    )
                    scale_all = wc_c + wf_c * (1.0 - tail_ratio)
                    dq.mul_(scale_all.unsqueeze(-1))

                    # Exact Top-64 scatter-add combining FKL + RKL gradients!
                    delta_fkl = wf_c.unsqueeze(-1) * (q_top * tail_ratio.unsqueeze(-1) - probs_c)
                    r_bar = (q_cond * r_diff).sum(dim=-1, keepdim=True)
                    delta_rkl = wr_c.unsqueeze(-1) * (q_cond * (r_diff - r_bar))
                    dq.scatter_add_(-1, ids_c, delta_fkl + delta_rkl)
                    dq.scatter_add_(-1, y1_c.unsqueeze(-1), (-wc_c).unsqueeze(-1))

                    dq_g = dq if dq.dtype == gemm_dtype else dq.to(gemm_dtype)
                    grad_h[off:end] = torch.mm(dq_g, lm_gemm).to(h.dtype)

        if need_grad and grad_h is not None:
            ctx.save_for_backward(grad_h)
        else:
            ctx.save_for_backward()
        ctx.mark_non_differentiable(total_fkl, total_rkl, total_ce, argmax_ids)
        return total_loss, total_fkl.detach(), total_rkl.detach(), total_ce.detach(), argmax_ids

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor, *_unused: Any):
        saved = ctx.saved_tensors
        if not saved:
            return (None,) * 11
        (grad_h,) = saved
        return (grad_h * grad_loss.to(grad_h.dtype),) + (None,) * 10


def compute_v13_hybrid_loss(
    h_draft: torch.Tensor,          # [N_blk, M, D]
    lm_head_w: torch.Tensor,        # [V, D]
    top_ids: torch.Tensor,          # [N_blk, M, K]
    top_probs: torch.Tensor,        # [N_blk, M, K]
    p_tail: torch.Tensor,           # [N_blk, M]
    log_p_tail: torch.Tensor,       # [N_blk, M]
    y_top1: torch.Tensor,           # [N_blk, M]
    valid_mask: torch.Tensor,       # [N_blk, M] float32 in {0, 1}
    w_fkl: float = 0.55,
    w_rkl: float = 0.25,
    w_ce: float = 0.20,
    gamma: float = 0.84,
    early_positions: int = 4,
    early_boost: float = 1.80,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor]:
    """Streak-weighted Hybrid Divergence applied to BOTH KL (FKL+RKL) AND CE across ALL M positions!"""
    n_blk, m_pos, dim = h_draft.shape
    streak_w = compute_v13_streak_weights(
        m_pos, gamma=gamma, early_positions=early_positions, early_boost=early_boost, device=h_draft.device
    )
    vm = valid_mask.float()
    # Apply identical streak weighting to ALL THREE terms (fixing v12's uniform-KL bug!)
    sw = vm * streak_w[None, :]
    sw_norm = sw / sw.sum().clamp_min(1e-8)

    fkl_w = sw_norm * float(w_fkl)
    rkl_w = sw_norm * float(w_rkl)
    ce_w = sw_norm * float(w_ce)

    loss, fkl_wt, rkl_wt, ce_wt, argmax_flat = _ChunkedDFlashV13HybridDivergence.apply(
        h_draft.reshape(n_blk * m_pos, dim),
        lm_head_w,
        top_ids.reshape(n_blk * m_pos, -1),
        top_probs.reshape(n_blk * m_pos, -1),
        p_tail.reshape(n_blk * m_pos),
        log_p_tail.reshape(n_blk * m_pos),
        y_top1.reshape(n_blk * m_pos),
        fkl_w.reshape(n_blk * m_pos),
        rkl_w.reshape(n_blk * m_pos),
        ce_w.reshape(n_blk * m_pos),
        int(chunk_size),
    )
    preds = argmax_flat.view(n_blk, m_pos)
    with torch.no_grad():
        corr = ((preds == y_top1) & (vm > 0.5)).float()
        e_n = min(early_positions, m_pos)
        acc_all = (corr.sum() / vm.sum().clamp_min(1.0)).item()
        acc_early = (corr[:, :e_n].sum() / vm[:, :e_n].sum().clamp_min(1.0)).item()
        e_streak = torch.cumprod(corr, dim=1).sum(dim=1).mean().item()
        fkl_v = (fkl_wt.item() / max(1e-8, float(w_fkl))) if w_fkl > 0 else 0.0
        rkl_v = (rkl_wt.item() / max(1e-8, float(w_rkl))) if w_rkl > 0 else 0.0
        ce_v = (ce_wt.item() / max(1e-8, float(w_ce))) if w_ce > 0 else 0.0
    return (
        loss,
        {
            "loss": loss.item(),
            "fkl": fkl_v,
            "rkl": rkl_v,
            "ce": ce_v,
            "acc_early": acc_early,
            "acc_all": acc_all,
            "e_streak": e_streak,
        },
        preds,
    )


# ============================================================================
# 5. Offline CHDF0006 Dataset (Supports BF16 `dtype=1` & Compact FP8 `dtype=2`!)
# ============================================================================
def _compute_tekken_v15_assistant_mask_1d(toks: np.ndarray) -> np.ndarray:
    sl = int(toks.shape[0])
    out = np.zeros(sl, dtype=np.bool_)
    in_asst = False
    for i in range(sl):
        t = int(toks[i])
        if t == TOK_EINST:
            in_asst = True
        elif t == TOK_INST or t == TOK_BOS:
            in_asst = False
        elif t == TOK_EOS:
            if in_asst:
                out[i] = True
            in_asst = False
        elif in_asst:
            out[i] = True
    if not out.any():
        out = toks != TOK_EOS
    return out


def _valid_chdf_anchor_positions(
    toks: np.ndarray,
    seq_len: int,
    l_ctx: int,
    m_pos: int,
    assistant_only: bool = True,
    fallback_if_empty: bool = False,
) -> np.ndarray:
    lo = int(l_ctx)
    hi = int(seq_len) - int(m_pos) - 1
    if hi <= lo:
        return np.array([max(1, min(lo, seq_len - m_pos - 2))], dtype=np.int64)
    if not assistant_only:
        return np.arange(lo, hi, dtype=np.int64)
    asst = _compute_tekken_v15_assistant_mask_1d(toks)
    # Require anchor AND at least next 2 draft targets inside assistant span
    valid = np.flatnonzero(asst[lo:hi] & asst[lo + 1 : hi + 1]) + lo
    if valid.size > 0:
        return valid.astype(np.int64)
    if fallback_if_empty:
        return np.arange(lo, hi, dtype=np.int64)
    return np.empty(0, dtype=np.int64)


def discover_chdf_shards(path_spec: str | Path, include_val: bool = False) -> List[Path]:
    p = Path(path_spec)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"CHDF path not found: {p}")
    cands = sorted(p.glob("*.bin"))
    selected: List[Path] = []
    for f in cands:
        if not include_val and ("val_" in f.name.lower() or f.name.lower().startswith("val")):
            continue
        with open(f, "rb") as fp:
            magic = fp.read(8)
        if magic in (CHDF_MAGIC_V5, CHDF_MAGIC_V6):
            selected.append(f)
    if not selected:
        raise FileNotFoundError(f"No CHDF0006/CHDF0005 .bin shards found in {p}")
    return selected


class ChdfOfflineDataset:
    """Zero-copy memmap reader for `CHDF0006` (BF16 `hidden_dtype=1` & FP8 `hidden_dtype=2`)."""

    def __init__(
        self,
        path_spec: str | Path | Sequence[str | Path],
        assistant_only: bool = True,
        include_val: bool = False,
        think_filter: Optional[str] = None,  # None | "think_on" | "think_off"
        seed: int = 20261231,
    ) -> None:
        if isinstance(path_spec, (str, Path)):
            path_list = discover_chdf_shards(path_spec, include_val=include_val)
        else:
            path_list = [Path(p) for p in path_spec]
        self.paths = path_list
        self.assistant_only = bool(assistant_only)
        self.think_filter = think_filter
        self._shards: List[Dict[str, Any]] = []
        self.n_seqs = 0
        self.seq_len = 0
        self.hidden_dim = 0
        self.n_taps = 0
        self.vocab_size = 0
        self.has_topk = False
        self.topk = 0
        self.hidden_dtype_code = CHDF_DTYPE_BF16
        self._printed_sanity = False
        self._is_logprobs: Optional[bool] = None

        for idx, p in enumerate(path_list):
            with open(p, "rb") as fp:
                hdr = fp.read(CHDF_HDR_SIZE)
            if len(hdr) != CHDF_HDR_SIZE:
                raise ValueError(f"Truncated CHDF header in {p}")
            magic, n_seqs, seq_len, hidden_dim, n_taps, hdr_topk, vocab_size, h_dtype, _res = struct.unpack(
                CHDF_HDR_FMT, hdr
            )
            if magic == CHDF_MAGIC_V5:
                shard_has_topk, shard_topk = False, 0
            elif magic == CHDF_MAGIC_V6:
                shard_has_topk, shard_topk = True, int(hdr_topk)
            else:
                raise ValueError(f"Expected CHDF0005/CHDF0006 in {p}, got {magic!r}")
            h_dtype = int(h_dtype) if int(h_dtype) in (CHDF_DTYPE_BF16, CHDF_DTYPE_FP8_SCALED) else CHDF_DTYPE_BF16

            if idx == 0:
                self.has_topk = shard_has_topk
                self.topk = shard_topk
                self.seq_len = int(seq_len)
                self.hidden_dim = int(hidden_dim)
                self.n_taps = int(n_taps)
                self.vocab_size = int(vocab_size)
                self.hidden_dtype_code = h_dtype
            else:
                if (
                    shard_has_topk != self.has_topk
                    or shard_topk != self.topk
                    or int(seq_len) != self.seq_len
                    or int(hidden_dim) != self.hidden_dim
                    or int(n_taps) != self.n_taps
                ):
                    raise ValueError(f"Mismatched CHDF shape/format in {p}")

            rec_tok_b = int(seq_len) * 4
            if h_dtype == CHDF_DTYPE_FP8_SCALED:
                rec_tap_b = int(seq_len) * int(n_taps) * int(hidden_dim) * 1
                rec_scale_b = int(seq_len) * FP8_SCALE_SLOTS * 2
            else:
                rec_tap_b = int(seq_len) * int(n_taps) * int(hidden_dim) * 2
                rec_scale_b = 0
            rec_tid_b = (int(seq_len) * shard_topk * 4) if shard_has_topk else 0
            rec_tval_b = (int(seq_len) * shard_topk * 2) if shard_has_topk else 0
            rec_stride = rec_tok_b + rec_tap_b + rec_scale_b + rec_tid_b + rec_tval_b
            expected_bytes = CHDF_HDR_SIZE + int(n_seqs) * rec_stride
            if p.stat().st_size < expected_bytes:
                raise ValueError(f"Truncated CHDF file {p}: {p.stat().st_size} < {expected_bytes}")

            mm = np.memmap(p, dtype=np.uint8, mode="r", offset=CHDF_HDR_SIZE)
            self._shards.append(
                {
                    "n_seqs": int(n_seqs),
                    "mm": mm,
                    "seq_len": int(seq_len),
                    "h_dtype": h_dtype,
                    "rec_tok_b": rec_tok_b,
                    "rec_tap_b": rec_tap_b,
                    "rec_scale_b": rec_scale_b,
                    "rec_tid_b": rec_tid_b,
                    "rec_stride": rec_stride,
                }
            )
            self.n_seqs += int(n_seqs)

        # Optional Think-ON / Think-OFF filtering index (when auto-splitting a single val shard)
        self.valid_seq_indices: np.ndarray
        if think_filter in ("think_on", "think_off"):
            keep = []
            for gi in range(self.n_seqs):
                toks = self._get_tokens_only(gi)
                has_think = bool(np.any(toks == TOK_THINK))
                if (think_filter == "think_on" and has_think) or (think_filter == "think_off" and not has_think):
                    keep.append(gi)
            self.valid_seq_indices = np.array(keep if keep else list(range(self.n_seqs)), dtype=np.int64)
        else:
            self.valid_seq_indices = np.arange(self.n_seqs, dtype=np.int64)

        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(self.valid_seq_indices.size)

    def _locate(self, g_idx: int) -> Tuple[Dict[str, Any], int]:
        rem = int(g_idx)
        for sh in self._shards:
            if rem < sh["n_seqs"]:
                return sh, rem * sh["rec_stride"]
            rem -= sh["n_seqs"]
        raise IndexError(g_idx)

    def _get_tokens_only(self, g_idx: int) -> np.ndarray:
        sh, base = self._locate(g_idx)
        return np.frombuffer(sh["mm"][base : base + sh["rec_tok_b"]], dtype="<i4")

    def _get_seq(
        self, g_idx: int
    ) -> Tuple[np.ndarray, torch.Tensor, Optional[np.ndarray], Optional[np.ndarray], int]:
        sh, base = self._locate(g_idx)
        mm = sh["mm"]
        sl = sh["seq_len"]
        toks = np.frombuffer(mm[base : base + sh["rec_tok_b"]], dtype="<i4")
        tap_off = base + sh["rec_tok_b"]
        scale_off = tap_off + sh["rec_tap_b"]
        tid_off = scale_off + sh["rec_scale_b"]
        tval_off = tid_off + sh["rec_tid_b"]

        if sh["h_dtype"] == CHDF_DTYPE_FP8_SCALED:
            taps_u8 = np.frombuffer(mm[tap_off:scale_off], dtype=np.uint8).reshape(
                sl, self.n_taps, self.hidden_dim
            )
            scales_f16 = np.frombuffer(mm[scale_off:tid_off], dtype="<f2").reshape(sl, FP8_SCALE_SLOTS)[:, : self.n_taps]
            # Keep raw bytes lightweight until slice in sample_multi_anchor_batch
            taps_payload = (taps_u8, scales_f16)
        else:
            taps_u16 = np.frombuffer(mm[tap_off:scale_off], dtype="<u2").reshape(sl, self.n_taps * self.hidden_dim)
            taps_payload = taps_u16

        if self.has_topk:
            topk_ids = np.frombuffer(mm[tid_off:tval_off], dtype="<i4").reshape(sl, self.topk)
            topk_vals = np.frombuffer(mm[tval_off : base + sh["rec_stride"]], dtype="<f2").reshape(sl, self.topk)
        else:
            topk_ids, topk_vals = None, None
        return toks, taps_payload, topk_ids, topk_vals, sl

    def _decode_taps_slice(self, taps_payload: Any, l_full: int, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(taps_payload, tuple):
            taps_u8, scales_f16 = taps_payload
            q_t = torch.from_numpy(taps_u8[:l_full].copy()).view(torch.float8_e4m3fn).to(torch.float32)
            s_t = torch.from_numpy(scales_f16[:l_full].astype(np.float32)).unsqueeze(-1)
            return (q_t * s_t).reshape(l_full, self.n_taps * self.hidden_dim).to(dtype)
        return torch.from_numpy(taps_payload[:l_full].copy()).view(torch.bfloat16).to(dtype)

    def _sample_valid_seq(self, l_ctx: int, m_pos: int, min_span: int = 1):
        best_nonempty = None
        last_item = None
        n_avail = int(self.valid_seq_indices.size)
        for _ in range(32):
            gi = int(self.valid_seq_indices[int(self.rng.integers(0, n_avail))])
            toks, taps_payload, topk_ids, topk_vals, sl = self._get_seq(gi)
            valid_pos = _valid_chdf_anchor_positions(
                toks, sl, l_ctx, m_pos, assistant_only=self.assistant_only, fallback_if_empty=False
            )
            last_item = (toks, taps_payload, topk_ids, topk_vals, sl)
            if valid_pos.size >= min_span:
                return toks, taps_payload, topk_ids, topk_vals, sl, valid_pos
            if valid_pos.size > 0 and (best_nonempty is None or valid_pos.size > best_nonempty[-1].size):
                best_nonempty = (toks, taps_payload, topk_ids, topk_vals, sl, valid_pos)
        if best_nonempty is not None:
            return best_nonempty
        assert last_item is not None
        toks, taps_payload, topk_ids, topk_vals, sl = last_item
        valid_pos = _valid_chdf_anchor_positions(
            toks, sl, l_ctx, m_pos, assistant_only=self.assistant_only, fallback_if_empty=True
        )
        return toks, taps_payload, topk_ids, topk_vals, sl, valid_pos

    def sample_multi_anchor_batch(
        self,
        batch_size: int,
        anchors_per_seq: int,
        ctx_len: int,
        block_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        kl_temp: float = 1.0,
    ) -> Dict[str, Any]:
        bsz = int(batch_size)
        n_anc = max(1, int(anchors_per_seq))
        m_pos = int(block_size) - 1
        l_ctx = int(min(ctx_len, max(4, self.seq_len - int(block_size) - 1)))

        seqs_data = []
        anc_pos_arr = np.empty((bsz, n_anc), dtype=np.int64)
        for b in range(bsz):
            toks, taps_payload, topk_ids, topk_vals, sl, valid_pos = self._sample_valid_seq(
                l_ctx, m_pos, min_span=n_anc
            )
            replace = valid_pos.size < n_anc
            anc_pos_arr[b] = np.sort(self.rng.choice(valid_pos, size=n_anc, replace=replace))
            seqs_data.append((toks, taps_payload, topk_ids, topk_vals, sl))

        l_full = int(max(l_ctx, int(anc_pos_arr.max())))
        n_blk = bsz * n_anc
        seq_taps_out = torch.empty((bsz, l_full, self.n_taps * self.hidden_dim), dtype=dtype)
        anc_ids_out = torch.empty((bsz, n_anc), dtype=torch.int64)
        gt_toks_out = torch.empty((n_blk, m_pos), dtype=torch.int64)
        valid_mask_out = torch.empty((n_blk, m_pos), dtype=torch.float32)
        t_ids_out = torch.empty((n_blk, m_pos, self.topk), dtype=torch.int64) if self.has_topk else None
        t_vals_out = torch.empty((n_blk, m_pos, self.topk), dtype=torch.float32) if self.has_topk else None

        for b, (toks, taps_payload, topk_ids, topk_vals, _sl) in enumerate(seqs_data):
            seq_taps_out[b] = self._decode_taps_slice(taps_payload, l_full, dtype)
            asst_1d = _compute_tekken_v15_assistant_mask_1d(toks) if self.assistant_only else (toks != TOK_EOS)
            for a in range(n_anc):
                ba = b * n_anc + a
                p = int(anc_pos_arr[b, a])
                anc_ids_out[b, a] = int(toks[p])
                gt_toks_out[ba] = torch.from_numpy(toks[p + 1 : p + 1 + m_pos].astype(np.int64))
                vm_slice = asst_1d[p + 1 : p + 1 + m_pos].astype(np.float32)
                if vm_slice.sum() < 0.5:
                    vm_slice = np.ones(m_pos, dtype=np.float32)
                valid_mask_out[ba] = torch.from_numpy(vm_slice)
                if self.has_topk and topk_ids is not None and topk_vals is not None:
                    t_ids_out[ba] = torch.from_numpy(topk_ids[p : p + m_pos].astype(np.int64))
                    t_vals_out[ba] = torch.from_numpy(topk_vals[p : p + m_pos].astype(np.float32))

        if self.has_topk and t_ids_out is not None and t_vals_out is not None:
            t_ids_out.clamp_(0, self.vocab_size - 1)
            if self._is_logprobs is None:
                max_v = float(t_vals_out.max().item())
                sum_exp = float(torch.exp(t_vals_out.clamp_max(0.0)).sum(dim=-1).max().item())
                self._is_logprobs = (max_v <= 1e-2) and (sum_exp <= 1.05)
            if self._is_logprobs and abs(float(kl_temp) - 1.0) < 1e-6:
                top_probs = torch.exp(t_vals_out.clamp_max(0.0))
                sum_k = top_probs.sum(dim=-1)
                p_tail = (1.0 - sum_k).clamp_min(0.0)
                tot = (sum_k + p_tail).clamp_min(1e-12)
                top_probs = top_probs / tot.unsqueeze(-1)
                p_tail = p_tail / tot
                log_p_tail = p_tail.clamp_min(1e-12).log()
            else:
                scaled = t_vals_out if abs(float(kl_temp) - 1.0) < 1e-6 else (t_vals_out / float(kl_temp))
                top_probs = F.softmax(scaled, dim=-1)
                p_tail = torch.zeros((n_blk, m_pos), dtype=torch.float32)
                log_p_tail = torch.full((n_blk, m_pos), -27.631021, dtype=torch.float32)
            y_top1 = t_ids_out[:, :, 0]
            if not self._printed_sanity:
                self._printed_sanity = True
                in_tk = (t_ids_out == gt_toks_out.unsqueeze(-1)).any(dim=-1).float().mean().item()
                t1_eq = (y_top1 == gt_toks_out).float().mean().item()
                fmt_kind = "exact-logprobs+tail" if self._is_logprobs else "topk-logits"
                dt_name = "FP8_E4M3" if self.hidden_dtype_code == CHDF_DTYPE_FP8_SCALED else "BF16"
                print(
                    f"[ChdfOfflineDataset sanity] taps={dt_name} mode={fmt_kind} K={self.topk} seqs={len(self)} | "
                    f"gt_in_topK={in_tk * 100.0:.2f}% | teacher_top1==gt={t1_eq * 100.0:.2f}%",
                    flush=True,
                )
        else:
            y_top1 = gt_toks_out
            t_ids_out = gt_toks_out.unsqueeze(-1)
            top_probs = torch.ones((n_blk, m_pos, 1), dtype=torch.float32)
            p_tail = torch.zeros((n_blk, m_pos), dtype=torch.float32)
            log_p_tail = torch.full((n_blk, m_pos), -27.631021, dtype=torch.float32)

        return {
            "seq_taps": seq_taps_out.to(device, non_blocking=True),
            "anchor_positions": torch.from_numpy(anc_pos_arr).to(device, non_blocking=True),
            "anchor_ids": anc_ids_out.to(device, non_blocking=True),
            "anchor_ids_flat": anc_ids_out.reshape(n_blk).to(device, non_blocking=True),
            "ctx_len": l_ctx,
            "gt_tokens": gt_toks_out.to(device, non_blocking=True),
            "valid_mask": valid_mask_out.to(device, non_blocking=True),
            "top_ids": t_ids_out.to(device, non_blocking=True),
            "top_probs": top_probs.to(device, non_blocking=True),
            "p_tail": p_tail.to(device, non_blocking=True),
            "log_p_tail": log_p_tail.to(device, non_blocking=True),
            "y_top1": y_top1.to(device, non_blocking=True),
            "has_topk": self.has_topk,
        }


# ============================================================================
# 6. IO Weight Extractor & Fast BF16-TensorCore H200 Teacher (`--dump-chdf0006`)
# ============================================================================
def _find_safetensors_index(model_dir: Path) -> Optional[Path]:
    for name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        cand = model_dir / name
        if cand.is_file():
            return cand
    for cand in sorted(model_dir.glob("*.safetensors.index.json")):
        if cand.is_file():
            return cand
    return None


def load_io_weights_only(
    io_source: str | Path,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    p = Path(io_source)
    target_dt = dtype if dtype is not None else (torch.bfloat16 if device.type == "cuda" else torch.float32)
    embed_keys = ("tok_embeddings.weight", "model.embed_tokens.weight", "embed_tokens.weight")
    lm_keys = ("output.weight", "lm_head.weight")

    def _pick(getter, avail_keys):
        emb, lm = None, None
        for k in embed_keys:
            if k in avail_keys:
                emb = getter(k)
                break
        for k in lm_keys:
            if k in avail_keys:
                lm = getter(k)
                break
        return emb, lm

    if p.is_file():
        if HAS_SAFETENSORS and p.suffix == ".safetensors":
            with st_safe_open(str(p), framework="pt", device="cpu") as f:
                emb, lm = _pick(f.get_tensor, set(f.keys()))
        else:
            blob = torch.load(p, map_location="cpu", weights_only=False)
            if isinstance(blob, dict) and "state_dict" in blob:
                blob = blob["state_dict"]
            emb, lm = _pick(blob.__getitem__, set(blob.keys()))
        if emb is None or lm is None:
            raise KeyError(f"Missing embed/lm_head keys in {p}")
        return emb.to(device=device, dtype=target_dt).contiguous(), lm.to(device=device, dtype=target_dt).contiguous()

    if p.is_dir():
        idx_p = _find_safetensors_index(p)
        if idx_p is not None and HAS_SAFETENSORS:
            wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
            emb, lm = None, None
            for k in embed_keys:
                if k in wmap:
                    with st_safe_open(str(p / wmap[k]), framework="pt", device="cpu") as f:
                        emb = f.get_tensor(k)
                    break
            for k in lm_keys:
                if k in wmap:
                    with st_safe_open(str(p / wmap[k]), framework="pt", device="cpu") as f:
                        lm = f.get_tensor(k)
                    break
            if emb is not None and lm is not None:
                return emb.to(device=device, dtype=target_dt).contiguous(), lm.to(device=device, dtype=target_dt).contiguous()

        # Accumulate across multiple shards (e.g. tok_embeddings in shard 3, output in shard 4!)
        emb, lm = None, None
        for sf in sorted(p.glob("*.safetensors")):
            if HAS_SAFETENSORS:
                with st_safe_open(str(sf), framework="pt", device="cpu") as f:
                    keys = set(f.keys())
                    if emb is None:
                        for k in embed_keys:
                            if k in keys:
                                emb = f.get_tensor(k)
                                break
                    if lm is None:
                        for k in lm_keys:
                            if k in keys:
                                lm = f.get_tensor(k)
                                break
                    if emb is not None and lm is not None:
                        return emb.to(device=device, dtype=target_dt).contiguous(), lm.to(device=device, dtype=target_dt).contiguous()
    raise FileNotFoundError(f"Could not load tok_embeddings & output weights from {io_source}")


def extract_io_weights_file(teacher_dir: str | Path, out_safetensors: str | Path) -> Dict[str, Any]:
    emb, lm = load_io_weights_only(teacher_dir, device=torch.device("cpu"), dtype=torch.bfloat16)
    out_p = Path(out_safetensors)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + f".tmp.{os.getpid()}")
    sd = {"tok_embeddings.weight": emb, "output.weight": lm}
    if HAS_SAFETENSORS:
        st_save_file(sd, str(tmp_p), metadata={"source": str(teacher_dir), "dtype": "bf16"})
    else:
        torch.save(sd, tmp_p)
    os.replace(tmp_p, out_p)
    return {"out_path": str(out_p), "shape": list(emb.shape), "gb": round(out_p.stat().st_size / (1024 ** 3), 3)}


_FP4_LUT_CACHE: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}


def dequant_mxfp4_weights(w_u8: torch.Tensor, scale_u8: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Exact OCP MXFP4 (E2M1 low/high nibble + UE8M0 block-32 scale) matching `src/kernels_mxfp4.cuh`."""
    key = (str(w_u8.device), torch.float32)
    lut = _FP4_LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
            device=w_u8.device,
        )
        _FP4_LUT_CACHE[key] = lut
    lo = lut[(w_u8 & 0x0F).to(torch.int64)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.int64)]
    w = torch.stack([lo, hi], dim=-1).reshape(w_u8.shape[0], -1)
    # Exact UE8M0: e in [1..254] -> 2^(e-127); e == 0 -> 2^-127 (src/kernels_mxfp4.cuh:35)
    scales = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0)
    w = w.view(w_u8.shape[0], scale_u8.shape[1], 32) * scales.unsqueeze(-1)
    return w.reshape(w_u8.shape[0], -1).to(out_dtype)


class FastH200NemoChonkOracle:
    """Exact `src/model.cu`-parity BF16-TensorCore + Triton-GDP + Bincount-Routed NemoChonk-Nano Oracle.

    Matches `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`consolidated-00001..00004.safetensors`) and
    `src/model.cu` / `src/kernels_*.cuh` on every tensor name, weight scale, activation, WideResidual
    reader/writer/discount, GDP Mamba-2 RMSNormGated, DSA Lightning Indexer, Shortcut-MoE, and 5-tap readout.
    """

    class _QuantLinear:
        def __init__(self, w: torch.Tensor) -> None:
            self.w = w

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.w.to(x.dtype))

    class _Reader:
        def __init__(self, model_dir: Path) -> None:
            self.dir = model_dir
            idx_p = _find_safetensors_index(model_dir)
            if idx_p is not None:
                self.wmap = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
            else:
                self.wmap = {}
                for sf in sorted(model_dir.glob("*.safetensors")):
                    with st_safe_open(str(sf), framework="pt", device="cpu") as f:
                        for k in f.keys():
                            self.wmap[k] = sf.name
            self._handles: Dict[str, Any] = {}

        def _open(self, fname: str):
            h = self._handles.get(fname)
            if h is None:
                h = st_safe_open(str(self.dir / fname), framework="pt", device="cpu")
                self._handles[fname] = h
            return h

        def has(self, key: str) -> bool:
            return key in self.wmap

        def get(self, key: str, device: torch.device) -> torch.Tensor:
            if key not in self.wmap:
                raise KeyError(f"Missing tensor {key!r} in {self.dir} (indexed {len(self.wmap)} tensors)")
            return self._open(self.wmap[key]).get_tensor(key).to(device=device, non_blocking=True)

        def get_linear(
            self,
            prefix: str,
            device: torch.device,
            out_dtype: torch.dtype,
            use_qscale_mxfp8: bool = True,
        ) -> "FastH200NemoChonkOracle._QuantLinear":
            """Load full-scale BF16 `.weight`; if `.qscale_weight` exists, apply exact load-time
            MXFP8 roundtrip matching `quantize_bf16_with_qscale_to_mxfp8_kernel` (`src/kernels_fp8.cuh:1218`)."""
            wk = f"{prefix}.weight"
            qsk = f"{prefix}.qscale_weight"
            w = self.get(wk, device)
            if use_qscale_mxfp8 and self.has(qsk) and hasattr(torch, "float8_e4m3fn"):
                s = self.get(qsk, device).float()  # [N, K/32] power-of-2 FP32 quantizer scale
                if s.ndim == 2 and w.ndim == 2 and s.shape[0] == w.shape[0] and (w.shape[1] == s.shape[1] * 32):
                    inv_s = torch.where(s == 0.0, torch.zeros_like(s), 1.0 / s)
                    wf = w.float().view(w.shape[0], s.shape[1], 32)
                    try:
                        wq = (wf * inv_s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
                        w = (wq * s.unsqueeze(-1)).reshape_as(w).to(out_dtype)
                    except Exception:
                        w = w.to(out_dtype)
                else:
                    w = w.to(out_dtype)
            else:
                w = w.to(out_dtype)
            return FastH200NemoChonkOracle._QuantLinear(w.contiguous())

    def __init__(self, model_dir: Path, device: torch.device, use_qscale_mxfp8: bool = True) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self.dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.use_qscale_mxfp8 = bool(use_qscale_mxfp8)
        self.params = json.loads((self.model_dir / "params.json").read_text(encoding="utf-8"))
        self.eps = float(self.params.get("norm_eps", 1e-5))
        res_cfg = self.params.get("residual") or {}
        wr = res_cfg.get("wide_residual") or self.params.get("wide_residual") or {}
        ret_cfg = wr.get("retention") or {}
        self.num_streams = int(wr.get("num_residuals", wr.get("num_streams", 3)))
        self.max_forget = float(ret_cfg.get("max_forget", wr.get("max_forget", 0.1)))
        self.clamp_scale = float(
            self.params.get("squared_relu_tanh_clamp_scale", self.params.get("act_clamp_scale", 16.0))
        )
        self.rdr = self._Reader(self.model_dir)
        self._expert_cache: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._cache_experts_on_gpu = device.type == "cuda"

        pattern = self.params.get("hybrid_layer_pattern") or self.params.get("hybrid_pattern") or NEMOCHONK_HYBRID_PATTERN
        mcfg = self.params.get("moe") or {}
        shortcut_moe_pos1 = bool(mcfg.get("shortcut_moe_pos1", True))
        self.blocks: List[Dict[str, Any]] = compile_nemochonk_blocks(pattern, shortcut_moe_pos1=shortcut_moe_pos1)

        def _load_conn(conn_pfx: str) -> Dict[str, torch.Tensor]:
            return {
                "read_logit": self.rdr.get(f"{conn_pfx}.reader.read_logit", device),
                "write_logit": self.rdr.get(f"{conn_pfx}.writer.write_logit", device),
                "retention_logit": self.rdr.get(f"{conn_pfx}.writer.discount.retention_logit", device),
            }

        def _load_gdp(p: str) -> Dict[str, Any]:
            return {
                "wq": self.rdr.get(f"{p}.attention.wq.weight", device).to(self.dtype),
                "wk": self.rdr.get(f"{p}.attention.wk.weight", device).to(self.dtype),
                "wv": self.rdr.get(f"{p}.attention.wv.weight", device).to(self.dtype),
                "wo": self.rdr.get(f"{p}.attention.wo.weight", device).to(self.dtype),
                "wo_gate": self.rdr.get(f"{p}.attention.wo_gate.weight", device).to(self.dtype),
                "w_decay": self.rdr.get(f"{p}.attention.w_decay.weight", device).to(self.dtype),
                "w_beta": self.rdr.get(f"{p}.attention.w_beta.weight", device).to(self.dtype),
                "q_conv1d": self.rdr.get(f"{p}.attention.q_conv1d.weight", device),
                "k_conv1d": self.rdr.get(f"{p}.attention.k_conv1d.weight", device),
                "v_conv1d": self.rdr.get(f"{p}.attention.v_conv1d.weight", device),
                "A_log": self.rdr.get(f"{p}.attention.decay.A_log", device),
                "dt_bias": self.rdr.get(f"{p}.attention.decay.dt_bias", device),
                "o_norm": self.rdr.get(f"{p}.attention.o_norm.weight", device),
            }

        def _load_dsa(p: str) -> Dict[str, Any]:
            return {
                "wq": self.rdr.get_linear(f"{p}.attention.wq", device, self.dtype, self.use_qscale_mxfp8),
                "wk": self.rdr.get_linear(f"{p}.attention.wk", device, self.dtype, self.use_qscale_mxfp8),
                "wv": self.rdr.get_linear(f"{p}.attention.wv", device, self.dtype, self.use_qscale_mxfp8),
                "wo": self.rdr.get_linear(f"{p}.attention.wo", device, self.dtype, self.use_qscale_mxfp8),
                "idx_q_norm_w": self.rdr.get(f"{p}.attention.indexer.q_input_norm.weight", device),
                "idx_q_norm_b": self.rdr.get(f"{p}.attention.indexer.q_input_norm.bias", device),
                "idx_wq_b": self.rdr.get_linear(f"{p}.attention.indexer.wq_b", device, self.dtype, self.use_qscale_mxfp8),
                "idx_wk": self.rdr.get(f"{p}.attention.indexer.wk.weight", device).to(self.dtype),
                "idx_k_norm_w": self.rdr.get(f"{p}.attention.indexer.k_norm.weight", device),
                "idx_k_norm_b": self.rdr.get(f"{p}.attention.indexer.k_norm.bias", device),
                "idx_weights_proj": self.rdr.get(f"{p}.attention.indexer.weights_proj.weight", device).to(self.dtype),
            }

        def _load_moe(p: str, has_shortcut: bool) -> Dict[str, Any]:
            n_exp = int(mcfg.get("num_experts", 512))
            for e in range(n_exp):
                for suf in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                    ek = f"{p}.experts.{e}.{suf}"
                    if not self.rdr.has(ek):
                        raise KeyError(f"Missing MoE expert tensor {ek!r} in {self.model_dir}")
            out: Dict[str, Any] = {
                "ffn_conn": _load_conn(f"{p}.ffn_connection"),
                "ffn_norm": self.rdr.get(f"{p}.ffn_norm.weight", device),
                "gate": self.rdr.get(f"{p}.gate.weight", device),
                "router_biases": self.rdr.get(f"{p}.router_biases", device),
                "down_proj": self.rdr.get(f"{p}.routed_expert_down_proj.weight", device).to(self.dtype),
                "routed_norm": self.rdr.get(f"{p}.routed_expert_norm.weight", device),
                "up_proj": self.rdr.get(f"{p}.routed_expert_up_proj.weight", device).to(self.dtype),
                "shared": {
                    "w1": self.rdr.get_linear(f"{p}.shared_experts.w1", device, self.dtype, self.use_qscale_mxfp8),
                    "w2": self.rdr.get_linear(f"{p}.shared_experts.w2", device, self.dtype, self.use_qscale_mxfp8),
                },
                "pfx": p,
            }
            if has_shortcut:
                out["shortcut_read_logit"] = self.rdr.get(f"{p}.shortcut_moe_reader.read_logit", device)
                out["shortcut_norm"] = self.rdr.get(f"{p}.shortcut_moe_pre_norm.weight", device)
            return out

        self.w: Dict[str, Any] = {
            "tok_embeddings": self.rdr.get("tok_embeddings.weight", device).to(self.dtype),
            "output": self.rdr.get("output.weight", device).to(self.dtype),
            "norm": self.rdr.get("norm.weight", device),
            "wide_residual_readout": self.rdr.get("wide_residual_readout.read_logit", device),
            "blocks": [],
        }

        for spec in self.blocks:
            p = f"layers.{spec['ckpt_layer_idx']}"
            kind = spec["kind"]
            bw: Dict[str, Any] = {"kind": kind, "ckpt_layer_idx": spec["ckpt_layer_idx"]}
            if kind in ("GDP", "SHORTCUT_MOE_GDP"):
                bw["attn_conn"] = _load_conn(f"{p}.attention_connection")
                bw["attn_norm"] = self.rdr.get(f"{p}.attention_norm.weight", device)
                bw["mixer"] = _load_gdp(p)
                if kind == "SHORTCUT_MOE_GDP":
                    bw["moe"] = _load_moe(p, has_shortcut=True)
            elif kind in ("DSA", "SHORTCUT_MOE_DSA"):
                bw["attn_conn"] = _load_conn(f"{p}.attention_connection")
                bw["attn_norm"] = self.rdr.get(f"{p}.attention_norm.weight", device)
                bw["mixer"] = _load_dsa(p)
                if kind == "SHORTCUT_MOE_DSA":
                    bw["moe"] = _load_moe(p, has_shortcut=True)
            elif kind == "DENSE_MLP":
                bw["ffn_conn"] = _load_conn(f"{p}.ffn_connection")
                bw["ffn_norm"] = self.rdr.get(f"{p}.ffn_norm.weight", device)
                bw["dense"] = {
                    "w1": self.rdr.get_linear(f"{p}.ffn.ffn.w1", device, self.dtype, self.use_qscale_mxfp8),
                    "w2": self.rdr.get_linear(f"{p}.ffn.ffn.w2", device, self.dtype, self.use_qscale_mxfp8),
                }
            elif kind == "MOE":
                bw["moe"] = _load_moe(p, has_shortcut=False)
            else:
                raise ValueError(f"Unsupported block kind {kind!r}")
            self.w["blocks"].append(bw)
        gc.collect()

    @staticmethod
    def _wide_read_norm(streams: torch.Tensor, read_logit: torch.Tensor, norm_w: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        """Exact `wide_residual_read_rmsnorm_kernel` (`src/kernels_misc.cuh:521-608`):
        alpha_s = bf16_round(sigmoid(read_logit_s)), mixed = bf16_round(sum_s alpha_s * stream_s), RMSNorm(mixed).
        """
        alpha = torch.sigmoid(read_logit.float())
        if out_dtype == torch.bfloat16:
            alpha = alpha.to(torch.bfloat16).float()
        x = torch.einsum("nsd,s->nd", streams.float(), alpha)
        if out_dtype == torch.bfloat16:
            x = x.to(torch.bfloat16).float()
        inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x * inv * norm_w.float()).to(out_dtype)

    @staticmethod
    def _wide_write(
        streams: torch.Tensor,
        upd: torch.Tensor,
        write_logit: torch.Tensor,
        ret_logit: torch.Tensor,
        max_forget: float,
        extra: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Exact `wide_residual_write_bf16_kernel` (`src/kernels_misc.cuh:2002-2064`):
        beta_s = 2 * sigmoid(write_logit_s), gamma_s = 1 - max_forget * sigmoid(-retention_logit_s).
        """
        gamma = 1.0 - float(max_forget) * torch.sigmoid(-ret_logit.float())
        beta = 2.0 * torch.sigmoid(write_logit.float())
        delta = upd.float() if extra is None else (upd.float() + extra.float())
        out = streams.float() * gamma.view(1, -1, 1) + delta.unsqueeze(1) * beta.view(1, -1, 1)
        return out.to(out_dtype) if out_dtype is not None else out

    @staticmethod
    def _clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
        """Exact SPEC.md §5.5 (`src/kernels_mxfp4.cuh:616`): ReLU(clamp_scale * tanh(x / clamp_scale))^2."""
        c = float(clamp_scale) * torch.tanh(x.float() / float(clamp_scale))
        return F.relu(c).square().to(x.dtype)

    @staticmethod
    def _rms_norm_gated(x: torch.Tensor, gate: torch.Tensor, w: torch.Tensor, eps: float, vd: int) -> torch.Tensor:
        """Exact Mamba-2 RMSNormGated (`src/kernels_gdp.cuh:353-370`):
        group_size=vd (64), norm_before_gate=False (SiLU gate BEFORE per-head RMSNorm!).
        """
        orig_shape = x.shape
        xf = x.to(torch.bfloat16).float().view(*orig_shape[:-1], -1, vd) if x.dtype == torch.bfloat16 else x.float().view(*orig_shape[:-1], -1, vd)
        gf = F.silu(gate.float()).view(*orig_shape[:-1], -1, vd)
        u = xf * gf
        inv = torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = u * inv * w.float().view(-1, vd)
        return y.view(*orig_shape).to(x.dtype)

    @torch.no_grad()
    def _run_gdp_batched(self, x: torch.Tensor, mw: Dict[str, Any]) -> torch.Tensor:
        gdp = self.params["gdp"]
        n_qk, n_v, kd, vd, nh, ck = (
            int(gdp["n_qk_heads"]), int(gdp["n_v_heads"]), int(gdp["qk_head_dim"]),
            int(gdp["v_head_dim"]), int(gdp["num_householder"]), int(gdp["conv_kernel_size"]),
        )
        lb = (gdp.get("decay") or {}).get("lower_bound")
        bsz, t_len, _ = x.shape
        mixed = torch.cat([F.linear(x, mw["wq"]), F.linear(x, mw["wk"]), F.linear(x, mw["wv"])], dim=-1)
        gate = F.linear(x, mw["wo_gate"])
        d_log = F.linear(x, mw["w_decay"])
        b_log = F.linear(x, mw["w_beta"]).view(bsz, t_len, n_v, nh)
        cw = torch.cat([mw["q_conv1d"], mw["k_conv1d"], mw["v_conv1d"]], dim=0)
        if cw.ndim == 3:
            cw = cw.squeeze(1)
        padded = F.pad(mixed.transpose(1, 2).float(), (ck - 1, 0))
        cout = F.conv1d(padded, cw.float().unsqueeze(1), groups=mixed.shape[2]).transpose(1, 2)
        mc = F.silu(cout).to(x.dtype)
        q, k, v = mc.split([n_qk * kd, n_qk * nh * kd, n_v * nh * vd], dim=-1)
        q = q.view(bsz, t_len, n_qk, kd).float()
        k = k.view(bsz, t_len, n_qk, nh, kd).float()
        v = v.view(bsz, t_len, n_v, nh, vd).float()
        g_log = -torch.exp(mw["A_log"].float()).view(1, 1, -1) * F.softplus(
            d_log.float() + mw["dt_bias"].float().view(1, 1, -1)
        )
        if lb is not None:
            g_log = g_log.clamp(min=float(lb))
        beta = torch.sigmoid(b_log.float())
        q = q / torch.sqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (kd ** -0.5)
        k = k / torch.sqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        if n_v != n_qk and (n_v % n_qk) == 0:
            rep = n_v // n_qk
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)
        eg = torch.exp(g_log)
        try:
            from triton_gdp_scan import gdp_recurrent_scan as _gdp_scan
        except ImportError:
            _gdp_scan = None
        if _gdp_scan is not None:
            outs = _gdp_scan(q, k, v, beta, eg, out_dtype=x.dtype)
        else:
            S = torch.zeros(bsz, n_v, vd, kd, dtype=torch.float32, device=x.device)
            outs = torch.empty(bsz, t_len, n_v, vd, dtype=x.dtype, device=x.device)
            for t in range(t_len):
                S = S * eg[:, t].view(bsz, n_v, 1, 1)
                for j in range(nh):
                    kj, vj, bj = k[:, t, :, j, :], v[:, t, :, j, :], beta[:, t, :, j].view(bsz, n_v, 1)
                    S = S + (bj * (vj - torch.einsum("bhvk,bhk->bhv", S, kj))).unsqueeze(-1) * kj.unsqueeze(-2)
                outs[:, t] = torch.einsum("bhvk,bhk->bhv", S, q[:, t]).to(x.dtype)
        return F.linear(self._rms_norm_gated(outs.reshape(bsz, t_len, n_v * vd), gate, mw["o_norm"], self.eps, vd), mw["wo"])

    @torch.no_grad()
    def _run_dsa_batched(self, x_3d: torch.Tensor, mw: Dict[str, Any]) -> torch.Tensor:
        """Fast BF16 SDPA for DSA layers (NoPE, 16Q/1KV, hd=256; exact dense causal for L<=topk else top-k)."""
        dsa = self.params["dsa"]
        nh, n_kvh, hd, topk = (
            int(self.params["n_heads"]),
            int(self.params.get("n_kv_heads", 1)),
            int(self.params["head_dim"]),
            int(dsa["topk"]),
        )
        ih, idim = int(dsa["n_heads"]), int(dsa["head_dim"])
        ieps = float(dsa.get("norm_eps", 1e-6))
        bsz, t_len, _ = x_3d.shape
        x_flat = x_3d.reshape(bsz * t_len, -1)
        q = mw["wq"].forward(x_flat).view(bsz, t_len, nh, hd).transpose(1, 2)
        k = mw["wk"].forward(x_flat).view(bsz, t_len, n_kvh, hd).transpose(1, 2)
        v = mw["wv"].forward(x_flat).view(bsz, t_len, n_kvh, hd).transpose(1, 2)
        if n_kvh != nh:
            rep = nh // n_kvh
            k_exp = k.repeat_interleave(rep, dim=1)
            v_exp = v.repeat_interleave(rep, dim=1)
        else:
            k_exp, v_exp = k, v
        if t_len <= topk:
            aout = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
            aout = aout.transpose(1, 2).contiguous().view(bsz * t_len, nh * hd)
            return mw["wo"].forward(aout).view(bsz, t_len, -1)

        # Sparse top-k path for t_len > topk (matches `src/kernels_dsa.cuh` & `src/model.cu:9390-9500`)
        outs = []
        q_pos = torch.arange(t_len, device=x_3d.device).unsqueeze(1)
        k_pos = torch.arange(t_len, device=x_3d.device).unsqueeze(0)
        cmask = k_pos > q_pos
        ws = (idim ** -0.5) * (ih ** -0.5)  # 1/sqrt(512) = 0.04419417...
        sm = hd ** -0.5
        for b in range(bsz):
            xb = x_3d[b]
            qb = q[b].transpose(0, 1).float()  # [T, nh, hd]
            kb = k[b, 0].float()               # [T, hd] (MQA n_kv_heads=1)
            vb = v[b, 0].float()
            qin = F.layer_norm(xb.float(), (xb.shape[-1],), mw["idx_q_norm_w"].float(), mw["idx_q_norm_b"].float(), ieps).to(xb.dtype)
            iq = mw["idx_wq_b"].forward(qin).view(t_len, ih, idim).float()
            ik = F.layer_norm(F.linear(xb, mw["idx_wk"]).float(), (idim,), mw["idx_k_norm_w"].float(), mw["idx_k_norm_b"].float(), ieps)
            iw = F.linear(xb, mw["idx_weights_proj"]).float() * ws
            scores = (F.relu(torch.einsum("thd,sd->ths", iq, ik)) * iw.unsqueeze(-1)).sum(dim=1)
            scores = scores.masked_fill(cmask, float("-inf"))
            tk_idx = torch.topk(scores, k=topk, dim=-1).indices
            al = (torch.einsum("thd,tsd->ths", qb, kb[tk_idx]) * sm).masked_fill(~(tk_idx <= q_pos).unsqueeze(1), float("-inf"))
            ab = torch.einsum("ths,tsd->thd", F.softmax(al, dim=-1), vb[tk_idx]).to(xb.dtype).reshape(t_len, nh * hd)
            outs.append(mw["wo"].forward(ab))
        return torch.stack(outs, dim=0)

    @torch.no_grad()
    def _run_moe_fast_bf16(self, sh_in: torch.Tensor, rt_in: torch.Tensor, mw: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Contiguous `argsort`/`bincount` MoE routing + BF16 TensorCore MXFP4 dequant GEMMs (5-8x faster on H200!)."""
        mcfg = self.params["moe"]
        topk = int(mcfg["num_experts_per_tok"])
        n_exp = int(mcfg.get("num_experts", 512))
        rscale = float(mcfg["routed_scale"])
        bspace = mcfg.get("router_bias_space", "score")

        rlog = F.linear(rt_in.float(), mw["gate"].float())
        sc = torch.sigmoid(rlog)
        keys = (rlog + mw["router_biases"].float()) if bspace == "logit" else (sc + mw["router_biases"].float())
        tk_ids = torch.topk(keys, k=topk, dim=-1, sorted=True).indices  # [N, K]
        tk_w = sc.gather(1, tk_ids)
        denom = tk_w.sum(dim=-1, keepdim=True)
        tk_w = torch.where(denom > 0.0, tk_w / denom.clamp_min(1e-30) * rscale, torch.zeros_like(tk_w)).to(self.dtype)

        lat = F.linear(rt_in, mw["down_proj"])  # [N, d_lat] BF16
        n_tok, d_lat = lat.shape

        # Single GPU sort + single CPU bincount transfer eliminates 512x torch.where GPU scans!
        flat_e = tk_ids.reshape(-1)
        order = torch.argsort(flat_e)
        sorted_tok = order // topk
        sorted_w = tk_w.reshape(-1)[order].unsqueeze(-1)
        lat_sorted = lat.index_select(0, sorted_tok)
        counts = torch.bincount(flat_e, minlength=n_exp).cpu().tolist()

        out_sorted = torch.empty_like(lat_sorted)
        pfx = mw["pfx"]
        off = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            end = off + cnt
            ck = (pfx, e)
            cached = self._expert_cache.get(ck)
            if cached is None:
                cached = (
                    self.rdr.get(f"{pfx}.experts.{e}.w1.weight", rt_in.device),
                    self.rdr.get(f"{pfx}.experts.{e}.w1.weight_scale", rt_in.device),
                    self.rdr.get(f"{pfx}.experts.{e}.w2.weight", rt_in.device),
                    self.rdr.get(f"{pfx}.experts.{e}.w2.weight_scale", rt_in.device),
                )
                if self._cache_experts_on_gpu:
                    self._expert_cache[ck] = cached
            w1_u8, w1_s, w2_u8, w2_s = cached
            w1_bf = dequant_mxfp4_weights(w1_u8, w1_s, self.dtype)
            w2_bf = dequant_mxfp4_weights(w2_u8, w2_s, self.dtype)
            xe = lat_sorted[off:end]
            he = self._clamped_relu2(F.linear(xe, w1_bf), self.clamp_scale)
            out_sorted[off:end] = F.linear(he, w2_bf) * sorted_w[off:end]
            off = end

        rlat = torch.zeros((n_tok, d_lat), dtype=torch.float32, device=rt_in.device)
        rlat.index_add_(0, sorted_tok, out_sorted.float())
        rout = F.linear(rms_norm(rlat.to(self.dtype), mw["routed_norm"], self.eps), mw["up_proj"])
        sh_h = self._clamped_relu2(mw["shared"]["w1"].forward(sh_in), self.clamp_scale)
        sout = mw["shared"]["w2"].forward(sh_h)
        return rout, sout

    @torch.no_grad()
    def forward_taps_batched(
        self,
        token_ids_2d: torch.Tensor,
        tap_ckpt_ids: Sequence[int] = DEFAULT_NEMOCHONK_READOUT_TAPS[:4],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run all 44 physical NemoChonk blocks and capture exact 5-tap readouts matching `src/model.cu`:
        - Taps 0..3: `d_normed_` right before the mixer at `ckpt_layer_idx in tap_ckpt_ids` (default `[5, 21, 39, 57]`)
        - Tap 4    : `h_final = wide_read_norm(streams, wide_residual_readout, norm)` (ckpt_layer_idx `72`)
        """
        bsz, seq_len = token_ids_2d.shape
        n_tok = bsz * seq_len
        emb = F.embedding(token_ids_2d.reshape(n_tok), self.w["tok_embeddings"])
        streams = emb.unsqueeze(1).repeat(1, self.num_streams, 1).contiguous()
        tap_list = [int(x) for x in tap_ckpt_ids]
        tap_set = set(tap_list)
        captured: Dict[int, torch.Tensor] = {}

        for bw in self.w["blocks"]:
            kind = bw["kind"]
            ckpt_idx = int(bw["ckpt_layer_idx"])

            if kind in ("GDP", "SHORTCUT_MOE_GDP", "DSA", "SHORTCUT_MOE_DSA"):
                ac = bw["attn_conn"]
                mixer_in = self._wide_read_norm(streams, ac["read_logit"], bw["attn_norm"], self.eps, self.dtype)
                if ckpt_idx in tap_set:
                    captured[ckpt_idx] = mixer_in.view(bsz, seq_len, -1)

                sc_in = (
                    self._wide_read_norm(
                        streams, bw["moe"]["shortcut_read_logit"], bw["moe"]["shortcut_norm"], self.eps, self.dtype
                    )
                    if "moe" in bw
                    else None
                )
                if kind in ("GDP", "SHORTCUT_MOE_GDP"):
                    m_out = self._run_gdp_batched(mixer_in.view(bsz, seq_len, -1), bw["mixer"]).reshape(n_tok, -1)
                else:
                    m_out = self._run_dsa_batched(mixer_in.view(bsz, seq_len, -1), bw["mixer"]).reshape(n_tok, -1)
                streams = self._wide_write(
                    streams, m_out, ac["write_logit"], ac["retention_logit"], self.max_forget, out_dtype=self.dtype
                )

                if "moe" in bw:
                    assert sc_in is not None
                    fc = bw["moe"]["ffn_conn"]
                    shin = self._wide_read_norm(streams, fc["read_logit"], bw["moe"]["ffn_norm"], self.eps, self.dtype)
                    rout, sout = self._run_moe_fast_bf16(shin, sc_in, bw["moe"])
                    streams = self._wide_write(
                        streams, rout, fc["write_logit"], fc["retention_logit"], self.max_forget,
                        extra=sout, out_dtype=self.dtype,
                    )
            elif kind == "DENSE_MLP":
                fc = bw["ffn_conn"]
                fin = self._wide_read_norm(streams, fc["read_logit"], bw["ffn_norm"], self.eps, self.dtype)
                fout = bw["dense"]["w2"].forward(self._clamped_relu2(bw["dense"]["w1"].forward(fin), self.clamp_scale))
                streams = self._wide_write(
                    streams, fout, fc["write_logit"], fc["retention_logit"], self.max_forget, out_dtype=self.dtype
                )
            elif kind == "MOE":
                fc = bw["moe"]["ffn_conn"]
                fin = self._wide_read_norm(streams, fc["read_logit"], bw["moe"]["ffn_norm"], self.eps, self.dtype)
                rout, sout = self._run_moe_fast_bf16(fin, fin, bw["moe"])
                streams = self._wide_write(
                    streams, rout, fc["write_logit"], fc["retention_logit"], self.max_forget,
                    extra=sout, out_dtype=self.dtype,
                )

        missing = [cid for cid in tap_list if cid not in captured]
        if missing:
            raise ValueError(
                f"Failed to capture requested tap ckpt_layer_ids={missing} (got {sorted(captured.keys())}, "
                f"valid mixer ckpt_layer_ids={[b['ckpt_layer_idx'] for b in self.blocks if b['mixer_idx'] >= 0]})"
            )
        h_final = self._wide_read_norm(
            streams, self.w["wide_residual_readout"], self.w["norm"], self.eps, self.dtype
        ).view(bsz, seq_len, -1)
        taps = torch.stack([captured[cid] for cid in tap_list] + [h_final], dim=2)  # [B, L, 5, D]
        return taps, h_final


# Built-in real Tekken v15 prompts (verified against `NemoChonk-Nano-95B-A7B-Preview/tekken.json`)
PARITY_TEKKEN_PROMPTS: Tuple[Tuple[str, List[int]], ...] = (
    (
        "english_capitals",
        [
            1, 2599, 9056, 1398, 10188, 1460, 13125, 1044, 1327, 9056,
            1398, 26048, 1460, 19639, 1044, 1327, 9056, 1398, 36096, 1460,
            32709, 1044, 1413, 1327, 9056, 1398, 14756, 1460, 57907, 1046,
        ],
    ),
    (
        "python_fibonacci",
        [
            1, 2884, 17973, 83009, 4444, 3620, 1257, 1414, 1309, 9076,
            1032, 1049, 1708, 1283, 2928, 1309, 1010, 1257, 2928, 17973,
            83009, 4444, 1389, 1032, 1049, 1041, 1677, 17973, 83009, 4444,
            1389, 1032, 1050, 1472,
        ],
    ),
)


@torch.no_grad()
def verify_oracle_parity(
    oracle: FastH200NemoChonkOracle,
    tap_ids_4: Sequence[int] = DEFAULT_NEMOCHONK_READOUT_TAPS[:4],
    ref_json_path: Optional[Path] = None,
    min_top1_agree: float = 0.98,
    max_nll: float = 6.5,
    topk: int = 64,
    check_nll: bool = True,
) -> Dict[str, Any]:
    """Run 2 short prompts through `FastH200NemoChonkOracle` and verify zero NaNs, finite taps,
    finite monotonic Top-64 logprobs, sensible next-token NLL, and optional >98% reference top-1 parity."""
    lm_w = oracle.w["output"]
    vocab_size = int(lm_w.shape[0])

    prompt_records: List[Dict[str, Any]] = []
    if ref_json_path is not None and Path(ref_json_path).is_file():
        ref_blob = json.loads(Path(ref_json_path).read_text(encoding="utf-8"))
        items = ref_blob.get("prompts", ref_blob) if isinstance(ref_blob, dict) else ref_blob
        for idx, it in enumerate(items):
            prompt_records.append(
                {
                    "name": str(it.get("name", f"ref_{idx}")),
                    "token_ids": [int(x) for x in it["token_ids"]],
                    "ref_top1": [int(x) for x in it["ref_top1"]] if "ref_top1" in it else None,
                }
            )
    else:
        for name, ids in PARITY_TEKKEN_PROMPTS:
            # Clamp safely if running on a tiny synthetic self-test vocab
            safe_ids = [int(t) if int(t) < vocab_size else (int(t) % max(4, vocab_size - 2)) + 2 for t in ids]
            prompt_records.append({"name": name, "token_ids": safe_ids, "ref_top1": None})

    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    total_agree = 0
    total_compared = 0
    nlls: List[float] = []

    for rec in prompt_records:
        ids = rec["token_ids"]
        tok_t = torch.tensor([ids], dtype=torch.int64, device=oracle.device)
        taps_5d, h_final = oracle.forward_taps_batched(tok_t, tap_ckpt_ids=tap_ids_4)

        if not torch.isfinite(taps_5d).all():
            raise RuntimeError(f"Oracle parity FAIL on {rec['name']}: non-finite values in 5-tap tensor!")
        if not torch.isfinite(h_final).all():
            raise RuntimeError(f"Oracle parity FAIL on {rec['name']}: non-finite values in h_final!")

        tap_rms = [float(taps_5d[0, :, s, :].float().pow(2).mean().sqrt().item()) for s in range(5)]
        for s, rms_v in enumerate(tap_rms):
            if not (1e-4 < rms_v < 1e4):
                raise RuntimeError(f"Oracle parity FAIL on {rec['name']}: degenerate tap[{s}] RMS={rms_v:.4g}")

        k_eff = min(int(topk), vocab_size)
        tk_ids_np, tk_lp_np = _extract_topk_logprobs_chunked(h_final, lm_w, topk=k_eff, chunk_size=64)
        if not np.all(np.isfinite(tk_lp_np)):
            raise RuntimeError(f"Oracle parity FAIL on {rec['name']}: non-finite Top-{k_eff} logprobs!")
        if float(tk_lp_np.max()) > 1e-3:
            raise RuntimeError(f"Oracle parity FAIL on {rec['name']}: logprob > 0 ({float(tk_lp_np.max()):.4f})!")
        # Verify monotonic non-increasing logprobs & valid probability mass
        if k_eff > 1 and np.any(np.diff(tk_lp_np.astype(np.float32), axis=-1) > 2e-2):
            raise RuntimeError(f"Oracle parity FAIL on {rec['name']}: Top-{k_eff} logprobs not descending!")
        sum_p = np.exp(np.clip(tk_lp_np.astype(np.float32), -40.0, 0.0)).sum(axis=-1)
        if float(sum_p.max()) > 1.02:
            raise RuntimeError(f"Oracle parity FAIL on {rec['name']}: sum(top-K probs)={float(sum_p.max()):.4f} > 1.02!")

        # Exact teacher-forced next-token NLL (positions 0..L-2 predicting 1..L-1)
        logits_f = F.linear(h_final[0, :-1].to(lm_w.dtype), lm_w).float()
        tgt = tok_t[0, 1:]
        nll = float(F.cross_entropy(logits_f, tgt).item())
        nlls.append(nll)
        pred_top1 = tk_ids_np[0, :, 0].tolist()

        agree_ratio: Optional[float] = None
        if rec["ref_top1"] is not None:
            ref_t1 = rec["ref_top1"]
            m = min(len(ref_t1), len(pred_top1))
            hits = sum(1 for i in range(m) if pred_top1[i] == ref_t1[i])
            total_agree += hits
            total_compared += m
            agree_ratio = hits / float(max(1, m))

        results.append(
            {
                "name": rec["name"],
                "seq_len": len(ids),
                "tap_rms": [round(x, 4) for x in tap_rms],
                "mean_top1_prob": round(float(np.exp(tk_lp_np[0, :, 0].astype(np.float32)).mean()), 4),
                "mean_topk_mass": round(float(sum_p.mean()), 4),
                "teacher_forced_nll": round(nll, 4),
                "top1_pred_tail8": pred_top1[-8:],
                "ref_top1_agreement": round(agree_ratio, 4) if agree_ratio is not None else None,
            }
        )

    mean_nll = float(sum(nlls) / max(1, len(nlls)))
    if check_nll and vocab_size >= 100000 and mean_nll > float(max_nll):
        raise RuntimeError(
            f"Oracle parity FAIL: mean teacher-forced NLL={mean_nll:.3f} > {max_nll:.2f} "
            f"(random vocab={vocab_size} is {math.log(vocab_size):.2f}); forward pass likely mismatched!"
        )

    overall_agree: Optional[float] = None
    if total_compared > 0:
        overall_agree = total_agree / float(total_compared)
        if overall_agree < float(min_top1_agree):
            raise RuntimeError(
                f"Oracle parity FAIL: top-1 agreement {overall_agree * 100:.2f}% < {min_top1_agree * 100:.2f}% "
                f"({total_agree}/{total_compared})"
            )

    return {
        "status": "PASS",
        "indexed_tensors": len(oracle.rdr.wmap),
        "num_blocks": len(oracle.blocks),
        "tap_layers": [int(x) for x in tap_ids_4] + [int(oracle.params.get("n_layers", 72))],
        "mean_nll": round(mean_nll, 4),
        "overall_ref_top1_agreement": round(overall_agree, 4) if overall_agree is not None else None,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "prompts": results,
    }


def _read_token_file_for_dump(in_path: Path) -> Tuple[np.ndarray, int, int, int, str]:
    with open(in_path, "rb") as fp:
        magic = fp.read(8)
    if magic == b"CHTK0001":
        with open(in_path, "rb") as fp:
            hdr = fp.read(32)
        _, n_seqs, seq_len, vocab_size, _, _ = struct.unpack("<8sIIIIQ", hdr)
        mm = np.memmap(in_path, dtype="<i4", mode="r", offset=32, shape=(int(n_seqs), int(seq_len)))
        return mm, int(n_seqs), int(seq_len), int(vocab_size), "CHTK0001"
    if magic == DF3R_MAGIC:
        with open(in_path, "rb") as fp:
            hdr = fp.read(DF3R_HEADER_SIZE)
        _, _, n_seqs, seq_len, vocab_size, *_ = struct.unpack(DF3R_HEADER_FMT, hdr)
        mm = np.memmap(in_path, dtype="<u4", mode="r", offset=DF3R_HEADER_SIZE, shape=(int(n_seqs), int(seq_len)))
        return mm, int(n_seqs), int(seq_len), int(vocab_size), "DF3R0001"
    raise ValueError(f"Unsupported token file magic {magic!r} in {in_path}")


@torch.no_grad()
def _extract_topk_logprobs_chunked(
    h_final: torch.Tensor,  # [B, L, D]
    lm_w: torch.Tensor,     # [V, D]
    topk: int = 64,
    chunk_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact descending Top-64 full-vocab log-probabilities `log_p_k = z_k - logsumexp(z)` (FP16 <= 0.0)."""
    bsz, seq_len, dim = h_final.shape
    n_tot = bsz * seq_len
    w_mat = lm_w.to(device=h_final.device, dtype=torch.bfloat16 if h_final.device.type == "cuda" else torch.float32)
    h_mat = h_final.reshape(n_tot, dim).to(dtype=w_mat.dtype)
    k_eff = min(int(topk), int(w_mat.shape[0]))
    out_ids = np.empty((n_tot, k_eff), dtype="<i4")
    out_lp = np.empty((n_tot, k_eff), dtype="<f2")
    for off in range(0, n_tot, max(1, int(chunk_size))):
        end = min(n_tot, off + int(chunk_size))
        logits = F.linear(h_mat[off:end], w_mat).float()
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        tv, ti = torch.topk(logits, k=k_eff, dim=-1, largest=True, sorted=True)
        logp = (tv - lse).clamp_max(0.0)
        out_ids[off:end] = ti.to(torch.int32).cpu().numpy()
        out_lp[off:end] = logp.to(torch.float16).cpu().numpy()
    return out_ids.reshape(bsz, seq_len, k_eff), out_lp.reshape(bsz, seq_len, k_eff)


def _encode_taps_fp8_scaled(taps_5d: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize `[B, L, 5, D]` taps to FP8_E4M3 + 16B-aligned per-tap FP16 scales (2x smaller NVMe!)."""
    bsz, seq_len, n_taps, dim = taps_5d.shape
    tf = taps_5d.float()
    amax = tf.abs().amax(dim=-1, keepdim=True)  # [B, L, 5, 1]
    scale = (amax / 448.0).clamp_min(1e-8)
    q_u8 = (tf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    scales_pad = np.zeros((bsz, seq_len, FP8_SCALE_SLOTS), dtype="<f2")
    scales_pad[:, :, :n_taps] = scale.squeeze(-1).to(torch.float16).cpu().numpy()
    return np.ascontiguousarray(q_u8, dtype=np.uint8), np.ascontiguousarray(scales_pad, dtype="<f2")


@torch.no_grad()
def dump_chdf0006_from_tokens(
    in_path: Path,
    out_path: Path,
    oracle: FastH200NemoChonkOracle,
    tap_ids_4: Sequence[int] = DEFAULT_NEMOCHONK_READOUT_TAPS[:4],
    batch_size: int = 12,
    topk: int = 64,
    tap_dtype: str = "fp8",
    lm_chunk_size: int = 512,
) -> Dict[str, Any]:
    tok_mm, n_seqs, seq_len, _, in_magic = _read_token_file_for_dump(in_path)
    lm_w = oracle.w["output"]
    vocab_size, hidden_dim = int(lm_w.shape[0]), int(lm_w.shape[1])
    use_fp8 = tap_dtype.lower() == "fp8"
    h_dtype_code = CHDF_DTYPE_FP8_SCALED if use_fp8 else CHDF_DTYPE_BF16
    n_taps = 5

    tap_bytes = (seq_len * n_taps * hidden_dim) if use_fp8 else (seq_len * n_taps * hidden_dim * 2)
    scale_bytes = (seq_len * FP8_SCALE_SLOTS * 2) if use_fp8 else 0
    rec_stride = seq_len * 4 + tap_bytes + scale_bytes + seq_len * topk * 4 + seq_len * topk * 2
    expected_bytes = CHDF_HDR_SIZE + n_seqs * rec_stride

    print(
        f"\n=== train_dflash_v13.py --dump-chdf0006 ===\n"
        f"  In  : {in_path} ({in_magic}, n_seqs={n_seqs:,}, L={seq_len}, tot={n_seqs * seq_len:,} tok)\n"
        f"  Out : {out_path} (tap_dtype={tap_dtype.upper()}, K={topk} exact logprobs+tail, bs={batch_size}, "
        f"size={expected_bytes / (1024 ** 3):.2f} GiB)",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_name(out_path.name + f".tmp.{os.getpid()}")
    hdr = struct.pack(
        CHDF_HDR_FMT, CHDF_MAGIC_V6, n_seqs, seq_len, hidden_dim, n_taps, topk, vocab_size, h_dtype_code, b"\x00" * 28
    )
    t0 = time.perf_counter()
    written = 0
    try:
        with open(tmp_p, "wb") as fp:
            fp.write(hdr)
            for start in range(0, n_seqs, max(1, int(batch_size))):
                end = min(n_seqs, start + max(1, int(batch_size)))
                batch_toks_np = np.ascontiguousarray(tok_mm[start:end], dtype="<i4")
                batch_ids = torch.from_numpy(batch_toks_np.astype(np.int64)).to(device=oracle.device, dtype=torch.int64)

                taps_5d, h_final = oracle.forward_taps_batched(batch_ids, tap_ids_4)
                if start == 0:
                    if not torch.isfinite(taps_5d).all() or not torch.isfinite(h_final).all():
                        raise RuntimeError(f"Non-finite oracle taps/h_final on first batch of {in_path}!")
                topk_ids_np, topk_lp_np = _extract_topk_logprobs_chunked(
                    h_final, lm_w, topk=topk, chunk_size=lm_chunk_size
                )
                if start == 0 and not np.all(np.isfinite(topk_lp_np)):
                    raise RuntimeError(f"Non-finite Top-{topk} logprobs on first batch of {in_path}!")
                if use_fp8:
                    taps_q_np, scales_np = _encode_taps_fp8_scaled(taps_5d)
                else:
                    taps_bf_np = np.ascontiguousarray(
                        taps_5d.reshape(end - start, seq_len, n_taps * hidden_dim)
                        .to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy(),
                        dtype="<u2",
                    )

                prev_w = written
                for bi in range(end - start):
                    fp.write(batch_toks_np[bi].tobytes())
                    if use_fp8:
                        fp.write(taps_q_np[bi].tobytes())
                        fp.write(scales_np[bi].tobytes())
                    else:
                        fp.write(taps_bf_np[bi].tobytes())
                    fp.write(topk_ids_np[bi].tobytes())
                    fp.write(topk_lp_np[bi].tobytes())
                    written += 1

                if prev_w == 0 or (written // 48) > (prev_w // 48) or written == n_seqs:
                    el = max(1e-6, time.perf_counter() - t0)
                    tps = (written * seq_len) / el
                    eta = ((n_seqs - written) * seq_len) / max(1e-6, tps)
                    print(
                        f"  [CHDF0006] seq {written:5d}/{n_seqs} ({100.0 * written / n_seqs:5.1f}%) | "
                        f"{tps:,.0f} tok/s | elapsed={el:.1f}s | ETA={eta:.1f}s",
                        flush=True,
                    )
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_p, out_path)
    except Exception:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
        raise

    el_tot = time.perf_counter() - t0
    return {
        "in_path": str(in_path),
        "out_path": str(out_path),
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "topk": topk,
        "tap_dtype": tap_dtype,
        "gib": round(out_path.stat().st_size / (1024 ** 3), 3),
        "elapsed_sec": round(el_tot, 2),
        "tok_per_sec": round((n_seqs * seq_len) / max(1e-6, el_tot), 1),
    }


# ============================================================================
# 7. Context Curriculum, 15% Sliding-Window Wraparound Aug & Stage 1/2 Steps
# ============================================================================
def sample_curriculum_ctx_len(
    step: int,
    total_steps: int,
    max_ctx_len: int,
    seq_len: int,
    block_size: int,
    rng: random.Random,
    stage: int = 1,
) -> int:
    """Context curriculum ramping to `ctx_len=1536..2048` (clamped cleanly for shorter sequences)."""
    hard_max = max(8, min(int(max_ctx_len), int(seq_len) - int(block_size) - 1))
    if hard_max <= 512:
        return hard_max
    if stage == 2:
        cands = [c for c in (1536, 2048, 2048, 2048) if c <= hard_max] or [hard_max]
        return min(hard_max, rng.choice(cands))
    prog = float(step) / float(max(1, total_steps))
    if prog < 0.20:
        cands = [c for c in (512, 1024, 1536) if c <= hard_max] or [hard_max]
    elif prog < 0.60:
        cands = [c for c in (1024, 1536, 2048) if c <= hard_max] or [hard_max]
    else:
        cands = [c for c in (1536, 2048, 2048, 2048) if c <= hard_max] or [hard_max]
    return min(hard_max, rng.choice(cands))


def make_sliding_window_wraparound_aug(
    bsz: int,
    n_anc: int,
    l_ctx: int,
    prob: float,
    device: torch.device,
    rng: random.Random,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """15% Sliding-Window Wraparound Augmentation: RoPE shift in [2048, 65536] + left-edge eviction."""
    if prob <= 0.0 or rng.random() >= prob:
        return None, None
    shifts = [rng.randint(2048, 65536) for _ in range(bsz)]
    pos_shift = torch.tensor(shifts, dtype=torch.int64, device=device)
    max_drop = max(0, l_ctx // 4)
    drops = [rng.randint(0, max_drop) if max_drop > 0 else 0 for _ in range(bsz * n_anc)]
    ctx_left_drop = torch.tensor(drops, dtype=torch.int64, device=device)
    return pos_shift, ctx_left_drop


@torch.no_grad()
def _chunked_topk_lm_head(
    h: torch.Tensor,
    lm_head_w: torch.Tensor,
    k: int = 2,
    chunk_size: int = 256,
) -> torch.Tensor:
    n_blk, m_pos, dim = h.shape
    n_tok = n_blk * m_pos
    device = h.device
    flat_h = h.reshape(n_tok, dim)
    use_bf16 = device.type == "cuda" or flat_h.dtype == torch.bfloat16 or lm_head_w.dtype == torch.bfloat16
    gdt = torch.bfloat16 if use_bf16 else torch.float32
    lm_g = lm_head_w if lm_head_w.dtype == gdt else lm_head_w.to(gdt)
    k_eff = min(int(k), int(lm_g.shape[0]))
    out = torch.empty((n_tok, k_eff), dtype=torch.int64, device=device)
    for off in range(0, n_tok, chunk_size):
        end = min(n_tok, off + chunk_size)
        hc = flat_h[off:end]
        logits = F.linear(hc if hc.dtype == gdt else hc.to(gdt), lm_g).float()
        out[off:end] = torch.topk(logits, k=k_eff, dim=-1, largest=True, sorted=True).indices
    return out.view(n_blk, m_pos, k_eff)


def run_stage1_step(
    model: DFlashV13Model,
    batch: Dict[str, Any],
    block_size: int,
    lm_chunk_size: int,
    wrap_aug_prob: float,
    rng: random.Random,
    w_fkl: float = 0.55,
    w_rkl: float = 0.25,
    w_ce: float = 0.20,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    device = batch["seq_taps"].device
    use_amp = device.type == "cuda"
    has_topk = bool(batch.get("has_topk", True))
    bsz, n_anc = batch["anchor_positions"].shape
    pos_shift, ctx_left_drop = make_sliding_window_wraparound_aug(
        bsz, n_anc, int(batch["ctx_len"]), wrap_aug_prob, device, rng
    )
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        h_draft = model.forward_backbone_multi_anchor(
            batch["seq_taps"],
            batch["anchor_positions"],
            batch["anchor_ids"],
            ctx_len=int(batch["ctx_len"]),
            block_size=block_size,
            pos_shift=pos_shift,
            ctx_left_drop=ctx_left_drop,
        )
    loss, stats, _ = compute_v13_hybrid_loss(
        h_draft=h_draft,
        lm_head_w=model.lm_head.weight,
        top_ids=batch["top_ids"],
        top_probs=batch["top_probs"],
        p_tail=batch["p_tail"],
        log_p_tail=batch["log_p_tail"],
        y_top1=batch["y_top1"],
        valid_mask=batch["valid_mask"],
        w_fkl=w_fkl if has_topk else 0.0,
        w_rkl=w_rkl if has_topk else 0.0,
        w_ce=w_ce if has_topk else 1.0,
        gamma=0.84,
        early_positions=4,
        early_boost=1.80,
        chunk_size=lm_chunk_size,
    )
    stats["ctx_len"] = float(batch["ctx_len"])
    stats["wrap_aug"] = 1.0 if pos_shift is not None else 0.0
    return loss, stats


def run_stage2_step(
    model: DFlashV13Model,
    batch: Dict[str, Any],
    block_size: int,
    lm_chunk_size: int,
    wrap_aug_prob: float,
    rng: random.Random,
    ss_prob: float = 0.35,
    branch2_weight: float = 0.30,
    fork1_weight: float = 0.25,
    survival_weight: float = 0.15,
    branch_len: int = 5,
    branch_max_samples: int = 16,
    w_fkl: float = 0.55,
    w_rkl: float = 0.25,
    w_ce: float = 0.20,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Stage 2: 9.85 MiB DSpark L2 Beam-3 Refiner + EVICT Survival Head on Primary + Branch-2 + Fork-1."""
    device = batch["seq_taps"].device
    use_amp = device.type == "cuda"
    has_topk = bool(batch.get("has_topk", True))
    eff_fkl = w_fkl if has_topk else 0.0
    eff_rkl = w_rkl if has_topk else 0.0
    eff_ce = w_ce if has_topk else 1.0

    bsz, n_anc = batch["anchor_positions"].shape
    pos_shift, ctx_left_drop = make_sliding_window_wraparound_aug(
        bsz, n_anc, int(batch["ctx_len"]), wrap_aug_prob, device, rng
    )
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        h_bb = model.forward_backbone_multi_anchor(
            batch["seq_taps"],
            batch["anchor_positions"],
            batch["anchor_ids"],
            ctx_len=int(batch["ctx_len"]),
            block_size=block_size,
            pos_shift=pos_shift,
            ctx_left_drop=ctx_left_drop,
        )
    n_blk, m_pos, _ = h_bb.shape
    bb_top2 = _chunked_topk_lm_head(h_bb, model.lm_head.weight, k=2, chunk_size=lm_chunk_size)
    bb_preds = bb_top2[:, :, 0]
    gt_tokens = batch["gt_tokens"]

    # ---- Beam 0: Primary Spine (65% TF + 35% SS) ----
    tf_cond = torch.empty((n_blk, m_pos), dtype=torch.int64, device=device)
    tf_cond[:, 0] = batch["anchor_ids_flat"]
    if m_pos > 1:
        tf_cond[:, 1:] = gt_tokens[:, :-1]

    ss_mask = torch.rand((n_blk, m_pos), device=device) < float(ss_prob)
    ss_mask[:, 0] = False
    ss_shifted = torch.empty_like(tf_cond)
    ss_shifted[:, 0] = batch["anchor_ids_flat"]
    if m_pos > 1:
        ss_shifted[:, 1:] = bb_preds[:, :-1]
    prim_cond = torch.where(ss_mask, ss_shifted, tf_cond)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        h_ref_prim, surv_logits_prim = model.refine_beam(h_bb, prim_cond, detach_survival_in=False)

    loss_prim, st_prim, preds_prim = compute_v13_hybrid_loss(
        h_draft=h_ref_prim,
        lm_head_w=model.lm_head.weight,
        top_ids=batch["top_ids"],
        top_probs=batch["top_probs"],
        p_tail=batch["p_tail"],
        log_p_tail=batch["log_p_tail"],
        y_top1=batch["y_top1"],
        valid_mask=batch["valid_mask"],
        w_fkl=eff_fkl,
        w_rkl=eff_rkl,
        w_ce=eff_ce,
        gamma=0.84,
        early_positions=4,
        early_boost=1.80,
        chunk_size=lm_chunk_size,
    )

    # ---- Beam 1: Explicit Branch-2 (`top-2@pos0` / off-greedy root) Continuations ----
    k_b2 = min(int(branch_len), m_pos - 1)
    loss_b2 = torch.zeros((), dtype=torch.float32, device=device)
    loss_surv_b2 = torch.zeros((), dtype=torch.float32, device=device)
    b2_acc = 0.0
    if k_b2 >= 1 and branch2_weight > 0.0:
        n_b2 = min(n_blk, int(branch_max_samples))
        with torch.no_grad():
            # Prioritize exact on-policy off-greedy roots (gt_0 == top-2@pos0 or != y_top1_0 / bb_preds_0)
            is_top2_root = (
                (batch["top_ids"].shape[-1] >= 2) & (gt_tokens[:, 0] == batch["top_ids"][:, 0, 1])
            ).float()
            off_greedy0 = ((gt_tokens[:, 0] != batch["y_top1"][:, 0]) | (gt_tokens[:, 0] != bb_preds[:, 0])).float()
            unc0 = 1.0 - batch["top_probs"][:, 0, 0].clamp(0.0, 1.0)
            prio_b2 = is_top2_root * 3.0 + off_greedy0 * 2.0 + unc0
            sel_b2 = torch.topk(prio_b2, k=n_b2, largest=True, sorted=False).indices

        b2_cond = torch.empty((n_b2, k_b2 + 1), dtype=torch.int64, device=device)
        b2_cond[:, 0] = batch["anchor_ids_flat"][sel_b2]
        b2_cond[:, 1:] = gt_tokens[sel_b2, :k_b2]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h_ref_b2, surv_b2 = model.refine_beam(h_bb[sel_b2, : k_b2 + 1, :], b2_cond, detach_survival_in=False)

        loss_b2, st_b2, preds_b2 = compute_v13_hybrid_loss(
            h_draft=h_ref_b2[:, 1:, :],
            lm_head_w=model.lm_head.weight,
            top_ids=batch["top_ids"][sel_b2, 1 : k_b2 + 1],
            top_probs=batch["top_probs"][sel_b2, 1 : k_b2 + 1],
            p_tail=batch["p_tail"][sel_b2, 1 : k_b2 + 1],
            log_p_tail=batch["log_p_tail"][sel_b2, 1 : k_b2 + 1],
            y_top1=batch["y_top1"][sel_b2, 1 : k_b2 + 1],
            valid_mask=batch["valid_mask"][sel_b2, 1 : k_b2 + 1],
            w_fkl=eff_fkl,
            w_rkl=eff_rkl,
            w_ce=eff_ce,
            gamma=0.84,
            early_positions=min(4, k_b2),
            early_boost=1.60,
            chunk_size=lm_chunk_size,
        )
        b2_acc = st_b2["acc_all"]
        with torch.no_grad():
            y_sb2 = (preds_b2 == batch["y_top1"][sel_b2, 1 : k_b2 + 1]).float()
        vm_b2 = batch["valid_mask"][sel_b2, 1 : k_b2 + 1].float()
        loss_surv_b2 = (
            F.binary_cross_entropy_with_logits(surv_b2[:, 1:].float(), y_sb2, reduction="none") * vm_b2
        ).sum() / vm_b2.sum().clamp_min(1.0)

    # ---- Beam 2: Explicit Fork-1 (`top-2@pos1` after primary pos0) Continuations ----
    k_f1 = min(int(branch_len), m_pos - 2)
    loss_f1 = torch.zeros((), dtype=torch.float32, device=device)
    loss_surv_f1 = torch.zeros((), dtype=torch.float32, device=device)
    f1_acc = 0.0
    if k_f1 >= 1 and fork1_weight > 0.0 and m_pos >= 3:
        n_f1 = min(n_blk, int(branch_max_samples))
        with torch.no_grad():
            on_prim0 = (gt_tokens[:, 0] == batch["y_top1"][:, 0]).float()
            is_top2_pos1 = (
                (batch["top_ids"].shape[-1] >= 2) & (gt_tokens[:, 1] == batch["top_ids"][:, 1, 1])
            ).float()
            off_greedy1 = ((gt_tokens[:, 1] != batch["y_top1"][:, 1]) | (gt_tokens[:, 1] != bb_preds[:, 1])).float()
            unc1 = 1.0 - batch["top_probs"][:, 1, 0].clamp(0.0, 1.0)
            prio_f1 = on_prim0 * (is_top2_pos1 * 3.0 + off_greedy1 * 2.0) + off_greedy1 * 1.0 + unc1
            sel_f1 = torch.topk(prio_f1, k=n_f1, largest=True, sorted=False).indices

        f1_cond = torch.empty((n_f1, k_f1 + 2), dtype=torch.int64, device=device)
        f1_cond[:, 0] = batch["anchor_ids_flat"][sel_f1]
        f1_cond[:, 1:] = gt_tokens[sel_f1, : k_f1 + 1]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h_ref_f1, surv_f1 = model.refine_beam(h_bb[sel_f1, : k_f1 + 2, :], f1_cond, detach_survival_in=False)

        loss_f1, st_f1, preds_f1 = compute_v13_hybrid_loss(
            h_draft=h_ref_f1[:, 2:, :],
            lm_head_w=model.lm_head.weight,
            top_ids=batch["top_ids"][sel_f1, 2 : k_f1 + 2],
            top_probs=batch["top_probs"][sel_f1, 2 : k_f1 + 2],
            p_tail=batch["p_tail"][sel_f1, 2 : k_f1 + 2],
            log_p_tail=batch["log_p_tail"][sel_f1, 2 : k_f1 + 2],
            y_top1=batch["y_top1"][sel_f1, 2 : k_f1 + 2],
            valid_mask=batch["valid_mask"][sel_f1, 2 : k_f1 + 2],
            w_fkl=eff_fkl,
            w_rkl=eff_rkl,
            w_ce=eff_ce,
            gamma=0.84,
            early_positions=min(4, k_f1),
            early_boost=1.60,
            chunk_size=lm_chunk_size,
        )
        f1_acc = st_f1["acc_all"]
        with torch.no_grad():
            y_sf1 = (preds_f1 == batch["y_top1"][sel_f1, 2 : k_f1 + 2]).float()
        vm_f1 = batch["valid_mask"][sel_f1, 2 : k_f1 + 2].float()
        loss_surv_f1 = (
            F.binary_cross_entropy_with_logits(surv_f1[:, 2:].float(), y_sf1, reduction="none") * vm_f1
        ).sum() / vm_f1.sum().clamp_min(1.0)

    # ---- Calibrated EVICT Survival BCE across ALL 3 Beams ----
    with torch.no_grad():
        y_surv = (preds_prim == batch["y_top1"]).float()
    vm = batch["valid_mask"].float()
    loss_surv_prim = (
        F.binary_cross_entropy_with_logits(surv_logits_prim.float(), y_surv, reduction="none") * vm
    ).sum() / vm.sum().clamp_min(1.0)
    loss_surv = 0.60 * loss_surv_prim + 0.20 * loss_surv_b2 + 0.20 * loss_surv_f1

    with torch.no_grad():
        p_surv = torch.sigmoid(surv_logits_prim.float())
        surv_brier = (((p_surv - y_surv) ** 2) * vm).sum() / vm.sum().clamp_min(1.0)

    total_loss = (
        loss_prim
        + float(branch2_weight) * loss_b2
        + float(fork1_weight) * loss_f1
        + float(survival_weight) * loss_surv
    )
    stats = {
        "loss": total_loss.item(),
        "prim_loss": loss_prim.item(),
        "fkl": st_prim["fkl"],
        "rkl": st_prim["rkl"],
        "ce": st_prim["ce"],
        "acc_early": st_prim["acc_early"],
        "acc_all": st_prim["acc_all"],
        "e_streak": st_prim["e_streak"],
        "b2_acc": b2_acc,
        "f1_acc": f1_acc,
        "surv_bce": loss_surv.item(),
        "surv_brier": surv_brier.item(),
        "alpha_abs_mean": model.dspark.dspark_alpha.detach().abs().mean().item(),
    }
    return total_loss, stats


# ============================================================================
# 8. Separate Held-Out Val-Think-ON & Val-Think-OFF (`val_e_streak`, `val_tree16_acc`)
# ============================================================================
@torch.no_grad()
def evaluate_val_split(
    model: DFlashV13Model,
    val_batches: Sequence[Dict[str, Any]],
    block_size: int,
    lm_chunk_size: int,
    use_refiner: bool = False,
) -> Dict[str, float]:
    """Evaluate a held-out split (`Val-Think-ON` or `Val-Think-OFF`), including `val_tree16_acc`.

    `val_tree16_acc` measures expected accepted tokens of a realistic 16-node DARTree:
      - Primary spine (10 nodes: pos 0..9 top-1)
      - Branch-2 (3 nodes: top-2@pos0 + 2 refined/backbone continuation tokens)
      - Fork-1   (3 nodes: top-1@pos0 -> top-2@pos1 + 2 refined/backbone continuation tokens)
    Total = 16 draft nodes (exact match to M=16 verification budget on GB10!).
    """
    was_train = model.training
    model.eval()
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    acc_loss = acc_fkl = acc_rkl = acc_ce = acc_early = acc_streak = acc_tree16 = 0.0
    n = max(1, len(val_batches))

    for b in val_batches:
        b_dev = {
            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) and v.device != device else v)
            for k, v in b.items()
        }
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h_bb = model.forward_backbone_multi_anchor(
                b_dev["seq_taps"],
                b_dev["anchor_positions"],
                b_dev["anchor_ids"],
                ctx_len=int(b_dev["ctx_len"]),
                block_size=block_size,
            )
            n_blk, m_pos, _ = h_bb.shape
            if use_refiner:
                # Realistic greedy self-conditioned Beam-0 prefix (no oracle leakage!)
                bb_t2 = _chunked_topk_lm_head(h_bb, model.lm_head.weight, k=2, chunk_size=lm_chunk_size)
                c0 = torch.empty((n_blk, m_pos), dtype=torch.int64, device=device)
                c0[:, 0] = b_dev["anchor_ids_flat"]
                if m_pos > 1:
                    c0[:, 1:] = bb_t2[:, :-1, 0]
                h_eval, _ = model.refine_beam(h_bb, c0, detach_survival_in=True)
            else:
                h_eval = h_bb

        has_topk = bool(b_dev.get("has_topk", True))
        loss, st, preds = compute_v13_hybrid_loss(
            h_draft=h_eval,
            lm_head_w=model.lm_head.weight,
            top_ids=b_dev["top_ids"],
            top_probs=b_dev["top_probs"],
            p_tail=b_dev["p_tail"],
            log_p_tail=b_dev["log_p_tail"],
            y_top1=b_dev["y_top1"],
            valid_mask=b_dev["valid_mask"],
            w_fkl=0.55 if has_topk else 0.0,
            w_rkl=0.25 if has_topk else 0.0,
            w_ce=0.20 if has_topk else 1.0,
            chunk_size=lm_chunk_size,
        )

        # Compute exact 16-node DARTree expected accepted tokens (`val_tree16_acc`)
        vm = b_dev["valid_mask"].float()
        y_tgt = b_dev["y_top1"]
        eval_top2 = _chunked_topk_lm_head(h_eval, model.lm_head.weight, k=2, chunk_size=lm_chunk_size)
        spine_len = min(10, m_pos)
        corr_spine = ((eval_top2[:, :spine_len, 0] == y_tgt[:, :spine_len]) & (vm[:, :spine_len] > 0.5)).float()
        streak_spine = torch.cumprod(corr_spine, dim=1).sum(dim=1)  # [N_blk]

        # Branch-2 rescue at pos 0: top-2@pos0 matches y_tgt[:, 0] + up to 2 continuation tokens
        b2_root = eval_top2[:, 0, 1]
        hit_b2_0 = ((b2_root == y_tgt[:, 0]) & (vm[:, 0] > 0.5)).float()
        if m_pos >= 3:
            if use_refiner:
                c_b2 = torch.stack([b_dev["anchor_ids_flat"], b2_root, eval_top2[:, 1, 0]], dim=1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    h_b2, _ = model.refine_beam(h_bb[:, :3, :], c_b2, detach_survival_in=True)
                p_b2 = _chunked_topk_lm_head(h_b2[:, 1:3, :], model.lm_head.weight, k=1, chunk_size=lm_chunk_size).squeeze(-1)
            else:
                p_b2 = eval_top2[:, 1:3, 0]
            c_b2_cont = ((p_b2 == y_tgt[:, 1:3]) & (vm[:, 1:3] > 0.5)).float()
            streak_b2 = hit_b2_0 * (1.0 + torch.cumprod(c_b2_cont, dim=1).sum(dim=1))
        else:
            streak_b2 = hit_b2_0

        # Fork-1 rescue at pos 1: top-1@pos0 matches AND top-2@pos1 matches + up to 2 continuation tokens
        if m_pos >= 4:
            hit_p0 = ((eval_top2[:, 0, 0] == y_tgt[:, 0]) & (vm[:, 0] > 0.5)).float()
            f1_tok = eval_top2[:, 1, 1]
            hit_f1_1 = ((f1_tok == y_tgt[:, 1]) & (vm[:, 1] > 0.5)).float() * hit_p0
            if use_refiner:
                c_f1 = torch.stack([b_dev["anchor_ids_flat"], eval_top2[:, 0, 0], f1_tok, eval_top2[:, 2, 0]], dim=1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    h_f1, _ = model.refine_beam(h_bb[:, :4, :], c_f1, detach_survival_in=True)
                p_f1 = _chunked_topk_lm_head(h_f1[:, 2:4, :], model.lm_head.weight, k=1, chunk_size=lm_chunk_size).squeeze(-1)
            else:
                p_f1 = eval_top2[:, 2:4, 0]
            c_f1_cont = ((p_f1 == y_tgt[:, 2:4]) & (vm[:, 2:4] > 0.5)).float()
            streak_f1 = hit_f1_1 * (2.0 + torch.cumprod(c_f1_cont, dim=1).sum(dim=1))
        else:
            streak_f1 = torch.zeros_like(streak_spine)

        tree16_acc = torch.maximum(streak_spine, torch.maximum(streak_b2, streak_f1)).mean().item()

        acc_loss += float(loss.item())
        acc_fkl += float(st["fkl"])
        acc_rkl += float(st["rkl"])
        acc_ce += float(st["ce"])
        acc_early += float(st["acc_early"])
        acc_streak += float(st["e_streak"])
        acc_tree16 += float(tree16_acc)

    if was_train:
        model.train()
    return {
        "val_loss": acc_loss / n,
        "val_fkl": acc_fkl / n,
        "val_rkl": acc_rkl / n,
        "val_ce": acc_ce / n,
        "val_acc_early": acc_early / n,
        "val_e_streak": acc_streak / n,
        "val_tree16_acc": acc_tree16 / n,
    }


def evaluate_both_val_splits(
    model: DFlashV13Model,
    val_on_batches: Sequence[Dict[str, Any]],
    val_off_batches: Sequence[Dict[str, Any]],
    block_size: int,
    lm_chunk_size: int,
    use_refiner: bool = False,
) -> Dict[str, Any]:
    m_on = evaluate_val_split(model, val_on_batches, block_size, lm_chunk_size, use_refiner=use_refiner) if val_on_batches else None
    m_off = evaluate_val_split(model, val_off_batches, block_size, lm_chunk_size, use_refiner=use_refiner) if val_off_batches else None
    metric_key = "val_tree16_acc" if use_refiner else "val_e_streak"
    if m_on is not None and m_off is not None:
        score = 0.55 * m_on[metric_key] + 0.45 * m_off[metric_key]
    elif m_on is not None:
        score = m_on[metric_key]
    elif m_off is not None:
        score = m_off[metric_key]
    else:
        score = 0.0
    return {"think_on": m_on, "think_off": m_off, "score": float(score), "metric_key": metric_key}


# ============================================================================
# 9. ModelEMA + EMA Soup Grid + Rolling Checkpoints + Unified Pipeline
# ============================================================================
def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


class ModelEMA:
    def __init__(self, model: DFlashV13Model, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.enabled = 0.0 < self.decay < 1.0
        self.updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        if self.enabled:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        self.shadow[name] = p.detach().float().clone()

    @torch.no_grad()
    def update(self, model: DFlashV13Model) -> None:
        if not self.enabled:
            return
        self.updates += 1
        d = min(self.decay, float(self.updates + 1) / float(self.updates + 10))
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            pf = p.detach().float()
            if name not in self.shadow:
                self.shadow[name] = pf.clone()
            else:
                self.shadow[name].mul_(d).add_(pf, alpha=1.0 - d)

    @torch.no_grad()
    def export_state_dict(
        self,
        model: DFlashV13Model,
        dtype: torch.dtype = torch.bfloat16,
        soup_alpha: float = 1.0,
        anchor_sd: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Build `(1 - alpha) * anchor_or_live + alpha * ema` exported state dict."""
        backup = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                backup[name] = p.detach().clone()
                p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
        ema_sd = model.export_state_dict(dtype=dtype, include_selector=True)
        for name, p in model.named_parameters():
            if name in backup:
                p.copy_(backup[name])

        if anchor_sd is None:
            anchor_sd = model.export_state_dict(dtype=dtype, include_selector=True)
        a = float(max(0.0, min(1.0, soup_alpha)))
        if a >= 0.9999:
            return ema_sd
        if a <= 0.0001:
            return anchor_sd
        out: Dict[str, torch.Tensor] = {}
        for k, ev in ema_sd.items():
            if k in anchor_sd and not k.startswith("candidate_selector.") and ev.is_floating_point():
                out[k] = ((1.0 - a) * anchor_sd[k].float() + a * ev.float()).to(ev.dtype).contiguous()
            else:
                out[k] = ev
        return out


def run_ema_soup_grid(
    model: DFlashV13Model,
    ema: ModelEMA,
    anchor_sd: Dict[str, torch.Tensor],
    val_on_batches: Sequence[Dict[str, Any]],
    val_off_batches: Sequence[Dict[str, Any]],
    block_size: int,
    lm_chunk_size: int,
    use_refiner: bool,
    alphas: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.0),
) -> Tuple[float, Dict[str, torch.Tensor], List[Dict[str, Any]]]:
    """Evaluate EMA soup grid on held-out Val-Think-ON & Val-Think-OFF and pick the empirical winner."""
    if not ema.enabled or (not val_on_batches and not val_off_batches):
        sd = ema.export_state_dict(model, dtype=torch.bfloat16, soup_alpha=0.75, anchor_sd=anchor_sd) if ema.enabled else anchor_sd
        return 0.75, sd, []

    live_backup = model.export_state_dict(dtype=torch.bfloat16, include_selector=False)
    best_alpha = 0.0
    best_score = -1e9
    best_sd = anchor_sd
    results: List[Dict[str, Any]] = []

    for alpha in alphas:
        cand_sd = ema.export_state_dict(model, dtype=torch.bfloat16, soup_alpha=float(alpha), anchor_sd=anchor_sd)
        model.load_exported_state_dict(cand_sd)
        ev = evaluate_both_val_splits(model, val_on_batches, val_off_batches, block_size, lm_chunk_size, use_refiner=use_refiner)
        results.append({"alpha": float(alpha), "score": ev["score"], "think_on": ev["think_on"], "think_off": ev["think_off"]})
        on_s = ev["think_on"][ev["metric_key"]] if ev["think_on"] else 0.0
        off_s = ev["think_off"][ev["metric_key"]] if ev["think_off"] else 0.0
        print(
            f"  [EMA Soup Grid alpha={alpha:.2f}] combined_{ev['metric_key']}={ev['score']:.4f} "
            f"(Think-ON={on_s:.4f}, Think-OFF={off_s:.4f})",
            flush=True,
        )
        if ev["score"] > best_score:
            best_score = ev["score"]
            best_alpha = float(alpha)
            best_sd = cand_sd

    model.load_exported_state_dict(live_backup)
    return best_alpha, best_sd, results


def save_rolling_checkpoint(
    ckpt_root: Path,
    model: DFlashV13Model,
    ema: ModelEMA,
    stage: int,
    step: int,
    best_score: float,
    reason: str = "periodic",
) -> Path:
    ckpt_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = ckpt_root / f".latest.tmp.{os.getpid()}"
    live_dir = ckpt_root / "latest"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(tmp_dir, extra_meta={"stage": str(stage), "step": str(step), "reason": reason})
    if ema.enabled:
        torch.save({"shadow": {k: v.cpu() for k, v in ema.shadow.items()}, "updates": ema.updates}, tmp_dir / "ema_state.pt")
    (tmp_dir / "resume_state.json").write_text(
        json.dumps({"stage": stage, "step": step, "best_score": best_score, "reason": reason}, indent=2) + "\n",
        encoding="utf-8",
    )
    if live_dir.exists():
        old = ckpt_root / f".latest.old.{os.getpid()}"
        os.replace(live_dir, old)
        os.replace(tmp_dir, live_dir)
        shutil.rmtree(old, ignore_errors=True)
    else:
        os.replace(tmp_dir, live_dir)
    print(f"  [CKPT:{reason}] Saved rolling checkpoint stage={stage} step={step} -> {live_dir}", flush=True)
    return live_dir


def run_training_pipeline(
    cfg: DFlashV13Config,
    train_ds: ChdfOfflineDataset,
    io_weights: Tuple[torch.Tensor, torch.Tensor],
    out_dir: Path,
    device: torch.device,
    src_dflash2_sd: Optional[Dict[str, torch.Tensor]] = None,
    val_on_ds: Optional[ChdfOfflineDataset] = None,
    val_off_ds: Optional[ChdfOfflineDataset] = None,
    anchors_per_seq: int = 12,
    max_ctx_len: int = 2048,
    batch_size: int = 2,
    stage1_steps: int = 10000,
    stage2_steps: int = 4000,
    lr_stage1: float = 1.2e-4,
    lr_stage2_refiner: float = 3e-4,
    lr_stage2_backbone: float = 2e-5,
    lm_chunk_size: int = 256,
    wrap_aug_prob: float = 0.15,
    ss_prob: float = 0.35,
    branch2_weight: float = 0.30,
    fork1_weight: float = 0.25,
    survival_weight: float = 0.15,
    use_grad_checkpoint: bool = False,
    ema_decay: float = 0.995,
    val_every_steps: int = 250,
    val_batches_per_split: int = 8,
    val_patience: int = 0,
    save_every_minutes: float = 20.0,
    max_wall_minutes: float = 0.0,
    log_every: int = 25,
    seed: int = 20261231,
) -> Dict[str, Any]:
    wall_t0 = time.monotonic()
    last_save_t = wall_t0
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = out_dir / "checkpoints"
    rng = random.Random(seed)
    torch.manual_seed(seed)

    stop_flag = {"requested": False, "sig": 0}

    def _on_sig(signum, _frame):
        stop_flag["requested"] = True
        stop_flag["sig"] = signum
        print(f"\n[SIGNAL] Caught signal {signum}; finishing step & saving best/rolling checkpoints!", flush=True)

    prev_term = signal.signal(signal.SIGTERM, _on_sig)
    prev_int = signal.signal(signal.SIGINT, _on_sig)

    def _time_up() -> bool:
        if stop_flag["requested"]:
            return True
        if max_wall_minutes > 0 and (time.monotonic() - wall_t0) >= float(max_wall_minutes) * 60.0:
            return True
        return False

    try:
        model = DFlashV13Model(cfg, use_grad_checkpoint=use_grad_checkpoint).to(device=device)
        model.bind_teacher_io(io_weights[0], io_weights[1])
        if src_dflash2_sd is not None:
            n_loaded = model.load_exported_state_dict(src_dflash2_sd)
            print(
                f"[Warm-Start 5L] Loaded {n_loaded} tensors into 5L DFlash2-v13 "
                f"(is_causal={cfg.is_causal}, win={cfg.sliding_window}, inter={cfg.intermediate_size}, "
                f"kv={cfg.num_key_value_heads}, selector_tensors={len(model.preserved_selector_sd)})",
                flush=True,
            )

        # Pre-sample fixed deterministic held-out Val-Think-ON & Val-Think-OFF batches on CPU!
        val_ctx = min(int(max_ctx_len), max(8, train_ds.seq_len - cfg.block_size - 1))
        val_on_batches: List[Dict[str, Any]] = []
        val_off_batches: List[Dict[str, Any]] = []
        if val_on_ds is not None and len(val_on_ds) > 0:
            v_ctx_on = min(val_ctx, max(8, val_on_ds.seq_len - cfg.block_size - 1))
            for _ in range(max(1, int(val_batches_per_split))):
                val_on_batches.append(
                    val_on_ds.sample_multi_anchor_batch(
                        batch_size=min(2, batch_size), anchors_per_seq=min(8, anchors_per_seq),
                        ctx_len=v_ctx_on, block_size=cfg.block_size, device=torch.device("cpu"),
                    )
                )
        if val_off_ds is not None and len(val_off_ds) > 0:
            v_ctx_off = min(val_ctx, max(8, val_off_ds.seq_len - cfg.block_size - 1))
            for _ in range(max(1, int(val_batches_per_split))):
                val_off_batches.append(
                    val_off_ds.sample_multi_anchor_batch(
                        batch_size=min(2, batch_size), anchors_per_seq=min(8, anchors_per_seq),
                        ctx_len=v_ctx_off, block_size=cfg.block_size, device=torch.device("cpu"),
                    )
                )

        summary: Dict[str, Any] = {"config": cfg.to_config_dict(), "stage1": {}, "stage2": {}}
        if val_on_batches or val_off_batches:
            init_ev = evaluate_both_val_splits(model, val_on_batches, val_off_batches, cfg.block_size, lm_chunk_size, use_refiner=False)
            summary["init_val"] = init_ev
            print(
                f"[Init Held-Out Val] combined_e_streak={init_ev['score']:.4f} | "
                f"Think-ON={init_ev['think_on']} | Think-OFF={init_ev['think_off']}",
                flush=True,
            )

        # ====================================================================
        # STAGE 1: Full 5L Backbone (Streak-Weighted Hybrid Divergence + QAT + Curriculum)
        # ====================================================================
        s1_best_score = -1e9
        s1_best_sd = model.export_state_dict(dtype=torch.bfloat16, include_selector=True)
        if stage1_steps > 0 and not _time_up():
            for p in model.parameters():
                p.requires_grad_(False)
            for name, p in model.named_parameters():
                if not name.startswith(("embed_tokens.", "lm_head.", "dspark.")):
                    p.requires_grad_(True)

            s1_params = [p for p in model.parameters() if p.requires_grad]
            opt1 = torch.optim.AdamW(s1_params, lr=lr_stage1, betas=(0.9, 0.95), weight_decay=0.01)
            ema1 = ModelEMA(model, decay=ema_decay)
            warmup1 = max(50, int(0.05 * stage1_steps))
            no_improve = 0
            model.train()
            t_s1 = time.perf_counter()

            for step in range(stage1_steps):
                if _time_up():
                    save_rolling_checkpoint(ckpt_root, model, ema1, stage=1, step=step, best_score=s1_best_score, reason="wall_cap")
                    break
                cur_ctx = sample_curriculum_ctx_len(step, stage1_steps, max_ctx_len, train_ds.seq_len, cfg.block_size, rng, stage=1)
                batch = train_ds.sample_multi_anchor_batch(
                    batch_size=batch_size, anchors_per_seq=anchors_per_seq,
                    ctx_len=cur_ctx, block_size=cfg.block_size, device=device,
                )
                lr = _cosine_lr(step, stage1_steps, lr_stage1, warmup1)
                for pg in opt1.param_groups:
                    pg["lr"] = lr

                opt1.zero_grad(set_to_none=True)
                loss, st = run_stage1_step(model, batch, cfg.block_size, lm_chunk_size, wrap_aug_prob, rng)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(s1_params, 1.0)
                opt1.step()
                ema1.update(model)

                if step == 0 or (step + 1) % max(1, log_every) == 0 or (step + 1) == stage1_steps:
                    dt = max(1e-6, time.perf_counter() - t_s1)
                    print(
                        f"[S1 {step + 1:5d}/{stage1_steps}] loss={st['loss']:.4f} "
                        f"(fkl={st['fkl']:.4f} rkl={st['rkl']:.4f} ce={st['ce']:.4f}) "
                        f"acc4={st['acc_early'] * 100:.1f}% streak={st['e_streak']:.3f} "
                        f"ctx={int(st['ctx_len'])} wrap={int(st['wrap_aug'])} lr={lr:.2e} "
                        f"({(step + 1) / dt:.2f} step/s)",
                        flush=True,
                    )

                if val_every_steps > 0 and (val_on_batches or val_off_batches) and ((step + 1) % val_every_steps == 0 or (step + 1) == stage1_steps):
                    ev = evaluate_both_val_splits(model, val_on_batches, val_off_batches, cfg.block_size, lm_chunk_size, use_refiner=False)
                    on_s = ev["think_on"]["val_e_streak"] if ev["think_on"] else 0.0
                    on_t16 = ev["think_on"]["val_tree16_acc"] if ev["think_on"] else 0.0
                    off_s = ev["think_off"]["val_e_streak"] if ev["think_off"] else 0.0
                    off_t16 = ev["think_off"]["val_tree16_acc"] if ev["think_off"] else 0.0
                    print(
                        f"  [S1 VAL @{step + 1}] combined={ev['score']:.4f} | "
                        f"Think-ON(streak={on_s:.3f}, tree16={on_t16:.3f}) | "
                        f"Think-OFF(streak={off_s:.3f}, tree16={off_t16:.3f})",
                        flush=True,
                    )
                    if ev["score"] > s1_best_score:
                        s1_best_score = ev["score"]
                        s1_best_sd = model.export_state_dict(dtype=torch.bfloat16, include_selector=True)
                        model.save_pretrained(out_dir / "stage1_best_val", extra_meta={"stage": "1", "step": str(step + 1), "val_score": f"{s1_best_score:.4f}"})
                        no_improve = 0
                    else:
                        no_improve += 1
                        if val_patience > 0 and no_improve >= val_patience:
                            print(f"  [S1 Early Stop] No improvement for {no_improve} val checks; stopping Stage 1.", flush=True)
                            break

                if save_every_minutes > 0 and (time.monotonic() - last_save_t) >= save_every_minutes * 60.0:
                    save_rolling_checkpoint(ckpt_root, model, ema1, stage=1, step=step + 1, best_score=s1_best_score)
                    last_save_t = time.monotonic()

            # Stage 1 EMA Soup Grid -> load winning 5L backbone before Stage 2!
            best_a1, soup1_sd, grid1 = run_ema_soup_grid(
                model, ema1, s1_best_sd, val_on_batches, val_off_batches, cfg.block_size, lm_chunk_size, use_refiner=False
            )
            model.save_pretrained(out_dir / "stage1_best_soup", state_dict_override=soup1_sd, extra_meta={"stage": "1", "soup_alpha": f"{best_a1:.2f}"})
            model.load_exported_state_dict(soup1_sd)
            summary["stage1"] = {"best_val_score": s1_best_score, "best_soup_alpha": best_a1, "soup_grid": grid1}

        # ====================================================================
        # STAGE 2: 9.85 MiB DSpark L2 Beam-3 Refiner (Primary + Branch-2 + Fork-1 + EVICT Survival)
        # ====================================================================
        s2_best_score = -1e9
        s2_best_sd = model.export_state_dict(dtype=torch.bfloat16, include_selector=True)
        if stage2_steps > 0 and cfg.export_dspark and not _time_up():
            for p in model.parameters():
                p.requires_grad_(False)
            ref_params: List[nn.Parameter] = []
            bb_params: List[nn.Parameter] = []
            for name, p in model.named_parameters():
                if name.startswith(("embed_tokens.", "lm_head.")):
                    continue
                if name.startswith("dspark."):
                    p.requires_grad_(True)
                    ref_params.append(p)
                elif lr_stage2_backbone > 0.0:
                    p.requires_grad_(True)
                    bb_params.append(p)

            groups = [{"params": ref_params, "lr": lr_stage2_refiner, "base_lr": lr_stage2_refiner}]
            if bb_params:
                groups.append({"params": bb_params, "lr": lr_stage2_backbone, "base_lr": lr_stage2_backbone})
            opt2 = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.01)
            ema2 = ModelEMA(model, decay=ema_decay)
            warmup2 = max(30, int(0.05 * stage2_steps))
            all_s2_params = ref_params + bb_params
            no_improve = 0
            model.train()
            t_s2 = time.perf_counter()

            for step in range(stage2_steps):
                if _time_up():
                    save_rolling_checkpoint(ckpt_root, model, ema2, stage=2, step=step, best_score=s2_best_score, reason="wall_cap")
                    break
                cur_ctx = sample_curriculum_ctx_len(step, stage2_steps, max_ctx_len, train_ds.seq_len, cfg.block_size, rng, stage=2)
                batch = train_ds.sample_multi_anchor_batch(
                    batch_size=batch_size, anchors_per_seq=anchors_per_seq,
                    ctx_len=cur_ctx, block_size=cfg.block_size, device=device,
                )
                for pg in opt2.param_groups:
                    pg["lr"] = _cosine_lr(step, stage2_steps, float(pg["base_lr"]), warmup2)

                opt2.zero_grad(set_to_none=True)
                loss, st = run_stage2_step(
                    model, batch, cfg.block_size, lm_chunk_size, wrap_aug_prob, rng,
                    ss_prob=ss_prob, branch2_weight=branch2_weight, fork1_weight=fork1_weight,
                    survival_weight=survival_weight,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_s2_params, 1.0)
                opt2.step()
                ema2.update(model)

                if step == 0 or (step + 1) % max(1, log_every) == 0 or (step + 1) == stage2_steps:
                    dt = max(1e-6, time.perf_counter() - t_s2)
                    print(
                        f"[S2 {step + 1:5d}/{stage2_steps}] loss={st['loss']:.4f} "
                        f"prim={st['prim_loss']:.4f} streak={st['e_streak']:.3f} "
                        f"b2={st['b2_acc'] * 100:.1f}% f1={st['f1_acc'] * 100:.1f}% "
                        f"surv_brier={st['surv_brier']:.4f} |alpha|={st['alpha_abs_mean']:.4f} "
                        f"({(step + 1) / dt:.2f} step/s)",
                        flush=True,
                    )

                if val_every_steps > 0 and (val_on_batches or val_off_batches) and ((step + 1) % val_every_steps == 0 or (step + 1) == stage2_steps):
                    ev = evaluate_both_val_splits(model, val_on_batches, val_off_batches, cfg.block_size, lm_chunk_size, use_refiner=True)
                    on_s = ev["think_on"]["val_e_streak"] if ev["think_on"] else 0.0
                    on_t16 = ev["think_on"]["val_tree16_acc"] if ev["think_on"] else 0.0
                    off_s = ev["think_off"]["val_e_streak"] if ev["think_off"] else 0.0
                    off_t16 = ev["think_off"]["val_tree16_acc"] if ev["think_off"] else 0.0
                    print(
                        f"  [S2 VAL @{step + 1}] combined_tree16={ev['score']:.4f} | "
                        f"Think-ON(streak={on_s:.3f}, tree16={on_t16:.3f}) | "
                        f"Think-OFF(streak={off_s:.3f}, tree16={off_t16:.3f})",
                        flush=True,
                    )
                    if ev["score"] > s2_best_score:
                        s2_best_score = ev["score"]
                        s2_best_sd = model.export_state_dict(dtype=torch.bfloat16, include_selector=True)
                        model.save_pretrained(out_dir / "best_val", extra_meta={"stage": "2", "step": str(step + 1), "val_tree16": f"{s2_best_score:.4f}"})
                        no_improve = 0
                    else:
                        no_improve += 1
                        if val_patience > 0 and no_improve >= val_patience:
                            print(f"  [S2 Early Stop] No improvement for {no_improve} val checks; stopping Stage 2.", flush=True)
                            break

                if save_every_minutes > 0 and (time.monotonic() - last_save_t) >= save_every_minutes * 60.0:
                    save_rolling_checkpoint(ckpt_root, model, ema2, stage=2, step=step + 1, best_score=s2_best_score)
                    last_save_t = time.monotonic()

            best_a2, soup2_sd, grid2 = run_ema_soup_grid(
                model, ema2, s2_best_sd, val_on_batches, val_off_batches, cfg.block_size, lm_chunk_size, use_refiner=True
            )
            ema_only_sd = ema2.export_state_dict(model, dtype=torch.bfloat16, soup_alpha=1.0, anchor_sd=s2_best_sd)
            model.save_pretrained(out_dir / "ema", state_dict_override=ema_only_sd, extra_meta={"stage": "2", "kind": "ema"})
            final_meta = model.save_pretrained(out_dir / "best_soup", state_dict_override=soup2_sd, extra_meta={"stage": "2", "soup_alpha": f"{best_a2:.2f}"})
            # Also save winner at root `out_dir/model.safetensors` for direct `--dflash-dir` drop-in!
            model.save_pretrained(out_dir, state_dict_override=soup2_sd, extra_meta={"stage": "2", "soup_alpha": f"{best_a2:.2f}"})
            summary["stage2"] = {"best_val_tree16": s2_best_score, "best_soup_alpha": best_a2, "soup_grid": grid2, "export": final_meta}
        else:
            final_meta = model.save_pretrained(out_dir, state_dict_override=s1_best_sd, extra_meta={"stage": "1"})
            summary["export"] = final_meta

        summary["elapsed_min"] = round((time.monotonic() - wall_t0) / 60.0, 2)
        (out_dir / "training_summary_v13.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        if prev_term is not None:
            signal.signal(signal.SIGTERM, prev_term)
        if prev_int is not None:
            signal.signal(signal.SIGINT, prev_int)


# ============================================================================
# 10. Built-in CPU/GPU Smoke Test (Gradcheck + 5L Warm-Start + FP8 CHDF + Stage 1/2)
# ============================================================================
def _write_synthetic_chdf0006(
    path: Path,
    n_seqs: int,
    seq_len: int,
    hidden_dim: int,
    vocab_size: int,
    topk: int,
    with_think: bool,
    tap_dtype: str = "fp8",
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    use_fp8 = tap_dtype == "fp8"
    h_code = CHDF_DTYPE_FP8_SCALED if use_fp8 else CHDF_DTYPE_BF16
    hdr = struct.pack(
        CHDF_HDR_FMT, CHDF_MAGIC_V6, n_seqs, seq_len, hidden_dim, 5, topk, vocab_size, h_code, b"\x00" * 28
    )
    with open(path, "wb") as fp:
        fp.write(hdr)
        for _ in range(n_seqs):
            toks = rng.integers(50, vocab_size - 1, size=seq_len, dtype="<i4")
            toks[0] = TOK_BOS
            toks[1] = TOK_INST
            toks[6] = TOK_EINST
            if with_think:
                toks[7] = TOK_THINK
                toks[seq_len // 2] = TOK_ETHINK
            toks[-1] = TOK_EOS
            taps = torch.randn(1, seq_len, 5, hidden_dim) * 0.5
            # Exact descending Top-K logprobs (<= 0, sum(exp) < 1)
            raw_z = torch.randn(seq_len, vocab_size) * 1.5
            lse = torch.logsumexp(raw_z, dim=-1, keepdim=True)
            tv, ti = torch.topk(raw_z, k=topk, dim=-1, largest=True, sorted=True)
            lp = (tv - lse).clamp_max(0.0).to(torch.float16).numpy().astype("<f2")
            ids = ti.to(torch.int32).numpy().astype("<i4")

            fp.write(toks.tobytes())
            if use_fp8:
                q_u8, sc_f16 = _encode_taps_fp8_scaled(taps)
                fp.write(q_u8[0].tobytes())
                fp.write(sc_f16[0].tobytes())
            else:
                bf = taps.reshape(seq_len, 5 * hidden_dim).to(torch.bfloat16).contiguous().view(torch.uint16).numpy().astype("<u2")
                fp.write(bf.tobytes())
            fp.write(ids.tobytes())
            fp.write(lp.tobytes())
    return path


def run_smoke_test() -> Dict[str, Any]:
    torch.manual_seed(20261231)
    # 1. Exact analytical gradient verification for _ChunkedDFlashV13HybridDivergence!
    n_blk, m_pos, dim, vocab, k_top = 2, 6, 32, 128, 16
    h_ref = torch.randn(n_blk, m_pos, dim, dtype=torch.float32, requires_grad=True)
    h_chk = h_ref.detach().clone().requires_grad_(True)
    lm_w = torch.randn(vocab, dim, dtype=torch.float32) * 0.2
    raw_t = torch.randn(n_blk, m_pos, vocab)
    lse_t = torch.logsumexp(raw_t, dim=-1, keepdim=True)
    tv, top_ids = torch.topk(raw_t, k=k_top, dim=-1, largest=True, sorted=True)
    top_probs = torch.exp(tv - lse_t)
    p_tail = (1.0 - top_probs.sum(dim=-1)).clamp_min(0.0)
    log_p_tail = p_tail.clamp_min(1e-12).log()
    y_top1 = top_ids[:, :, 0]
    vm = torch.ones(n_blk, m_pos, dtype=torch.float32)

    # Pure PyTorch reference
    sw = compute_v13_streak_weights(m_pos, gamma=0.84, early_positions=4, early_boost=1.80)
    sw_n = (vm * sw[None, :]) / (vm * sw[None, :]).sum()
    z_ref = F.linear(h_ref, lm_w)
    log_q_all = F.log_softmax(z_ref, dim=-1)
    log_q_top = log_q_all.gather(-1, top_ids)
    q_top = torch.exp(log_q_top)
    q_tail = (1.0 - q_top.sum(dim=-1)).clamp_min(1e-7)
    fkl_ref = (top_probs * (top_probs.clamp_min(1e-30).log() - log_q_top)).sum(dim=-1) + p_tail * (log_p_tail - q_tail.log())
    p_sm = top_probs + 1e-7
    p_c = p_sm / p_sm.sum(dim=-1, keepdim=True)
    z_top = z_ref.gather(-1, top_ids)
    lq_c = F.log_softmax(z_top, dim=-1)
    rkl_ref = (torch.exp(lq_c) * (lq_c - p_c.log()).clamp(-20.0, 20.0)).sum(dim=-1)
    ce_ref = -log_q_all.gather(-1, y_top1.unsqueeze(-1)).squeeze(-1)
    loss_ref = (sw_n * (0.55 * fkl_ref + 0.25 * rkl_ref + 0.20 * ce_ref)).sum()
    loss_ref.backward()

    loss_chk, st_chk, _ = compute_v13_hybrid_loss(
        h_chk, lm_w, top_ids, top_probs, p_tail, log_p_tail, y_top1, vm,
        w_fkl=0.55, w_rkl=0.25, w_ce=0.20, gamma=0.84, early_positions=4, early_boost=1.80, chunk_size=4,
    )
    loss_chk.backward()
    loss_diff = float((loss_ref - loss_chk).abs().item())
    grad_diff = float((h_ref.grad - h_chk.grad).abs().max().item())
    assert loss_diff < 1e-5, f"Hybrid loss mismatch: {loss_diff}"
    assert grad_diff < 1e-4, f"Hybrid grad mismatch: {grad_diff}"

    # 2. Full 5L pipeline smoke test (FP8 CHDF + BF16 CHDF + Stage 1 + Stage 2 Branch-2/Fork-1 + EMA Soup Grid)
    cfg = DFlashV13Config(
        num_hidden_layers=5,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        conv_kernel_size=4,
        conv_group_size=16,
        block_size=8,
        mask_token_id=255,
        vocab_size=256,
        sliding_window=64,
        is_causal=True,
        dspark_dim=32,
        dspark_layers=2,
        dspark_q_heads=2,
        dspark_kv_heads=1,
        dspark_head_dim=16,
        dspark_ff=64,
        dspark_max_slots=16,
        survival_hidden=16,
        qat_wht16_nvfp4=True,
        qat_fc_only=False,
    )
    with tempfile.TemporaryDirectory(prefix="dflash_v13_smoke_") as td:
        td_p = Path(td)
        tr_fp = _write_synthetic_chdf0006(td_p / "train_0000.bin", 6, 48, 64, 256, 16, with_think=True, tap_dtype="fp8", seed=1)
        von_fp = _write_synthetic_chdf0006(td_p / "val_think_on.bin", 4, 48, 64, 256, 16, with_think=True, tap_dtype="fp8", seed=2)
        voff_fp = _write_synthetic_chdf0006(td_p / "val_think_off.bin", 4, 48, 64, 256, 16, with_think=False, tap_dtype="bf16", seed=3)

        tr_ds = ChdfOfflineDataset(tr_fp, assistant_only=True, include_val=True, seed=10)
        von_ds = ChdfOfflineDataset(von_fp, assistant_only=True, include_val=True, seed=11)
        voff_ds = ChdfOfflineDataset(voff_fp, assistant_only=True, include_val=True, seed=12)

        emb_w = torch.randn(256, 64) * 0.1
        lm_w2 = torch.randn(256, 64) * 0.1

        # Warm-start round-trip verifying 5L + is_causal=True inheritance
        init_m = DFlashV13Model(cfg)
        init_sd = init_m.export_state_dict(dtype=torch.float32)

        out_dir = td_p / "run_out"
        summary = run_training_pipeline(
            cfg=cfg,
            train_ds=tr_ds,
            io_weights=(emb_w, lm_w2),
            out_dir=out_dir,
            device=torch.device("cpu"),
            src_dflash2_sd=init_sd,
            val_on_ds=von_ds,
            val_off_ds=voff_ds,
            anchors_per_seq=3,
            max_ctx_len=24,
            batch_size=2,
            stage1_steps=4,
            stage2_steps=4,
            lm_chunk_size=16,
            val_every_steps=2,
            val_batches_per_split=2,
            log_every=2,
            seed=20261231,
        )
        cfg_saved = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        assert cfg_saved["num_hidden_layers"] == 5
        assert cfg_saved["is_causal"] is True
        assert cfg_saved["block_size"] == 8
        assert (out_dir / "model.safetensors").is_file()
        assert (out_dir / "best_soup" / "model.safetensors").is_file()

    res = {
        "status": "PASS",
        "hybrid_loss_diff": loss_diff,
        "hybrid_grad_max_diff": grad_diff,
        "num_layers": 5,
        "is_causal": True,
        "stage1_best_soup_alpha": summary["stage1"]["best_soup_alpha"],
        "stage2_best_soup_alpha": summary["stage2"]["best_soup_alpha"],
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def _write_synthetic_nemochonk_ckpt(
    ckpt_dir: Path,
    pattern: str = "M-M*EMEM-",
    dim: int = 64,
    vocab: int = 128,
    n_experts: int = 4,
    topk_exp: int = 2,
    dsa_topk: int = 8,
    seed: int = 1234,
) -> Dict[str, Any]:
    """Build a tiny multi-shard NemoChonk checkpoint with the EXACT 4-schema Mistral layout:
      - `consolidated-00001..00004.safetensors` (`tok_embeddings.weight` in shard 3, `output.weight` in shard 4!)
      - `consolidated.safetensors.index.json` + `params.json`
      - All 4 block schemas: GDP, DENSE_MLP, SHORTCUT_MOE_DSA, SHORTCUT_MOE_GDP + qscale_weight + MXFP4 experts.
    """
    torch.manual_seed(seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    n_layers = len(pattern)
    params = {
        "dim": dim,
        "n_layers": n_layers,
        "head_dim": 16,
        "hidden_dim": dim * 2,
        "n_heads": 4,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": vocab,
        "nope": "nope",
        "hybrid_layer_pattern": pattern,
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "dsa": {
            "topk": dsa_topk,
            "n_heads": 2,
            "head_dim": 16,
            "rope_head_dim": 0,
            "match_nope": True,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": n_experts,
            "num_experts_per_tok": topk_exp,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score",
        },
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 16,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            },
        },
    }
    (ckpt_dir / "params.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")

    shards: List[Dict[str, torch.Tensor]] = [{}, {}, {}, {}]

    def _add_bf16(shard_idx: int, name: str, shape: Tuple[int, ...], std: float = 0.04) -> None:
        shards[shard_idx][name] = (torch.randn(shape, dtype=torch.float32) * std).to(torch.bfloat16)

    def _add_linear_qscale(shard_idx: int, pfx: str, out_d: int, in_d: int, std: float = 0.04) -> None:
        w = (torch.randn((out_d, in_d), dtype=torch.float32) * std).to(torch.bfloat16)
        amax = w.float().view(out_d, in_d // 32, 32).abs().amax(dim=-1).clamp_min(1e-6)
        exp = torch.ceil(torch.log2(amax / 448.0))
        qscale = torch.pow(2.0, exp).to(torch.float32)
        shards[shard_idx][f"{pfx}.weight"] = w
        shards[shard_idx][f"{pfx}.qscale_weight"] = qscale

    def _add_conn(shard_idx: int, pfx: str) -> None:
        shards[shard_idx][f"{pfx}.reader.read_logit"] = torch.tensor([-2.0, -1.5, -1.0], dtype=torch.bfloat16)
        shards[shard_idx][f"{pfx}.writer.write_logit"] = torch.tensor([-3.0, -4.0, -2.5], dtype=torch.bfloat16)
        shards[shard_idx][f"{pfx}.writer.discount.retention_logit"] = torch.tensor([-2.0, -3.0, -1.0], dtype=torch.bfloat16)

    # Deliberately place tok_embeddings in shard 3 (idx 2) and output in shard 4 (idx 3)!
    _add_bf16(2, "tok_embeddings.weight", (vocab, dim), std=0.1)
    _add_bf16(3, "output.weight", (vocab, dim), std=0.1)
    shards[3]["norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
    shards[3]["wide_residual_readout.read_logit"] = torch.tensor([1.0, -1.0, 0.2], dtype=torch.bfloat16)

    blocks = compile_nemochonk_blocks(pattern, shortcut_moe_pos1=True)
    for bi, b in enumerate(blocks):
        p = f"layers.{b['ckpt_layer_idx']}"
        kind = b["kind"]
        s_idx = bi % 2  # spread layers across shards 1 & 2
        if kind in ("GDP", "SHORTCUT_MOE_GDP"):
            _add_conn(s_idx, f"{p}.attention_connection")
            shards[s_idx][f"{p}.attention_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
            _add_bf16(s_idx, f"{p}.attention.wq.weight", (32, dim))
            _add_bf16(s_idx, f"{p}.attention.wk.weight", (96, dim))
            _add_bf16(s_idx, f"{p}.attention.wv.weight", (96, dim))
            _add_bf16(s_idx, f"{p}.attention.wo.weight", (dim, 32))
            _add_bf16(s_idx, f"{p}.attention.wo_gate.weight", (32, dim))
            _add_bf16(s_idx, f"{p}.attention.w_decay.weight", (2, dim))
            _add_bf16(s_idx, f"{p}.attention.w_beta.weight", (6, dim))
            _add_bf16(s_idx, f"{p}.attention.q_conv1d.weight", (32, 4), std=0.2)
            _add_bf16(s_idx, f"{p}.attention.k_conv1d.weight", (96, 4), std=0.2)
            _add_bf16(s_idx, f"{p}.attention.v_conv1d.weight", (96, 4), std=0.2)
            shards[s_idx][f"{p}.attention.decay.A_log"] = torch.zeros(2, dtype=torch.bfloat16)
            shards[s_idx][f"{p}.attention.decay.dt_bias"] = torch.zeros(2, dtype=torch.bfloat16)
            shards[s_idx][f"{p}.attention.o_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
        elif kind in ("DSA", "SHORTCUT_MOE_DSA"):
            _add_conn(s_idx, f"{p}.attention_connection")
            shards[s_idx][f"{p}.attention_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
            _add_linear_qscale(0, f"{p}.attention.wq", 64, dim)
            _add_linear_qscale(0, f"{p}.attention.wk", 16, dim)
            _add_linear_qscale(0, f"{p}.attention.wv", 16, dim)
            _add_linear_qscale(0, f"{p}.attention.wo", dim, 64)
            shards[s_idx][f"{p}.attention.indexer.q_input_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
            shards[s_idx][f"{p}.attention.indexer.q_input_norm.bias"] = torch.zeros(dim, dtype=torch.bfloat16)
            _add_linear_qscale(0, f"{p}.attention.indexer.wq_b", 32, dim)
            _add_bf16(s_idx, f"{p}.attention.indexer.wk.weight", (16, dim))
            shards[s_idx][f"{p}.attention.indexer.k_norm.weight"] = torch.ones(16, dtype=torch.bfloat16)
            shards[s_idx][f"{p}.attention.indexer.k_norm.bias"] = torch.zeros(16, dtype=torch.bfloat16)
            _add_bf16(s_idx, f"{p}.attention.indexer.weights_proj.weight", (2, dim))
        elif kind == "DENSE_MLP":
            _add_conn(s_idx, f"{p}.ffn_connection")
            shards[s_idx][f"{p}.ffn_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
            _add_linear_qscale(0, f"{p}.ffn.ffn.w1", dim * 2, dim)
            _add_linear_qscale(0, f"{p}.ffn.ffn.w2", dim, dim * 2)

        if kind in ("SHORTCUT_MOE_GDP", "SHORTCUT_MOE_DSA", "MOE"):
            _add_conn(s_idx, f"{p}.ffn_connection")
            shards[s_idx][f"{p}.ffn_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
            if kind != "MOE":
                shards[s_idx][f"{p}.shortcut_moe_reader.read_logit"] = torch.tensor([-1.5, -2.0, -1.0], dtype=torch.bfloat16)
                shards[s_idx][f"{p}.shortcut_moe_pre_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
            _add_bf16(s_idx, f"{p}.gate.weight", (n_experts, dim))
            shards[0][f"{p}.router_biases"] = torch.zeros(n_experts, dtype=torch.float32)
            _add_bf16(s_idx, f"{p}.routed_expert_down_proj.weight", (32, dim))
            shards[s_idx][f"{p}.routed_expert_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
            _add_bf16(s_idx, f"{p}.routed_expert_up_proj.weight", (dim, 32))
            _add_linear_qscale(0, f"{p}.shared_experts.w1", 64, dim)
            _add_linear_qscale(0, f"{p}.shared_experts.w2", dim, 64)
            for e in range(n_experts):
                shards[s_idx][f"{p}.experts.{e}.w1.weight"] = torch.randint(0, 256, (64, 16), dtype=torch.uint8)
                shards[s_idx][f"{p}.experts.{e}.w1.weight_scale"] = torch.full((64, 1), 123, dtype=torch.uint8)
                shards[s_idx][f"{p}.experts.{e}.w2.weight"] = torch.randint(0, 256, (32, 32), dtype=torch.uint8)
                shards[s_idx][f"{p}.experts.{e}.w2.weight_scale"] = torch.full((32, 2), 123, dtype=torch.uint8)

    wmap: Dict[str, str] = {}
    for idx, sd in enumerate(shards, start=1):
        fname = f"consolidated-{idx:05d}-of-00004.safetensors"
        assert HAS_SAFETENSORS, "safetensors required for --self-test"
        st_save_file(sd, str(ckpt_dir / fname))
        for k in sd:
            wmap[k] = fname
    (ckpt_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap}, indent=2) + "\n", encoding="utf-8"
    )
    return {"params": params, "blocks": blocks, "num_tensors": len(wmap)}


def run_self_test() -> Dict[str, Any]:
    """Comprehensive local self-test for NemoChonk-Nano 4-schema oracle, multi-shard IO loader,
    exact WideResidual/GDP/clamped_relu2/MXFP4 math, parity checker, and soup75 5L warm-start shapes."""
    # 1. Exact 72-layer NemoChonk schedule & tap alignment
    blocks72 = compile_nemochonk_blocks(NEMOCHONK_HYBRID_PATTERN, shortcut_moe_pos1=True)
    assert len(blocks72) == 44, f"Expected 44 blocks, got {len(blocks72)}"
    counts = {}
    for b in blocks72:
        counts[b["kind"]] = counts.get(b["kind"], 0) + 1
    assert counts == {"GDP": 12, "DENSE_MLP": 4, "SHORTCUT_MOE_DSA": 8, "SHORTCUT_MOE_GDP": 20}, counts
    assert len(MIXER_CKPT_INDICES) == 40
    for tid in DEFAULT_NEMOCHONK_READOUT_TAPS[:4]:
        assert tid in MIXER_CKPT_INDICES, f"Tap {tid} missing from MIXER_CKPT_INDICES"
    assert DEFAULT_NEMOCHONK_READOUT_TAPS == (5, 21, 39, 57, 72)

    # 2. Exact mathematical checks against `src/kernels_*.cuh`
    # 2a. WideResidual read (sigmoid) & write (2*sigmoid, 1 - max_forget*sigmoid(-rl))
    streams = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 2.0, -0.5], [-2.0, 1.0, 0.5, 3.0]]])
    rl = torch.tensor([1.0, -2.0, 0.5])
    wl = torch.tensor([-3.0, -1.0, 0.0])
    retl = torch.tensor([-5.0, 0.0, 5.0])
    nw = torch.ones(4)
    y_rd = FastH200NemoChonkOracle._wide_read_norm(streams, rl, nw, 1e-5, torch.float32)
    alpha_ref = torch.sigmoid(rl)
    mix_ref = (streams[0] * alpha_ref[:, None]).sum(dim=0, keepdim=True)
    y_rd_ref = mix_ref * torch.rsqrt(mix_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    assert float((y_rd - y_rd_ref).abs().max().item()) < 1e-6

    upd = torch.tensor([[0.2, -0.4, 0.6, -0.8]])
    y_wr = FastH200NemoChonkOracle._wide_write(streams, upd, wl, retl, max_forget=0.1)
    beta_ref = 2.0 * torch.sigmoid(wl).view(1, 3, 1)
    gamma_ref = (1.0 - 0.1 * torch.sigmoid(-retl)).view(1, 3, 1)
    y_wr_ref = streams * gamma_ref + upd.unsqueeze(1) * beta_ref
    assert float((y_wr - y_wr_ref).abs().max().item()) < 1e-6

    # 2b. Clamped squared ReLU: ReLU(16 * tanh(x / 16))^2
    xt = torch.tensor([-5.0, 0.0, 8.0, 16.0, 100.0])
    cr = FastH200NemoChonkOracle._clamped_relu2(xt, 16.0)
    cr_ref = torch.tensor([
        0.0,
        0.0,
        (16.0 * math.tanh(8.0 / 16.0)) ** 2,
        (16.0 * math.tanh(16.0 / 16.0)) ** 2,
        (16.0 * math.tanh(100.0 / 16.0)) ** 2,
    ])
    assert float((cr - cr_ref).abs().max().item()) < 1e-4

    # 2c. GDP Mamba-2 RMSNormGated: SiLU gate BEFORE per-head RMSNorm!
    go = torch.randn(1, 3, 8)
    gg = torch.randn(1, 3, 8)
    gw = torch.randn(8)
    gn = FastH200NemoChonkOracle._rms_norm_gated(go, gg, gw, 1e-5, vd=4)
    u_ref = go.view(1, 3, 2, 4) * F.silu(gg.view(1, 3, 2, 4))
    gn_ref = (u_ref * torch.rsqrt(u_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * gw.view(2, 4)).view(1, 3, 8)
    assert float((gn - gn_ref).abs().max().item()) < 1e-6

    # 2d. MXFP4 dequant with UE8M0 e==0 -> 2^-127 (non-zero subnormal, matches kernels_mxfp4.cuh:35)
    w_u8 = torch.full((1, 16), 0x22, dtype=torch.uint8)  # lo=1.0, hi=1.0
    s_u8 = torch.tensor([[0]], dtype=torch.uint8)
    dq0 = dequant_mxfp4_weights(w_u8, s_u8, torch.float32)
    assert float(dq0[0, 0].item()) == float(2.0 ** -127)

    # 3. Synthetic 4-shard NemoChonk checkpoint: multi-shard IO loader + Oracle + Parity + CHDF0006 dump
    with tempfile.TemporaryDirectory(prefix="dflash_v13_selftest_") as td:
        td_p = Path(td)
        ckpt_dir = td_p / "teacher"
        meta = _write_synthetic_nemochonk_ckpt(ckpt_dir, pattern="M-M*EMEM-", dim=64, vocab=128, dsa_topk=8)
        # 3a. IO loader WITH consolidated.safetensors.index.json
        emb1, lm1 = load_io_weights_only(ckpt_dir, device=torch.device("cpu"), dtype=torch.bfloat16)
        assert emb1.shape == (128, 64) and lm1.shape == (128, 64)
        # 3b. IO loader WITHOUT index (cross-shard tok_embeddings in shard 3, output in shard 4!)
        idx_p = ckpt_dir / "consolidated.safetensors.index.json"
        idx_backup = idx_p.read_text(encoding="utf-8")
        idx_p.unlink()
        emb2, lm2 = load_io_weights_only(ckpt_dir, device=torch.device("cpu"), dtype=torch.bfloat16)
        assert torch.equal(emb1, emb2) and torch.equal(lm1, lm2)
        idx_p.write_text(idx_backup, encoding="utf-8")

        io_out = extract_io_weights_file(ckpt_dir, td_p / "nemochonk_io_bf16.safetensors")
        assert Path(io_out["out_path"]).is_file()

        # 3c. Oracle forward pass (exercises BOTH dense DSA L<=8 and sparse DSA L>8, GDP, Dense, ShortcutMoE)
        oracle = FastH200NemoChonkOracle(ckpt_dir, device=torch.device("cpu"))
        tap_ids_4 = (0, 2, 3, 5)
        toks_sparse = torch.randint(4, 120, (2, 16), dtype=torch.int64)
        taps_s, h_s = oracle.forward_taps_batched(toks_sparse, tap_ckpt_ids=tap_ids_4)
        assert taps_s.shape == (2, 16, 5, 64) and h_s.shape == (2, 16, 64)
        assert torch.isfinite(taps_s).all() and torch.isfinite(h_s).all()

        # 3d. verify_oracle_parity standalone + with exact reference JSON
        p_res = verify_oracle_parity(oracle, tap_ids_4=tap_ids_4, topk=16, check_nll=False)
        assert p_res["status"] == "PASS"
        # Build ref JSON matching oracle's own top-1 to verify >98% agreement path
        ref_prompts = []
        for pname, pids in PARITY_TEKKEN_PROMPTS:
            safe = [int(t) % 120 + 2 for t in pids[:16]]
            _, hf = oracle.forward_taps_batched(torch.tensor([safe]), tap_ckpt_ids=tap_ids_4)
            tids, _ = _extract_topk_logprobs_chunked(hf, oracle.w["output"], topk=4, chunk_size=16)
            ref_prompts.append({"name": pname, "token_ids": safe, "ref_top1": tids[0, :, 0].tolist()})
        ref_json = td_p / "ref.json"
        ref_json.write_text(json.dumps({"prompts": ref_prompts}), encoding="utf-8")
        p_ref_res = verify_oracle_parity(oracle, tap_ids_4=tap_ids_4, ref_json_path=ref_json, min_top1_agree=0.98, topk=16, check_nll=False)
        assert p_ref_res["overall_ref_top1_agreement"] == 1.0

        # 3e. Dump CHDF0006 (FP8) from a mini DF3R0001 shard and read back with ChdfOfflineDataset
        df3r_p = td_p / "mini.df3r"
        hdr = struct.pack(DF3R_HEADER_FMT, DF3R_MAGIC, 1, 2, 16, 128, 0, 0, 0, 0, 0, 0)
        with open(df3r_p, "wb") as fp:
            fp.write(hdr)
            fp.write(toks_sparse.to(torch.int32).numpy().astype("<u4").tobytes())
        chdf_p = td_p / "mini_chdf0006.bin"
        d_res = dump_chdf0006_from_tokens(df3r_p, chdf_p, oracle, tap_ids_4=tap_ids_4, batch_size=2, topk=16, tap_dtype="fp8")
        assert d_res["n_seqs"] == 2 and chdf_p.is_file()
        ds = ChdfOfflineDataset(chdf_p, assistant_only=False, include_val=True)
        assert len(ds) == 2 and ds.topk == 16 and ds.hidden_dtype_code == CHDF_DTYPE_FP8_SCALED

    # 4. Verify soup75 exact tensor shapes (2-sided dynamic conv [2, 2, D] & [768, D])
    soup_cfg = DFlashV13Config(
        num_hidden_layers=5, hidden_size=128, intermediate_size=256,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        conv_kernel_size=2, conv_group_size=16, block_size=16, vocab_size=256,
        is_causal=True, target_layer_ids=[5, 21, 39, 57, 72],
    )
    m5 = DFlashV13Model(soup_cfg)
    sd5 = m5.export_state_dict(dtype=torch.bfloat16)
    assert tuple(sd5["layers.0.attention_conv.base_kernel"].shape) == (2, 2, 128)
    assert tuple(sd5["layers.0.attention_conv.kernel_projection.weight"].shape) == (2 * 2 * (128 // 16), 128)
    assert tuple(sd5["layers.0.mlp_conv.base_kernel"].shape) == (2, 2, 128)
    assert tuple(sd5["layers.0.mlp_conv.kernel_projection.weight"].shape) == (2 * 2 * (128 // 16), 128)
    assert m5.load_exported_state_dict(sd5) > 0

    out = {
        "status": "PASS",
        "blocks_72L": len(blocks72),
        "block_counts": counts,
        "default_taps": list(DEFAULT_NEMOCHONK_READOUT_TAPS),
        "synthetic_ckpt_tensors": meta["num_tensors"],
        "ref_top1_agreement": p_ref_res["overall_ref_top1_agreement"],
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DFlash2-v13-DARTree 5L + L2 Beam-3 Trainer & Fast H200 CHDF0006 Dumper")
    ap.add_argument("--self-test", action="store_true", default=False, help="Run NemoChonk oracle, IO loader, parity & soup75 shape self-test")
    ap.add_argument("--smoke-test", action="store_true", default=False)
    ap.add_argument("--extract-io-only", action="store_true", default=False)
    ap.add_argument("--verify-oracle-parity", action="store_true", default=False, help="Verify FastH200NemoChonkOracle finite taps/logprobs/NLL & optional ref top-1 parity")
    ap.add_argument("--parity-ref-json", type=str, default="", help="Optional JSON with reference prompts & ref_top1 token lists for >98% agreement check")
    ap.add_argument("--parity-min-agree", type=float, default=0.98)
    ap.add_argument("--parity-max-nll", type=float, default=6.5)
    ap.add_argument("--dump-chdf0006", action="store_true", default=False)
    ap.add_argument("--teacher-dir", type=str, default="")
    ap.add_argument("--tap-layers", type=str, default="", help="Comma-separated 5 tap ckpt_layer_ids (default: auto from --init-dflash2-dir or 5,21,39,57,72)")
    ap.add_argument("--no-qscale-mxfp8", action="store_true", default=False, help="Skip load-time qscale_weight MXFP8 roundtrip in FastH200NemoChonkOracle")
    ap.add_argument("--dump-in", type=str, default="", help="Input DF3R0001/CHTK0001 file or dir for --dump-chdf0006")
    ap.add_argument("--dump-out", type=str, default="", help="Output CHDF0006 .bin file or dir for --dump-chdf0006")
    ap.add_argument("--dump-batch-size", type=int, default=12)
    ap.add_argument("--dump-topk", type=int, default=64)
    ap.add_argument("--tap-dtype", choices=["fp8", "bf16"], default="fp8", help="CHDF0006 tap storage dtype (fp8=2x smaller!)")

    ap.add_argument("--chtk-dir", type=str, default="", help="Training CHDF0006 .bin dir or file")
    ap.add_argument("--val-think-on-dir", type=str, default="", help="Held-out Val-Think-ON CHDF0006 file/dir")
    ap.add_argument("--val-think-off-dir", type=str, default="", help="Held-out Val-Think-OFF CHDF0006 file/dir")
    ap.add_argument("--val-chtk-dir", type=str, default="", help="Fallback single val CHDF0006 auto-split by [THINK]")
    ap.add_argument("--io-weights", type=str, default="", help="nemochonk_io_bf16.safetensors or teacher dir")
    ap.add_argument("--init-dflash2-dir", type=str, default="", help="Warm-start 5L DFlash2 dir (e.g. soup75)")
    ap.add_argument("--out-dir", type=str, default="/workspace/out/dflash2_v13_dartree")

    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--anchors-per-seq", type=int, default=12)
    ap.add_argument("--ctx-len", type=int, default=2048, help="Max context length in curriculum (1536..2048)")
    ap.add_argument("--wrap-aug-prob", type=float, default=0.15, help="Sliding-window wraparound aug probability")
    ap.add_argument("--stage1-steps", type=int, default=10000)
    ap.add_argument("--stage2-steps", type=int, default=4000)
    ap.add_argument("--lr-stage1", type=float, default=1.2e-4)
    ap.add_argument("--lr-stage2-refiner", type=float, default=3e-4)
    ap.add_argument("--lr-stage2-backbone", type=float, default=2e-5)
    ap.add_argument("--lm-chunk-size", type=int, default=256)
    ap.add_argument("--ss-prob", type=float, default=0.35)
    ap.add_argument("--branch2-weight", type=float, default=0.30)
    ap.add_argument("--fork1-weight", type=float, default=0.25)
    ap.add_argument("--survival-weight", type=float, default=0.15)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--val-every-steps", type=int, default=250)
    ap.add_argument("--val-batches", type=int, default=8)
    ap.add_argument("--val-patience", type=int, default=0)
    ap.add_argument("--save-every-minutes", type=float, default=20.0)
    ap.add_argument("--max-wall-minutes", type=float, default=0.0)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--grad-checkpoint", action="store_true", default=False)
    ap.add_argument("--no-qat", action="store_true", default=False)
    ap.add_argument("--no-export-dspark", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=20261231)
    return ap.parse_args(argv)


def _resolve_cli_tap_ids_4(args: argparse.Namespace) -> Tuple[int, ...]:
    if args.tap_layers:
        vals = [int(x.strip()) for x in args.tap_layers.split(",") if x.strip()]
        if len(vals) == 5:
            _, resolved = resolve_spark_tap_alignment(vals, num_target_layers=72, tap_mode="readout")
            return tuple(resolved[:4])
        if len(vals) == 4:
            return tuple(vals)
        raise ValueError(f"--tap-layers expects 4 or 5 comma-separated ints, got {vals}")
    if args.init_dflash2_dir:
        cfg_p = Path(args.init_dflash2_dir) / "config.json"
        if cfg_p.is_file():
            tmp = DFlashV13Config()
            tmp.inherit_from_config_json(json.loads(cfg_p.read_text(encoding="utf-8")))
            _, resolved = resolve_spark_tap_alignment(
                tmp.target_layer_ids, num_target_layers=tmp.num_target_layers, tap_mode=tmp.tap_mode
            )
            return tuple(resolved[:4])
    return DEFAULT_NEMOCHONK_READOUT_TAPS[:4]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if args.smoke_test:
        run_smoke_test()
        return 0

    if args.extract_io_only:
        assert args.teacher_dir and args.io_weights, "--extract-io-only requires --teacher-dir and --io-weights"
        res = extract_io_weights_file(args.teacher_dir, args.io_weights)
        print(json.dumps(res, indent=2), flush=True)
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.verify_oracle_parity:
        assert args.teacher_dir, "--verify-oracle-parity requires --teacher-dir"
        tap_ids_4 = _resolve_cli_tap_ids_4(args)
        oracle = FastH200NemoChonkOracle(
            Path(args.teacher_dir), device=device, use_qscale_mxfp8=not bool(args.no_qscale_mxfp8)
        )
        res = verify_oracle_parity(
            oracle,
            tap_ids_4=tap_ids_4,
            ref_json_path=Path(args.parity_ref_json) if args.parity_ref_json else None,
            min_top1_agree=float(args.parity_min_agree),
            max_nll=float(args.parity_max_nll),
            topk=int(args.dump_topk),
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if args.dump_chdf0006:
        assert args.teacher_dir and args.dump_in and args.dump_out, (
            "--dump-chdf0006 requires --teacher-dir, --dump-in, and --dump-out"
        )
        tap_ids_4 = _resolve_cli_tap_ids_4(args)
        oracle = FastH200NemoChonkOracle(
            Path(args.teacher_dir), device=device, use_qscale_mxfp8=not bool(args.no_qscale_mxfp8)
        )
        in_p = Path(args.dump_in)
        out_p = Path(args.dump_out)
        results = []
        if in_p.is_file():
            results.append(
                dump_chdf0006_from_tokens(
                    in_p, out_p, oracle, tap_ids_4=tap_ids_4, batch_size=int(args.dump_batch_size),
                    topk=int(args.dump_topk), tap_dtype=args.tap_dtype, lm_chunk_size=int(args.lm_chunk_size),
                )
            )
        elif in_p.is_dir():
            out_p.mkdir(parents=True, exist_ok=True)
            files = sorted(list(in_p.glob("*.df3r")) + list(in_p.glob("*.bin")))
            if not files:
                raise FileNotFoundError(f"No .df3r / .bin token shards in {in_p}")
            for f in files:
                dst = out_p / f"{f.stem}_chdf0006.bin"
                if dst.is_file() and dst.stat().st_size > CHDF_HDR_SIZE:
                    print(f"[CHDF0006 Skip Existing] {dst} ({dst.stat().st_size / (1024 ** 3):.2f} GiB)", flush=True)
                    continue
                results.append(
                    dump_chdf0006_from_tokens(
                        f, dst, oracle, tap_ids_4=tap_ids_4, batch_size=int(args.dump_batch_size),
                        topk=int(args.dump_topk), tap_dtype=args.tap_dtype, lm_chunk_size=int(args.lm_chunk_size),
                    )
                )
        else:
            raise FileNotFoundError(f"--dump-in not found: {in_p}")
        print(json.dumps(results, indent=2), flush=True)
        return 0

    assert args.chtk_dir and args.io_weights, "Training requires --chtk-dir and --io-weights"

    cfg = DFlashV13Config(
        block_size=min(16, int(args.block_size)),
        qat_wht16_nvfp4=not bool(args.no_qat),
        qat_fc_only=False,
        export_dspark=not bool(args.no_export_dspark),
    )

    src_sd: Optional[Dict[str, torch.Tensor]] = None
    if args.init_dflash2_dir:
        init_dir = Path(args.init_dflash2_dir)
        cfg_p = init_dir / "config.json"
        if cfg_p.is_file():
            cfg.inherit_from_config_json(json.loads(cfg_p.read_text(encoding="utf-8")))
        st_p = init_dir / "model.safetensors"
        if not st_p.is_file():
            cands = sorted(init_dir.glob("*.safetensors"))
            if not cands:
                raise FileNotFoundError(f"No safetensors found in {init_dir}")
            st_p = cands[0]
        src_sd = st_load_file(str(st_p)) if HAS_SAFETENSORS else torch.load(st_p, map_location="cpu", weights_only=False)

    train_ds = ChdfOfflineDataset(args.chtk_dir, assistant_only=True, include_val=False, seed=int(args.seed))
    val_on_ds = (
        ChdfOfflineDataset(args.val_think_on_dir, assistant_only=True, include_val=True, seed=int(args.seed) + 1)
        if args.val_think_on_dir
        else (
            ChdfOfflineDataset(args.val_chtk_dir, assistant_only=True, include_val=True, think_filter="think_on", seed=int(args.seed) + 1)
            if args.val_chtk_dir
            else None
        )
    )
    val_off_ds = (
        ChdfOfflineDataset(args.val_think_off_dir, assistant_only=True, include_val=True, seed=int(args.seed) + 2)
        if args.val_think_off_dir
        else (
            ChdfOfflineDataset(args.val_chtk_dir, assistant_only=True, include_val=True, think_filter="think_off", seed=int(args.seed) + 2)
            if args.val_chtk_dir
            else None
        )
    )

    io_w = load_io_weights_only(args.io_weights, device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    summary = run_training_pipeline(
        cfg=cfg,
        train_ds=train_ds,
        io_weights=io_w,
        out_dir=Path(args.out_dir),
        device=device,
        src_dflash2_sd=src_sd,
        val_on_ds=val_on_ds,
        val_off_ds=val_off_ds,
        anchors_per_seq=int(args.anchors_per_seq),
        max_ctx_len=int(args.ctx_len),
        batch_size=int(args.batch_size),
        stage1_steps=int(args.stage1_steps),
        stage2_steps=int(args.stage2_steps),
        lr_stage1=float(args.lr_stage1),
        lr_stage2_refiner=float(args.lr_stage2_refiner),
        lr_stage2_backbone=float(args.lr_stage2_backbone),
        lm_chunk_size=int(args.lm_chunk_size),
        wrap_aug_prob=float(args.wrap_aug_prob),
        ss_prob=float(args.ss_prob),
        branch2_weight=float(args.branch2_weight),
        fork1_weight=float(args.fork1_weight),
        survival_weight=float(args.survival_weight),
        use_grad_checkpoint=bool(args.grad_checkpoint),
        ema_decay=float(args.ema_decay),
        val_every_steps=int(args.val_every_steps),
        val_batches_per_split=int(args.val_batches),
        val_patience=int(args.val_patience),
        save_every_minutes=float(args.save_every_minutes),
        max_wall_minutes=float(args.max_wall_minutes),
        log_every=int(args.log_every),
        seed=int(args.seed),
    )
    print(json.dumps({"status": "DONE", "elapsed_min": summary["elapsed_min"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
