#!/usr/bin/env python3
"""3-Tap Zero-Init Residual EAGLE-3 + HASS On-Policy Trainer for spark.cu v7.

Trains a drop-in 3-Tap EAGLE-3 + HASS (Harmonized Speculative Sampling) drafter
for NemoChonk-Nano-95B-A7B on 1x RTX PRO 6000 96 GB Blackwell (<3 hrs / <$5).

Key v7 Architecture & Training Upgrades over v1:
  1. **3-Tap Zero-Init Residual Projector (`mtp_fc_3tap.weight` [3072, 9216]):**
     Matches Engineer A's `src/model.cu` contract bit-for-bit:
       - `taps[:, 0]` (`h_0`, Block 2) and `taps[:, 1]` (`h_1`, Block 20) are
         ALREADY unit-RMSNorm'd (`eps=1e-5`); `taps[:, 2]` (`h_2`, Block 39)
         is `d_final_hidden_`.
       - `h_cat = cat([taps[:, 0], taps[:, 1], rms_norm_unit(taps[:, 2])], dim=-1)`
       - `h_fused = taps[:, 2] + F.linear(h_cat, mtp_fc_3tap.weight)`
       - `mtp_fc_3tap.weight` is initialized to **exact zero** so Step 0 starts
         at exact stock pretrained `E[L]`!
       - Applied ONLY on step `k == 0` (trunk sync step); chained steps
         `k == 1..K-1` feed the drafter's own `h_out` unchanged!
  2. **CHE30002 (3-tap) + CHE30001 (1-tap fallback) Zero-Copy Memmap Loader:**
     Consumes `spark-cu --dump-teacher-3tap` (`"CHE30002"`: `n_seqs, seq_len,
     hidden_dim=3072, n_taps=3, topk=16, vocab_size=262144`) AND cleanly falls
     back to legacy `"CHE30001"` single-tap dumps.
  3. **HASS + Sharp EAGLE-3 Loss (`K=5`, step weights `[1.0, 0.90, 0.85, 0.75, 0.65]`):**
       - Sharp `T=1.0` Top-16 KL (`0.70`) + Top-1 CE anchor (`0.30`) computed in
         a single ultra-low-VRAM 512-token chunked LM-head autograd op (~0.5 GB
         peak VRAM on V=262,144, zero extra LM-head GEMMs!).
       - `0.05` cosine alignment `(1 - cos(h_draft^(k), h_2^(t+1+k)))`.
       - Full HASS BPTT (`detach_h=False`) + scheduled sampling ramp
         `ss_prob: 0.0 -> 0.25` across the second half of training!
  4. **~105M Trainable Params (BF16 forward / FP32 AdamW master weights):**
     `mtp_fc_3tap.weight` (`lr * 2.0`), `mtp_linear`, `mtp.dsa.{wq,wk,wv,wo}`,
     `mtp.moe.{gate,down_proj,up_proj,shared_w1,shared_w2}`, and all `mtp` norms.
     All 512 MXFP4 routed experts + `tok_embeddings` + `output` stay FROZEN!
  5. **Built-in BEFORE vs AFTER Domain Evaluation & Clean Drop-In Export:**
     Prints held-out `alpha_0..alpha_4` and `E[L]` at `K=3, 4, 5` across
     `English`, `Code`, `JSON/Math`, `French/Multilingual` (+ fine domains
     `code`, `math`, `json`, `prose`, `french`, `multilingual`), selects best
     checkpoint by held-out `E[L]@K3/K4`, and exports `eagle3_v7_3tap.safetensors`
     (BF16 weights + fresh exact upward power-of-2 FP32 `.qscale_weight` for
     MXFP8 layers) — drop-in loadable by:
       `spark-cu --eagle3-mtp eagle3_v7_3tap.safetensors`

Usage:
  python3 spark.cu/tools/train_eagle3_v7.py \\
    --model-dir /path/to/NemoChonk-Nano-95B-A7B \\
    --teacher-bin eagle3_v7_data/teacher_3tap.bin \\
    --manifest-jsonl eagle3_v7_data/tokens_v7.manifest.jsonl \\
    --out-dir eagle3_v7_runs/v7_3tap \\
    --epochs 4 --batch-size 8 --grad-accum 2 --lr 1e-4

  # Unit & parity self-test (3-tap zero-init, CHE30002/CHE30001 I/O, sharp KL+CE
  # gradcheck, vectorized K=5 TTT == sequential KV cache, HASS mini-train & export):
  python3 spark.cu/tools/train_eagle3_v7.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

# Ensure sibling tools are importable
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from train_eagle3_mtp import (  # noqa: E402
    MTP_INDEXER_MXFP8_KEY,
    MTP_MXFP8_LINEAR_KEYS,
    _E2M1_VALUES,
    _FP8_E4M3_MAX,
    clamped_relu2,
    compute_mxfp8_qscale_f32,
    dequantize_mxfp4_e8m0_to_bf16,
    fp32_lm_head_mm,
    layer_norm_f32,
    rms_norm,
)


# ---------------------------------------------------------------------------
# Binary Format Specifications (`CHE30002` 3-Tap + `CHE30001` 1-Tap Fallback)
# ---------------------------------------------------------------------------

TEACHER_MAGIC_V1 = b"CHE30001"
TEACHER_HEADER_V1_FMT = "<8sIIIIII32s"
TEACHER_HEADER_V1_SIZE = struct.calcsize(TEACHER_HEADER_V1_FMT)  # 64 bytes
assert TEACHER_HEADER_V1_SIZE == 64

TEACHER_MAGIC_V2 = b"CHE30002"
TEACHER_HEADER_V2_CORE_FMT = "<8sIIIIII"
TEACHER_HEADER_V2_CORE_SIZE = struct.calcsize(TEACHER_HEADER_V2_CORE_FMT)  # 32 bytes
TEACHER_HEADER_V2_PADDED_SIZE = 64
assert TEACHER_HEADER_V2_CORE_SIZE == 32

EVAL_GROUP_ORDER: tuple[str, ...] = ("English", "Code", "JSON/Math", "French/Multilingual")
FINE_GROUP_ORDER: tuple[str, ...] = ("code", "math", "json", "prose", "french", "multilingual")

_DOMAIN_TO_EVAL_GROUP: dict[str, str] = {
    "coding": "Code", "code": "Code", "sql": "Code", "html": "Code",
    "math": "JSON/Math", "json": "JSON/Math", "format": "JSON/Math", "json/math": "JSON/Math",
    "prose": "English", "summary": "English", "narrative": "English", "reasoning": "English",
    "chat": "English", "english": "English",
    "french": "French/Multilingual", "portuguese": "French/Multilingual",
    "spanish": "French/Multilingual", "german": "French/Multilingual",
    "japanese": "French/Multilingual", "multilingual": "French/Multilingual",
    "french/multilingual": "French/Multilingual",
}

_DOMAIN_TO_FINE_GROUP: dict[str, str] = {
    "coding": "code", "code": "code", "sql": "code", "html": "code",
    "math": "math",
    "json": "json", "format": "json",
    "prose": "prose", "summary": "prose", "narrative": "prose", "reasoning": "prose", "chat": "prose",
    "french": "french",
    "portuguese": "multilingual", "spanish": "multilingual", "german": "multilingual",
    "japanese": "multilingual", "multilingual": "multilingual",
}


def teacher_v7_record_stride(seq_len: int, hidden_dim: int, n_taps: int, topk: int) -> int:
    """Exact byte stride of one record in `CHE30002` (or `CHE30001` with `n_taps=1`).

    Record layout:
      tokens      : [seq_len]                 int32   (seq_len * 4 B)
      taps        : [seq_len, n_taps, dim]    bf16    (seq_len * n_taps * dim * 2 B)
      topk_ids    : [seq_len, topk]           int32   (seq_len * topk * 4 B, if topk > 0)
      topk_logits : [seq_len, topk]           float32 (seq_len * topk * 4 B, if topk > 0)
    """
    per_tok = 4 + n_taps * hidden_dim * 2 + (topk * 8 if topk > 0 else 0)
    return seq_len * per_tok


def pack_teacher_v2_header(
    n_seqs: int,
    seq_len: int,
    hidden_dim: int = 3072,
    n_taps: int = 3,
    topk: int = 16,
    vocab_size: int = 262144,
    padded_64: bool = True,
) -> bytes:
    """Pack `CHE30002` header (64B padded by default, or 32B compact)."""
    core = struct.pack(
        TEACHER_HEADER_V2_CORE_FMT,
        TEACHER_MAGIC_V2,
        n_seqs,
        seq_len,
        hidden_dim,
        n_taps,
        topk,
        vocab_size,
    )
    if padded_64:
        return core + b"\x00" * (TEACHER_HEADER_V2_PADDED_SIZE - len(core))
    return core


def read_teacher_v7_header(path: Path) -> dict[str, Any]:
    """Read and validate either `CHE30002` (3-tap) or `CHE30001` (1-tap fallback)."""
    actual_bytes = path.stat().st_size
    with open(path, "rb") as f:
        hdr = f.read(64)
    if len(hdr) < 32:
        raise ValueError(f"Truncated teacher header in {path} ({len(hdr)} bytes)")

    magic = hdr[:8]
    if magic == TEACHER_MAGIC_V2:
        _, n_seqs, seq_len, hidden_dim, n_taps, topk, vocab_size = struct.unpack(
            TEACHER_HEADER_V2_CORE_FMT, hdr[:32]
        )
        if n_taps < 1 or n_taps > 16:
            raise ValueError(f"Invalid n_taps={n_taps} in {path}")
        stride = teacher_v7_record_stride(seq_len, hidden_dim, n_taps, topk)
        payload_bytes = n_seqs * stride
        header_size = actual_bytes - payload_bytes
        if header_size not in (32, 36, 40, 48, 64, 128):
            raise ValueError(
                f"CHE30002 size mismatch in {path}: actual={actual_bytes:,}, "
                f"payload={payload_bytes:,} ({n_seqs} x {stride:,}), remainder={header_size} "
                f"(expected header_size 32 or 64)"
            )
        return {
            "magic": "CHE30002",
            "header_size": header_size,
            "num_seqs": n_seqs,
            "seq_len": seq_len,
            "hidden_dim": hidden_dim,
            "n_taps": n_taps,
            "topk": topk,
            "vocab_size": vocab_size,
            "record_stride": stride,
            "expected_bytes": header_size + payload_bytes,
            "actual_bytes": actual_bytes,
        }

    if magic == TEACHER_MAGIC_V1:
        if len(hdr) < TEACHER_HEADER_V1_SIZE:
            raise ValueError(f"Truncated CHE30001 header in {path}")
        _, n_seqs, seq_len, hidden_dim, topk, vocab_size, hidden_dtype, _ = struct.unpack(
            TEACHER_HEADER_V1_FMT, hdr[:TEACHER_HEADER_V1_SIZE]
        )
        if hidden_dtype != 0:
            raise ValueError(f"Unsupported CHE30001 hidden_dtype={hidden_dtype} (expected 0=BF16)")
        stride = teacher_v7_record_stride(seq_len, hidden_dim, 1, topk)
        expected_bytes = TEACHER_HEADER_V1_SIZE + n_seqs * stride
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"CHE30001 size mismatch in {path}: actual={actual_bytes:,} vs expected={expected_bytes:,}"
            )
        return {
            "magic": "CHE30001",
            "header_size": TEACHER_HEADER_V1_SIZE,
            "num_seqs": n_seqs,
            "seq_len": seq_len,
            "hidden_dim": hidden_dim,
            "n_taps": 1,
            "topk": topk,
            "vocab_size": vocab_size,
            "record_stride": stride,
            "expected_bytes": expected_bytes,
            "actual_bytes": actual_bytes,
        }

    raise ValueError(f"Unknown teacher magic in {path}: {magic!r} (expected b'CHE30002' or b'CHE30001')")


# ---------------------------------------------------------------------------
# Unit RMSNorm (No Learned Weight — Matches Block 2/20/39 3-Tap Contract)
# ---------------------------------------------------------------------------

def rms_norm_unit(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Unit RMSNorm (`x / sqrt(mean(x^2) + eps)`) in FP32, cast back to `x.dtype`."""
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps)).to(x.dtype)


# ---------------------------------------------------------------------------
# Ultra-Low-VRAM Exact Full-Vocab Sharp Top-K KL + Top-1 CE Autograd Op
# ---------------------------------------------------------------------------

class _ChunkedLMHeadSharpKLCE(torch.autograd.Function):
    """Computes exact full-vocab loss in 512-token chunks:
        L = w_kl * T^2 * KL(softmax(top_logits / T) || softmax(h @ W.T / T))
          + w_ce * CE(y_top1, softmax(h @ W.T))
    plus exact `dL/dh` in the SAME single pass (zero recomputation, ~0.5 GB VRAM
    on V=262,144 instead of ~51 GB, and returns `kl_mean`, `ce_mean`, `argmax_ids`!).
    """

    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,            # [N, D]
        lm_head_w: torch.Tensor,    # [V, D] FROZEN
        top_ids: torch.Tensor,      # [N, K] int64
        top_probs: torch.Tensor,    # [N, K] float32 (softmax(top_logits / T))
        y_top1: torch.Tensor,       # [N] int64 (exact teacher argmax token)
        temp: float,
        w_kl: float,
        w_ce: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tok, dim = h.shape
        device = h.device
        t_val = float(temp)
        inv_t = 1.0 / t_val
        kd_scale = t_val * t_val
        wk = float(w_kl)
        wc = float(w_ce)
        need_grad = h.requires_grad
        same_temp = abs(t_val - 1.0) < 1e-7

        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        total_kl = torch.zeros((), dtype=torch.float32, device=device)
        total_ce = torch.zeros((), dtype=torch.float32, device=device)
        argmax_ids = torch.empty(n_tok, dtype=torch.int64, device=device)
        grad_h = torch.empty((n_tok, dim), dtype=h.dtype, device=device) if need_grad else None

        w_cast = lm_head_w
        for off in range(0, n_tok, chunk_size):
            end = min(n_tok, off + chunk_size)
            c_len = end - off
            hc = h[off:end]
            ids_c = top_ids[off:end]          # [C, K]
            probs_c = top_probs[off:end]      # [C, K]
            y1_c = y_top1[off:end]            # [C]

            # Exact FP32 logits [C, V]
            logits = fp32_lm_head_mm(hc.to(w_cast.dtype), w_cast)
            argmax_ids[off:end] = logits.argmax(dim=-1)

            # Sharp T=1.0 Top-1 Cross-Entropy anchor: lse(z) - z[y_top1]
            lse_1 = torch.logsumexp(logits, dim=-1)
            z_y1 = logits.gather(-1, y1_c.unsqueeze(-1)).squeeze(-1)
            ce_c = lse_1 - z_y1                                       # [C]

            # Top-K KL at temperature T
            if same_temp:
                z_t = logits
                lse_t = lse_1
            else:
                z_t = logits * inv_t
                lse_t = torch.logsumexp(z_t, dim=-1)
            z_top = z_t.gather(-1, ids_c)                             # [C, K]
            kl_ce_c = lse_t - (probs_c * z_top).sum(dim=-1)
            neg_ent = (probs_c * probs_c.clamp_min(1e-12).log()).sum(dim=-1)
            kl_c = (kl_ce_c + neg_ent) * kd_scale                     # [C]

            comb_c = wk * kl_c + wc * ce_c
            total_kl = total_kl + kl_c.sum()
            total_ce = total_ce + ce_c.sum()
            total_loss = total_loss + comb_c.sum()

            if need_grad and grad_h is not None:
                if same_temp:
                    # Unified single-softmax gradient: (wk + wc) * q - wk * p_sparse - wc * e_{y1}
                    dq = torch.softmax(logits, dim=-1)
                    if abs((wk + wc) - 1.0) > 1e-7:
                        dq.mul_(wk + wc)
                    if wk != 0.0:
                        dq.scatter_add_(-1, ids_c, -wk * probs_c)
                    if wc != 0.0:
                        neg_wc = torch.full((c_len, 1), -wc, dtype=torch.float32, device=device)
                        dq.scatter_add_(-1, y1_c.unsqueeze(-1), neg_wc)
                else:
                    # General T: wk * T * (q_T - p_sparse) + wc * (q_1 - e_{y1})
                    dq = torch.zeros_like(logits)
                    if wk != 0.0:
                        q_t = torch.softmax(z_t, dim=-1)
                        q_t.scatter_add_(-1, ids_c, -probs_c)
                        dq.add_(q_t, alpha=wk * t_val)
                    if wc != 0.0:
                        q_1 = torch.softmax(logits, dim=-1)
                        neg_one = torch.full((c_len, 1), -1.0, dtype=torch.float32, device=device)
                        q_1.scatter_add_(-1, y1_c.unsqueeze(-1), neg_one)
                        dq.add_(q_1, alpha=wc)

                if dq.device.type == "cuda" and w_cast.dtype == torch.bfloat16:
                    try:
                        gh_c = torch.mm(dq.to(torch.bfloat16), w_cast, out_dtype=torch.float32)
                    except TypeError:
                        gh_c = torch.mm(dq.to(torch.bfloat16), w_cast).float()
                else:
                    gh_c = torch.mm(dq.to(w_cast.dtype), w_cast).float()
                gh_c.mul_(1.0 / float(n_tok))
                grad_h[off:end] = gh_c.to(h.dtype)

        inv_n = 1.0 / float(max(1, n_tok))
        loss = total_loss * inv_n
        kl_mean = (total_kl * inv_n).detach()
        ce_mean = (total_ce * inv_n).detach()

        if need_grad and grad_h is not None:
            ctx.save_for_backward(grad_h)
        else:
            ctx.save_for_backward()
        ctx.mark_non_differentiable(kl_mean, ce_mean, argmax_ids)
        return loss, kl_mean, ce_mean, argmax_ids

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor, _g_kl: Any, _g_ce: Any, _g_am: Any):
        saved = ctx.saved_tensors
        if not saved:
            return None, None, None, None, None, None, None, None, None
        (grad_h,) = saved
        return grad_h * grad_loss.to(grad_h.dtype), None, None, None, None, None, None, None, None


def chunked_lm_head_sharp_kl_ce(
    h: torch.Tensor,
    lm_head_w: torch.Tensor,
    top_ids: torch.Tensor,
    top_probs: torch.Tensor,
    y_top1: torch.Tensor,
    temp: float = 1.0,
    w_kl: float = 0.70,
    w_ce: float = 0.30,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable chunked sharp KL + Top-1 CE loss + free argmax predictions."""
    return _ChunkedLMHeadSharpKLCE.apply(
        h, lm_head_w, top_ids, top_probs, y_top1, temp, w_kl, w_ce, chunk_size
    )


# ---------------------------------------------------------------------------
# NemoChonk v7 3-Tap EAGLE-3 Trainable Module (~105.4M Trainable Params)
# ---------------------------------------------------------------------------

class NemoChonkMTPv7Module(nn.Module):
    """Exact PyTorch replica of NemoChonk `mtp_layers.0` + v7 3-Tap Residual Projector.

    - Step k == 0 (trunk sync):
        `h_cat = cat([taps[:, :, 0], taps[:, :, 1], rms_norm_unit(taps[:, :, 2])], dim=-1)`
        `h_fused = taps[:, :, 2] + F.linear(h_cat, mtp_fc_3tap.weight)`
      where `mtp_fc_3tap.weight` (`[3072, 9216]`) is initialized to **exact zero**
      so Step 0 matches stock pretrained `E[L]` bit-for-bit!
    - Steps k == 1..K-1 (chained draft steps):
        Feeds drafter's own `h_out` directly (NO `mtp_fc_3tap`!).
    """

    def __init__(
        self,
        params: dict[str, Any],
        tensors: dict[str, torch.Tensor],
        use_3tap: bool = True,
        experts_w1_bf16: torch.Tensor | None = None,
        experts_w2_bf16: torch.Tensor | None = None,
        experts_packed: dict[str, torch.Tensor] | None = None,
        train_indexer_aux: bool = False,
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.params = params
        self.dim = int(params["dim"])
        self.n_heads = int(params["n_heads"])
        self.head_dim = int(params["head_dim"])
        self.eps = float(params["norm_eps"])
        self.clamp_scale = float(params["squared_relu_tanh_clamp_scale"])
        moe_cfg = params["moe"]
        self.num_experts = int(moe_cfg["num_experts"])
        self.top_k_experts = int(moe_cfg["num_experts_per_tok"])
        self.routed_scale = float(moe_cfg["routed_scale"])
        self.router_bias_space = str(moe_cfg.get("router_bias_space", "score"))
        self.latent_dim = int(moe_cfg["expert_latent_dim"])
        self.expert_hidden_dim = int(moe_cfg["expert_hidden_dim"])
        mdsa = params["mtp"]["dsa"]
        self.idx_heads = int(mdsa["n_heads"])
        self.idx_dim = int(mdsa["head_dim"])
        self.idx_eps = float(mdsa.get("norm_eps", 1e-6))
        self.use_3tap = use_3tap
        self.train_indexer_aux = train_indexer_aux
        self.use_grad_checkpoint = use_grad_checkpoint

        # Frozen embeddings & LM head (BF16)
        self.register_buffer("tok_embeddings", tensors["tok_embeddings.weight"].to(torch.bfloat16), persistent=False)
        self.register_buffer("lm_head", tensors["output.weight"].to(torch.bfloat16), persistent=False)

        # Frozen 512 MXFP4 routed experts (pre-dequantized BF16 or packed U8)
        self.low_vram_experts = experts_w1_bf16 is None
        if not self.low_vram_experts:
            assert experts_w1_bf16 is not None and experts_w2_bf16 is not None
            self.register_buffer("experts_w1", experts_w1_bf16, persistent=False)
            self.register_buffer("experts_w2", experts_w2_bf16, persistent=False)
        else:
            assert experts_packed is not None
            self.register_buffer("exp_w1_u8", experts_packed["w1_u8"], persistent=False)
            self.register_buffer("exp_s1_u8", experts_packed["s1_u8"], persistent=False)
            self.register_buffer("exp_w2_u8", experts_packed["w2_u8"], persistent=False)
            self.register_buffer("exp_s2_u8", experts_packed["s2_u8"], persistent=False)
            self.register_buffer("e2m1_lut", torch.tensor(_E2M1_VALUES, dtype=torch.float32), persistent=False)

        # Frozen non-differentiable router biases (FP32)
        self.register_buffer("router_biases", tensors["mtp_layers.0.router_biases"].float(), persistent=False)

        # v7 3-Tap Zero-Init Residual Projector: [3072, 9216] FP32 master, exact zeros at init!
        if self.use_3tap:
            if "mtp_fc_3tap.weight" in tensors:
                self.mtp_fc_3tap = nn.Parameter(tensors["mtp_fc_3tap.weight"].float().contiguous())
            else:
                self.mtp_fc_3tap = nn.Parameter(torch.zeros((self.dim, 3 * self.dim), dtype=torch.float32))
        else:
            self.mtp_fc_3tap = None

        # Trainable FP32 master parameters for mtp_layers.0
        def p_fp32(key: str) -> nn.Parameter:
            return nn.Parameter(tensors[key].float().contiguous())

        self.norm_e = p_fp32("mtp_norm_e.weight")
        self.norm_h = p_fp32("mtp_norm_h.weight")
        self.mtp_linear = p_fp32("mtp_linear.weight")
        self.mtp_norm = p_fp32("mtp_norm.weight")

        self.attention_norm = p_fp32("mtp_layers.0.attention_norm.weight")
        self.wq = p_fp32("mtp_layers.0.attention.wq.weight")
        self.wk = p_fp32("mtp_layers.0.attention.wk.weight")
        self.wv = p_fp32("mtp_layers.0.attention.wv.weight")
        self.wo = p_fp32("mtp_layers.0.attention.wo.weight")

        self.ffn_norm = p_fp32("mtp_layers.0.ffn_norm.weight")
        self.shortcut_pre_norm = p_fp32("mtp_layers.0.shortcut_moe_pre_norm.weight")
        self.gate = p_fp32("mtp_layers.0.gate.weight")
        self.down_proj = p_fp32("mtp_layers.0.routed_expert_down_proj.weight")
        self.routed_norm = p_fp32("mtp_layers.0.routed_expert_norm.weight")
        self.up_proj = p_fp32("mtp_layers.0.routed_expert_up_proj.weight")
        self.shared_w1 = p_fp32("mtp_layers.0.shared_experts.w1.weight")
        self.shared_w2 = p_fp32("mtp_layers.0.shared_experts.w2.weight")

        if train_indexer_aux:
            self.idx_q_norm_w = p_fp32("mtp_layers.0.attention.indexer.q_input_norm.weight")
            self.idx_q_norm_b = p_fp32("mtp_layers.0.attention.indexer.q_input_norm.bias")
            self.idx_wq_b = p_fp32("mtp_layers.0.attention.indexer.wq_b.weight")
            self.idx_wk = p_fp32("mtp_layers.0.attention.indexer.wk.weight")
            self.idx_k_norm_w = p_fp32("mtp_layers.0.attention.indexer.k_norm.weight")
            self.idx_k_norm_b = p_fp32("mtp_layers.0.attention.indexer.k_norm.bias")
            self.idx_weights_proj = p_fp32("mtp_layers.0.attention.indexer.weights_proj.weight")

        self._causal_mask_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

    def fuse_3tap(self, taps: torch.Tensor) -> torch.Tensor:
        """Exact 3-Tap Zero-Init Residual Fusion (matches `src/model.cu` bit-for-bit).

        Args:
            taps: `[B, T, 3, D]` where `taps[..., 0, :]` (Block 2) and
                  `taps[..., 1, :]` (Block 20) are ALREADY unit-RMSNorm'd (`eps=1e-5`),
                  and `taps[..., 2, :]` (Block 39) is `d_final_hidden_`.
        Returns:
            `h_fused = taps[..., 2, :] + F.linear(cat([h0, h1, rms_norm_unit(h2)], -1), mtp_fc_3tap)`
        """
        assert self.use_3tap and self.mtp_fc_3tap is not None
        assert taps.ndim == 4 and taps.shape[2] == 3 and taps.shape[3] == self.dim
        dt = taps.dtype
        h0 = taps[:, :, 0, :]
        h1 = taps[:, :, 1, :]
        h2 = taps[:, :, 2, :]
        h2_unit = rms_norm_unit(h2, self.eps)
        h_cat = torch.cat([h0, h1, h2_unit], dim=-1)  # [B, T, 9216]
        delta = F.linear(h_cat, self.mtp_fc_3tap.to(dt))
        return (h2.float() + delta.float()).to(dt)

    def _get_causal_mask(self, t_len: int, device: torch.device) -> torch.Tensor:
        key = (t_len, device)
        m = self._causal_mask_cache.get(key)
        if m is None:
            m = torch.triu(torch.ones(t_len, t_len, dtype=torch.bool, device=device), diagonal=1)
            self._causal_mask_cache[key] = m
        return m

    def _run_routed_experts_core(
        self,
        latent_in: torch.Tensor,      # [N, 768] BF16
        topk_ids: torch.Tensor,       # [N, 10] int64
        topk_weights: torch.Tensor,   # [N, 10] FP32
    ) -> torch.Tensor:
        n_tok, lat_dim = latent_in.shape
        k_tok = topk_ids.shape[1]
        device = latent_in.device

        flat_e = topk_ids.reshape(-1)
        flat_tok = torch.arange(n_tok, device=device, dtype=torch.int64).repeat_interleave(k_tok)
        flat_w = topk_weights.reshape(-1)

        perm = torch.argsort(flat_e)
        sorted_e = flat_e[perm]
        sorted_tok = flat_tok[perm]
        sorted_w = flat_w[perm]

        x_sorted = latent_in[sorted_tok]
        counts = torch.bincount(sorted_e, minlength=self.num_experts).tolist()

        y_chunks: list[torch.Tensor] = []
        off = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            x_e = x_sorted[off : off + c]
            off += c
            if not self.low_vram_experts:
                w1_e = self.experts_w1[e]
                w2_e = self.experts_w2[e]
            else:
                w1_e = dequantize_mxfp4_e8m0_to_bf16(self.exp_w1_u8[e], self.exp_s1_u8[e], self.e2m1_lut)
                w2_e = dequantize_mxfp4_e8m0_to_bf16(self.exp_w2_u8[e], self.exp_s2_u8[e], self.e2m1_lut)
            h_e = clamped_relu2(F.linear(x_e.to(w1_e.dtype), w1_e), self.clamp_scale)
            y_e = F.linear(h_e.to(w2_e.dtype), w2_e)
            y_chunks.append(y_e)

        y_all = torch.cat(y_chunks, dim=0)
        weighted = y_all.float() * sorted_w.float().unsqueeze(-1)
        routed_latent = torch.zeros(n_tok, lat_dim, dtype=torch.float32, device=device)
        routed_latent = routed_latent.index_add(0, sorted_tok, weighted)
        return routed_latent.to(latent_in.dtype)

    def _run_dsa_ttt_step(
        self,
        attn_in: torch.Tensor,
        k0: torch.Tensor | None,
        v0: torch.Tensor | None,
        k_chain: list[torch.Tensor],
        v_chain: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz, t_k, _ = attn_in.shape
        dt = attn_in.dtype
        q = F.linear(attn_in, self.wq.to(dt)).view(bsz, t_k, self.n_heads, self.head_dim).transpose(1, 2)
        k = F.linear(attn_in, self.wk.to(dt)).view(bsz, t_k, 1, self.head_dim).transpose(1, 2)
        v = F.linear(attn_in, self.wv.to(dt)).view(bsz, t_k, 1, self.head_dim).transpose(1, 2)
        sm_scale = self.head_dim ** -0.5

        idx_aux_loss: torch.Tensor | None = None
        if k0 is None:
            if self.train_indexer_aux:
                scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * sm_scale
                cmask = self._get_causal_mask(t_k, attn_in.device)
                scores = scores.masked_fill(cmask.unsqueeze(0).unsqueeze(0), float("-inf"))
                probs = F.softmax(scores, dim=-1)
                attn_out = torch.matmul(probs.to(dt), v)
                idx_aux_loss = self._compute_indexer_aux_loss(attn_in, probs.mean(dim=1).detach(), cmask)
            else:
                k_exp = k.expand(-1, self.n_heads, -1, -1)
                v_exp = v.expand(-1, self.n_heads, -1, -1)
                attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=sm_scale)
        else:
            assert v0 is not None
            k_pref = k0[:, :, :t_k, :]
            v_pref = v0[:, :, :t_k, :]
            scores_pref = torch.matmul(q.float(), k_pref.float().transpose(-2, -1)) * sm_scale
            cmask = self._get_causal_mask(t_k, attn_in.device)
            scores_pref = scores_pref.masked_fill(cmask.unsqueeze(0).unsqueeze(0), float("-inf"))

            kc_list = [kc[:, :, :t_k, :] for kc in k_chain] + [k]
            vc_list = [vc[:, :, :t_k, :] for vc in v_chain] + [v]
            k_self = torch.stack(kc_list, dim=3)
            v_self = torch.stack(vc_list, dim=3)

            scores_self = (q.float().unsqueeze(3) * k_self.float()).sum(dim=-1) * sm_scale
            all_scores = torch.cat([scores_pref, scores_self], dim=-1)
            probs = F.softmax(all_scores, dim=-1)

            out_pref = torch.matmul(probs[..., :t_k], v_pref.float())
            out_self = (probs[..., t_k:].unsqueeze(-1) * v_self.float()).sum(dim=3)
            attn_out = (out_pref + out_self).to(dt)

        attn_flat = attn_out.transpose(1, 2).contiguous().view(bsz, t_k, self.n_heads * self.head_dim)
        out = F.linear(attn_flat, self.wo.to(dt))
        return out, k, v, idx_aux_loss

    def _compute_indexer_aux_loss(
        self,
        attn_in: torch.Tensor,
        target_attn_probs: torch.Tensor,
        cmask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, t_len, _ = attn_in.shape
        dt = attn_in.dtype
        q_in = layer_norm_f32(attn_in, self.idx_q_norm_w, self.idx_q_norm_b, eps=self.idx_eps)
        iq = F.linear(q_in, self.idx_wq_b.to(dt)).view(bsz, t_len, self.idx_heads, self.idx_dim)
        ik_raw = F.linear(attn_in, self.idx_wk.to(dt))
        ik = layer_norm_f32(ik_raw, self.idx_k_norm_w, self.idx_k_norm_b, eps=self.idx_eps)
        iw = F.linear(attn_in, self.idx_weights_proj.to(dt))

        w_scale = (self.idx_dim ** -0.5) * (self.idx_heads ** -0.5)
        dots = torch.einsum("bthd,bsd->bths", iq.float(), ik.float())
        idx_scores = (F.relu(dots) * (iw.float() * w_scale).unsqueeze(-1)).sum(dim=2)
        idx_scores = idx_scores.masked_fill(cmask.unsqueeze(0), float("-inf"))
        log_q = F.log_softmax(idx_scores, dim=-1)
        p = target_attn_probs.float().clamp_min(1e-12)
        return (p * (p.log() - log_q.clamp_min(-1e4))).sum(dim=-1).mean()

    def forward_one_step(
        self,
        tok_ids: torch.Tensor,
        h_prev: torch.Tensor,
        k0: torch.Tensor | None,
        v0: torch.Tensor | None,
        k_chain: list[torch.Tensor],
        v_chain: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Exact single-step forward of `mtp_layers.0` matching `src/model.cu`."""
        bsz, t_k = tok_ids.shape
        emb = F.embedding(tok_ids, self.tok_embeddings)
        dt = emb.dtype

        e_norm = rms_norm(emb, self.norm_e, self.eps)
        h_norm = rms_norm(h_prev.to(dt), self.norm_h, self.eps)
        fused = torch.cat([e_norm, h_norm], dim=-1)
        res = F.linear(fused, self.mtp_linear.to(dt))

        sc_normed = rms_norm(res, self.shortcut_pre_norm, self.eps)
        attn_in = rms_norm(res, self.attention_norm, self.eps)

        attn_out, k_cur, v_cur, idx_aux = self._run_dsa_ttt_step(attn_in, k0, v0, k_chain, v_chain)
        res = (res.float() + attn_out.float()).to(dt)

        ffn_in = rms_norm(res, self.ffn_norm, self.eps)
        sc_flat = sc_normed.reshape(bsz * t_k, self.dim)
        ffn_flat = ffn_in.reshape(bsz * t_k, self.dim)

        router_logits = F.linear(sc_flat.float(), self.gate.float())
        scores = torch.sigmoid(router_logits)
        keys = (router_logits + self.router_biases) if self.router_bias_space == "logit" else (scores + self.router_biases)
        topk_ids = torch.topk(keys, k=self.top_k_experts, dim=-1, sorted=True).indices
        topk_w = scores.gather(1, topk_ids)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True) * self.routed_scale

        latent_in = F.linear(sc_flat, self.down_proj.to(dt))
        if self.training and self.use_grad_checkpoint and latent_in.requires_grad:
            routed_latent = grad_checkpoint(
                self._run_routed_experts_core, latent_in, topk_ids, topk_w, use_reentrant=False
            )
        else:
            routed_latent = self._run_routed_experts_core(latent_in, topk_ids, topk_w)

        routed_normed = rms_norm(routed_latent, self.routed_norm, self.eps)
        routed_out = F.linear(routed_normed, self.up_proj.to(dt))

        shared_h = clamped_relu2(F.linear(ffn_flat, self.shared_w1.to(dt)), self.clamp_scale)
        shared_out = F.linear(shared_h, self.shared_w2.to(dt))

        ffn_out = (routed_out.float() + shared_out.float()).to(dt).view(bsz, t_k, self.dim)
        res = (res.float() + ffn_out.float()).to(dt)
        h_out = rms_norm(res, self.mtp_norm, self.eps)
        return h_out, k_cur, v_cur, idx_aux

    def export_v7_safetensors_dict(self) -> dict[str, torch.Tensor]:
        """Export `mtp_fc_3tap.weight` (BF16) + all updated `mtp_layers.0.*` weights (BF16)
        + fresh exact upward power-of-2 FP32 `.qscale_weight` for MXFP8 layers!

        Drop-in loadable by `spark-cu --eagle3-mtp eagle3_v7_3tap.safetensors`.
        """
        out: dict[str, torch.Tensor] = {}

        if self.use_3tap and self.mtp_fc_3tap is not None:
            out["mtp_fc_3tap.weight"] = (
                self.mtp_fc_3tap.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            )

        mapping = [
            ("mtp_norm_e.weight", self.norm_e),
            ("mtp_norm_h.weight", self.norm_h),
            ("mtp_linear.weight", self.mtp_linear),
            ("mtp_norm.weight", self.mtp_norm),
            ("mtp_layers.0.attention_norm.weight", self.attention_norm),
            ("mtp_layers.0.attention.wq.weight", self.wq),
            ("mtp_layers.0.attention.wk.weight", self.wk),
            ("mtp_layers.0.attention.wv.weight", self.wv),
            ("mtp_layers.0.attention.wo.weight", self.wo),
            ("mtp_layers.0.ffn_norm.weight", self.ffn_norm),
            ("mtp_layers.0.shortcut_moe_pre_norm.weight", self.shortcut_pre_norm),
            ("mtp_layers.0.gate.weight", self.gate),
            ("mtp_layers.0.routed_expert_down_proj.weight", self.down_proj),
            ("mtp_layers.0.routed_expert_norm.weight", self.routed_norm),
            ("mtp_layers.0.routed_expert_up_proj.weight", self.up_proj),
            ("mtp_layers.0.shared_experts.w1.weight", self.shared_w1),
            ("mtp_layers.0.shared_experts.w2.weight", self.shared_w2),
        ]
        if self.train_indexer_aux:
            mapping.extend([
                ("mtp_layers.0.attention.indexer.q_input_norm.weight", self.idx_q_norm_w),
                ("mtp_layers.0.attention.indexer.q_input_norm.bias", self.idx_q_norm_b),
                ("mtp_layers.0.attention.indexer.wq_b.weight", self.idx_wq_b),
                ("mtp_layers.0.attention.indexer.wk.weight", self.idx_wk),
                ("mtp_layers.0.attention.indexer.k_norm.weight", self.idx_k_norm_w),
                ("mtp_layers.0.attention.indexer.k_norm.bias", self.idx_k_norm_b),
                ("mtp_layers.0.attention.indexer.weights_proj.weight", self.idx_weights_proj),
            ])

        mxfp8_set = set(MTP_MXFP8_LINEAR_KEYS)
        if self.train_indexer_aux:
            mxfp8_set.add(MTP_INDEXER_MXFP8_KEY)

        for key, param in mapping:
            w_bf16 = param.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            out[key] = w_bf16
            if key in mxfp8_set:
                qs_key = key[: -len(".weight")] + ".qscale_weight"
                out[qs_key] = compute_mxfp8_qscale_f32(w_bf16)

        return out


# ---------------------------------------------------------------------------
# Fast Checkpoint Loader (Loads ONLY `mtp_layers.0` + `tok_embeddings` + `output`)
# ---------------------------------------------------------------------------

def load_mtp_v7_from_checkpoint(
    model_dir: Path,
    device: torch.device,
    use_3tap: bool = True,
    init_patch: Path | None = None,
    low_vram_experts: bool = False,
    train_indexer_aux: bool = False,
    use_grad_checkpoint: bool = True,
) -> NemoChonkMTPv7Module:
    from safetensors import safe_open

    t0 = time.time()
    params = json.loads((model_dir / "params.json").read_text())
    idx_path = model_dir / "consolidated.safetensors.index.json"
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text())["weight_map"]
    else:
        wm = {}
        for fp in sorted(model_dir.glob("*.safetensors")):
            with safe_open(str(fp), framework="pt", device="cpu") as f:
                for k in f.keys():
                    wm[k] = fp.name

    handles: dict[str, Any] = {}

    def get_t(key: str) -> torch.Tensor:
        sh = wm[key]
        if sh not in handles:
            handles[sh] = safe_open(str(model_dir / sh), framework="pt", device="cpu")
        return handles[sh].get_tensor(key)

    dense_keys = [
        "tok_embeddings.weight",
        "output.weight",
        "mtp_norm_e.weight",
        "mtp_norm_h.weight",
        "mtp_linear.weight",
        "mtp_norm.weight",
        "mtp_layers.0.attention_norm.weight",
        "mtp_layers.0.attention.wq.weight",
        "mtp_layers.0.attention.wk.weight",
        "mtp_layers.0.attention.wv.weight",
        "mtp_layers.0.attention.wo.weight",
        "mtp_layers.0.ffn_norm.weight",
        "mtp_layers.0.shortcut_moe_pre_norm.weight",
        "mtp_layers.0.gate.weight",
        "mtp_layers.0.router_biases",
        "mtp_layers.0.routed_expert_down_proj.weight",
        "mtp_layers.0.routed_expert_norm.weight",
        "mtp_layers.0.routed_expert_up_proj.weight",
        "mtp_layers.0.shared_experts.w1.weight",
        "mtp_layers.0.shared_experts.w2.weight",
    ]
    if train_indexer_aux:
        dense_keys.extend([
            "mtp_layers.0.attention.indexer.q_input_norm.weight",
            "mtp_layers.0.attention.indexer.q_input_norm.bias",
            "mtp_layers.0.attention.indexer.wq_b.weight",
            "mtp_layers.0.attention.indexer.wk.weight",
            "mtp_layers.0.attention.indexer.k_norm.weight",
            "mtp_layers.0.attention.indexer.k_norm.bias",
            "mtp_layers.0.attention.indexer.weights_proj.weight",
        ])

    tensors = {k: get_t(k) for k in dense_keys}

    # Optional warm-start from an existing eagle3 safetensors patch
    if init_patch is not None and init_patch.is_file():
        loaded_keys = []
        with safe_open(str(init_patch), framework="pt", device="cpu") as pf:
            for k in pf.keys():
                if k in tensors or k == "mtp_fc_3tap.weight":
                    tensors[k] = pf.get_tensor(k)
                    loaded_keys.append(k)
        print(f"Warm-started {len(loaded_keys)} tensors from {init_patch}", flush=True)

    # Load all 512 MXFP4 routed experts of mtp_layers.0
    num_experts = int(params["moe"]["num_experts"])
    e_hid = int(params["moe"]["expert_hidden_dim"])
    e_lat = int(params["moe"]["expert_latent_dim"])

    w1_u8_list, s1_u8_list, w2_u8_list, s2_u8_list = [], [], [], []
    for e in range(num_experts):
        ep = f"mtp_layers.0.experts.{e}"
        w1_u8_list.append(get_t(f"{ep}.w1.weight"))
        s1_u8_list.append(get_t(f"{ep}.w1.weight_scale"))
        w2_u8_list.append(get_t(f"{ep}.w2.weight"))
        s2_u8_list.append(get_t(f"{ep}.w2.weight_scale"))

    w1_u8 = torch.stack(w1_u8_list, dim=0)
    s1_u8 = torch.stack(s1_u8_list, dim=0)
    w2_u8 = torch.stack(w2_u8_list, dim=0)
    s2_u8 = torch.stack(s2_u8_list, dim=0)
    del w1_u8_list, s1_u8_list, w2_u8_list, s2_u8_list
    handles.clear()

    if low_vram_experts:
        mod = NemoChonkMTPv7Module(
            params=params,
            tensors=tensors,
            use_3tap=use_3tap,
            experts_packed={"w1_u8": w1_u8, "s1_u8": s1_u8, "w2_u8": w2_u8, "s2_u8": s2_u8},
            train_indexer_aux=train_indexer_aux,
            use_grad_checkpoint=use_grad_checkpoint,
        ).to(device)
    else:
        lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=device)
        exp_w1 = torch.empty((num_experts, e_hid, e_lat), dtype=torch.bfloat16, device=device)
        exp_w2 = torch.empty((num_experts, e_lat, e_hid), dtype=torch.bfloat16, device=device)
        for e0 in range(0, num_experts, 64):
            e1 = min(num_experts, e0 + 64)
            exp_w1[e0:e1] = dequantize_mxfp4_e8m0_to_bf16(w1_u8[e0:e1].to(device), s1_u8[e0:e1].to(device), lut)
            exp_w2[e0:e1] = dequantize_mxfp4_e8m0_to_bf16(w2_u8[e0:e1].to(device), s2_u8[e0:e1].to(device), lut)
        del w1_u8, s1_u8, w2_u8, s2_u8
        mod = NemoChonkMTPv7Module(
            params=params,
            tensors=tensors,
            use_3tap=use_3tap,
            experts_w1_bf16=exp_w1,
            experts_w2_bf16=exp_w2,
            train_indexer_aux=train_indexer_aux,
            use_grad_checkpoint=use_grad_checkpoint,
        ).to(device)

    n_train = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    vram_gb = (torch.cuda.memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
    print(
        f"Loaded v7 MTP-only model in {time.time() - t0:.1f}s | 3-tap={use_3tap} | "
        f"trainable={n_train / 1e6:.2f}M params | experts={'packed-MXFP4' if low_vram_experts else 'pre-dequant-BF16'} | "
        f"VRAM={vram_gb:.2f} GB",
        flush=True,
    )
    return mod


# ---------------------------------------------------------------------------
# Zero-Copy Memory-Mapped 3-Tap (`CHE30002`) / 1-Tap (`CHE30001`) Dataset
# ---------------------------------------------------------------------------

class Eagle3V7TeacherDataset:
    """Memory-mapped reader for `CHE30002` (3-tap) and `CHE30001` (1-tap fallback)."""

    def __init__(
        self,
        teacher_bin: Path,
        indices: list[int],
        eval_groups: list[str] | None = None,
        fine_groups: list[str] | None = None,
    ) -> None:
        self.path = teacher_bin
        self.info = read_teacher_v7_header(teacher_bin)
        self.header_size = int(self.info["header_size"])
        self.seq_len = int(self.info["seq_len"])
        self.hidden_dim = int(self.info["hidden_dim"])
        self.n_taps = int(self.info["n_taps"])
        self.topk = int(self.info["topk"])
        self.stride = int(self.info["record_stride"])
        self.indices = list(indices)

        self.eval_groups = (
            [eval_groups[i] for i in self.indices] if eval_groups is not None else ["English"] * len(self.indices)
        )
        self.fine_groups = (
            [fine_groups[i] for i in self.indices] if fine_groups is not None else ["prose"] * len(self.indices)
        )

        self._mm = np.memmap(teacher_bin, mode="r", dtype=np.uint8)
        self._tok_bytes = self.seq_len * 4
        self._taps_bytes = self.seq_len * self.n_taps * self.hidden_dim * 2
        self._ids_bytes = self.seq_len * self.topk * 4
        self._val_bytes = self.seq_len * self.topk * 4

    def __len__(self) -> int:
        return len(self.indices)

    def get_batch(
        self,
        batch_pos: list[int],
        device: torch.device,
        lm_head_for_topk0: torch.Tensor | None = None,
        fallback_topk: int = 16,
    ) -> dict[str, torch.Tensor]:
        bsz = len(batch_pos)
        L, T_n, D, K = self.seq_len, self.n_taps, self.hidden_dim, self.topk

        toks_np = np.empty((bsz, L), dtype=np.int32)
        taps_u16_np = np.empty((bsz, L, T_n, D), dtype=np.uint16)
        top_ids_np = np.empty((bsz, L, K), dtype=np.int32) if K > 0 else None
        top_vals_np = np.empty((bsz, L, K), dtype=np.float32) if K > 0 else None

        mm = self._mm
        hdr_sz = self.header_size
        stride = self.stride
        for bi, pos in enumerate(batch_pos):
            seq_idx = self.indices[pos]
            base = hdr_sz + seq_idx * stride
            o1 = base + self._tok_bytes
            o2 = o1 + self._taps_bytes
            toks_np[bi] = np.frombuffer(mm[base:o1], dtype="<i4")
            taps_u16_np[bi] = np.frombuffer(mm[o1:o2], dtype="<u2").reshape(L, T_n, D)
            if K > 0 and top_ids_np is not None and top_vals_np is not None:
                o3 = o2 + self._ids_bytes
                o4 = o3 + self._val_bytes
                top_ids_np[bi] = np.frombuffer(mm[o2:o3], dtype="<i4").reshape(L, K)
                top_vals_np[bi] = np.frombuffer(mm[o3:o4], dtype="<f4").reshape(L, K)

        tokens = torch.from_numpy(toks_np).to(device=device, dtype=torch.int64, non_blocking=True)
        taps = torch.from_numpy(taps_u16_np).view(torch.bfloat16).to(device=device, non_blocking=True)
        h_final = taps[:, :, -1, :]  # Block 39 (index 2 for 3-tap, index 0 for 1-tap)

        if K > 0 and top_ids_np is not None and top_vals_np is not None:
            top_ids = torch.from_numpy(top_ids_np).to(device=device, dtype=torch.int64, non_blocking=True)
            top_logits = torch.from_numpy(top_vals_np).to(device=device, dtype=torch.float32, non_blocking=True)
        else:
            assert lm_head_for_topk0 is not None, "topk=0 teacher dump requires lm_head on device"
            with torch.no_grad():
                flat_h = h_final.reshape(bsz * L, D)
                ids_list, vals_list = [], []
                for off in range(0, bsz * L, 1024):
                    lg = fp32_lm_head_mm(flat_h[off : off + 1024], lm_head_for_topk0)
                    tv, ti = torch.topk(lg, k=fallback_topk, dim=-1, largest=True, sorted=True)
                    ids_list.append(ti)
                    vals_list.append(tv)
                top_ids = torch.cat(ids_list, dim=0).view(bsz, L, fallback_topk)
                top_logits = torch.cat(vals_list, dim=0).view(bsz, L, fallback_topk)

        return {
            "tokens": tokens,
            "taps": taps,
            "h_final": h_final,
            "top_ids": top_ids,
            "top_logits": top_logits,
        }


# ---------------------------------------------------------------------------
# HASS + Sharp 3-Tap EAGLE-3 Unrolled K=5 Training Loss
# ---------------------------------------------------------------------------

def _extract_top1_ids(top_ids: torch.Tensor, top_logits: torch.Tensor) -> torch.Tensor:
    """Safely extract exact argmax token ID even if top-K entries are unsorted."""
    best_idx = top_logits.argmax(dim=-1, keepdim=True)
    return top_ids.gather(-1, best_idx).squeeze(-1)


def compute_eagle3_v7_hass_loss(
    model: NemoChonkMTPv7Module,
    batch: dict[str, torch.Tensor],
    step_weights: list[float],
    temp: float = 1.0,
    kl_weight: float = 0.70,
    ce_weight: float = 0.30,
    cos_weight: float = 0.05,
    ss_prob: float = 0.0,
    detach_h: bool = False,
    lm_chunk_size: int = 512,
    indexer_aux_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run exact v7 3-Tap + HASS K-step recursive TTT forward and compute loss.

    - Step k == 0: applies `model.fuse_3tap(taps[:, :T_0])` (when 3-tap enabled)
      so `mtp_fc_3tap` fuses Block 2, Block 20, and Block 39 at trunk sync ONLY!
    - Steps k == 1..K-1: feeds drafter's own recursive `h_out` unchanged (`detach_h=False`
      for full HASS BPTT) + scheduled sampling (`ss_prob`) feeding own `argmax`!
    - Loss per step k:
        `0.70 * KL(T=1.0, Top-16) + 0.30 * CE(Top-1) + 0.05 * (1 - cos(h_draft^(k), h_2^(t+1+k)))`
    """
    tokens = batch["tokens"]           # [B, L]
    taps = batch["taps"]               # [B, L, n_taps, D] BF16
    h_final = batch["h_final"]         # [B, L, D] BF16 (h_2 = Block 39)
    top_ids = batch["top_ids"]         # [B, L, K] int64
    top_logits = batch["top_logits"]   # [B, L, K] FP32

    bsz, seq_len = tokens.shape
    num_steps = len(step_weights)
    w_sum = sum(step_weights)
    norm_weights = [w / w_sum for w in step_weights]

    total_loss = torch.zeros((), dtype=torch.float32, device=tokens.device)
    metrics: dict[str, float] = {}

    k0: torch.Tensor | None = None
    v0: torch.Tensor | None = None
    k_chain: list[torch.Tensor] = []
    v_chain: list[torch.Tensor] = []
    h_prev: torch.Tensor | None = None
    prev_argmax: torch.Tensor | None = None

    for k in range(num_steps):
        t_k = seq_len - 1 - k
        if t_k <= 0:
            break
        gt_tok_in = tokens[:, 1 + k : 1 + k + t_k]

        if k == 0:
            tok_in = gt_tok_in
            if model.use_3tap and taps.shape[2] == 3:
                h_in = model.fuse_3tap(taps[:, :t_k, :, :])
            else:
                h_in = h_final[:, :t_k, :]
        else:
            assert h_prev is not None
            h_in = h_prev[:, :t_k, :]
            if detach_h:
                h_in = h_in.detach()
            if ss_prob > 0.0 and prev_argmax is not None:
                ss_mask = torch.rand((bsz, t_k), device=tokens.device) < ss_prob
                tok_in = torch.where(ss_mask, prev_argmax[:, :t_k], gt_tok_in)
            else:
                tok_in = gt_tok_in

        h_out, k_cur, v_cur, idx_aux = model.forward_one_step(
            tok_in, h_in, k0, v0, k_chain, v_chain
        )
        if k == 0:
            k0, v0 = k_cur, v_cur
        else:
            k_chain.append(k_cur)
            v_chain.append(v_cur)
        h_prev = h_out

        # Targets at index t + 1 + k
        tgt_ids = top_ids[:, 1 + k : 1 + k + t_k, :]
        tgt_logits = top_logits[:, 1 + k : 1 + k + t_k, :]
        tgt_probs = F.softmax(tgt_logits / float(temp), dim=-1)
        tgt_y1 = _extract_top1_ids(tgt_ids, tgt_logits)
        tgt_h2 = h_final[:, 1 + k : 1 + k + t_k, :]

        lm_loss_k, kl_k, ce_k, argmax_flat = chunked_lm_head_sharp_kl_ce(
            h_out.reshape(bsz * t_k, model.dim),
            model.lm_head,
            tgt_ids.reshape(bsz * t_k, -1),
            tgt_probs.reshape(bsz * t_k, -1),
            tgt_y1.reshape(bsz * t_k),
            temp,
            kl_weight,
            ce_weight,
            lm_chunk_size,
        )
        prev_argmax = argmax_flat.view(bsz, t_k)

        step_loss = lm_loss_k
        cos_k_val = 0.0
        if cos_weight > 0.0:
            cos_loss = (1.0 - F.cosine_similarity(h_out.float(), tgt_h2.float(), dim=-1)).mean()
            step_loss = step_loss + cos_weight * cos_loss
            cos_k_val = float(cos_loss.detach().item())

        if idx_aux is not None and indexer_aux_weight > 0.0:
            step_loss = step_loss + indexer_aux_weight * idx_aux

        total_loss = total_loss + norm_weights[k] * step_loss
        with torch.no_grad():
            acc_k = (prev_argmax == tgt_y1).float().mean().item()
        metrics[f"kl_a{k}"] = float(kl_k.item())
        metrics[f"ce_a{k}"] = float(ce_k.item())
        metrics[f"cos_a{k}"] = cos_k_val
        metrics[f"acc_a{k}"] = acc_k

    metrics["loss"] = float(total_loss.detach().item())
    return total_loss, metrics


# ---------------------------------------------------------------------------
# Held-Out Domain Evaluation (`alpha_0..alpha_4` + `E[L]@K3, K4, K5`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_mtp_v7(
    model: NemoChonkMTPv7Module,
    val_ds: Eagle3V7TeacherDataset,
    device: torch.device,
    eval_k: int = 5,
    batch_size: int = 4,
    lm_chunk_size: int = 512,
    min_anchor_pos: int = 32,
) -> dict[str, Any]:
    """Evaluates held-out `alpha_0..alpha_{K-1}` and empirical `E[L]` at K=3, 4, 5
    broken down by BOTH:
      - Headline 4 groups: `English`, `Code`, `JSON/Math`, `French/Multilingual`, `OVERALL`
      - Fine 6 domains:    `code`, `math`, `json`, `prose`, `french`, `multilingual`
    """
    was_training = model.training
    model.eval()

    def _new_bucket() -> dict[str, Any]:
        return {
            "count": np.zeros(eval_k, dtype=np.int64),
            "top1": np.zeros(eval_k, dtype=np.int64),
            "joint": np.zeros(eval_k, dtype=np.int64),
            "kl_sum": np.zeros(eval_k, dtype=np.float64),
            "ce_sum": np.zeros(eval_k, dtype=np.float64),
            "cos_sum": np.zeros(eval_k, dtype=np.float64),
        }

    group_stats: dict[str, dict[str, Any]] = {g: _new_bucket() for g in list(EVAL_GROUP_ORDER) + ["OVERALL"]}
    fine_stats: dict[str, dict[str, Any]] = {g: _new_bucket() for g in FINE_GROUP_ORDER}

    n_val = len(val_ds)
    for start in range(0, n_val, batch_size):
        b_pos = list(range(start, min(n_val, start + batch_size)))
        b_eg = [val_ds.eval_groups[p] for p in b_pos]
        b_fg = [val_ds.fine_groups[p] for p in b_pos]
        batch = val_ds.get_batch(b_pos, device, lm_head_for_topk0=model.lm_head)

        tokens = batch["tokens"]
        taps = batch["taps"]
        h_final = batch["h_final"]
        top_ids = batch["top_ids"]
        top_logits = batch["top_logits"]
        bsz, seq_len = tokens.shape

        max_anchor = seq_len - 1 - eval_k
        a0 = min(min_anchor_pos, max(0, max_anchor - 1))
        if max_anchor <= a0:
            a0 = 0
            max_anchor = max(1, seq_len - 1 - eval_k)
        n_a = max_anchor - a0

        k0: torch.Tensor | None = None
        v0: torch.Tensor | None = None
        k_chain: list[torch.Tensor] = []
        v_chain: list[torch.Tensor] = []
        h_prev: torch.Tensor | None = None
        joint_ok = torch.ones((bsz, n_a), dtype=torch.bool, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for k in range(eval_k):
                t_k = seq_len - 1 - k
                tok_in = tokens[:, 1 + k : 1 + k + t_k]
                if k == 0:
                    h_in = model.fuse_3tap(taps[:, :t_k, :, :]) if (model.use_3tap and taps.shape[2] == 3) else h_final[:, :t_k, :]
                else:
                    assert h_prev is not None
                    h_in = h_prev[:, :t_k, :]

                h_out, k_cur, v_cur, _ = model.forward_one_step(tok_in, h_in, k0, v0, k_chain, v_chain)
                if k == 0:
                    k0, v0 = k_cur, v_cur
                else:
                    k_chain.append(k_cur)
                    v_chain.append(v_cur)
                h_prev = h_out

                h_sl = h_out[:, a0:max_anchor, :]
                tgt_ids_sl = top_ids[:, a0 + 1 + k : max_anchor + 1 + k, :]
                tgt_lg_sl = top_logits[:, a0 + 1 + k : max_anchor + 1 + k, :]
                tgt_h2_sl = h_final[:, a0 + 1 + k : max_anchor + 1 + k, :]
                tgt_probs_sl = F.softmax(tgt_lg_sl, dim=-1)
                tgt_y1_sl = _extract_top1_ids(tgt_ids_sl, tgt_lg_sl)

                _, kl_k, ce_k, argmax_flat = chunked_lm_head_sharp_kl_ce(
                    h_sl.reshape(bsz * n_a, model.dim),
                    model.lm_head,
                    tgt_ids_sl.reshape(bsz * n_a, -1),
                    tgt_probs_sl.reshape(bsz * n_a, -1),
                    tgt_y1_sl.reshape(bsz * n_a),
                    1.0,
                    0.70,
                    0.30,
                    lm_chunk_size,
                )
                pred = argmax_flat.view(bsz, n_a)
                hit = pred == tgt_y1_sl
                joint_ok = joint_ok & hit
                cos_sim = F.cosine_similarity(h_sl.float(), tgt_h2_sl.float(), dim=-1)

                for bi in range(bsz):
                    t1_n = int(hit[bi].sum().item())
                    jn_n = int(joint_ok[bi].sum().item())
                    cs_s = float(cos_sim[bi].sum().item())
                    kl_s = float(kl_k.item()) * n_a
                    ce_s = float(ce_k.item()) * n_a

                    eg = b_eg[bi]
                    for bname in (eg, "OVERALL") if eg in group_stats else ("OVERALL",):
                        st = group_stats[bname]
                        st["count"][k] += n_a
                        st["top1"][k] += t1_n
                        st["joint"][k] += jn_n
                        st["cos_sum"][k] += cs_s
                        st["kl_sum"][k] += kl_s
                        st["ce_sum"][k] += ce_s

                    fg = b_fg[bi]
                    if fg in fine_stats:
                        stf = fine_stats[fg]
                        stf["count"][k] += n_a
                        stf["top1"][k] += t1_n
                        stf["joint"][k] += jn_n
                        stf["cos_sum"][k] += cs_s
                        stf["kl_sum"][k] += kl_s
                        stf["ce_sum"][k] += ce_s

    def _summarize(raw_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, st in raw_map.items():
            if st["count"][0] == 0:
                continue
            alpha = (st["top1"] / np.maximum(1, st["count"])).tolist()
            joint = (st["joint"] / np.maximum(1, st["count"])).tolist()
            kl = (st["kl_sum"] / np.maximum(1, st["count"])).tolist()
            ce = (st["ce_sum"] / np.maximum(1, st["count"])).tolist()
            cos = (st["cos_sum"] / np.maximum(1, st["count"])).tolist()

            el_emp: dict[str, float] = {}
            el_prod: dict[str, float] = {}
            for kk in (1, 3, 4, 5, 6, 8):
                if kk <= eval_k:
                    el_emp[f"K{kk}"] = round(1.0 + float(sum(joint[:kk])), 4)
                    prod = 1.0
                    s_p = 0.0
                    for j in range(kk):
                        prod *= alpha[j]
                        s_p += prod
                    el_prod[f"K{kk}"] = round(1.0 + s_p, 4)

            out[name] = {
                "n_anchors": int(st["count"][0]),
                "alpha": [round(x, 4) for x in alpha],
                "joint": [round(x, 4) for x in joint],
                "kl": [round(x, 4) for x in kl],
                "ce": [round(x, 4) for x in ce],
                "cos": [round(x, 4) for x in cos],
                "E_L_emp": el_emp,
                "E_L_prod": el_prod,
            }
        return out

    if was_training:
        model.train()
    return {
        "groups": _summarize(group_stats),
        "fine": _summarize(fine_stats),
    }


def print_eval_v7_table(label: str, ev: dict[str, Any], show_fine: bool = True) -> None:
    groups = ev["groups"]
    print(f"\n=== {label} ===", flush=True)
    hdr = (
        f"{'Domain':20s} | {'a0':>6s} {'a1':>6s} {'a2':>6s} {'a3':>6s} {'a4':>6s} | "
        f"{'E[L]@K3':>7s} {'E[L]@K4':>7s} {'E[L]@K5':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))
    order = [g for g in EVAL_GROUP_ORDER if g in groups] + (["OVERALL"] if "OVERALL" in groups else [])
    for g in order:
        s = groups[g]
        al = s["alpha"]
        cols = " ".join(f"{al[i] * 100:5.1f}%" if i < len(al) else "    - " for i in range(5))
        el = s["E_L_emp"]
        print(
            f"{g:20s} | {cols} | {el.get('K3', 0.0):7.3f} {el.get('K4', 0.0):7.3f} {el.get('K5', 0.0):7.3f}"
        )

    fine = ev.get("fine", {})
    if show_fine and len(fine) >= 2:
        print(f"  [Fine Breakdown]")
        for fg in FINE_GROUP_ORDER:
            if fg not in fine:
                continue
            s = fine[fg]
            al = s["alpha"]
            cols = " ".join(f"{al[i] * 100:5.1f}%" if i < len(al) else "    - " for i in range(5))
            el = s["E_L_emp"]
            print(
                f"  {fg:18s} | {cols} | {el.get('K3', 0.0):7.3f} {el.get('K4', 0.0):7.3f} {el.get('K5', 0.0):7.3f}"
            )
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Metadata / Manifest Resolution (Manifest JSONL or Meta JSON)
# ---------------------------------------------------------------------------

def _normalize_eval_group(name: str) -> str:
    return _DOMAIN_TO_EVAL_GROUP.get(name.strip().lower(), "English")


def _normalize_fine_group(name: str) -> str:
    return _DOMAIN_TO_FINE_GROUP.get(name.strip().lower(), "prose")


def load_split_and_domains(
    teacher_bin: Path,
    num_seqs: int,
    manifest_jsonl: Path | None,
    meta_json: Path | None,
    fallback_val_seqs: int,
) -> tuple[list[int], list[int], list[str], list[str]]:
    """Resolve train/val indices + per-sequence eval_groups & fine_groups."""
    # Auto-discover manifest JSONL if not explicitly specified
    if manifest_jsonl is None:
        for cand in (
            teacher_bin.with_suffix(".manifest.jsonl"),
            teacher_bin.parent / "tokens_v7.manifest.jsonl",
            teacher_bin.parent / "manifest.jsonl",
        ):
            if cand.is_file():
                manifest_jsonl = cand
                break

    if manifest_jsonl is not None and manifest_jsonl.is_file():
        rows: list[dict[str, Any]] = []
        with open(manifest_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if len(rows) >= num_seqs:
            rows = rows[:num_seqs]
            train_idx = [i for i, r in enumerate(rows) if str(r.get("split", "train")) != "val"]
            val_idx = [i for i, r in enumerate(rows) if str(r.get("split", "train")) == "val"]
            if not val_idx:
                n_val = min(fallback_val_seqs, max(1, num_seqs // 20))
                train_idx = list(range(0, num_seqs - n_val))
                val_idx = list(range(num_seqs - n_val, num_seqs))
            eval_groups = [
                str(r.get("eval_group")) if r.get("eval_group") in EVAL_GROUP_ORDER
                else _normalize_eval_group(str(r.get("domain", "prose")))
                for r in rows
            ]
            fine_groups = [
                str(r.get("fine_group")) if r.get("fine_group") in FINE_GROUP_ORDER
                else _normalize_fine_group(str(r.get("domain", "prose")))
                for r in rows
            ]
            print(
                f"Loaded domain manifest from {manifest_jsonl}: train={len(train_idx)} seqs, val={len(val_idx)} seqs",
                flush=True,
            )
            return train_idx, val_idx, eval_groups, fine_groups

    # Fallback: tokens_v7.meta.json or tokens.meta.json
    if meta_json is None:
        for cand in (
            teacher_bin.with_suffix(".meta.json"),
            teacher_bin.parent / "tokens_v7.meta.json",
            teacher_bin.parent / "tokens.meta.json",
        ):
            if cand.is_file():
                meta_json = cand
                break

    if meta_json is not None and meta_json.is_file():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        train_idx = [int(i) for i in meta["train_indices"] if int(i) < num_seqs]
        val_idx = [int(i) for i in meta["val_indices"] if int(i) < num_seqs]
        raw_eg = meta.get("eval_groups")
        raw_fg = meta.get("fine_groups")
        raw_dom = meta.get("domains") or ["prose"] * num_seqs
        eval_groups = (
            [str(x) for x in raw_eg[:num_seqs]]
            if isinstance(raw_eg, list) and len(raw_eg) >= num_seqs
            else [_normalize_eval_group(str(d)) for d in raw_dom[:num_seqs]]
        )
        fine_groups = (
            [str(x) for x in raw_fg[:num_seqs]]
            if isinstance(raw_fg, list) and len(raw_fg) >= num_seqs
            else [_normalize_fine_group(str(d)) for d in raw_dom[:num_seqs]]
        )
        print(f"Loaded split metadata from {meta_json}: train={len(train_idx)} seqs, val={len(val_idx)} seqs", flush=True)
        return train_idx, val_idx, eval_groups, fine_groups

    # Final fallback: tail split
    n_val = min(fallback_val_seqs, max(1, num_seqs // 10))
    train_idx = list(range(0, num_seqs - n_val))
    val_idx = list(range(num_seqs - n_val, num_seqs))
    print(f"Auto train/val split: train={len(train_idx)} seqs, val={len(val_idx)} seqs", flush=True)
    return train_idx, val_idx, ["English"] * num_seqs, ["prose"] * num_seqs


# ---------------------------------------------------------------------------
# Clean Export (`eagle3_v7_3tap.safetensors`)
# ---------------------------------------------------------------------------

def save_eagle3_v7_safetensors(
    model: NemoChonkMTPv7Module,
    out_path: Path,
    metadata: dict[str, str],
) -> None:
    from safetensors.torch import save_file

    state = model.export_v7_safetensors_dict()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".safetensors.tmp")
    save_file(state, str(tmp), metadata={k: str(v) for k, v in metadata.items()})
    tmp.replace(out_path)
    sz_mb = out_path.stat().st_size / 1e6
    has_3tap = "mtp_fc_3tap.weight" in state
    print(
        f"  [EXPORTED] {out_path} ({len(state)} tensors, {sz_mb:.2f} MB, 3-tap={has_3tap})",
        flush=True,
    )


def _select_score(ev: dict[str, Any], metric: str) -> float:
    el = ev["groups"]["OVERALL"]["E_L_emp"]
    if metric == "k3":
        return float(el.get("K3", 0.0))
    if metric == "k4":
        return float(el.get("K4", 0.0))
    if metric == "k5":
        return float(el.get("K5", 0.0))
    # Default: balanced K3/K4 average ("k3k4")
    return 0.5 * (float(el.get("K3", 0.0)) + float(el.get("K4", 0.0)))


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect teacher binary (`CHE30002` 3-tap or `CHE30001` 1-tap fallback)
    t_info = read_teacher_v7_header(args.teacher_bin)
    num_seqs = int(t_info["num_seqs"])
    n_taps = int(t_info["n_taps"])
    use_3tap = (n_taps == 3) and (not args.disable_3tap)
    if n_taps != 3 and not args.disable_3tap:
        print(
            f"[INFO] Teacher file is {t_info['magic']} (n_taps={n_taps}); automatically running in 1-tap fallback mode.",
            flush=True,
        )
    print(
        f"Teacher binary: {args.teacher_bin} | magic={t_info['magic']} | header={t_info['header_size']}B | "
        f"seqs={num_seqs} x L={t_info['seq_len']} | dim={t_info['hidden_dim']} | "
        f"n_taps={n_taps} | topk={t_info['topk']} | size={t_info['actual_bytes'] / 1e9:.2f} GB",
        flush=True,
    )

    train_idx, val_idx, eval_groups, fine_groups = load_split_and_domains(
        teacher_bin=args.teacher_bin,
        num_seqs=num_seqs,
        manifest_jsonl=args.manifest_jsonl,
        meta_json=args.meta_json,
        fallback_val_seqs=args.val_seqs,
    )
    train_ds = Eagle3V7TeacherDataset(args.teacher_bin, train_idx, eval_groups, fine_groups)
    val_ds = Eagle3V7TeacherDataset(args.teacher_bin, val_idx, eval_groups, fine_groups)

    # 2. Load MTP-only v7 model (zero-init mtp_fc_3tap + frozen 512 MXFP4 experts + frozen emb/lm_head)
    model = load_mtp_v7_from_checkpoint(
        model_dir=args.model_dir,
        device=device,
        use_3tap=use_3tap,
        init_patch=args.init_patch,
        low_vram_experts=args.low_vram_experts,
        train_indexer_aux=(args.indexer_aux_weight > 0.0),
        use_grad_checkpoint=not args.no_grad_checkpoint,
    )

    step_weights = [float(x) for x in args.step_weights.split(",") if x.strip()]
    print(
        f"v7 HASS Config: 3-tap={use_3tap} | K={len(step_weights)} weights={step_weights} | "
        f"epochs={args.epochs} | bs={args.batch_size} x accum={args.grad_accum} "
        f"(eff={args.batch_size * args.grad_accum} seqs = {args.batch_size * args.grad_accum * t_info['seq_len']:,} tok/step) | "
        f"lr={args.lr} (fc3tap x{args.fc3tap_lr_mult}) | T={args.temp} | "
        f"KL={args.kl_weight} CE={args.ce_weight} cos={args.cos_weight} | "
        f"HASS ss=0->{args.ss_prob} (start={args.ss_start_frac:.2f}) detach_h={args.detach_h}",
        flush=True,
    )

    # 3. BEFORE baseline evaluation (Step 0 = exact stock pretrained E[L] because fc_3tap == 0!)
    t_eval = time.time()
    baseline_eval = evaluate_mtp_v7(
        model, val_ds, device, eval_k=args.eval_k, batch_size=max(1, args.eval_batch_size), lm_chunk_size=args.lm_chunk_size
    )
    print_eval_v7_table(f"BEFORE (Step 0 — Stock Pretrained MTP, {time.time() - t_eval:.1f}s)", baseline_eval)
    best_score = _select_score(baseline_eval, args.select_metric)

    # 4. Optimizer with separate 2.0x LR group for mtp_fc_3tap.weight & 0 WD on 1D norms
    fc3tap_params: list[nn.Parameter] = []
    decay_params: list[nn.Parameter] = []
    nodecay_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "mtp_fc_3tap":
            fc3tap_params.append(p)
        elif p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    param_groups: list[dict[str, Any]] = []
    if fc3tap_params:
        param_groups.append({
            "params": fc3tap_params,
            "lr": args.lr * args.fc3tap_lr_mult,
            "lr_mult": args.fc3tap_lr_mult,
            "weight_decay": args.weight_decay,
        })
    param_groups.append({
        "params": decay_params,
        "lr": args.lr,
        "lr_mult": 1.0,
        "weight_decay": args.weight_decay,
    })
    param_groups.append({
        "params": nodecay_params,
        "lr": args.lr,
        "lr_mult": 1.0,
        "weight_decay": 0.0,
    })

    opt_kwargs: dict[str, Any] = {"betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(param_groups, **opt_kwargs)
    except TypeError:
        opt_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(param_groups, **opt_kwargs)

    steps_per_epoch = math.ceil(math.ceil(len(train_ds) / args.batch_size) / args.grad_accum)
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))

    def get_base_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def get_hass_ss_prob(step: int) -> float:
        """HASS scheduled sampling: 0.0 in first half, linear ramp 0.0 -> ss_prob in second half."""
        if args.ss_prob <= 0.0:
            return 0.0
        start_step = int(total_opt_steps * args.ss_start_frac)
        if step < start_step:
            return 0.0
        span = max(1, total_opt_steps - start_step)
        prog = min(1.0, float(step - start_step) / float(span))
        return args.ss_prob * prog

    # 5. Training Loop
    best_export_path = out_dir / args.export_name
    history: list[dict[str, Any]] = []
    opt_step = 0
    t_train_start = time.time()
    rng = np.random.default_rng(args.seed)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_ds)).tolist()
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        ep_t0 = time.time()
        running_metrics: dict[str, float] = {}
        running_n = 0

        for mb_idx in range(0, len(order), args.batch_size):
            b_pos = order[mb_idx : mb_idx + args.batch_size]
            batch = train_ds.get_batch(b_pos, device, lm_head_for_topk0=model.lm_head)
            cur_ss = get_hass_ss_prob(opt_step)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, m = compute_eagle3_v7_hass_loss(
                    model=model,
                    batch=batch,
                    step_weights=step_weights,
                    temp=args.temp,
                    kl_weight=args.kl_weight,
                    ce_weight=args.ce_weight,
                    cos_weight=args.cos_weight,
                    ss_prob=cur_ss,
                    detach_h=args.detach_h,
                    lm_chunk_size=args.lm_chunk_size,
                    indexer_aux_weight=args.indexer_aux_weight,
                )

            micro_batches_left = math.ceil((len(order) - mb_idx) / args.batch_size)
            eff_accum = min(args.grad_accum, accum_count + micro_batches_left)
            (loss / float(eff_accum)).backward()
            accum_count += 1

            for km, vm in m.items():
                running_metrics[km] = running_metrics.get(km, 0.0) + vm
            running_n += 1

            is_last_mb = (mb_idx + args.batch_size) >= len(order)
            if accum_count >= args.grad_accum or is_last_mb:
                lr_base = get_base_lr(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_base * float(pg.get("lr_mult", 1.0))
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                opt_step += 1

                if opt_step % args.log_every == 0 or opt_step == 1 or is_last_mb:
                    avg_m = {km: vm / max(1, running_n) for km, vm in running_metrics.items()}
                    accs = " ".join(f"a{i}={avg_m.get(f'acc_a{i}', 0) * 100:4.1f}%" for i in range(len(step_weights)))
                    fc_norm = (
                        float(model.mtp_fc_3tap.detach().norm().item())
                        if (model.use_3tap and model.mtp_fc_3tap is not None)
                        else 0.0
                    )
                    print(
                        f"  [Ep {epoch}/{args.epochs} | step {opt_step:4d}/{total_opt_steps}] "
                        f"loss={avg_m['loss']:.4f} | {accs} | gnorm={grad_norm:.2f} | "
                        f"fc3_norm={fc_norm:.2f} | lr={lr_base:.2e} | ss={cur_ss:.3f} | {time.time() - ep_t0:.0f}s",
                        flush=True,
                    )
                    running_metrics.clear()
                    running_n = 0

        # End-of-epoch held-out domain evaluation
        t_ev = time.time()
        ev = evaluate_mtp_v7(
            model, val_ds, device, eval_k=args.eval_k, batch_size=max(1, args.eval_batch_size), lm_chunk_size=args.lm_chunk_size
        )
        print_eval_v7_table(f"AFTER EPOCH {epoch}/{args.epochs} ({time.time() - t_ev:.1f}s)", ev)
        cur_score = _select_score(ev, args.select_metric)
        ov_el = ev["groups"]["OVERALL"]["E_L_emp"]
        history.append({"epoch": epoch, "opt_step": opt_step, "select_score": round(cur_score, 4), "eval": ev})

        if cur_score > best_score or not best_export_path.is_file():
            best_score = max(best_score, cur_score)
            save_eagle3_v7_safetensors(
                model,
                best_export_path,
                metadata={
                    "method": "eagle3_v7_3tap_hass_onpolicy",
                    "version": "v7",
                    "base_model": str(args.model_dir.name),
                    "use_3tap": str(use_3tap),
                    "n_taps": str(n_taps),
                    "epoch": str(epoch),
                    "opt_step": str(opt_step),
                    "step_weights": json.dumps(step_weights),
                    "kl_weight": str(args.kl_weight),
                    "ce_weight": str(args.ce_weight),
                    "cos_weight": str(args.cos_weight),
                    "ss_prob": str(args.ss_prob),
                    "val_E_L_K3": f"{ov_el.get('K3', 0.0):.4f}",
                    "val_E_L_K4": f"{ov_el.get('K4', 0.0):.4f}",
                    "val_E_L_K5": f"{ov_el.get('K5', 0.0):.4f}",
                    "val_alpha": json.dumps(ev["groups"]["OVERALL"]["alpha"]),
                },
            )

    # Also save final-epoch weights alongside best
    final_export_path = out_dir / (best_export_path.stem + "_final.safetensors")
    last_ev = history[-1]["eval"]
    last_ov = last_ev["groups"]["OVERALL"]["E_L_emp"]
    save_eagle3_v7_safetensors(
        model,
        final_export_path,
        metadata={
            "method": "eagle3_v7_3tap_hass_onpolicy",
            "version": "v7",
            "epoch": str(args.epochs),
            "val_E_L_K3": f"{last_ov.get('K3', 0.0):.4f}",
            "val_E_L_K4": f"{last_ov.get('K4', 0.0):.4f}",
            "val_E_L_K5": f"{last_ov.get('K5', 0.0):.4f}",
        },
    )

    # Save full report & print BEFORE vs AFTER summary
    report = {
        "version": "v7",
        "model_dir": str(args.model_dir),
        "teacher_bin": str(args.teacher_bin),
        "teacher_magic": t_info["magic"],
        "use_3tap": use_3tap,
        "elapsed_s": round(time.time() - t_train_start, 1),
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "fc3tap_lr_mult": args.fc3tap_lr_mult,
            "step_weights": step_weights,
            "temp": args.temp,
            "kl_weight": args.kl_weight,
            "ce_weight": args.ce_weight,
            "cos_weight": args.cos_weight,
            "ss_prob": args.ss_prob,
            "ss_start_frac": args.ss_start_frac,
            "detach_h": args.detach_h,
            "select_metric": args.select_metric,
        },
        "baseline_eval": baseline_eval,
        "final_eval": last_ev,
        "best_select_score": round(best_score, 4),
        "best_export": str(best_export_path),
        "final_export": str(final_export_path),
        "history": history,
    }
    report_path = out_dir / "training_report_v7.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n================ EAGLE-3 v7 TRAINING COMPLETE ({report['elapsed_s']:.1f}s) ================")
    for g in [x for x in EVAL_GROUP_ORDER if x in baseline_eval["groups"]] + ["OVERALL"]:
        b_el = baseline_eval["groups"][g]["E_L_emp"]
        f_el = last_ev["groups"][g]["E_L_emp"]
        print(
            f"  {g:20s} | K3: {b_el.get('K3', 0):.3f} -> {f_el.get('K3', 0):.3f} | "
            f"K4: {b_el.get('K4', 0):.3f} -> {f_el.get('K4', 0):.3f} | "
            f"K5: {b_el.get('K5', 0):.3f} -> {f_el.get('K5', 0):.3f}"
        )
    print(
        f"  Best Export: {best_export_path}\n"
        f"  Launch cmd:  spark-cu --eagle3-mtp {best_export_path}\n"
        f"  Report:      {report_path}\n"
        f"==============================================================================",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Comprehensive Self-Test
# ---------------------------------------------------------------------------

def cmd_self_test() -> None:
    import tempfile

    print("Running train_eagle3_v7.py self-test...")
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    # 1. Verify CHE30002 (64B padded + 32B compact) & CHE30001 binary I/O + memmap
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        n_s, L, D, K = 3, 16, 64, 16
        toks_w = np.arange(n_s * L, dtype=np.int32).reshape(n_s, L) % 128
        taps_w = np.random.default_rng(0).integers(0, 65535, size=(n_s, L, 3, D), dtype=np.uint16)
        ids_w = np.random.default_rng(1).integers(0, 128, size=(n_s, L, K), dtype=np.int32)
        lgs_w = np.random.default_rng(2).standard_normal((n_s, L, K)).astype(np.float32)

        for padded in (True, False):
            p = tmp / f"teacher_3tap_pad{int(padded)}.bin"
            with open(p, "wb") as f:
                f.write(pack_teacher_v2_header(n_s, L, D, 3, K, 128, padded_64=padded))
                for s in range(n_s):
                    f.write(np.ascontiguousarray(toks_w[s], dtype="<i4").tobytes())
                    f.write(np.ascontiguousarray(taps_w[s], dtype="<u2").tobytes())
                    f.write(np.ascontiguousarray(ids_w[s], dtype="<i4").tobytes())
                    f.write(np.ascontiguousarray(lgs_w[s], dtype="<f4").tobytes())
            ds = Eagle3V7TeacherDataset(p, [0, 1, 2], ["English", "Code", "French/Multilingual"], ["prose", "code", "french"])
            assert ds.header_size == (64 if padded else 32) and ds.n_taps == 3
            b = ds.get_batch([0, 2], device)
            assert b["taps"].shape == (2, L, 3, D) and b["h_final"].shape == (2, L, D)
            assert torch.equal(b["taps"][:, :, 2, :], b["h_final"])
            assert b["top_ids"].shape == (2, L, K)

        # Fallback CHE30001 check
        p1 = tmp / "teacher_1tap.bin"
        with open(p1, "wb") as f:
            f.write(struct.pack(TEACHER_HEADER_V1_FMT, TEACHER_MAGIC_V1, n_s, L, D, K, 128, 0, b"\x00" * 32))
            for s in range(n_s):
                f.write(np.ascontiguousarray(toks_w[s], dtype="<i4").tobytes())
                f.write(np.ascontiguousarray(taps_w[s, :, 2, :], dtype="<u2").tobytes())
                f.write(np.ascontiguousarray(ids_w[s], dtype="<i4").tobytes())
                f.write(np.ascontiguousarray(lgs_w[s], dtype="<f4").tobytes())
        ds1 = Eagle3V7TeacherDataset(p1, [0, 1])
        assert ds1.info["magic"] == "CHE30001" and ds1.n_taps == 1
        b1 = ds1.get_batch([0], device)
        assert b1["taps"].shape == (1, L, 1, D)
    print("  [PASS] CHE30002 (64B & 32B headers) + CHE30001 fallback memmap roundtrip")

    # 2. Verify _ChunkedLMHeadSharpKLCE exact fwd + bwd parity (T=1.0 AND T=1.5)
    N, D_t, V_t, K_t = 31, 64, 256, 16
    W_lm = torch.randn(V_t, D_t, dtype=torch.float32, device=device) * 0.1
    top_ids = torch.stack([torch.randperm(V_t, device=device)[:K_t] for _ in range(N)], dim=0)
    top_lg = torch.randn(N, K_t, device=device) * 2.0
    y1 = _extract_top1_ids(top_ids, top_lg)

    for temp_test in (1.0, 1.5):
        h_ref = torch.randn(N, D_t, dtype=torch.float32, device=device, requires_grad=True)
        h_chk = h_ref.detach().clone().requires_grad_(True)
        top_p = F.softmax(top_lg / temp_test, dim=-1)

        logits_ref = F.linear(h_ref, W_lm)
        log_q_t = F.log_softmax(logits_ref / temp_test, dim=-1)
        p_full = torch.zeros(N, V_t, device=device)
        p_full.scatter_(1, top_ids, top_p)
        kl_ref = (p_full * (p_full.clamp_min(1e-12).log() - log_q_t)).sum(dim=-1).mean() * (temp_test * temp_test)
        ce_ref = F.cross_entropy(logits_ref, y1)
        loss_ref = 0.70 * kl_ref + 0.30 * ce_ref
        loss_ref.backward()

        loss_chk, kl_chk, ce_chk, am_chk = chunked_lm_head_sharp_kl_ce(
            h_chk, W_lm, top_ids, top_p, y1, temp=temp_test, w_kl=0.70, w_ce=0.30, chunk_size=11
        )
        loss_chk.backward()

        assert torch.equal(am_chk, logits_ref.argmax(dim=-1))
        l_err = (loss_ref - loss_chk).abs().item()
        g_err = (h_ref.grad - h_chk.grad).abs().max().item()
        assert l_err < 1e-5 and g_err < 1e-5, f"Sharp KL+CE mismatch (T={temp_test}): l_err={l_err}, g_err={g_err}"
        h_ckpt = h_ref.detach().clone().requires_grad_(True)
        loss_ckpt = grad_checkpoint(
            lambda inp: chunked_lm_head_sharp_kl_ce(
                inp, W_lm, top_ids, top_p, y1, temp=temp_test, w_kl=0.70, w_ce=0.30, chunk_size=11
            )[0],
            h_ckpt,
            use_reentrant=False,
        )
        loss_ckpt.backward()
        assert (loss_chk - loss_ckpt).abs().item() < 1e-6 and (h_chk.grad - h_ckpt.grad).abs().max().item() < 1e-6
    print("  [PASS] ChunkedLMHeadSharpKLCE exact fwd+bwd parity + grad_checkpoint (T=1.0 & T=1.5, w_kl=0.70, w_ce=0.30)")

    # 3. Verify Zero-Init 3-Tap Projector Step-0 exact identity + K=5 HASS training + export!
    dim, n_heads, hd, vocab, n_exp, lat, e_hid = 64, 4, 32, 128, 8, 32, 64
    params = {
        "dim": dim, "n_heads": n_heads, "head_dim": hd, "norm_eps": 1e-5,
        "squared_relu_tanh_clamp_scale": 16.0, "vocab_size": vocab,
        "moe": {
            "num_experts": n_exp, "num_experts_per_tok": 2, "routed_scale": 3.16,
            "expert_latent_dim": lat, "expert_hidden_dim": e_hid, "router_bias_space": "score",
        },
        "mtp": {"dsa": {"n_heads": 4, "head_dim": 16, "norm_eps": 1e-6}},
    }
    tensors = {
        "tok_embeddings.weight": torch.randn(vocab, dim) * 0.1,
        "output.weight": torch.randn(vocab, dim) * 0.1,
        "mtp_norm_e.weight": torch.ones(dim),
        "mtp_norm_h.weight": torch.ones(dim),
        "mtp_linear.weight": torch.randn(dim, 2 * dim) * 0.05,
        "mtp_norm.weight": torch.ones(dim),
        "mtp_layers.0.attention_norm.weight": torch.ones(dim),
        "mtp_layers.0.attention.wq.weight": torch.randn(n_heads * hd, dim) * 0.05,
        "mtp_layers.0.attention.wk.weight": torch.randn(hd, dim) * 0.05,
        "mtp_layers.0.attention.wv.weight": torch.randn(hd, dim) * 0.05,
        "mtp_layers.0.attention.wo.weight": torch.randn(dim, n_heads * hd) * 0.05,
        "mtp_layers.0.ffn_norm.weight": torch.ones(dim),
        "mtp_layers.0.shortcut_moe_pre_norm.weight": torch.ones(dim),
        "mtp_layers.0.gate.weight": torch.randn(n_exp, dim) * 0.05,
        "mtp_layers.0.router_biases": torch.randn(n_exp) * 0.01,
        "mtp_layers.0.routed_expert_down_proj.weight": torch.randn(lat, dim) * 0.05,
        "mtp_layers.0.routed_expert_norm.weight": torch.ones(lat),
        "mtp_layers.0.routed_expert_up_proj.weight": torch.randn(dim, lat) * 0.05,
        "mtp_layers.0.shared_experts.w1.weight": torch.randn(e_hid, dim) * 0.05,
        "mtp_layers.0.shared_experts.w2.weight": torch.randn(dim, e_hid) * 0.05,
    }
    exp_w1 = torch.randn(n_exp, e_hid, lat, dtype=torch.bfloat16) * 0.05
    exp_w2 = torch.randn(n_exp, lat, e_hid, dtype=torch.bfloat16) * 0.05
    mod = NemoChonkMTPv7Module(params, tensors, use_3tap=True, experts_w1_bf16=exp_w1, experts_w2_bf16=exp_w2).to(device)

    L_t = 16
    toks_t = torch.randint(0, vocab, (2, L_t), device=device)
    h0_u = rms_norm_unit(torch.randn(2, L_t, dim, dtype=torch.bfloat16, device=device))
    h1_u = rms_norm_unit(torch.randn(2, L_t, dim, dtype=torch.bfloat16, device=device))
    h2_f = torch.randn(2, L_t, dim, dtype=torch.bfloat16, device=device) * 0.3
    taps_t = torch.stack([h0_u, h1_u, h2_f], dim=2)  # [2, L_t, 3, dim]

    # Step 0 exact identity check: mtp_fc_3tap == 0 => fuse_3tap(taps) == h2_f bit-for-bit!
    assert mod.mtp_fc_3tap is not None and mod.mtp_fc_3tap.abs().max().item() == 0.0
    h_fused_0 = mod.fuse_3tap(taps_t)
    assert torch.equal(h_fused_0, h2_f), "Zero-init 3-tap fusion must equal h_2 bit-for-bit at Step 0!"
    print("  [PASS] Zero-init mtp_fc_3tap Step-0 bit-for-bit identity (fuse_3tap(taps) == h_2)")

    # K=5 HASS training + verify mtp_fc_3tap receives non-zero gradient & loss decreases
    mod.train()
    opt = torch.optim.AdamW([
        {"params": [mod.mtp_fc_3tap], "lr": 2e-2},
        {"params": [p for n, p in mod.named_parameters() if n != "mtp_fc_3tap" and p.requires_grad], "lr": 1e-2},
    ])
    with torch.no_grad():
        lg_t = fp32_lm_head_mm(h2_f.reshape(2 * L_t, dim), mod.lm_head)
        tv, ti = torch.topk(lg_t, k=16, dim=-1)
    batch = {
        "tokens": toks_t,
        "taps": taps_t,
        "h_final": h2_f,
        "top_ids": ti.view(2, L_t, 16),
        "top_logits": tv.view(2, L_t, 16),
    }
    losses = []
    for step_i in range(4):
        opt.zero_grad(set_to_none=True)
        ss_now = 0.0 if step_i < 2 else 0.25
        loss, _ = compute_eagle3_v7_hass_loss(
            mod, batch, [1.0, 0.90, 0.85, 0.75, 0.65], temp=1.0, kl_weight=0.70, ce_weight=0.30, cos_weight=0.05, ss_prob=ss_now
        )
        loss.backward()
        assert mod.mtp_fc_3tap.grad is not None and mod.mtp_fc_3tap.grad.abs().max().item() > 0.0
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], f"HASS K=5 loss did not decrease: {losses}"

    # Verify export format (mtp_fc_3tap.weight BF16 + fresh upward power-of-2 FP32 qscales)
    exported = mod.export_v7_safetensors_dict()
    assert "mtp_fc_3tap.weight" in exported
    assert exported["mtp_fc_3tap.weight"].shape == (dim, 3 * dim)
    assert exported["mtp_fc_3tap.weight"].dtype == torch.bfloat16
    assert exported["mtp_fc_3tap.weight"].abs().max().item() > 0.0
    for k_mx in MTP_MXFP8_LINEAR_KEYS:
        qs_k = k_mx[: -len(".weight")] + ".qscale_weight"
        assert k_mx in exported and qs_k in exported
        assert exported[k_mx].dtype == torch.bfloat16 and exported[qs_k].dtype == torch.float32
        qs = exported[qs_k]
        nz = qs > 0
        assert ((qs[nz].view(torch.int32) & 0x7FFFFF) == 0).all()
        inv_s = torch.where(qs == 0, torch.zeros_like(qs), 1.0 / qs)
        w_blk = exported[k_mx].float().reshape(qs.shape[0], qs.shape[1], 32)
        assert (w_blk.abs() * inv_s.unsqueeze(-1)).max().item() <= _FP8_E4M3_MAX + 1e-4
    print(
        f"  [PASS] 4-step K=5 HASS + 3-Tap training converged ({losses[0]:.3f} -> {losses[-1]:.3f}), "
        f"exported {len(exported)} tensors (incl. mtp_fc_3tap.weight + fresh MXFP8 qscales)"
    )
    print("ALL SELF-TESTS PASSED!")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="3-Tap Zero-Init Residual EAGLE-3 + HASS On-Policy Trainer for spark.cu v7"
    )
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit tests (CHE30002/01, 3-tap zero-init, KL+CE, HASS)")
    ap.add_argument("--model-dir", type=Path, default=None, help="NemoChonk-Nano-95B-A7B checkpoint directory")
    ap.add_argument("--teacher-bin", type=Path, default=None, help="CHE30002 (3-tap) or CHE30001 (1-tap) teacher binary")
    ap.add_argument("--manifest-jsonl", type=Path, default=None, help="Optional tokens_v7.manifest.jsonl for domain eval")
    ap.add_argument("--meta-json", type=Path, default=None, help="Optional tokens_v7.meta.json fallback for domain split")
    ap.add_argument("--init-patch", type=Path, default=None, help="Optional existing eagle3 safetensors patch for warm-start")
    ap.add_argument("--out-dir", type=Path, default=Path("eagle3_v7_runs/run_3tap"))
    ap.add_argument("--export-name", type=str, default="eagle3_v7_3tap.safetensors", help="Output drop-in safetensors filename")

    # Optimization hyperparameters
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8, help="Micro-batch size (sequences of 512 tokens)")
    ap.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (8x2 = 16 seqs = 8,192 tok/step)")
    ap.add_argument("--lr", type=float, default=1e-4, help="Base cosine peak LR for MTP layers")
    ap.add_argument("--fc3tap-lr-mult", type=float, default=2.0, help="LR multiplier for zero-init mtp_fc_3tap.weight (default 2.0)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)

    # v7 HASS + Sharp EAGLE-3 loss settings
    ap.add_argument("--step-weights", type=str, default="1.0,0.90,0.85,0.75,0.65", help="K=5 TTT unroll step weights")
    ap.add_argument("--temp", type=float, default=1.0, help="Sharp distillation temperature (default 1.0)")
    ap.add_argument("--kl-weight", type=float, default=0.70, help="Top-16 KL divergence weight (default 0.70)")
    ap.add_argument("--ce-weight", type=float, default=0.30, help="Sharp Top-1 CE anchor weight (default 0.30)")
    ap.add_argument("--cos-weight", type=float, default=0.05, help="Cosine hidden alignment weight (default 0.05)")
    ap.add_argument("--ss-prob", type=float, default=0.25, help="HASS scheduled sampling peak prob (ramps 0 -> ss_prob in 2nd half)")
    ap.add_argument("--ss-start-frac", type=float, default=0.50, help="Fraction of steps before HASS scheduled sampling begins")
    ap.add_argument("--detach-h", action="store_true", help="Detach h_out across steps (default: False = full HASS BPTT)")
    ap.add_argument("--disable-3tap", action="store_true", help="Disable mtp_fc_3tap even on CHE30002 input")
    ap.add_argument("--indexer-aux-weight", type=float, default=0.0, help="Optional aux KL weight for 4-head DSA indexer")

    # Systems & Evaluation
    ap.add_argument("--eval-k", type=int, default=5, help="Max draft depth for held-out evaluation (default K=5)")
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--select-metric", type=str, default="k3k4", choices=["k3k4", "k3", "k4", "k5"])
    ap.add_argument("--val-seqs", type=int, default=60, help="Fallback held-out count if no manifest/meta")
    ap.add_argument("--lm-chunk-size", type=int, default=512, help="Token chunk size for 262K LM head op")
    ap.add_argument("--low-vram-experts", action="store_true", help="Keep 512 routed experts packed U8 (1.68 GB instead of 6.44 GB)")
    ap.add_argument("--no-grad-checkpoint", action="store_true", help="Disable gradient checkpointing on routed MoE")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.self_test:
        cmd_self_test()
        return
    if args.model_dir is None or args.teacher_bin is None:
        ap.error("--model-dir and --teacher-bin are required (or pass --self-test)")
    cmd_train(args)


if __name__ == "__main__":
    main()
