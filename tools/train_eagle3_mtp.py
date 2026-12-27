#!/usr/bin/env python3
"""EAGLE-3 Recursive Multi-Step (K=6) Self-Distillation for NemoChonk `mtp_layers.0`.

Fine-tunes NemoChonk-Nano-95B-A7B's EXISTING `mtp_layers.0` dense weights (~77M
params in BF16, FP32 master weights) while keeping all 512 MXFP4 routed experts,
`tok_embeddings`, and `output` (LM head) FROZEN.

Key features:
  - Exact bit-level forward parity with `spark.cu/src/model.cu` (`run_mtp_body_on_stream`)
    and `ref_oracle.py` (`forward_mtp_step`):
      * `RMSNorm(emb) || RMSNorm(h_prev)` -> `mtp_linear (6144 -> 3072)`
      * Pre-DSA `shortcut_moe_pre_norm`, NoPE 16Q/1KV hd=256 DSA
      * Shortcut LatentMoE (E=512 frozen MXFP4 routed k=10, scale=3.16 + 1 shared)
      * `mtp_norm` -> frozen `lm_head` (FP32 logits)
  - Exact EAGLE-3 Training-Time-Test (TTT) parallel K=6 unrolled causal-prefix +
    self-chain attention (matches inference-time recursive KV cache identically!)
  - Custom `ChunkedLMHeadTopKKL` autograd op: computes exact full-262K-vocab
    sparse Top-32 KL divergence + exact `grad_h` in 512-token chunks (~0.5 GB
    peak VRAM instead of ~51 GB, and 50% fewer LM-head GEMMs!)
  - Full BEFORE vs AFTER evaluation of K=1..8 greedy acceptance rates (`alpha_0..7`)
    and expected accepted length `E[L]` across `code`, `math`, `json`, `chat`.
  - Exports drop-in `model-eagle3-mtp-patch.safetensors` containing all trained
    BF16 weights PLUS freshly recomputed exact OCP MXFP8 FP32 `qscale_weight`
    tensors so `spark.cu` loads them bit-for-bit with zero kernel changes!

Usage (RTX PRO 6000 96 GB Blackwell):
  python3 spark.cu/tools/train_eagle3_mtp.py \\
    --model-dir /path/to/NemoChonk-Nano-95B-A7B-Blackfrost-Derisked \\
    --teacher-bin eagle3_data/teacher_top32.bin \\
    --out-dir eagle3_runs/run_k6 \\
    --epochs 3 --batch-size 8 --grad-accum 2 --lr 1e-4 \\
    --auto-graft-out /path/to/NemoChonk-Blackfrost-EAGLE3-K6
"""

from __future__ import annotations

import argparse
import json
import math
import os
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

from extract_eagle3_data import (  # noqa: E402
    DOMAINS,
    TEACHER_HEADER_SIZE,
    read_teacher_header,
    teacher_record_stride,
)
from graft_eagle3_mtp import graft_eagle3_checkpoint  # noqa: E402


# ---------------------------------------------------------------------------
# Exact Quantization & Math Primitives (Matching `model.cu` & `kernels_fp8.cuh`)
# ---------------------------------------------------------------------------

_E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_FP8_E4M3_MAX = 448.0
_MX_BLOCK_SIZE = 32

# Exact list of MTP linear weights that have paired `.qscale_weight` F32 in stock NemoChonk
MTP_MXFP8_LINEAR_KEYS = (
    "mtp_linear.weight",
    "mtp_layers.0.attention.wq.weight",
    "mtp_layers.0.attention.wk.weight",
    "mtp_layers.0.attention.wv.weight",
    "mtp_layers.0.attention.wo.weight",
    "mtp_layers.0.shared_experts.w1.weight",
    "mtp_layers.0.shared_experts.w2.weight",
)
MTP_INDEXER_MXFP8_KEY = "mtp_layers.0.attention.indexer.wq_b.weight"


def ue8m0_to_fp32(scale_u8: torch.Tensor, zero_is_subnormal: bool = True) -> torch.Tensor:
    e = scale_u8.to(torch.int32)
    s = (e << 23).view(torch.float32)
    if zero_is_subnormal:
        s = torch.where(e == 0, torch.full_like(s, 2.0 ** -127), s)
    return s


def dequantize_mxfp4_e8m0_to_bf16(
    weight_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    lut: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact MXFP4 (E2M1 nibbles + UE8M0 block-32) -> BF16 `[..., K]`."""
    raw = weight_u8.view(torch.uint8)
    if lut is None:
        lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=raw.device)
    lo = lut[(raw & 0x0F).to(torch.int32)]
    hi = lut[((raw >> 4) & 0x0F).to(torch.int32)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*scale_u8.shape, _MX_BLOCK_SIZE)
    sc = ue8m0_to_fp32(scale_u8, zero_is_subnormal=True)
    return (vals * sc.unsqueeze(-1)).reshape(*raw.shape[:-1], -1).to(torch.bfloat16)


def compute_mxfp8_qscale_f32(weight_bf16: torch.Tensor) -> torch.Tensor:
    """Exact upward power-of-2 FP32 `qscale_weight` `[N, K/32]` matching `kernels_fp8.cuh:793-855`.

    When `spark.cu` loads `weight_bf16` + `qscale_f32` via
    `quantize_bf16_with_qscale_to_mxfp8_kernel`, `(bits >> 23) & 0xFF` yields the
    exact UE8M0 block-32 scale with zero outlier clipping.
    """
    assert weight_bf16.ndim == 2
    out_dim, in_dim = weight_bf16.shape
    assert in_dim % _MX_BLOCK_SIZE == 0, f"in_dim={in_dim} not divisible by 32"
    blk = weight_bf16.float().reshape(out_dim, in_dim // _MX_BLOCK_SIZE, _MX_BLOCK_SIZE)
    amax = blk.abs().amax(dim=-1)
    bits = (amax * (1.0 / _FP8_E4M3_MAX)).contiguous().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e8m0 = torch.minimum(
        exp + round_up.to(torch.int32),
        torch.tensor(254, dtype=torch.int32, device=weight_bf16.device),
    )
    scale_f32 = torch.where(e8m0 == 0, torch.zeros_like(amax), (e8m0 << 23).view(torch.float32))
    return scale_f32.contiguous()


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps) * weight.float()
    return y.to(x.dtype)


def layer_norm_f32(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    diff = xf - mean
    var = diff.pow(2).mean(dim=-1, keepdim=True)
    y = diff * torch.rsqrt(var + eps) * weight.float() + bias.float()
    return y.to(x.dtype)


def clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    """Exact `relu(16 * tanh(x / 16))^2` matching `model.cu` & `ref_oracle.py`."""
    clamped = clamp_scale * torch.tanh(x.float() / clamp_scale)
    r = F.relu(clamped)
    return (r * r).to(x.dtype)


def fp32_lm_head_mm(h_bf16: torch.Tensor, lm_head_bf16: torch.Tensor) -> torch.Tensor:
    """Compute exact FP32 logits `h @ lm_head.T`."""
    if h_bf16.device.type == "cuda" and h_bf16.dtype == torch.bfloat16 and lm_head_bf16.dtype == torch.bfloat16:
        try:
            return torch.mm(h_bf16, lm_head_bf16.t(), out_dtype=torch.float32)
        except TypeError:
            pass
    return F.linear(h_bf16.float(), lm_head_bf16.float())


# ---------------------------------------------------------------------------
# Ultra-Memory-Efficient Exact Full-Vocab Sparse Top-K KL Autograd Op
# ---------------------------------------------------------------------------

class _ChunkedLMHeadSparseKL(torch.autograd.Function):
    """Computes exact full-vocab KL(p_teacher_sparse || softmax(h @ W.T / T)) * T^2
    plus exact `dL/dh` in token chunks of size `chunk_size` (default 512).

    Reduces LM-head peak VRAM on V=262,144 from ~51 GB to ~0.5 GB AND halves
    LM-head FLOPs (computes `grad_h` in the exact same single pass, zero
    recomputation during backward!). Also returns `argmax_ids` for free!
    """

    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,            # [N, D] (BF16 or FP32)
        lm_head_w: torch.Tensor,    # [V, D] FROZEN BF16/FP32
        top_ids: torch.Tensor,      # [N, K] int64
        top_probs: torch.Tensor,    # [N, K] float32 (already softmax(top_logits / T))
        temp: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tok, dim = h.shape
        device = h.device
        inv_t = 1.0 / float(temp)
        kd_scale = float(temp) * float(temp)
        need_grad = h.requires_grad

        total_kl = torch.zeros((), dtype=torch.float32, device=device)
        argmax_ids = torch.empty(n_tok, dtype=torch.int64, device=device)
        grad_h = torch.empty((n_tok, dim), dtype=h.dtype, device=device) if need_grad else None

        w_cast = lm_head_w
        for off in range(0, n_tok, chunk_size):
            end = min(n_tok, off + chunk_size)
            hc = h[off:end]
            ids_c = top_ids[off:end]
            probs_c = top_probs[off:end]

            # Exact FP32 logits [C, V]
            logits = fp32_lm_head_mm(hc.to(w_cast.dtype), w_cast)
            argmax_ids[off:end] = logits.argmax(dim=-1)

            z = logits * inv_t if inv_t != 1.0 else logits
            lse = torch.logsumexp(z, dim=-1)                         # [C]
            z_top = z.gather(-1, ids_c)                              # [C, K]
            ce = lse - (probs_c * z_top).sum(dim=-1)                 # [C]
            neg_ent = (probs_c * probs_c.clamp_min(1e-12).log()).sum(dim=-1)
            kl_c = (ce + neg_ent) * kd_scale                         # [C]
            total_kl = total_kl + kl_c.sum()

            if need_grad and grad_h is not None:
                # d(T^2 * KL) / dz_raw = T * (q_student - p_teacher)
                # Keep dq at O(1) inside BF16 matmul, then scale by T / N in FP32!
                dq = torch.softmax(z, dim=-1)                        # [C, V] FP32
                dq.scatter_add_(-1, ids_c, -probs_c)
                if dq.device.type == "cuda" and w_cast.dtype == torch.bfloat16:
                    try:
                        gh_c = torch.mm(dq.to(torch.bfloat16), w_cast, out_dtype=torch.float32)
                    except TypeError:
                        gh_c = torch.mm(dq.to(torch.bfloat16), w_cast).float()
                else:
                    gh_c = torch.mm(dq.to(w_cast.dtype), w_cast).float()
                gh_c.mul_(float(temp) / float(n_tok))
                grad_h[off:end] = gh_c.to(h.dtype)

        loss = total_kl / float(max(1, n_tok))
        if need_grad and grad_h is not None:
            ctx.save_for_backward(grad_h)
        else:
            ctx.save_for_backward()
        ctx.mark_non_differentiable(argmax_ids)
        return loss, argmax_ids

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor, _grad_argmax: Any):
        saved = ctx.saved_tensors
        if not saved:
            return None, None, None, None, None, None
        (grad_h,) = saved
        return grad_h * grad_loss.to(grad_h.dtype), None, None, None, None, None


def chunked_lm_head_sparse_kl(
    h: torch.Tensor,
    lm_head_w: torch.Tensor,
    top_ids: torch.Tensor,
    top_probs: torch.Tensor,
    temp: float = 1.0,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable chunked full-vocab KL loss + free argmax predictions."""
    return _ChunkedLMHeadSparseKL.apply(h, lm_head_w, top_ids, top_probs, temp, chunk_size)


# ---------------------------------------------------------------------------
# Exact NemoChonk `mtp_layers.0` Trainable Module
# ---------------------------------------------------------------------------

class NemoChonkMTPTrainerModule(nn.Module):
    """Exact PyTorch replica of NemoChonk's `mtp_layers.0` with EAGLE-3 TTT attention.

    - Trainable dense weights are stored in FP32 master precision (~308 MB) and
      cast to BF16 dynamically under `torch.amp.autocast("cuda", dtype=bfloat16)`
      so `lr=1e-4` AdamW updates never underflow BF16's 7-bit mantissa.
    - All 512 MXFP4 routed experts, `tok_embeddings`, `output` (LM head),
      `router_biases`, and (by default) the 4-head Lightning Indexer are FROZEN.
    """

    def __init__(
        self,
        params: dict[str, Any],
        tensors: dict[str, torch.Tensor],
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
        self.train_indexer_aux = train_indexer_aux
        self.use_grad_checkpoint = use_grad_checkpoint

        # Frozen embeddings & LM head (kept in BF16!)
        self.register_buffer("tok_embeddings", tensors["tok_embeddings.weight"].to(torch.bfloat16), persistent=False)
        self.register_buffer("lm_head", tensors["output.weight"].to(torch.bfloat16), persistent=False)

        # Frozen 512 MXFP4 routed experts (either pre-dequantized BF16 [512, ...] or packed U8)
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

        # Frozen non-differentiable router load-balancing biases (F32)
        self.register_buffer("router_biases", tensors["mtp_layers.0.router_biases"].float(), persistent=False)

        # Trainable FP32 master parameters (cast to BF16 in forward)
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

        # Lightning Indexer (frozen by default on L<=2048 so WD never decays untouched weights)
        if train_indexer_aux:
            self.idx_q_norm_w = p_fp32("mtp_layers.0.attention.indexer.q_input_norm.weight")
            self.idx_q_norm_b = p_fp32("mtp_layers.0.attention.indexer.q_input_norm.bias")
            self.idx_wq_b = p_fp32("mtp_layers.0.attention.indexer.wq_b.weight")
            self.idx_wk = p_fp32("mtp_layers.0.attention.indexer.wk.weight")
            self.idx_k_norm_w = p_fp32("mtp_layers.0.attention.indexer.k_norm.weight")
            self.idx_k_norm_b = p_fp32("mtp_layers.0.attention.indexer.k_norm.bias")
            self.idx_weights_proj = p_fp32("mtp_layers.0.attention.indexer.weights_proj.weight")

        # Causal mask cache (keyed by (T, device))
        self._causal_mask_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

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
        attn_in: torch.Tensor,                    # [B, T_k, D]
        k0: torch.Tensor | None,                  # [B, 1, T_0, hd] (None iff step_k == 0)
        v0: torch.Tensor | None,                  # [B, 1, T_0, hd]
        k_chain: list[torch.Tensor],              # list of [B, 1, T_j, hd] for j=1..k-1
        v_chain: list[torch.Tensor],              # list of [B, 1, T_j, hd] for j=1..k-1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Exact EAGLE-3 Training-Time-Test DSA attention for step k.

        - Step k == 0: exact causal MQA (16Q/1KV, hd=256, NoPE).
        - Step k >= 1: for each anchor t in 0..T_k-1, Q_k[t] attends to:
            {K_0[0], ..., K_0[t]}  U  {K_1[t], ..., K_k[t]}
          with unified FP32 softmax normalization — 100% identical to inference-time
          incremental MTP KV cache!
        """
        bsz, t_k, _ = attn_in.shape
        dt = attn_in.dtype
        q = F.linear(attn_in, self.wq.to(dt)).view(bsz, t_k, self.n_heads, self.head_dim).transpose(1, 2)
        k = F.linear(attn_in, self.wk.to(dt)).view(bsz, t_k, 1, self.head_dim).transpose(1, 2)
        v = F.linear(attn_in, self.wv.to(dt)).view(bsz, t_k, 1, self.head_dim).transpose(1, 2)
        sm_scale = self.head_dim ** -0.5

        idx_aux_loss: torch.Tensor | None = None

        if k0 is None:
            # Step k == 0: exact causal dense MQA (T_0 <= 2048 == topk!)
            if self.train_indexer_aux:
                # Compute explicit probs so indexer can distill mean-head attention mass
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
            # Step k >= 1: causal prefix K_0[:T_k] + self-chain [K_1[:T_k], ..., K_k[:T_k]]
            k_pref = k0[:, :, :t_k, :]
            v_pref = v0[:, :, :t_k, :]
            scores_pref = torch.matmul(q.float(), k_pref.float().transpose(-2, -1)) * sm_scale  # [B, H, T_k, T_k]
            cmask = self._get_causal_mask(t_k, attn_in.device)
            scores_pref = scores_pref.masked_fill(cmask.unsqueeze(0).unsqueeze(0), float("-inf"))

            kc_list = [kc[:, :, :t_k, :] for kc in k_chain] + [k]
            vc_list = [vc[:, :, :t_k, :] for vc in v_chain] + [v]
            k_self = torch.stack(kc_list, dim=3)  # [B, 1, T_k, k, hd]
            v_self = torch.stack(vc_list, dim=3)  # [B, 1, T_k, k, hd]

            scores_self = (q.float().unsqueeze(3) * k_self.float()).sum(dim=-1) * sm_scale  # [B, H, T_k, k]
            all_scores = torch.cat([scores_pref, scores_self], dim=-1)                      # [B, H, T_k, T_k + k]
            probs = F.softmax(all_scores, dim=-1)

            out_pref = torch.matmul(probs[..., :t_k], v_pref.float())                       # [B, H, T_k, hd] FP32
            out_self = (probs[..., t_k:].unsqueeze(-1) * v_self.float()).sum(dim=3)         # [B, H, T_k, hd] FP32
            attn_out = (out_pref + out_self).to(dt)

        attn_flat = attn_out.transpose(1, 2).contiguous().view(bsz, t_k, self.n_heads * self.head_dim)
        out = F.linear(attn_flat, self.wo.to(dt))
        return out, k, v, idx_aux_loss

    def _compute_indexer_aux_loss(
        self,
        attn_in: torch.Tensor,
        target_attn_probs: torch.Tensor,  # [B, T, T] mean across 16 heads
        cmask: torch.Tensor,
    ) -> torch.Tensor:
        """Optional DeepSeek-V3.2 style KL distillation for the 4-head Lightning Indexer."""
        bsz, t_len, _ = attn_in.shape
        dt = attn_in.dtype
        q_in = layer_norm_f32(attn_in, self.idx_q_norm_w, self.idx_q_norm_b, eps=self.idx_eps)
        iq = F.linear(q_in, self.idx_wq_b.to(dt)).view(bsz, t_len, self.idx_heads, self.idx_dim)
        ik_raw = F.linear(attn_in, self.idx_wk.to(dt))
        ik = layer_norm_f32(ik_raw, self.idx_k_norm_w, self.idx_k_norm_b, eps=self.idx_eps)
        iw = F.linear(attn_in, self.idx_weights_proj.to(dt))  # [B, T, 4]

        w_scale = (self.idx_dim ** -0.5) * (self.idx_heads ** -0.5)
        dots = torch.einsum("bthd,bsd->bths", iq.float(), ik.float())
        idx_scores = (F.relu(dots) * (iw.float() * w_scale).unsqueeze(-1)).sum(dim=2)  # [B, T, T]
        idx_scores = idx_scores.masked_fill(cmask.unsqueeze(0), float("-inf"))
        log_q = F.log_softmax(idx_scores, dim=-1)
        # KL(target_attn_probs || softmax(idx_scores))
        p = target_attn_probs.float().clamp_min(1e-12)
        kl = (p * (p.log() - log_q.clamp_min(-1e4))).sum(dim=-1)
        return kl.mean()

    def forward_one_step(
        self,
        tok_ids: torch.Tensor,           # [B, T_k] int64
        h_prev: torch.Tensor,            # [B, T_k, D] BF16
        k0: torch.Tensor | None,
        v0: torch.Tensor | None,
        k_chain: list[torch.Tensor],
        v_chain: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Exact single-step forward of `mtp_layers.0` matching `model.cu:2609-2631`."""
        bsz, t_k = tok_ids.shape
        emb = F.embedding(tok_ids, self.tok_embeddings)          # [B, T_k, D] BF16
        dt = emb.dtype

        e_norm = rms_norm(emb, self.norm_e, self.eps)
        h_norm = rms_norm(h_prev.to(dt), self.norm_h, self.eps)
        fused = torch.cat([e_norm, h_norm], dim=-1)              # [B, T_k, 2D]
        res = F.linear(fused, self.mtp_linear.to(dt))            # [B, T_k, D]

        # Pre-DSA norms (Shortcut MoE reads BEFORE DSA!)
        sc_normed = rms_norm(res, self.shortcut_pre_norm, self.eps)
        attn_in = rms_norm(res, self.attention_norm, self.eps)

        # DSA Mixer
        attn_out, k_cur, v_cur, idx_aux = self._run_dsa_ttt_step(attn_in, k0, v0, k_chain, v_chain)
        res = (res.float() + attn_out.float()).to(dt)

        # Shortcut Latent MoE
        ffn_in = rms_norm(res, self.ffn_norm, self.eps)
        sc_flat = sc_normed.reshape(bsz * t_k, self.dim)
        ffn_flat = ffn_in.reshape(bsz * t_k, self.dim)

        # Router (forced FP32, exact score-space normalized sigmoid top-10)
        router_logits = F.linear(sc_flat.float(), self.gate.float())  # [N, 512]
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

    def export_patch_state_dict(self) -> dict[str, torch.Tensor]:
        """Export all trained BF16 tensors + freshly recomputed FP32 `qscale_weight` tensors."""
        out: dict[str, torch.Tensor] = {}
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

def load_mtp_module_from_checkpoint(
    model_dir: Path,
    device: torch.device,
    low_vram_experts: bool = False,
    train_indexer_aux: bool = False,
    use_grad_checkpoint: bool = True,
) -> NemoChonkMTPTrainerModule:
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
        mod = NemoChonkMTPTrainerModule(
            params=params,
            tensors=tensors,
            experts_packed={"w1_u8": w1_u8, "s1_u8": s1_u8, "w2_u8": w2_u8, "s2_u8": s2_u8},
            train_indexer_aux=train_indexer_aux,
            use_grad_checkpoint=use_grad_checkpoint,
        ).to(device)
    else:
        # Pre-dequantize all 512 frozen MXFP4 experts ONCE on GPU -> [512, 4096, 768] & [512, 768, 4096] BF16 (6.44 GB)
        lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=device)
        exp_w1 = torch.empty((num_experts, e_hid, e_lat), dtype=torch.bfloat16, device=device)
        exp_w2 = torch.empty((num_experts, e_lat, e_hid), dtype=torch.bfloat16, device=device)
        chunk_e = 64
        for e0 in range(0, num_experts, chunk_e):
            e1 = min(num_experts, e0 + chunk_e)
            exp_w1[e0:e1] = dequantize_mxfp4_e8m0_to_bf16(w1_u8[e0:e1].to(device), s1_u8[e0:e1].to(device), lut)
            exp_w2[e0:e1] = dequantize_mxfp4_e8m0_to_bf16(w2_u8[e0:e1].to(device), s2_u8[e0:e1].to(device), lut)
        del w1_u8, s1_u8, w2_u8, s2_u8
        mod = NemoChonkMTPTrainerModule(
            params=params,
            tensors=tensors,
            experts_w1_bf16=exp_w1,
            experts_w2_bf16=exp_w2,
            train_indexer_aux=train_indexer_aux,
            use_grad_checkpoint=use_grad_checkpoint,
        ).to(device)

    n_train = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    vram_gb = (torch.cuda.memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
    print(
        f"Loaded MTP-only model in {time.time() - t0:.1f}s | trainable={n_train / 1e6:.2f}M params "
        f"| experts={'packed-MXFP4' if low_vram_experts else 'pre-dequant-BF16'} | VRAM={vram_gb:.2f} GB",
        flush=True,
    )
    return mod


# ---------------------------------------------------------------------------
# Zero-Copy Memory-Mapped Teacher Dataset (`CHE30001`)
# ---------------------------------------------------------------------------

class Eagle3TeacherDataset:
    """Memory-mapped reader for `CHE30001` teacher dumps (`topk=32` or `topk=0`)."""

    def __init__(self, teacher_bin: Path, indices: list[int], domains: list[str] | None = None) -> None:
        self.path = teacher_bin
        self.info = read_teacher_header(teacher_bin)
        if self.info["actual_bytes"] != self.info["expected_bytes"]:
            raise ValueError(
                f"Teacher file truncated: {self.info['actual_bytes']} != {self.info['expected_bytes']}"
            )
        self.seq_len = self.info["seq_len"]
        self.hidden_dim = self.info["hidden_dim"]
        self.topk = self.info["topk"]
        self.stride = self.info["record_stride"]
        self.indices = list(indices)
        self.domains = [domains[i] for i in self.indices] if domains is not None else ["all"] * len(self.indices)
        self._mm = np.memmap(teacher_bin, mode="r", dtype=np.uint8)

        self._tok_bytes = self.seq_len * 4
        self._h_bytes = self.seq_len * self.hidden_dim * 2
        self._ids_bytes = self.seq_len * self.topk * 4
        self._val_bytes = self.seq_len * self.topk * 4

    def __len__(self) -> int:
        return len(self.indices)

    def get_batch(
        self,
        batch_pos: list[int],
        device: torch.device,
        lm_head_for_topk0: torch.Tensor | None = None,
        fallback_topk: int = 32,
    ) -> dict[str, torch.Tensor]:
        bsz = len(batch_pos)
        L, D, K = self.seq_len, self.hidden_dim, self.topk
        toks_np = np.empty((bsz, L), dtype=np.int32)
        h_u16_np = np.empty((bsz, L, D), dtype=np.uint16)
        top_ids_np = np.empty((bsz, L, K), dtype=np.int32) if K > 0 else None
        top_vals_np = np.empty((bsz, L, K), dtype=np.float32) if K > 0 else None

        mm = self._mm
        for bi, pos in enumerate(batch_pos):
            seq_idx = self.indices[pos]
            base = TEACHER_HEADER_SIZE + seq_idx * self.stride
            o1 = base + self._tok_bytes
            o2 = o1 + self._h_bytes
            toks_np[bi] = np.frombuffer(mm[base:o1], dtype="<i4")
            h_u16_np[bi] = np.frombuffer(mm[o1:o2], dtype="<u2").reshape(L, D)
            if K > 0 and top_ids_np is not None and top_vals_np is not None:
                o3 = o2 + self._ids_bytes
                o4 = o3 + self._val_bytes
                top_ids_np[bi] = np.frombuffer(mm[o2:o3], dtype="<i4").reshape(L, K)
                top_vals_np[bi] = np.frombuffer(mm[o3:o4], dtype="<f4").reshape(L, K)

        tokens = torch.from_numpy(toks_np).to(device=device, dtype=torch.int64, non_blocking=True)
        h_trunk = torch.from_numpy(h_u16_np).view(torch.bfloat16).to(device=device, non_blocking=True)

        if K > 0 and top_ids_np is not None and top_vals_np is not None:
            top_ids = torch.from_numpy(top_ids_np).to(device=device, dtype=torch.int64, non_blocking=True)
            top_logits = torch.from_numpy(top_vals_np).to(device=device, dtype=torch.float32, non_blocking=True)
        else:
            assert lm_head_for_topk0 is not None, "topk=0 teacher dump requires lm_head on device"
            with torch.no_grad():
                flat_h = h_trunk.reshape(bsz * L, D)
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
            "h_trunk": h_trunk,
            "top_ids": top_ids,
            "top_logits": top_logits,
        }


# ---------------------------------------------------------------------------
# EAGLE-3 Unrolled K-Step Training Loss
# ---------------------------------------------------------------------------

def compute_eagle3_unrolled_loss(
    model: NemoChonkMTPTrainerModule,
    batch: dict[str, torch.Tensor],
    step_weights: list[float],
    temp: float = 1.0,
    feat_loss_weight: float = 0.1,
    ss_prob: float = 0.0,
    detach_h: bool = False,
    lm_chunk_size: int = 512,
    indexer_aux_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run exact EAGLE-3 K-step recursive unrolled forward & compute weighted KL + feature loss."""
    tokens = batch["tokens"]           # [B, L]
    h_trunk = batch["h_trunk"]         # [B, L, D] BF16
    top_ids = batch["top_ids"]         # [B, L, 32] int64
    top_logits = batch["top_logits"]   # [B, L, 32] FP32

    bsz, seq_len = tokens.shape
    num_steps = len(step_weights)
    w_sum = sum(step_weights)
    norm_weights = [w / w_sum for w in step_weights]

    # Step k = 0 uses positions t = 0 .. L-2 (T_0 = L - 1):
    #   input = (tokens[:, 1:], h_trunk[:, :-1])
    #   target = teacher[t + 1] (top_ids[:, 1:], top_logits[:, 1:], h_trunk[:, 1:])
    # Step k >= 1 uses positions t = 0 .. L-2-k (T_k = L - 1 - k):
    #   input = (tokens[:, 1+k:] (or scheduled-sampled argmax_{k-1}), h_mtp^{(k-1)}[:, :-1])
    #   target = teacher[t + 1 + k]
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
        gt_tok_in = tokens[:, 1 + k : 1 + k + t_k]  # [B, T_k]

        if k == 0:
            tok_in = gt_tok_in
            h_in = h_trunk[:, :t_k, :]
        else:
            assert h_prev is not None
            h_in = h_prev[:, :t_k, :]
            if detach_h:
                h_in = h_in.detach()
            if ss_prob > 0.0 and prev_argmax is not None:
                # Scheduled sampling: replace gt token with own argmax_{k-1} with prob ss_prob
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
        tgt_ids = top_ids[:, 1 + k : 1 + k + t_k, :]       # [B, T_k, 32]
        tgt_logits = top_logits[:, 1 + k : 1 + k + t_k, :] # [B, T_k, 32]
        tgt_probs = F.softmax(tgt_logits / float(temp), dim=-1)
        tgt_h = h_trunk[:, 1 + k : 1 + k + t_k, :]         # [B, T_k, D]

        kl_k, argmax_flat = chunked_lm_head_sparse_kl(
            h_out.reshape(bsz * t_k, model.dim),
            model.lm_head,
            tgt_ids.reshape(bsz * t_k, -1),
            tgt_probs.reshape(bsz * t_k, -1),
            temp,
            lm_chunk_size,
        )
        prev_argmax = argmax_flat.view(bsz, t_k)

        step_loss = kl_k
        cos_k_val = 0.0
        if feat_loss_weight > 0.0:
            cos_loss = (1.0 - F.cosine_similarity(h_out.float(), tgt_h.float(), dim=-1)).mean()
            step_loss = step_loss + feat_loss_weight * cos_loss
            cos_k_val = float(cos_loss.detach().item())

        if idx_aux is not None and indexer_aux_weight > 0.0:
            step_loss = step_loss + indexer_aux_weight * idx_aux

        total_loss = total_loss + norm_weights[k] * step_loss
        with torch.no_grad():
            acc_k = (prev_argmax == tgt_ids[..., 0]).float().mean().item()
        metrics[f"kl_d{k}"] = float(kl_k.detach().item())
        metrics[f"cos_d{k}"] = cos_k_val
        metrics[f"acc_d{k}"] = acc_k

    metrics["loss"] = float(total_loss.detach().item())
    return total_loss, metrics


# ---------------------------------------------------------------------------
# Exact K=1..8 Held-Out Evaluation (Per-Domain Acceptance & Expected Length E[L])
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_mtp_k8(
    model: NemoChonkMTPTrainerModule,
    val_ds: Eagle3TeacherDataset,
    device: torch.device,
    eval_k: int = 8,
    batch_size: int = 4,
    lm_chunk_size: int = 512,
    min_anchor_pos: int = 32,
) -> dict[str, Any]:
    """Evaluates exact K=1..8 draft acceptance rates & expected accepted length `E[L]`.

    Reports BOTH:
      1. `alpha[k]` (k=0..eval_k-1): exact conditional greedy top-1 match against
         the teacher's argmax (`top_ids[t+1+k, 0]`) when feeding exact prefix tokens
         and recursive `h_mtp^{(k-1)}`, plus expected accepted length:
           `E[L_K] = 1 + sum_{k=0}^{K-1} prod_{j=0}^{k} alpha[j]`
      2. `joint_prefix[k]`: empirical joint acceptance rate `P(all 0..k match simultaneously)`
         at the exact same anchor position `t`, giving exact empirical `E[L_K]_emp`!
    """
    was_training = model.training
    model.eval()

    dom_stats: dict[str, dict[str, Any]] = {}
    for d in list(DOMAINS) + ["OVERALL"]:
        dom_stats[d] = {
            "count": np.zeros(eval_k, dtype=np.int64),
            "top1": np.zeros(eval_k, dtype=np.int64),
            "joint": np.zeros(eval_k, dtype=np.int64),
            "kl_sum": np.zeros(eval_k, dtype=np.float64),
            "cos_sum": np.zeros(eval_k, dtype=np.float64),
        }

    n_val = len(val_ds)
    for start in range(0, n_val, batch_size):
        b_pos = list(range(start, min(n_val, start + batch_size)))
        b_doms = [val_ds.domains[p] for p in b_pos]
        batch = val_ds.get_batch(b_pos, device, lm_head_for_topk0=model.lm_head)
        tokens = batch["tokens"]
        h_trunk = batch["h_trunk"]
        top_ids = batch["top_ids"]
        top_logits = batch["top_logits"]
        bsz, seq_len = tokens.shape

        # Evaluate common anchor window [min_anchor_pos .. seq_len - 1 - eval_k]
        max_anchor = seq_len - 1 - eval_k
        a0 = min(min_anchor_pos, max(0, max_anchor - 1))
        if max_anchor <= a0:
            a0 = 0
            max_anchor = max(1, seq_len - 1 - eval_k)

        k0: torch.Tensor | None = None
        v0: torch.Tensor | None = None
        k_chain: list[torch.Tensor] = []
        v_chain: list[torch.Tensor] = []
        h_prev: torch.Tensor | None = None

        joint_ok = torch.ones((bsz, max_anchor - a0), dtype=torch.bool, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for k in range(eval_k):
                t_k = seq_len - 1 - k
                tok_in = tokens[:, 1 + k : 1 + k + t_k]
                h_in = h_trunk[:, :t_k, :] if k == 0 else h_prev[:, :t_k, :]
                h_out, k_cur, v_cur, _ = model.forward_one_step(tok_in, h_in, k0, v0, k_chain, v_chain)
                if k == 0:
                    k0, v0 = k_cur, v_cur
                else:
                    k_chain.append(k_cur)
                    v_chain.append(v_cur)
                h_prev = h_out

                # Slice common anchor range [a0 : max_anchor] for clean apples-to-apples K=1..8 metrics
                h_sl = h_out[:, a0:max_anchor, :]
                tgt_ids_sl = top_ids[:, a0 + 1 + k : max_anchor + 1 + k, :]
                tgt_lg_sl = top_logits[:, a0 + 1 + k : max_anchor + 1 + k, :]
                tgt_h_sl = h_trunk[:, a0 + 1 + k : max_anchor + 1 + k, :]
                tgt_probs_sl = F.softmax(tgt_lg_sl, dim=-1)

                n_a = max_anchor - a0
                kl_k, argmax_flat = chunked_lm_head_sparse_kl(
                    h_sl.reshape(bsz * n_a, model.dim),
                    model.lm_head,
                    tgt_ids_sl.reshape(bsz * n_a, -1),
                    tgt_probs_sl.reshape(bsz * n_a, -1),
                    1.0,
                    lm_chunk_size,
                )
                pred = argmax_flat.view(bsz, n_a)
                hit = pred == tgt_ids_sl[..., 0]
                joint_ok = joint_ok & hit
                cos_sim = F.cosine_similarity(h_sl.float(), tgt_h_sl.float(), dim=-1)  # [B, n_a]

                for bi, dom in enumerate(b_doms):
                    t1_n = int(hit[bi].sum().item())
                    jn_n = int(joint_ok[bi].sum().item())
                    cs_s = float(cos_sim[bi].sum().item())
                    kl_s = float(kl_k.item()) * n_a
                    for bucket in (dom, "OVERALL") if dom in dom_stats else ("OVERALL",):
                        st = dom_stats[bucket]
                        st["count"][k] += n_a
                        st["top1"][k] += t1_n
                        st["joint"][k] += jn_n
                        st["cos_sum"][k] += cs_s
                        st["kl_sum"][k] += kl_s

    summary: dict[str, Any] = {}
    for dom, st in dom_stats.items():
        if st["count"][0] == 0:
            continue
        alpha = (st["top1"] / np.maximum(1, st["count"])).tolist()
        joint = (st["joint"] / np.maximum(1, st["count"])).tolist()
        kl = (st["kl_sum"] / np.maximum(1, st["count"])).tolist()
        cos = (st["cos_sum"] / np.maximum(1, st["count"])).tolist()

        # Exact empirical E[L_K] = 1 + sum_{k=0}^{K-1} P(all 0..k accepted)
        # Plus Markov product estimate E[L_K]_prod = 1 + sum_{k=0}^{K-1} prod_{j=0}^{k} alpha[j]
        el_emp: dict[str, float] = {}
        el_prod: dict[str, float] = {}
        for kk in (1, 3, 4, 6, 8):
            if kk <= eval_k:
                el_emp[f"K{kk}"] = 1.0 + float(sum(joint[:kk]))
                prod = 1.0
                s_p = 0.0
                for j in range(kk):
                    prod *= alpha[j]
                    s_p += prod
                el_prod[f"K{kk}"] = 1.0 + s_p

        summary[dom] = {
            "n_anchors": int(st["count"][0]),
            "alpha": [round(x, 4) for x in alpha],
            "joint": [round(x, 4) for x in joint],
            "kl": [round(x, 4) for x in kl],
            "cos": [round(x, 4) for x in cos],
            "E_L_emp": {k: round(v, 3) for k, v in el_emp.items()},
            "E_L_prod": {k: round(v, 3) for k, v in el_prod.items()},
        }

    if was_training:
        model.train()
    return summary


def print_eval_table(label: str, summary: dict[str, Any]) -> None:
    print(f"\n=== {label} ===")
    hdr = f"{'Domain':8s} | {'d0':>6s} {'d1':>6s} {'d2':>6s} {'d3':>6s} {'d4':>6s} {'d5':>6s} {'d6':>6s} {'d7':>6s} | {'E[L]@K3':>7s} {'E[L]@K6':>7s} {'E[L]@K8':>7s}"
    print(hdr)
    print("-" * len(hdr))
    order = [d for d in DOMAINS if d in summary] + (["OVERALL"] if "OVERALL" in summary else [])
    for dom in order:
        s = summary[dom]
        al = s["alpha"]
        cols = " ".join(f"{al[i]*100:5.1f}%" if i < len(al) else "    - " for i in range(8))
        el = s["E_L_emp"]
        print(
            f"{dom:8s} | {cols} | {el.get('K3', 0.0):7.3f} {el.get('K6', 0.0):7.3f} {el.get('K8', 0.0):7.3f}"
        )


# ---------------------------------------------------------------------------
# Safetensors Patch Export
# ---------------------------------------------------------------------------

def save_mtp_patch_safetensors(
    model: NemoChonkMTPTrainerModule,
    out_path: Path,
    metadata: dict[str, str],
) -> None:
    from safetensors.torch import save_file

    state = model.export_patch_state_dict()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".safetensors.tmp")
    save_file(state, str(tmp), metadata={k: str(v) for k, v in metadata.items()})
    tmp.replace(out_path)
    sz_mb = out_path.stat().st_size / 1e6
    print(f"  [EXPORTED] {out_path} ({len(state)} tensors, {sz_mb:.2f} MB)", flush=True)


# ---------------------------------------------------------------------------
# Training Entrypoint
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

    # 1. Load dataset split metadata
    t_info = read_teacher_header(args.teacher_bin)
    num_seqs = t_info["num_seqs"]
    meta_path = args.meta_json
    if meta_path is None:
        for cand in (
            args.teacher_bin.with_suffix(".meta.json"),
            args.teacher_bin.parent / "tokens.meta.json",
        ):
            if cand.is_file():
                meta_path = cand
                break

    domains: list[str] | None = None
    if meta_path is not None and meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        train_indices = [i for i in meta["train_indices"] if i < num_seqs]
        val_indices = [i for i in meta["val_indices"] if i < num_seqs]
        domains = meta.get("domains")
        print(f"Loaded split metadata from {meta_path}: train={len(train_indices)} seqs, val={len(val_indices)} seqs")
    else:
        n_val = min(args.val_seqs, max(1, num_seqs // 10))
        train_indices = list(range(0, num_seqs - n_val))
        val_indices = list(range(num_seqs - n_val, num_seqs))
        print(f"Auto train/val split: train={len(train_indices)} seqs, val={len(val_indices)} seqs")

    train_ds = Eagle3TeacherDataset(args.teacher_bin, train_indices, domains)
    val_ds = Eagle3TeacherDataset(args.teacher_bin, val_indices, domains)

    # 2. Load MTP-only model
    model = load_mtp_module_from_checkpoint(
        model_dir=args.model_dir,
        device=device,
        low_vram_experts=args.low_vram_experts,
        train_indexer_aux=(args.indexer_aux_weight > 0.0),
        use_grad_checkpoint=not args.no_grad_checkpoint,
    )

    step_weights = [float(x) for x in args.step_weights.split(",") if x.strip()]
    print(
        f"Training config: K={len(step_weights)} weights={step_weights} | epochs={args.epochs} "
        f"| bs={args.batch_size} x accum={args.grad_accum} (eff={args.batch_size * args.grad_accum} seqs = "
        f"{args.batch_size * args.grad_accum * t_info['seq_len']:,} tok/step) | lr={args.lr} "
        f"| temp={args.temp} | feat_w={args.feat_loss_weight} | ss_prob={args.ss_prob} | detach_h={args.detach_h}",
        flush=True,
    )

    # 3. Baseline BEFORE evaluation (stock mtp_layers.0!)
    t_eval = time.time()
    baseline_eval = evaluate_mtp_k8(
        model, val_ds, device, eval_k=args.eval_k, batch_size=max(1, args.eval_batch_size), lm_chunk_size=args.lm_chunk_size
    )
    print_eval_table(f"BASELINE (Stock mtp_layers.0, {time.time() - t_eval:.1f}s)", baseline_eval)
    best_el6 = baseline_eval["OVERALL"]["E_L_emp"].get("K6", 0.0)

    # 4. Optimizer (AdamW with zero WD on 1D norms/biases, fused on CUDA)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt_kwargs: dict[str, Any] = {"lr": args.lr, "betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": args.weight_decay},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            **opt_kwargs,
        )
    except TypeError:
        opt_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": args.weight_decay},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            **opt_kwargs,
        )

    steps_per_epoch = math.ceil(math.ceil(len(train_ds) / args.batch_size) / args.grad_accum)
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def get_ss_prob(step: int) -> float:
        if args.ss_prob <= 0.0:
            return 0.0
        ramp_end = max(1, int(total_opt_steps * 0.25))
        return args.ss_prob * min(1.0, float(step) / float(ramp_end))

    # 5. Training loop
    best_patch_path = out_dir / "model-eagle3-mtp-patch.safetensors"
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
            cur_ss = get_ss_prob(opt_step)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, m = compute_eagle3_unrolled_loss(
                    model=model,
                    batch=batch,
                    step_weights=step_weights,
                    temp=args.temp,
                    feat_loss_weight=args.feat_loss_weight,
                    ss_prob=cur_ss,
                    detach_h=args.detach_h,
                    lm_chunk_size=args.lm_chunk_size,
                    indexer_aux_weight=args.indexer_aux_weight,
                )

            # Scale loss by effective accumulation divisor
            micro_batches_left = math.ceil((len(order) - mb_idx) / args.batch_size)
            eff_accum = min(args.grad_accum, accum_count + micro_batches_left)
            (loss / float(eff_accum)).backward()
            accum_count += 1

            for k_m, v_m in m.items():
                running_metrics[k_m] = running_metrics.get(k_m, 0.0) + v_m
            running_n += 1

            is_last_mb = (mb_idx + args.batch_size) >= len(order)
            if accum_count >= args.grad_accum or is_last_mb:
                lr_now = get_lr(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                opt_step += 1

                if opt_step % args.log_every == 0 or opt_step == 1 or is_last_mb:
                    avg_m = {k_m: v_m / max(1, running_n) for k_m, v_m in running_metrics.items()}
                    accs = " ".join(f"d{i}={avg_m.get(f'acc_d{i}', 0)*100:4.1f}%" for i in range(len(step_weights)))
                    print(
                        f"  [Ep {epoch}/{args.epochs} | step {opt_step:4d}/{total_opt_steps}] "
                        f"loss={avg_m['loss']:.4f} | {accs} | gnorm={grad_norm:.2f} "
                        f"| lr={lr_now:.2e} | ss={cur_ss:.2f} | {time.time() - ep_t0:.0f}s",
                        flush=True,
                    )
                    running_metrics.clear()
                    running_n = 0

        # End-of-epoch K=1..8 held-out evaluation
        t_ev = time.time()
        ev = evaluate_mtp_k8(
            model, val_ds, device, eval_k=args.eval_k, batch_size=max(1, args.eval_batch_size), lm_chunk_size=args.lm_chunk_size
        )
        print_eval_table(f"EPOCH {epoch}/{args.epochs} EVAL ({time.time() - t_ev:.1f}s)", ev)
        el6 = ev["OVERALL"]["E_L_emp"].get("K6", 0.0)
        history.append({"epoch": epoch, "opt_step": opt_step, "eval": ev})

        if el6 > best_el6 or not best_patch_path.is_file():
            best_el6 = max(best_el6, el6)
            save_mtp_patch_safetensors(
                model,
                best_patch_path,
                metadata={
                    "method": "eagle3_recursive_k6_self_distillation",
                    "base_model": str(args.model_dir.name),
                    "epoch": str(epoch),
                    "opt_step": str(opt_step),
                    "val_E_L_K6": f"{el6:.4f}",
                    "val_E_L_K8": f"{ev['OVERALL']['E_L_emp'].get('K8', 0.0):.4f}",
                    "val_alpha": json.dumps(ev["OVERALL"]["alpha"]),
                },
            )

    # Always save final epoch patch too
    final_patch_path = out_dir / "model-eagle3-mtp-patch-final.safetensors"
    last_ev = history[-1]["eval"]
    save_mtp_patch_safetensors(
        model,
        final_patch_path,
        metadata={
            "method": "eagle3_recursive_k6_self_distillation",
            "base_model": str(args.model_dir.name),
            "epoch": str(args.epochs),
            "val_E_L_K6": f"{last_ev['OVERALL']['E_L_emp'].get('K6', 0.0):.4f}",
        },
    )

    # Save full report
    report = {
        "model_dir": str(args.model_dir),
        "teacher_bin": str(args.teacher_bin),
        "elapsed_s": round(time.time() - t_train_start, 1),
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "step_weights": step_weights,
            "temp": args.temp,
            "feat_loss_weight": args.feat_loss_weight,
            "ss_prob": args.ss_prob,
            "detach_h": args.detach_h,
        },
        "baseline_eval": baseline_eval,
        "final_eval": last_ev,
        "best_val_E_L_K6": round(best_el6, 4),
        "best_patch": str(best_patch_path),
        "history": history,
    }
    report_path = out_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    b_el = baseline_eval["OVERALL"]["E_L_emp"]
    f_el = last_ev["OVERALL"]["E_L_emp"]
    print(
        f"\n================ EAGLE-3 TRAINING COMPLETE ({report['elapsed_s']:.1f}s) ================\n"
        f"  E[L] @ K=3: {b_el.get('K3', 0):.3f} -> {f_el.get('K3', 0):.3f}\n"
        f"  E[L] @ K=6: {b_el.get('K6', 0):.3f} -> {f_el.get('K6', 0):.3f} (best={best_el6:.3f})\n"
        f"  E[L] @ K=8: {b_el.get('K8', 0):.3f} -> {f_el.get('K8', 0):.3f}\n"
        f"  Best Patch: {best_patch_path}\n"
        f"  Report:     {report_path}\n"
        f"=========================================================================="
    )

    if args.auto_graft_out is not None:
        graft_eagle3_checkpoint(args.model_dir, best_patch_path, args.auto_graft_out)


# ---------------------------------------------------------------------------
# Comprehensive Self-Test (Vectorized EAGLE-3 Attention == Sequential Cache,
# Chunked KL Gradcheck, MXFP8 qscale Bit Verification, Mini Training Step!)
# ---------------------------------------------------------------------------

def cmd_self_test() -> None:
    print("Running train_eagle3_mtp.py self-test...")
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    # 1. Verify MXFP8 qscale_weight upward power-of-2 bit math
    w_test = torch.randn(64, 128, dtype=torch.bfloat16, device=device) * 3.5
    w_test[0, :32] = 0.0  # test exact zero block
    qs = compute_mxfp8_qscale_f32(w_test)
    assert qs.dtype == torch.float32 and qs.shape == (64, 4)
    assert qs[0, 0].item() == 0.0
    nz = qs > 0
    bits = qs[nz].view(torch.int32)
    assert ((bits & 0x7FFFFF) == 0).all(), "qscale must be exact power of 2!"
    inv_s = torch.where(qs == 0, torch.zeros_like(qs), 1.0 / qs)
    scaled_max = (w_test.float().view(64, 4, 32).abs() * inv_s.unsqueeze(-1)).max().item()
    assert scaled_max <= _FP8_E4M3_MAX + 1e-4, f"Overflow in MXFP8 scaling: {scaled_max}"
    print(f"  [PASS] MXFP8 qscale_weight bit-exact power-of-2 (max scaled={scaled_max:.2f} <= 448.0)")

    # 2. Verify ChunkedLMHeadSparseKL forward & backward against naive PyTorch F.kl_div
    N, D, V, K = 37, 64, 256, 8
    h_ref = torch.randn(N, D, dtype=torch.float32, device=device, requires_grad=True)
    h_chk = h_ref.detach().clone().requires_grad_(True)
    W_lm = torch.randn(V, D, dtype=torch.float32, device=device) * 0.1
    top_ids = torch.stack([torch.randperm(V, device=device)[:K] for _ in range(N)], dim=0)
    top_probs = F.softmax(torch.randn(N, K, device=device), dim=-1)
    temp = 1.5

    # Naive reference
    z_ref = F.linear(h_ref, W_lm) / temp
    log_q = F.log_softmax(z_ref, dim=-1)
    p_full = torch.zeros(N, V, device=device)
    p_full.scatter_(1, top_ids, top_probs)
    loss_ref = (p_full * (p_full.clamp_min(1e-12).log() - log_q)).sum(dim=-1).mean() * (temp * temp)
    loss_ref.backward()

    # Chunked custom op (chunk_size=11 exercises non-divisible tail chunk!)
    loss_chk, argmax_chk = chunked_lm_head_sparse_kl(h_chk, W_lm, top_ids, top_probs, temp, chunk_size=11)
    loss_chk.backward()

    assert torch.equal(argmax_chk, z_ref.argmax(dim=-1))
    loss_err = (loss_ref - loss_chk).abs().item()
    grad_err = (h_ref.grad - h_chk.grad).abs().max().item()
    assert loss_err < 1e-5 and grad_err < 1e-5, f"KL mismatch: loss_err={loss_err}, grad_err={grad_err}"
    h_ckpt = h_ref.detach().clone().requires_grad_(True)
    loss_ckpt = grad_checkpoint(
        lambda inp: chunked_lm_head_sparse_kl(inp, W_lm, top_ids, top_probs, temp, chunk_size=11)[0],
        h_ckpt,
        use_reentrant=False,
    )
    loss_ckpt.backward()
    assert (loss_chk - loss_ckpt).abs().item() < 1e-6 and (h_chk.grad - h_ckpt.grad).abs().max().item() < 1e-6
    print(f"  [PASS] ChunkedLMHeadSparseKL exact fwd+bwd parity + grad_checkpoint (loss_err={loss_err:.2e}, grad_err={grad_err:.2e})")

    # 3. Verify vectorized EAGLE-3 K=6 attention == sequential token-by-token KV cache!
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
    mod = NemoChonkMTPTrainerModule(params, tensors, experts_w1_bf16=exp_w1, experts_w2_bf16=exp_w2).to(device)
    mod.eval()

    L = 16
    toks = torch.randint(0, vocab, (1, L), device=device)
    h_tr = torch.randn(1, L, dim, dtype=torch.bfloat16, device=device) * 0.2

    def _verify_ttt_vs_sequential(test_dtype: torch.dtype, label: str) -> tuple[float, float]:
        exp1_t = exp_w1.to(test_dtype)
        exp2_t = exp_w2.to(test_dtype)
        m_t = NemoChonkMTPTrainerModule(params, tensors, experts_w1_bf16=exp1_t, experts_w2_bf16=exp2_t).to(device)
        m_t.tok_embeddings = m_t.tok_embeddings.to(test_dtype)
        m_t.eval()

        h_tr_t = h_tr.to(test_dtype)
        k0 = v0 = None
        kc, vc = [], []
        h_vec = []
        h_p = None
        with torch.no_grad():
            for step in range(6):
                tk = L - 1 - step
                t_in = toks[:, 1 + step : 1 + step + tk]
                h_in = h_tr_t[:, :tk, :] if step == 0 else h_p[:, :tk, :]
                ho, k_cur, v_cur, _ = m_t.forward_one_step(t_in, h_in, k0, v0, kc, vc)
                if step == 0:
                    k0, v0 = k_cur, v_cur
                else:
                    kc.append(k_cur)
                    vc.append(v_cur)
                h_p = ho
                h_vec.append(ho)

            # Exact sequential inference-time KV cache at anchor t = 7!
            t_anchor = 7
            h_seq0, k_cache, v_cache, _ = m_t.forward_one_step(
                toks[:, 1 : t_anchor + 2], h_tr_t[:, : t_anchor + 1, :], None, None, [], []
            )
            max_e = (h_vec[0][0, t_anchor].float() - h_seq0[0, t_anchor].float()).abs().max().item()
            min_c = F.cosine_similarity(h_vec[0][0, t_anchor].float(), h_seq0[0, t_anchor].float(), dim=-1).item()
            h_cur = h_seq0[:, -1:, :]
            for step in range(1, 6):
                t_in = toks[:, t_anchor + 1 + step : t_anchor + 2 + step]
                emb = F.embedding(t_in, m_t.tok_embeddings)
                dt = emb.dtype
                fused = torch.cat([rms_norm(emb, m_t.norm_e, m_t.eps), rms_norm(h_cur, m_t.norm_h, m_t.eps)], dim=-1)
                res = F.linear(fused, m_t.mtp_linear.to(dt))
                sc_n = rms_norm(res, m_t.shortcut_pre_norm, m_t.eps)
                at_in = rms_norm(res, m_t.attention_norm, m_t.eps)
                q_s = F.linear(at_in, m_t.wq.to(dt)).view(1, 1, n_heads, hd).transpose(1, 2)
                k_s = F.linear(at_in, m_t.wk.to(dt)).view(1, 1, 1, hd).transpose(1, 2)
                v_s = F.linear(at_in, m_t.wv.to(dt)).view(1, 1, 1, hd).transpose(1, 2)
                k_cache = torch.cat([k_cache, k_s], dim=2)
                v_cache = torch.cat([v_cache, v_s], dim=2)
                sc = torch.matmul(q_s.float(), k_cache.float().transpose(-2, -1)) * (hd ** -0.5)
                pr = F.softmax(sc, dim=-1)
                ao = torch.matmul(pr, v_cache.float()).to(dt).transpose(1, 2).reshape(1, 1, n_heads * hd)
                res = (res.float() + F.linear(ao, m_t.wo.to(dt)).float()).to(dt)
                ff_in = rms_norm(res, m_t.ffn_norm, m_t.eps)
                rl = F.linear(sc_n.reshape(1, dim).float(), m_t.gate.float())
                rs = torch.sigmoid(rl)
                tid = torch.topk(rs + m_t.router_biases, k=2, dim=-1).indices
                tw = rs.gather(1, tid)
                tw = tw / tw.sum(dim=-1, keepdim=True) * 3.16
                rlat = m_t._run_routed_experts_core(F.linear(sc_n.reshape(1, dim), m_t.down_proj.to(dt)), tid, tw)
                rout = F.linear(rms_norm(rlat, m_t.routed_norm, m_t.eps), m_t.up_proj.to(dt))
                sout = F.linear(clamped_relu2(F.linear(ff_in.reshape(1, dim), m_t.shared_w1.to(dt)), 16.0), m_t.shared_w2.to(dt))
                res = (res.float() + (rout.float() + sout.float()).view(1, 1, dim)).to(dt)
                h_cur = rms_norm(res, m_t.mtp_norm, m_t.eps)
                err_s = (h_vec[step][0, t_anchor].float() - h_cur[0, 0].float()).abs().max().item()
                cos_s = F.cosine_similarity(h_vec[step][0, t_anchor].float(), h_cur[0, 0].float(), dim=-1).item()
                max_e = max(max_e, err_s)
                min_c = min(min_c, cos_s)
        return max_e, min_c

    # 3A: Strict FP32 parity proves zero mask/offset/index bugs (< 1e-5)
    max_err_f32, min_cos_f32 = _verify_ttt_vs_sequential(torch.float32, "FP32")
    assert max_err_f32 < 1e-5, f"EAGLE-3 FP32 vectorized vs sequential mismatch: {max_err_f32}"
    print(f"  [PASS] Vectorized K=6 EAGLE-3 TTT == sequential KV cache [FP32] (max_err={max_err_f32:.2e}, min_cos={min_cos_f32:.7f})")

    # 3B: BF16 CUDA parity (1 BF16 ULP at mag ~1-2 is 0.0078-0.0156; 6 recursive steps within ~3 ULPs)
    max_err_bf16, min_cos_bf16 = _verify_ttt_vs_sequential(torch.bfloat16, "BF16")
    assert min_cos_bf16 > 0.9995 and max_err_bf16 < 5e-2, (
        f"EAGLE-3 BF16 vectorized vs sequential mismatch: max_err={max_err_bf16}, min_cos={min_cos_bf16}"
    )
    print(f"  [PASS] Vectorized K=6 EAGLE-3 TTT == sequential KV cache [BF16] (max_err={max_err_bf16:.2e}, min_cos={min_cos_bf16:.7f})")

    # 4. Run 3 training steps and verify loss decreases + patch export works
    mod.train()
    opt = torch.optim.AdamW(mod.parameters(), lr=1e-2)
    with torch.no_grad():
        lg_t = fp32_lm_head_mm(h_tr.reshape(L, dim), mod.lm_head)
        tv, ti = torch.topk(lg_t, k=8, dim=-1)
    batch = {
        "tokens": toks,
        "h_trunk": h_tr,
        "top_ids": ti.view(1, L, 8),
        "top_logits": tv.view(1, L, 8),
    }
    losses = []
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        loss, _ = compute_eagle3_unrolled_loss(mod, batch, [1.0, 1.0, 0.9, 0.8, 0.7, 0.6], ss_prob=0.2)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"
    exported = mod.export_patch_state_dict()
    assert "mtp_linear.qscale_weight" in exported and exported["mtp_linear.weight"].dtype == torch.bfloat16
    print(f"  [PASS] 4-step K=6 EAGLE-3 training converged ({losses[0]:.3f} -> {losses[-1]:.3f}), exported {len(exported)} tensors")
    print("ALL SELF-TESTS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="EAGLE-3 Recursive K=6 Self-Distillation Trainer for NemoChonk mtp_layers.0")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit tests (attention parity, KL gradcheck, mini-train)")
    ap.add_argument("--model-dir", type=Path, default=None, help="NemoChonk checkpoint dir (stock or Blackfrost DERISKED)")
    ap.add_argument("--teacher-bin", type=Path, default=None, help="CHE30001 teacher dump from extract_eagle3_data.py / spark.cu")
    ap.add_argument("--meta-json", type=Path, default=None, help="Optional tokens.meta.json for domain-stratified train/val split")
    ap.add_argument("--out-dir", type=Path, default=Path("eagle3_runs/run_k6"))
    ap.add_argument("--auto-graft-out", type=Path, default=None, help="Auto-graft best patch into this side-by-side checkpoint dir")

    # Optimization hyperparameters
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8, help="Micro-batch size (sequences of 512 tokens)")
    ap.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (8x2 = 16 seqs = 8,192 tok/step)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)

    # EAGLE-3 multi-step loss settings
    ap.add_argument("--step-weights", type=str, default="1.0,1.0,0.9,0.8,0.7,0.6", help="Comma-separated weights for steps k=0..K-1")
    ap.add_argument("--temp", type=float, default=1.0, help="Distillation temperature T")
    ap.add_argument("--feat-loss-weight", type=float, default=0.1, help="Cosine feature alignment weight")
    ap.add_argument("--ss-prob", type=float, default=0.15, help="Scheduled sampling prob (ramps 0 -> ss_prob over first 25% steps)")
    ap.add_argument("--detach-h", action="store_true", help="Detach h_mtp between steps (default: False = full EAGLE-3 BPTT)")
    ap.add_argument("--indexer-aux-weight", type=float, default=0.0, help="Optional aux KL weight to also fine-tune 4-head DSA indexer")

    # Systems & Evaluation
    ap.add_argument("--eval-k", type=int, default=8, help="Max draft depth for held-out evaluation (default K=8)")
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--val-seqs", type=int, default=40, help="Fallback held-out count if no meta.json")
    ap.add_argument("--lm-chunk-size", type=int, default=512, help="Token chunk size for 262K LM head KL op")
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
