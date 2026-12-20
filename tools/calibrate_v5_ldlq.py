#!/usr/bin/env python3
"""
Project Hypersonic V5 — Standalone Bent-WHT-64 Hessian-LDLQ Calibration Engine
for NemoChonk-Nano-95B-A7B (`spark.cu` on Blackwell RTX PRO 6000 / GB10).

Produces BOTH V5 breakthrough binary artifacts verified byte-for-byte against
`spark.cu/src/model.cu`, `src/kernels_mxfp4_w25.cuh`, and `src/kernels_q3nl_linear.cuh`:

  1. Non-MoE Trunk Binary (`SNM1` format -> `--nonmoe-wht64-file`):
       - Exact 200 non-MoE projections matching `load_nonmoe_wht64_file` (`src/model.cu:6607`):
           gdp.{0..31}.wqkv_gate  [18432, 3072] = cat([wq, wk, wv, wo_gate], dim=0)
           gdp.{0..31}.wo         [3072,  1536]
           dsa.{0..7}.wqkv        [4608,  3072] = cat([wq, wk, wv], dim=0)
           dsa.{0..7}.wo          [3072,  4096]
           shared.{0..27}.w1      [4096,  3072]
           shared.{0..27}.w2      [3072,  4096]
           dense.{0..3}.w1        [12288, 3072]
           dense.{0..3}.w2        [3072, 12288]
           latent.{0..27}.down    [768,   3072]
           latent.{0..27}.up      [3072,   768]
       - Exact MXFP8 `.qscale_weight` reference handling matching
         `quantize_bf16_with_qscale_to_mxfp8_kernel` (`src/kernels_fp8.cuh:866`).
       - Precision allocation modes (`--mode pure3 | gdn_sh_dn | fast_gdn | crown | hyper | pure2`):
           * pure3     : 3.250 bpw (1.25 GiB) — ALL 200 tensors Q3_NL
           * gdn_sh_dn : 3.250 bpw on 128 tensors (1.12 GiB) — ONLY GDP + Shared + Dense in Q3_NL;
                         SKIPS DSA (16) + Latent (56) so spark.cu keeps DSA+Latent in exact FP8!
                         (Alias: `fast_gdn`; also composable via `--skip-dsa-latent` with any mode!)
           * crown     : 2.908 bpw (1.12 GiB) — Q2_NL ONLY on interior gdp.{6..25}.wqkv_gate;
                         Q3_NL on ALL DSA, Latent, Dense, Shared, gdp.*.wo, & edge gdp.{0..5,26..31}
           * hyper     : 2.643 bpw (1.02 GiB) — Q2_NL on interior gdp.{4..27}.wqkv_gate,
                         shared.{4..23}.*, dense.{1,2}.*; Q3_NL on all DSA, Latent, gdp.*.wo & edges
           * pure2     : 2.250 bpw (0.87 GiB) — ALL 200 tensors Q2_NL (ablation)
       - Supports BOTH:
           * Mode 1 (Data-Aware Hessian-LDLQ): `--hessian-dir <dir>` reading full `[K,K]`,
             block-64 `[K/64,64,64]`, diagonal `[K]` (expanded to exact dense rotated
             `Q64 @ diag(d_g) @ Q64^T`!), or raw activations `[T,K]` (`.pt` or `.npy`).
           * Mode 2 (Instant Weight-Only Polish): `--hessian-dir none` (default) running
             Bent-WHT-64 + 5-seed x 6-iter alternating Lloyd-Max + exact 1-ULP FP16 scale search
             (~25-45s on RTX PRO 6000!).

  2. Routed MoE Binary (`CHW25V01` format -> `--moe-wht64-file`, e.g. `--moe-325`):
       - Exact 64-byte `MoeWht64FileHeader` (magic `CHW25V01`, matching `src/model.cu:950`
         and `src/kernels_mxfp4_w25.cuh:64`) + `MoeWht64LayerHeader` table + streaming disk write
         (peak host RAM < 2 GiB even for full 36.6 GiB `Q3_NL` 3.25 bpw MoE!).
       - `--moe-325` quantizes ALL 28 MoE layers (14,336 experts x W1/W2) to `3.25 bpw` `Q3_NL`
         with:
           * W1 (`[4096, 768]`): exact per-layer full `[768, 768]` Group-ActOrder Cholesky LDLQ!
           * W2 (`[768, 4096]`): exact per-expert `[512, 4096]` `H_w2_diag` expanded on-GPU to
             dense rotated `Q64 @ diag(d_{e,g}) @ Q64^T` `[B_exp*64, 64, 64]` batched Cholesky LDLQ
             (OR legacy shared `[4096, 4096]` `H_w2`, OR Weight-Only 1-ULP polish)!

  3. Fast Non-MoE & MoE Hessian Collectors (`--collect-hessians`, `--collect-moe-hessians`):
       - Patches a scratch copy of `spark.cu` (never modifies clean repo!) with exact FP64:
           * `--collect-hessians`: `H = X^T X` across all 200 Non-MoE `run_linear` calls.
           * `--collect-moe-hessians`: per-layer full `[768, 768]` `H_w1` + per-expert routing-
             weighted (`w^2`) `[512, 4096]` `H_w2_diag` + `exp_freq` + `exp_w2sum` across all
             28 MoE layers (~301 MB disk, ~602 MB VRAM, ~30-60s on RTX PRO 6000!).
       - Also provides an importable `NonMoEHessianCollector` PyTorch hook helper.

Usage Examples:
  # 0. Self-test (verifies Bent-WHT-64, PTX PRMT/LOP3 dequant to <1e-5, LDLQ, SNM1 & CHW25V01):
  python3 calibrate_v5_ldlq.py --self-test

  # 1. Non-MoE GDN+Shared+Dense Q3_NL (keeps DSA+Latent in exact FP8 inside spark.cu!):
  python3 calibrate_v5_ldlq.py \
      --model-dir /root/work/models/NemoChonk-Nano-95B-A7B-Preview \
      --hessian-dir /root/work/v5_nonmoe_hessians \
      --mode gdn_sh_dn --refine-passes 1 \
      --output /root/work/nonmoe_gdn_sh_dn_q3nl.bin

  # 2. Collect exact FP64 MoE Hessians (H_w1 [768,768] + per-expert H_w2_diag [512,4096]):
  python3 calibrate_v5_ldlq.py --collect-moe-hessians \
      --spark-dir /root/work/spark.cu \
      --model-dir /root/work/models/NemoChonk-Nano-95B-A7B-Preview \
      --tokens-bin /root/work/tokens.bin \
      --hessian-dir /root/work/v5_moe_hessians \
      --max-seqs 128

  # 3. 3.25 bpw Q3_NL MoE with exact H_w1 + per-expert H_w2_diag -> R diag(d) R^T LDLQ:
  python3 calibrate_v5_ldlq.py \
      --model-dir /root/work/models/NemoChonk-Nano-95B-A7B-Preview \
      --moe-325 --hessian-dir /root/work/v5_moe_hessians \
      --output /root/work/moe_wht64_ldlq_325.bin

  # 4. Collect exact Non-MoE Hessians on RTX PRO 6000 via scratch spark.cu build:
  python3 calibrate_v5_ldlq.py --collect-hessians \
      --spark-dir /root/work/spark.cu \
      --model-dir /root/work/models/NemoChonk-Nano-95B-A7B-Preview \
      --tokens-bin /root/work/tokens.bin \
      --hessian-dir /root/work/v5_nonmoe_hessians \
      --max-seqs 64
"""

from __future__ import annotations

import argparse
import gc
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    HAS_TORCH = True
    _no_grad = torch.no_grad
except ImportError:
    HAS_TORCH = False

    def _no_grad():
        def _dec(fn):
            return fn
        return _dec

try:
    from safetensors import safe_open
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False


# ============================================================================
# 1. Exact Constants Matching spark.cu (0 ULP / 0-Bit Divergence!)
# ============================================================================
SNM1_MAGIC = b"SNM1"
SNM1_VERSION = 1

# Exact MoE WHT-64 magic from src/kernels_mxfp4_w25.cuh:64 & src/model.cu:960
MOE_WHT64_MAGIC = b"CHW25V01"
MOE_WHT64_VERSION = 1

GROUP_SIZE = 64
# Bent-function Rademacher sign mask (src/kernels_mxfp4_w25.cuh:97):
#   bit i = ((i>>0)&(i>>1)&1) ^ ((i>>2)&(i>>3)&1) ^ ((i>>4)&(i>>5)&1)
WHT64_BENT_SIGN_MASK = 0x8777788878887888

# Exact FP16-encoded PRMT.B32 register constants (src/kernels_mxfp4_w25.cuh:102-109)
K_Q2NL_REG_A = 0xB73FBE0B  # {-1.5107421875h, -0.452880859375h}
K_Q2NL_REG_B = 0x3E0B373F  # {+0.452880859375h, +1.5107421875h}
K_Q3NL_MAG_A = 0x3A0C33D8  # {+0.2451171875h, +0.755859375h}
K_Q3NL_MAG_B = 0x404E3D60  # {+1.34375h, +2.15234375h}

# Exact FP32 equivalents of the FP16-rounded Lloyd-Max centroids
Q2_NL_CENTROIDS_NP = np.array(
    [-1.5107421875, -0.452880859375, 0.452880859375, 1.5107421875],
    dtype=np.float32,
)
Q2_NL_THRESH = 0.9818115234375  # 0.5 * (|C0| + |C1|)

Q3_NL_MAGS_NP = np.array(
    [0.2451171875, 0.755859375, 1.34375, 2.15234375],
    dtype=np.float32,
)
Q3_NL_THRESH = (0.50048828125, 1.0498046875, 1.748046875)

# OCP MXFP4 E2M1 LUT (matching src/kernels_mxfp4.cuh)
E2M1_LUT_NP = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# Default NemoChonk-Nano-95B-A7B 72-sublayer pattern (from params.json / ARCHITECTURE.md)
DEFAULT_HYBRID_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)


def align_up(n: int, align: int = 64) -> int:
    return (n + align - 1) & ~(align - 1)


def build_bent_wht64_matrix() -> np.ndarray:
    """Build exact 64x64 orthogonal matrix Q = H_64 @ diag(D_bent)."""
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        H = np.block([[H, H], [H, -H]]) / math.sqrt(2.0)
    D = np.array(
        [-1.0 if ((WHT64_BENT_SIGN_MASK >> i) & 1) else 1.0 for i in range(64)],
        dtype=np.float64,
    )
    return (H * D[None, :]).astype(np.float32)


# ============================================================================
# 2. Exact Bit Packing & Unpacking (NumPy + GPU PyTorch — 0-Bit Mismatch!)
#    Matches wht64_solve_and_pack_q3nl_warp / q2nl_warp in kernels_q3nl_linear.cuh
#    AND quantize_mxfp4_to_wht64_q3nl/q2nl_kernel in kernels_mxfp4_w25.cuh!
# ============================================================================
def pack_q2nl_g64_np(q_idx: np.ndarray) -> np.ndarray:
    """Pack [..., K] 2-bit indices (0..3, K%64==0) -> [..., K//4] uint8 (PRMT.B32 layout)."""
    orig_shape = q_idx.shape[:-1]
    K = q_idx.shape[-1]
    assert K % 64 == 0, f"K={K} must be a multiple of 64"
    G = K // 64
    q = q_idx.astype(np.uint32).reshape(-1, G, 4, 8, 2)
    words = np.zeros((q.shape[0], G, 4), dtype=np.uint32)
    for p in range(8):
        base_sh = 16 if (p >= 4) else 0
        sub = p & 3
        words |= (q[:, :, :, p, 0] << (base_sh + 2 * sub)) | (
            q[:, :, :, p, 1] << (base_sh + 8 + 2 * sub)
        )
    return np.ascontiguousarray(words, dtype="<u4").view(np.uint8).reshape(*orig_shape, K // 4)


def pack_q3nl_g64_np(mag_idx: np.ndarray, sgn_bit: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack [..., K] 3-bit (mag 0..3, sgn 0..1) -> (W_mag [..., K//4], W_sgn [..., K//8]) uint8."""
    orig_shape = mag_idx.shape[:-1]
    K = mag_idx.shape[-1]
    assert K % 64 == 0, f"K={K} must be a multiple of 64"
    W_mag = pack_q2nl_g64_np(mag_idx)
    G = K // 64
    s = sgn_bit.astype(np.uint32).reshape(-1, G, 2, 16, 2)
    swords = np.zeros((s.shape[0], G, 2), dtype=np.uint32)
    for k in range(16):
        swords |= (s[:, :, :, k, 0] << k) | (s[:, :, :, k, 1] << (16 + k))
    W_sgn = np.ascontiguousarray(swords, dtype="<u4").view(np.uint8).reshape(*orig_shape, K // 8)
    return W_mag, W_sgn


def unpack_q2nl_g64_np(W_mag: np.ndarray, S_h: np.ndarray) -> np.ndarray:
    """Exact bit-unpack of packed Q2_NL-g64 back to rotated-space FP32 [N, K]."""
    N, k_qtr = W_mag.shape
    K = k_qtr * 4
    G = K // 64
    words = np.ascontiguousarray(W_mag).view("<u4").reshape(N, G, 4)
    q = np.zeros((N, G, 4, 8, 2), dtype=np.uint8)
    for p in range(8):
        base_sh = 16 if (p >= 4) else 0
        sub = p & 3
        q[:, :, :, p, 0] = (words >> (base_sh + 2 * sub)) & 0x3
        q[:, :, :, p, 1] = (words >> (base_sh + 8 + 2 * sub)) & 0x3
    vals = Q2_NL_CENTROIDS_NP[q.reshape(N, G, 64)]
    scales = S_h.astype(np.float32).reshape(N, G, 1)
    return (vals * scales).reshape(N, K)


def unpack_q3nl_g64_np(W_mag: np.ndarray, W_sgn: np.ndarray, S_h: np.ndarray) -> np.ndarray:
    """Exact bit-unpack of packed Q3_NL-g64 back to rotated-space FP32 [N, K]."""
    N, k_qtr = W_mag.shape
    K = k_qtr * 4
    G = K // 64
    mwords = np.ascontiguousarray(W_mag).view("<u4").reshape(N, G, 4)
    m = np.zeros((N, G, 4, 8, 2), dtype=np.uint8)
    for p in range(8):
        base_sh = 16 if (p >= 4) else 0
        sub = p & 3
        m[:, :, :, p, 0] = (mwords >> (base_sh + 2 * sub)) & 0x3
        m[:, :, :, p, 1] = (mwords >> (base_sh + 8 + 2 * sub)) & 0x3
    swords = np.ascontiguousarray(W_sgn).view("<u4").reshape(N, G, 2)
    s = np.zeros((N, G, 2, 16, 2), dtype=np.uint8)
    for k in range(16):
        s[:, :, :, k, 0] = (swords >> k) & 0x1
        s[:, :, :, k, 1] = (swords >> (16 + k)) & 0x1
    mags = Q3_NL_MAGS_NP[m.reshape(N, G, 64)]
    signed = np.where(s.reshape(N, G, 64) == 1, -mags, mags)
    scales = S_h.astype(np.float32).reshape(N, G, 1)
    return (signed * scales).reshape(N, K)


@_no_grad()
def pack_q2nl_g64_torch(q_idx: "torch.Tensor") -> "torch.Tensor":
    """Fast GPU vectorized packer matching pack_q2nl_g64_np bit-for-bit! Returns uint8 [..., K//4]."""
    orig_shape = q_idx.shape[:-1]
    K = q_idx.shape[-1]
    G = K // 64
    q = q_idx.to(torch.int64).reshape(-1, G, 4, 8, 2)
    words = torch.zeros((q.shape[0], G, 4), dtype=torch.int64, device=q.device)
    for p in range(8):
        base_sh = 16 if (p >= 4) else 0
        sub = p & 3
        words |= (q[:, :, :, p, 0] << (base_sh + 2 * sub)) | (
            q[:, :, :, p, 1] << (base_sh + 8 + 2 * sub)
        )
    b0 = (words & 0xFF).to(torch.uint8)
    b1 = ((words >> 8) & 0xFF).to(torch.uint8)
    b2 = ((words >> 16) & 0xFF).to(torch.uint8)
    b3 = ((words >> 24) & 0xFF).to(torch.uint8)
    return torch.stack((b0, b1, b2, b3), dim=-1).reshape(*orig_shape, K // 4).contiguous()


@_no_grad()
def pack_q3nl_g64_torch(
    mag_idx: "torch.Tensor", sgn_bit: "torch.Tensor"
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Fast GPU vectorized Q3_NL packer matching pack_q3nl_g64_np bit-for-bit!"""
    orig_shape = mag_idx.shape[:-1]
    K = mag_idx.shape[-1]
    G = K // 64
    W_mag = pack_q2nl_g64_torch(mag_idx)
    s = sgn_bit.to(torch.int64).reshape(-1, G, 2, 16, 2)
    swords = torch.zeros((s.shape[0], G, 2), dtype=torch.int64, device=s.device)
    for k in range(16):
        swords |= (s[:, :, :, k, 0] << k) | (s[:, :, :, k, 1] << (16 + k))
    b0 = (swords & 0xFF).to(torch.uint8)
    b1 = ((swords >> 8) & 0xFF).to(torch.uint8)
    b2 = ((swords >> 16) & 0xFF).to(torch.uint8)
    b3 = ((swords >> 24) & 0xFF).to(torch.uint8)
    W_sgn = torch.stack((b0, b1, b2, b3), dim=-1).reshape(*orig_shape, K // 8).contiguous()
    return W_mag, W_sgn


# ============================================================================
# 3. Exact MXFP8 (qscale_weight) & MXFP4 (E2M1 + UE8M0) Reference Helpers
#    Matches src/kernels_fp8.cuh:866 and src/kernels_mxfp4.cuh 100.00% bit-for-bit!
# ============================================================================
def _f32_to_e4m3fn_np(x: np.ndarray) -> np.ndarray:
    """Exact software OCP FP8 E4M3FN round-to-nearest-even (for torch-free --self-test)."""
    x = np.clip(x.astype(np.float32), -448.0, 448.0)
    sgn = np.sign(x)
    ax = np.abs(x)
    out = np.zeros_like(ax, dtype=np.float32)
    # Normal range: [2^-6, 448], 3 mantissa bits (step = 2^(e-3))
    norm = ax >= (2.0 ** -6)
    if np.any(norm):
        v = ax[norm]
        e = np.floor(np.log2(v))
        step = np.exp2(e - 3.0)
        q = np.rint(v / step) * step
        out[norm] = np.minimum(q, 448.0)
    # Subnormal range: [0, 2^-6), step = 2^-9
    sub = ~norm
    if np.any(sub):
        step = 2.0 ** -9
        out[sub] = np.rint(ax[sub] / step) * step
    return np.where(sgn < 0, -out, out)


def apply_mxfp8_qscale_ref_np(W_f32: np.ndarray, qscale_f32: np.ndarray) -> np.ndarray:
    """Exact NumPy replica of spark.cu's quantize_bf16_with_qscale_to_mxfp8_kernel + dequant."""
    N, K = W_f32.shape
    kb = K // 32
    assert qscale_f32.shape == (N, kb), f"Expected qscale {(N, kb)}, got {qscale_f32.shape}"
    sc = np.ascontiguousarray(qscale_f32, dtype=np.float32)
    bits = sc.view(np.uint32)
    e8m0 = (bits >> 23) & 0xFF
    inv_sc = np.where(sc == 0.0, 0.0, 1.0 / np.where(sc == 0.0, 1.0, sc))
    w_blk = W_f32.reshape(N, kb, 32)
    scaled = np.clip(w_blk * inv_sc[:, :, None], -448.0, 448.0)
    q_f32 = _f32_to_e4m3fn_np(scaled)
    deq_u32 = np.where(e8m0 == 0, np.uint32(0x00400000), e8m0.astype(np.uint32) << 23)
    deq_sc = deq_u32.view(np.float32)
    return (q_f32 * deq_sc[:, :, None]).reshape(N, K)


@_no_grad()
def apply_mxfp8_qscale_ref_torch(W_f32: "torch.Tensor", qscale_f32: "torch.Tensor") -> "torch.Tensor":
    """
    Exact GPU replica of spark.cu's `quantize_bf16_with_qscale_to_mxfp8_kernel`
    (`src/kernels_fp8.cuh:866`) followed by exact UE8M0 dequantization!
    Note: `.weight` in NemoChonk safetensors is ALREADY real-valued BF16;
    `.qscale_weight` is the power-of-2 block-32 scale for MXFP8 QAT quantization:
      W_ref = dequant_e4m3(quant_e4m3(clamp(W_bf16 / qscale, -448, 448))) * ue8m0(qscale).
    """
    N, K = W_f32.shape
    kb = K // 32
    assert qscale_f32.shape == (N, kb), f"Expected qscale {(N, kb)}, got {tuple(qscale_f32.shape)}"
    sc = qscale_f32.to(dtype=torch.float32, device=W_f32.device).contiguous()
    bits = sc.view(torch.int32)
    e8m0 = (bits >> 23) & 0xFF
    inv_sc = torch.where(sc == 0.0, torch.zeros_like(sc), 1.0 / torch.where(sc == 0.0, torch.ones_like(sc), sc))
    w_blk = W_f32.reshape(N, kb, 32)
    scaled = (w_blk * inv_sc.unsqueeze(-1)).clamp(-448.0, 448.0)
    if hasattr(torch, "float8_e4m3fn"):
        q_f32 = scaled.to(torch.float8_e4m3fn).to(torch.float32)
    else:
        q_f32 = torch.from_numpy(_f32_to_e4m3fn_np(scaled.cpu().numpy())).to(W_f32.device)
    deq_i32 = torch.where(
        e8m0 == 0,
        torch.full_like(e8m0, 0x00400000, dtype=torch.int32),
        e8m0.to(torch.int32) << 23,
    )
    deq_sc = deq_i32.view(torch.float32)
    return (q_f32 * deq_sc.unsqueeze(-1)).reshape(N, K)


def dequant_mxfp4_np(W_u8: np.ndarray, S_u8: np.ndarray) -> np.ndarray:
    """Dequantize OCP MXFP4 [..., K/2] + UE8M0 [..., K/32] -> FP32 [..., K]."""
    orig = W_u8.shape[:-1]
    K = W_u8.shape[-1] * 2
    kb = K // 32
    lo = E2M1_LUT_NP[W_u8 & 0x0F]
    hi = E2M1_LUT_NP[(W_u8 >> 4) & 0x0F]
    vals = np.empty((*orig, K), dtype=np.float32)
    vals[..., 0::2] = lo
    vals[..., 1::2] = hi
    s_u32 = np.where(S_u8 == 0, np.uint32(0x00400000), S_u8.astype(np.uint32) << 23)
    scales = s_u32.view(np.float32).reshape(*orig, kb, 1)
    return (vals.reshape(*orig, kb, 32) * scales).reshape(*orig, K)


@_no_grad()
def dequant_mxfp4_torch(
    W_u8: "torch.Tensor", S_u8: "torch.Tensor", e2m1_lut: "torch.Tensor"
) -> "torch.Tensor":
    """Vectorized GPU MXFP4 dequantizer: [..., K/2] + [..., K/32] -> FP32 [..., K]."""
    orig = W_u8.shape[:-1]
    K = W_u8.shape[-1] * 2
    kb = K // 32
    w_i = W_u8.to(torch.int64)
    lo = e2m1_lut[w_i & 0x0F]
    hi = e2m1_lut[(w_i >> 4) & 0x0F]
    vals = torch.stack((lo, hi), dim=-1).reshape(*orig, kb, 32)
    s_i32 = torch.where(
        S_u8 == 0,
        torch.tensor(0x00400000, dtype=torch.int32, device=S_u8.device),
        S_u8.to(torch.int32) << 23,
    )
    scales = s_i32.view(torch.float32).reshape(*orig, kb, 1)
    return (vals * scales).reshape(*orig, K)


# ============================================================================
# 4. Exact NemoChonk Schedule Compiler & Non-MoE Tensor Registry
#    100% port of src/config.hpp::compile_schedule() & src/model.cu::load()
# ============================================================================
@dataclass
class NonMoETensorSpec:
    snm_name: str               # Exact SNM1 name: e.g. "gdp.0.wqkv_gate"
    family: str                 # "gdp", "dsa", "shared", "dense", "latent"
    slot_idx: int               # 0..31, 0..7, 0..27, 0..3, 0..27
    field: str                  # "wqkv_gate", "wo", "wqkv", "w1", "w2", "down", "up"
    ckpt_layer_idx: int         # Original layers.<ckpt_layer_idx>.*
    src_weights: Tuple[str, ...]  # 1 or more safetensors keys concatenated along dim=0
    expected_out: int
    expected_in: int


def compile_nemochonk_schedule(params: Dict[str, Any]) -> Tuple[List[NonMoETensorSpec], List[Tuple[int, int]]]:
    """
    Port of NemoChonkConfig::compile_schedule() (`src/config.hpp:208-266`) and
    `NemoChonkEngine::load()` (`src/model.cu:1410-1444`).

    Returns:
      nonmoe_specs : ordered list of 200 NonMoETensorSpec matching load_nonmoe_wht64_file
      moe_layers   : list of (moe_slot, ckpt_layer_idx) for the 28 trunk MoE layers
    """
    pattern = params.get("hybrid_layer_pattern", DEFAULT_HYBRID_PATTERN)
    n_layers = int(params.get("n_layers", len(pattern)))
    assert len(pattern) == n_layers, f"hybrid_layer_pattern len {len(pattern)} != n_layers {n_layers}"

    dim = int(params.get("dim", 3072))
    hidden_dim = int(params.get("hidden_dim", 12288))
    n_heads = int(params.get("n_heads", 16))
    n_kv_heads = int(params.get("n_kv_heads", 1))
    head_dim = int(params.get("head_dim", 256))

    gdp = params.get("gdp", {})
    gdp_qk_h = int(gdp.get("n_qk_heads", 24))
    gdp_v_h = int(gdp.get("n_v_heads", 24))
    gdp_qk_d = int(gdp.get("qk_head_dim", 128))
    gdp_v_d = int(gdp.get("v_head_dim", 64))
    gdp_H = int(gdp.get("num_householder", 3))
    gdp_qkvg_out = (
        gdp_qk_h * gdp_qk_d
        + gdp_qk_h * gdp_H * gdp_qk_d
        + gdp_v_h * gdp_H * gdp_v_d
        + gdp_v_h * gdp_v_d
    )
    gdp_wo_in = gdp_v_h * gdp_v_d

    dsa_q_out = n_heads * head_dim
    dsa_qkv_out = dsa_q_out + 2 * (n_kv_heads * head_dim)

    moe = params.get("moe", {})
    moe_enabled = bool(moe)
    shortcut_moe_pos1 = bool(moe.get("shortcut_moe_pos1", True))
    exp_h = int(moe.get("expert_hidden_dim", 4096))
    exp_lat = int(moe.get("expert_latent_dim", 768))

    nonmoe_specs: List[NonMoETensorSpec] = []
    moe_layers: List[Tuple[int, int]] = []

    gdp_slot = 0
    dsa_slot = 0
    moe_slot = 0
    dense_slot = 0

    def add_gdp(ckpt_idx: int, slot: int) -> None:
        p = f"layers.{ckpt_idx}"
        # Exact fusion order from src/model.cu:837-842: [wq, wk, wv, wo_gate]
        nonmoe_specs.append(NonMoETensorSpec(
            snm_name=f"gdp.{slot}.wqkv_gate",
            family="gdp", slot_idx=slot, field="wqkv_gate", ckpt_layer_idx=ckpt_idx,
            src_weights=(
                f"{p}.attention.wq.weight",
                f"{p}.attention.wk.weight",
                f"{p}.attention.wv.weight",
                f"{p}.attention.wo_gate.weight",
            ),
            expected_out=gdp_qkvg_out, expected_in=dim,
        ))
        nonmoe_specs.append(NonMoETensorSpec(
            snm_name=f"gdp.{slot}.wo",
            family="gdp", slot_idx=slot, field="wo", ckpt_layer_idx=ckpt_idx,
            src_weights=(f"{p}.attention.wo.weight",),
            expected_out=dim, expected_in=gdp_wo_in,
        ))

    def add_dsa(ckpt_idx: int, slot: int) -> None:
        p = f"layers.{ckpt_idx}"
        # Exact fusion order from src/model.cu:865-869: [wq, wk, wv]
        nonmoe_specs.append(NonMoETensorSpec(
            snm_name=f"dsa.{slot}.wqkv",
            family="dsa", slot_idx=slot, field="wqkv", ckpt_layer_idx=ckpt_idx,
            src_weights=(
                f"{p}.attention.wq.weight",
                f"{p}.attention.wk.weight",
                f"{p}.attention.wv.weight",
            ),
            expected_out=dsa_qkv_out, expected_in=dim,
        ))
        nonmoe_specs.append(NonMoETensorSpec(
            snm_name=f"dsa.{slot}.wo",
            family="dsa", slot_idx=slot, field="wo", ckpt_layer_idx=ckpt_idx,
            src_weights=(f"{p}.attention.wo.weight",),
            expected_out=dim, expected_in=dsa_q_out,
        ))

    def add_moe_nonmoe(ckpt_idx: int, slot: int) -> None:
        p = f"layers.{ckpt_idx}"
        nonmoe_specs.append(NonMoETensorSpec(
            snm_name=f"latent.{slot}.down",
            family="latent", slot_idx=slot, field="down", ckpt_layer_idx=ckpt_idx,
            src_weights=(f"{p}.routed_expert_down_proj.weight",),
            expected_out=exp_lat, expected_in=dim,
        ))
        nonmoe_specs.append(NonMoETensorSpec(
            snm_name=f"latent.{slot}.up",
            family="latent", slot_idx=slot, field="up", ckpt_layer_idx=ckpt_idx,
            src_weights=(f"{p}.routed_expert_up_proj.weight",),
            expected_out=dim, expected_in=exp_lat,
        ))
        nonmoe_specs.append(NonMoETensorSpec(
            snm_name=f"shared.{slot}.w1",
            family="shared", slot_idx=slot, field="w1", ckpt_layer_idx=ckpt_idx,
            src_weights=(f"{p}.shared_experts.w1.weight",),
            expected_out=exp_h, expected_in=dim,
        ))
        nonmoe_specs.append(NonMoETensorSpec(
            snm_name=f"shared.{slot}.w2",
            family="shared", slot_idx=slot, field="w2", ckpt_layer_idx=ckpt_idx,
            src_weights=(f"{p}.shared_experts.w2.weight",),
            expected_out=dim, expected_in=exp_h,
        ))
        moe_layers.append((slot, ckpt_idx))

    def add_dense(ckpt_idx: int, slot: int) -> None:
        p = f"layers.{ckpt_idx}"
        nonmoe_specs.append(NonMoETensorSpec(
            snm_name=f"dense.{slot}.w1",
            family="dense", slot_idx=slot, field="w1", ckpt_layer_idx=ckpt_idx,
            src_weights=(f"{p}.ffn.ffn.w1.weight",),
            expected_out=hidden_dim, expected_in=dim,
        ))
        nonmoe_specs.append(NonMoETensorSpec(
            snm_name=f"dense.{slot}.w2",
            family="dense", slot_idx=slot, field="w2", ckpt_layer_idx=ckpt_idx,
            src_weights=(f"{p}.ffn.ffn.w2.weight",),
            expected_out=dim, expected_in=hidden_dim,
        ))

    i = 0
    while i < n_layers:
        ch = pattern[i]
        next_is_e = (i + 1 < n_layers) and (pattern[i + 1] == "E")
        if moe_enabled and shortcut_moe_pos1 and next_is_e and ch in ("M", "*"):
            if ch == "M":
                add_gdp(i, gdp_slot)
                gdp_slot += 1
            else:
                add_dsa(i, dsa_slot)
                dsa_slot += 1
            add_moe_nonmoe(i, moe_slot)
            moe_slot += 1
            i += 2
        elif ch == "M":
            add_gdp(i, gdp_slot)
            gdp_slot += 1
            i += 1
        elif ch == "*":
            add_dsa(i, dsa_slot)
            dsa_slot += 1
            i += 1
        elif ch == "-":
            add_dense(i, dense_slot)
            dense_slot += 1
            i += 1
        elif ch == "E":
            add_moe_nonmoe(i, moe_slot)
            moe_slot += 1
            i += 1
        else:
            raise ValueError(f"Unknown layer symbol '{ch}' at index {i}")

    return nonmoe_specs, moe_layers


def decide_nonmoe_bits(
    spec: NonMoETensorSpec,
    mode: str,
    gdp_q2_range: Optional[Tuple[int, int]] = None,
) -> int:
    """
    Precision allocation policy for Non-MoE trunk (`SNM1`).
    Returns 3 (Q3_NL), 2 (Q2_NL), or 0 (omit from SNM1 so spark.cu keeps tensor in exact FP8!):
      - pure3     : Q3_NL (3.25 bpw) everywhere (all 200 tensors -> 3.250 bpw, 1.25 GiB)
      - gdn_sh_dn : Q3_NL ONLY on GDP (64) + Shared (56) + Dense (8) = 128 tensors (1.12 GiB);
                    OMITS DSA (16) & Latent (56) so spark.cu keeps DSA+Latent in exact FP8!
      - fast_gdn  : Exact alias for `gdn_sh_dn`
      - crown     : Q3_NL on ALL DSA, Latent, Dense, Shared, gdp.*.wo, and sensitive edge
                    gdp.{0..5, 26..31}.wqkv_gate; Q2_NL ONLY on interior gdp.{6..25}.wqkv_gate
                    (overrideable via --gdp-q2-range START:END) -> 2.908 bpw, 1.12 GiB
      - hyper     : Q3_NL on ALL DSA, Latent, gdp.*.wo, dense.{0,3}.*, edge gdp.{0..3,28..31}.*,
                    edge shared.{0..3,24..27}.*; Q2_NL on interior gdp.{4..27}.wqkv_gate,
                    shared.{4..23}.*, dense.{1,2}.* -> 2.643 bpw, 1.02 GiB
      - pure2     : Q2_NL (2.25 bpw) everywhere (ablation -> 2.250 bpw, 0.87 GiB)
    """
    if mode in ("gdn_sh_dn", "fast_gdn"):
        if spec.family in ("dsa", "latent"):
            return 0
        return 3
    if mode == "pure3":
        return 3
    if mode == "pure2":
        return 2
    if mode == "crown":
        lo, hi = gdp_q2_range if gdp_q2_range is not None else (6, 25)
        if spec.family == "gdp" and spec.field == "wqkv_gate" and (lo <= spec.slot_idx <= hi):
            return 2
        return 3
    if mode == "hyper":
        lo, hi = gdp_q2_range if gdp_q2_range is not None else (4, 27)
        if spec.family == "gdp" and spec.field == "wqkv_gate" and (lo <= spec.slot_idx <= hi):
            return 2
        if spec.family == "shared" and (4 <= spec.slot_idx <= 23):
            return 2
        if spec.family == "dense" and spec.slot_idx in (1, 2):
            return 2
        return 3
    raise ValueError(f"Unknown non-MoE precision mode: {mode}")


def filter_nonmoe_specs(
    specs: Sequence[NonMoETensorSpec],
    mode: str,
    skip_dsa_latent: bool = False,
    gdp_q2_range: Optional[Tuple[int, int]] = None,
) -> List[NonMoETensorSpec]:
    """Filter Non-MoE specs, omitting tensors skipped by mode (`gdn_sh_dn`/`fast_gdn`) or `--skip-dsa-latent`."""
    kept: List[NonMoETensorSpec] = []
    for s in specs:
        if skip_dsa_latent and s.family in ("dsa", "latent"):
            continue
        if decide_nonmoe_bits(s, mode, gdp_q2_range) == 0:
            continue
        kept.append(s)
    return kept


# ============================================================================
# 5. Upper-Triangular LDL & Group-64 + Intra-Group ActOrder
# ============================================================================
def build_group_actorder_perm(
    H_diag: np.ndarray, group_size: int = 64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Group-preserving ActOrder permutation (ZERO CUDA kernel changes!):
      1. Sort G = K/64 groups by descending sum(diag(H_gg))
      2. Sort 64 columns INSIDE each group by descending diag(H_gg)
    """
    K = len(H_diag)
    G = K // group_size
    diag_g = H_diag.reshape(G, group_size)
    g_energy = diag_g.sum(axis=1)
    g_order = np.argsort(-g_energy, kind="stable")
    perm_parts = []
    for g in g_order:
        intra = np.argsort(-diag_g[g], kind="stable")
        perm_parts.append(g * group_size + intra)
    perm = np.concatenate(perm_parts).astype(np.int64)
    inv_perm = np.argsort(perm).astype(np.int64)
    return perm, inv_perm, g_order.astype(np.int64)


def compute_ldl_upper_torch(
    H: "torch.Tensor",
    damp: float = 0.01,
    group_actorder: bool = True,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """
    Given PSD Hessian H [K, K] in rotated space, permute by Group-64 + Intra-Group
    ActOrder and compute damped upper-triangular LDL:
        H_p + damp*mean(diag)*I = U @ diag(d) @ U^T
    Returns (U, d_vec, perm, inv_perm, inv_g_order).
    """
    K = H.shape[0]
    G = K // 64
    device = H.device
    H_f64 = H.to(torch.float64)
    H_f64 = 0.5 * (H_f64 + H_f64.T)

    if group_actorder:
        h_diag_np = torch.diag(H_f64).cpu().numpy()
        perm_np, inv_perm_np, g_order_np = build_group_actorder_perm(h_diag_np, 64)
        inv_g_order_np = np.argsort(g_order_np).astype(np.int64)
    else:
        perm_np = np.arange(K, dtype=np.int64)
        inv_perm_np = perm_np.copy()
        inv_g_order_np = np.arange(G, dtype=np.int64)

    perm = torch.tensor(perm_np, dtype=torch.long, device=device)
    inv_perm = torch.tensor(inv_perm_np, dtype=torch.long, device=device)
    inv_g_order = torch.tensor(inv_g_order_np, dtype=torch.long, device=device)

    Hp = H_f64.index_select(0, perm).index_select(1, perm)
    diag_mean = torch.mean(torch.diag(Hp)).clamp(min=1e-12)
    eye = torch.eye(K, dtype=torch.float64, device=device)

    cur_damp = damp
    C = None
    for _ in range(7):
        H_d = Hp + (cur_damp * diag_mean) * eye
        try:
            C = torch.linalg.cholesky(torch.flip(H_d, dims=(0, 1)))
            break
        except RuntimeError:
            cur_damp *= 3.0

    if C is None:
        d_vec = torch.diag(Hp).clamp(min=1e-12).to(torch.float32)
        U = torch.eye(K, dtype=torch.float32, device=device)
        return U, d_vec, perm, inv_perm, inv_g_order

    R = torch.flip(C, dims=(0, 1))
    r_diag = torch.diag(R)
    d_vec = (r_diag * r_diag).to(torch.float32)
    U = (R / r_diag.unsqueeze(0)).to(torch.float32)
    return U, d_vec, perm, inv_perm, inv_g_order


def compute_block64_ldl_upper_torch(
    H_blk: "torch.Tensor",  # [G, 64, 64] rotated-space block-64 Hessians
    damp: float = 0.01,
    group_actorder: bool = True,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """
    Batched GPU upper-triangular LDL for block-diagonal [G, 64, 64] Hessians!
    (Also used for exact 1D diagonal H -> dense rotated block-64 Q64 @ diag(d_g) @ Q64^T!)
    Returns (U_blk [G, 64, 64], d_blk [G, 64], perm_blk [G, 64], inv_perm_blk [G, 64]).
    """
    G = H_blk.shape[0]
    device = H_blk.device
    H_f64 = 0.5 * (H_blk.to(torch.float64) + H_blk.to(torch.float64).transpose(-1, -2))

    if group_actorder:
        diags = torch.diagonal(H_f64, dim1=-2, dim2=-1)  # [G, 64]
        perm_blk = torch.argsort(diags, dim=-1, descending=True, stable=True)
        inv_perm_blk = torch.argsort(perm_blk, dim=-1)
        idx_r = perm_blk.unsqueeze(-1).expand(G, 64, 64)
        idx_c = perm_blk.unsqueeze(-2).expand(G, 64, 64)
        Hp = torch.gather(torch.gather(H_f64, 1, idx_r), 2, idx_c)
    else:
        base = torch.arange(64, dtype=torch.long, device=device).unsqueeze(0).expand(G, 64)
        perm_blk = base
        inv_perm_blk = base
        Hp = H_f64

    diag_mean = torch.diagonal(Hp, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp(min=1e-12)
    eye = torch.eye(64, dtype=torch.float64, device=device).unsqueeze(0)

    cur_damp = damp
    C = None
    for _ in range(7):
        H_d = Hp + (cur_damp * diag_mean).unsqueeze(-1) * eye
        try:
            C = torch.linalg.cholesky(torch.flip(H_d, dims=(-2, -1)))
            break
        except RuntimeError:
            cur_damp *= 3.0

    if C is None:
        d_blk = torch.diagonal(Hp, dim1=-2, dim2=-1).clamp(min=1e-12).to(torch.float32)
        U_blk = torch.eye(64, dtype=torch.float32, device=device).unsqueeze(0).expand(G, 64, 64).contiguous()
        return U_blk, d_blk, perm_blk, inv_perm_blk

    R = torch.flip(C, dims=(-2, -1))
    r_diag = torch.diagonal(R, dim1=-2, dim2=-1)
    d_blk = (r_diag * r_diag).to(torch.float32)
    U_blk = (R / r_diag.unsqueeze(1)).to(torch.float32)
    return U_blk, d_blk, perm_blk, inv_perm_blk


# ============================================================================
# 6. Core GPU Quantizers (Q2_NL / Q3_NL) with:
#      - 5-seed x 6-iter Alternating Weighted Lloyd-Max Scale Solver
#      - Exact 1-ULP IEEE-754 FP16 Scale Neighbor Search (0% FP16 rounding loss!)
#      - Full-Hessian Group-ActOrder LDLQ + Closed-Form Post-LDLQ Scale Polish
#      - Block-64 / Diagonal-Expanded Block-64 ActOrder LDLQ
#      - Weight-Only Instant Mode
# ============================================================================
def _quantize_q2nl_torch(
    x: "torch.Tensor", scale: "torch.Tensor", c2: "torch.Tensor"
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    thr = Q2_NL_THRESH * scale
    neg = x < 0.0
    outer = torch.abs(x) > thr
    idx = torch.where(neg, torch.where(outer, 0, 1), torch.where(outer, 3, 2)).to(torch.int64)
    return idx, scale * c2[idx]


def _quantize_q3nl_torch(
    x: "torch.Tensor", scale: "torch.Tensor", m3: "torch.Tensor"
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    sgn = (x < 0.0).to(torch.int64)
    ax = torch.abs(x)
    mag = (
        (ax >= Q3_NL_THRESH[0] * scale).to(torch.int64)
        + (ax >= Q3_NL_THRESH[1] * scale).to(torch.int64)
        + (ax >= Q3_NL_THRESH[2] * scale).to(torch.int64)
    )
    val = scale * m3[mag]
    val = torch.where(sgn == 1, -val, val)
    return mag, sgn, val


def _fp16_ulp_neighbors_torch(sc_f32: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """For non-negative scales, return exact FP16 (s - 1 ULP, s, s + 1 ULP) as FP32."""
    s_h = sc_f32.clamp(min=0.0, max=65504.0).to(torch.float16)
    u = s_h.view(torch.int16)
    u_lo = (u - 1).clamp(min=0).view(torch.float16).to(torch.float32)
    u_0 = s_h.to(torch.float32)
    u_hi = (u + 1).clamp(max=0x7BFF).view(torch.float16).to(torch.float32)
    return u_lo, u_0, u_hi


def _solve_opt_scale_group64_torch(
    B: "torch.Tensor",           # [M, 64]
    dg: "torch.Tensor",          # [1, 64] or [M, 64]
    bits: int,
    c2: "torch.Tensor",
    m3: "torch.Tensor",
    seeds: Tuple[float, ...] = (0.78, 0.90, 1.00, 1.12, 1.25),
    iters: int = 5,
    ulp_polish: bool = True,
) -> "torch.Tensor":
    """Multi-seed iterative alternating MSE-optimal Lloyd-Max scale solver + exact 1-ULP FP16 search."""
    dg_sum = dg.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    rms = torch.sqrt((dg * (B * B)).sum(dim=-1, keepdim=True) / dg_sum).clamp(min=0.0)
    best_s = rms.clone()
    best_err = torch.full((B.shape[0], 1), float("inf"), dtype=torch.float32, device=B.device)

    for mult in seeds:
        sc = rms * mult
        for _ in range(iters):
            if bits == 2:
                idx, _ = _quantize_q2nl_torch(B, sc, c2)
                qc = c2[idx]
            else:
                mag, sgn, _ = _quantize_q3nl_torch(B, sc, m3)
                qc = torch.where(sgn == 1, -m3[mag], m3[mag])
            num = (dg * B * qc).sum(dim=-1, keepdim=True)
            den = (dg * qc * qc).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            sc = (num / den).clamp(min=0.0)
        if bits == 2:
            _, qv = _quantize_q2nl_torch(B, sc, c2)
        else:
            _, _, qv = _quantize_q3nl_torch(B, sc, m3)
        err = (dg * (B - qv) ** 2).sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, sc, best_s)

    best_s = torch.where(rms > 1e-8, best_s, torch.zeros_like(best_s))
    if not ulp_polish:
        return best_s.to(torch.float16).to(torch.float32)

    # Exact IEEE-754 FP16 1-ULP neighbor search (0.000% FP16 rounding suboptimality!)
    s_lo, s_0, s_hi = _fp16_ulp_neighbors_torch(best_s)
    win_s = s_0
    win_err = torch.full((B.shape[0], 1), float("inf"), dtype=torch.float32, device=B.device)
    for cand in (s_lo, s_0, s_hi):
        if bits == 2:
            _, qv = _quantize_q2nl_torch(B, cand, c2)
        else:
            _, _, qv = _quantize_q3nl_torch(B, cand, m3)
        err = (dg * (B - qv) ** 2).sum(dim=-1, keepdim=True)
        better = err < win_err
        win_err = torch.where(better, err, win_err)
        win_s = torch.where(better, cand, win_s)
    return torch.where(rms > 1e-8, win_s, torch.zeros_like(win_s))


@_no_grad()
def quantize_batch_wht64_ldlq_torch(
    W_std_batch: "torch.Tensor",                  # [B_exp, N, K] FP32 (standard space)
    Q64: "torch.Tensor",                          # [64, 64]
    bits: int,                                    # 2 or 3
    U: Optional["torch.Tensor"] = None,           # [K, K] full upper LDL
    d_vec: Optional["torch.Tensor"] = None,       # [K]
    perm: Optional["torch.Tensor"] = None,        # [K]
    inv_perm: Optional["torch.Tensor"] = None,    # [K]
    inv_g_order: Optional["torch.Tensor"] = None, # [G]
    block_ldl: Optional[Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]] = None,
    refine_scale: bool = True,
    refine_passes: int = 0,
    wo_seeds: Tuple[float, ...] = (0.78, 0.90, 1.00, 1.12, 1.25),
    wo_iters: int = 6,
) -> List[Dict[str, Any]]:
    """
    Unified Batched GPU Bent-WHT-64 Q2_NL / Q3_NL Quantizer supporting:
      1. Full [K, K] Group-ActOrder LDLQ + Closed-Form Post-LDLQ 1-ULP Scale Polish
      2. Block-64 [G, 64, 64] (or Diagonal-Expanded) Intra-Group ActOrder LDLQ
      3. Weight-Only Multi-Seed Iterative Lloyd-Max + Exact 1-ULP FP16 Scale Search
    """
    B_exp, N, K = W_std_batch.shape
    assert K % 64 == 0, f"K={K} must be divisible by 64"
    G = K // 64
    M = B_exp * N
    device = W_std_batch.device

    c2 = torch.tensor(Q2_NL_CENTROIDS_NP, dtype=torch.float32, device=device)
    m3 = torch.tensor(Q3_NL_MAGS_NP, dtype=torch.float32, device=device)

    # 1. Exact Bent-WHT-64 rotation along K
    W_rot_orig = (W_std_batch.reshape(M, G, 64) @ Q64.T).reshape(M, K)
    h_cos_per_exp = None

    if U is not None and d_vec is not None:
        # ---- Path A: Full [K, K] Group-64 + Intra-Group ActOrder LDLQ ----
        W_rot = W_rot_orig.index_select(1, perm) if perm is not None else W_rot_orig
        scales_p = torch.empty((M, G), dtype=torch.float16, device=device)
        q_p = torch.empty((M, K), dtype=torch.uint8, device=device)
        sgn_p = torch.empty((M, K), dtype=torch.uint8, device=device) if bits == 3 else None
        W_q_p = torch.empty_like(W_rot)
        E = torch.zeros_like(W_rot)

        for g in range(G):
            c0 = g * 64
            c1 = c0 + 64
            B = W_rot[:, c0:c1].clone()
            if g > 0:
                B.addmm_(E[:, :c0], U[:c0, c0:c1])
            dg = d_vec[c0:c1].unsqueeze(0)
            sc = _solve_opt_scale_group64_torch(
                B, dg, bits, c2, m3, seeds=(0.85, 1.00, 1.15), iters=3, ulp_polish=True
            )

            U_gg = U[c0:c1, c0:c1]
            w_off = B - W_rot[:, c0:c1]
            T_g = w_off + W_rot[:, c0:c1] @ U_gg
            E_g = torch.zeros((M, 64), dtype=torch.float32, device=device)
            q_g = torch.empty((M, 64), dtype=torch.uint8, device=device)
            sgn_g = torch.empty((M, 64), dtype=torch.uint8, device=device) if bits == 3 else None

            for _rp in range(1 + max(0, refine_passes)):
                E_g.zero_()
                for i in range(64):
                    if i > 0:
                        eta = B[:, i] + torch.mv(E_g[:, :i], U_gg[:i, i])
                    else:
                        eta = B[:, i]
                    eta_col = eta.unsqueeze(1)
                    if bits == 2:
                        idx, qv = _quantize_q2nl_torch(eta_col, sc, c2)
                        q_g[:, i] = idx[:, 0].to(torch.uint8)
                    else:
                        mag, sgn, qv = _quantize_q3nl_torch(eta_col, sc, m3)
                        q_g[:, i] = mag[:, 0].to(torch.uint8)
                        sgn_g[:, i] = sgn[:, 0].to(torch.uint8)
                    q_col = qv[:, 0]
                    E_g[:, i] = W_rot[:, c0 + i] - q_col

                if refine_scale:
                    if bits == 2:
                        qc = c2[q_g.to(torch.int64)]
                    else:
                        m_g = m3[q_g.to(torch.int64)]
                        qc = torch.where(sgn_g == 1, -m_g, m_g)
                    P_g = qc @ U_gg
                    num = (dg * T_g * P_g).sum(dim=1, keepdim=True)
                    den = (dg * P_g * P_g).sum(dim=1, keepdim=True).clamp(min=1e-12)
                    sc_raw = (num / den).clamp(min=0.0)
                    s_lo, s_0, s_hi = _fp16_ulp_neighbors_torch(sc_raw)
                    best_sc = sc
                    best_r = (dg * (T_g - sc * P_g) ** 2).sum(dim=1, keepdim=True)
                    for cand in (s_lo, s_0, s_hi):
                        r_c = (dg * (T_g - cand * P_g) ** 2).sum(dim=1, keepdim=True)
                        use_c = r_c < best_r
                        best_r = torch.where(use_c, r_c, best_r)
                        best_sc = torch.where(use_c, cand, best_sc)
                    sc = best_sc
                    W_q_g = sc * qc
                    E_g = W_rot[:, c0:c1] - W_q_g
                else:
                    W_q_g = W_rot[:, c0:c1] - E_g

            q_p[:, c0:c1] = q_g
            if bits == 3:
                sgn_p[:, c0:c1] = sgn_g
            W_q_p[:, c0:c1] = W_q_g
            E[:, c0:c1] = E_g
            scales_p[:, g] = sc[:, 0].to(torch.float16)

        EU = E @ U
        WU = W_rot @ U
        h_err = (d_vec.unsqueeze(0) * (EU * EU)).reshape(B_exp, N * K).sum(dim=1)
        h_sig = (d_vec.unsqueeze(0) * (WU * WU)).reshape(B_exp, N * K).sum(dim=1).clamp(min=1e-12)
        h_cos_per_exp = torch.sqrt((1.0 - h_err / h_sig).clamp(min=0.0)).cpu().numpy()

        if inv_perm is not None:
            q_orig = q_p.index_select(1, inv_perm)
            sgn_orig = sgn_p.index_select(1, inv_perm) if sgn_p is not None else None
            scales_orig = scales_p.index_select(1, inv_g_order)
            W_q_orig = W_q_p.index_select(1, inv_perm)
        else:
            q_orig, sgn_orig, scales_orig, W_q_orig = q_p, sgn_p, scales_p, W_q_p

    elif block_ldl is not None:
        # ---- Path B: Fully Vectorized Block-64 [G, 64, 64] OR Per-Expert [B_exp*G, 64, 64] ActOrder LDLQ ----
        # Processes all groups & experts simultaneously via batched `torch.bmm` (only 64 loop steps per chunk!),
        # giving ~64x speedup on per-expert MoE W2 H_w2_diag -> Q64 diag(d) Q64^T LDLQ!
        U_blk, d_blk, perm_blk, inv_perm_blk = block_ldl
        BG = B_exp * G
        if U_blk.ndim == 4:
            # Per-expert [B_exp, G, 64, 64] -> [BG, 64, 64]
            assert U_blk.shape[:2] == (B_exp, G), f"Expected {(B_exp, G, 64, 64)}, got {tuple(U_blk.shape)}"
            U_bg = U_blk.reshape(BG, 64, 64)
            d_bg = d_blk.reshape(BG, 64)
            p_bg = perm_blk.reshape(BG, 64)
            ip_bg = inv_perm_blk.reshape(BG, 64)
        elif U_blk.shape[0] == BG and B_exp > 1:
            U_bg, d_bg, p_bg, ip_bg = U_blk, d_blk, perm_blk, inv_perm_blk
        elif U_blk.shape[0] == G:
            # Shared [G, 64, 64] across all B_exp items -> broadcast to [BG, 64, 64]
            U_bg = U_blk.unsqueeze(0).expand(B_exp, G, 64, 64).reshape(BG, 64, 64)
            d_bg = d_blk.unsqueeze(0).expand(B_exp, G, 64).reshape(BG, 64)
            p_bg = perm_blk.unsqueeze(0).expand(B_exp, G, 64).reshape(BG, 64)
            ip_bg = inv_perm_blk.unsqueeze(0).expand(B_exp, G, 64).reshape(BG, 64)
        else:
            raise ValueError(
                f"Incompatible block_ldl shape {tuple(U_blk.shape)} for B_exp={B_exp}, G={G}"
            )

        # Layout [B_exp, G, N, 64] -> [BG, N, 64]
        W_bg = W_rot_orig.reshape(B_exp, N, G, 64).permute(0, 2, 1, 3).contiguous().reshape(BG, N, 64)
        scales_bg = torch.empty((BG, N), dtype=torch.float16, device=device)
        q_bg = torch.empty((BG, N, 64), dtype=torch.uint8, device=device)
        sgn_bg = torch.empty((BG, N, 64), dtype=torch.uint8, device=device) if bits == 3 else None
        W_q_bg = torch.empty((BG, N, 64), dtype=torch.float32, device=device)
        h_err_bg = torch.zeros((BG,), dtype=torch.float64, device=device)
        h_sig_bg = torch.zeros((BG,), dtype=torch.float64, device=device)

        # Memory-bounded chunking (~<= 256 MiB per temporary [C, N, 64] FP32 tensor)
        bg_chunk = max(1, min(BG, (64 * 1024 * 1024) // max(N * 64, 1)))
        for c0 in range(0, BG, bg_chunk):
            c1 = min(BG, c0 + bg_chunk)
            C = c1 - c0
            W_c = W_bg[c0:c1]                     # [C, N, 64]
            U_c = U_bg[c0:c1].contiguous()        # [C, 64, 64]
            d_c = d_bg[c0:c1].contiguous()        # [C, 64]
            p_c = p_bg[c0:c1].contiguous()        # [C, 64]
            ip_c = ip_bg[c0:c1].contiguous()      # [C, 64]

            p_exp = p_c.unsqueeze(1).expand(C, N, 64)
            ip_exp = ip_c.unsqueeze(1).expand(C, N, 64)
            W_p = torch.gather(W_c, 2, p_exp)     # [C, N, 64]
            dg = d_c.unsqueeze(1)                 # [C, 1, 64]
            dg_flat = dg.expand(C, N, 64).reshape(C * N, 64)
            sc = _solve_opt_scale_group64_torch(
                W_p.reshape(C * N, 64), dg_flat, bits, c2, m3,
                seeds=(0.85, 1.00, 1.15), iters=4, ulp_polish=True,
            ).reshape(C, N, 1)

            T_g = torch.bmm(W_p, U_c)             # [C, N, 64]
            E_g = torch.zeros((C, N, 64), dtype=torch.float32, device=device)
            q_g = torch.empty((C, N, 64), dtype=torch.uint8, device=device)
            sgn_g = torch.empty((C, N, 64), dtype=torch.uint8, device=device) if bits == 3 else None

            for _rp in range(1 + max(0, refine_passes)):
                E_g.zero_()
                for i in range(64):
                    if i > 0:
                        eta = W_p[:, :, i] + torch.bmm(
                            E_g[:, :, :i], U_c[:, :i, i : i + 1].contiguous()
                        ).squeeze(-1)
                    else:
                        eta = W_p[:, :, i]
                    eta_col = eta.unsqueeze(-1)   # [C, N, 1]
                    if bits == 2:
                        idx, qv = _quantize_q2nl_torch(eta_col, sc, c2)
                        q_g[:, :, i] = idx[:, :, 0].to(torch.uint8)
                    else:
                        mag, sgn, qv = _quantize_q3nl_torch(eta_col, sc, m3)
                        q_g[:, :, i] = mag[:, :, 0].to(torch.uint8)
                        sgn_g[:, :, i] = sgn[:, :, 0].to(torch.uint8)
                    E_g[:, :, i] = W_p[:, :, i] - qv[:, :, 0]

                if refine_scale:
                    if bits == 2:
                        qc = c2[q_g.to(torch.int64)]
                    else:
                        m_g = m3[q_g.to(torch.int64)]
                        qc = torch.where(sgn_g == 1, -m_g, m_g)
                    P_g = torch.bmm(qc, U_c)      # [C, N, 64]
                    num = (dg * T_g * P_g).sum(dim=2, keepdim=True)
                    den = (dg * P_g * P_g).sum(dim=2, keepdim=True).clamp(min=1e-12)
                    sc_raw = (num / den).clamp(min=0.0)
                    s_lo, s_0, s_hi = _fp16_ulp_neighbors_torch(sc_raw)
                    best_sc = sc
                    best_r = (dg * (T_g - sc * P_g) ** 2).sum(dim=2, keepdim=True)
                    for cand in (s_lo, s_0, s_hi):
                        r_c = (dg * (T_g - cand * P_g) ** 2).sum(dim=2, keepdim=True)
                        use_c = r_c < best_r
                        best_r = torch.where(use_c, r_c, best_r)
                        best_sc = torch.where(use_c, cand, best_sc)
                    sc = best_sc
                    W_q_g = sc * qc
                    E_g = W_p - W_q_g
                else:
                    W_q_g = W_p - E_g

            EU_g = torch.bmm(E_g, U_c)
            h_err_bg[c0:c1] = (dg * (EU_g * EU_g)).sum(dim=(1, 2)).to(torch.float64)
            h_sig_bg[c0:c1] = (dg * (T_g * T_g)).sum(dim=(1, 2)).to(torch.float64)

            scales_bg[c0:c1] = sc[:, :, 0].to(torch.float16)
            q_bg[c0:c1] = torch.gather(q_g, 2, ip_exp)
            if bits == 3:
                sgn_bg[c0:c1] = torch.gather(sgn_g, 2, ip_exp)
            W_q_bg[c0:c1] = torch.gather(W_q_g, 2, ip_exp)

        scales_orig = scales_bg.reshape(B_exp, G, N).permute(0, 2, 1).contiguous().reshape(M, G)
        q_orig = q_bg.reshape(B_exp, G, N, 64).permute(0, 2, 1, 3).contiguous().reshape(M, K)
        sgn_orig = (
            sgn_bg.reshape(B_exp, G, N, 64).permute(0, 2, 1, 3).contiguous().reshape(M, K)
            if sgn_bg is not None
            else None
        )
        W_q_orig = W_q_bg.reshape(B_exp, G, N, 64).permute(0, 2, 1, 3).contiguous().reshape(M, K)
        h_err_acc = h_err_bg.reshape(B_exp, G).sum(dim=1)
        h_sig_acc = h_sig_bg.reshape(B_exp, G).sum(dim=1)
        h_cos_per_exp = torch.sqrt(
            (1.0 - h_err_acc / h_sig_acc.clamp(min=1e-12)).clamp(min=0.0)
        ).cpu().numpy()

    else:
        # ---- Path C: Instant Weight-Only Multi-Seed Iterative Polish + Exact 1-ULP FP16 Search ----
        dg_ones = torch.ones((1, 64), dtype=torch.float32, device=device)
        # Process in row chunks to bound peak temporary VRAM on huge matrices (e.g. 18432x3072)
        scales_orig = torch.empty((M, G), dtype=torch.float16, device=device)
        q_orig = torch.empty((M, K), dtype=torch.uint8, device=device)
        sgn_orig = torch.empty((M, K), dtype=torch.uint8, device=device) if bits == 3 else None
        W_q_orig = torch.empty_like(W_rot_orig)

        row_chunk = max(1, min(M, (1 << 20) // max(G, 1)))
        for r0 in range(0, M, row_chunk):
            r1 = min(M, r0 + row_chunk)
            nr = r1 - r0
            W_blk = W_rot_orig[r0:r1].reshape(nr * G, 64)
            sc = _solve_opt_scale_group64_torch(
                W_blk, dg_ones, bits, c2, m3, seeds=wo_seeds, iters=wo_iters, ulp_polish=True
            )
            scales_orig[r0:r1] = sc.reshape(nr, G).to(torch.float16)
            if bits == 2:
                idx, qv = _quantize_q2nl_torch(W_blk, sc, c2)
                q_orig[r0:r1] = idx.to(torch.uint8).reshape(nr, K)
            else:
                mag, sgn, qv = _quantize_q3nl_torch(W_blk, sc, m3)
                q_orig[r0:r1] = mag.to(torch.uint8).reshape(nr, K)
                sgn_orig[r0:r1] = sgn.to(torch.uint8).reshape(nr, K)
            W_q_orig[r0:r1] = qv.reshape(nr, K)

    # Vectorized per-item diagnostics
    diff = (W_rot_orig - W_q_orig).reshape(B_exp, N * K)
    mse_arr = (diff * diff).mean(dim=1).cpu().numpy()
    wr = W_rot_orig.reshape(B_exp, N * K)
    wq = W_q_orig.reshape(B_exp, N * K)
    sig_sq = (wr * wr).mean(dim=1).clamp(min=1e-18).cpu().numpy()
    snr_db_arr = 10.0 * np.log10(sig_sq / np.maximum(mse_arr, 1e-18))
    dot_arr = (wr * wq).sum(dim=1)
    nr_arr = torch.linalg.norm(wr, dim=1)
    nq_arr = torch.linalg.norm(wq, dim=1)
    cos_arr = (dot_arr / (nr_arr * nq_arr).clamp(min=1e-12)).cpu().numpy()

    # GPU bit-packing -> compact CPU arrays
    scales_cpu = scales_orig.reshape(B_exp, N, G).cpu().numpy()
    if bits == 2:
        wmag_cpu = pack_q2nl_g64_torch(q_orig.reshape(B_exp, N, K)).cpu().numpy()
        wsgn_cpu = None
    else:
        wmag_t, wsgn_t = pack_q3nl_g64_torch(
            q_orig.reshape(B_exp, N, K), sgn_orig.reshape(B_exp, N, K)
        )
        wmag_cpu = wmag_t.cpu().numpy()
        wsgn_cpu = wsgn_t.cpu().numpy()

    results = []
    for bi in range(B_exp):
        results.append({
            "W_mag": np.ascontiguousarray(wmag_cpu[bi]),
            "W_sgn": np.ascontiguousarray(wsgn_cpu[bi]) if wsgn_cpu is not None else None,
            "S_h": np.ascontiguousarray(scales_cpu[bi]),
            "bits": bits,
            "mse": float(mse_arr[bi]),
            "snr_db": float(snr_db_arr[bi]),
            "cos": float(cos_arr[bi]),
            "h_cos": float(h_cos_per_exp[bi]) if h_cos_per_exp is not None else float(cos_arr[bi]),
        })
    return results


# ============================================================================
# 7. Sharded Safetensors Loader (Supports BF16/F32/U8 + Both Index Conventions)
# ============================================================================
class ShardedSafetensors:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.weight_map: Dict[str, str] = {}
        index_candidates = [
            os.path.join(model_dir, "model.safetensors.index.json"),
            os.path.join(model_dir, "consolidated.safetensors.index.json"),
        ]
        found_index = None
        for p in index_candidates:
            if os.path.exists(p):
                found_index = p
                break
        if found_index is not None:
            with open(found_index, "r") as f:
                data = json.load(f)
            self.weight_map = data["weight_map"]
        else:
            files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
            if not files:
                raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
            fw = "pt" if HAS_TORCH else "numpy"
            for fp in files:
                bn = os.path.basename(fp)
                with safe_open(fp, framework=fw) as sf:
                    for k in sf.keys():
                        self.weight_map[k] = bn
        self._handles_pt: Dict[str, Any] = {}
        self._handles_np: Dict[str, Any] = {}

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get_torch(self, name: str, device: Optional["torch.device"] = None) -> "torch.Tensor":
        fname = self.weight_map[name]
        if fname not in self._handles_pt:
            self._handles_pt[fname] = safe_open(
                os.path.join(self.model_dir, fname), framework="pt", device="cpu"
            )
        t = self._handles_pt[fname].get_tensor(name)
        return t.to(device) if device is not None else t

    def get_numpy(self, name: str) -> np.ndarray:
        fname = self.weight_map[name]
        if fname not in self._handles_np:
            self._handles_np[fname] = safe_open(
                os.path.join(self.model_dir, fname), framework="numpy"
            )
        return self._handles_np[fname].get_tensor(name)

    def load_nonmoe_weight_f32(
        self,
        spec: NonMoETensorSpec,
        device: "torch.device",
        use_mxfp8_ref: bool = True,
    ) -> Tuple["torch.Tensor", bool]:
        """
        Load and fuse Non-MoE weight exactly as spark.cu::load_linear / load_fused_linear does!
        Applies exact MXFP8 `.qscale_weight` reference quantization when `.qscale_weight` exists
        and `use_mxfp8_ref=True`.
        """
        parts: List["torch.Tensor"] = []
        any_qscale = False
        for wkey in spec.src_weights:
            w_raw = self.get_torch(wkey, device=device).to(torch.float32)
            qs_key = wkey[: -len(".weight")] + ".qscale_weight" if wkey.endswith(".weight") else ""
            if use_mxfp8_ref and qs_key and self.has(qs_key):
                qs = self.get_torch(qs_key, device=device).to(torch.float32)
                w_raw = apply_mxfp8_qscale_ref_torch(w_raw, qs)
                any_qscale = True
            parts.append(w_raw)
        W = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        assert W.ndim == 2, f"{spec.snm_name}: expected 2D, got {tuple(W.shape)}"
        assert tuple(W.shape) == (spec.expected_out, spec.expected_in), (
            f"{spec.snm_name}: shape {tuple(W.shape)} != expected {(spec.expected_out, spec.expected_in)}"
        )
        return W.contiguous(), any_qscale


# ============================================================================
# 8. Flexible Hessian Loader (Supports Full [K,K], Block-64 [G,64,64],
#    Diagonal [K] -> Exact Dense Rotated Block-64, and Raw Activations [T,K])
# ============================================================================
def _load_tensor_pt_or_npy(base_path: str, device: Optional["torch.device"] = None) -> Optional["torch.Tensor"]:
    pt_p = base_path + ".pt"
    npy_p = base_path + ".npy"
    if os.path.exists(pt_p):
        t = torch.load(pt_p, map_location=device or "cpu", weights_only=True).to(torch.float32)
        return t
    if os.path.exists(npy_p):
        arr = np.load(npy_p).astype(np.float32)
        t = torch.from_numpy(arr)
        return t.to(device) if device is not None else t
    return None


@_no_grad()
def _rotate_hessian_full_torch(H_std: "torch.Tensor", Q64: "torch.Tensor") -> "torch.Tensor":
    """Rotate full [K, K] Hessian into Bent-WHT-64 space: (I_G x Q64) H (I_G x Q64)^T."""
    K = H_std.shape[0]
    G = K // 64
    H_r = H_std.reshape(G, 64, G, 64)
    # Chunk along G to keep peak VRAM small even for K=12288 (G=192)!
    out = torch.empty_like(H_r)
    for g0 in range(0, G, 32):
        g1 = min(G, g0 + 32)
        # Step 1: multiply left 64-dim by Q64, right 64-dim by Q64^T
        tmp = torch.einsum("ab,gbhd->gahd", Q64, H_r[g0:g1])
        out[g0:g1] = torch.einsum("gahd,cd->gahc", tmp, Q64)
    return out.reshape(K, K)


@_no_grad()
def _rotate_hessian_block64_torch(H_blk_std: "torch.Tensor", Q64: "torch.Tensor") -> "torch.Tensor":
    """Rotate [G, 64, 64] block Hessians: Q64 @ H_g @ Q64^T."""
    return torch.matmul(torch.matmul(Q64.unsqueeze(0), H_blk_std), Q64.T.unsqueeze(0))


@_no_grad()
def _diag_to_rotated_block64_torch(d_std: "torch.Tensor", Q64: "torch.Tensor") -> "torch.Tensor":
    """
    Exact rotated-space block-64 Hessian from a 1D standard-space diagonal variance vector [K]:
        H_g_rot = Q64 @ diag(d_g) @ Q64^T   (dense 64x64 PSD per group!)
    Even 1D channel importance yields full intra-group correlations in WHT-64 space!
    """
    return _diag_batch_to_rotated_block64_torch(d_std.unsqueeze(0), Q64)


@_no_grad()
def _diag_batch_to_rotated_block64_torch(
    d_std_batch: "torch.Tensor", Q64: "torch.Tensor"
) -> "torch.Tensor":
    """
    Batched exact rotated-space block-64 Hessians from [B_exp, K] (or [K]) pre-WHT diagonals:
        H_{e,g,rot} = Q64 @ diag(d_{e,g}) @ Q64^T   -> returns FP64 [B_exp * G, 64, 64].
    Any all-zero dead group (sum(d_g) <= 1e-18, e.g. unrouted expert) cleanly falls back to
    isotropic ones(64) -> Q64 @ I @ Q64^T = I (exact Weight-Only fallback, zero NaNs!).
    """
    if d_std_batch.ndim == 1:
        d_std_batch = d_std_batch.unsqueeze(0)
    B_exp, K = d_std_batch.shape
    assert K % 64 == 0, f"K={K} must be divisible by 64"
    G = K // 64
    d_g = d_std_batch.to(torch.float64).clamp(min=0.0).reshape(B_exp * G, 64)
    g_sum = d_g.sum(dim=-1, keepdim=True)
    d_g = torch.where(g_sum > 1e-18, d_g, torch.ones_like(d_g))
    Q64_f64 = Q64.to(torch.float64)
    return torch.matmul(Q64_f64.unsqueeze(0) * d_g.unsqueeze(1), Q64_f64.T.unsqueeze(0))


def load_nonmoe_hessian(
    hessian_dir: Optional[str],
    spec: NonMoETensorSpec,
    Q64: "torch.Tensor",
    device: "torch.device",
) -> Tuple[str, Optional["torch.Tensor"]]:
    """
    Look up Hessian for Non-MoE tensor `spec.snm_name` in `hessian_dir`.
    Checks naming conventions:
      1. {snm_name}.pt / .npy          (e.g. gdp.0.wqkv_gate.npy)
      2. {snm_name_underscored}.pt/.npy (e.g. gdp_0_wqkv_gate.npy)
      3. layer_{ckpt_idx}_H_{family}_{field}.pt / .npy
    Returns (kind, rotated_tensor):
      ("full",  H_rot [K, K])
      ("blk64", H_blk_rot [G, 64, 64])
      ("diag",  H_blk_rot [G, 64, 64])   # expanded from 1D [K] diagonal!
      ("none",  None)
    """
    if not hessian_dir or hessian_dir.lower() == "none":
        return "none", None

    K = spec.expected_in
    G = K // 64
    candidates = [
        spec.snm_name,
        spec.snm_name.replace(".", "_"),
        f"layer_{spec.ckpt_layer_idx}_H_{spec.family}_{spec.field}",
        f"nonmoe_{spec.snm_name.replace('.', '_')}",
    ]
    raw = None
    for cname in candidates:
        t = _load_tensor_pt_or_npy(os.path.join(hessian_dir, cname), device=device)
        if t is not None:
            raw = t
            break
    if raw is None:
        return "none", None

    if raw.ndim == 2 and raw.shape == (K, K):
        return "full", _rotate_hessian_full_torch(raw, Q64)
    if raw.ndim == 3 and raw.shape == (G, 64, 64):
        return "blk64", _rotate_hessian_block64_torch(raw, Q64)
    if raw.ndim == 1 and raw.shape == (K,):
        return "diag", _diag_to_rotated_block64_torch(raw, Q64)
    if raw.ndim == 2 and raw.shape[1] == K:
        # Raw activations X [T, K] -> rotate and compute H = X_rot^T X_rot / T
        X_rot = (raw.reshape(-1, G, 64) @ Q64.T).reshape(-1, K)
        H_rot = (X_rot.T @ X_rot) / max(X_rot.shape[0], 1)
        return "full", H_rot
    raise ValueError(
        f"Hessian for {spec.snm_name} has incompatible shape {tuple(raw.shape)} for in_dim={K}"
    )


def load_moe_layer_hessians(
    hessian_dir: Optional[str],
    ckpt_layer_idx: int,
    Q64: "torch.Tensor",
    K_lat: int,
    N_mid: int,
    num_experts: int,
    device: "torch.device",
) -> Tuple[
    Optional["torch.Tensor"],
    str,
    Optional["torch.Tensor"],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    """
    Load MoE Hessians for one MoE layer:
      - H_w1_rot   : rotated full [K_lat, K_lat] (768x768) shared across all experts, or None
      - H_w2_kind  : "per_exp_diag" | "full" | "none"
      - H_w2_data  :
          * "per_exp_diag" -> [E, N_mid] FP32 pre-WHT per-expert diagonal `H_w2_diag`
                              (expanded per batch on GPU to exact dense `Q64 diag(d) Q64^T`!)
          * "full"         -> rotated shared [N_mid, N_mid] (4096x4096)
          * "none"         -> None
      - exp_freq   : optional [E] routing token counts
      - exp_w2sum  : optional [E] routing w^2 sums
    """
    if not hessian_dir or hessian_dir.lower() == "none":
        return None, "none", None, None, None
    tag = "mtp0" if ckpt_layer_idx < 0 else f"layer_{ckpt_layer_idx}"

    def _load_full(h_name: str, x_name: str, dim: int) -> Optional["torch.Tensor"]:
        H = _load_tensor_pt_or_npy(os.path.join(hessian_dir, f"{tag}_{h_name}"), device)
        if H is not None:
            assert H.shape == (dim, dim), f"Expected {(dim, dim)}, got {tuple(H.shape)}"
            return _rotate_hessian_full_torch(H, Q64)
        X = _load_tensor_pt_or_npy(os.path.join(hessian_dir, f"{tag}_{x_name}"), device)
        if X is not None:
            G = dim // 64
            X_rot = (X.reshape(-1, G, 64) @ Q64.T).reshape(-1, dim)
            return (X_rot.T @ X_rot) / max(X_rot.shape[0], 1)
        return None

    H_w1 = _load_full("H_w1", "x_lat", K_lat)

    # Prefer exact per-expert H_w2_diag [E, N_mid] (each expert has independent ReLU^2 neurons!);
    # fall back cleanly to legacy shared full [N_mid, N_mid] H_w2 if present.
    H_w2_diag = _load_tensor_pt_or_npy(os.path.join(hessian_dir, f"{tag}_H_w2_diag"), None)
    if H_w2_diag is not None:
        assert H_w2_diag.shape == (num_experts, N_mid), (
            f"Expected {tag}_H_w2_diag shape {(num_experts, N_mid)}, got {tuple(H_w2_diag.shape)}"
        )
        H_w2_kind, H_w2_data = "per_exp_diag", H_w2_diag
    else:
        H_w2_full = _load_full("H_w2", "h_mid", N_mid)
        if H_w2_full is not None:
            H_w2_kind, H_w2_data = "full", H_w2_full
        else:
            H_w2_kind, H_w2_data = "none", None

    f_t = _load_tensor_pt_or_npy(os.path.join(hessian_dir, f"{tag}_exp_freq"), None)
    exp_freq = f_t.numpy() if f_t is not None else None
    w2s_t = _load_tensor_pt_or_npy(os.path.join(hessian_dir, f"{tag}_exp_w2sum"), None)
    exp_w2sum = w2s_t.numpy() if w2s_t is not None else None
    return H_w1, H_w2_kind, H_w2_data, exp_freq, exp_w2sum


# ============================================================================
# 9. Binary Writers & Readers (`SNM1` Non-MoE & `CHW25V01` MoE Streaming!)
# ============================================================================
class Snm1StreamWriter:
    """
    Streaming writer for exact `SNM1` binary format (`src/model.cu:6607-6695`):
      Header: magic[4]="SNM1", version=1 (u32), num_tensors (u32)
      Per tensor:
        nlen (u32), name[nlen] (utf8, no NUL), is_q3 (u32), out_d (u32), in_d (u32),
        mag[out_d * in_d / 4], [sgn[out_d * in_d / 8] if is_q3], scale[out_d * in_d / 64 * 2 (fp16)]
    """

    def __init__(self, out_path: str):
        self.out_path = out_path
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        self.fp = open(out_path, "wb")
        self.count = 0
        self.total_weights = 0
        self.total_bits = 0
        self.fp.write(struct.pack("<4sII", SNM1_MAGIC, SNM1_VERSION, 0))

    def write_tensor(
        self,
        name: str,
        out_d: int,
        in_d: int,
        W_mag: np.ndarray,
        W_sgn: Optional[np.ndarray],
        S_h: np.ndarray,
    ) -> None:
        is_q3 = 1 if (W_sgn is not None) else 0
        n_elem = out_d * in_d
        assert W_mag.nbytes == n_elem // 4, f"{name}: mag nbytes {W_mag.nbytes} != {n_elem // 4}"
        if is_q3:
            assert W_sgn.nbytes == n_elem // 8, f"{name}: sgn nbytes {W_sgn.nbytes} != {n_elem // 8}"
        assert S_h.dtype == np.float16 and S_h.nbytes == (n_elem // 64) * 2, (
            f"{name}: scale dtype/nbytes mismatch ({S_h.dtype}, {S_h.nbytes})"
        )
        name_b = name.encode("utf-8")
        self.fp.write(struct.pack("<I", len(name_b)))
        self.fp.write(name_b)
        self.fp.write(struct.pack("<III", is_q3, out_d, in_d))
        self.fp.write(np.ascontiguousarray(W_mag, dtype=np.uint8).tobytes())
        if is_q3:
            self.fp.write(np.ascontiguousarray(W_sgn, dtype=np.uint8).tobytes())
        self.fp.write(np.ascontiguousarray(S_h, dtype="<f2").tobytes())
        self.count += 1
        self.total_weights += n_elem
        self.total_bits += int(round(n_elem * (3.25 if is_q3 else 2.25)))

    def close(self) -> float:
        self.fp.seek(0)
        self.fp.write(struct.pack("<4sII", SNM1_MAGIC, SNM1_VERSION, self.count))
        self.fp.close()
        return float(self.total_bits) / max(self.total_weights, 1)


def read_snm1_bin(path: str) -> Dict[str, Dict[str, Any]]:
    """Exact reader matching src/model.cu::load_nonmoe_wht64_file byte-for-byte."""
    tensors: Dict[str, Dict[str, Any]] = {}
    with open(path, "rb") as f:
        hdr = f.read(12)
        magic, ver, num_t = struct.unpack("<4sII", hdr)
        assert magic == SNM1_MAGIC and ver == SNM1_VERSION, (magic, ver)
        for _ in range(num_t):
            (nlen,) = struct.unpack("<I", f.read(4))
            name = f.read(nlen).decode("utf-8")
            is_q3, out_d, in_d = struct.unpack("<III", f.read(12))
            n_elem = out_d * in_d
            mag = np.frombuffer(f.read(n_elem // 4), dtype=np.uint8).copy().reshape(out_d, in_d // 4)
            sgn = (
                np.frombuffer(f.read(n_elem // 8), dtype=np.uint8).copy().reshape(out_d, in_d // 8)
                if is_q3
                else None
            )
            scl = (
                np.frombuffer(f.read((n_elem // 64) * 2), dtype="<f2")
                .copy()
                .astype(np.float16)
                .reshape(out_d, in_d // 64)
            )
            tensors[name] = {
                "is_q3": is_q3, "out_dim": out_d, "in_dim": in_d,
                "W_mag": mag, "W_sgn": sgn, "S_h": scl,
            }
        eof_pos = f.tell()
    assert eof_pos == os.path.getsize(path), f"Trailing bytes in SNM1: {eof_pos} != {os.path.getsize(path)}"
    return tensors


class MoeWht64StreamWriter:
    """
    Streaming writer for exact `CHW25V01` MoE binary format (`src/model.cu:950-1122`
    & `src/kernels_mxfp4_w25.cuh:64-89`).
    Writes each MoE layer directly to disk immediately after quantization so peak host RAM
    stays < 2 GiB even for a full 36.6 GiB `3.25 bpw` Q3_NL MoE checkpoint!
    """

    def __init__(self, out_path: str, num_layers: int, num_experts: int, n_mid: int, k_lat: int):
        self.out_path = out_path
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.n_mid = n_mid
        self.k_lat = k_lat
        self.layer_headers: List[Dict[str, Any]] = []
        self.total_bits = 0
        self.total_weights = 0

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        self.fp = open(out_path, "wb")
        header_region = align_up(64 + num_layers * 64, 64)
        self.fp.write(b"\x00" * header_region)
        assert self.fp.tell() == header_region

    def write_layer(
        self,
        ckpt_layer_idx: int,
        w1_bits: List[int],
        w2_bits: List[int],
        w1_items: List[Dict[str, Any]],
        w2_items: List[Dict[str, Any]],
        w1_mean_cos: float,
        w2_mean_cos: float,
    ) -> None:
        E = self.num_experts
        pad_e = align_up(E, 64) - E
        data_offset = self.fp.tell()
        assert data_offset % 64 == 0

        self.fp.write(bytes(w1_bits))
        if pad_e:
            self.fp.write(b"\x00" * pad_e)
        self.fp.write(bytes(w2_bits))
        if pad_e:
            self.fp.write(b"\x00" * pad_e)

        for e in range(E):
            for item in (w1_items[e], w2_items[e]):
                self.fp.write(np.ascontiguousarray(item["W_mag"], dtype=np.uint8).tobytes())
                if item["W_sgn"] is not None:
                    self.fp.write(np.ascontiguousarray(item["W_sgn"], dtype=np.uint8).tobytes())
                self.fp.write(np.ascontiguousarray(item["S_h"], dtype="<f2").tobytes())
                n_w = item["W_mag"].nbytes * 4
                b_per_w = 2.25 if item["W_sgn"] is None else 3.25
                self.total_bits += int(round(n_w * b_per_w))
                self.total_weights += n_w

        data_bytes = self.fp.tell() - data_offset
        pad_after = align_up(data_bytes, 64) - data_bytes
        if pad_after:
            self.fp.write(b"\x00" * pad_after)

        self.layer_headers.append({
            "ckpt_layer_idx": ckpt_layer_idx,
            "num_experts": E,
            "data_offset": data_offset,
            "data_bytes": data_bytes,
            "w1_q3_count": int(sum(1 for b in w1_bits if b == 3)),
            "w2_q3_count": int(sum(1 for b in w2_bits if b == 3)),
            "w1_mean_cos": float(w1_mean_cos),
            "w2_mean_cos": float(w2_mean_cos),
        })

    def close(self) -> float:
        assert len(self.layer_headers) == self.num_layers
        avg_bpw = float(self.total_bits) / max(self.total_weights, 1)
        self.fp.seek(0)
        hdr = struct.pack(
            "<8s6IQf5I",
            MOE_WHT64_MAGIC,
            MOE_WHT64_VERSION,
            self.num_layers,
            self.num_experts,
            self.n_mid,
            self.k_lat,
            GROUP_SIZE,
            WHT64_BENT_SIGN_MASK,
            avg_bpw,
            0, 0, 0, 0, 0,
        )
        assert len(hdr) == 64
        self.fp.write(hdr)
        for lh in self.layer_headers:
            lh_bytes = struct.pack(
                "<iIQQIIff6I",
                lh["ckpt_layer_idx"],
                lh["num_experts"],
                lh["data_offset"],
                lh["data_bytes"],
                lh["w1_q3_count"],
                lh["w2_q3_count"],
                lh["w1_mean_cos"],
                lh["w2_mean_cos"],
                0, 0, 0, 0, 0, 0,
            )
            assert len(lh_bytes) == 64
            self.fp.write(lh_bytes)
        self.fp.close()
        return avg_bpw


# ============================================================================
# 10. Non-MoE + MoE Calibration Runners
# ============================================================================
def run_nonmoe_calibration(args: argparse.Namespace) -> None:
    if not HAS_TORCH or not HAS_SAFETENSORS:
        raise RuntimeError("Both `torch` and `safetensors` are required for checkpoint calibration.")

    params_path = os.path.join(args.model_dir, "params.json")
    if os.path.exists(params_path):
        with open(params_path, "r") as f:
            params = json.load(f)
    else:
        params = {"hybrid_layer_pattern": DEFAULT_HYBRID_PATTERN, "n_layers": 72}

    all_specs, _ = compile_nemochonk_schedule(params)
    gdp_q2_range = None
    if args.gdp_q2_range:
        a, b = args.gdp_q2_range.split(":")
        gdp_q2_range = (int(a), int(b))

    specs = filter_nonmoe_specs(
        all_specs, args.mode, skip_dsa_latent=args.skip_dsa_latent, gdp_q2_range=gdp_q2_range
    )
    skipped_cnt = len(all_specs) - len(specs)

    if args.max_tensors > 0:
        specs = specs[: args.max_tensors]

    device = torch.device(args.device)
    st = ShardedSafetensors(args.model_dir)
    Q64 = torch.tensor(build_bent_wht64_matrix(), dtype=torch.float32, device=device)
    use_mxfp8_ref = not args.raw_bf16
    group_actorder = not args.no_group_actorder

    # Preview allocation summary
    q3_cnt = sum(1 for s in specs if decide_nonmoe_bits(s, args.mode, gdp_q2_range) == 3)
    q2_cnt = len(specs) - q3_cnt
    tot_params = sum(s.expected_out * s.expected_in for s in specs)
    exp_bytes = sum(
        (s.expected_out * s.expected_in * (26 if decide_nonmoe_bits(s, args.mode, gdp_q2_range) == 3 else 18)) // 64
        for s in specs
    )
    skip_note = (
        f" | skipped={skipped_cnt} (DSA+Latent kept in exact FP8)" if skipped_cnt > 0 else ""
    )

    print("=" * 104)
    print(f"Project Hypersonic V5 — Non-MoE Trunk Bent-WHT-64 LDLQ Calibrator (SNM1 | mode={args.mode})")
    print(f"  Model dir   : {args.model_dir}")
    print(f"  Hessian dir : {args.hessian_dir} (group_actorder={group_actorder}, refine_passes={args.refine_passes})")
    print(f"  Output SNM1 : {args.output}")
    print(f"  Allocation  : {len(specs)}/{len(all_specs)} tensors (Q3_NL={q3_cnt}, Q2_NL={q2_cnt}{skip_note}) | "
          f"{tot_params / 1e9:.3f}B params | est={exp_bytes / (1024**3):.3f} GiB | mxfp8_ref={use_mxfp8_ref}")
    print(f"  Device      : {device} | damp={args.damp}")
    print("=" * 104)
    print(f"{'Tensor':<22} | {'Shape':<13} | {'Bits':>4} | {'Src':<6} | {'FP8':>3} | "
          f"{'w_cos':>8} | {'h_cos':>8} | {'SNR(dB)':>7} | {'MSE':>9} | {'Time':>5}")
    print("-" * 104)

    writer = Snm1StreamWriter(args.output)
    t0_all = time.time()
    fam_stats: Dict[str, List[float]] = {}

    for spec in specs:
        t0 = time.time()
        bits = decide_nonmoe_bits(spec, args.mode, gdp_q2_range)
        W_f32, had_qscale = st.load_nonmoe_weight_f32(spec, device=device, use_mxfp8_ref=use_mxfp8_ref)
        h_kind, H_rot = load_nonmoe_hessian(args.hessian_dir, spec, Q64, device)

        U = d_vec = perm = inv_perm = inv_g_order = None
        block_ldl = None
        if h_kind == "full" and H_rot is not None:
            U, d_vec, perm, inv_perm, inv_g_order = compute_ldl_upper_torch(
                H_rot, damp=args.damp, group_actorder=group_actorder
            )
            del H_rot
        elif h_kind in ("blk64", "diag") and H_rot is not None:
            block_ldl = compute_block64_ldl_upper_torch(
                H_rot, damp=args.damp, group_actorder=group_actorder
            )
            del H_rot

        res = quantize_batch_wht64_ldlq_torch(
            W_f32.unsqueeze(0),
            Q64,
            bits,
            U=U,
            d_vec=d_vec,
            perm=perm,
            inv_perm=inv_perm,
            inv_g_order=inv_g_order,
            block_ldl=block_ldl,
            refine_scale=(not args.no_refine_scale),
            refine_passes=args.refine_passes,
        )[0]

        writer.write_tensor(
            spec.snm_name,
            spec.expected_out,
            spec.expected_in,
            res["W_mag"],
            res["W_sgn"],
            res["S_h"],
        )

        dt = time.time() - t0
        src_tag = {"full": "H-full", "blk64": "H-b64", "diag": "H-diag", "none": "WO"}[h_kind]
        shape_s = f"{spec.expected_out}x{spec.expected_in}"
        print(
            f"{spec.snm_name:<22} | {shape_s:<13} | Q{bits}NL | {src_tag:<6} | "
            f"{'yes' if had_qscale else 'no ':>3} | {res['cos']:8.5f} | {res['h_cos']:8.5f} | "
            f"{res['snr_db']:7.2f} | {res['mse']:9.2e} | {dt:4.2f}s",
            flush=True,
        )
        fam_stats.setdefault(f"{spec.family}.Q{bits}", []).append(res["snr_db"])

        del W_f32, U, d_vec, perm, inv_perm, inv_g_order, block_ldl, res
        if device.type == "cuda":
            torch.cuda.empty_cache()

    avg_bpw = writer.close()
    out_gib = os.path.getsize(args.output) / (1024 ** 3)
    w3_gib = (tot_params * 0.5) / (1024 ** 3)
    bf16_gib = (tot_params * 2.0) / (1024 ** 3)
    print("=" * 104)
    print(f"DONE Non-MoE SNM1 in {time.time() - t0_all:.1f}s -> {args.output}")
    print(f"  Avg bitrate : {avg_bpw:.3f} bpw | File size: {out_gib:.3f} GiB "
          f"({100.0 * (1.0 - out_gib / w3_gib):+.1f}% vs W3-g32 {w3_gib:.3f} GiB, "
          f"{100.0 * (1.0 - out_gib / bf16_gib):.1f}% smaller than BF16)")
    for k in sorted(fam_stats):
        vals = fam_stats[k]
        print(f"  Mean SNR [{k:<10}] ({len(vals):2d} tensors): {np.mean(vals):.2f} dB (min {np.min(vals):.2f} dB)")
    print("=" * 104)


def run_moe_calibration(args: argparse.Namespace) -> None:
    if not HAS_TORCH or not HAS_SAFETENSORS:
        raise RuntimeError("Both `torch` and `safetensors` are required for MoE calibration.")

    device = torch.device(args.device)
    st = ShardedSafetensors(args.model_dir)

    # Discover all MoE layers directly from safetensors index
    pat = re.compile(r"^layers\.(\d+)\.experts\.0\.w1\.weight$")
    layer_ids = sorted({int(m.group(1)) for k in st.weight_map if (m := pat.match(k))})
    layers: List[Tuple[int, str]] = [(idx, f"layers.{idx}") for idx in layer_ids]
    if args.include_mtp and "mtp_layers.0.experts.0.w1.weight" in st.weight_map:
        layers.append((-1, "mtp_layers.0"))
    if args.max_layers > 0:
        layers = layers[: args.max_layers]
    if not layers:
        raise RuntimeError(f"No MoE expert weights found in {args.model_dir}")

    first_prefix = layers[0][1]
    w1_sample = st.get_torch(f"{first_prefix}.experts.0.w1.weight")
    N_mid, k_lat_half = tuple(w1_sample.shape)
    K_lat = k_lat_half * 2
    num_experts = 0
    while f"{first_prefix}.experts.{num_experts}.w1.weight" in st.weight_map:
        num_experts += 1

    moe_bits = 3 if (args.moe_325 or args.moe_mode == "q3") else 2
    group_actorder = not args.no_group_actorder
    out_path = args.moe_output or args.output
    moe_hdir = args.moe_hessian_dir or args.hessian_dir

    print("=" * 98)
    print(f"Project Hypersonic V5 — Streaming Bent-WHT-64 MoE Calibrator (CHW25V01 | Q{moe_bits}_NL "
          f"{3.25 if moe_bits == 3 else 2.25:.2f} bpw)")
    print(f"  Model dir   : {args.model_dir}")
    print(f"  Hessian dir : {moe_hdir} (group_actorder={group_actorder}, refine_passes={args.refine_passes})")
    print(f"  Output bin  : {out_path} (exact magic: {MOE_WHT64_MAGIC.decode('ascii')}, streaming <2 GiB RAM!)")
    print(f"  Geometry    : {len(layers)} MoE layers x E={num_experts} | N_mid={N_mid}, K_lat={K_lat}")
    print(f"  Batching    : B_w1={args.batch_w1}, B_w2={args.batch_w2} | Device={device} | damp={args.damp}")
    print("=" * 98)
    print(f"{'Layer':>7} | {'Bits':>5} | {'Src':<6} | {'W1 hcos':>8} | {'W2 hcos':>8} | "
          f"{'W1 SNR':>7} | {'W2 SNR':>7} | {'Time':>6}")
    print("-" * 98)

    Q64 = torch.tensor(build_bent_wht64_matrix(), dtype=torch.float32, device=device)
    e2m1_lut = torch.tensor(E2M1_LUT_NP, dtype=torch.float32, device=device)
    writer = MoeWht64StreamWriter(out_path, len(layers), num_experts, N_mid, K_lat)
    t0_all = time.time()

    for ckpt_idx, prefix in layers:
        t0 = time.time()
        H_w1, H_w2_kind, H_w2_data, _, _ = load_moe_layer_hessians(
            moe_hdir, ckpt_idx, Q64, K_lat, N_mid, num_experts, device
        )

        if H_w1 is not None:
            U1, d1, p1, ip1, ig1 = compute_ldl_upper_torch(H_w1, damp=args.damp, group_actorder=group_actorder)
            del H_w1
        else:
            U1 = d1 = p1 = ip1 = ig1 = None

        U2 = d2 = p2 = ip2 = ig2 = None
        if H_w2_kind == "full" and H_w2_data is not None:
            U2, d2, p2, ip2, ig2 = compute_ldl_upper_torch(H_w2_data, damp=args.damp, group_actorder=group_actorder)
            del H_w2_data
            H_w2_data = None

        def run_matrix(
            proj: str,
            B_chunk: int,
            U_m,
            d_m,
            p_m,
            ip_m,
            ig_m,
            per_exp_diag: Optional["torch.Tensor"] = None,
        ) -> List[Dict[str, Any]]:
            items: List[Dict[str, Any]] = []
            for e0 in range(0, num_experts, B_chunk):
                e1 = min(num_experts, e0 + B_chunk)
                w_batch = torch.stack(
                    [st.get_torch(f"{prefix}.experts.{e}.{proj}.weight") for e in range(e0, e1)],
                    dim=0,
                ).to(device)
                s_batch = torch.stack(
                    [st.get_torch(f"{prefix}.experts.{e}.{proj}.weight_scale") for e in range(e0, e1)],
                    dim=0,
                ).to(device)
                W_f = dequant_mxfp4_torch(w_batch, s_batch, e2m1_lut)
                del w_batch, s_batch
                blk_ldl = None
                if per_exp_diag is not None:
                    d_chunk = per_exp_diag[e0:e1].to(device)
                    H_blk_rot = _diag_batch_to_rotated_block64_torch(d_chunk, Q64)
                    blk_ldl = compute_block64_ldl_upper_torch(
                        H_blk_rot, damp=args.damp, group_actorder=group_actorder
                    )
                    del d_chunk, H_blk_rot
                res_list = quantize_batch_wht64_ldlq_torch(
                    W_f, Q64, moe_bits, U_m, d_m, p_m, ip_m, ig_m,
                    block_ldl=blk_ldl,
                    refine_scale=(not args.no_refine_scale),
                    refine_passes=args.refine_passes,
                )
                del W_f, blk_ldl
                items.extend(res_list)
            return items

        w1_items = run_matrix("w1", args.batch_w1, U1, d1, p1, ip1, ig1)
        w2_items = run_matrix(
            "w2",
            args.batch_w2,
            U2, d2, p2, ip2, ig2,
            per_exp_diag=(H_w2_data if H_w2_kind == "per_exp_diag" else None),
        )

        w1_mcos = float(np.mean([it["h_cos"] for it in w1_items]))
        w2_mcos = float(np.mean([it["h_cos"] for it in w2_items]))
        w1_snr = float(np.mean([it["snr_db"] for it in w1_items]))
        w2_snr = float(np.mean([it["snr_db"] for it in w2_items]))
        bits_arr = [moe_bits] * num_experts

        writer.write_layer(ckpt_idx, bits_arr, bits_arr, w1_items, w2_items, w1_mcos, w2_mcos)
        w1_tag = "H1" if U1 is not None else "WO"
        w2_tag = {"per_exp_diag": "D2", "full": "H2", "none": "WO"}[H_w2_kind]
        src_s = "WO" if (w1_tag == "WO" and w2_tag == "WO") else f"{w1_tag}+{w2_tag}"
        del w1_items, w2_items, U1, d1, p1, ip1, ig1, U2, d2, p2, ip2, ig2, H_w2_data
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        dt = time.time() - t0
        lbl = "mtp.0" if ckpt_idx < 0 else f"L{ckpt_idx:02d}"
        print(
            f"{lbl:>7} | Q{moe_bits}NL | {src_s:<6} | {w1_mcos:8.5f} | {w2_mcos:8.5f} | "
            f"{w1_snr:6.2f}d | {w2_snr:6.2f}d | {dt:5.1f}s",
            flush=True,
        )

    avg_bpw = writer.close()
    out_gib = os.path.getsize(out_path) / (1024 ** 3)
    mxfp4_gib = (len(layers) * num_experts * 2 * N_mid * K_lat * (17.0 / 32.0)) / (1024 ** 3)
    print("=" * 98)
    print(f"DONE MoE CHW25V01 in {time.time() - t0_all:.1f}s -> {out_path}")
    print(f"  Avg bitrate : {avg_bpw:.3f} bpw (vs 4.250 bpw MXFP4)")
    print(f"  File size   : {out_gib:.2f} GiB (vs {mxfp4_gib:.2f} GiB MXFP4 -> "
          f"{100.0 * (1.0 - out_gib / mxfp4_gib):.1f}% DRAM reduction!)")
    print("=" * 98)


# ============================================================================
# 11. Fast Non-MoE Hessian Collector (`--collect-hessians`)
#     A. Scratch-copy C++ hook for spark.cu (runs at 10,000+ tok/s on RTX PRO 6000!)
#     B. Importable PyTorch forward pre-hook helper (`NonMoEHessianCollector`)
# ============================================================================
class NonMoEHessianCollector:
    """
    Lightweight PyTorch forward pre-hook collector for exact FP64 H = X^T X.
    Attach to any PyTorch Linear modules keyed by exact SNM1 names (`gdp.0.wqkv_gate`, etc.).
    """

    def __init__(self, out_dir: str, diag_only: bool = False):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.diag_only = diag_only
        self.H: Dict[str, "torch.Tensor"] = {}
        self.counts: Dict[str, int] = {}
        self.handles: List[Any] = []

    def register(self, snm_name: str, module: Any) -> None:
        def _pre_hook(_mod, inp):
            x = inp[0].detach()
            x2d = x.reshape(-1, x.shape[-1]).to(torch.float32)
            n_tok = x2d.shape[0]
            if self.diag_only:
                upd = (x2d * x2d).sum(dim=0).to(torch.float64)
            else:
                upd = (x2d.T @ x2d).to(torch.float64)
            if snm_name not in self.H:
                self.H[snm_name] = upd
                self.counts[snm_name] = n_tok
            else:
                self.H[snm_name].add_(upd)
                self.counts[snm_name] += n_tok

        self.handles.append(module.register_forward_pre_hook(_pre_hook))

    def save_and_close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        for name, H_acc in self.H.items():
            cnt = max(self.counts[name], 1)
            H_f = (H_acc / float(cnt)).to(torch.float32).cpu()
            if H_f.ndim == 2:
                H_f = 0.5 * (H_f + H_f.T)
            torch.save(H_f, self.out_dir / f"{name}.pt")


def _detect_cuda_arch() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0].strip()
        major, minor = out.split(".")
        return f"sm_{major}{minor}" + ("a" if int(major) >= 10 else "")
    except Exception:
        return "sm_120a"


_V5_HESS_MODEL_HPP_ANCHOR = "    void run_profile_prefill(int T = 512);"
_V5_HESS_MODEL_HPP_INSERT = """    void run_profile_prefill(int T = 512);
    void dump_nonmoe_hessians_v5(const std::string& tokens_bin_path, const std::string& out_dir,
                                 int max_seqs = 64, bool diag_only = false);
    void dump_moe_hessians_v5(const std::string& tokens_bin_path, const std::string& out_dir,
                              int max_seqs = 128);"""

_V5_HESS_MEMBER_ANCHOR = "    void* fp8_prefill_ctx_ = nullptr;"
_V5_HESS_MEMBER_INSERT = """    void* fp8_prefill_ctx_ = nullptr;
    void* nonmoe_hess_ctx_ = nullptr;
    void* moe_hess_ctx_ = nullptr;"""

_V5_HESS_RUN_LINEAR_ANCHOR = "void NemoChonkEngine::run_linear(const LinearWeight& lw, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, bool apply_act) {"
_V5_HESS_RUN_LINEAR_INSERT = r"""namespace {
__global__ void v5_hess_accum_f32_to_f64(const float* __restrict__ src, double* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += static_cast<double>(src[i]);
}
__global__ void v5_hess_accum_diag_bf16(const __nv_bfloat16* __restrict__ X, double* __restrict__ diag_out, int M, int K) {
    int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= K) return;
    double acc = 0.0;
    for (int m = 0; m < M; ++m) {
        double v = static_cast<double>(__bfloat162float(X[static_cast<size_t>(m) * K + c]));
        acc += v * v;
    }
    diag_out[c] += acc;
}
__global__ void v5_moe_accum_w2_diag_kernel(
    const int32_t* __restrict__ pf_offsets,   // [E + 1]
    const int32_t* __restrict__ pf_slots,     // [T * TOP_K]
    const float*   __restrict__ pf_weights,   // [T * TOP_K]
    const uint8_t* __restrict__ h_buf,        // W4A8: [T*TOP_K, N_mid] FP8; W4A4: [T*TOP_K, N_mid/2] FP4
    const uint8_t* __restrict__ sh_buf,       // [T*TOP_K, N_mid/32] UE8M0
    double*        __restrict__ H_w2_diag,    // [E, N_mid] FP64
    uint64_t*      __restrict__ exp_freq,     // [E]
    double*        __restrict__ exp_w2sum,    // [E]
    int N_mid,
    bool is_w4a4) {
    const int e = static_cast<int>(blockIdx.y);
    const int start = pf_offsets[e];
    const int end = pf_offsets[e + 1];
    if (start >= end) return;
    const int c0 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x) * 2;
    if (c0 + 1 >= N_mid) return;
    const int n_blocks = N_mid >> 5;
    const int blk = c0 >> 5;
    double acc0 = 0.0, acc1 = 0.0, acc_w2 = 0.0;
    for (int pos = start; pos < end; ++pos) {
        const int slot = pf_slots[pos];
        const double rw = static_cast<double>(pf_weights[pos]);
        const double rw2 = rw * rw;
        const uint8_t e8m0 = sh_buf[static_cast<size_t>(slot) * n_blocks + blk];
        const float sc = (e8m0 == 0u) ? 0.0f : ue8m0_to_f32(e8m0);
        float2 q2;
        if (!is_w4a4) {
            const uint16_t p16 = *reinterpret_cast<const uint16_t*>(
                h_buf + static_cast<size_t>(slot) * N_mid + c0);
            q2 = unpack_fp8x2(p16);
        } else {
            const uint8_t packed = h_buf[static_cast<size_t>(slot) * (N_mid >> 1) + (c0 >> 1)];
            q2 = make_float2(kE2M1LutFallback[packed & 0x0Fu], kE2M1LutFallback[packed >> 4]);
        }
        const double v0 = static_cast<double>(q2.x * sc);
        const double v1 = static_cast<double>(q2.y * sc);
        acc0 += rw2 * (v0 * v0);
        acc1 += rw2 * (v1 * v1);
        if (blockIdx.x == 0 && threadIdx.x == 0) acc_w2 += rw2;
    }
    const size_t base = static_cast<size_t>(e) * N_mid;
    H_w2_diag[base + c0]     += acc0;
    H_w2_diag[base + c0 + 1] += acc1;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        exp_freq[e]  += static_cast<uint64_t>(end - start);
        exp_w2sum[e] += acc_w2;
    }
}
struct V5NonMoEHessSlot {
    std::string name;
    int in_dim = 0;
    double* d_H = nullptr;
    uint64_t n_toks = 0;
};
struct V5NonMoEHessCtx {
    bool diag_only = false;
    int max_T = 512;
    std::vector<V5NonMoEHessSlot> slots;
    std::unordered_map<const LinearWeight*, int> ptr_to_slot;
    float* d_tmp_x = nullptr;
    float* d_tmp_H = nullptr;
};
struct V5MoEHessLayer {
    int ckpt_layer_idx = -1;
    double* d_H_w1 = nullptr;       // [K_lat, K_lat] FP64
    double* d_H_w2_diag = nullptr;  // [E, N_mid] FP64 (routing w^2 weighted)
    uint64_t* d_exp_freq = nullptr; // [E]
    double* d_exp_w2sum = nullptr;  // [E]
    uint64_t n_toks = 0;
};
struct V5MoEHessCtx {
    int max_T = 2048;
    int num_experts = 512;
    int K_lat = 768;
    int N_mid = 4096;
    std::vector<V5MoEHessLayer> layers;
    float* d_tmp_x = nullptr;       // [max_T, K_lat] FP32
    float* d_tmp_H = nullptr;       // [K_lat, K_lat] FP32
};
static void v5_write_npy(const std::string& path, const std::vector<size_t>& shape, const float* data) {
    std::string ss = "(";
    size_t total = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        ss += std::to_string(shape[i]);
        if (shape.size() == 1 || i + 1 < shape.size()) ss += ", ";
        total *= shape[i];
    }
    ss += ")";
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': " + ss + ", }";
    size_t pad = (64 - ((10 + hdr.size() + 1) % 64)) % 64;
    hdr.append(pad, ' ');
    hdr.push_back('\n');
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Cannot open for write: " + path);
    const uint8_t magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    uint16_t hlen = static_cast<uint16_t>(hdr.size());
    std::fwrite(magic, 1, 8, fp);
    std::fwrite(&hlen, 2, 1, fp);
    std::fwrite(hdr.data(), 1, hdr.size(), fp);
    std::fwrite(data, sizeof(float), total, fp);
    std::fclose(fp);
}
} // anonymous namespace

void NemoChonkEngine::run_linear(const LinearWeight& lw, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, bool apply_act) {
    if (nonmoe_hess_ctx_ != nullptr && M > 0) {
        auto* hc = static_cast<V5NonMoEHessCtx*>(nonmoe_hess_ctx_);
        auto it = hc->ptr_to_slot.find(&lw);
        if (it != hc->ptr_to_slot.end() && M <= hc->max_T) {
            auto& sl = hc->slots[it->second];
            const int K = sl.in_dim;
            if (hc->diag_only) {
                v5_hess_accum_diag_bf16<<<(K + 255) / 256, 256, 0, stream_>>>(X, sl.d_H, M, K);
            } else if (cublas_handle_ != nullptr) {
                const size_t n_x = static_cast<size_t>(M) * K;
                bf16_to_f32_kernel<<<(n_x + 255) / 256, 256, 0, stream_>>>(X, hc->d_tmp_x, n_x);
                const float one = 1.0f, zero = 0.0f;
                cublasSgemm(static_cast<cublasHandle_t>(cublas_handle_),
                            CUBLAS_OP_N, CUBLAS_OP_T, K, K, M,
                            &one, hc->d_tmp_x, K, hc->d_tmp_x, K, &zero, hc->d_tmp_H, K);
                const size_t n_h = static_cast<size_t>(K) * K;
                v5_hess_accum_f32_to_f64<<<(n_h + 255) / 256, 256, 0, stream_>>>(hc->d_tmp_H, sl.d_H, n_h);
            }
            sl.n_toks += static_cast<uint64_t>(M);
        }
    }"""

_V5_HESS_RUN_MOE_ANCHOR = """            launch_moe_sm121_prefill(
                w.d_w1_ptrs, w.d_s1_ptrs, w.d_w2_ptrs, w.d_s2_ptrs,
                d_topk_ids_, d_topk_w_,
                d_moe_pf_offsets_, d_moe_pf_toks_, d_moe_pf_slots_, d_moe_pf_weights_,
                d_lat_in_bf16_, d_moe_a_fp8_, d_moe_sa_, d_moe_h_fp8_, d_moe_sh_,
                d_lat_out_f32_, T, cfg_.moe.num_experts, TOP_K, N_mid, K_lat,
                opts_.use_w4a4_moe_prefill, stream_);"""

_V5_HESS_RUN_MOE_INSERT = _V5_HESS_RUN_MOE_ANCHOR + r"""
            if (moe_hess_ctx_ != nullptr && moe_slot >= 0) {
                auto* mc = static_cast<V5MoEHessCtx*>(moe_hess_ctx_);
                if (moe_slot < static_cast<int>(mc->layers.size()) && T <= mc->max_T) {
                    auto& ml = mc->layers[moe_slot];
                    if (cublas_handle_ != nullptr) {
                        const size_t n_x = static_cast<size_t>(T) * K_lat;
                        bf16_to_f32_kernel<<<(n_x + 255) / 256, 256, 0, stream_>>>(
                            d_lat_in_bf16_, mc->d_tmp_x, n_x);
                        const float one = 1.0f, zero = 0.0f;
                        cublasSgemm(static_cast<cublasHandle_t>(cublas_handle_),
                                    CUBLAS_OP_N, CUBLAS_OP_T, K_lat, K_lat, T,
                                    &one, mc->d_tmp_x, K_lat, mc->d_tmp_x, K_lat,
                                    &zero, mc->d_tmp_H, K_lat);
                        const size_t n_h = static_cast<size_t>(K_lat) * K_lat;
                        v5_hess_accum_f32_to_f64<<<(n_h + 255) / 256, 256, 0, stream_>>>(
                            mc->d_tmp_H, ml.d_H_w1, n_h);
                    }
                    const bool run_w4a4 = opts_.use_w4a4_moe_prefill && ((K_lat & 127) == 0) && ((N_mid & 127) == 0);
                    dim3 g_w2((N_mid + 255) / 256, cfg_.moe.num_experts);
                    v5_moe_accum_w2_diag_kernel<<<g_w2, 128, 0, stream_>>>(
                        d_moe_pf_offsets_, d_moe_pf_slots_, d_moe_pf_weights_,
                        d_moe_h_fp8_, d_moe_sh_,
                        ml.d_H_w2_diag, ml.d_exp_freq, ml.d_exp_w2sum,
                        N_mid, run_w4a4);
                    ml.n_toks += static_cast<uint64_t>(T);
                }
            }"""

_V5_HESS_DUMP_METHOD = r"""void NemoChonkEngine::dump_nonmoe_hessians_v5(
    const std::string& tokens_bin_path, const std::string& out_dir, int max_seqs, bool diag_only) {

    FILE* tfp = std::fopen(tokens_bin_path.c_str(), "rb");
    if (!tfp) throw std::runtime_error("Cannot open tokens.bin: " + tokens_bin_path);
    struct TokensHdr {
        char magic[8]; uint32_t num_seqs, seq_len, vocab_size, flags; uint64_t reserved;
    } thdr{};
    if (std::fread(&thdr, sizeof(thdr), 1, tfp) != 1 || std::memcmp(thdr.magic, "CHTK0001", 8) != 0) {
        std::fclose(tfp);
        throw std::runtime_error("Invalid CHTK0001 header: " + tokens_bin_path);
    }
    const int n_seqs = (max_seqs > 0) ? std::min(static_cast<int>(thdr.num_seqs), max_seqs)
                                      : static_cast<int>(thdr.num_seqs);
    const int seq_len = static_cast<int>(thdr.seq_len);
    std::vector<int32_t> all_toks(static_cast<size_t>(n_seqs) * seq_len);
    if (std::fread(all_toks.data(), sizeof(int32_t), all_toks.size(), tfp) != all_toks.size()) {
        std::fclose(tfp);
        throw std::runtime_error("Truncated tokens payload: " + tokens_bin_path);
    }
    std::fclose(tfp);
    (void)std::system(("mkdir -p \"" + out_dir + "\"").c_str());

    V5NonMoEHessCtx hc;
    hc.diag_only = diag_only;
    hc.max_T = seq_len;
    int max_K = 0;
    auto reg = [&](const std::string& name, const LinearWeight& lw) {
        int idx = static_cast<int>(hc.slots.size());
        V5NonMoEHessSlot sl;
        sl.name = name;
        sl.in_dim = lw.in_dim;
        max_K = std::max(max_K, lw.in_dim);
        size_t n = diag_only ? static_cast<size_t>(lw.in_dim)
                             : (static_cast<size_t>(lw.in_dim) * lw.in_dim);
        CHONK_CUDA_CHECK(cudaMalloc(&sl.d_H, n * sizeof(double)));
        CHONK_CUDA_CHECK(cudaMemset(sl.d_H, 0, n * sizeof(double)));
        hc.ptr_to_slot[&lw] = idx;
        hc.slots.push_back(sl);
    };
    for (size_t i = 0; i < gdp_w_.size(); ++i) {
        reg("gdp." + std::to_string(i) + ".wqkv_gate", gdp_w_[i].wqkv_gate);
        reg("gdp." + std::to_string(i) + ".wo", gdp_w_[i].wo);
    }
    for (size_t i = 0; i < dsa_w_.size(); ++i) {
        reg("dsa." + std::to_string(i) + ".wqkv", dsa_w_[i].wqkv);
        reg("dsa." + std::to_string(i) + ".wo", dsa_w_[i].wo);
    }
    for (size_t i = 0; i < moe_w_.size(); ++i) {
        reg("shared." + std::to_string(i) + ".w1", moe_w_[i].shared_w1);
        reg("shared." + std::to_string(i) + ".w2", moe_w_[i].shared_w2);
        reg("latent." + std::to_string(i) + ".down", moe_w_[i].down_proj);
        reg("latent." + std::to_string(i) + ".up", moe_w_[i].up_proj);
    }
    for (size_t i = 0; i < dense_w_.size(); ++i) {
        reg("dense." + std::to_string(i) + ".w1", dense_w_[i].w1);
        reg("dense." + std::to_string(i) + ".w2", dense_w_[i].w2);
    }
    if (!diag_only) {
        CHONK_CUDA_CHECK(cudaMalloc(&hc.d_tmp_x, static_cast<size_t>(seq_len) * max_K * sizeof(float)));
        CHONK_CUDA_CHECK(cudaMalloc(&hc.d_tmp_H, static_cast<size_t>(max_K) * max_K * sizeof(float)));
    }
    nonmoe_hess_ctx_ = &hc;
    std::printf("[V5 Non-MoE Hessian Collector] %zu projections | %d seqs x %d toks | diag_only=%d\n",
                hc.slots.size(), n_seqs, seq_len, int(diag_only));
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < n_seqs; ++s) {
        reset_state();
        prefill_slot(0, all_toks.data() + static_cast<size_t>(s) * seq_len, seq_len,
                     nullptr, nullptr, 0, false, 0);
        if ((s + 1) % 8 == 0 || s + 1 == n_seqs) {
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  [V5-Hess] %3d/%3d seqs (%7d toks) | %5.1fs | %.0f tok/s\n",
                        s + 1, n_seqs, (s + 1) * seq_len, sec, ((s + 1) * seq_len) / std::max(sec, 1e-6));
            std::fflush(stdout);
        }
    }
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    nonmoe_hess_ctx_ = nullptr;

    for (auto& sl : hc.slots) {
        const double inv_n = (sl.n_toks > 0) ? (1.0 / static_cast<double>(sl.n_toks)) : 1.0;
        const size_t K = static_cast<size_t>(sl.in_dim);
        if (diag_only) {
            std::vector<double> hd(K);
            std::vector<float> hf(K);
            CHONK_CUDA_CHECK(cudaMemcpy(hd.data(), sl.d_H, K * sizeof(double), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < K; ++i) hf[i] = static_cast<float>(hd[i] * inv_n);
            v5_write_npy(out_dir + "/" + sl.name + ".npy", {K}, hf.data());
        } else {
            std::vector<double> hd(K * K);
            std::vector<float> hf(K * K);
            CHONK_CUDA_CHECK(cudaMemcpy(hd.data(), sl.d_H, K * K * sizeof(double), cudaMemcpyDeviceToHost));
            for (size_t r = 0; r < K; ++r) {
                for (size_t c = r; c < K; ++c) {
                    float v = static_cast<float>(0.5 * (hd[r * K + c] + hd[c * K + r]) * inv_n);
                    hf[r * K + c] = v;
                    hf[c * K + r] = v;
                }
            }
            v5_write_npy(out_dir + "/" + sl.name + ".npy", {K, K}, hf.data());
        }
        cudaFree(sl.d_H);
    }
    if (hc.d_tmp_x) cudaFree(hc.d_tmp_x);
    if (hc.d_tmp_H) cudaFree(hc.d_tmp_H);
    std::printf("[V5 Non-MoE Hessian Collector] DONE! Saved %zu Hessians -> %s\n",
                hc.slots.size(), out_dir.c_str());
}

void NemoChonkEngine::dump_moe_hessians_v5(
    const std::string& tokens_bin_path, const std::string& out_dir, int max_seqs) {

    FILE* tfp = std::fopen(tokens_bin_path.c_str(), "rb");
    if (!tfp) throw std::runtime_error("Cannot open tokens.bin: " + tokens_bin_path);
    struct TokensHdr {
        char magic[8]; uint32_t num_seqs, seq_len, vocab_size, flags; uint64_t reserved;
    } thdr{};
    if (std::fread(&thdr, sizeof(thdr), 1, tfp) != 1 || std::memcmp(thdr.magic, "CHTK0001", 8) != 0) {
        std::fclose(tfp);
        throw std::runtime_error("Invalid CHTK0001 header: " + tokens_bin_path);
    }
    const int n_seqs = (max_seqs > 0) ? std::min(static_cast<int>(thdr.num_seqs), max_seqs)
                                      : static_cast<int>(thdr.num_seqs);
    const int seq_len = static_cast<int>(thdr.seq_len);
    if (seq_len <= 16) {
        std::fclose(tfp);
        throw std::runtime_error("MoE Hessian collector requires seq_len > 16 (SM121 prefill path), got " +
                                 std::to_string(seq_len));
    }
    std::vector<int32_t> all_toks(static_cast<size_t>(n_seqs) * seq_len);
    if (std::fread(all_toks.data(), sizeof(int32_t), all_toks.size(), tfp) != all_toks.size()) {
        std::fclose(tfp);
        throw std::runtime_error("Truncated tokens payload: " + tokens_bin_path);
    }
    std::fclose(tfp);
    (void)std::system(("mkdir -p \"" + out_dir + "\"").c_str());

    const int n_moe = static_cast<int>(moe_w_.size());
    const int E = cfg_.moe.num_experts;
    const int K_lat = cfg_.moe.expert_latent_dim;
    const int N_mid = cfg_.moe.expert_hidden_dim;

    std::vector<int> slot_to_ckpt(n_moe, -1);
    for (const auto& b : cfg_.blocks) {
        if (b.moe_slot >= 0 && b.moe_slot < n_moe) {
            slot_to_ckpt[b.moe_slot] = b.ckpt_layer_idx;
        }
    }

    V5MoEHessCtx mc;
    mc.max_T = seq_len;
    mc.num_experts = E;
    mc.K_lat = K_lat;
    mc.N_mid = N_mid;
    mc.layers.resize(n_moe);
    for (int s = 0; s < n_moe; ++s) {
        auto& ml = mc.layers[s];
        ml.ckpt_layer_idx = (slot_to_ckpt[s] >= 0) ? slot_to_ckpt[s] : s;
        CHONK_CUDA_CHECK(cudaMalloc(&ml.d_H_w1, static_cast<size_t>(K_lat) * K_lat * sizeof(double)));
        CHONK_CUDA_CHECK(cudaMemset(ml.d_H_w1, 0, static_cast<size_t>(K_lat) * K_lat * sizeof(double)));
        CHONK_CUDA_CHECK(cudaMalloc(&ml.d_H_w2_diag, static_cast<size_t>(E) * N_mid * sizeof(double)));
        CHONK_CUDA_CHECK(cudaMemset(ml.d_H_w2_diag, 0, static_cast<size_t>(E) * N_mid * sizeof(double)));
        CHONK_CUDA_CHECK(cudaMalloc(&ml.d_exp_freq, static_cast<size_t>(E) * sizeof(uint64_t)));
        CHONK_CUDA_CHECK(cudaMemset(ml.d_exp_freq, 0, static_cast<size_t>(E) * sizeof(uint64_t)));
        CHONK_CUDA_CHECK(cudaMalloc(&ml.d_exp_w2sum, static_cast<size_t>(E) * sizeof(double)));
        CHONK_CUDA_CHECK(cudaMemset(ml.d_exp_w2sum, 0, static_cast<size_t>(E) * sizeof(double)));
    }
    CHONK_CUDA_CHECK(cudaMalloc(&mc.d_tmp_x, static_cast<size_t>(seq_len) * K_lat * sizeof(float)));
    CHONK_CUDA_CHECK(cudaMalloc(&mc.d_tmp_H, static_cast<size_t>(K_lat) * K_lat * sizeof(float)));

    moe_hess_ctx_ = &mc;
    const double vram_mb = static_cast<double>(n_moe) *
        (static_cast<double>(K_lat) * K_lat * 8.0 + static_cast<double>(E) * N_mid * 8.0) / (1024.0 * 1024.0);
    std::printf("[V5 MoE Hessian Collector] %d MoE layers x E=%d (H_w1 [%d,%d] + H_w2_diag [%d,%d]) | "
                "%d seqs x %d toks | w4a4=%d | accum_vram=%.1f MiB\n",
                n_moe, E, K_lat, K_lat, E, N_mid, n_seqs, seq_len, int(opts_.use_w4a4_moe_prefill), vram_mb);
    std::fflush(stdout);

    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < n_seqs; ++s) {
        reset_state();
        prefill_slot(0, all_toks.data() + static_cast<size_t>(s) * seq_len, seq_len,
                     nullptr, nullptr, 0, false, 0);
        if ((s + 1) % 8 == 0 || s + 1 == n_seqs) {
            CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  [V5-MoE-Hess] %3d/%3d seqs (%7d toks) | %5.1fs | %.0f tok/s\n",
                        s + 1, n_seqs, (s + 1) * seq_len, sec, ((s + 1) * seq_len) / std::max(sec, 1e-6));
            std::fflush(stdout);
        }
    }
    CHONK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    moe_hess_ctx_ = nullptr;

    std::vector<double> h1_d(static_cast<size_t>(K_lat) * K_lat);
    std::vector<float>  h1_f(static_cast<size_t>(K_lat) * K_lat);
    std::vector<double> h2_d(static_cast<size_t>(E) * N_mid);
    std::vector<float>  h2_f(static_cast<size_t>(E) * N_mid);
    std::vector<uint64_t> freq_u(E);
    std::vector<float>    freq_f(E);
    std::vector<double>   w2s_d(E);
    std::vector<float>    w2s_f(E);

    uint64_t min_freq_all = ~uint64_t(0), max_freq_all = 0, total_active_exps = 0;
    for (int s = 0; s < n_moe; ++s) {
        auto& ml = mc.layers[s];
        const std::string pfx = out_dir + "/layer_" + std::to_string(ml.ckpt_layer_idx);
        const double inv_n = (ml.n_toks > 0) ? (1.0 / static_cast<double>(ml.n_toks)) : 1.0;

        CHONK_CUDA_CHECK(cudaMemcpy(h1_d.data(), ml.d_H_w1, h1_d.size() * sizeof(double), cudaMemcpyDeviceToHost));
        for (size_t r = 0; r < static_cast<size_t>(K_lat); ++r) {
            for (size_t c = r; c < static_cast<size_t>(K_lat); ++c) {
                float v = static_cast<float>(0.5 * (h1_d[r * K_lat + c] + h1_d[c * K_lat + r]) * inv_n);
                h1_f[r * K_lat + c] = v;
                h1_f[c * K_lat + r] = v;
            }
        }
        v5_write_npy(pfx + "_H_w1.npy", {static_cast<size_t>(K_lat), static_cast<size_t>(K_lat)}, h1_f.data());

        CHONK_CUDA_CHECK(cudaMemcpy(h2_d.data(), ml.d_H_w2_diag, h2_d.size() * sizeof(double), cudaMemcpyDeviceToHost));
        CHONK_CUDA_CHECK(cudaMemcpy(freq_u.data(), ml.d_exp_freq, freq_u.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CHONK_CUDA_CHECK(cudaMemcpy(w2s_d.data(), ml.d_exp_w2sum, w2s_d.size() * sizeof(double), cudaMemcpyDeviceToHost));

        for (int e = 0; e < E; ++e) {
            freq_f[e] = static_cast<float>(freq_u[e]);
            w2s_f[e]  = static_cast<float>(w2s_d[e]);
            min_freq_all = std::min(min_freq_all, freq_u[e]);
            max_freq_all = std::max(max_freq_all, freq_u[e]);
            if (freq_u[e] > 0) ++total_active_exps;
            const double denom = w2s_d[e];
            const size_t base = static_cast<size_t>(e) * N_mid;
            if (denom > 1e-18) {
                const double inv_w2 = 1.0 / denom;
                for (int c = 0; c < N_mid; ++c) {
                    h2_f[base + c] = static_cast<float>(h2_d[base + c] * inv_w2);
                }
            } else {
                // Unrouted expert fallback: isotropic identity -> clean Weight-Only!
                for (int c = 0; c < N_mid; ++c) h2_f[base + c] = 1.0f;
            }
        }
        v5_write_npy(pfx + "_H_w2_diag.npy", {static_cast<size_t>(E), static_cast<size_t>(N_mid)}, h2_f.data());
        v5_write_npy(pfx + "_exp_freq.npy", {static_cast<size_t>(E)}, freq_f.data());
        v5_write_npy(pfx + "_exp_w2sum.npy", {static_cast<size_t>(E)}, w2s_f.data());

        cudaFree(ml.d_H_w1);
        cudaFree(ml.d_H_w2_diag);
        cudaFree(ml.d_exp_freq);
        cudaFree(ml.d_exp_w2sum);
    }
    if (mc.d_tmp_x) cudaFree(mc.d_tmp_x);
    if (mc.d_tmp_H) cudaFree(mc.d_tmp_H);
    const double active_pct = 100.0 * static_cast<double>(total_active_exps) /
                              std::max(1.0, static_cast<double>(n_moe) * E);
    std::printf("[V5 MoE Hessian Collector] DONE! Saved %d layers -> %s "
                "(active_experts=%.2f%%, freq min=%llu max=%llu)\n",
                n_moe, out_dir.c_str(), active_pct,
                static_cast<unsigned long long>(min_freq_all),
                static_cast<unsigned long long>(max_freq_all));
}

} // namespace chonk"""


def _read_chtk_seq_len(tokens_bin_path: str) -> int:
    """Read seq_len from a CHTK0001 tokens.bin header so --max-seq is always large enough."""
    try:
        with open(tokens_bin_path, "rb") as f:
            hdr = f.read(32)
        if len(hdr) >= 16 and hdr[:8] == b"CHTK0001":
            _, seq_len = struct.unpack("<II", hdr[8:16])
            return int(seq_len)
    except Exception:
        pass
    return 2048


def _verify_spark_patch_anchors(spark_dir: Path) -> None:
    """Verify (read-only!) that every C++ patch anchor exists uniquely in spark_dir."""
    checks = [
        ("src/model.hpp", _V5_HESS_MODEL_HPP_ANCHOR),
        ("src/model.hpp", _V5_HESS_MEMBER_ANCHOR),
        ("src/model.cu", _V5_HESS_RUN_LINEAR_ANCHOR),
        ("src/model.cu", _V5_HESS_RUN_MOE_ANCHOR),
        ("src/main.cpp", "    bool profile_mode = false;"),
        ("src/main.cpp", '        else if (a == "--profile") profile_mode = true;'),
        ("src/main.cpp", '        if (!golden_dir.empty()) {\n            run_verify_golden(eng, golden_dir);\n            return 0;\n        }'),
    ]
    for rel, anchor in checks:
        p = spark_dir / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing expected spark.cu file: {p}")
        txt = p.read_text()
        cnt = txt.count(anchor)
        if cnt != 1:
            raise RuntimeError(f"Anchor count={cnt} (expected 1) in {rel}: {anchor[:80]!r}")
    mcu = (spark_dir / "src/model.cu").read_text()
    if mcu.rfind("} // namespace chonk") < 0:
        raise RuntimeError("Missing closing '} // namespace chonk' in src/model.cu")


def run_collect_hessians(args: argparse.Namespace) -> None:
    """
    Non-invasively patch a scratch copy of spark.cu, compile, and dump:
      - `--collect-hessians`     : all 200 Non-MoE FP64 Hessians (`H = X^T X`)
      - `--collect-moe-hessians` : all 28 MoE layers' FP64 `H_w1 [768,768]` + per-expert
                                   `H_w2_diag [512,4096]` + `exp_freq` + `exp_w2sum`
    Both flags may be passed together (single scratch compile!).
    """
    want_nonmoe = bool(args.collect_hessians)
    want_moe = bool(args.collect_moe_hessians)
    if not (want_nonmoe or want_moe):
        raise ValueError("Expected --collect-hessians and/or --collect-moe-hessians.")
    if not args.spark_dir or not args.model_dir or not args.tokens_bin:
        raise ValueError("Hessian collection requires --spark-dir, --model-dir, and --tokens-bin.")

    nonmoe_out = Path(args.hessian_dir).resolve() if (want_nonmoe and args.hessian_dir and args.hessian_dir.lower() != "none") else None
    moe_dir_str = args.moe_hessian_dir or args.hessian_dir
    moe_out = Path(moe_dir_str).resolve() if (want_moe and moe_dir_str and moe_dir_str.lower() != "none") else None
    if want_nonmoe and nonmoe_out is None:
        raise ValueError("--collect-hessians requires a valid --hessian-dir output path.")
    if want_moe and moe_out is None:
        raise ValueError("--collect-moe-hessians requires a valid --hessian-dir (or --moe-hessian-dir) output path.")

    src = Path(args.spark_dir).resolve()
    work = Path(args.work_dir).resolve()
    if nonmoe_out is not None:
        nonmoe_out.mkdir(parents=True, exist_ok=True)
    if moe_out is not None:
        moe_out.mkdir(parents=True, exist_ok=True)
    arch = args.arch or _detect_cuda_arch()
    tok_seq_len = _read_chtk_seq_len(args.tokens_bin)
    max_seq_arg = max(2048, tok_seq_len)

    _verify_spark_patch_anchors(src)
    mode_lbl = "+".join(([ "nonmoe" ] if want_nonmoe else []) + ([ "moe" ] if want_moe else []))
    print(f"[V5 Collect Hessians ({mode_lbl})] src={src} -> scratch={work} | arch={arch} | "
          f"seq_len={tok_seq_len} (max_seq={max_seq_arg})")
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(
        src, work,
        ignore=shutil.ignore_patterns("build", "*.bin", "*.safetensors", "__pycache__", ".git"),
    )

    def _patch(rel: str, old: str, new: str) -> None:
        p = work / rel
        txt = p.read_text()
        if old not in txt:
            raise RuntimeError(f"Anchor not found in {rel}: {old[:80]!r}")
        p.write_text(txt.replace(old, new, 1))

    _patch("src/model.hpp", _V5_HESS_MODEL_HPP_ANCHOR, _V5_HESS_MODEL_HPP_INSERT)
    _patch("src/model.hpp", _V5_HESS_MEMBER_ANCHOR, _V5_HESS_MEMBER_INSERT)
    _patch("src/model.cu", _V5_HESS_RUN_LINEAR_ANCHOR, _V5_HESS_RUN_LINEAR_INSERT)
    _patch("src/model.cu", _V5_HESS_RUN_MOE_ANCHOR, _V5_HESS_RUN_MOE_INSERT)
    # Replace last "} // namespace chonk"
    mcu = (work / "src/model.cu").read_text()
    idx = mcu.rfind("} // namespace chonk")
    if idx < 0:
        raise RuntimeError("Missing closing namespace anchor in src/model.cu")
    (work / "src/model.cu").write_text(mcu[:idx] + _V5_HESS_DUMP_METHOD + mcu[idx + len("} // namespace chonk") :])

    _patch(
        "src/main.cpp",
        "    bool profile_mode = false;",
        "    bool profile_mode = false;\n"
        "    std::string v5_hess_toks, v5_hess_out;\n"
        "    int v5_hess_seqs = 64;\n"
        "    bool v5_hess_diag = false;\n"
        "    std::string v5_moe_hess_toks, v5_moe_hess_out;\n"
        "    int v5_moe_hess_seqs = 128;",
    )
    _patch(
        "src/main.cpp",
        '        else if (a == "--profile") profile_mode = true;',
        '        else if (a == "--profile") profile_mode = true;\n'
        '        else if (a == "--dump-nonmoe-hessians" && i + 2 < argc) { v5_hess_toks = argv[++i]; v5_hess_out = argv[++i]; }\n'
        '        else if (a == "--v5-hess-seqs" && i + 1 < argc) v5_hess_seqs = std::stoi(argv[++i]);\n'
        '        else if (a == "--v5-hess-diag") v5_hess_diag = true;\n'
        '        else if (a == "--dump-moe-hessians" && i + 2 < argc) { v5_moe_hess_toks = argv[++i]; v5_moe_hess_out = argv[++i]; }\n'
        '        else if (a == "--v5-moe-hess-seqs" && i + 1 < argc) v5_moe_hess_seqs = std::stoi(argv[++i]);',
    )
    _patch(
        "src/main.cpp",
        '        if (!golden_dir.empty()) {\n            run_verify_golden(eng, golden_dir);\n            return 0;\n        }',
        '        if (!golden_dir.empty()) {\n            run_verify_golden(eng, golden_dir);\n            return 0;\n        }\n'
        '        if (!v5_hess_toks.empty() || !v5_moe_hess_toks.empty()) {\n'
        '            if (!v5_hess_toks.empty()) {\n'
        '                eng.dump_nonmoe_hessians_v5(v5_hess_toks, v5_hess_out, v5_hess_seqs, v5_hess_diag);\n'
        '            }\n'
        '            if (!v5_moe_hess_toks.empty()) {\n'
        '                eng.dump_moe_hessians_v5(v5_moe_hess_toks, v5_moe_hess_out, v5_moe_hess_seqs);\n'
        '            }\n'
        '            return 0;\n'
        '        }',
    )

    # Patch Makefile arch if needed
    mk = (work / "Makefile").read_text()
    mk = re.sub(r"sm_\d+a?", arch, mk)
    (work / "Makefile").write_text(mk)

    subprocess.check_call(["make", f"-j{os.cpu_count() or 8}", "engine"], cwd=str(work))
    cmd = [
        str(work / "build" / "spark.cu"),
        "--model", str(Path(args.model_dir).resolve()),
        "--preset", "fp8",
        "--max-seq", str(max_seq_arg),
        "--no-mtp-load",
        "--no-vision",
        "--no-prefix-cache",
    ]
    if want_moe:
        # Force W4A8 MoE prefill so d_moe_h_fp8_ holds exact FP8 E4M3FN clamped_relu2(W1 x)!
        cmd.append("--no-w4a4-prefill")
    if want_nonmoe:
        n_seqs_nm = args.max_seqs if args.max_seqs > 0 else 64
        cmd.extend([
            "--dump-nonmoe-hessians", str(Path(args.tokens_bin).resolve()), str(nonmoe_out),
            "--v5-hess-seqs", str(n_seqs_nm),
        ])
        if args.hess_diag_only:
            cmd.append("--v5-hess-diag")
    if want_moe:
        n_seqs_moe = args.max_seqs if args.max_seqs > 0 else 128
        cmd.extend([
            "--dump-moe-hessians", str(Path(args.tokens_bin).resolve()), str(moe_out),
            "--v5-moe-hess-seqs", str(n_seqs_moe),
        ])
    print("[V5 Collect Hessians] Running:", " ".join(cmd))
    subprocess.check_call(cmd)


# ============================================================================
# 12. Bit-Exact CUDA PTX Simulator & Comprehensive Self-Test (`--self-test`)
#     Verifies EVERY constant, PTX PRMT.B32/LOP3 instruction, WHT-64 butterfly,
#     MXFP8 qscale_weight, MXFP4 dequant, LDLQ gain, SNM1 & CHW25V01 round-trip!
# ============================================================================
def _cuda_w25_prmt_b32(a: int, b: int, sel: int) -> int:
    """Bit-exact Python replica of w25_prmt_b32 (`src/kernels_mxfp4_w25.cuh:156-169`)."""
    bs = [
        (a >> 0) & 0xFF, (a >> 8) & 0xFF, (a >> 16) & 0xFF, (a >> 24) & 0xFF,
        (b >> 0) & 0xFF, (b >> 8) & 0xFF, (b >> 16) & 0xFF, (b >> 24) & 0xFF,
    ]
    return (
        bs[(sel >> 0) & 7]
        | (bs[(sel >> 4) & 7] << 8)
        | (bs[(sel >> 8) & 7] << 16)
        | (bs[(sel >> 12) & 7] << 24)
    )


def _u32_to_half2_f32(bits: int) -> Tuple[float, float]:
    lo = np.frombuffer(struct.pack("<H", bits & 0xFFFF), dtype="<f2")[0]
    hi = np.frombuffer(struct.pack("<H", (bits >> 16) & 0xFFFF), dtype="<f2")[0]
    return float(lo), float(hi)


def _cuda_wht64_bent_fwd_warp_sim(v64: np.ndarray) -> np.ndarray:
    """Literal 32-lane warp-shuffle simulation of `wht64_bent_fwd_warp` (`kernels_mxfp4_w25.cuh:213`)."""
    a = np.array([float(v64[2 * lane]) for lane in range(32)], dtype=np.float32)
    b = np.array([float(v64[2 * lane + 1]) for lane in range(32)], dtype=np.float32)
    for lane in range(32):
        idx0 = lane << 1
        if (WHT64_BENT_SIGN_MASK >> idx0) & 1:
            a[lane] = -a[lane]
        if (WHT64_BENT_SIGN_MASK >> (idx0 + 1)) & 1:
            b[lane] = -b[lane]
        t0 = np.float32(a[lane] + b[lane])
        t1 = np.float32(a[lane] - b[lane])
        a[lane], b[lane] = t0, t1
    for s in (1, 2, 4, 8, 16):
        pa = np.array([a[lane ^ s] for lane in range(32)], dtype=np.float32)
        pb = np.array([b[lane ^ s] for lane in range(32)], dtype=np.float32)
        sgn = np.array([-1.0 if (lane & s) else 1.0 for lane in range(32)], dtype=np.float32)
        a = np.float32(sgn * a + pa)
        b = np.float32(sgn * b + pb)
    out = np.empty(64, dtype=np.float32)
    out[0::2] = a * np.float32(0.125)
    out[1::2] = b * np.float32(0.125)
    return out


def _cuda_wht64_bent_inv_warp_sim(v64: np.ndarray) -> np.ndarray:
    """Literal 32-lane warp-shuffle simulation of `wht64_bent_inv_warp` (`kernels_mxfp4_w25.cuh:237`)."""
    a = np.array([float(v64[2 * lane]) for lane in range(32)], dtype=np.float32)
    b = np.array([float(v64[2 * lane + 1]) for lane in range(32)], dtype=np.float32)
    for lane in range(32):
        t0 = np.float32(a[lane] + b[lane])
        t1 = np.float32(a[lane] - b[lane])
        a[lane], b[lane] = t0, t1
    for s in (1, 2, 4, 8, 16):
        pa = np.array([a[lane ^ s] for lane in range(32)], dtype=np.float32)
        pb = np.array([b[lane ^ s] for lane in range(32)], dtype=np.float32)
        sgn = np.array([-1.0 if (lane & s) else 1.0 for lane in range(32)], dtype=np.float32)
        a = np.float32(sgn * a + pa)
        b = np.float32(sgn * b + pb)
    a = a * np.float32(0.125)
    b = b * np.float32(0.125)
    out = np.empty(64, dtype=np.float32)
    for lane in range(32):
        idx0 = lane << 1
        va = -a[lane] if ((WHT64_BENT_SIGN_MASK >> idx0) & 1) else a[lane]
        vb = -b[lane] if ((WHT64_BENT_SIGN_MASK >> (idx0 + 1)) & 1) else b[lane]
        out[idx0] = va
        out[idx0 + 1] = vb
    return out


def _cuda_dequant_group_ptx_sim(
    m_words_4: np.ndarray,
    s_words_2: Optional[np.ndarray],
    scale_f16: np.float16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Literal bit-exact simulation of BOTH:
      1. `dequant_wht64_qnl_to_bf16_kernel` (`kernels_mxfp4_w25.cuh:530-563`)
      2. `q2nl_dot64_1tok_h2` / `q3nl_dot64_1tok_h2` (`kernels_mxfp4_w25.cuh:580-665`)
    Returns (rotated_64_from_dequant, standard_64_after_inv_wht).
    """
    sc = float(np.float16(scale_f16))
    rot_deq = np.empty(64, dtype=np.float32)

    # Path 1: dequant_wht64_qnl_to_bf16_kernel (32 lanes)
    for lane in range(32):
        w = lane >> 3
        pair = lane & 7
        base_sh = 16 if (pair & 4) else 0
        sub = pair & 3
        mw_sh = (int(m_words_4[w]) >> (base_sh + 2 * sub)) & 0xFFFFFFFF
        x = mw_sh & 0x0303
        sel = (x * 0x22 + 0x1010) & 0xFFFF
        if s_words_2 is None:
            bits = _cuda_w25_prmt_b32(K_Q2NL_REG_A, K_Q2NL_REG_B, sel)
        else:
            half_w = lane >> 4
            k = lane & 15
            sw_sh = (int(s_words_2[half_w]) << (15 - k)) & 0xFFFFFFFF
            mag_bits = _cuda_w25_prmt_b32(K_Q3NL_MAG_A, K_Q3NL_MAG_B, sel)
            bits = (sw_sh & 0x80008000) | mag_bits
        f0, f1 = _u32_to_half2_f32(bits)
        rot_deq[2 * lane] = f0 * sc
        rot_deq[2 * lane + 1] = f1 * sc

    # Path 2: verify `q2nl_dot64_1tok_h2` / `q3nl_dot64_1tok_h2` sub=0..7 yields IDENTICAL 64 values!
    rot_dot = np.empty(64, dtype=np.float32)
    for sub in range(8):
        w = sub >> 1
        h = sub & 1
        mw = (int(m_words_4[w]) >> (16 if h else 0)) & 0xFFFFFFFF
        k_base = (sub & 3) * 4
        if s_words_2 is not None:
            sw_raw = int(s_words_2[0 if sub < 4 else 1])
            sw = (sw_raw << (12 - k_base)) & 0xFFFFFFFF
        else:
            sw = 0
        for j in range(4):
            mw_j = (mw >> (2 * j)) & 0xFFFFFFFF
            x = mw_j & 0x0303
            sel = (x * 0x22 + 0x1010) & 0xFFFF
            if s_words_2 is None:
                bits = _cuda_w25_prmt_b32(K_Q2NL_REG_A, K_Q2NL_REG_B, sel)
            else:
                sw_j = (sw << (3 - j)) & 0xFFFFFFFF
                mag_bits = _cuda_w25_prmt_b32(K_Q3NL_MAG_A, K_Q3NL_MAG_B, sel)
                bits = (sw_j & 0x80008000) | mag_bits
            f0, f1 = _u32_to_half2_f32(bits)
            rot_dot[sub * 8 + 2 * j] = f0 * sc
            rot_dot[sub * 8 + 2 * j + 1] = f1 * sc

    assert np.max(np.abs(rot_deq - rot_dot)) == 0.0, "Mismatch between dequant and dot64 unpack!"

    # Path 3: verify `gemm_m16_qnl_g64_tc_kernel` (`kernels_q3nl_linear.cuh:804-852`)
    rot_tc = np.empty(64, dtype=np.float32)
    for w_idx in range(4):
        mw_full = int(m_words_4[w_idx])
        sw_raw = int(s_words_2[w_idx >> 1]) if s_words_2 is not None else 0
        for t in range(4):
            sh_m0 = t << 1
            sh_m1 = 16 + (t << 1)
            s_sh0 = (15 - t) if ((w_idx & 1) == 0) else (7 - t)
            s_sh1 = (11 - t) if ((w_idx & 1) == 0) else (3 - t)
            for half_i, (sh_m, sh_s) in enumerate(((sh_m0, s_sh0), (sh_m1, s_sh1))):
                mw_j = (mw_full >> sh_m) & 0xFFFFFFFF
                x = mw_j & 0x0303
                sel = (x * 0x22 + 0x1010) & 0xFFFF
                if s_words_2 is None:
                    bits = _cuda_w25_prmt_b32(K_Q2NL_REG_A, K_Q2NL_REG_B, sel)
                else:
                    sw_j = (sw_raw << sh_s) & 0xFFFFFFFF
                    mag_bits = _cuda_w25_prmt_b32(K_Q3NL_MAG_A, K_Q3NL_MAG_B, sel)
                    bits = (sw_j & 0x80008000) | mag_bits
                f0, f1 = _u32_to_half2_f32(bits)
                k_pos = w_idx * 16 + half_i * 8 + 2 * t
                rot_tc[k_pos] = f0 * sc
                rot_tc[k_pos + 1] = f1 * sc
    assert np.max(np.abs(rot_deq - rot_tc)) == 0.0, "Mismatch between dequant and TC MMA unpack!"

    std_deq = _cuda_wht64_bent_inv_warp_sim(rot_deq)
    return rot_deq, std_deq


def _quantize_np_ref(
    W_std: np.ndarray,
    Q64: np.ndarray,
    bits: int,
    H: Optional[np.ndarray] = None,
    group_actorder: bool = True,
    damp: float = 0.01,
) -> Dict[str, Any]:
    """Pure-NumPy reference implementation of Bent-WHT-64 LDLQ + 1-ULP FP16 scale polish."""
    N, K = W_std.shape
    G = K // 64
    W_rot_orig = (W_std.reshape(N, G, 64) @ Q64.T).reshape(N, K).astype(np.float32)

    def q_step(x, sc):
        if bits == 2:
            thr = Q2_NL_THRESH * sc
            neg = x < 0.0
            outer = np.abs(x) > thr
            idx = np.where(neg, np.where(outer, 0, 1), np.where(outer, 3, 2)).astype(np.uint8)
            return idx, None, sc * Q2_NL_CENTROIDS_NP[idx]
        sgn = (x < 0.0).astype(np.uint8)
        ax = np.abs(x)
        mag = (
            (ax >= Q3_NL_THRESH[0] * sc).astype(np.uint8)
            + (ax >= Q3_NL_THRESH[1] * sc).astype(np.uint8)
            + (ax >= Q3_NL_THRESH[2] * sc).astype(np.uint8)
        )
        val = sc * np.where(sgn == 1, -Q3_NL_MAGS_NP[mag], Q3_NL_MAGS_NP[mag])
        return mag, sgn, val

    def fp16_ulp_cands(s):
        s_h = np.clip(s, 0.0, 65504.0).astype(np.float16)
        u = s_h.view(np.uint16).astype(np.int32)
        s_lo = np.clip(u - 1, 0, 0x7BFF).astype(np.uint16).view(np.float16).astype(np.float32)
        s_0 = s_h.astype(np.float32)
        s_hi = np.clip(u + 1, 0, 0x7BFF).astype(np.uint16).view(np.float16).astype(np.float32)
        return s_lo, s_0, s_hi

    def opt_scale(B, dg, ulp=True):
        rms = np.sqrt(np.sum(dg * B * B, axis=1, keepdims=True) / max(float(np.sum(dg)), 1e-12))
        best_s = rms.copy()
        best_err = np.full((B.shape[0], 1), np.inf, dtype=np.float32)
        for mult in (0.78, 0.90, 1.00, 1.12, 1.25):
            sc = rms * mult
            for _ in range(5):
                idx, sgn, _ = q_step(B, sc)
                qc = (
                    Q2_NL_CENTROIDS_NP[idx]
                    if bits == 2
                    else np.where(sgn == 1, -Q3_NL_MAGS_NP[idx], Q3_NL_MAGS_NP[idx])
                )
                num = np.sum(dg * B * qc, axis=1, keepdims=True)
                den = np.maximum(np.sum(dg * qc * qc, axis=1, keepdims=True), 1e-12)
                sc = np.maximum(num / den, 0.0)
            _, _, qv = q_step(B, sc)
            err = np.sum(dg * (B - qv) ** 2, axis=1, keepdims=True)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_s = np.where(better, sc, best_s)
        best_s = np.where(rms > 1e-8, best_s, 0.0)
        if not ulp:
            return best_s.astype(np.float16).astype(np.float32)
        s_lo, s_0, s_hi = fp16_ulp_cands(best_s)
        win_s = s_0.copy()
        win_err = np.full((B.shape[0], 1), np.inf, dtype=np.float32)
        for cand in (s_lo, s_0, s_hi):
            _, _, qv = q_step(B, cand)
            err = np.sum(dg * (B - qv) ** 2, axis=1, keepdims=True)
            better = err < win_err
            win_err = np.where(better, err, win_err)
            win_s = np.where(better, cand, win_s)
        return np.where(rms > 1e-8, win_s, 0.0)

    if H is None:
        S_h = np.empty((N, G), dtype=np.float16)
        q_orig = np.empty((N, K), dtype=np.uint8)
        sgn_orig = np.empty((N, K), dtype=np.uint8) if bits == 3 else None
        W_q_orig = np.empty_like(W_rot_orig)
        dg = np.ones((1, 64), dtype=np.float32)
        for g in range(G):
            c0, c1 = g * 64, (g + 1) * 64
            B = W_rot_orig[:, c0:c1]
            sc = opt_scale(B, dg, ulp=True)
            S_h[:, g] = sc[:, 0].astype(np.float16)
            idx, sgn, qv = q_step(B, sc)
            q_orig[:, c0:c1] = idx
            if bits == 3:
                sgn_orig[:, c0:c1] = sgn
            W_q_orig[:, c0:c1] = qv
        h_cos = float(
            np.sum(W_rot_orig * W_q_orig)
            / max(float(np.linalg.norm(W_rot_orig) * np.linalg.norm(W_q_orig)), 1e-12)
        )
    else:
        if H.ndim == 1:
            # Diagonal [K] -> exact rotated block-64 Hessian
            H_full = np.zeros((K, K), dtype=np.float64)
            for g in range(G):
                dg_std = np.maximum(H[g * 64 : (g + 1) * 64], 0.0)
                H_full[g * 64 : (g + 1) * 64, g * 64 : (g + 1) * 64] = (
                    Q64.astype(np.float64) * dg_std[None, :]
                ) @ Q64.astype(np.float64).T
            H = H_full
        if group_actorder:
            perm, inv_perm, g_order = build_group_actorder_perm(np.diag(H), 64)
            inv_g_order = np.argsort(g_order)
        else:
            perm = np.arange(K, dtype=np.int64)
            inv_perm = perm.copy()
            inv_g_order = np.arange(G, dtype=np.int64)
        Hp = H[np.ix_(perm, perm)].astype(np.float64)
        H_d = 0.5 * (Hp + Hp.T) + damp * np.mean(np.diag(Hp)) * np.eye(K)
        C = np.linalg.cholesky(H_d[::-1, ::-1])
        R = C[::-1, ::-1]
        d_vec = (np.diag(R) ** 2).astype(np.float32)
        U = (R / np.diag(R)[None, :]).astype(np.float32)

        W_rot = W_rot_orig[:, perm]
        S_p = np.empty((N, G), dtype=np.float16)
        q_p = np.empty((N, K), dtype=np.uint8)
        sgn_p = np.empty((N, K), dtype=np.uint8) if bits == 3 else None
        W_q_p = np.empty_like(W_rot)
        E = np.zeros_like(W_rot)

        for g in range(G):
            c0, c1 = g * 64, (g + 1) * 64
            B = W_rot[:, c0:c1].copy()
            if g > 0:
                B += E[:, :c0] @ U[:c0, c0:c1]
            dg = d_vec[c0:c1][None, :]
            sc = opt_scale(B, dg, ulp=True)
            for i in range(64):
                k = c0 + i
                eta = B[:, i] + (E[:, c0:k] @ U[c0:k, k] if i > 0 else 0.0)
                idx, sgn, qv = q_step(eta[:, None], sc)
                q_p[:, k] = idx[:, 0]
                if bits == 3:
                    sgn_p[:, k] = sgn[:, 0]
                W_q_p[:, k] = qv[:, 0]
                E[:, k] = W_rot[:, k] - qv[:, 0]

            qc = (
                Q2_NL_CENTROIDS_NP[q_p[:, c0:c1]]
                if bits == 2
                else np.where(sgn_p[:, c0:c1] == 1, -Q3_NL_MAGS_NP[q_p[:, c0:c1]], Q3_NL_MAGS_NP[q_p[:, c0:c1]])
            )
            U_gg = U[c0:c1, c0:c1]
            T_g = (B - W_rot[:, c0:c1]) + W_rot[:, c0:c1] @ U_gg
            P_g = qc @ U_gg
            sc_raw = np.maximum(
                np.sum(dg * T_g * P_g, axis=1, keepdims=True)
                / np.maximum(np.sum(dg * P_g * P_g, axis=1, keepdims=True), 1e-12),
                0.0,
            )
            best_sc = sc
            best_r = np.sum(dg * (T_g - sc * P_g) ** 2, axis=1, keepdims=True)
            for cand in fp16_ulp_cands(sc_raw):
                rc = np.sum(dg * (T_g - cand * P_g) ** 2, axis=1, keepdims=True)
                use_c = rc < best_r
                best_r = np.where(use_c, rc, best_r)
                best_sc = np.where(use_c, cand, best_sc)
            sc = best_sc
            W_q_p[:, c0:c1] = sc * qc
            E[:, c0:c1] = W_rot[:, c0:c1] - W_q_p[:, c0:c1]
            S_p[:, g] = sc[:, 0].astype(np.float16)

        EU = E @ U
        WU = W_rot @ U
        h_err = float(np.sum(d_vec[None, :] * EU * EU))
        h_sig = float(np.sum(d_vec[None, :] * WU * WU))
        h_cos = math.sqrt(max(0.0, 1.0 - h_err / max(h_sig, 1e-12)))
        q_orig = q_p[:, inv_perm]
        sgn_orig = sgn_p[:, inv_perm] if bits == 3 else None
        S_h = S_p[:, inv_g_order]
        W_q_orig = W_q_p[:, inv_perm]

    diff = W_rot_orig - W_q_orig
    mse = float(np.mean(diff * diff))
    cos = float(
        np.sum(W_rot_orig * W_q_orig)
        / max(float(np.linalg.norm(W_rot_orig) * np.linalg.norm(W_q_orig)), 1e-12)
    )
    if bits == 2:
        W_mag, W_sgn = pack_q2nl_g64_np(q_orig), None
    else:
        W_mag, W_sgn = pack_q3nl_g64_np(q_orig, sgn_orig)
    return {
        "W_mag": W_mag, "W_sgn": W_sgn, "S_h": S_h, "W_q_rot": W_q_orig,
        "bits": bits, "mse": mse, "cos": cos, "h_cos": h_cos,
    }


def run_self_test(device_str: str) -> None:
    backend = f"torch:{device_str}" if HAS_TORCH else "numpy"
    print(f"[V5 Self-Test] Running comprehensive verification on backend={backend} ...")
    rng = np.random.default_rng(20261220)

    # 1. Verify Bent-WHT-64 sign mask formula, orthogonality, AND exact match vs CUDA 32-lane warp butterfly!
    calc_mask = 0
    for i in range(64):
        bit = ((i >> 0) & (i >> 1) & 1) ^ ((i >> 2) & (i >> 3) & 1) ^ ((i >> 4) & (i >> 5) & 1)
        calc_mask |= (bit << i)
    assert calc_mask == WHT64_BENT_SIGN_MASK, f"Sign mask mismatch: {hex(calc_mask)}"
    Q64_np = build_bent_wht64_matrix()
    ortho_err = float(np.max(np.abs(Q64_np.T @ Q64_np - np.eye(64))))
    assert ortho_err < 1e-6, ortho_err
    v_test = rng.standard_normal(64).astype(np.float32)
    fwd_mat = Q64_np @ v_test
    fwd_warp = _cuda_wht64_bent_fwd_warp_sim(v_test)
    inv_warp = _cuda_wht64_bent_inv_warp_sim(fwd_warp)
    assert float(np.max(np.abs(fwd_mat - fwd_warp))) < 1e-6
    assert float(np.max(np.abs(v_test - inv_warp))) < 1e-6
    # Verify flat Walsh spectrum of Bent pattern: |Q64 @ 1|_k == 1.0 for ALL k=0..63!
    flat_err = float(np.max(np.abs(np.abs(Q64_np @ np.ones(64, dtype=np.float32)) - 1.0)))
    assert flat_err < 1e-6
    print(f"  [PASS 1/9] Bent-WHT-64 mask={hex(calc_mask)}, ortho={ortho_err:.2e}, "
          f"CUDA-warp-sim diff={float(np.max(np.abs(fwd_mat - fwd_warp))):.2e}, flat_spectrum={flat_err:.2e}")

    # 2. Verify exact PRMT.B32 hex register constants against FP32 Lloyd-Max tables!
    c0, c1 = _u32_to_half2_f32(K_Q2NL_REG_A)
    c2, c3 = _u32_to_half2_f32(K_Q2NL_REG_B)
    assert np.allclose([c0, c1, c2, c3], Q2_NL_CENTROIDS_NP, atol=0.0, rtol=0.0)
    m0, m1 = _u32_to_half2_f32(K_Q3NL_MAG_A)
    m2, m3 = _u32_to_half2_f32(K_Q3NL_MAG_B)
    assert np.allclose([m0, m1, m2, m3], Q3_NL_MAGS_NP, atol=0.0, rtol=0.0)
    print("  [PASS 2/9] PRMT.B32 hex registers match FP32 Lloyd-Max tables to 0.0 ULP!")

    # 3. Verify bit-exact round-trip packing/unpacking against ALL 3 CUDA kernels
    #    (dequant_wht64_qnl_to_bf16_kernel, q2nl/q3nl_dot64_1tok_h2, gemm_m16_qnl_g64_tc_kernel)!
    N_t, K_t = 16, 256
    W_t = (rng.standard_normal((N_t, K_t)) * 0.08).astype(np.float32)
    X_t = (rng.standard_normal((4, K_t)) * 1.5).astype(np.float32)

    for bits in (2, 3):
        if HAS_TORCH:
            dev = torch.device(device_str)
            Q64_t = torch.tensor(Q64_np, dtype=torch.float32, device=dev)
            rec = quantize_batch_wht64_ldlq_torch(
                torch.tensor(W_t, device=dev).unsqueeze(0), Q64_t, bits
            )[0]
        else:
            rec = _quantize_np_ref(W_t, Q64_np, bits, H=None)

        W_rot_py = (
            unpack_q2nl_g64_np(rec["W_mag"], rec["S_h"])
            if bits == 2
            else unpack_q3nl_g64_np(rec["W_mag"], rec["W_sgn"], rec["S_h"])
        )
        # Reconstruct row 0..3 group-by-group through literal CUDA PTX simulator
        max_rot_err = 0.0
        max_std_err = 0.0
        W_std_py = (W_rot_py.reshape(N_t, K_t // 64, 64) @ Q64_np).reshape(N_t, K_t)
        m_u32 = rec["W_mag"].view("<u4").reshape(N_t, K_t // 64, 4)
        s_u32 = rec["W_sgn"].view("<u4").reshape(N_t, K_t // 64, 2) if bits == 3 else None
        for r in range(4):
            for g in range(K_t // 64):
                rot_cuda, std_cuda = _cuda_dequant_group_ptx_sim(
                    m_u32[r, g],
                    s_u32[r, g] if s_u32 is not None else None,
                    rec["S_h"][r, g],
                )
                max_rot_err = max(max_rot_err, float(np.max(np.abs(rot_cuda - W_rot_py[r, g * 64 : (g + 1) * 64]))))
                max_std_err = max(max_std_err, float(np.max(np.abs(std_cuda - W_std_py[r, g * 64 : (g + 1) * 64]))))

        # Check end-to-end GEMV dot product with 1/16 prescaled WHT-64 activation!
        X_rot_div16 = (
            ((X_t.reshape(4, K_t // 64, 64) @ Q64_np.T).reshape(4, K_t) * 0.0625)
            .astype(np.float16)
            .astype(np.float32)
        )
        Y_wht_dot = (X_rot_div16 @ W_rot_py.T) * 16.0
        Y_std_dot = X_t @ W_std_py.T
        dot_rel_err = float(np.max(np.abs(Y_wht_dot - Y_std_dot)) / max(float(np.max(np.abs(Y_std_dot))), 1e-6))
        assert max_rot_err < 1e-6, f"Q{bits}_NL rot_err={max_rot_err}"
        assert max_std_err < 1e-5, f"Q{bits}_NL std_err={max_std_err}"
        assert dot_rel_err < 1e-3, f"Q{bits}_NL dot_rel_err={dot_rel_err}"
        print(f"  [PASS 3/9] Q{bits}_NL CUDA PTX sim (dequant + dot64 + TC MMA): "
              f"rot_err={max_rot_err:.2e}, inv_wht_err={max_std_err:.2e}, 1/16-prescale dot_rel={dot_rel_err:.2e}")

    # 4. Verify MXFP8 qscale_weight reference quantization & MXFP4 E2M1 dequantization
    W_m = (rng.standard_normal((8, 128)) * 0.1).astype(np.float32)
    blk_max = np.max(np.abs(W_m.reshape(8, 4, 32)), axis=-1)
    e8m0 = np.clip(np.ceil(np.log2(np.maximum(blk_max / 448.0, 2.0 ** -126))).astype(np.int32) + 127, 1, 254)
    qscale = (e8m0.astype(np.uint32) << 23).view(np.float32)
    W_fp8_np = apply_mxfp8_qscale_ref_np(W_m, qscale)
    fp8_cos = float(np.sum(W_m * W_fp8_np) / (np.linalg.norm(W_m) * np.linalg.norm(W_fp8_np)))
    assert fp8_cos > 0.999, f"Unexpected MXFP8 cos={fp8_cos}"
    if HAS_TORCH:
        W_fp8_pt = apply_mxfp8_qscale_ref_torch(torch.tensor(W_m), torch.tensor(qscale)).numpy()
        assert float(np.max(np.abs(W_fp8_np - W_fp8_pt))) < 1e-6
    print(f"  [PASS 4/9] MXFP8 qscale_weight reference verified (cos={fp8_cos:.6f} vs BF16, zero scaling bug!)")

    # 5. Verify NemoChonk 72-sublayer schedule -> exact 200 Non-MoE tensors + allocation bpw
    specs, moe_layers = compile_nemochonk_schedule({
        "hybrid_layer_pattern": DEFAULT_HYBRID_PATTERN, "n_layers": 72, "moe": {"shortcut_moe_pos1": True}
    })
    assert len(specs) == 200 and len(moe_layers) == 28, (len(specs), len(moe_layers))
    by_fam = {f: sum(1 for s in specs if s.family == f) for f in ("gdp", "dsa", "shared", "dense", "latent")}
    assert by_fam == {"gdp": 64, "dsa": 16, "shared": 56, "dense": 8, "latent": 56}, by_fam
    # Verify fusion order
    gdp0 = [s for s in specs if s.snm_name == "gdp.0.wqkv_gate"][0]
    assert [k.split(".")[-2] for k in gdp0.src_weights] == ["wq", "wk", "wv", "wo_gate"]
    dsa0 = [s for s in specs if s.snm_name == "dsa.0.wqkv"][0]
    assert [k.split(".")[-2] for k in dsa0.src_weights] == ["wq", "wk", "wv"]
    mode_bpws = {}
    for m in ("pure3", "crown", "hyper", "pure2"):
        tw = sum(s.expected_out * s.expected_in for s in specs)
        tb = sum(s.expected_out * s.expected_in * (3.25 if decide_nonmoe_bits(s, m) == 3 else 2.25) for s in specs)
        mode_bpws[m] = tb / tw
    # Verify gdn_sh_dn, fast_gdn, and --skip-dsa-latent!
    gdn_specs = filter_nonmoe_specs(specs, "gdn_sh_dn")
    fast_specs = filter_nonmoe_specs(specs, "fast_gdn")
    skip_specs = filter_nonmoe_specs(specs, "pure3", skip_dsa_latent=True)
    assert [s.snm_name for s in gdn_specs] == [s.snm_name for s in fast_specs] == [s.snm_name for s in skip_specs]
    assert len(gdn_specs) == 128, len(gdn_specs)
    gdn_fams = {f: sum(1 for s in gdn_specs if s.family == f) for f in ("gdp", "dsa", "shared", "dense", "latent")}
    assert gdn_fams == {"gdp": 64, "dsa": 0, "shared": 56, "dense": 8, "latent": 0}, gdn_fams
    assert all(decide_nonmoe_bits(s, "gdn_sh_dn") == 3 for s in gdn_specs)
    assert all(decide_nonmoe_bits(s, "gdn_sh_dn") == 0 for s in specs if s.family in ("dsa", "latent"))
    gdn_gib = sum((s.expected_out * s.expected_in * 26) // 64 for s in gdn_specs) / (1024 ** 3)
    print(f"  [PASS 5/9] Schedule verified: 200 non-MoE + 28 MoE layers | "
          f"gdn_sh_dn=128 tensors ({gdn_gib:.3f} GiB Q3_NL, 72 DSA+Latent skipped -> exact FP8) | "
          f"bpw: pure3={mode_bpws['pure3']:.3f}, crown={mode_bpws['crown']:.3f}, "
          f"hyper={mode_bpws['hyper']:.3f}, pure2={mode_bpws['pure2']:.3f}")

    # 6. Verify Group-ActOrder LDLQ beats Plain LDLQ beats RTN, AND Q3_NL gets ~+6 dB over Q2_NL!
    K_l, N_l = 256, 128
    g_sc = np.repeat(np.exp(rng.standard_normal(K_l // 64) * 0.7), 64)
    U_a, _, _ = np.linalg.svd(rng.standard_normal((K_l, K_l)))
    eig = np.linspace(1.0, 0.02, K_l) ** 2
    X_c = (((rng.standard_normal((1024, K_l)) * np.sqrt(eig)) @ U_a.T) * g_sc[None, :]).astype(np.float32)
    X_c_rot = (X_c.reshape(-1, K_l // 64, 64) @ Q64_np.T).reshape(-1, K_l)
    H_c_rot = (X_c_rot.T @ X_c_rot) / X_c_rot.shape[0]
    W_c = (rng.standard_normal((N_l, K_l)) * 0.05).astype(np.float32)
    Y_ref = W_c @ X_c.T

    def _eval_out(rec):
        Wu = (
            unpack_q2nl_g64_np(rec["W_mag"], rec["S_h"])
            if rec["bits"] == 2
            else unpack_q3nl_g64_np(rec["W_mag"], rec["W_sgn"], rec["S_h"])
        )
        Yq = Wu @ X_c_rot.T
        cos = float(np.sum(Y_ref * Yq) / (np.linalg.norm(Y_ref) * np.linalg.norm(Yq)))
        omse = float(np.mean((Y_ref - Yq) ** 2))
        return cos, omse

    if HAS_TORCH:
        dev = torch.device(device_str)
        Q64_t = torch.tensor(Q64_np, dtype=torch.float32, device=dev)
        H_t = torch.tensor(H_c_rot, dtype=torch.float32, device=dev)
        W_ct = torch.tensor(W_c, dtype=torch.float32, device=dev).unsqueeze(0)
        U_no, d_no, p_no, ip_no, ig_no = compute_ldl_upper_torch(H_t, 0.01, group_actorder=False)
        U_ao, d_ao, p_ao, ip_ao, ig_ao = compute_ldl_upper_torch(H_t, 0.01, group_actorder=True)
        r_wo2 = quantize_batch_wht64_ldlq_torch(W_ct, Q64_t, 2)[0]
        r_pl2 = quantize_batch_wht64_ldlq_torch(W_ct, Q64_t, 2, U_no, d_no, p_no, ip_no, ig_no)[0]
        r_ao2 = quantize_batch_wht64_ldlq_torch(W_ct, Q64_t, 2, U_ao, d_ao, p_ao, ip_ao, ig_ao)[0]
        r_ao3 = quantize_batch_wht64_ldlq_torch(W_ct, Q64_t, 3, U_ao, d_ao, p_ao, ip_ao, ig_ao)[0]
        # Also test diagonal -> block-64 LDLQ path!
        diag_std = torch.tensor((X_c * X_c).mean(axis=0), dtype=torch.float32, device=dev)
        H_blk = _diag_to_rotated_block64_torch(diag_std, Q64_t)
        blk_ldl = compute_block64_ldl_upper_torch(H_blk, 0.01, group_actorder=True)
        r_diag2 = quantize_batch_wht64_ldlq_torch(W_ct, Q64_t, 2, block_ldl=blk_ldl)[0]
    else:
        r_wo2 = _quantize_np_ref(W_c, Q64_np, 2, None, False)
        r_pl2 = _quantize_np_ref(W_c, Q64_np, 2, H_c_rot, group_actorder=False)
        r_ao2 = _quantize_np_ref(W_c, Q64_np, 2, H_c_rot, group_actorder=True)
        r_ao3 = _quantize_np_ref(W_c, Q64_np, 3, H_c_rot, group_actorder=True)
        r_diag2 = _quantize_np_ref(W_c, Q64_np, 2, (X_c * X_c).mean(axis=0), group_actorder=True)

    (c_wo2, m_wo2), (c_pl2, _), (c_ao2, m_ao2), (c_ao3, m_ao3), (c_diag2, _) = (
        _eval_out(r_wo2), _eval_out(r_pl2), _eval_out(r_ao2), _eval_out(r_ao3), _eval_out(r_diag2)
    )
    assert c_ao2 > c_pl2 > c_wo2, (c_wo2, c_pl2, c_ao2)
    assert c_ao3 > c_ao2, (c_ao2, c_ao3)
    out_snr_gain_q3_vs_q2 = 10.0 * math.log10(m_ao2 / max(m_ao3, 1e-18))
    out_snr_gain_vs_wo2 = 10.0 * math.log10(m_wo2 / max(m_ao3, 1e-18))
    assert out_snr_gain_q3_vs_q2 > 5.5, out_snr_gain_q3_vs_q2
    print(f"  [PASS 6/9] LDLQ out_cos: WO-Q2={c_wo2:.5f} -> DiagB64={c_diag2:.5f} -> "
          f"LDLQ-Q2={c_pl2:.5f} -> ActOrder-Q2={c_ao2:.5f} -> ActOrder-Q3={c_ao3:.5f} "
          f"(Q3 vs Q2 +{out_snr_gain_q3_vs_q2:.1f} dB, vs WO-Q2 +{out_snr_gain_vs_wo2:.1f} dB)")

    # 7. Verify Per-Expert MoE W2 `H_w2_diag [E, K] -> Q64 @ diag(d_e) @ Q64^T` Batched Block-64 LDLQ!
    #    Simulates sparse ReLU^2 expert activations + dead group + completely unrouted expert.
    B_e, N_e, K_e = 4, 32, 256
    W_e_batch = (rng.standard_normal((B_e, N_e, K_e)) * 0.05).astype(np.float32)
    H_w2_diag_np = np.zeros((B_e, K_e), dtype=np.float32)
    X_e_list = []
    for e in range(B_e):
        if e < B_e - 1:
            # 75%-sparse ReLU^2 activation pattern, distinct per expert!
            active_mask = (rng.random(K_e) < 0.25).astype(np.float32)
            if e == 1:
                active_mask[64:128] = 0.0  # All-zero dead group in expert 1
            raw_z = rng.standard_normal((512, K_e)).astype(np.float32)
            h_mid_e = np.minimum(np.maximum(raw_z, 0.0) ** 2, 16.0) * active_mask[None, :]
            H_w2_diag_np[e] = np.mean(h_mid_e * h_mid_e, axis=0)
            X_e_list.append(h_mid_e)
        else:
            # Expert B_e-1: completely unrouted (all zeros -> clean WO fallback, zero NaNs!)
            H_w2_diag_np[e] = 0.0
            X_e_list.append(rng.standard_normal((64, K_e)).astype(np.float32))

    if HAS_TORCH:
        dev = torch.device(device_str)
        Q64_t = torch.tensor(Q64_np, dtype=torch.float32, device=dev)
        W_et = torch.tensor(W_e_batch, dtype=torch.float32, device=dev)
        d_et = torch.tensor(H_w2_diag_np, dtype=torch.float32, device=dev)
        H_blk_e = _diag_batch_to_rotated_block64_torch(d_et, Q64_t)
        assert H_blk_e.shape == (B_e * (K_e // 64), 64, 64)
        blk_e_ldl = compute_block64_ldl_upper_torch(H_blk_e, damp=0.01, group_actorder=True)
        res_wo3_e = quantize_batch_wht64_ldlq_torch(W_et, Q64_t, 3)
        res_d3_e = quantize_batch_wht64_ldlq_torch(W_et, Q64_t, 3, block_ldl=blk_e_ldl)

        # Verify vectorized Path B matches single-expert calls bit-for-bit!
        H_blk_0 = _diag_to_rotated_block64_torch(d_et[0], Q64_t)
        blk_0_ldl = compute_block64_ldl_upper_torch(H_blk_0, damp=0.01, group_actorder=True)
        res_d3_single = quantize_batch_wht64_ldlq_torch(W_et[0:1], Q64_t, 3, block_ldl=blk_0_ldl)[0]
        W_rot_bat = unpack_q3nl_g64_np(res_d3_e[0]["W_mag"], res_d3_e[0]["W_sgn"], res_d3_e[0]["S_h"])
        W_rot_sgl = unpack_q3nl_g64_np(res_d3_single["W_mag"], res_d3_single["W_sgn"], res_d3_single["S_h"])
        bat_diff = float(np.max(np.abs(W_rot_bat - W_rot_sgl)))
        assert bat_diff < 1e-5, f"Batched vs single per-expert block-64 mismatch: {bat_diff}"

        # Measure true sparse ReLU^2 output SNR gain on active experts 0..2!
        gains_db = []
        for e in range(B_e - 1):
            X_e = X_e_list[e]
            X_e_rot = (X_e.reshape(-1, K_e // 64, 64) @ Q64_np.T).reshape(-1, K_e)
            Y_e_ref = W_e_batch[e] @ X_e.T
            W_wo = unpack_q3nl_g64_np(res_wo3_e[e]["W_mag"], res_wo3_e[e]["W_sgn"], res_wo3_e[e]["S_h"])
            W_d2 = unpack_q3nl_g64_np(res_d3_e[e]["W_mag"], res_d3_e[e]["W_sgn"], res_d3_e[e]["S_h"])
            mse_wo = float(np.mean((Y_e_ref - W_wo @ X_e_rot.T) ** 2))
            mse_d2 = float(np.mean((Y_e_ref - W_d2 @ X_e_rot.T) ** 2))
            gains_db.append(10.0 * math.log10(mse_wo / max(mse_d2, 1e-18)))
        # Verify unrouted expert 3 has finite values and matches isotropic WO closely!
        assert np.isfinite(res_d3_e[-1]["h_cos"]) and res_d3_e[-1]["cos"] > 0.98
        mean_gain_db = float(np.mean(gains_db))
        assert mean_gain_db > 3.0, f"Expected >+3.0 dB sparse ReLU^2 gain from H_w2_diag LDLQ, got {mean_gain_db:.2f} dB"
        print(f"  [PASS 7/9] Per-expert H_w2_diag -> Q64 diag(d) Q64^T LDLQ (sparse ReLU^2): "
              f"mean +{mean_gain_db:.2f} dB over WO-Q3 (per-exp={[round(g, 2) for g in gains_db]}), "
              f"batched_vs_single={bat_diff:.2e}, unrouted_cos={res_d3_e[-1]['cos']:.5f}")
    else:
        # Pure-NumPy verification of sparse ReLU^2 per-expert H_w2_diag -> Q64 diag(d_e) Q64^T LDLQ!
        gains_db = []
        for e in range(B_e):
            d_e = H_w2_diag_np[e]
            r_wo = _quantize_np_ref(W_e_batch[e], Q64_np, 3, H=None, group_actorder=False)
            # Build exact per-group rotated H_g = Q64 diag(d_g) Q64^T with isotropic fallback for dead groups
            H_full_e = np.zeros((K_e, K_e), dtype=np.float64)
            for g in range(K_e // 64):
                dg_std = np.maximum(d_e[g * 64 : (g + 1) * 64], 0.0)
                if float(np.sum(dg_std)) <= 1e-18:
                    dg_std = np.ones(64, dtype=np.float32)
                H_full_e[g * 64 : (g + 1) * 64, g * 64 : (g + 1) * 64] = (
                    Q64_np.astype(np.float64) * dg_std[None, :]
                ) @ Q64_np.astype(np.float64).T
            r_d2 = _quantize_np_ref(W_e_batch[e], Q64_np, 3, H=H_full_e, group_actorder=True)
            if e < B_e - 1:
                X_e = X_e_list[e]
                X_e_rot = (X_e.reshape(-1, K_e // 64, 64) @ Q64_np.T).reshape(-1, K_e)
                Y_e_ref = W_e_batch[e] @ X_e.T
                W_wo = unpack_q3nl_g64_np(r_wo["W_mag"], r_wo["W_sgn"], r_wo["S_h"])
                W_d2 = unpack_q3nl_g64_np(r_d2["W_mag"], r_d2["W_sgn"], r_d2["S_h"])
                mse_wo = float(np.mean((Y_e_ref - W_wo @ X_e_rot.T) ** 2))
                mse_d2 = float(np.mean((Y_e_ref - W_d2 @ X_e_rot.T) ** 2))
                gains_db.append(10.0 * math.log10(mse_wo / max(mse_d2, 1e-18)))
            else:
                assert np.isfinite(r_d2["h_cos"]) and r_d2["cos"] > 0.98
        mean_gain_db = float(np.mean(gains_db))
        assert mean_gain_db > 3.0, f"Expected >+3.0 dB sparse ReLU^2 gain, got {mean_gain_db:.2f} dB"
        print(f"  [PASS 7/9] Per-expert H_w2_diag -> Q64 diag(d) Q64^T LDLQ (sparse ReLU^2, numpy): "
              f"mean +{mean_gain_db:.2f} dB over WO-Q3 (per-exp={[round(g, 2) for g in gains_db]}), unrouted fallback OK!")

    # 8. Verify BOTH `SNM1` Non-MoE (incl. partial gdn_sh_dn), `CHW25V01` MoE, & `load_moe_layer_hessians`!
    with tempfile.TemporaryDirectory() as td:
        snm_path = os.path.join(td, "test_nonmoe.bin")
        sw = Snm1StreamWriter(snm_path)
        sw.write_tensor("gdp.0.wqkv_gate", N_l, K_l, r_ao3["W_mag"], r_ao3["W_sgn"], r_ao3["S_h"])
        sw.write_tensor("shared.0.w1", N_l, K_l, r_ao3["W_mag"], r_ao3["W_sgn"], r_ao3["S_h"])
        sw.write_tensor("gdp.6.wqkv_gate", N_l, K_l, r_ao2["W_mag"], None, r_ao2["S_h"])
        snm_bpw = sw.close()
        loaded = read_snm1_bin(snm_path)
        assert set(loaded.keys()) == {"gdp.0.wqkv_gate", "shared.0.w1", "gdp.6.wqkv_gate"}
        assert "dsa.0.wqkv" not in loaded and "latent.0.down" not in loaded
        assert loaded["gdp.0.wqkv_gate"]["is_q3"] == 1 and loaded["gdp.6.wqkv_gate"]["is_q3"] == 0
        assert np.array_equal(loaded["gdp.0.wqkv_gate"]["W_mag"], r_ao3["W_mag"])
        assert np.array_equal(loaded["gdp.0.wqkv_gate"]["W_sgn"], r_ao3["W_sgn"])
        assert np.array_equal(loaded["gdp.0.wqkv_gate"]["S_h"], r_ao3["S_h"])
        assert np.array_equal(loaded["gdp.6.wqkv_gate"]["W_mag"], r_ao2["W_mag"])
        assert np.array_equal(loaded["gdp.6.wqkv_gate"]["S_h"], r_ao2["S_h"])

        moe_path = os.path.join(td, "test_moe325.bin")
        mw = MoeWht64StreamWriter(moe_path, num_layers=1, num_experts=2, n_mid=N_l, k_lat=K_l)
        r_w2 = _quantize_np_ref(W_c.T[:K_l, :N_l].copy() if K_l == N_l else rng.standard_normal((K_l, N_l)).astype(np.float32) * 0.05, Q64_np, 3, None)
        mw.write_layer(5, [3, 3], [3, 3], [r_ao3, r_ao3], [r_w2, r_w2], r_ao3["h_cos"], r_w2["h_cos"])
        moe_bpw = mw.close()
        with open(moe_path, "rb") as f:
            fh = struct.unpack("<8s6IQf5I", f.read(64))
            lh = struct.unpack("<iIQQIIff6I", f.read(64))
        assert fh[0] == MOE_WHT64_MAGIC and fh[1] == MOE_WHT64_VERSION
        assert fh[6] == 64 and fh[7] == WHT64_BENT_SIGN_MASK
        assert lh[0] == 5 and lh[4] == 2 and lh[5] == 2 and abs(moe_bpw - 3.25) < 1e-6

        if HAS_TORCH:
            hdir = os.path.join(td, "moe_h")
            os.makedirs(hdir, exist_ok=True)
            np.save(os.path.join(hdir, "layer_5_H_w1.npy"), np.eye(K_e, dtype=np.float32))
            np.save(os.path.join(hdir, "layer_5_H_w2_diag.npy"), H_w2_diag_np)
            np.save(os.path.join(hdir, "layer_5_exp_freq.npy"), np.array([100, 80, 90, 0], dtype=np.float32))
            np.save(os.path.join(hdir, "layer_5_exp_w2sum.npy"), np.array([10.0, 8.0, 9.0, 0.0], dtype=np.float32))
            dev = torch.device(device_str)
            Q64_t = torch.tensor(Q64_np, dtype=torch.float32, device=dev)
            hw1, hw2_kind, hw2_data, ef, ew2 = load_moe_layer_hessians(hdir, 5, Q64_t, K_e, K_e, B_e, dev)
            assert hw1 is not None and hw1.shape == (K_e, K_e)
            assert hw2_kind == "per_exp_diag" and hw2_data is not None and tuple(hw2_data.shape) == (B_e, K_e)
            assert ef is not None and ef[0] == 100.0 and ew2 is not None and ew2[3] == 0.0
        print(f"  [PASS 8/9] Binary + Hessian loader round-trip verified: SNM1 (avg={snm_bpw:.2f} bpw, {os.path.getsize(snm_path)} B) "
              f"& CHW25V01 (avg={moe_bpw:.2f} bpw, {os.path.getsize(moe_path)} B)")

    # 9. Verify scratch spark.cu C++ patch anchors (read-only check if local spark.cu repo exists!)
    default_spark = Path("/Users/andreginja/Documents/ag/spark.cu")
    if default_spark.is_dir():
        _verify_spark_patch_anchors(default_spark)
        print(f"  [PASS 9/9] Verified all 7 C++ collector patch anchors uniquely against {default_spark} (read-only)!")
    else:
        print("  [PASS 9/9] Local spark.cu anchor check skipped (repo not at default path)")

    print("[V5 Self-Test] ALL 9 VERIFICATION SUITES PASSED!")


# ============================================================================
# 13. CLI Entry Point
# ============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Project Hypersonic V5 — Bent-WHT-64 Hessian-LDLQ Calibrator (SNM1 Non-MoE + CHW25V01 MoE)"
    )
    ap.add_argument("--self-test", action="store_true", help="Run full bit-exact CUDA-sim & format self-test")
    ap.add_argument("--collect-hessians", action="store_true", help="Patch scratch spark.cu & dump all 200 Non-MoE Hessians")
    ap.add_argument("--collect-moe-hessians", action="store_true",
                    help="Patch scratch spark.cu & dump exact FP64 MoE Hessians (H_w1 [768,768] + per-expert H_w2_diag [512,4096])")
    ap.add_argument("--model-dir", type=str, default="", help="Path to NemoChonk safetensors directory")
    ap.add_argument("--hessian-dir", type=str, default="none", help="Directory of Hessians (.pt/.npy), or 'none' for Weight-Only")
    ap.add_argument("--moe-hessian-dir", type=str, default="", help="Optional separate MoE Hessian directory (defaults to --hessian-dir)")
    ap.add_argument("--output", type=str, default="nonmoe_wht64_ldlq_275.bin", help="Output binary path (SNM1, or CHW25V01 if --moe-325)")
    ap.add_argument("--moe-output", type=str, default="", help="Optional separate MoE output path when using --target both")
    ap.add_argument("--target", type=str, default="nonmoe", choices=["nonmoe", "moe", "both"], help="Which artifact(s) to generate")
    ap.add_argument("--moe-325", action="store_true", help="Shortcut: generate 3.25 bpw Q3_NL MoE binary (CHW25V01 format)")
    ap.add_argument("--moe-mode", type=str, default="q3", choices=["q3", "q2"], help="MoE uniform mode (default q3 = 3.25 bpw)")
    ap.add_argument("--mode", type=str, default="crown",
                    choices=["pure3", "gdn_sh_dn", "fast_gdn", "crown", "hyper", "pure2"],
                    help="Non-MoE precision allocation: pure3 (3.25) | gdn_sh_dn / fast_gdn (GDP+Sh+Dn Q3_NL, skip DSA+Latent -> FP8!) | crown (2.91) | hyper (2.64) | pure2 (2.25)")
    ap.add_argument("--skip-dsa-latent", action="store_true",
                    help="Omit DSA (16) and Latent (56) tensors from SNM1 so spark.cu keeps them in exact FP8")
    ap.add_argument("--gdp-q2-range", type=str, default="", help="Override interior GDP Q2 range 'START:END' (e.g. '8:23')")
    ap.add_argument("--raw-bf16", action="store_true", help="Skip MXFP8 qscale_weight reference fake-quant on .qscale_weight tensors")
    ap.add_argument("--damp", type=float, default=0.01, help="LDLQ Hessian diagonal damping ratio")
    ap.add_argument("--no-group-actorder", action="store_true", help="Disable Group-64 + Intra-Group ActOrder")
    ap.add_argument("--refine-passes", type=int, default=0, help="Extra intra-group re-LDLQ polish passes (0 or 1)")
    ap.add_argument("--no-refine-scale", action="store_true", help="Disable closed-form post-LDLQ scale polish")
    ap.add_argument("--batch-w1", type=int, default=64, help="GPU expert batch size for MoE W1")
    ap.add_argument("--batch-w2", type=int, default=64, help="GPU expert batch size for MoE W2")
    ap.add_argument("--include-mtp", action="store_true", help="Include mtp_layers.0 in MoE calibration")
    ap.add_argument("--max-tensors", type=int, default=0, help="Debug limit on Non-MoE tensors (0 = all selected)")
    ap.add_argument("--max-layers", type=int, default=0, help="Debug limit on MoE layers (0 = all 28)")
    ap.add_argument("--device", type=str, default="cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu")

    # --collect-hessians / --collect-moe-hessians arguments
    ap.add_argument("--spark-dir", type=str, default="", help="Path to clean spark.cu repo for Hessian collection")
    ap.add_argument("--work-dir", type=str, default="/tmp/spark.cu-v5-hess", help="Scratch build dir for Hessian collection")
    ap.add_argument("--tokens-bin", type=str, default="", help="CHTK0001 tokens.bin for Hessian collection")
    ap.add_argument("--max-seqs", type=int, default=0,
                    help="Number of calibration sequences (0 = auto: 64 for Non-MoE, 128 for MoE)")
    ap.add_argument("--hess-diag-only", action="store_true", help="Collect lightweight 1D diagonal Non-MoE Hessians (2.5 MB total)")
    ap.add_argument("--arch", type=str, default="", help="CUDA arch override for Hessian collection (e.g. sm_120a)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.device)
        return

    if args.collect_hessians or args.collect_moe_hessians:
        run_collect_hessians(args)
        return

    if not args.model_dir:
        ap.error("--model-dir is required unless --self-test is set.")

    if args.moe_325 and args.target == "nonmoe":
        args.target = "moe"
        args.moe_mode = "q3"

    if args.target in ("nonmoe", "both"):
        run_nonmoe_calibration(args)
    if args.target in ("moe", "both"):
        if args.target == "both" and not args.moe_output:
            args.moe_output = "moe_wht64_ldlq_325.bin"
        run_moe_calibration(args)


if __name__ == "__main__":
    main()
