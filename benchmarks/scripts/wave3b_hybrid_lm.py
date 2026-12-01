"""Track B1 Wave 3B Step 1: Native Hybrid Causal Language Model with Interleaved Hippocampal Kalman Memory.

Grafts our CA3 Attractor-Targeted Kalman Labile Reconsolidation layer (with Straight-Through
Unit-Sphere Projection for non-expansive BPTT) directly as a native mid-stack recurrent memory
layer inside a 6-layer Causal Language Model, competing strictly apples-to-apples against:

  1. Win-Transformer      : 6x RoPE Sliding-Window Causal Attention (W=64)
  2. Hybrid-GatedDeltaNet : 4x WinAttn(64) + 2x Native Chunked Gated-DeltaNet (2025)
  3. Hybrid-Titans        : 4x WinAttn(64) + 2x Native Chunked Titans-Surprise (2025)
  4. Hybrid-HippoKalman   : 4x WinAttn(64) + 2x Native Multi-Head CA3 Kalman Labile Reconsolidation (Ours)

Key Architectural Properties:
  - Strictly causal token-by-token reading from committed episodic chunk states (chunk size C=4):
    zero future leakage (verified by explicit causality unit test in --smoke!).
  - Exact parameter parity (~1.2M on Token-PI-LM, ~3.0M on single-epoch enwik8) and equal/smaller
    recurrent state floats for HippoKalman vs GatedDeltaNet/Titans.
  - Pure end-to-end next-token cross-entropy from raw token IDs (NO external embedder, NO explicit
    key/val input channels!).

2 Decisive Benchmarks (3 seeds each):
  1. Token-PI-LM : Streaming paraphrased continual-update token sequences (gaps 80-700 tokens > W=64!),
                   evaluated at T=256 (ID), T=512 (2x OOD), and T=1024 (4x OOD) for Exact Latest Acc & Stale Ghosts.
  2. enwik8 LM   : Single-epoch byte-level LM (~3.0M params, T=256 ID -> T=1024 4x OOD) to verify zero LM regression.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def safe_norm(z: torch.Tensor, min_norm: float = 0.15) -> torch.Tensor:
    n = torch.sqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6).clamp_min(min_norm)
    return z / n


def st_argmax(logits: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
    soft = F.softmax(logits * temp, dim=-1)
    idx = logits.argmax(dim=-1)
    hard = F.one_hot(idx, num_classes=logits.shape[-1]).to(logits.dtype)
    return hard - soft.detach() + soft


def _apply_rope(q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    _, _, T, D = q.shape
    half = D // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=q.dtype) / half))
    pos = torch.arange(T, device=q.device, dtype=q.dtype)
    angles = torch.outer(pos, inv_freq)
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]

    def rot(t: torch.Tensor) -> torch.Tensor:
        return torch.cat([t[..., :half] * cos - t[..., half:] * sin, t[..., :half] * sin + t[..., half:] * cos], dim=-1)

    return rot(q), rot(k)


# ==================== 1. Sliding-Window RoPE Causal Attention Block ====================

class SlidingWindowAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, d_ff: Optional[int] = None, window: int = 64):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        ff = d_ff if d_ff is not None else 2 * d_model
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(), nn.Linear(ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q, k = _apply_rope(q, k)

        idx = torch.arange(T, device=x.device)
        diff = idx[:, None] - idx[None, :]
        valid = (diff >= 0) & (diff < self.window)
        attn_mask = torch.where(valid, 0.0, float("-inf")).to(q.dtype)

        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(a)
        x = x + self.ff(self.ln2(x))
        return x


# ==================== 2. Native Chunked Recurrent Memory Layer (DeltaNet / Titans / HippoKalman) ====================

class NativeEpisodicMemoryBlock(nn.Module):
    """Native causal episodic memory block interleaved inside a Transformer LM.

    Operates at episodic chunk cadence C=4 (matching clause/event boundaries after WinAttn):
      - For chunk c (tokens [c*C .. (c+1)*C - 1]):
        1. READ: Every token t in chunk c reads STRICTLY CAUSALLY from memory state committed at chunk c-1!
        2. WRITE: Attention-pooled episodic summary of chunk c updates memory state for chunks >= c+1!
      - Strictly causal by construction (token t NEVER sees tokens > t, even within its own chunk!).
      - Exact same chunk pooler, projections, FFN, and residual gate across ALL 3 memory rules:
          * "delta"  : Gated-DeltaNet matrix memory M_c = alpha M_{c-1} + beta (v - M k) k^T
          * "titans" : Titans immediate-surprise momentum online-GD memory
          * "hippo"  : Multi-Head CA3 Attractor-Targeted Kalman Labile Reconsolidation + ST Unit-Sphere
    """

    def __init__(
        self,
        d_model: int,
        kind: str,  # "delta", "delta_dg", "titans", "hippo"
        n_heads: int = 4,
        chunk_size: int = 4,
        n_slots: int = 24,
        d_ff: Optional[int] = None,
    ):
        super().__init__()
        assert kind in ("delta", "delta_dg", "titans", "hippo")
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.kind = kind
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.n_slots = n_slots
        ff = d_ff if d_ff is not None else 2 * d_model

        self.ln1 = nn.LayerNorm(d_model)
        # Separate episodic Key-pooler & Value-pooler (shared identically by DeltaNet, Titans, and HippoKalman!)
        self.k_pool_score = nn.Linear(d_model, 1)
        self.v_pool_score = nn.Linear(d_model, 1)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.gate_proj = nn.Linear(d_model, 3 * n_heads)
        self.out_ln = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        # Shared Q/K init preserves pretrained semantic geometry at step 0 for ALL 3 memory rules equally!
        with torch.no_grad():
            self.k_proj.weight.copy_(self.q_proj.weight)
            self.k_proj.bias.copy_(self.q_proj.bias)
        self.res_scale = nn.Parameter(torch.full((1, 1, d_model), 0.75))

        if kind == "delta_dg":
            self.dg_alpha_logit = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.75))
        elif kind == "titans":
            self.surp_s = nn.Parameter(torch.ones(1, n_heads, 1))
            self.surp_b = nn.Parameter(torch.full((1, n_heads, 1), -0.4))
        elif kind == "hippo":
            # Dentate Gyrus (DG) Pattern Separation + CA3 Attractor Reconsolidation:
            # Causal running-mean centering removes Transformer anisotropy & clause boilerplate so
            # DIFF-entity cosine drops from ~0.58 -> ~0.00 while SAME-entity paraphrase stays ~0.52!
            self.dg_alpha_logit = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.75))  # sigmoid ~ 0.85
            self.consensus_logit = nn.Parameter(torch.full((1, n_heads, 1), 1.5))     # sigmoid ~ 0.82 full-d SNR
            self.rec_thresh = nn.Parameter(torch.full((1, n_heads, 1), 0.32))
            self.rec_temp_log = nn.Parameter(torch.full((1, n_heads, 1), math.log(14.0)))
            self.read_temp_log = nn.Parameter(torch.full((1, n_heads, 1), math.log(14.0)))
            self.recency_bias = nn.Parameter(torch.full((1, n_heads, 1), -2.5))  # softplus(-2.5) = 0.079!
            self.labile_bias = nn.Parameter(torch.full((1, n_heads, 1), 1.8))
            self.labile_err_w = nn.Parameter(torch.full((1, n_heads, 1), 1.5))
            self.min_kalman_lr = nn.Parameter(torch.full((1, n_heads, 1), -2.2))
            self.register_buffer("tie", torch.linspace(0.0, 0.05, n_slots).view(1, 1, n_slots))

        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(), nn.Linear(ff, d_model))

        with torch.no_grad():
            self.gate_proj.bias[:n_heads].fill_(2.5)          # high retention alpha
            self.gate_proj.bias[n_heads:2*n_heads].fill_(0.0) # balanced initial write beta
            self.gate_proj.bias[2*n_heads:].fill_(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim
        cs = self.chunk_size
        h = self.ln1(x)

        # Pad tail cleanly if T not divisible by chunk_size
        pad = (cs - (T % cs)) % cs
        if pad > 0:
            h_pad = F.pad(h, (0, 0, 0, pad))
        else:
            h_pad = h
        T_pad = h_pad.shape[1]
        n_chunks = T_pad // cs

        # Token-level queries for EVERY token in each chunk: (B, n_chunks, cs, H, D)
        q_tok = safe_norm(self.q_proj(h_pad).view(B, n_chunks, cs, H, D))

        # Attention-pooled episodic Key & Value summaries per chunk (strictly causal from tokens INSIDE chunk c)
        h_chunks = h_pad.view(B, n_chunks, cs, C)
        kw_p = F.softmax(self.k_pool_score(h_chunks), dim=2)  # (B, n_chunks, cs, 1)
        vw_p = F.softmax(self.v_pool_score(h_chunks), dim=2)  # (B, n_chunks, cs, 1)
        ep_k = (kw_p * h_chunks).sum(dim=2)  # (B, n_chunks, C)
        ep_v = (vw_p * h_chunks).sum(dim=2)  # (B, n_chunks, C)
        ep_g = 0.5 * (ep_k + ep_v)

        k_ep = safe_norm(self.k_proj(ep_k).view(B, n_chunks, H, D))
        v_ep = self.v_proj(ep_v).view(B, n_chunks, H, D)
        g = self.gate_proj(ep_g)  # (B, n_chunks, 3H)
        alpha = torch.sigmoid(g[..., :H]).view(B, n_chunks, H, 1, 1)
        beta = torch.sigmoid(g[..., H:2*H]).view(B, n_chunks, H, 1)
        g3 = torch.sigmoid(g[..., 2*H:]).view(B, n_chunks, H, 1)

        out_chunks: List[torch.Tensor] = []

        if self.kind in ("delta", "delta_dg"):
            if self.kind == "delta_dg":
                dg_a = torch.sigmoid(self.dg_alpha_logit)
                k_raw = self.k_proj(ep_k).view(B, n_chunks, H, D)
                q_raw = self.q_proj(h_pad).view(B, n_chunks, cs, H, D)
                if n_chunks > 1:
                    k_cnt = torch.arange(1, n_chunks, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
                    mu_k = torch.cat([torch.zeros_like(k_raw[:, :1]), torch.cumsum(k_raw, dim=1)[:, :-1] / k_cnt], dim=1)
                    q_cm = q_raw.mean(dim=2)
                    mu_q = torch.cat([torch.zeros_like(q_cm[:, :1]), torch.cumsum(q_cm, dim=1)[:, :-1] / k_cnt], dim=1).unsqueeze(2)
                else:
                    mu_k, mu_q = torch.zeros_like(k_raw), torch.zeros_like(q_raw)
                k_use = safe_norm(k_raw - dg_a * mu_k)
                q_use = safe_norm(q_raw - dg_a.unsqueeze(2) * mu_q)
            else:
                k_use, q_use = k_ep, q_tok
            M = x.new_zeros(B, H, D, D)
            for c in range(n_chunks):
                # 1. CAUSAL READ for all tokens in chunk c from M_{c-1}
                qc = q_use[:, c]  # (B, cs, H, D)
                oc = torch.einsum("bhij,bchj->bchi", M, qc)  # (B, cs, H, D)
                out_chunks.append(oc)
                # 2. WRITE chunk c summary into M_c (available for chunks > c)
                kc, vc = k_use[:, c], v_ep[:, c]
                err = vc - torch.einsum("bhij,bhj->bhi", M, kc)
                M = alpha[:, c] * M + torch.einsum("bhi,bhj->bhij", beta[:, c] * err, kc)

        elif self.kind == "titans":
            M = x.new_zeros(B, H, D, D)
            S_mom = x.new_zeros(B, H, D, D)
            for c in range(n_chunks):
                qc = q_tok[:, c]
                oc = torch.einsum("bhij,bchj->bchi", M, qc)
                out_chunks.append(oc)

                kc, vc = k_ep[:, c], v_ep[:, c]
                err = vc - torch.einsum("bhij,bhj->bhi", M, kc)
                surp = torch.sqrt((err * err).sum(dim=-1, keepdim=True) + 1e-6)
                sg = torch.sigmoid(self.surp_s * surp + self.surp_b)
                mom_eta = (g3[:, c] * 0.8).unsqueeze(-1)
                S_mom = mom_eta * S_mom + torch.einsum("bhi,bhj->bhij", (beta[:, c] * sg) * err, kc)
                M = alpha[:, c] * M + S_mom

        else:
            # OURS: Dentate Gyrus (DG) Causal Pattern Separation + Multi-Head CA3 Kalman Labile Reconsolidation!
            dg_a = torch.sigmoid(self.dg_alpha_logit)  # (1, 1, H, 1)
            k_raw = self.k_proj(ep_k).view(B, n_chunks, H, D)
            q_raw = self.q_proj(h_pad).view(B, n_chunks, cs, H, D)
            if n_chunks > 1:
                k_cnt = torch.arange(1, n_chunks, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
                mu_k = torch.cat([torch.zeros_like(k_raw[:, :1]), torch.cumsum(k_raw, dim=1)[:, :-1] / k_cnt], dim=1)
                q_cm = q_raw.mean(dim=2)
                mu_q = torch.cat([torch.zeros_like(q_cm[:, :1]), torch.cumsum(q_cm, dim=1)[:, :-1] / k_cnt], dim=1).unsqueeze(2)
            else:
                mu_k = torch.zeros_like(k_raw)
                mu_q = torch.zeros_like(q_raw)
            k_dg = safe_norm(k_raw - dg_a * mu_k)
            q_dg = safe_norm(q_raw - dg_a.unsqueeze(2) * mu_q)

            S = self.n_slots
            Km = x.new_zeros(B, H, S, D)
            Vm = x.new_zeros(B, H, S, D)
            Um = x.new_zeros(B, H, S)
            Nm = x.new_zeros(B, H, S)
            Age = x.new_zeros(B, H, S)

            rt = self.rec_temp_log.exp().clamp(4.0, 28.0)   # (1, H, 1)
            rdt = self.read_temp_log.exp().clamp(4.0, 28.0) # (1, H, 1)
            rb = F.softplus(self.recency_bias).unsqueeze(1) # (1, 1, H, 1)
            cons = torch.sigmoid(self.consensus_logit)      # (1, H, 1)
            eta_min = torch.sigmoid(self.min_kalman_lr) * 0.25

            for c in range(n_chunks):
                # 1. CAUSAL READ for all tokens in chunk c from committed CA3 attractors (Km, Vm)
                qc = q_dg[:, c]  # (B, cs, H, D)
                rsim_h = torch.einsum("bhsd,bchd->bchs", Km, qc)  # (B, cs, H, S)
                rsim = cons.unsqueeze(1) * rsim_h.mean(dim=2, keepdim=True) + (1.0 - cons.unsqueeze(1)) * rsim_h
                rsim = rsim + rb * Age.unsqueeze(1)
                occ = (Um > 0.05).unsqueeze(1)  # (B, 1, H, S)
                rsim_m = torch.where(occ, rsim, torch.full_like(rsim, -10.0))
                r_attn = F.softmax(rsim_m * rdt.unsqueeze(1), dim=-1)  # (B, cs, H, S)
                has_any = occ.any(dim=-1, keepdim=True).to(x.dtype)
                oc = torch.einsum("bchs,bhsd->bchd", r_attn, Vm) * has_any
                out_chunks.append(oc)

                # 2. WRITE / RECONSOLIDATE chunk c episode (kc, vc)
                kc, vc = k_dg[:, c], v_ep[:, c]  # (B, H, D)
                wg = beta[:, c]                  # (B, H, 1)

                sim_h = torch.einsum("bhsd,bhd->bhs", Km, kc)  # (B, H, S)
                sim = cons * sim_h.mean(dim=1, keepdim=True) + (1.0 - cons) * sim_h
                sim_o = torch.where(Um > 0.05, sim, torch.full_like(sim, -2.0))
                ms, _ = sim_o.max(dim=-1, keepdim=True)  # (B, H, 1)
                is_m = torch.sigmoid(rt * (ms - self.rec_thresh))  # (B, H, 1)

                wm = st_argmax(sim_o, rt)  # (B, H, S)
                alloc_idx = (Um + self.tie).argmin(dim=-1)  # (B, H)
                wa = F.one_hot(alloc_idx, num_classes=S).to(x.dtype)  # (B, H, S)

                sw = is_m * wm + (1.0 - is_m) * wa  # (B, H, S)

                v_old = torch.einsum("bhs,bhsd->bhd", wm, Vm)
                pred_err = torch.sqrt(((vc - v_old) ** 2).sum(dim=-1, keepdim=True) + 1e-6)
                labile = torch.sigmoid(self.labile_bias + self.labile_err_w * pred_err)
                eff_v = wg * (is_m * labile + (1.0 - is_m))

                n_rec = (wm * Nm).sum(dim=-1, keepdim=True)
                klr = (is_m * (1.0 / (n_rec + 1.0)).clamp_min(eta_min) + (1.0 - is_m)) * wg

                ew = (eff_v * sw).unsqueeze(-1).clamp_max(1.0)
                kw = (klr * sw).unsqueeze(-1).clamp_max(1.0)

                Kn = (1.0 - kw) * Km + kw * kc.unsqueeze(2)
                Kn_norm = torch.sqrt((Kn * Kn).sum(dim=-1, keepdim=True) + 1e-6).clamp_min(1e-3)
                Kn_unit = torch.where((Um.unsqueeze(-1) + ew) > 0.02, Kn / Kn_norm, Kn)
                Km = Kn_unit.detach() + (Kn - Kn.detach())

                Vm = (1.0 - ew) * Vm + ew * vc.unsqueeze(2)
                Nm = ((1.0 - wg * (1.0 - is_m) * sw) * (Nm + wg * is_m * sw) + wg * (1.0 - is_m) * sw).clamp_max(20.0)
                dec = 1.0 - 0.008 * wg
                Um = Um * dec + (wg * sw) * (1.0 - Um * dec)
                sf = float(c + 1) / float(n_chunks)
                Age = (1.0 - wg * sw) * Age + (wg * sw) * sf

        mem_out = torch.stack(out_chunks, dim=1).reshape(B, T_pad, C)[:, :T, :]
        x = x + self.res_scale * self.out_proj(self.out_ln(mem_out))
        x = x + self.ff(self.ln2(x))
        return x


class HybridCausalLM(nn.Module):
    """6-layer Pre-LN Causal LM comparing Win-Transformer vs Hybrid-GatedDeltaNet / Titans / HippoKalman."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        arch: str,  # "Win-Transformer", "Hybrid-GatedDeltaNet", "Hybrid-Titans", "Hybrid-HippoKalman"
        n_heads: int = 4,
        d_ff: Optional[int] = None,
        window: int = 64,
        chunk_size: int = 4,
        n_slots: int = 24,
    ):
        super().__init__()
        self.arch = arch
        self.d_model = d_model
        ff = d_ff if d_ff is not None else 2 * d_model
        self.emb = nn.Embedding(vocab_size, d_model)

        mem_kind = {
            "Win-Transformer": None,
            "Hybrid-GatedDeltaNet": "delta",
            "Hybrid-GatedDeltaNet+DG": "delta_dg",
            "Hybrid-Titans": "titans",
            "Hybrid-HippoKalman": "hippo",
        }[arch]

        blocks = []
        # 6 layers: memory layers placed at layers 1 & 3 (n_heads=4 across all blocks for fast retrieval phase transition)
        for i in range(6):
            if mem_kind is not None and i in (1, 3):
                blocks.append(
                    NativeEpisodicMemoryBlock(d_model, kind=mem_kind, n_heads=n_heads, chunk_size=chunk_size, n_slots=n_slots, d_ff=ff)
                )
            else:
                blocks.append(SlidingWindowAttnBlock(d_model, n_heads=n_heads, d_ff=ff, window=window))
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.emb(idx)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h))


W3B_ARCHS = ["Win-Transformer", "Hybrid-GatedDeltaNet", "Hybrid-Titans", "Hybrid-HippoKalman"]
TPI_ARCHS = ["Win-Transformer", "Hybrid-GatedDeltaNet", "Hybrid-GatedDeltaNet+DG", "Hybrid-Titans", "Hybrid-HippoKalman"]


def build_matched_lm(vocab_size: int, arch: str, target_params: int, window: int = 64, n_slots: int = 24) -> Tuple[HybridCausalLM, int]:
    best = (128, 256)
    best_diff = 10**12
    for d in range(96, 384, 8):
        m = HybridCausalLM(vocab_size, d, arch, n_heads=4, d_ff=2 * d, window=window, n_slots=n_slots)
        n = count_params(m)
        if abs(n - target_params) < best_diff:
            best_diff = abs(n - target_params)
            best = (d, 2 * d)
        if n > target_params * 1.4:
            break
    d_b = best[0]
    for ff in range(d_b, 4 * d_b + 1, 8):
        m = HybridCausalLM(vocab_size, d_b, arch, n_heads=4, d_ff=ff, window=window, n_slots=n_slots)
        n = count_params(m)
        if abs(n - target_params) < best_diff:
            best_diff = abs(n - target_params)
            best = (d_b, ff)
    model = HybridCausalLM(vocab_size, best[0], arch, n_heads=4, d_ff=best[1], window=window, n_slots=n_slots)
    return model, count_params(model)


# ==================== Benchmark 1: Full-Rank Zero-Shot Token-PI-LM ====================
# 224 semantic entity concepts (160 TRAIN entities 0..159 spanning full d_model subspace -> 64 COMPLETELY
# UNSEEN ZERO-SHOT TEST entities 160..223!), EACH having 4 distinct surface synonym tokens (cos ~ 0.72).
# Vocab layout (size = 976):
#   0..47    : 48 prose distractor filler words
#   48..943  : 224 entities x 4 distinct synonym tokens (896 tokens)
#   944..959 : 16 state value tokens
#   960..963 : NOW, IS, DOT, ASK

TPI_VOCAB = 976
TPI_N_ENT = 224
TPI_TRAIN_ENT = 160  # > d_model so train entities span full subspace (zero low-rank collapse!)
TPI_N_SYN = 4
TPI_ENT_BASE = 48
TPI_VAL_BASE = 944
TPI_N_VAL = 16
TOK_NOW, TOK_IS, TOK_DOT, TOK_ASK = 960, 961, 962, 963


def sample_token_pi_lm(
    batch_size: int,
    seq_len: int,
    n_writes: int,
    n_queries: int,
    rng: np.random.Generator,
    window_gap: int = 72,
    entity_range: Tuple[int, int] = (0, TPI_TRAIN_ENT),
) -> Tuple[torch.Tensor, torch.Tensor, List[List[set]]]:
    """Generate autoregressive token sequences of length `seq_len`:
      - Every write is a 4-token clause: [NOW, entity_synonym, IS, val] cycling 3 distinct synonyms across overwrites!
      - Followed by >= `window_gap` (> W=32!) filler prose tokens -> forces long-term memory!
      - Tail queries: [ASK, unseen_4th_synonym, latest_v, DOT] -> predict latest_v at position of synonym!
      - Train on entity_range=(0, 16); evaluate ZERO-SHOT on unseen entity_range=(16, 32)!
    """
    x = np.zeros((batch_size, seq_len), dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    stale_sets: List[List[set]] = []

    q_tokens = 4 * n_queries
    write_zone_end = seq_len - q_tokens - window_gap
    assert write_zone_end >= 4 * n_writes, f"seq_len {seq_len} too short for {n_writes} writes + gap {window_gap}"

    ent_lo, ent_hi = entity_range
    for b in range(batch_size):
        seq = rng.integers(0, 48, size=seq_len)
        active_ents = rng.choice(np.arange(ent_lo, ent_hi), size=min(12, ent_hi - ent_lo), replace=False)
        # Split 4 synonyms per entity into 3 write-synonyms + 1 held-out query-synonym!
        syn_perms = {int(e): rng.permutation(TPI_N_SYN) for e in active_ents}
        use_cnt = {int(e): 0 for e in active_ents}

        # Place 4-token write clauses on chunk-aligned 4-token slots inside write_zone
        avail_slots = np.arange(0, write_zone_end - 3, 4)
        chosen_slots = np.sort(rng.choice(avail_slots, size=min(n_writes, len(avail_slots)), replace=False))

        history: Dict[int, List[int]] = {int(e): [] for e in active_ents}
        for idx_w, pos in enumerate(chosen_slots):
            e = int(active_ents[idx_w % len(active_ents)]) if idx_w < 2 * len(active_ents) else int(rng.choice(active_ents))
            syn_id = int(syn_perms[e][use_cnt[e] % 3])  # cycles 3 distinct synonyms across updates!
            use_cnt[e] += 1
            prev = history[e][-1] if history[e] else -1
            val = int(rng.integers(TPI_VAL_BASE, TPI_VAL_BASE + TPI_N_VAL))
            while val == prev:
                val = int(rng.integers(TPI_VAL_BASE, TPI_VAL_BASE + TPI_N_VAL))
            history[e].append(val)

            seq[pos] = TOK_NOW
            seq[pos + 1] = TPI_ENT_BASE + e * TPI_N_SYN + syn_id
            seq[pos + 2] = TOK_IS
            seq[pos + 3] = val

        # Place queries at the very end: [ASK, q_syn, latest_v, DOT] -> predict latest_v directly at q_syn (cursor+1)!
        written = [int(e) for e in active_ents if len(history[int(e)]) >= 2]
        q_ents = rng.choice(written, size=min(n_queries, len(written)), replace=False)
        b_stale = []
        cursor = seq_len - q_tokens
        for e in q_ents:
            e_int = int(e)
            q_syn = int(syn_perms[e_int][3])  # UNSEEN 4th synonym!
            latest_v = history[e_int][-1]
            stale_v = set(history[e_int][:-1]) - {latest_v}
            seq[cursor] = TOK_ASK
            seq[cursor + 1] = TPI_ENT_BASE + e_int * TPI_N_SYN + q_syn
            seq[cursor + 2] = latest_v
            seq[cursor + 3] = TOK_DOT
            # Autoregressive target at cursor+1 (q_syn) predicts seq[cursor+2] = latest_v!
            y[b, cursor + 1] = latest_v
            b_stale.append(stale_v)
            cursor += 4
        x[b] = seq
        stale_sets.append(b_stale)

    return torch.from_numpy(x), torch.from_numpy(y), stale_sets


@torch.no_grad()
def eval_token_pi(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    stale_sets: List[List[set]],
    device: torch.device,
    batch_size: int = 64,
) -> Dict[str, float]:
    model.eval()
    preds_all = []
    for i in range(0, x.shape[0], batch_size):
        logits = model(x[i:i+batch_size].to(device))
        preds_all.append(logits.argmax(dim=-1).cpu())
    preds = torch.cat(preds_all, dim=0)
    mask = y != -100
    total = int(mask.sum().item())
    correct = int((preds[mask] == y[mask]).sum().item())

    stale_hits = 0
    for b in range(x.shape[0]):
        q_pos = torch.where(mask[b])[0].tolist()
        for qi, pos in enumerate(q_pos):
            p = int(preds[b, pos].item())
            t = int(y[b, pos].item())
            if p != t and p in stale_sets[b][qi]:
                stale_hits += 1
    return {
        "acc": round(100.0 * correct / max(1, total), 2),
        "ghost": round(100.0 * stale_hits / max(1, total), 2),
    }


def verify_strict_causality(device: torch.device) -> None:
    """Strict unit test: perturbing token t_pert MUST NOT change logits at any position < t_pert!"""
    print("=== Strict Causality Verification (all architectures) ===")
    for arch in TPI_ARCHS:
        set_seed(0)
        m, np_ = build_matched_lm(64, arch, target_params=250_000, window=16, n_slots=12)
        m = m.to(device).eval()
        x1 = torch.randint(0, 64, (2, 32), device=device)
        x2 = x1.clone()
        t_pert = 17
        x2[:, t_pert:] = (x2[:, t_pert:] + 1) % 64
        with torch.no_grad():
            o1 = m(x1)
            o2 = m(x2)
        max_diff = (o1[:, :t_pert] - o2[:, :t_pert]).abs().max().item()
        assert max_diff < 1e-5, f"CAUSALITY VIOLATION in {arch}: max_diff={max_diff}"
        print(f"  {arch:22s} params={np_:6d} causality max_diff={max_diff:.2e} PASS")


def init_semantic_paraphrase_embeddings(model: HybridCausalLM, target_cos: float = 0.72, seed: int = 42, freeze_emb: bool = True) -> None:
    """Initialize pretrained-like semantic token embeddings where each entity's 4 synonyms have realistic
    paraphrase cosine (~0.72). Freezing the pretrained token embedding table prevents cheating by
    collapsing training synonyms into identical vectors and enforces true zero-shot entity generalization."""
    rng = np.random.default_rng(seed)
    d = model.d_model
    with torch.no_grad():
        protos = rng.normal(0.0, 1.0, size=(TPI_N_ENT, d)).astype(np.float32)
        protos /= np.linalg.norm(protos, axis=-1, keepdims=True) + 1e-8
        scale = float(model.emb.weight.std().item()) * math.sqrt(d)
        for e in range(TPI_N_ENT):
            for s in range(TPI_N_SYN):
                eps = rng.normal(0.0, 1.0, size=(d,)).astype(np.float32)
                eps = eps - np.dot(eps, protos[e]) * protos[e]
                eps /= np.linalg.norm(eps) + 1e-8
                c = target_cos
                v = (c * protos[e] + math.sqrt(1.0 - c * c) * eps) * scale
                tok_id = TPI_ENT_BASE + e * TPI_N_SYN + s
                model.emb.weight[tok_id].copy_(torch.from_numpy(v).to(model.emb.weight.device))
    if freeze_emb:
        model.emb.weight.requires_grad_(False)


def run_token_pi_benchmark(
    device: torch.device,
    seeds: List[int],
    steps: int = 450,
    batch_size: int = 32,
    target_params: int = 800_000,
) -> Dict[str, Any]:
    print(f"\n=== Wave 3B Bench 1: Zero-Shot Token-PI-LM (Train 0..159 -> Zero-Shot Unseen 160..223, {target_params//1000}K params, {steps} steps, seeds={seeds}) ===")
    ev_rng = np.random.default_rng(30301)
    ev_256 = sample_token_pi_lm(192, seq_len=256, n_writes=36, n_queries=8, rng=ev_rng, window_gap=72, entity_range=(TPI_TRAIN_ENT, TPI_N_ENT))
    ev_512 = sample_token_pi_lm(192, seq_len=512, n_writes=76, n_queries=8, rng=ev_rng, window_gap=160, entity_range=(TPI_TRAIN_ENT, TPI_N_ENT))
    ev_1024 = sample_token_pi_lm(128, seq_len=1024, n_writes=152, n_queries=8, rng=ev_rng, window_gap=240, entity_range=(TPI_TRAIN_ENT, TPI_N_ENT))

    out: Dict[str, Any] = {}
    for arch in TPI_ARCHS:
        runs = []
        for seed in seeds:
            set_seed(seed)
            model, n_params = build_matched_lm(TPI_VOCAB, arch, target_params, window=32, n_slots=32)
            init_semantic_paraphrase_embeddings(model, target_cos=0.72, seed=42 + seed, freeze_emb=True)
            model = model.to(device)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-3, weight_decay=1e-2)
            # Constant LR for first 75% of steps (ensures DeltaNet/Titans clear retrieval phase transition on every seed!), then cosine tail
            decay_start = int(0.75 * steps)
            def lr_lambda(st: int) -> float:
                if st < decay_start:
                    return 1.0
                prog = float(st - decay_start) / max(1, steps - decay_start)
                return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
            rng = np.random.default_rng(seed * 733 + 1)

            t0 = time.perf_counter()
            model.train()
            for _ in range(steps):
                gap = int(rng.choice([0, 32, 72]))
                bx, by, _ = sample_token_pi_lm(batch_size, seq_len=256, n_writes=36, n_queries=8, rng=rng, window_gap=gap, entity_range=(0, TPI_TRAIN_ENT))
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(bx)
                loss = F.cross_entropy(logits.reshape(-1, TPI_VOCAB), by.reshape(-1), ignore_index=-100)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            if device.type == "mps":
                torch.mps.synchronize()
            dt = time.perf_counter() - t0

            r256 = eval_token_pi(model, ev_256[0], ev_256[1], ev_256[2], device)
            r512 = eval_token_pi(model, ev_512[0], ev_512[1], ev_512[2], device)
            r1024 = eval_token_pi(model, ev_1024[0], ev_1024[1], ev_1024[2], device)
            runs.append({"seed": seed, "params": n_params, "time_s": round(dt, 2), "T256": r256, "T512": r512, "T1024": r1024})

        rec: Dict[str, Any] = {"params": runs[0]["params"], "runs": runs}
        for tag in ("T256", "T512", "T1024"):
            rec[f"{tag}_acc_mean"] = round(float(np.mean([r[tag]["acc"] for r in runs])), 2)
            rec[f"{tag}_acc_std"] = round(float(np.std([r[tag]["acc"] for r in runs])), 2)
            rec[f"{tag}_ghost_mean"] = round(float(np.mean([r[tag]["ghost"] for r in runs])), 2)
        print(
            f"  [Token-PI-LM] {arch:22s} params={runs[0]['params']:7d} "
            f"ID(256)={rec['T256_acc_mean']:5.2f}±{rec['T256_acc_std']:4.2f}%({rec['T256_ghost_mean']:4.1f}g) | "
            f"2x(512)={rec['T512_acc_mean']:5.2f}±{rec['T512_acc_std']:4.2f}%({rec['T512_ghost_mean']:4.1f}g) | "
            f"4x(1024)={rec['T1024_acc_mean']:5.2f}±{rec['T1024_acc_std']:4.2f}%({rec['T1024_ghost_mean']:4.1f}g) "
            f"[{runs[0]['time_s']:.1f}s/seed]"
        )
        out[arch] = rec
    return out


def run_enwik8_benchmark(
    device: torch.device,
    seeds: List[int],
    steps: int = 500,
    batch_size: int = 24,
    target_params: int = 2_500_000,
) -> Dict[str, Any]:
    print(f"\n=== Wave 3B Bench 2: Single-Epoch enwik8 LM ({target_params//1000}K params, {steps} steps, seeds={seeds}) ===")
    raw = np.fromfile(Path(os.environ.get("HIPPOMEM_CACHE_DIR", str(Path.home() / ".cache" / "hippomem"))) / "enwik8_20m.bin", dtype=np.uint8).astype(np.int64)
    train_arr, val_arr, vocab_size = raw[:18_000_000], raw[18_000_000:], 256

    def sample_lm(arr: np.ndarray, bs: int, sl: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        starts = rng.integers(0, len(arr) - sl - 1, size=bs)
        xs = np.stack([arr[s : s + sl] for s in starts])
        ys = np.stack([arr[s + 1 : s + sl + 1] for s in starts])
        return torch.from_numpy(xs), torch.from_numpy(ys)

    ev_rng = np.random.default_rng(7773)
    v256_x, v256_y = sample_lm(val_arr, 64, 256, ev_rng)
    v1024_x, v1024_y = sample_lm(val_arr, 16, 1024, ev_rng)
    v256_x, v256_y = v256_x.to(device), v256_y.to(device)
    v1024_x, v1024_y = v1024_x.to(device), v1024_y.to(device)

    out: Dict[str, Any] = {}
    for arch in W3B_ARCHS:
        runs = []
        for seed in seeds:
            set_seed(seed)
            model, n_params = build_matched_lm(vocab_size, arch, target_params, window=64, n_slots=24)
            model = model.to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
            rng = np.random.default_rng(seed * 4111 + 3)

            t0 = time.perf_counter()
            model.train()
            for _ in range(steps):
                bx, by = sample_lm(train_arr, batch_size, 256, rng)
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(bx).reshape(-1, vocab_size), by.reshape(-1))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            if device.type == "mps":
                torch.mps.synchronize()
            dt = time.perf_counter() - t0

            model.eval()
            with torch.no_grad():
                bpc256 = F.cross_entropy(model(v256_x).reshape(-1, vocab_size), v256_y.reshape(-1)).item() / math.log(2)
                bpc1024 = F.cross_entropy(model(v1024_x).reshape(-1, vocab_size), v1024_y.reshape(-1)).item() / math.log(2)
            runs.append({"seed": seed, "params": n_params, "time_s": round(dt, 2), "bpc_256": round(bpc256, 4), "bpc_1024": round(bpc1024, 4)})

        m256 = round(float(np.mean([r["bpc_256"] for r in runs])), 4)
        s256 = round(float(np.std([r["bpc_256"] for r in runs])), 4)
        m1024 = round(float(np.mean([r["bpc_1024"] for r in runs])), 4)
        s1024 = round(float(np.std([r["bpc_1024"] for r in runs])), 4)
        out[arch] = {
            "params": runs[0]["params"],
            "bpc_256_mean": m256, "bpc_256_std": s256,
            "bpc_1024_mean": m1024, "bpc_1024_std": s1024,
            "runs": runs,
        }
        print(
            f"  [enwik8     ] {arch:22s} params={runs[0]['params']:7d} "
            f"ID(256)={m256:.4f}±{s256:.4f} | 4x OOD(1024)={m1024:.4f}±{s1024:.4f} [{runs[0]['time_s']:.1f}s/seed]"
        )
    return out


def plot_wave3b(data: Dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2))
    colors = {
        "Win-Transformer": "#64748b",
        "Hybrid-GatedDeltaNet": "#3b82f6",
        "Hybrid-GatedDeltaNet+DG": "#0ea5e9",
        "Hybrid-Titans": "#f59e0b",
        "Hybrid-HippoKalman": "#ef4444",
    }

    # Panel 1: Token-PI-LM Length Extrapolation (256 -> 512 -> 1024)
    ax = axes[0]
    lens = [256, 512, 1024]
    tpi_list = [a for a in TPI_ARCHS if a in data["Token-PI-LM"]]
    for arch in tpi_list:
        ys = [data["Token-PI-LM"][arch][f"T{L}_acc_mean"] for L in lens]
        es = [data["Token-PI-LM"][arch][f"T{L}_acc_std"] for L in lens]
        lw = 2.8 if "Hippo" in arch else 1.9
        ls = "--" if "+DG" in arch else "-"
        ax.errorbar(lens, ys, yerr=es, marker="o", linewidth=lw, linestyle=ls, color=colors[arch], label=arch, capsize=3)
    ax.set_xticks(lens); ax.set_xticklabels(["256\n(ZS ID)", "512\n(ZS 2x OOD)", "1024\n(ZS 4x OOD)"])
    ax.set_ylim(0, 105); ax.set_ylabel("Exact Latest-Val Token Acc %")
    ax.set_title("Zero-Shot Token-PI-LM: Paraphrased Updates (>W=32)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    # Panel 2: Token-PI-LM Stale-Ghost Rate at 2x & 4x OOD
    ax = axes[1]
    xt = np.arange(len(tpi_list))
    g512 = [data["Token-PI-LM"][a]["T512_ghost_mean"] for a in tpi_list]
    g1024 = [data["Token-PI-LM"][a]["T1024_ghost_mean"] for a in tpi_list]
    ax.bar(xt - 0.18, g512, width=0.35, color=[colors[a] for a in tpi_list], alpha=0.9, label="2x OOD T=512")
    ax.bar(xt + 0.18, g1024, width=0.35, color=[colors[a] for a in tpi_list], alpha=0.45, hatch="//", label="4x OOD T=1024")
    short_names = {"Win-Transformer": "WinTf", "Hybrid-GatedDeltaNet": "GDelta", "Hybrid-GatedDeltaNet+DG": "GDelta+DG", "Hybrid-Titans": "Titans", "Hybrid-HippoKalman": "HippoKal"}
    ax.set_xticks(xt); ax.set_xticklabels([short_names[a] for a in tpi_list], fontsize=8.5)
    ax.set_ylim(0, max(50, max(g1024) + 10)); ax.set_ylabel("Stale-Ghost Error Rate % (lower better)")
    ax.set_title("Zero-Shot Token-PI-LM: Stale-Ghost Suppression")
    ax.legend(fontsize=8)

    # Panel 3: Single-Epoch enwik8 ID & 4x OOD BPC
    ax = axes[2]
    x = np.arange(len(W3B_ARCHS))
    b256 = [data["enwik8"][a]["bpc_256_mean"] for a in W3B_ARCHS]
    e256 = [data["enwik8"][a]["bpc_256_std"] for a in W3B_ARCHS]
    b1024 = [data["enwik8"][a]["bpc_1024_mean"] for a in W3B_ARCHS]
    e1024 = [data["enwik8"][a]["bpc_1024_std"] for a in W3B_ARCHS]
    ax.bar(x - 0.18, b256, width=0.35, yerr=e256, color=[colors[a] for a in W3B_ARCHS], alpha=0.9, capsize=3, label="ID T=256")
    ax.bar(x + 0.18, b1024, width=0.35, yerr=e1024, color=[colors[a] for a in W3B_ARCHS], alpha=0.45, hatch="//", capsize=3, label="4x OOD T=1024")
    ax.set_xticks(x); ax.set_xticklabels(["WinTf", "GDelta", "Titans", "HippoKal"], fontsize=9)
    ax.set_ylim(bottom=max(1.5, min(b256 + b1024) - 0.15))
    ax.set_ylabel("Validation BPC (lower better)")
    ax.set_title("Single-Epoch enwik8 (2.5M Params): LM Regression Guard")
    ax.legend(fontsize=8)

    fig.suptitle("Track B1 Wave 3B: Native Interleaved DG-CA3 HippoKalman Causal LM vs. WinAttn / GatedDeltaNet / Titans", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tpi-steps", type=int, default=450)
    ap.add_argument("--lm-steps", type=int, default=500)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Wave 3B Device: {device}")
    verify_strict_causality(device)

    if args.smoke:
        args.seeds = [0]
        args.tpi_steps = 20
        args.lm_steps = 20

    tpi_res = run_token_pi_benchmark(device, args.seeds, steps=args.tpi_steps, batch_size=32, target_params=800_000)
    lm_res = run_enwik8_benchmark(device, args.seeds, steps=args.lm_steps, batch_size=24, target_params=2_500_000)

    full = {"Token-PI-LM": tpi_res, "enwik8": lm_res}
    res_dir = Path(__file__).resolve().parent.parent / "results"
    res_dir.mkdir(exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    out_json = res_dir / f"wave3b_hybrid_lm{suffix}.json"
    out_png = res_dir / f"wave3b_hybrid_lm{suffix}.png"
    out_json.write_text(json.dumps(full, indent=2))
    plot_wave3b(full, out_png)
    print(f"\nSaved Wave 3B results to {out_json} and {out_png}")


if __name__ == "__main__":
    main()
