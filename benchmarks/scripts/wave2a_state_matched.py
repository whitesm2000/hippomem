"""Track B1 Wave 2A: State-Byte-Matched Hippocampal-JEPA Memory — Kalman Labile Reconsolidation,
Drift Phase Diagram, Two-Timescale Controls, and Combined PI + Tag-Capture Stress Test.

Directly answers every reviewer critique from Wave 1:
  1. Exact State-Memory Float Parity: EVERY baseline (Gated-DeltaNet, TwoTimescale-DeltaNet,
     Sparse-Delta-Memory, Titans-Surprise) is given >= 4,096 floats of recurrent state — STRICTLY
     MORE than Hippo-TagCapture-V2 (3,960 floats) and 2x Hippo-Recon-Kalman (2,112 floats)!
  2. True Biological Labile Reconsolidation + Kalman Prototype Consolidation:
     - Straight-through sharp matched-slot targeting (eliminates Wave 1's soft-write smear)
     - Prediction-error-gated full labile replacement (eliminates stale value residue)
     - Precision-weighted Bayesian centroid update K_j <- norm((N_j * K_j + k_t) / (N_j + 1))
       so drifted updates actively DENOISE the stored attractor prototype!
  3. Four Controlled Benchmarks (3 seeds each):
     - Exp 1: Drifted-PI (d_cue=48, cos ~ 0.72, ID T=160 -> 2x OOD T=320)
     - Exp 2: Drift Phase Diagram (trained models evaluated across cos in {0.95, 0.85, 0.75, 0.65, 0.55})
     - Exp 3: Delayed-Salience (State-Byte-Matched against 4,096-float TwoTimescale-DeltaNet & Titans!)
     - Exp 4: Combined PI + Tag-Capture (entities require BOTH retroactive capture AND drifted reconsolidation!)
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


# Unified latent input layout (dim = 84):
#   [0:4]   mode flags
#   [4:52]  48-dim semantic entity cue (d_cue = 48: realistic embedding SNR)
#   [52:64] 12-dim context / category signature
#   [64:80] 16-dim value one-hot
#   [80:84] 4-dim salience / energy features
IN_DIM = 84
CUE_DIM = 48
CTX_DIM = 12
VAL_DIM = 16


def safe_normalize(z: torch.Tensor, min_norm: float = 0.15) -> torch.Tensor:
    """Smooth bounded-Jacobian L2 normalization: exact for unit-scale vectors, bounded gradient <= 1/min_norm near 0."""
    n = torch.sqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6).clamp_min(min_norm)
    return z / n


def topk_sparse_normalize(z: torch.Tensor, k: int) -> torch.Tensor:
    z_pos = F.relu(z)
    _, idx = torch.topk(z_pos, k=k, dim=-1)
    mask = torch.zeros_like(z_pos)
    mask.scatter_(-1, idx, 1.0)
    sparse = z_pos * mask
    st = sparse + (z_pos - z_pos.detach()) * 0.1
    return safe_normalize(st)


def straight_through_argmax(logits: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
    """Hard one-hot in forward pass (zero smearing across slots), smooth softmax Jacobian in backward."""
    soft = F.softmax(logits * temp, dim=-1)
    idx = logits.argmax(dim=-1)
    hard = F.one_hot(idx, num_classes=logits.shape[-1]).to(logits.dtype)
    return hard - soft.detach() + soft


# ==================== 1. Windowed Attention Baseline (3,648 floats) ====================

class WindowedAttnMemory(nn.Module):
    STATE_FLOATS = 48 * (CUE_DIM + VAL_DIM + CTX_DIM)  # 3,648 floats

    def __init__(self, window: int = 48):
        super().__init__()
        self.window = window
        self.k_adapt = nn.Linear(CUE_DIM, CUE_DIM)
        self.q_adapt = nn.Linear(CUE_DIM, CUE_DIM)
        self.v_adapt = nn.Linear(VAL_DIM, VAL_DIM)
        self.gate_net = nn.Sequential(nn.Linear(IN_DIM, 64), nn.GELU(), nn.Linear(64, 2))
        self.temp = nn.Parameter(torch.tensor(12.0))
        self.scale = nn.Parameter(torch.tensor(8.0))
        with torch.no_grad():
            nn.init.eye_(self.k_adapt.weight); self.k_adapt.bias.zero_()
            nn.init.eye_(self.q_adapt.weight); self.q_adapt.bias.zero_()
            nn.init.eye_(self.v_adapt.weight); self.v_adapt.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        k = F.normalize(self.k_adapt(x[..., 4:52]), dim=-1)
        q = F.normalize(self.q_adapt(x[..., 4:52]), dim=-1)
        v = self.v_adapt(x[..., 64:80])
        g = self.gate_net(x)
        key_bias = g[..., 0]
        recency_slope = F.softplus(g[..., 1]).mean() * 0.15

        scores = torch.bmm(q, k.transpose(1, 2)) * self.temp.clamp(2.0, 25.0)
        idx = torch.arange(T, device=x.device)
        diff = idx[:, None] - idx[None, :]
        valid = (diff > 0) & (diff <= self.window)
        scores = scores + key_bias.unsqueeze(1) - recency_slope * diff.clamp_min(0).to(x.dtype).unsqueeze(0)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        scores[:, 0, 0] = 0.0
        out = torch.bmm(F.softmax(scores, dim=-1), v)
        return out * self.scale


# ==================== 2-8. State-Byte-Matched Associative Memory Suite ====================

STATE_FLOATS_MAP = {
    "Transformer-Win": 48 * (CUE_DIM + VAL_DIM + CTX_DIM),      # 3,648
    "Gated-DeltaNet-Big": 4 * (VAL_DIM * 64),                   # 4,096
    "TwoTimescale-DeltaNet": 2 * (VAL_DIM * 64) + 2 * (VAL_DIM * 64),  # 4,096 (Fast + Slow matrices!)
    "Sparse-Delta-Memory-Big": VAL_DIM * 256,                   # 4,096 (256-dim k-WTA sparse!)
    "Titans-Surprise-Big": 2 * (2 * VAL_DIM * 64),              # 4,096 (M + Momentum S)
    "Slot-NoRecon": 32 * (CUE_DIM + VAL_DIM + 2),               # 2,112
    "Hippo-Recon-Kalman": 32 * (CUE_DIM + VAL_DIM + 2),         # 2,112 (HALF the state of baselines!)
    "Hippo-TagCapture-V2": 32 * (CUE_DIM + VAL_DIM + 2) + 24 * (CUE_DIM + VAL_DIM + CTX_DIM + 1),  # 3,960 (< 4,096!)
}


class Wave2MemoryModel(nn.Module):
    def __init__(self, kind: str, n_slots: int = 32, tag_len: int = 24):
        super().__init__()
        self.kind = kind
        self.n_slots = n_slots
        self.tag_len = tag_len
        self.state_floats = STATE_FLOATS_MAP[kind]

        self.k_adapt = nn.Linear(CUE_DIM, CUE_DIM)
        self.q_adapt = nn.Linear(CUE_DIM, CUE_DIM)
        self.v_adapt = nn.Linear(VAL_DIM, VAL_DIM)
        self.gate_net = nn.Sequential(nn.Linear(IN_DIM, 64), nn.GELU(), nn.Linear(64, 6))
        self.scale = nn.Parameter(torch.tensor(9.0))

        with torch.no_grad():
            nn.init.eye_(self.k_adapt.weight); self.k_adapt.bias.zero_()
            nn.init.eye_(self.q_adapt.weight); self.q_adapt.bias.zero_()
            nn.init.eye_(self.v_adapt.weight); self.v_adapt.bias.zero_()

        if kind in ("Gated-DeltaNet-Big", "TwoTimescale-DeltaNet", "Titans-Surprise-Big"):
            # Expand cue + ctx (60-dim) cleanly into 64-dim orthogonal key space so matrix baselines have full access to ctx too!
            n_h = 4 if kind == "Gated-DeltaNet-Big" else 2
            self.n_heads = n_h
            self.key_map = nn.Linear(CUE_DIM + CTX_DIM, n_h * 64, bias=False)
            self.qry_map = nn.Linear(CUE_DIM + CTX_DIM, n_h * 64, bias=False)
            with torch.no_grad():
                # Initialize identically per head preserving cue geometry!
                W = torch.zeros(n_h * 64, CUE_DIM + CTX_DIM)
                for h_i in range(n_h):
                    Q_orth = torch.empty(64, CUE_DIM + CTX_DIM)
                    nn.init.orthogonal_(Q_orth)
                    W[h_i*64:(h_i+1)*64] = Q_orth
                self.key_map.weight.copy_(W)
                self.qry_map.weight.copy_(W)
            self.head_mix = nn.Linear(n_h * VAL_DIM, VAL_DIM)
            with torch.no_grad():
                self.head_mix.weight.zero_()
                for h_i in range(n_h):
                    self.head_mix.weight[:, h_i*VAL_DIM:(h_i+1)*VAL_DIM] = torch.eye(VAL_DIM) / n_h
                self.head_mix.bias.zero_()
            if kind == "Titans-Surprise-Big":
                self.surp_s = nn.Parameter(torch.tensor(1.5))
                self.surp_b = nn.Parameter(torch.tensor(-0.5))
            if kind == "TwoTimescale-DeltaNet":
                # Fast-to-slow consolidation projection + ctx gate
                self.consolidate_gate = nn.Sequential(nn.Linear(IN_DIM, 32), nn.GELU(), nn.Linear(32, 2))
        elif kind == "Sparse-Delta-Memory-Big":
            self.exp = nn.Linear(CUE_DIM + CTX_DIM, 256, bias=False)
            nn.init.orthogonal_(self.exp.weight)
        elif kind in ("Slot-NoRecon", "Hippo-Recon-Kalman", "Hippo-TagCapture-V2"):
            self.rec_thresh = nn.Parameter(torch.tensor(0.35))
            self.rec_temp = nn.Parameter(torch.tensor(16.0))
            self.read_temp = nn.Parameter(torch.tensor(18.0))
            self.recency_bias = nn.Parameter(torch.tensor(0.08))
            # Labile prediction-error destabilization gain (turns on crisp erasure when recalled value conflicts!)
            self.labile_bias = nn.Parameter(torch.tensor(1.8))
            self.labile_err_w = nn.Parameter(torch.tensor(1.5))
            self.min_kalman_lr = nn.Parameter(torch.tensor(-2.2))  # sigmoid ~ 0.10 floor
            self.register_buffer("tie", torch.linspace(0.0, 0.05, n_slots).unsqueeze(0))

            if kind == "Hippo-TagCapture-V2":
                self.ctx_adapt = nn.Linear(CTX_DIM, CTX_DIM)
                self.cap_adapt = nn.Linear(CTX_DIM, CTX_DIM)
                self.cap_gate = nn.Sequential(nn.Linear(IN_DIM, 48), nn.GELU(), nn.Linear(48, 2))
                self.tag_decay_logit = nn.Parameter(torch.tensor(2.6))
                with torch.no_grad():
                    nn.init.eye_(self.ctx_adapt.weight); self.ctx_adapt.bias.zero_()
                    nn.init.eye_(self.cap_adapt.weight); self.cap_adapt.bias.zero_()
                    self.cap_gate[-1].bias[0].fill_(0.8)
                    self.cap_gate[-1].bias[1].fill_(-1.5)

    def _kalman_reconsolidate_or_alloc(
        self,
        Km: torch.Tensor,   # (B, S, Dk)
        Vm: torch.Tensor,   # (B, S, Dv)
        Um: torch.Tensor,   # (B, S) occupancy/recency
        Nm: torch.Tensor,   # (B, S) observation count for Bayesian centroid denoising!
        Age: torch.Tensor,  # (B, S)
        kt: torch.Tensor,   # (B, Dk)
        vt: torch.Tensor,   # (B, Dv)
        w_gate: torch.Tensor,  # (B, 1)
        rt: torch.Tensor,
        step_frac: float,
        reconsolidate: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = Km.shape
        alloc_idx = (Um + self.tie).argmin(dim=-1)
        wa = F.one_hot(alloc_idx, num_classes=S).to(Km.dtype)

        if reconsolidate:
            sim = torch.bmm(Km, kt.unsqueeze(-1)).squeeze(-1)  # (B, S)
            sim_o = torch.where(Um > 0.05, sim, torch.full_like(sim, -2.0))
            ms, _ = sim_o.max(dim=-1, keepdim=True)
            is_m = torch.sigmoid(rt * (ms - self.rec_thresh))  # (B, 1)
            # Straight-through SHARP argmax on matched slot -> ZERO smearing to neighbor attractors!
            wm = straight_through_argmax(sim_o, rt)  # (B, S)
            sw = is_m * wm + (1.0 - is_m) * wa

            # Compute latent prediction error against recalled slot's current value (smooth eps prevents d/dx ||0|| = NaN!)
            v_old = torch.bmm(wm.unsqueeze(1), Vm).squeeze(1)  # (B, Dv)
            pred_err = torch.sqrt(((vt - v_old) ** 2).sum(dim=-1, keepdim=True) + 1e-6)  # (B, 1)
            # Labile destabilization boost: when recalled AND contradicted, boost erasure toward 1.0!
            labile_boost = torch.sigmoid(self.labile_bias + self.labile_err_w * pred_err)
            # Effective value replacement weight: crisp full overwrite when w_gate fires on matched slot
            eff_v_gate = w_gate * (is_m * labile_boost + (1.0 - is_m))

            # Precision-weighted Kalman/Bayesian centroid rate: 1 / (N_j + 1), floored at eta_min
            n_rec = (wm * Nm).sum(dim=-1, keepdim=True)  # (B, 1)
            eta_min = torch.sigmoid(self.min_kalman_lr) * 0.25
            kalman_lr = (1.0 / (n_rec + 1.0)).clamp_min(eta_min)
            klr = (is_m * kalman_lr + (1.0 - is_m) * 1.0) * w_gate
        else:
            # Slot-NoRecon surgical control
            sw = wa
            eff_v_gate = w_gate
            klr = w_gate
            is_m = torch.zeros_like(w_gate)

        ew = (eff_v_gate * sw).unsqueeze(-1).clamp_max(1.0)
        kw = (klr * sw).unsqueeze(-1).clamp_max(1.0)

        # Prototype update: straight-through unit-sphere projection (exact unit norm forward, Jacobian=1.0 backward -> strictly non-expansive BPTT!)
        Kn = (1.0 - kw) * Km + kw * kt.unsqueeze(1)
        Kn_norm = torch.sqrt((Kn ** 2).sum(dim=-1, keepdim=True) + 1e-6).clamp_min(1e-3)
        Kn_unit = torch.where((Um.unsqueeze(-1) + ew) > 0.02, Kn / Kn_norm, Kn)
        Km = Kn_unit.detach() + (Kn - Kn.detach())

        # Labile value replacement in place!
        Vm = (1.0 - ew) * Vm + ew * vt.unsqueeze(1)

        # Observation count update: increment matched slot count, reset newly allocated slot to 1
        N_inc = Nm + (w_gate * is_m * sw)
        N_reset = (1.0 - w_gate * (1.0 - is_m) * sw) * N_inc + (w_gate * (1.0 - is_m) * sw) * 1.0
        Nm = N_reset.clamp_max(20.0)

        dec = 1.0 - 0.006 * w_gate
        Um = Um * dec + (w_gate * sw) * (1.0 - Um * dec)
        Age = (1.0 - w_gate * sw) * Age + (w_gate * sw) * step_frac
        return Km, Vm, Um, Nm, Age

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        k_raw = safe_normalize(self.k_adapt(x[..., 4:52]))
        q_raw = safe_normalize(self.q_adapt(x[..., 4:52]))
        v_raw = self.v_adapt(x[..., 64:80])
        ctx_raw = x[..., 52:64]
        g = self.gate_net(x)
        alpha = torch.sigmoid(g[..., 0:1] + 2.5)
        beta = torch.sigmoid(g[..., 1:2])
        g3 = torch.sigmoid(g[..., 2:3])

        outs = []
        if self.kind == "Gated-DeltaNet-Big":
            H = self.n_heads  # 4 heads x (16 x 64) = 4,096 floats
            kc = torch.cat([k_raw, ctx_raw * 0.3], dim=-1)
            qc = torch.cat([q_raw, ctx_raw * 0.3], dim=-1)
            K = F.normalize(self.key_map(kc).view(B, T, H, 64), dim=-1)
            Q = F.normalize(self.qry_map(qc).view(B, T, H, 64), dim=-1)
            al = torch.sigmoid(g[..., :H] + 2.5).view(B, T, H, 1, 1)
            be = torch.sigmoid(g[..., 2:2+H]).view(B, T, H, 1)
            M = x.new_zeros(B, H, VAL_DIM, 64)
            for t in range(T):
                kt, qt, vt = K[:, t], Q[:, t], v_raw[:, t].unsqueeze(1).expand(-1, H, -1)
                err = vt - torch.einsum("bhij,bhj->bhi", M, kt)
                M = al[:, t] * M + torch.einsum("bhi,bhj->bhij", be[:, t] * err, kt)
                ot = torch.einsum("bhij,bhj->bhi", M, qt).reshape(B, H * VAL_DIM)
                outs.append(self.head_mix(ot))
        elif self.kind == "TwoTimescale-DeltaNet":
            # Benna-Fusi / Fast+Slow Matrix control (4,096 floats total)
            H = self.n_heads  # 2 fast + 2 slow heads
            kc = torch.cat([k_raw, ctx_raw * 0.5], dim=-1)
            qc = torch.cat([q_raw, ctx_raw * 0.5], dim=-1)
            K = F.normalize(self.key_map(kc).view(B, T, H, 64), dim=-1)
            Q = F.normalize(self.qry_map(qc).view(B, T, H, 64), dim=-1)
            cg = torch.sigmoid(self.consolidate_gate(x))
            c_transfer = cg[..., 0:1].view(B, T, 1, 1, 1) * 0.25  # fast->slow consolidation rate
            slow_beta = cg[..., 1:2].view(B, T, 1, 1)
            M_fast = x.new_zeros(B, H, VAL_DIM, 64)
            M_slow = x.new_zeros(B, H, VAL_DIM, 64)
            for t in range(T):
                kt, qt, vt = K[:, t], Q[:, t], v_raw[:, t].unsqueeze(1).expand(-1, H, -1)
                err_f = vt - torch.einsum("bhij,bhj->bhi", M_fast, kt)
                M_fast = 0.88 * M_fast + torch.einsum("bhi,bhj->bhij", beta[:, t].unsqueeze(1) * err_f, kt)
                err_s = vt - torch.einsum("bhij,bhj->bhi", M_slow, kt)
                M_slow = alpha[:, t].view(B, 1, 1, 1) * M_slow + torch.einsum("bhi,bhj->bhij", slow_beta[:, t] * err_s, kt) + c_transfer[:, t] * (M_fast - M_slow)
                ot = torch.einsum("bhij,bhj->bhi", 0.35 * M_fast + 0.65 * M_slow, qt).reshape(B, H * VAL_DIM)
                outs.append(self.head_mix(ot))
        elif self.kind == "Sparse-Delta-Memory-Big":
            # 256-dim k-WTA sparse key expansion (k=20) -> 16 x 256 = 4,096 floats!
            kc = torch.cat([k_raw, ctx_raw * 0.3], dim=-1)
            qc = torch.cat([q_raw, ctx_raw * 0.3], dim=-1)
            ks = topk_sparse_normalize(self.exp(kc), 20)
            qs = topk_sparse_normalize(self.exp(qc), 20)
            M = x.new_zeros(B, VAL_DIM, 256)
            for t in range(T):
                kt, vt, qt = ks[:, t], v_raw[:, t], qs[:, t]
                err = vt - torch.bmm(M, kt.unsqueeze(-1)).squeeze(-1)
                M = alpha[:, t].unsqueeze(-1) * M + torch.bmm((beta[:, t] * err).unsqueeze(-1), kt.unsqueeze(1))
                outs.append(torch.bmm(M, qt.unsqueeze(-1)).squeeze(-1))
        elif self.kind == "Titans-Surprise-Big":
            H = self.n_heads  # 2 heads x (M + S) = 4,096 floats!
            kc = torch.cat([k_raw, ctx_raw * 0.3], dim=-1)
            qc = torch.cat([q_raw, ctx_raw * 0.3], dim=-1)
            K = F.normalize(self.key_map(kc).view(B, T, H, 64), dim=-1)
            Q = F.normalize(self.qry_map(qc).view(B, T, H, 64), dim=-1)
            M = x.new_zeros(B, H, VAL_DIM, 64)
            S_mom = x.new_zeros(B, H, VAL_DIM, 64)
            for t in range(T):
                kt, qt, vt = K[:, t], Q[:, t], v_raw[:, t].unsqueeze(1).expand(-1, H, -1)
                err = vt - torch.einsum("bhij,bhj->bhi", M, kt)
                surp = err.norm(dim=-1, keepdim=True)
                sg = torch.sigmoid(self.surp_s * surp + self.surp_b)
                S_mom = (g3[:, t] * 0.8).view(B, 1, 1, 1) * S_mom + torch.einsum("bhi,bhj->bhij", (beta[:, t].unsqueeze(1) * sg) * err, kt)
                M = alpha[:, t].view(B, 1, 1, 1) * M + S_mom
                ot = torch.einsum("bhij,bhj->bhi", M, qt).reshape(B, H * VAL_DIM)
                outs.append(self.head_mix(ot))
        else:
            S_n = self.n_slots
            Km = x.new_zeros(B, S_n, CUE_DIM)
            Vm = x.new_zeros(B, S_n, VAL_DIM)
            Um = x.new_zeros(B, S_n)
            Nm = x.new_zeros(B, S_n)
            Age = x.new_zeros(B, S_n)
            rt = self.rec_temp.clamp(4.0, 30.0)
            rdt = self.read_temp.clamp(4.0, 30.0)
            use_recon = self.kind in ("Hippo-Recon-Kalman", "Hippo-TagCapture-V2")

            if self.kind == "Hippo-TagCapture-V2":
                ctx_all = safe_normalize(self.ctx_adapt(ctx_raw))
                cap_all = safe_normalize(self.cap_adapt(ctx_raw))
                cg = torch.sigmoid(self.cap_gate(x))
                tag_w_all = cg[..., 0:1]
                cap_fire_all = cg[..., 1:2]
                tag_decay = torch.sigmoid(self.tag_decay_logit)
                L = self.tag_len
                Tk = x.new_zeros(B, L, CUE_DIM)
                Tv = x.new_zeros(B, L, VAL_DIM)
                Tc = x.new_zeros(B, L, CTX_DIM)
                Ts = x.new_zeros(B, L)

            for t in range(T):
                kt, vt, qt = k_raw[:, t], v_raw[:, t], q_raw[:, t]
                sf = float(t + 1) / float(T)
                Km, Vm, Um, Nm, Age = self._kalman_reconsolidate_or_alloc(
                    Km, Vm, Um, Nm, Age, kt, vt, beta[:, t], rt, sf, reconsolidate=use_recon
                )

                if self.kind == "Hippo-TagCapture-V2":
                    Ts = Ts * tag_decay
                    slot_i = t % L
                    oh = F.one_hot(torch.tensor(slot_i, device=x.device), num_classes=L).to(x.dtype)
                    oh3 = oh.view(1, L, 1)
                    oh2 = oh.view(1, L)
                    Tk = Tk * (1.0 - oh3) + kt.unsqueeze(1) * oh3
                    Tv = Tv * (1.0 - oh3) + vt.unsqueeze(1) * oh3
                    Tc = Tc * (1.0 - oh3) + ctx_all[:, t].unsqueeze(1) * oh3
                    Ts = Ts * (1.0 - oh2) + tag_w_all[:, t] * oh2

                    cf = cap_fire_all[:, t]
                    csim = torch.bmm(Tc, cap_all[:, t].unsqueeze(-1)).squeeze(-1)
                    tlog = csim * 14.0 + torch.log(Ts.clamp_min(1e-5))
                    cattn = F.softmax(tlog, dim=-1)
                    k_cap_raw = torch.bmm(cattn.unsqueeze(1), Tk).squeeze(1)
                    k_cap = safe_normalize(k_cap_raw, min_norm=0.2)
                    v_cap = torch.bmm(cattn.unsqueeze(1), Tv).squeeze(1)
                    Km, Vm, Um, Nm, Age = self._kalman_reconsolidate_or_alloc(
                        Km, Vm, Um, Nm, Age, k_cap, v_cap, cf, rt, sf, reconsolidate=True
                    )

                rsim = torch.bmm(Km, qt.unsqueeze(-1)).squeeze(-1) + F.softplus(self.recency_bias) * Age
                rsim = torch.where(Um > 0.05, rsim, torch.full_like(rsim, -10.0))
                outs.append(torch.bmm(F.softmax(rsim * rdt, dim=-1).unsqueeze(1), Vm).squeeze(1))

        return torch.stack(outs, dim=1) * self.scale


W2_MODELS = [
    "Transformer-Win",
    "Gated-DeltaNet-Big",
    "TwoTimescale-DeltaNet",
    "Sparse-Delta-Memory-Big",
    "Titans-Surprise-Big",
    "Slot-NoRecon",
    "Hippo-Recon-Kalman",
    "Hippo-TagCapture-V2",
]


def build_w2_model(name: str) -> Tuple[nn.Module, int, int]:
    if name == "Transformer-Win":
        m = WindowedAttnMemory(window=48)
    else:
        m = Wave2MemoryModel(name, n_slots=32, tag_len=24)
    return m, count_params(m), STATE_FLOATS_MAP[name]


# ==================== Data Generators (d_cue=48, exact target cosine drift!) ====================

def _drift_to_cos(proto: np.ndarray, target_cos: float, rng: np.random.Generator) -> np.ndarray:
    """Construct unit vector with EXACT expected cosine similarity `target_cos` to `proto`."""
    eps = rng.normal(0.0, 1.0, size=proto.shape).astype(np.float32)
    # Orthogonalize eps against proto so cosine similarity is controlled cleanly!
    eps = eps - np.dot(eps, proto) * proto
    eps /= (np.linalg.norm(eps) + 1e-8)
    # Small jitter around target_cos (+/- 0.05) for natural variation
    c = float(np.clip(target_cos + rng.uniform(-0.05, 0.05), 0.30, 0.99))
    s = math.sqrt(max(0.0, 1.0 - c * c))
    return (c * proto + s * eps).astype(np.float32)


def sample_drifted_pi_w2(
    batch_size: int,
    seq_len: int,
    n_entities: int,
    n_writes: int,
    n_queries: int,
    target_cos: float,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, List[List[set]]]:
    x = np.zeros((batch_size, seq_len, IN_DIM), dtype=np.float32)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    stale_sets: List[List[set]] = []
    body_len = seq_len - n_queries

    for b in range(batch_size):
        protos = rng.normal(0.0, 1.0, size=(n_entities, CUE_DIM)).astype(np.float32)
        protos /= np.linalg.norm(protos, axis=-1, keepdims=True) + 1e-8

        x[b, :body_len, 1] = 1.0
        dk = rng.normal(0.0, 1.0, size=(body_len, CUE_DIM)).astype(np.float32)
        dk /= np.linalg.norm(dk, axis=-1, keepdims=True) + 1e-8
        x[b, :body_len, 4:52] = dk
        x[b, :body_len, 80:84] = rng.normal(0.0, 0.5, size=(body_len, 4))

        write_pos = np.sort(rng.choice(body_len, size=min(n_writes, body_len), replace=False))
        history: Dict[int, List[int]] = {e: [] for e in range(n_entities)}
        for idx_w, pos in enumerate(write_pos):
            e = idx_w % n_entities if idx_w < 2 * n_entities else int(rng.integers(0, n_entities))
            prev = history[e][-1] if history[e] else -1
            val = int(rng.integers(0, VAL_DIM))
            while val == prev:
                val = int(rng.integers(0, VAL_DIM))
            history[e].append(val)

            x[b, pos, :] = 0.0
            x[b, pos, 0] = 1.0  # WRITE
            x[b, pos, 4:52] = _drift_to_cos(protos[e], target_cos, rng)
            x[b, pos, 64 + val] = 1.0

        written_ents = [e for e in range(n_entities) if len(history[e]) >= 2]
        q_ents = rng.choice(written_ents, size=min(n_queries, len(written_ents)), replace=False)
        b_stale = []
        for qi, e in enumerate(q_ents):
            pos = body_len + qi
            e_int = int(e)
            latest_v = history[e_int][-1]
            stale_v = set(history[e_int][:-1]) - {latest_v}
            x[b, pos, 2] = 1.0  # QUERY
            x[b, pos, 4:52] = _drift_to_cos(protos[e_int], min(0.95, target_cos + 0.05), rng)
            y[b, pos] = latest_v
            b_stale.append(stale_v)
        stale_sets.append(b_stale)
    return torch.from_numpy(x), torch.from_numpy(y), stale_sets


def sample_delayed_salience_w2(
    batch_size: int,
    seq_len: int,
    n_setup: int,
    n_captured: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x = np.zeros((batch_size, seq_len, IN_DIM), dtype=np.float32)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    q_len = n_captured
    body_len = seq_len - q_len

    for b in range(batch_size):
        # 120+ indistinguishable candidate events sharing mode[0]=1
        x[b, :body_len, 0] = 1.0
        dk = rng.normal(0.0, 1.0, size=(body_len, CUE_DIM)).astype(np.float32)
        dk /= np.linalg.norm(dk, axis=-1, keepdims=True) + 1e-8
        dc = rng.normal(0.0, 1.0, size=(body_len, CTX_DIM)).astype(np.float32)
        dc /= np.linalg.norm(dc, axis=-1, keepdims=True) + 1e-8
        x[b, :body_len, 4:52] = dk
        x[b, :body_len, 52:64] = dc
        dvals = rng.integers(0, VAL_DIM, size=body_len)
        for t in range(body_len):
            x[b, t, 64 + dvals[t]] = 1.0
        x[b, :body_len, 80:84] = rng.normal(1.0, 0.35, size=(body_len, 4))

        max_setup_pos = int(body_len * 0.68)
        setup_pos = np.sort(rng.choice(max_setup_pos, size=n_setup, replace=False))
        keys = rng.normal(0.0, 1.0, size=(n_setup, CUE_DIM)).astype(np.float32)
        keys /= np.linalg.norm(keys, axis=-1, keepdims=True) + 1e-8
        cats = rng.normal(0.0, 1.0, size=(n_setup, CTX_DIM)).astype(np.float32)
        cats /= np.linalg.norm(cats, axis=-1, keepdims=True) + 1e-8
        vals = rng.integers(0, VAL_DIM, size=n_setup)

        occupied = set(int(p) for p in setup_pos)
        for i, pos in enumerate(setup_pos):
            x[b, pos, :] = 0.0
            x[b, pos, 0] = 1.0
            x[b, pos, 4:52] = keys[i]
            x[b, pos, 52:64] = cats[i]
            x[b, pos, 64 + vals[i]] = 1.0
            x[b, pos, 80:84] = rng.normal(1.0, 0.35, size=4)

        cap_indices = rng.choice(n_setup, size=n_captured, replace=False)
        for ci in cap_indices:
            t0 = int(setup_pos[ci])
            delta = int(rng.integers(5, 19))  # within tag_len=24 capture window
            t_cap = min(body_len - 1, t0 + delta)
            while t_cap in occupied and t_cap < body_len - 1:
                t_cap += 1
            occupied.add(t_cap)
            x[b, t_cap, :] = 0.0
            x[b, t_cap, 2] = 1.0  # CAPTURE SIGNAL (ctx ONLY!)
            x[b, t_cap, 52:64] = cats[ci]
            x[b, t_cap, 80:84] = 2.5

        for qi, ci in enumerate(cap_indices):
            pos = body_len + qi
            x[b, pos, 3] = 1.0  # QUERY
            x[b, pos, 4:52] = _drift_to_cos(keys[ci], 0.85, rng)
            y[b, pos] = int(vals[ci])

    return torch.from_numpy(x), torch.from_numpy(y)


def sample_combined_pi_tagcapture(
    batch_size: int,
    seq_len: int,
    n_entities: int,
    n_captured: int,
    target_cos: float,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, List[List[set]]]:
    """Ultimate Combined Stress Test:
    1. All entities start as indistinguishable candidate events amid 100+ distractors (mode[0]=1).
    2. A subset `n_captured` receive a DELAYED capture cue Delta steps later (ctx ONLY -> requires Tag-Capture!).
    3. Later in the stream, SOME captured entities receive 2-4 DRIFTED-CUE state updates (mode[1]=1 -> requires
       Labile Reconsolidation to overwrite their captured initial state without stale ghosts!), while OTHER
       captured entities stay unchanged (testing retention of captured initial state!).
    """
    x = np.zeros((batch_size, seq_len, IN_DIM), dtype=np.float32)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    stale_sets: List[List[set]] = []
    q_len = n_captured
    body_len = seq_len - q_len

    for b in range(batch_size):
        # Distractors (mode[0]=1)
        x[b, :body_len, 0] = 1.0
        dk = rng.normal(0.0, 1.0, size=(body_len, CUE_DIM)).astype(np.float32)
        dk /= np.linalg.norm(dk, axis=-1, keepdims=True) + 1e-8
        dc = rng.normal(0.0, 1.0, size=(body_len, CTX_DIM)).astype(np.float32)
        dc /= np.linalg.norm(dc, axis=-1, keepdims=True) + 1e-8
        x[b, :body_len, 4:52] = dk
        x[b, :body_len, 52:64] = dc
        dvals = rng.integers(0, VAL_DIM, size=body_len)
        for t in range(body_len):
            x[b, t, 64 + dvals[t]] = 1.0
        x[b, :body_len, 80:84] = rng.normal(1.0, 0.35, size=(body_len, 4))

        # Phase 1 (first 45% of stream): candidate entity facts + delayed capture cues
        p1_end = int(body_len * 0.45)
        setup_pos = np.sort(rng.choice(p1_end, size=n_entities, replace=False))
        protos = rng.normal(0.0, 1.0, size=(n_entities, CUE_DIM)).astype(np.float32)
        protos /= np.linalg.norm(protos, axis=-1, keepdims=True) + 1e-8
        cats = rng.normal(0.0, 1.0, size=(n_entities, CTX_DIM)).astype(np.float32)
        cats /= np.linalg.norm(cats, axis=-1, keepdims=True) + 1e-8

        history: Dict[int, List[int]] = {}
        occupied = set(int(p) for p in setup_pos)
        for i, pos in enumerate(setup_pos):
            v0 = int(rng.integers(0, VAL_DIM))
            history[i] = [v0]
            x[b, pos, :] = 0.0
            x[b, pos, 0] = 1.0
            x[b, pos, 4:52] = _drift_to_cos(protos[i], target_cos, rng)
            x[b, pos, 52:64] = cats[i]
            x[b, pos, 64 + v0] = 1.0
            x[b, pos, 80:84] = rng.normal(1.0, 0.35, size=4)

        cap_ents = rng.choice(n_entities, size=n_captured, replace=False)
        cap_times = {}
        for ci in cap_ents:
            t0 = int(setup_pos[ci])
            t_cap = min(body_len - 20, t0 + int(rng.integers(5, 18)))
            while t_cap in occupied and t_cap < body_len - 15:
                t_cap += 1
            occupied.add(t_cap)
            cap_times[int(ci)] = t_cap
            x[b, t_cap, :] = 0.0
            x[b, t_cap, 2] = 1.0  # CAPTURE SIGNAL
            x[b, t_cap, 52:64] = cats[ci]
            x[b, t_cap, 80:84] = 2.5

        # Phase 2 (second half): Half of the captured entities undergo 2-3 DRIFTED-CUE direct updates (mode[1]=1)!
        upd_ents = cap_ents[: n_captured // 2]
        free_p2 = [t for t in range(int(body_len * 0.55), body_len) if t not in occupied]
        n_upd_total = min(len(free_p2), len(upd_ents) * 3)
        upd_pos = np.sort(rng.choice(free_p2, size=n_upd_total, replace=False))
        for idx_u, pos in enumerate(upd_pos):
            e = int(upd_ents[idx_u % len(upd_ents)])
            prev = history[e][-1]
            v_new = int(rng.integers(0, VAL_DIM))
            while v_new == prev:
                v_new = int(rng.integers(0, VAL_DIM))
            history[e].append(v_new)
            x[b, pos, :] = 0.0
            x[b, pos, 1] = 1.0  # EXPLICIT UPDATE (must reconsolidate captured entity!)
            x[b, pos, 4:52] = _drift_to_cos(protos[e], target_cos, rng)
            x[b, pos, 64 + v_new] = 1.0

        # Tail queries: ask for ALL captured entities (both updated & untouched!)
        b_stale = []
        for qi, ci in enumerate(cap_ents):
            pos = body_len + qi
            e = int(ci)
            latest_v = history[e][-1]
            stale_v = set(history[e][:-1]) - {latest_v}
            x[b, pos, 3] = 1.0  # QUERY
            x[b, pos, 4:52] = _drift_to_cos(protos[e], min(0.92, target_cos + 0.05), rng)
            y[b, pos] = latest_v
            b_stale.append(stale_v)
        stale_sets.append(b_stale)

    return torch.from_numpy(x), torch.from_numpy(y), stale_sets


@torch.no_grad()
def eval_model(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    stale_sets: Optional[List[List[set]]] = None,
) -> Dict[str, float]:
    model.eval()
    preds = model(x).argmax(dim=-1)
    mask = y != -100
    total = int(mask.sum().item())
    correct = int((preds[mask] == y[mask]).sum().item())
    res = {"acc": round(100.0 * correct / max(1, total), 2)}
    if stale_sets is not None:
        stale_hits = 0
        for b in range(x.shape[0]):
            q_pos = torch.where(mask[b])[0].tolist()
            for qi, pos in enumerate(q_pos):
                p = int(preds[b, pos].item())
                t = int(y[b, pos].item())
                if p != t and p in stale_sets[b][qi]:
                    stale_hits += 1
        res["stale_ghost_pct"] = round(100.0 * stale_hits / max(1, total), 2)
    return res


def run_wave2a(seeds: List[int], steps: int, batch_size: int) -> Dict[str, Any]:
    ev_rng = np.random.default_rng(20261130)

    # Fixed eval sets
    pi_id = sample_drifted_pi_w2(256, 160, n_entities=18, n_writes=72, n_queries=12, target_cos=0.72, rng=ev_rng)
    pi_ood = sample_drifted_pi_w2(256, 320, n_entities=22, n_writes=154, n_queries=12, target_cos=0.72, rng=ev_rng)
    # Drift phase diagram eval sets (at OOD T=320 across 5 cosine levels!)
    cos_levels = [0.95, 0.85, 0.75, 0.65, 0.55]
    phase_sets = {
        str(c): sample_drifted_pi_w2(192, 240, n_entities=20, n_writes=110, n_queries=12, target_cos=c, rng=ev_rng)
        for c in cos_levels
    }

    ds_id = sample_delayed_salience_w2(256, 150, n_setup=16, n_captured=8, rng=ev_rng)
    ds_ood = sample_delayed_salience_w2(256, 280, n_setup=24, n_captured=10, rng=ev_rng)

    comb_id = sample_combined_pi_tagcapture(256, 170, n_entities=16, n_captured=8, target_cos=0.74, rng=ev_rng)
    comb_ood = sample_combined_pi_tagcapture(256, 300, n_entities=22, n_captured=10, target_cos=0.74, rng=ev_rng)

    results: Dict[str, Any] = {"Drifted-PI": {}, "Drift-Phase": {}, "Delayed-Salience": {}, "Combined-PI-Tag": {}}

    for task in ("Drifted-PI", "Delayed-Salience", "Combined-PI-Tag"):
        print(f"\n=== Track B1 Wave 2A: {task} ({steps} steps, seeds={seeds}) ===")
        for name in W2_MODELS:
            runs = []
            phase_runs = {str(c): [] for c in cos_levels}
            for seed in seeds:
                set_seed(seed)
                model, n_params, state_fl = build_w2_model(name)
                opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)
                rng = np.random.default_rng(seed * 1337 + (1 if task == "Drifted-PI" else 2 if task == "Delayed-Salience" else 3))

                t0 = time.perf_counter()
                model.train()
                for _ in range(steps):
                    if task == "Drifted-PI":
                        bx, by, _ = sample_drifted_pi_w2(batch_size, 160, n_entities=18, n_writes=72, n_queries=12, target_cos=0.72, rng=rng)
                    elif task == "Delayed-Salience":
                        bx, by = sample_delayed_salience_w2(batch_size, 150, n_setup=16, n_captured=8, rng=rng)
                    else:
                        bx, by, _ = sample_combined_pi_tagcapture(batch_size, 170, n_entities=16, n_captured=8, target_cos=0.74, rng=rng)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(bx).reshape(-1, VAL_DIM), by.reshape(-1), ignore_index=-100)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                dt = time.perf_counter() - t0

                if task == "Drifted-PI":
                    r_id = eval_model(model, pi_id[0], pi_id[1], pi_id[2])
                    r_ood = eval_model(model, pi_ood[0], pi_ood[1], pi_ood[2])
                    for c in cos_levels:
                        px, py, pst = phase_sets[str(c)]
                        phase_runs[str(c)].append(eval_model(model, px, py, pst))
                elif task == "Delayed-Salience":
                    r_id = eval_model(model, ds_id[0], ds_id[1])
                    r_ood = eval_model(model, ds_ood[0], ds_ood[1])
                else:
                    r_id = eval_model(model, comb_id[0], comb_id[1], comb_id[2])
                    r_ood = eval_model(model, comb_ood[0], comb_ood[1], comb_ood[2])

                runs.append({"seed": seed, "params": n_params, "state_floats": state_fl, "time_s": round(dt, 2), "id": r_id, "ood": r_ood})

            id_m = float(np.mean([r["id"]["acc"] for r in runs]))
            id_s = float(np.std([r["id"]["acc"] for r in runs]))
            ood_m = float(np.mean([r["ood"]["acc"] for r in runs]))
            ood_s = float(np.std([r["ood"]["acc"] for r in runs]))
            entry: Dict[str, Any] = {
                "params": runs[0]["params"],
                "state_floats": runs[0]["state_floats"],
                "id_acc_mean": round(id_m, 2),
                "id_acc_std": round(id_s, 2),
                "ood_acc_mean": round(ood_m, 2),
                "ood_acc_std": round(ood_s, 2),
                "runs": runs,
            }
            if "stale_ghost_pct" in runs[0]["id"]:
                entry["id_ghost_mean"] = round(float(np.mean([r["id"]["stale_ghost_pct"] for r in runs])), 2)
                entry["ood_ghost_mean"] = round(float(np.mean([r["ood"]["stale_ghost_pct"] for r in runs])), 2)
                print(
                    f"  [{task:16s}] {name:24s} state={runs[0]['state_floats']:4d}f "
                    f"ID={id_m:5.2f}±{id_s:4.2f}% (ghost={entry['id_ghost_mean']:4.1f}%) | "
                    f"OOD={ood_m:5.2f}±{ood_s:4.2f}% (ghost={entry['ood_ghost_mean']:4.1f}%) [{runs[0]['time_s']:.1f}s]"
                )
            else:
                print(
                    f"  [{task:16s}] {name:24s} state={runs[0]['state_floats']:4d}f "
                    f"ID={id_m:5.2f}±{id_s:4.2f}% | OOD={ood_m:5.2f}±{ood_s:4.2f}% [{runs[0]['time_s']:.1f}s]"
                )
            results[task][name] = entry

            if task == "Drifted-PI":
                results["Drift-Phase"][name] = {
                    str(c): {
                        "acc_mean": round(float(np.mean([r["acc"] for r in phase_runs[str(c)]])), 2),
                        "acc_std": round(float(np.std([r["acc"] for r in phase_runs[str(c)]])), 2),
                        "ghost_mean": round(float(np.mean([r["stale_ghost_pct"] for r in phase_runs[str(c)]])), 2),
                    }
                    for c in cos_levels
                }
    return results


def plot_wave2a(data: Dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    colors = {
        "Transformer-Win": "#64748b",
        "Gated-DeltaNet-Big": "#3b82f6",
        "TwoTimescale-DeltaNet": "#6366f1",
        "Sparse-Delta-Memory-Big": "#06b6d4",
        "Titans-Surprise-Big": "#f59e0b",
        "Slot-NoRecon": "#a855f7",
        "Hippo-Recon-Kalman": "#10b981",
        "Hippo-TagCapture-V2": "#ef4444",
    }
    short = ["WinAttn", "GDelta\n(4096f)", "2-Time\n(4096f)", "SparseDM\n(4096f)", "Titans\n(4096f)", "SlotNoRec\n(2112f)", "HippoKal\n(2112f)", "HippoTag\n(3960f)"]
    x = np.arange(len(W2_MODELS))

    # Panel 1: Drifted-PI
    ax = axes[0, 0]
    id_v = [data["Drifted-PI"][m]["id_acc_mean"] for m in W2_MODELS]
    id_e = [data["Drifted-PI"][m]["id_acc_std"] for m in W2_MODELS]
    ood_v = [data["Drifted-PI"][m]["ood_acc_mean"] for m in W2_MODELS]
    ood_e = [data["Drifted-PI"][m]["ood_acc_std"] for m in W2_MODELS]
    ax.bar(x - 0.18, id_v, width=0.35, yerr=id_e, color=[colors[m] for m in W2_MODELS], alpha=0.92, capsize=3, label="ID T=160")
    ax.bar(x + 0.18, ood_v, width=0.35, yerr=ood_e, color=[colors[m] for m in W2_MODELS], alpha=0.45, hatch="//", capsize=3, label="2x OOD T=320")
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel("Latest-State Accuracy %")
    ax.set_title("Exp 1: Drifted-Cue Proactive Interference (cos ≈ 0.72, State-Matched)")
    ax.legend(fontsize=8)

    # Panel 2: Drift Phase Diagram
    ax = axes[0, 1]
    cos_vals = [0.95, 0.85, 0.75, 0.65, 0.55]
    for m in ["Gated-DeltaNet-Big", "Sparse-Delta-Memory-Big", "Titans-Surprise-Big", "Slot-NoRecon", "Hippo-Recon-Kalman", "Hippo-TagCapture-V2"]:
        ys = [data["Drift-Phase"][m][str(c)]["acc_mean"] for c in cos_vals]
        es = [data["Drift-Phase"][m][str(c)]["acc_std"] for c in cos_vals]
        lw = 2.6 if "Hippo" in m else 1.8
        ax.errorbar(cos_vals, ys, yerr=es, marker="o", linewidth=lw, color=colors[m], label=m, capsize=3)
    ax.invert_xaxis()  # harder drift goes left -> right
    ax.set_xlabel("Update Cue Cosine Similarity (harder drift →)")
    ax.set_ylabel("Latest-State Accuracy % (OOD T=240)")
    ax.set_title("Exp 2: Semantic/Cue Drift Phase Diagram")
    ax.set_ylim(0, 105); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    # Panel 3: Delayed-Salience (State-Byte-Matched!)
    ax = axes[1, 0]
    id_v = [data["Delayed-Salience"][m]["id_acc_mean"] for m in W2_MODELS]
    id_e = [data["Delayed-Salience"][m]["id_acc_std"] for m in W2_MODELS]
    ood_v = [data["Delayed-Salience"][m]["ood_acc_mean"] for m in W2_MODELS]
    ood_e = [data["Delayed-Salience"][m]["ood_acc_std"] for m in W2_MODELS]
    ax.bar(x - 0.18, id_v, width=0.35, yerr=id_e, color=[colors[m] for m in W2_MODELS], alpha=0.92, capsize=3, label="ID T=150")
    ax.bar(x + 0.18, ood_v, width=0.35, yerr=ood_e, color=[colors[m] for m in W2_MODELS], alpha=0.45, hatch="//", capsize=3, label="2x OOD T=280")
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel("Delayed Setup Recall %")
    ax.set_title("Exp 3: Delayed-Salience Capture (Baselines Have ≥ State Floats!)")
    ax.legend(fontsize=8)

    # Panel 4: Combined PI + TagCapture
    ax = axes[1, 1]
    id_v = [data["Combined-PI-Tag"][m]["id_acc_mean"] for m in W2_MODELS]
    id_e = [data["Combined-PI-Tag"][m]["id_acc_std"] for m in W2_MODELS]
    ood_v = [data["Combined-PI-Tag"][m]["ood_acc_mean"] for m in W2_MODELS]
    ood_e = [data["Combined-PI-Tag"][m]["ood_acc_std"] for m in W2_MODELS]
    ax.bar(x - 0.18, id_v, width=0.35, yerr=id_e, color=[colors[m] for m in W2_MODELS], alpha=0.92, capsize=3, label="ID T=170")
    ax.bar(x + 0.18, ood_v, width=0.35, yerr=ood_e, color=[colors[m] for m in W2_MODELS], alpha=0.45, hatch="//", capsize=3, label="2x OOD T=300")
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel("Combined Latest Recall %")
    ax.set_title("Exp 4: Combined Delayed Tag-Capture + Drifted Reconsolidation")
    ax.legend(fontsize=8)

    fig.suptitle("Track B1 Wave 2A: State-Byte-Matched Kalman Reconsolidation & Retroactive Synaptic Tagging", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    if args.smoke:
        args.seeds = [0]
        args.steps = 20
        args.batch_size = 16

    data = run_wave2a(args.seeds, steps=args.steps, batch_size=args.batch_size)
    res_dir = Path(__file__).resolve().parent.parent / "results"
    res_dir.mkdir(exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    out_json = res_dir / f"wave2a_state_matched{suffix}.json"
    out_png = res_dir / f"wave2a_state_matched{suffix}.png"
    out_json.write_text(json.dumps(data, indent=2))
    plot_wave2a(data, out_png)
    print(f"\nSaved Wave 2A results to {out_json} and {out_png}")


if __name__ == "__main__":
    main()
