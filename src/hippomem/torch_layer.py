"""Reusable PyTorch Native DG-CA3 HippoKalman Block & Strictly Causal Event-Boundary Segmentation.

Drop-in episodic memory layer for causal Transformer language models featuring:
  1. Strictly Causal Dentate Gyrus (DG) Pattern Separation (running-mean centering)
  2. Multi-Head CA3 Attractor-Targeted Kalman Labile Reconsolidation + Consensus Similarity
  3. Straight-Through Unit-Sphere Projection (unit backward Jacobian across arbitrary horizons)
  4. Optional Strictly Causal Event-Boundary Segmentation (Theta-Cycle Chunking)
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_norm(z: torch.Tensor, min_norm: float = 0.15) -> torch.Tensor:
    n = torch.sqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6).clamp_min(min_norm)
    return z / n


def compute_causal_event_layout(
    token_ids: np.ndarray,
    boundary_token_ids: set[int],
    c_max: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Strictly causal event segmentation: token t's event ID depends ONLY on tokens 0..t-1."""
    B, T = token_ids.shape
    ev_id = np.zeros((B, T), dtype=np.int64)
    pos_in = np.zeros((B, T), dtype=np.int64)
    max_e = 1
    for b in range(B):
        e = 0
        p = 0
        for t in range(T):
            ev_id[b, t] = e
            pos_in[b, t] = p
            p += 1
            if int(token_ids[b, t]) in boundary_token_ids or p >= c_max:
                e += 1
                p = 0
        n_ev = e + (1 if p > 0 else 0)
        if n_ev > max_e:
            max_e = n_ev
    nonempty = np.zeros((B, max_e), dtype=np.bool_)
    for b in range(B):
        nonempty[b, : int(ev_id[b, -1]) + 1] = True
    return ev_id, pos_in, nonempty, max_e


class DGCA3HippoKalmanBlock(nn.Module):
    """Strictly causal DG-CA3 HippoKalman episodic memory layer for hybrid Transformer LMs."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        chunk_size: int = 8,
        n_slots: int = 32,
        d_ff: Optional[int] = None,
        use_short_conv: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.n_slots = n_slots
        self.use_short_conv = use_short_conv
        ff = d_ff if d_ff is not None else 4 * d_model

        self.ln1 = nn.LayerNorm(d_model)
        if use_short_conv:
            self.short_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model)
            self.local_gate = nn.Linear(d_model, d_model)

        self.k_pool_score = nn.Linear(d_model, 1)
        self.v_pool_score = nn.Linear(d_model, 1)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.gate_proj = nn.Linear(d_model, n_heads)
        self.out_ln = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.res_scale = nn.Parameter(torch.full((1, 1, d_model), 0.75))

        with torch.no_grad():
            self.k_proj.weight.copy_(self.q_proj.weight)
            self.k_proj.bias.copy_(self.q_proj.bias)
            self.gate_proj.bias.zero_()

        self.dg_alpha_logit = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.75))
        self.consensus_logit = nn.Parameter(torch.full((1, n_heads, 1), 1.5))
        self.rec_thresh = nn.Parameter(torch.full((1, n_heads, 1), 0.34))
        self.rec_temp_log = nn.Parameter(torch.full((1, n_heads, 1), math.log(14.0)))
        self.read_temp_log = nn.Parameter(torch.full((1, n_heads, 1), math.log(14.0)))
        self.recency_bias = nn.Parameter(torch.full((1, n_heads, 1), -2.5))
        self.labile_bias = nn.Parameter(torch.full((1, n_heads, 1), 1.8))
        self.labile_err_w = nn.Parameter(torch.full((1, n_heads, 1), 1.5))
        self.min_kalman_lr = nn.Parameter(torch.full((1, n_heads, 1), -2.2))
        self.register_buffer("tie", torch.linspace(0.0, 0.05, n_slots).view(1, 1, n_slots))

        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(), nn.Linear(ff, d_model))

    def forward(
        self,
        x: torch.Tensor,
        event_layout: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim
        h = self.ln1(x)

        local_mix = 0.0
        if self.use_short_conv:
            conv_out = self.short_conv(F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
            local_mix = F.silu(conv_out) * torch.sigmoid(self.local_gate(h))

        if event_layout is None:
            cs = self.chunk_size
            pad = (cs - (T % cs)) % cs
            h_pad = F.pad(h, (0, 0, 0, pad)) if pad > 0 else h
            T_pad = h_pad.shape[1]
            E_max = T_pad // cs
            h_ev = h_pad.view(B, E_max, cs, C)
            valid_ev = torch.ones(B, E_max, cs, 1, device=x.device, dtype=torch.bool)
            ev_nonempty = torch.ones(B, E_max, device=x.device, dtype=torch.bool)
            flat_slot = None
        else:
            ev_id, pos_in, ev_nonempty, E_max = event_layout
            cs = int(pos_in.max().item()) + 1
            flat_slot = ev_id * cs + pos_in
            h_ev = x.new_zeros(B, E_max * cs, C)
            h_ev.scatter_(1, flat_slot.unsqueeze(-1).expand(-1, -1, C), h)
            h_ev = h_ev.view(B, E_max, cs, C)
            valid_ev = torch.zeros(B, E_max * cs, device=x.device, dtype=torch.bool)
            valid_ev.scatter_(1, flat_slot, torch.ones(B, T, device=x.device, dtype=torch.bool))
            valid_ev = valid_ev.view(B, E_max, cs, 1)

        ks = self.k_pool_score(h_ev).masked_fill(~valid_ev, -1e4)
        vs = self.v_pool_score(h_ev).masked_fill(~valid_ev, -1e4)
        kw_p = F.softmax(ks, dim=2) * valid_ev.to(h.dtype)
        vw_p = F.softmax(vs, dim=2) * valid_ev.to(h.dtype)
        ep_k = (kw_p * h_ev).sum(dim=2)
        ep_v = (vw_p * h_ev).sum(dim=2)

        q_raw = self.q_proj(h_ev).view(B, E_max, cs, H, D)
        k_raw = self.k_proj(ep_k).view(B, E_max, H, D)
        v_ep = self.v_proj(ep_v).view(B, E_max, H, D)
        beta = torch.sigmoid(self.gate_proj(0.5 * (ep_k + ep_v))).view(B, E_max, H, 1) * ev_nonempty.view(B, E_max, 1, 1).to(h.dtype)

        # Strictly causal Dentate Gyrus (DG) Pattern Separation
        dg_a = torch.sigmoid(self.dg_alpha_logit)
        if E_max > 1:
            k_cnt = torch.arange(1, E_max, device=x.device, dtype=k_raw.dtype).view(1, -1, 1, 1)
            mu_k = torch.cat([torch.zeros_like(k_raw[:, :1]), torch.cumsum(k_raw, dim=1)[:, :-1] / k_cnt], dim=1)
            v_cnt = valid_ev.sum(dim=2).clamp_min(1).view(B, E_max, 1, 1).to(q_raw.dtype)
            q_cm = (q_raw * valid_ev.unsqueeze(-1).to(q_raw.dtype)).sum(dim=2) / v_cnt
            mu_q = torch.cat([torch.zeros_like(q_cm[:, :1]), torch.cumsum(q_cm, dim=1)[:, :-1] / k_cnt], dim=1).unsqueeze(2)
        else:
            mu_k, mu_q = torch.zeros_like(k_raw), torch.zeros_like(q_raw)

        q_c = safe_norm(q_raw - dg_a.unsqueeze(2) * mu_q).float().transpose(0, 1).contiguous()
        k_c = safe_norm(k_raw - dg_a * mu_k).float().transpose(0, 1).contiguous()
        v_c = v_ep.float().transpose(0, 1).contiguous()
        b_c = beta.float().transpose(0, 1).contiguous()

        S = self.n_slots
        Km = q_c.new_zeros(B, H, S, D)
        Vm = q_c.new_zeros(B, H, S, D)
        Um = q_c.new_zeros(B, H, S)
        Nm = q_c.new_zeros(B, H, S)
        Age = q_c.new_zeros(B, H, S)

        rt = self.rec_temp_log.float().exp().clamp(4.0, 28.0)
        rdt = self.read_temp_log.float().exp().clamp(4.0, 28.0)
        rb = F.softplus(self.recency_bias.float()).unsqueeze(1)
        cons = torch.sigmoid(self.consensus_logit.float())
        rec_th = self.rec_thresh.float()
        lab_b, lab_w = self.labile_bias.float(), self.labile_err_w.float()
        eta_min = torch.sigmoid(self.min_kalman_lr.float()) * 0.25
        tie = self.tie.float()
        sf_vec = torch.linspace(1.0 / float(E_max), 1.0, E_max, device=x.device, dtype=torch.float32)

        out_chunks: List[torch.Tensor] = []
        for e in range(E_max):
            # 1. Strictly causal READ from committed attractors (e-1)
            rsim_h = torch.einsum("bhsd,bchd->bchs", Km, q_c[e])
            rsim = cons.unsqueeze(1) * rsim_h.mean(dim=2, keepdim=True) + (1.0 - cons.unsqueeze(1)) * rsim_h
            rsim = rsim + rb * Age.unsqueeze(1)
            occ = (Um > 0.05).unsqueeze(1)
            r_attn = F.softmax(torch.where(occ, rsim, torch.full_like(rsim, -10.0)) * rdt.unsqueeze(1), dim=-1)
            oc = torch.einsum("bchs,bhsd->bchd", r_attn, Vm) * occ.any(dim=-1, keepdim=True).float()
            out_chunks.append(oc)

            # 2. CA3 Attractor-Targeted Kalman Labile Reconsolidation + ST Unit-Sphere Projection
            kc, vc, wg = k_c[e], v_c[e], b_c[e]
            sim_h = torch.einsum("bhsd,bhd->bhs", Km, kc)
            sim = cons * sim_h.mean(dim=1, keepdim=True) + (1.0 - cons) * sim_h
            sim_o = torch.where(Um > 0.05, sim, torch.full_like(sim, -2.0))
            ms, _ = sim_o.max(dim=-1, keepdim=True)
            is_m = torch.sigmoid(rt * (ms - rec_th))

            soft = F.softmax(sim_o * rt, dim=-1)
            hard = F.one_hot(sim_o.argmax(dim=-1), num_classes=S).float()
            wm = hard - soft.detach() + soft
            wa = F.one_hot((Um + tie).argmin(dim=-1), num_classes=S).float()
            sw = is_m * wm + (1.0 - is_m) * wa

            v_old = torch.einsum("bhs,bhsd->bhd", wm, Vm)
            pred_err = torch.sqrt(((vc - v_old) ** 2).sum(dim=-1, keepdim=True) + 1e-6)
            labile = torch.sigmoid(lab_b + lab_w * pred_err)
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
            Age = (1.0 - wg * sw) * Age + (wg * sw) * sf_vec[e]

        if len(out_chunks) <= 128:
            mem_ev = torch.stack(out_chunks, dim=1)
        else:
            mem_ev = torch.cat([torch.stack(out_chunks[i : i + 128], dim=1) for i in range(0, len(out_chunks), 128)], dim=1)

        if flat_slot is None:
            mem_out = mem_ev.to(x.dtype).reshape(B, E_max * cs, C)[:, :T, :]
        else:
            mem_out = mem_ev.to(x.dtype).reshape(B, E_max * cs, C).gather(1, flat_slot.unsqueeze(-1).expand(-1, -1, C))

        x = x + local_mix + self.res_scale * self.out_proj(self.out_ln(mem_out))
        x = x + self.ff(self.ln2(x))
        return x
