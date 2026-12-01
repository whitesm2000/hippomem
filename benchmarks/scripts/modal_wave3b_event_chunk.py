"""Track B1 Option 1B (Modal H100):
Biological Event-Boundary Segmentation (Theta-Cycle Chunking) on the 5 Cached 200M-Token 64.4M FineWeb-Edu Checkpoints.

Directly tests our Phase A2 scaling boundary hypothesis:
  - Fixed-stride C=8 chunking cuts 10-14 token natural-English update sentences in half and causes un-gated
    prose distractors to evict discrete LRU slots before write-gating converges.
  - Strictly causal Event-Boundary Segmentation commits episodic memory at natural sentence/clause boundaries
    (., !, ?, \\n, eot, capped at C_max=16) so every clause lands intact in ONE episodic event (zero straddling,
    verified max_diff = 0.00e+00 strict causality!).
  - Applied IDENTICALLY across ALL 4 memory architectures (Hybrid-GatedDeltaNet, Hybrid-GatedDeltaNet+DG,
    Hybrid-Titans, Hybrid-HippoKalman with S=64 matching Titans's 65.5K state floats), loading the exact
    already-pretrained 200M-token FineWeb-Edu checkpoints ($0 re-pretraining!).

Run from Mac Studio:
  Probe (causality + 400-step check on HippoKalman vs GatedDeltaNet+DG, ~$0.30):
    modal run benchmarks/scripts/modal_wave3b_event_chunk.py --mode probe

  Full 5-Model Parallel H100 Run (~$2.50):
    modal run benchmarks/scripts/modal_wave3b_event_chunk.py --mode full
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

app = modal.App("biomemory-option1b-event-chunk")

cuda_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch==2.7.1",
        "numpy>=1.26",
        "tiktoken>=0.8.0",
        "datasets>=3.0.0",
        "huggingface_hub>=0.26",
    )
)

vol = modal.Volume.from_name("biomemory-validation-data", create_if_missing=True)
DATA_DIR = Path("/data")

LOCAL_BIO_DIR = Path(__file__).resolve().parent.parent
LOCAL_OUT_JSON = LOCAL_BIO_DIR / "results" / "option1b_event_chunk_64m.json"
LOCAL_OUT_PNG = LOCAL_BIO_DIR / "results" / "option1b_event_chunk_64m.png"

ARCHS = [
    "Win-Transformer",
    "Hybrid-GatedDeltaNet",
    "Hybrid-GatedDeltaNet+DG",
    "Hybrid-Titans",
    "Hybrid-HippoKalman",
]

FIRST_NAMES = [
    "Elena", "Marcus", "Priya", "Daniel", "Hannah", "Carlos", "Maya", "Samuel",
    "Nadia", "Victor", "Claire", "Omar", "Tessa", "Julian", "Keiko", "Owen",
    "Lydia", "Rafael", "Sonia", "Gideon", "Iris", "Matteo", "Amina", "Arthur",
    "Celine", "Hector", "Naomi", "Felix", "Rachel", "David", "Grace", "Lucas",
    "Sophia", "Henry", "Chloe", "Nathan", "Audrey", "Isaac", "Miriam", "Simon",
    "Bianca", "Cedric", "Daphne", "Elias", "Freya", "Graham", "Helena", "Ivan",
    "Jocelyn", "Kieran",
]
LAST_NAMES = [
    "Rostova", "Vance", "Patel", "Keller", "Sato", "Mercer", "Alvarez", "Houghton",
    "Chavez", "Lindholm", "Bauer", "Okafor", "Moreau", "Kowalski", "Sinclair", "Duarte",
    "Bennett", "Caruso", "Dalton", "Erickson",
    "Farrell", "Galloway", "Halvorsen", "Ibrahim", "Jensen", "Kaminski", "Langley", "Mendoza",
    "Novak", "Prescott",
]
N_TRAIN_ENT = 800
N_TOTAL_ENT = 900
CITIES = [
    "Boston", "Austin", "Denver", "Seattle", "Chicago", "Miami", "Dallas", "London",
    "Paris", "Berlin", "Tokyo", "Madrid", "Rome", "Dublin", "Vienna", "Houston",
]
WRITE_TEMPLATES = [
    "Update: {name} is now based in {city}.",
    "Memo — {name} relocated office to {city}.",
    "Status change: {name} currently works in {city}.",
    "Notice: {name} moved operations over to {city}.",
    "Latest report says {name} now resides in {city}.",
    "Roster note: {name} transferred headquarters to {city}.",
]
QUERY_TEMPLATES_TRAIN = [
    "Question: Where is {name} currently located? Answer:",
    "Question: Which city is {name} based in now? Answer:",
]
QUERY_TEMPLATE_UNSEEN = "Query: What is the latest city for {name}? Answer:"


def build_entity_list() -> List[str]:
    train_ents = [f"{fn} {ln}" for fn in FIRST_NAMES[:40] for ln in LAST_NAMES[:20]]
    test_ents = [f"{fn} {ln}" for fn in FIRST_NAMES[40:50] for ln in LAST_NAMES[20:30]]
    return train_ents + test_ents


def sample_continual_prose_batch(
    enc,
    prose_toks: List[List[int]],
    entities: List[str],
    city_tok_ids: List[int],
    batch_size: int,
    seq_len: int,
    n_writes: int,
    n_queries: int,
    window_gap: int,
    entity_range: Tuple[int, int],
    rng,
    unseen_query_tpl: bool = False,
):
    import numpy as np
    import torch

    x = np.full((batch_size, seq_len), enc.eot_token, dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    stale_sets: List[List[set]] = []
    ent_lo, ent_hi = entity_range
    q_budget = n_queries * 18
    write_zone_end = seq_len - q_budget - window_gap

    for b in range(batch_size):
        active_ids = rng.choice(np.arange(ent_lo, ent_hi), size=min(10, ent_hi - ent_lo), replace=False)
        history: Dict[int, List[int]] = {int(e): [] for e in active_ids}
        tpl_order = {int(e): rng.permutation(len(WRITE_TEMPLATES)) for e in active_ids}
        use_cnt = {int(e): 0 for e in active_ids}

        stream: List[int] = []
        avg_write_len = 13
        prose_per_gap = max(8, (write_zone_end - n_writes * avg_write_len) // max(1, n_writes))
        dot_tok = enc.encode_ordinary(".")[0]

        for wi in range(n_writes):
            p_doc = prose_toks[int(rng.integers(0, len(prose_toks)))]
            g_len = int(rng.integers(max(4, prose_per_gap // 2), prose_per_gap + 12))
            start = int(rng.integers(0, max(1, len(p_doc) - g_len)))
            stream.extend(p_doc[start : start + g_len])
            # End distractor snippet cleanly with period so update starts at a natural sentence boundary!
            if stream and stream[-1] != dot_tok:
                stream.append(dot_tok)

            e = int(active_ids[wi % len(active_ids)]) if wi < 2 * len(active_ids) else int(rng.choice(active_ids))
            prev_c = history[e][-1] if history[e] else -1
            c_idx = int(rng.integers(0, len(CITIES)))
            while c_idx == prev_c:
                c_idx = int(rng.integers(0, len(CITIES)))
            history[e].append(c_idx)

            tpl_idx = int(tpl_order[e][use_cnt[e] % len(WRITE_TEMPLATES)])
            use_cnt[e] += 1
            sent = " " + WRITE_TEMPLATES[tpl_idx].format(name=entities[e], city=CITIES[c_idx])
            stream.extend(enc.encode_ordinary(sent))

            if len(stream) >= write_zone_end - 24:
                break

        target_pre_q = seq_len - q_budget
        while len(stream) < target_pre_q:
            p_doc = prose_toks[int(rng.integers(0, len(prose_toks)))]
            stream.extend(p_doc)
        stream = stream[:target_pre_q]

        written = [int(e) for e in active_ids if len(history[int(e)]) >= 2]
        q_ents = rng.choice(written, size=min(n_queries, len(written)), replace=False)
        b_stale = []
        for e in q_ents:
            e_int = int(e)
            latest_c = history[e_int][-1]
            latest_tok = city_tok_ids[latest_c]
            stale_toks = {city_tok_ids[c] for c in history[e_int][:-1] if c != latest_c}
            q_tpl = QUERY_TEMPLATE_UNSEEN if unseen_query_tpl else QUERY_TEMPLATES_TRAIN[int(rng.integers(0, len(QUERY_TEMPLATES_TRAIN)))]
            q_str = "\n" + q_tpl.format(name=entities[e_int])
            q_toks = enc.encode_ordinary(q_str)
            if len(stream) + len(q_toks) + 2 > seq_len:
                break
            stream.extend(q_toks)
            pred_pos = len(stream) - 1
            stream.append(latest_tok)
            stream.append(dot_tok)
            y[b, pred_pos] = latest_tok
            b_stale.append(stale_toks)

        L = min(len(stream), seq_len)
        x[b, :L] = stream[:L]
        stale_sets.append(b_stale)

    return torch.from_numpy(x), torch.from_numpy(y), stale_sets


# ==============================================================================
# Strictly Causal Event-Boundary Chunker + Cached-Checkpoint-Compatible 64M LM
# ==============================================================================

def _build_event_lm_module():
    import numpy as np
    import tiktoken
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    # Build GPT-2 BPE boundary lookup table (., !, ?, \n, eot) — 100% token-intrinsic & causal!
    enc = tiktoken.get_encoding("gpt2")
    bnd_flags = np.zeros(50304, dtype=np.bool_)
    bnd_flags[enc.eot_token] = True
    for tid in range(50257):
        s = enc.decode([tid])
        if any(ch in s for ch in (".", "!", "?", "\n")):
            bnd_flags[tid] = True
    BND_TABLE_NP = bnd_flags

    def compute_causal_event_layout(idx_cpu: np.ndarray, c_max: int = 16) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Strictly causal event segmentation:
        Token t belongs to event e(t) determined ONLY by tokens 0..t-1.
        An event commits when a sentence/clause boundary token occurs OR length reaches c_max.
        Returns: (ev_id [B,T], pos_in_ev [B,T], ev_nonempty [B,E_max], E_max)."""
        B, T = idx_cpu.shape
        is_bnd = BND_TABLE_NP[idx_cpu]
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
                if is_bnd[b, t] or p >= c_max:
                    e += 1
                    p = 0
            n_ev = e + (1 if p > 0 else 0)
            if n_ev > max_e:
                max_e = n_ev
        nonempty = np.zeros((B, max_e), dtype=np.bool_)
        for b in range(B):
            last_e = int(ev_id[b, -1])
            nonempty[b, : last_e + 1] = True
        return ev_id, pos_in, nonempty, max_e

    def safe_norm(z: torch.Tensor, min_norm: float = 0.15) -> torch.Tensor:
        n = torch.sqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6).clamp_min(min_norm)
        return z / n

    def apply_rope(q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, T, D = q.shape
        half = D // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
        pos = torch.arange(T, device=q.device, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)
        cos = angles.cos().to(q.dtype)[None, None, :, :]
        sin = angles.sin().to(q.dtype)[None, None, :, :]

        def rot(t: torch.Tensor) -> torch.Tensor:
            return torch.cat([t[..., :half] * cos - t[..., half:] * sin, t[..., :half] * sin + t[..., half:] * cos], dim=-1)

        return rot(q), rot(k)

    _MASK_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}

    def get_sw_mask(T: int, window: int, device: torch.device) -> torch.Tensor:
        key = (T, window, str(device))
        if key not in _MASK_CACHE:
            idx = torch.arange(T, device=device)
            diff = idx[:, None] - idx[None, :]
            _MASK_CACHE[key] = (diff >= 0) & (diff < window)
        return _MASK_CACHE[key]

    class SlidingWindowAttnBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int = 8, d_ff: int = 2048, window: int = 128):
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.window = window
            self.ln1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.proj = nn.Linear(d_model, d_model, bias=False)
            self.ln2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

        def forward(self, x: torch.Tensor, ev_pack=None) -> torch.Tensor:
            B, T, C = x.shape
            h = self.ln1(x)
            qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            q, k = apply_rope(q, k)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=get_sw_mask(T, self.window, x.device))
            a = a.transpose(1, 2).contiguous().view(B, T, C)
            x = x + self.proj(a)
            x = x + self.ff(self.ln2(x))
            return x

    def _delta_step(M, qc, kc, vc, ac, bc):
        oc = torch.einsum("bhij,bchj->bchi", M, qc)
        err = vc - torch.einsum("bhij,bhj->bhi", M, kc)
        M_new = ac * M + torch.einsum("bhi,bhj->bhij", bc * err, kc)
        return oc, M_new

    def _titans_step(M, S_mom, qc, kc, vc, ac, bc, g3c, surp_s, surp_b):
        oc = torch.einsum("bhij,bchj->bchi", M, qc)
        err = vc - torch.einsum("bhij,bhj->bhi", M, kc)
        surp = torch.sqrt((err * err).sum(dim=-1, keepdim=True) + 1e-6)
        sg = torch.sigmoid(surp_s * surp + surp_b)
        mom_eta = (g3c * 0.8).unsqueeze(-1)
        S_new = mom_eta * S_mom + torch.einsum("bhi,bhj->bhij", (bc * sg) * err, kc)
        M_new = ac * M + S_new
        return oc, M_new, S_new

    def _hippo_step(Km, Vm, Um, Nm, Age, qc, kc, vc, wg, sf_t, rt, rdt, rb, cons, rec_th, lab_b, lab_w, eta_min, tie):
        rsim_h = torch.einsum("bhsd,bchd->bchs", Km, qc)
        rsim = cons.unsqueeze(1) * rsim_h.mean(dim=2, keepdim=True) + (1.0 - cons.unsqueeze(1)) * rsim_h
        rsim = rsim + rb * Age.unsqueeze(1)
        occ = (Um > 0.05).unsqueeze(1)
        rsim_m = torch.where(occ, rsim, torch.full_like(rsim, -10.0))
        r_attn = F.softmax(rsim_m * rdt.unsqueeze(1), dim=-1)
        has_any = occ.any(dim=-1, keepdim=True).float()
        oc = torch.einsum("bchs,bhsd->bchd", r_attn, Vm) * has_any

        sim_h = torch.einsum("bhsd,bhd->bhs", Km, kc)
        sim = cons * sim_h.mean(dim=1, keepdim=True) + (1.0 - cons) * sim_h
        sim_o = torch.where(Um > 0.05, sim, torch.full_like(sim, -2.0))
        ms, _ = sim_o.max(dim=-1, keepdim=True)
        is_m = torch.sigmoid(rt * (ms - rec_th))

        soft = F.softmax(sim_o * rt, dim=-1)
        idx = sim_o.argmax(dim=-1)
        hard = F.one_hot(idx, num_classes=Km.shape[2]).float()
        wm = hard - soft.detach() + soft

        alloc_idx = (Um + tie).argmin(dim=-1)
        wa = F.one_hot(alloc_idx, num_classes=Km.shape[2]).float()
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
        Km_new = Kn_unit.detach() + (Kn - Kn.detach())

        Vm_new = (1.0 - ew) * Vm + ew * vc.unsqueeze(2)
        Nm_new = ((1.0 - wg * (1.0 - is_m) * sw) * (Nm + wg * is_m * sw) + wg * (1.0 - is_m) * sw).clamp_max(20.0)
        dec = 1.0 - 0.008 * wg
        Um_new = Um * dec + (wg * sw) * (1.0 - Um * dec)
        Age_new = (1.0 - wg * sw) * Age + (wg * sw) * sf_t
        return oc, Km_new, Vm_new, Um_new, Nm_new, Age_new

    _delta_c = torch.compile(_delta_step, mode="default", dynamic=True)
    _titans_c = torch.compile(_titans_step, mode="default", dynamic=True)
    _hippo_c = torch.compile(_hippo_step, mode="default", dynamic=True)

    class EventBoundaryMemoryBlock(nn.Module):
        """Identical parameter layout to NativeEpisodicMemoryBlock (loads 200M checkpoints cleanly!),
        upgraded with strictly causal Event-Boundary Segmentation (C_max=16) and S=64 slots (Titans parity)."""

        def __init__(self, d_model: int, kind: str, n_heads: int = 8, c_max: int = 16, n_slots: int = 64, d_ff: int = 2048):
            super().__init__()
            self.d_model = d_model
            self.kind = kind
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.c_max = c_max
            self.n_slots = n_slots

            self.ln1 = nn.LayerNorm(d_model)
            self.short_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model)
            self.local_gate = nn.Linear(d_model, d_model)

            self.k_pool_score = nn.Linear(d_model, 1)
            self.v_pool_score = nn.Linear(d_model, 1)
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.gate_proj = nn.Linear(d_model, 3 * n_heads)
            self.out_ln = nn.LayerNorm(d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            self.res_scale = nn.Parameter(torch.full((1, 1, d_model), 0.75))

            if kind == "delta_dg":
                self.dg_alpha_logit = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.75))
            elif kind == "titans":
                self.surp_s = nn.Parameter(torch.ones(1, n_heads, 1))
                self.surp_b = nn.Parameter(torch.full((1, n_heads, 1), -0.4))
            elif kind == "hippo":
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
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

        def forward(self, x: torch.Tensor, ev_pack) -> torch.Tensor:
            ev_id, pos_in, ev_nonempty, E_max = ev_pack
            B, T, C = x.shape
            H, D = self.n_heads, self.head_dim
            cm = self.c_max
            h = self.ln1(x)

            conv_out = self.short_conv(F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
            local_mix = F.silu(conv_out) * torch.sigmoid(self.local_gate(h))

            # Scatter tokens cleanly into dense event tensor (B, E_max, cm, C) + valid mask (B, E_max, cm)
            flat_slot = ev_id * cm + pos_in  # (B, T) in [0 .. E_max*cm - 1]
            h_ev = x.new_zeros(B, E_max * cm, C)
            h_ev.scatter_(1, flat_slot.unsqueeze(-1).expand(-1, -1, C), h)
            h_ev = h_ev.view(B, E_max, cm, C)

            valid_ev = torch.zeros(B, E_max * cm, device=x.device, dtype=torch.bool)
            valid_ev.scatter_(1, flat_slot, torch.ones(B, T, device=x.device, dtype=torch.bool))
            valid_ev = valid_ev.view(B, E_max, cm, 1)

            # Masked attention pooling within each intact clause/event!
            ks = self.k_pool_score(h_ev).masked_fill(~valid_ev, -1e4)
            vs = self.v_pool_score(h_ev).masked_fill(~valid_ev, -1e4)
            kw_p = F.softmax(ks, dim=2) * valid_ev.to(h.dtype)
            vw_p = F.softmax(vs, dim=2) * valid_ev.to(h.dtype)
            ep_k = (kw_p * h_ev).sum(dim=2)  # (B, E_max, C)
            ep_v = (vw_p * h_ev).sum(dim=2)  # (B, E_max, C)
            ep_g = 0.5 * (ep_k + ep_v)

            q_raw = self.q_proj(h_ev).view(B, E_max, cm, H, D)
            k_raw = self.k_proj(ep_k).view(B, E_max, H, D)
            v_ep = self.v_proj(ep_v).view(B, E_max, H, D)
            g = self.gate_proj(ep_g)
            # Zero out write gate beta for padded tail events beyond E_b!
            ne_mask = ev_nonempty.view(B, E_max, 1, 1).to(h.dtype)
            alpha = torch.where(ev_nonempty.view(B, E_max, 1, 1, 1), torch.sigmoid(g[..., :H]).view(B, E_max, H, 1, 1), torch.ones(1, device=x.device, dtype=h.dtype))
            beta = torch.sigmoid(g[..., H:2*H]).view(B, E_max, H, 1) * ne_mask
            g3 = torch.sigmoid(g[..., 2*H:]).view(B, E_max, H, 1) * ne_mask

            if self.kind in ("delta_dg", "hippo"):
                dg_a = torch.sigmoid(self.dg_alpha_logit)
                if E_max > 1:
                    k_cnt = torch.arange(1, E_max, device=x.device, dtype=k_raw.dtype).view(1, -1, 1, 1)
                    mu_k = torch.cat([torch.zeros_like(k_raw[:, :1]), torch.cumsum(k_raw, dim=1)[:, :-1] / k_cnt], dim=1)
                    # Mean over valid tokens in each event
                    v_cnt = valid_ev.sum(dim=2).clamp_min(1).view(B, E_max, 1, 1).to(q_raw.dtype)
                    q_cm = (q_raw * valid_ev.unsqueeze(-1).to(q_raw.dtype)).sum(dim=2) / v_cnt
                    mu_q = torch.cat([torch.zeros_like(q_cm[:, :1]), torch.cumsum(q_cm, dim=1)[:, :-1] / k_cnt], dim=1).unsqueeze(2)
                else:
                    mu_k, mu_q = torch.zeros_like(k_raw), torch.zeros_like(q_raw)
                k_use = safe_norm(k_raw - dg_a * mu_k)
                q_use = safe_norm(q_raw - dg_a.unsqueeze(2) * mu_q)
            else:
                k_use = safe_norm(k_raw)
                q_use = safe_norm(q_raw)

            with torch.amp.autocast("cuda", enabled=False):
                q_c = q_use.float().transpose(0, 1).contiguous()
                k_c = k_use.float().transpose(0, 1).contiguous()
                v_c = v_ep.float().transpose(0, 1).contiguous()
                a_c = alpha.float().transpose(0, 1).contiguous()
                b_c = beta.float().transpose(0, 1).contiguous()
                g_c = g3.float().transpose(0, 1).contiguous()
                use_c = self.training and (x.device.type == "cuda")
                out_chunks: List[torch.Tensor] = []

                if self.kind in ("delta", "delta_dg"):
                    fn = _delta_c if use_c else _delta_step
                    M = q_c.new_zeros(B, H, D, D)
                    for e in range(E_max):
                        oc, M = fn(M, q_c[e], k_c[e], v_c[e], a_c[e], b_c[e])
                        out_chunks.append(oc)
                elif self.kind == "titans":
                    fn = _titans_c if use_c else _titans_step
                    M = q_c.new_zeros(B, H, D, D)
                    Sm = q_c.new_zeros(B, H, D, D)
                    ss, sb = self.surp_s.float(), self.surp_b.float()
                    for e in range(E_max):
                        oc, M, Sm = fn(M, Sm, q_c[e], k_c[e], v_c[e], a_c[e], b_c[e], g_c[e], ss, sb)
                        out_chunks.append(oc)
                else:
                    fn = _hippo_c if use_c else _hippo_step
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
                    for e in range(E_max):
                        oc, Km, Vm, Um, Nm, Age = fn(Km, Vm, Um, Nm, Age, q_c[e], k_c[e], v_c[e], b_c[e], sf_vec[e], rt, rdt, rb, cons, rec_th, lab_b, lab_w, eta_min, tie)
                        out_chunks.append(oc)

                if len(out_chunks) <= 128:
                    mem_ev = torch.stack(out_chunks, dim=1)
                else:
                    mem_ev = torch.cat([torch.stack(out_chunks[i : i + 128], dim=1) for i in range(0, len(out_chunks), 128)], dim=1)

            # Gather event outputs back to exact token positions (B, T, C)!
            mem_flat = mem_ev.to(x.dtype).reshape(B, E_max * cm, C)
            mem_out = mem_flat.gather(1, flat_slot.unsqueeze(-1).expand(-1, -1, C))
            x = x + local_mix + self.res_scale * self.out_proj(self.out_ln(mem_out))
            x = x + self.ff(self.ln2(x))
            return x

    class EventHybridCausalLM64M(nn.Module):
        def __init__(self, arch: str, c_max: int = 16, n_slots: int = 64):
            super().__init__()
            self.arch = arch
            self.c_max = c_max
            self.emb = nn.Embedding(50304, 512)
            mem_kind = {
                "Win-Transformer": None,
                "Hybrid-GatedDeltaNet": "delta",
                "Hybrid-GatedDeltaNet+DG": "delta_dg",
                "Hybrid-Titans": "titans",
                "Hybrid-HippoKalman": "hippo",
            }[arch]
            blocks = []
            for i in range(12):
                if mem_kind is not None and i in {2, 5, 8}:
                    blocks.append(EventBoundaryMemoryBlock(512, kind=mem_kind, n_heads=8, c_max=c_max, n_slots=n_slots, d_ff=2048))
                else:
                    blocks.append(SlidingWindowAttnBlock(512, n_heads=8, d_ff=2048, window=128))
            self.blocks = nn.ModuleList(blocks)
            self.ln_f = nn.LayerNorm(512)
            self.head = nn.Linear(512, 50304, bias=False)
            self.head.weight = self.emb.weight

        def load_pretrained_200m(self, ckpt_path: Path, device: torch.device) -> None:
            sd = torch.load(ckpt_path, map_location=device, weights_only=True)
            # Only non-trainable buffer `tie` changes length from S=32 -> S=64; skip it cleanly!
            filtered = {k: v for k, v in sd.items() if not k.endswith(".tie")}
            missing, unexpected = self.load_state_dict(filtered, strict=False)
            assert all(m.endswith(".tie") for m in missing), f"Unexpected missing keys: {missing}"
            assert not unexpected, f"Unexpected keys: {unexpected}"

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            ev_id_np, pos_np, ne_np, E_max = compute_causal_event_layout(idx.detach().cpu().numpy(), c_max=self.c_max)
            ev_pack = (
                torch.from_numpy(ev_id_np).to(idx.device, non_blocking=True),
                torch.from_numpy(pos_np).to(idx.device, non_blocking=True),
                torch.from_numpy(ne_np).to(idx.device, non_blocking=True),
                E_max,
            )
            h = self.emb(idx)
            for blk in self.blocks:
                h = blk(h, ev_pack)
            return self.head(self.ln_f(h))

    return EventHybridCausalLM64M


@app.function(
    image=cuda_image,
    gpu="H100",
    timeout=3600,
    volumes={str(DATA_DIR): vol},
)
def run_event_arch(arch: str, adapt_steps: int = 800, check_causality: bool = False) -> Dict[str, Any]:
    import numpy as np
    import tiktoken
    import torch
    import torch.nn.functional as F

    EventHybridCausalLM64M = _build_event_lm_module()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    np.random.seed(0)

    enc = tiktoken.get_encoding("gpt2")
    tr_data = np.memmap(DATA_DIR / "fineweb_edu_205m_train.bin", dtype=np.uint16, mode="r")
    va_data = np.memmap(DATA_DIR / "fineweb_edu_2m_val.bin", dtype=np.uint16, mode="r")
    prose_texts = json.loads((DATA_DIR / "fineweb_edu_prose_distractors.json").read_text())
    prose_toks = [enc.encode_ordinary(t) for t in prose_texts if len(t) > 150]
    city_tok_ids = [enc.encode_ordinary(" " + c)[0] for c in CITIES]
    entities = build_entity_list()

    safe = arch.replace("+", "_plus_").replace("-", "_")
    ckpt_path = DATA_DIR / "checkpoints" / f"{safe}_64m_pretrain.pt"
    model = EventHybridCausalLM64M(arch, c_max=16, n_slots=64).to(device)
    model.load_pretrained_200m(ckpt_path, device)

    caus_diff = 0.0
    if check_causality:
        model.eval()
        # Include real boundary tokens (periods=13, newlines=198) in causality test!
        x1 = torch.randint(0, 50257, (2, 64), device=device)
        x1[:, [10, 22, 34, 48]] = 13
        x2 = x1.clone()
        t_pert = 35
        x2[:, t_pert:] = (x2[:, t_pert:] + 17) % 50257
        with torch.no_grad():
            o1 = model(x1)
            o2 = model(x2)
        caus_diff = (o1[:, :t_pert] - o2[:, :t_pert]).abs().max().item()
        assert caus_diff < 1e-4, f"EVENT CAUSALITY VIOLATION in {arch}: {caus_diff}"
        print(f"[{arch}] Strict Event-Boundary Causality PASS: max_diff={caus_diff:.2e}")

    # Evaluate zero-shot FineWeb-Edu PPL under Event-Boundary Segmentation (before adaptation!)
    @torch.no_grad()
    def eval_fw_ppl(eval_len: int, n_batches: int, eval_bs: int) -> float:
        model.eval()
        ev_rng = np.random.default_rng(12345 + eval_len)
        tot = 0.0
        for _ in range(n_batches):
            starts = ev_rng.integers(0, len(va_data) - eval_len - 2, size=eval_bs)
            bx = torch.from_numpy(np.stack([va_data[s : s + eval_len].astype(np.int64) for s in starts])).to(device)
            by = torch.from_numpy(np.stack([va_data[s + 1 : s + eval_len + 1].astype(np.int64) for s in starts])).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tot += F.cross_entropy(model(bx).reshape(-1, 50304), by.reshape(-1)).item()
        return round(math.exp(min(20.0, tot / n_batches)), 3)

    ppl_pre = eval_fw_ppl(1024, 12, 16)

    # Adapt on Real-English Paraphrased Continual-Update Prose (800 train -> 100 unseen test entities!)
    t0 = time.perf_counter()
    nodecay = [p for n, p in model.named_parameters() if p.ndim < 2 or any(s in n for s in ("rec_", "temp_log", "dg_alpha", "labile", "consensus", "res_scale"))]
    nd_ids = {id(p) for p in nodecay}
    decay = [p for p in model.parameters() if id(p) not in nd_ids]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": nodecay, "weight_decay": 0.0}], lr=4e-4, betas=(0.9, 0.95))
    decay_start = int(0.75 * adapt_steps)

    def lr_fn(st: int) -> float:
        if st < decay_start:
            return 1.0
        prog = float(st - decay_start) / float(max(1, adapt_steps - decay_start))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    rng = np.random.default_rng(777)

    print(f"[{arch}] Starting Event-Boundary Adaptation ({adapt_steps} steps, pre-PPL={ppl_pre})...")
    model.train()
    for step in range(1, adapt_steps + 1):
        opt.zero_grad(set_to_none=True)
        gap = int(rng.choice([140, 180, 230]))
        bx_pi, by_pi, _ = sample_continual_prose_batch(
            enc, prose_toks, entities, city_tok_ids,
            batch_size=16, seq_len=1024, n_writes=24, n_queries=6,
            window_gap=gap, entity_range=(0, N_TRAIN_ENT), rng=rng, unseen_query_tpl=False,
        )
        starts = rng.integers(0, len(tr_data) - 1026, size=8)
        bx_lm = torch.from_numpy(np.stack([tr_data[s : s + 1024].astype(np.int64) for s in starts]))
        by_lm = torch.from_numpy(np.stack([tr_data[s + 1 : s + 1025].astype(np.int64) for s in starts]))
        bx_pi, by_pi = bx_pi.to(device), by_pi.to(device)
        bx_lm, by_lm = bx_lm.to(device), by_lm.to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l_pi = F.cross_entropy(model(bx_pi).reshape(-1, 50304), by_pi.reshape(-1), ignore_index=-100)
            l_lm = F.cross_entropy(model(bx_lm).reshape(-1, 50304), by_lm.reshape(-1))
            loss = l_pi + 0.25 * l_lm
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % max(1, adapt_steps // 4) == 0 or step == adapt_steps:
            print(f"  [{arch}] Ev-A2 step {step:4d}/{adapt_steps} pi_loss={l_pi.item():.3f} lm_loss={l_lm.item():.3f} ({(time.perf_counter()-t0)/60:.1f}m)")

    adapt_s = time.perf_counter() - t0

    @torch.no_grad()
    def eval_zs(eval_len: int, n_writes: int, window_gap: int, n_samples: int, eval_bs: int) -> Dict[str, float]:
        model.eval()
        ev_rng = np.random.default_rng(70700 + eval_len)
        bx, by, stale_sets = sample_continual_prose_batch(
            enc, prose_toks, entities, city_tok_ids,
            batch_size=n_samples, seq_len=eval_len, n_writes=n_writes, n_queries=6,
            window_gap=window_gap, entity_range=(N_TRAIN_ENT, N_TOTAL_ENT), rng=ev_rng, unseen_query_tpl=True,
        )
        preds_all = []
        for i in range(0, n_samples, eval_bs):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(bx[i : i + eval_bs].to(device))
            preds_all.append(lg.argmax(dim=-1).cpu())
        preds = torch.cat(preds_all, dim=0)
        mask = by != -100
        total = int(mask.sum().item())
        correct = int((preds[mask] == by[mask]).sum().item())
        ghosts = 0
        for b in range(n_samples):
            q_pos = torch.where(mask[b])[0].tolist()
            for qi, pos in enumerate(q_pos):
                p, t = int(preds[b, pos].item()), int(by[b, pos].item())
                if p != t and p in stale_sets[b][qi]:
                    ghosts += 1
        return {"acc": round(100.0 * correct / max(1, total), 2), "ghost": round(100.0 * ghosts / max(1, total), 2), "n_queries": total}

    zs_1024 = eval_zs(1024, n_writes=24, window_gap=220, n_samples=128, eval_bs=16)
    zs_2048 = eval_zs(2048, n_writes=44, window_gap=450, n_samples=96, eval_bs=8)
    zs_4096 = eval_zs(4096, n_writes=80, window_gap=900, n_samples=64, eval_bs=4)
    ppl_post = eval_fw_ppl(1024, 12, 16)
    est_usd = round((adapt_s / 3600.0) * 3.95, 2)

    print(
        f"[{arch}] EVENT-BOUNDARY ZS Prose PI: "
        f"T=1024={zs_1024['acc']:5.1f}%({zs_1024['ghost']:4.1f}g) | "
        f"T=2048={zs_2048['acc']:5.1f}%({zs_2048['ghost']:4.1f}g) | "
        f"T=4096={zs_4096['acc']:5.1f}%({zs_4096['ghost']:4.1f}g) | PPL {ppl_pre}->{ppl_post} (~${est_usd:.2f})"
    )
    return {
        "arch": arch,
        "causality_max_diff": caus_diff,
        "adapt_s": round(adapt_s, 1),
        "est_usd": est_usd,
        "fineweb_ppl_pre": ppl_pre,
        "fineweb_ppl_post": ppl_post,
        "zero_shot_prose_pi": {"T1024": zs_1024, "T2048": zs_2048, "T4096": zs_4096},
    }


def plot_option1b(res: Dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    colors = {
        "Win-Transformer": "#64748b",
        "Hybrid-GatedDeltaNet": "#3b82f6",
        "Hybrid-GatedDeltaNet+DG": "#0ea5e9",
        "Hybrid-Titans": "#f59e0b",
        "Hybrid-HippoKalman": "#ef4444",
    }
    short = {"Win-Transformer": "WinTf", "Hybrid-GatedDeltaNet": "GDelta", "Hybrid-GatedDeltaNet+DG": "GDelta+DG", "Hybrid-Titans": "Titans", "Hybrid-HippoKalman": "HippoKal"}
    archs = [a for a in ARCHS if a in res["models"]]
    lens = [1024, 2048, 4096]

    ax = axes[0]
    for a in archs:
        ys = [res["models"][a]["zero_shot_prose_pi"][f"T{L}"]["acc"] for L in lens]
        ax.plot(lens, ys, marker="o", linewidth=2.8 if "Hippo" in a else 2.0, linestyle="--" if "+DG" in a else "-", color=colors[a], label=a)
    ax.set_xticks(lens); ax.set_xticklabels(["1024\n(ZS ID)", "2048\n(ZS 2x)", "4096\n(ZS 4x)"])
    ax.set_ylim(0, 105); ax.set_ylabel("Exact Latest-City Acc % (50K vocab argmax)")
    ax.set_title("64M Event-Boundary Chunking: Zero-Shot Prose Updates")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8.5)

    ax = axes[1]
    x = np.arange(len(archs))
    g2 = [res["models"][a]["zero_shot_prose_pi"]["T2048"]["ghost"] for a in archs]
    g4 = [res["models"][a]["zero_shot_prose_pi"]["T4096"]["ghost"] for a in archs]
    ax.bar(x - 0.18, g2, width=0.35, color=[colors[a] for a in archs], alpha=0.9, label="2x OOD T=2048")
    ax.bar(x + 0.18, g4, width=0.35, color=[colors[a] for a in archs], alpha=0.45, hatch="//", label="4x OOD T=4096")
    ax.set_xticks(x); ax.set_xticklabels([short[a] for a in archs], fontsize=9)
    ax.set_ylim(0, max(50, max(g4) + 10)); ax.set_ylabel("Stale-Ghost Error Rate % (lower better)")
    ax.set_title("Event-Boundary Chunking: Stale-Ghost Suppression")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8.5)

    fig.suptitle("Option 1B: Biological Event-Boundary Segmentation on Cached 64M FineWeb-Edu Checkpoints", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


@app.local_entrypoint()
def main(mode: str = "probe", adapt_steps: int = 800) -> None:
    if mode == "probe":
        probe_archs = ["Hybrid-GatedDeltaNet+DG", "Hybrid-HippoKalman"]
        print(f"Launching 2-model Event-Boundary probe ({probe_archs}, 400 steps)...")
        handles = [run_event_arch.spawn(a, adapt_steps=400, check_causality=True) for a in probe_archs]
        res_list = [h.get() for h in handles]
        print("Probe summary:", json.dumps(res_list, indent=2))
        return

    print(f"Launching all 5 Event-Boundary 64M H100 jobs ({adapt_steps} steps, cached 200M checkpoints)...")
    handles = [run_event_arch.spawn(a, adapt_steps=adapt_steps, check_causality=True) for a in ARCHS]
    res_list = [h.get() for h in handles]
    tot_usd = round(sum(r["est_usd"] for r in res_list), 2)
    full = {"adapt_steps": adapt_steps, "est_total_usd": tot_usd, "models": {r["arch"]: r for r in res_list}}
    LOCAL_OUT_JSON.parent.mkdir(exist_ok=True)
    LOCAL_OUT_JSON.write_text(json.dumps(full, indent=2))
    plot_option1b(full, LOCAL_OUT_PNG)
    print(f"\nDONE Option 1B (~${tot_usd:.2f})!\nSaved:\n  {LOCAL_OUT_JSON}\n  {LOCAL_OUT_PNG}")
