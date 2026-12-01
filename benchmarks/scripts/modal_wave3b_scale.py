"""Track B1 Wave 3B Cloud Scaling (Modal H100):
Native ~64M-Parameter BPE Hybrid Causal Language Model on FineWeb-Edu (200M Tokens)
+ Real-English Paraphrased Continual-Update Long-Horizon Zero-Shot Benchmark (T=1024 / 2048 / 4096).

Compares 5 strictly parameter-matched (~64M) & state-matched architectures:
  1. Win-Transformer          : 12x RoPE Sliding-Window Causal Attention (W=128)
  2. Hybrid-GatedDeltaNet     : 9x WinAttn(128) + 3x Native Gated-DeltaNet (C=8, Conv1d k=4, 32.8K state/layer)
  3. Hybrid-GatedDeltaNet+DG  : + our Causal Dentate Gyrus (DG) Pattern Separation ablation
  4. Hybrid-Titans            : 9x WinAttn(128) + 3x Native Titans-Surprise (C=8, Conv1d k=4, 65.5K state/layer)
  5. Hybrid-HippoKalman (Ours): 9x WinAttn(128) + 3x Native DG-CA3 Kalman Labile Reconsolidation + ST Unit-Sphere
                                (C=8, Conv1d k=4, S=32 slots -> 33.5K state/layer = 1.02x DeltaNet, 0.51x Titans!)

Run from Mac Studio:
  Step 1 (Smoke gate + causality + H100 throughput check, ~$0.20):
    modal run benchmarks/scripts/modal_wave3b_scale.py --mode smoke

  Step 2 (Full 64M FineWeb-Edu 200M-token pretraining + Real-English Continual-Update eval, fanned out on 5 H100s):
    modal run benchmarks/scripts/modal_wave3b_scale.py --mode full
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

app = modal.App("biomemory-wave3b-64m")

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
LOCAL_OUT_JSON = LOCAL_BIO_DIR / "results" / "wave3b_cloud_64m.json"
LOCAL_OUT_PNG = LOCAL_BIO_DIR / "results" / "wave3b_cloud_64m.png"

ARCHS = [
    "Win-Transformer",
    "Hybrid-GatedDeltaNet",
    "Hybrid-GatedDeltaNet+DG",
    "Hybrid-Titans",
    "Hybrid-HippoKalman",
]


# ==============================================================================
# 1. CPU Data Prep: Cache 205M FineWeb-Edu GPT-2 BPE Tokens + Real Prose Pool
# ==============================================================================

@app.function(
    image=cuda_image,
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={str(DATA_DIR): vol},
)
def prepare_fineweb_edu(train_tokens_target: int = 205_000_000, val_tokens_target: int = 2_000_000) -> Dict[str, Any]:
    import numpy as np
    import tiktoken
    from datasets import load_dataset

    tr_path = DATA_DIR / "fineweb_edu_205m_train.bin"
    va_path = DATA_DIR / "fineweb_edu_2m_val.bin"
    pr_path = DATA_DIR / "fineweb_edu_prose_distractors.json"

    if tr_path.exists() and va_path.exists() and pr_path.exists():
        print("FineWeb-Edu cached dataset already present on Modal Volume.")
        return {
            "train_tokens": tr_path.stat().st_size // 2,
            "val_tokens": va_path.stat().st_size // 2,
            "cached": True,
        }

    t0 = time.perf_counter()
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token  # 50256

    print(f"Streaming HuggingFaceFW/fineweb-edu (sample-10BT) -> {train_tokens_target/1e6:.0f}M train + {val_tokens_target/1e6:.0f}M val tokens...")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    val_buf: List[int] = []
    prose_pool: List[str] = []
    train_arr = np.empty(train_tokens_target, dtype=np.uint16)
    tr_pos = 0

    for doc in ds:
        txt = doc.get("text", "").strip()
        if len(txt) < 200:
            continue
        toks = enc.encode_ordinary(txt)
        toks.append(eot)

        if len(val_buf) < val_tokens_target:
            val_buf.extend(toks)
            if len(prose_pool) < 3000 and 240 <= len(txt) <= 1200:
                prose_pool.append(txt.replace("\n", " ").strip()[:600])
            continue

        need = train_tokens_target - tr_pos
        if need <= 0:
            break
        take = min(need, len(toks))
        train_arr[tr_pos : tr_pos + take] = toks[:take]
        tr_pos += take
        if tr_pos % 25_000_000 < take:
            print(f"  Tokenized {tr_pos/1e6:.1f}M / {train_tokens_target/1e6:.0f}M train tokens ({time.perf_counter()-t0:.1f}s)")

    val_arr = np.array(val_buf[:val_tokens_target], dtype=np.uint16)
    val_arr.tofile(va_path)
    train_arr[:tr_pos].tofile(tr_path)
    pr_path.write_text(json.dumps(prose_pool))
    vol.commit()
    dt = time.perf_counter() - t0
    print(f"Saved FineWeb-Edu cache: train={tr_pos} toks, val={len(val_arr)} toks, prose={len(prose_pool)} docs in {dt:.1f}s")
    return {"train_tokens": int(tr_pos), "val_tokens": int(len(val_arr)), "prose_docs": len(prose_pool), "elapsed_s": round(dt, 1)}


# ==============================================================================
# 2. Shared ~64M BPE Hybrid Causal LM Architecture (Strictly Causal)
# ==============================================================================

def _build_models_module():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def safe_norm(z: torch.Tensor, min_norm: float = 0.15) -> torch.Tensor:
        n = torch.sqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6).clamp_min(min_norm)
        return z / n

    def st_argmax(logits: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
        soft = F.softmax(logits * temp, dim=-1)
        idx = logits.argmax(dim=-1)
        hard = F.one_hot(idx, num_classes=logits.shape[-1]).to(logits.dtype)
        return hard - soft.detach() + soft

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

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, C = x.shape
            h = self.ln1(x)
            qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            q, k = apply_rope(q, k)
            mask = get_sw_mask(T, self.window, x.device)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            a = a.transpose(1, 2).contiguous().view(B, T, C)
            x = x + self.proj(a)
            x = x + self.ff(self.ln2(x))
            return x

    # Eager single-chunk step functions (used during eval/OOD length shifts so Triton never hits dynamic-stride bugs)
    # + @torch.compile(dynamic=True) wrappers used during training on contiguous slices!
    def _delta_step_eager(M, qc, kc, vc, ac, bc):
        oc = torch.einsum("bhij,bchj->bchi", M, qc)
        err = vc - torch.einsum("bhij,bhj->bhi", M, kc)
        M_new = ac * M + torch.einsum("bhi,bhj->bhij", bc * err, kc)
        return oc, M_new

    def _titans_step_eager(M, S_mom, qc, kc, vc, ac, bc, g3c, surp_s, surp_b):
        oc = torch.einsum("bhij,bchj->bchi", M, qc)
        err = vc - torch.einsum("bhij,bhj->bhi", M, kc)
        surp = torch.sqrt((err * err).sum(dim=-1, keepdim=True) + 1e-6)
        sg = torch.sigmoid(surp_s * surp + surp_b)
        mom_eta = (g3c * 0.8).unsqueeze(-1)
        S_new = mom_eta * S_mom + torch.einsum("bhi,bhj->bhij", (bc * sg) * err, kc)
        M_new = ac * M + S_new
        return oc, M_new, S_new

    def _hippo_step_eager(
        Km, Vm, Um, Nm, Age,
        qc, kc, vc, wg, sf_tensor,
        rt, rdt, rb, cons, rec_th, lab_b, lab_w, eta_min, tie,
    ):
        # 1. CAUSAL READ
        rsim_h = torch.einsum("bhsd,bchd->bchs", Km, qc)
        rsim = cons.unsqueeze(1) * rsim_h.mean(dim=2, keepdim=True) + (1.0 - cons.unsqueeze(1)) * rsim_h
        rsim = rsim + rb * Age.unsqueeze(1)
        occ = (Um > 0.05).unsqueeze(1)
        rsim_m = torch.where(occ, rsim, torch.full_like(rsim, -10.0))
        r_attn = F.softmax(rsim_m * rdt.unsqueeze(1), dim=-1)
        has_any = occ.any(dim=-1, keepdim=True).float()
        oc = torch.einsum("bchs,bhsd->bchd", r_attn, Vm) * has_any

        # 2. CA3 ATTRACTOR-TARGETED KALMAN LABILE RECONSOLIDATION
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
        Age_new = (1.0 - wg * sw) * Age + (wg * sw) * sf_tensor
        return oc, Km_new, Vm_new, Um_new, Nm_new, Age_new

    _delta_chunk_step = torch.compile(_delta_step_eager, mode="default", dynamic=True)
    _titans_chunk_step = torch.compile(_titans_step_eager, mode="default", dynamic=True)
    _hippo_chunk_step = torch.compile(_hippo_step_eager, mode="default", dynamic=True)

    class NativeEpisodicMemoryBlock(nn.Module):
        """Strictly causal chunked episodic memory block (C=8) with shared causal Conv1d(k=4) local mixer."""

        def __init__(
            self,
            d_model: int,
            kind: str,  # "delta", "delta_dg", "titans", "hippo"
            n_heads: int = 8,
            chunk_size: int = 8,
            n_slots: int = 32,
            d_ff: int = 2048,
        ):
            super().__init__()
            assert kind in ("delta", "delta_dg", "titans", "hippo")
            self.d_model = d_model
            self.kind = kind
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.chunk_size = chunk_size
            self.n_slots = n_slots

            self.ln1 = nn.LayerNorm(d_model)
            # Standard strictly causal depthwise short convolution (k=4, shared identically across ALL memory rules!)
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

            with torch.no_grad():
                self.gate_proj.bias[:n_heads].fill_(2.5)
                self.gate_proj.bias[n_heads:2*n_heads].fill_(0.0)
                self.gate_proj.bias[2*n_heads:].fill_(0.0)

        def _scan_recurrence(
            self,
            q_in: torch.Tensor,
            k_in: torch.Tensor,
            v_in: torch.Tensor,
            alpha: torch.Tensor,
            beta: torch.Tensor,
            g3: torch.Tensor,
        ) -> torch.Tensor:
            # Always accumulate recurrent state in fp32 for exact numerical stability on H100!
            q_in = q_in.float()
            k_in = k_in.float()
            v_in = v_in.float()
            alpha = alpha.float()
            beta = beta.float()
            g3 = g3.float()

            # Transpose chunk dim to axis 0 & make contiguous so every slice `x[c]` is 100% contiguous (zero stride mismatch!)
            q_c = q_in.transpose(0, 1).contiguous()
            k_c = k_in.transpose(0, 1).contiguous()
            v_c = v_in.transpose(0, 1).contiguous()
            a_c = alpha.transpose(0, 1).contiguous()
            b_c = beta.transpose(0, 1).contiguous()
            g_c = g3.transpose(0, 1).contiguous()

            B, n_chunks, cs, H, D = q_in.shape
            out_chunks: List[torch.Tensor] = []
            use_compiled = self.training and (q_in.device.type == "cuda")

            if self.kind in ("delta", "delta_dg"):
                step_fn = _delta_chunk_step if use_compiled else _delta_step_eager
                M = q_in.new_zeros(B, H, D, D)
                for c in range(n_chunks):
                    oc, M = step_fn(M, q_c[c], k_c[c], v_c[c], a_c[c], b_c[c])
                    out_chunks.append(oc)

            elif self.kind == "titans":
                step_fn = _titans_chunk_step if use_compiled else _titans_step_eager
                M = q_in.new_zeros(B, H, D, D)
                S_mom = q_in.new_zeros(B, H, D, D)
                surp_s = self.surp_s.float()
                surp_b = self.surp_b.float()
                for c in range(n_chunks):
                    oc, M, S_mom = step_fn(M, S_mom, q_c[c], k_c[c], v_c[c], a_c[c], b_c[c], g_c[c], surp_s, surp_b)
                    out_chunks.append(oc)

            else:
                step_fn = _hippo_chunk_step if use_compiled else _hippo_step_eager
                S = self.n_slots
                Km = q_in.new_zeros(B, H, S, D)
                Vm = q_in.new_zeros(B, H, S, D)
                Um = q_in.new_zeros(B, H, S)
                Nm = q_in.new_zeros(B, H, S)
                Age = q_in.new_zeros(B, H, S)

                rt = self.rec_temp_log.float().exp().clamp(4.0, 28.0)
                rdt = self.read_temp_log.float().exp().clamp(4.0, 28.0)
                rb = F.softplus(self.recency_bias.float()).unsqueeze(1)
                cons = torch.sigmoid(self.consensus_logit.float())
                rec_th = self.rec_thresh.float()
                lab_b = self.labile_bias.float()
                lab_w = self.labile_err_w.float()
                eta_min = torch.sigmoid(self.min_kalman_lr.float()) * 0.25
                tie = self.tie.float()
                sf_vec = torch.linspace(1.0 / float(n_chunks), 1.0, n_chunks, device=q_in.device, dtype=torch.float32)

                for c in range(n_chunks):
                    oc, Km, Vm, Um, Nm, Age = step_fn(
                        Km, Vm, Um, Nm, Age,
                        q_c[c], k_c[c], v_c[c], b_c[c], sf_vec[c],
                        rt, rdt, rb, cons, rec_th, lab_b, lab_w, eta_min, tie,
                    )
                    out_chunks.append(oc)

            # Chunked stack avoids PyTorch 2.7 CUDA CatArrayBatchedCopy Xid 31 bug when len(out_chunks) >= 512!
            if len(out_chunks) <= 128:
                return torch.stack(out_chunks, dim=1)
            return torch.cat(
                [torch.stack(out_chunks[i : i + 128], dim=1) for i in range(0, len(out_chunks), 128)],
                dim=1,
            )  # (B, n_chunks, cs, H, D)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, C = x.shape
            H, D = self.n_heads, self.head_dim
            cs = self.chunk_size
            h = self.ln1(x)

            # Strictly causal short Conv1d(k=4) local token mixer (shared identically across all memory rules!)
            conv_out = self.short_conv(F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
            local_mix = F.silu(conv_out) * torch.sigmoid(self.local_gate(h))

            pad = (cs - (T % cs)) % cs
            h_pad = F.pad(h, (0, 0, 0, pad)) if pad > 0 else h
            T_pad = h_pad.shape[1]
            n_chunks = T_pad // cs

            h_chunks = h_pad.view(B, n_chunks, cs, C)
            kw_p = F.softmax(self.k_pool_score(h_chunks), dim=2)
            vw_p = F.softmax(self.v_pool_score(h_chunks), dim=2)
            ep_k = (kw_p * h_chunks).sum(dim=2)
            ep_v = (vw_p * h_chunks).sum(dim=2)
            ep_g = 0.5 * (ep_k + ep_v)

            q_raw = self.q_proj(h_pad).view(B, n_chunks, cs, H, D)
            k_raw = self.k_proj(ep_k).view(B, n_chunks, H, D)
            v_ep = self.v_proj(ep_v).view(B, n_chunks, H, D)
            g = self.gate_proj(ep_g)
            alpha = torch.sigmoid(g[..., :H]).view(B, n_chunks, H, 1, 1)
            beta = torch.sigmoid(g[..., H:2*H]).view(B, n_chunks, H, 1)
            g3 = torch.sigmoid(g[..., 2*H:]).view(B, n_chunks, H, 1)

            if self.kind in ("delta_dg", "hippo"):
                dg_a = torch.sigmoid(self.dg_alpha_logit)
                if n_chunks > 1:
                    k_cnt = torch.arange(1, n_chunks, device=x.device, dtype=k_raw.dtype).view(1, -1, 1, 1)
                    mu_k = torch.cat([torch.zeros_like(k_raw[:, :1]), torch.cumsum(k_raw, dim=1)[:, :-1] / k_cnt], dim=1)
                    q_cm = q_raw.mean(dim=2)
                    mu_q = torch.cat([torch.zeros_like(q_cm[:, :1]), torch.cumsum(q_cm, dim=1)[:, :-1] / k_cnt], dim=1).unsqueeze(2)
                else:
                    mu_k, mu_q = torch.zeros_like(k_raw), torch.zeros_like(q_raw)
                k_use = safe_norm(k_raw - dg_a * mu_k)
                q_use = safe_norm(q_raw - dg_a.unsqueeze(2) * mu_q)
            else:
                k_use = safe_norm(k_raw)
                q_use = safe_norm(q_raw)

            with torch.amp.autocast("cuda", enabled=False):
                mem_chunks = self._scan_recurrence(q_use, k_use, v_ep, alpha, beta, g3)

            mem_out = mem_chunks.to(x.dtype).reshape(B, T_pad, C)[:, :T, :]
            x = x + local_mix + self.res_scale * self.out_proj(self.out_ln(mem_out))
            x = x + self.ff(self.ln2(x))
            return x

    class HybridCausalLM64M(nn.Module):
        def __init__(
            self,
            arch: str,
            vocab_size: int = 50304,
            d_model: int = 512,
            n_layers: int = 12,
            n_heads: int = 8,
            d_ff: int = 2048,
            window: int = 128,
            chunk_size: int = 8,
            n_slots: int = 32,
        ):
            super().__init__()
            self.arch = arch
            self.vocab_size = vocab_size
            self.d_model = d_model
            self.emb = nn.Embedding(vocab_size, d_model)
            mem_kind = {
                "Win-Transformer": None,
                "Hybrid-GatedDeltaNet": "delta",
                "Hybrid-GatedDeltaNet+DG": "delta_dg",
                "Hybrid-Titans": "titans",
                "Hybrid-HippoKalman": "hippo",
            }[arch]

            mem_layers = {2, 5, 8}
            blocks = []
            for i in range(n_layers):
                if mem_kind is not None and i in mem_layers:
                    blocks.append(NativeEpisodicMemoryBlock(d_model, kind=mem_kind, n_heads=n_heads, chunk_size=chunk_size, n_slots=n_slots, d_ff=d_ff))
                else:
                    blocks.append(SlidingWindowAttnBlock(d_model, n_heads=n_heads, d_ff=d_ff, window=window))
            self.blocks = nn.ModuleList(blocks)
            self.ln_f = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size, bias=False)
            self.head.weight = self.emb.weight  # weight tying

            self.apply(self._init_weights)
            # Re-copy q_proj -> k_proj & gate biases after _init_weights
            for blk in self.blocks:
                if isinstance(blk, NativeEpisodicMemoryBlock):
                    with torch.no_grad():
                        blk.k_proj.weight.copy_(blk.q_proj.weight)
                        blk.k_proj.bias.copy_(blk.q_proj.bias)
                        blk.gate_proj.bias[:n_heads].fill_(2.5)
                        blk.gate_proj.bias[n_heads:2*n_heads].fill_(0.0)
                        blk.gate_proj.bias[2*n_heads:].fill_(0.0)

        def _init_weights(self, m: nn.Module) -> None:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            h = self.emb(idx)
            for blk in self.blocks:
                h = blk(h)
            return self.head(self.ln_f(h))

    return HybridCausalLM64M


# ==============================================================================
# 3. Real-English Paraphrased Continual-Update Long-Horizon Generator (A2)
# ==============================================================================

FIRST_NAMES = [
    # 40 train first names
    "Elena", "Marcus", "Priya", "Daniel", "Hannah", "Carlos", "Maya", "Samuel",
    "Nadia", "Victor", "Claire", "Omar", "Tessa", "Julian", "Keiko", "Owen",
    "Lydia", "Rafael", "Sonia", "Gideon", "Iris", "Matteo", "Amina", "Arthur",
    "Celine", "Hector", "Naomi", "Felix", "Rachel", "David", "Grace", "Lucas",
    "Sophia", "Henry", "Chloe", "Nathan", "Audrey", "Isaac", "Miriam", "Simon",
    # 10 COMPLETELY UNSEEN zero-shot test first names
    "Bianca", "Cedric", "Daphne", "Elias", "Freya", "Graham", "Helena", "Ivan",
    "Jocelyn", "Kieran",
]
LAST_NAMES = [
    # 20 train last names (40 x 20 = 800 train entities > d_model=512: full-rank!)
    "Rostova", "Vance", "Patel", "Keller", "Sato", "Mercer", "Alvarez", "Houghton",
    "Chavez", "Lindholm", "Bauer", "Okafor", "Moreau", "Kowalski", "Sinclair", "Duarte",
    "Bennett", "Caruso", "Dalton", "Erickson",
    # 10 COMPLETELY UNSEEN zero-shot test last names (10 x 10 = 100 unseen test entities: ZERO token overlap!)
    "Farrell", "Galloway", "Halvorsen", "Ibrahim", "Jensen", "Kaminski", "Langley", "Mendoza",
    "Novak", "Prescott",
]
N_TRAIN_ENT = 800
N_TOTAL_ENT = 900
# 16 real cities that are single GPT-2 BPE tokens with leading space (" Boston", " Austin", ...)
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
    train_ents = [f"{fn} {ln}" for fn in FIRST_NAMES[:40] for ln in LAST_NAMES[:20]]  # 800 full-rank train entities
    test_ents = [f"{fn} {ln}" for fn in FIRST_NAMES[40:50] for ln in LAST_NAMES[20:30]]  # 100 ZERO-SHOT unseen entities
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
    # Reserve tail for queries (~14 tokens per query) + window_gap real prose tokens (> W=128!)
    q_budget = n_queries * 18
    write_zone_end = seq_len - q_budget - window_gap

    for b in range(batch_size):
        active_ids = rng.choice(np.arange(ent_lo, ent_hi), size=min(10, ent_hi - ent_lo), replace=False)
        history: Dict[int, List[int]] = {int(e): [] for e in active_ids}
        tpl_order = {int(e): rng.permutation(len(WRITE_TEMPLATES)) for e in active_ids}
        use_cnt = {int(e): 0 for e in active_ids}

        # Build interleaved stream of real FineWeb-Edu prose snippets + paraphrased entity updates
        stream: List[int] = []
        # Compute how many prose tokens to sprinkle between writes so writes fill write_zone_end cleanly
        avg_write_len = 13
        prose_per_gap = max(8, (write_zone_end - n_writes * avg_write_len) // max(1, n_writes))

        for wi in range(n_writes):
            # Insert real FineWeb-Edu prose distractor snippet
            p_doc = prose_toks[int(rng.integers(0, len(prose_toks)))]
            g_len = int(rng.integers(max(4, prose_per_gap // 2), prose_per_gap + 12))
            start = int(rng.integers(0, max(1, len(p_doc) - g_len)))
            stream.extend(p_doc[start : start + g_len])

            # Pick entity (ensure every active entity gets >=2 updates)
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

        # Pad up to (seq_len - q_budget) with >= window_gap tokens of real FineWeb-Edu prose (> W=128!)
        target_pre_q = seq_len - q_budget
        while len(stream) < target_pre_q:
            p_doc = prose_toks[int(rng.integers(0, len(prose_toks)))]
            stream.extend(p_doc)
        stream = stream[:target_pre_q]

        # Append queries for entities with >= 2 updates!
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
            pred_pos = len(stream) - 1  # predict latest_tok at last token of "Answer:"!
            stream.append(latest_tok)
            stream.append(enc.encode_ordinary(".")[0])
            y[b, pred_pos] = latest_tok
            b_stale.append(stale_toks)

        L = min(len(stream), seq_len)
        x[b, :L] = stream[:L]
        stale_sets.append(b_stale)

    return torch.from_numpy(x), torch.from_numpy(y), stale_sets


# ==============================================================================
# 4. Smoke Gate (Causality + Speed + Peak VRAM on 1 H100, ~$0.20)
# ==============================================================================

@app.function(
    image=cuda_image,
    gpu="H100",
    timeout=900,
    volumes={str(DATA_DIR): vol},
)
def run_smoke_gate() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F

    HybridCausalLM64M = _build_models_module()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tr_data = np.memmap(DATA_DIR / "fineweb_edu_205m_train.bin", dtype=np.uint16, mode="r")
    report: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "archs": {}}

    print(f"=== Modal H100 Smoke Gate ({report['gpu']}) ===")
    for arch in ARCHS:
        torch.manual_seed(0)
        m = HybridCausalLM64M(arch).to(device)
        n_params = sum(p.numel() for p in m.parameters())

        # 1. Strict causality test in fp32
        m.eval()
        x1 = torch.randint(0, 50257, (2, 64), device=device)
        x2 = x1.clone()
        t_pert = 35
        x2[:, t_pert:] = (x2[:, t_pert:] + 13) % 50257
        with torch.no_grad():
            o1 = m(x1)
            o2 = m(x2)
        max_diff = (o1[:, :t_pert] - o2[:, :t_pert]).abs().max().item()
        assert max_diff < 1e-4, f"CAUSALITY VIOLATION in {arch}: {max_diff}"

        # 2. Speed + VRAM + 15-step bf16 training check (T=1024, batch=64 to saturate H100!)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=6e-4, weight_decay=0.1)
        rng = np.random.default_rng(42)
        torch.cuda.reset_peak_memory_stats()
        losses = []
        t0 = None
        smoke_bs = 64
        for step in range(13):
            if step == 3:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            starts = rng.integers(0, len(tr_data) - 1026, size=smoke_bs)
            bx = torch.from_numpy(np.stack([tr_data[s : s + 1024].astype(np.int64) for s in starts])).to(device)
            by = torch.from_numpy(np.stack([tr_data[s + 1 : s + 1025].astype(np.int64) for s in starts])).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = m(bx)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), by.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        # 3. Stress-test exact A1->eval(T=4096,bs=4)->A2(bs=16,bs=8) shape transitions so zero Triton dynamic-shape bugs!
        m.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = m(torch.randint(0, 50257, (4, 4096), device=device))
        m.train()
        for test_bs in (16, 8):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_t = m(torch.randint(0, 50257, (test_bs, 1024), device=device))
                lg_t.mean().backward()
        torch.cuda.synchronize()
        toks_per_sec = (10 * smoke_bs * 1024) / dt
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        est_120m_min = (120_000_000 / toks_per_sec) / 60.0
        est_cost = (est_120m_min / 60.0) * 3.95
        report["archs"][arch] = {
            "params": n_params,
            "causality_max_diff": max_diff,
            "tok_per_s": round(toks_per_sec, 0),
            "peak_vram_gb": round(peak_gb, 2),
            "loss_start": round(losses[0], 3),
            "loss_end": round(losses[-1], 3),
            "est_120m_min": round(est_120m_min, 1),
            "est_120m_usd": round(est_cost, 2),
        }
        print(
            f"  {arch:24s} params={n_params/1e6:5.2f}M caus={max_diff:.1e} | "
            f"{toks_per_sec:8.0f} tok/s | VRAM={peak_gb:4.1f}GB | loss {losses[0]:.2f}->{losses[-1]:.2f} | "
            f"est 120M={est_120m_min:4.1f}m (~${est_cost:.2f})"
        )
        del m, opt
        torch.cuda.empty_cache()

    total_est_usd = sum(v["est_120m_usd"] for v in report["archs"].values())
    report["total_est_120m_usd"] = round(total_est_usd, 2)
    print(f"Total estimated FineWeb-Edu 120M pretrain cost across all 5 archs: ~${total_est_usd:.2f}")
    return report


# ==============================================================================
# 5. Full Cloud A Worker (One H100 per Architecture — Fanned Out in Parallel!)
# ==============================================================================

@app.function(
    image=cuda_image,
    gpu="H100",
    timeout=7200,  # 2h safety cap (bills per-second only)
    volumes={str(DATA_DIR): vol},
)
def train_and_eval_arch_64m(
    arch: str,
    pretrain_tokens: int = 120_000_000,
    adapt_steps: int = 600,
    seed: int = 0,
) -> Dict[str, Any]:
    import numpy as np
    import tiktoken
    import torch
    import torch.nn.functional as F

    HybridCausalLM64M = _build_models_module()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr_data = np.memmap(DATA_DIR / "fineweb_edu_205m_train.bin", dtype=np.uint16, mode="r")
    va_data = np.memmap(DATA_DIR / "fineweb_edu_2m_val.bin", dtype=np.uint16, mode="r")
    prose_texts = json.loads((DATA_DIR / "fineweb_edu_prose_distractors.json").read_text())

    enc = tiktoken.get_encoding("gpt2")
    prose_toks = [enc.encode_ordinary(t) for t in prose_texts if len(t) > 150]
    city_tok_ids = [enc.encode_ordinary(" " + c)[0] for c in CITIES]
    assert len(set(city_tok_ids)) == len(CITIES), f"City BPE collision: {city_tok_ids}"
    entities = build_entity_list()

    model = HybridCausalLM64M(arch).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # ---- PHASE A1: FineWeb-Edu Pretraining (Resume cleanly if checkpoint already saved on Modal Volume!) ----
    ckpt_dir = DATA_DIR / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    safe = arch.replace("+", "_plus_").replace("-", "_")
    ckpt_path = ckpt_dir / f"{safe}_64m_pretrain.pt"

    seq_len = 1024
    bs = 64
    grad_accum = 1
    toks_per_step = bs * grad_accum * seq_len  # 65,536
    total_steps = max(100, pretrain_tokens // toks_per_step)
    warmup = min(150, total_steps // 10)

    if ckpt_path.exists():
        print(f"[{arch}] Loading cached Phase A1 checkpoint from {ckpt_path.name} (skipping pretrain!)...")
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        pretrain_s = 0.0
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)

        def lr_fn(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(max(1, warmup))
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
        rng = np.random.default_rng(seed * 997 + 17)

        print(f"[{arch}] Starting Phase A1 FineWeb-Edu Pretraining: {n_params/1e6:.2f}M params, {total_steps} steps ({pretrain_tokens/1e6:.0f}M tokens)...")
        t0 = time.perf_counter()
        model.train()
        for step in range(1, total_steps + 1):
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for _ in range(grad_accum):
                starts = rng.integers(0, len(tr_data) - seq_len - 2, size=bs)
                bx = torch.from_numpy(np.stack([tr_data[s : s + seq_len].astype(np.int64) for s in starts])).to(device, non_blocking=True)
                by = torch.from_numpy(np.stack([tr_data[s + 1 : s + seq_len + 1].astype(np.int64) for s in starts])).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(bx)
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), by.reshape(-1)) / grad_accum
                loss.backward()
                loss_acc += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % max(1, total_steps // 6) == 0 or step == total_steps:
                el = time.perf_counter() - t0
                tps = (step * toks_per_step) / el
                print(f"  [{arch}] A1 step {step:4d}/{total_steps} loss={loss_acc:.3f} ppl={math.exp(min(20, loss_acc)):6.2f} ({tps/1e3:.1f}k tok/s, {el/60:.1f}m)")

        pretrain_s = time.perf_counter() - t0
        # Save pretrained checkpoint IMMEDIATELY BEFORE OOD eval so work is never lost!
        torch.save(model.state_dict(), ckpt_path)
        vol.commit()
        print(f"[{arch}] Saved checkpoint {ckpt_path.name} ({pretrain_s/60:.1f}m)")

    @torch.no_grad()
    def eval_fineweb_ppl(eval_len: int, n_batches: int, eval_bs: int) -> float:
        model.eval()
        ev_rng = np.random.default_rng(12345 + eval_len)
        tot_loss = 0.0
        for _ in range(n_batches):
            starts = ev_rng.integers(0, len(va_data) - eval_len - 2, size=eval_bs)
            bx = torch.from_numpy(np.stack([va_data[s : s + eval_len].astype(np.int64) for s in starts])).to(device)
            by = torch.from_numpy(np.stack([va_data[s + 1 : s + eval_len + 1].astype(np.int64) for s in starts])).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(bx)
                tot_loss += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), by.reshape(-1)).item()
        return round(math.exp(min(20.0, tot_loss / n_batches)), 3)

    ppl_1024 = eval_fineweb_ppl(1024, 16, 16)
    ppl_2048 = eval_fineweb_ppl(2048, 8, 8)
    ppl_4096 = eval_fineweb_ppl(4096, 4, 4)
    print(f"[{arch}] A1 FineWeb-Edu Val PPL: T=1024={ppl_1024} | T=2048={ppl_2048} | T=4096={ppl_4096} ({pretrain_s/60:.1f}m)")

    # ---- PHASE A2: Real-English Paraphrased Continual-Update Long-Horizon Adaptation & Zero-Shot Eval ----
    print(f"[{arch}] Starting Phase A2 Real-English Paraphrased Continual-Update Adaptation ({adapt_steps} steps, 800 train -> 100 unseen test entities)...")
    t_a2 = time.perf_counter()
    # Standard no-weight-decay on scalar gates/biases/LayerNorms so memory thresholds & temperatures adapt crisply!
    decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.ndim < 2 or "rec_" in n or "temp_log" in n or "dg_alpha" in n or "labile" in n or "consensus" in n or "res_scale" in n]
    decay_ids = {id(p) for p in nodecay_params}
    decay_params = [p for p in decay_params if id(p) not in decay_ids]
    opt_a2 = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.05}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=6e-4, betas=(0.9, 0.95),
    )
    decay_start = int(0.75 * adapt_steps)

    def lr_a2(st: int) -> float:
        if st < decay_start:
            return 1.0
        prog = float(st - decay_start) / float(max(1, adapt_steps - decay_start))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched_a2 = torch.optim.lr_scheduler.LambdaLR(opt_a2, lr_a2)
    rng_a2 = np.random.default_rng(seed * 313 + 7)

    model.train()
    for step in range(1, adapt_steps + 1):
        opt_a2.zero_grad(set_to_none=True)
        gap = int(rng_a2.choice([136, 176, 224]))  # strictly > W=128 (WinAttn stays at 6% chance!)
        bx_pi, by_pi, _ = sample_continual_prose_batch(
            enc, prose_toks, entities, city_tok_ids,
            batch_size=16, seq_len=1024, n_writes=24, n_queries=6,
            window_gap=gap, entity_range=(0, N_TRAIN_ENT), rng=rng_a2, unseen_query_tpl=False,
        )
        starts = rng_a2.integers(0, len(tr_data) - 1026, size=8)
        bx_lm = torch.from_numpy(np.stack([tr_data[s : s + 1024].astype(np.int64) for s in starts]))
        by_lm = torch.from_numpy(np.stack([tr_data[s + 1 : s + 1025].astype(np.int64) for s in starts]))

        bx_pi, by_pi = bx_pi.to(device), by_pi.to(device)
        bx_lm, by_lm = bx_lm.to(device), by_lm.to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg_pi = model(bx_pi)
            loss_pi = F.cross_entropy(lg_pi.reshape(-1, lg_pi.shape[-1]), by_pi.reshape(-1), ignore_index=-100)
            lg_lm = model(bx_lm)
            loss_lm = F.cross_entropy(lg_lm.reshape(-1, lg_lm.shape[-1]), by_lm.reshape(-1))
            loss = loss_pi + 0.25 * loss_lm

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_a2.step()
        sched_a2.step()
        if step % max(1, adapt_steps // 4) == 0 or step == adapt_steps:
            print(f"  [{arch}] A2 step {step:4d}/{adapt_steps} pi_loss={loss_pi.item():.3f} lm_loss={loss_lm.item():.3f}")

    adapt_s = time.perf_counter() - t_a2

    @torch.no_grad()
    def eval_zero_shot_prose(eval_len: int, n_writes: int, window_gap: int, n_samples: int, eval_bs: int) -> Dict[str, float]:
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
            # Restrict argmax to the 16 valid city tokens? NO! Full 50,304-vocab unrestricted argmax!
            preds_all.append(lg.argmax(dim=-1).cpu())
        preds = torch.cat(preds_all, dim=0)
        mask = by != -100
        total = int(mask.sum().item())
        correct = int((preds[mask] == by[mask]).sum().item())
        ghosts = 0
        for b in range(n_samples):
            q_pos = torch.where(mask[b])[0].tolist()
            for qi, pos in enumerate(q_pos):
                p = int(preds[b, pos].item())
                t = int(by[b, pos].item())
                if p != t and p in stale_sets[b][qi]:
                    ghosts += 1
        return {
            "acc": round(100.0 * correct / max(1, total), 2),
            "ghost": round(100.0 * ghosts / max(1, total), 2),
            "n_queries": total,
        }

    zs_1024 = eval_zero_shot_prose(1024, n_writes=24, window_gap=220, n_samples=128, eval_bs=16)
    zs_2048 = eval_zero_shot_prose(2048, n_writes=44, window_gap=450, n_samples=96, eval_bs=8)
    zs_4096 = eval_zero_shot_prose(4096, n_writes=80, window_gap=900, n_samples=64, eval_bs=4)
    ppl_1024_post = eval_fineweb_ppl(1024, 16, 16)

    print(
        f"[{arch}] A2 ZERO-SHOT Unseen-Entity Prose PI: "
        f"T=1024={zs_1024['acc']:5.1f}%({zs_1024['ghost']:4.1f}g) | "
        f"T=2048={zs_2048['acc']:5.1f}%({zs_2048['ghost']:4.1f}g) | "
        f"T=4096={zs_4096['acc']:5.1f}%({zs_4096['ghost']:4.1f}g) | post-PPL={ppl_1024_post}"
    )

    return {
        "arch": arch,
        "params": n_params,
        "pretrain_tokens": pretrain_tokens,
        "pretrain_s": round(pretrain_s, 1),
        "adapt_s": round(adapt_s, 1),
        "est_usd": round(((pretrain_s + adapt_s) / 3600.0) * 3.95, 2),
        "fineweb_ppl": {"T1024": ppl_1024, "T2048": ppl_2048, "T4096": ppl_4096, "T1024_post_adapt": ppl_1024_post},
        "zero_shot_prose_pi": {"T1024": zs_1024, "T2048": zs_2048, "T4096": zs_4096},
    }


def plot_cloud_wave3b(res: Dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    colors = {
        "Win-Transformer": "#64748b",
        "Hybrid-GatedDeltaNet": "#3b82f6",
        "Hybrid-GatedDeltaNet+DG": "#0ea5e9",
        "Hybrid-Titans": "#f59e0b",
        "Hybrid-HippoKalman": "#ef4444",
    }
    short = {
        "Win-Transformer": "WinTf",
        "Hybrid-GatedDeltaNet": "GDelta",
        "Hybrid-GatedDeltaNet+DG": "GDelta+DG",
        "Hybrid-Titans": "Titans",
        "Hybrid-HippoKalman": "HippoKal",
    }
    archs = [a for a in ARCHS if a in res["models"]]

    # Panel 1: FineWeb-Edu Val PPL (1024 -> 2048 -> 4096)
    ax = axes[0]
    lens = [1024, 2048, 4096]
    for a in archs:
        ys = [res["models"][a]["fineweb_ppl"][f"T{L}"] for L in lens]
        lw = 2.8 if "Hippo" in a else 1.9
        ls = "--" if "+DG" in a else "-"
        ax.plot(lens, ys, marker="o", linewidth=lw, linestyle=ls, color=colors[a], label=a)
    ax.set_xticks(lens); ax.set_xticklabels(["1024\n(ID)", "2048\n(2x OOD)", "4096\n(4x OOD)"])
    ax.set_ylabel("FineWeb-Edu Validation Perplexity (lower better)")
    ax.set_title("64M BPE LM Pretraining (FineWeb-Edu)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    # Panel 2: Real-English Zero-Shot Paraphrased Continual-Update Accuracy (1024 -> 2048 -> 4096)
    ax = axes[1]
    for a in archs:
        ys = [res["models"][a]["zero_shot_prose_pi"][f"T{L}"]["acc"] for L in lens]
        lw = 2.8 if "Hippo" in a else 1.9
        ls = "--" if "+DG" in a else "-"
        ax.plot(lens, ys, marker="o", linewidth=lw, linestyle=ls, color=colors[a], label=a)
    ax.set_xticks(lens); ax.set_xticklabels(["1024\n(ZS ID)", "2048\n(ZS 2x)", "4096\n(ZS 4x)"])
    ax.set_ylim(0, 105); ax.set_ylabel("Exact Latest-City Acc % (50K vocab argmax)")
    ax.set_title("Real-English Zero-Shot Continual Updates (>W=128)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    # Panel 3: Stale-Ghost Rate at 2x & 4x OOD
    ax = axes[2]
    x = np.arange(len(archs))
    g2 = [res["models"][a]["zero_shot_prose_pi"]["T2048"]["ghost"] for a in archs]
    g4 = [res["models"][a]["zero_shot_prose_pi"]["T4096"]["ghost"] for a in archs]
    ax.bar(x - 0.18, g2, width=0.35, color=[colors[a] for a in archs], alpha=0.9, label="2x OOD T=2048")
    ax.bar(x + 0.18, g4, width=0.35, color=[colors[a] for a in archs], alpha=0.45, hatch="//", label="4x OOD T=4096")
    ax.set_xticks(x); ax.set_xticklabels([short[a] for a in archs], fontsize=8.5)
    ax.set_ylim(0, max(50, max(g4) + 10)); ax.set_ylabel("Stale-Ghost Error Rate % (lower better)")
    ax.set_title("Zero-Shot Prose PI: Stale-Ghost Suppression")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)

    fig.suptitle("Wave 3B Cloud Scale: 64M BPE Native DG-CA3 HippoKalman Causal LM on FineWeb-Edu + Real-Prose Updates", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


@app.function(
    image=cuda_image,
    gpu="H100",
    timeout=300,
    volumes={str(DATA_DIR): vol},
)
def run_t4096_diag() -> str:
    import os
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    import numpy as np
    import torch
    import torch.nn.functional as F

    HybridCausalLM64M = _build_models_module()
    device = torch.device("cuda")
    va_data = np.memmap(DATA_DIR / "fineweb_edu_2m_val.bin", dtype=np.uint16, mode="r")
    print(f"va_data len={len(va_data)} min={va_data.min()} max={va_data.max()}")

    m = HybridCausalLM64M("Hybrid-GatedDeltaNet").to(device)
    m.load_state_dict(torch.load(DATA_DIR / "checkpoints/Hybrid_GatedDeltaNet_64m_pretrain.pt", map_location=device, weights_only=True))
    m.eval()

    for eval_len, eval_bs in [(1024, 16), (2048, 8), (4096, 4)]:
        ev_rng = np.random.default_rng(12345 + eval_len)
        for bi in range(4):
            starts = ev_rng.integers(0, len(va_data) - eval_len - 2, size=eval_bs)
            bx = torch.from_numpy(np.stack([va_data[s : s + eval_len].astype(np.int64) for s in starts])).to(device)
            by = torch.from_numpy(np.stack([va_data[s + 1 : s + eval_len + 1].astype(np.int64) for s in starts])).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = m(bx)
                loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), by.reshape(-1)).item()
            torch.cuda.synchronize()
            print(f"  T={eval_len} bs={eval_bs} batch={bi} loss={loss:.4f} OK")
    return "ALL_OK"


@app.function(image=cuda_image, cpu=2, timeout=120, volumes={str(DATA_DIR): vol})
def inspect_hippo_ckpt() -> str:
    import torch
    sd = torch.load(DATA_DIR / "checkpoints/Hybrid_HippoKalman_64m_pretrain.pt", map_location="cpu", weights_only=True)
    lines = []
    for k, v in sd.items():
        if any(s in k for s in ("rec_thresh", "temp_log", "recency_bias", "dg_alpha", "consensus", "labile", "min_kalman", "res_scale", "gate_proj.bias")):
            vals = v.float().flatten()
            if vals.numel() <= 24:
                lines.append(f"{k:42s} = {[round(x, 3) for x in vals.tolist()]}")
            else:
                lines.append(f"{k:42s} mean={vals.mean():.3f} std={vals.std():.3f} absmax={vals.abs().max():.3f}")
    out = "\n".join(lines)
    print(out)
    return out


@app.local_entrypoint()
def main(mode: str = "smoke", pretrain_tokens: int = 120_000_000, adapt_steps: int = 600) -> None:
    if mode == "inspect":
        inspect_hippo_ckpt.remote()
        return
    if mode == "diag":
        print(run_t4096_diag.remote())
        return
    prep = prepare_fineweb_edu.remote()
    print("FineWeb-Edu prep:", prep)

    if mode == "smoke":
        smoke = run_smoke_gate.remote()
        out_smoke = LOCAL_BIO_DIR / "results" / "wave3b_cloud_64m_smoke.json"
        out_smoke.parent.mkdir(exist_ok=True)
        out_smoke.write_text(json.dumps(smoke, indent=2))
        print(f"Saved smoke report to {out_smoke}")
        return

    if mode == "full":
        print(f"Launching 5 parallel Modal H100 jobs ({pretrain_tokens/1e6:.0f}M tokens pretrain + {adapt_steps} adapt steps)...")
        handles = [train_and_eval_arch_64m.spawn(arch, pretrain_tokens=pretrain_tokens, adapt_steps=adapt_steps, seed=0) for arch in ARCHS]
        results = [h.get() for h in handles]
        total_usd = round(sum(r["est_usd"] for r in results), 2)
        full = {"pretrain_tokens": pretrain_tokens, "adapt_steps": adapt_steps, "est_total_usd": total_usd, "models": {r["arch"]: r for r in results}}
        LOCAL_OUT_JSON.parent.mkdir(exist_ok=True)
        LOCAL_OUT_JSON.write_text(json.dumps(full, indent=2))
        plot_cloud_wave3b(full, LOCAL_OUT_PNG)
        print(f"\nDONE! Total est H100 spend: ~${total_usd:.2f}\nSaved:\n  {LOCAL_OUT_JSON}\n  {LOCAL_OUT_PNG}")
