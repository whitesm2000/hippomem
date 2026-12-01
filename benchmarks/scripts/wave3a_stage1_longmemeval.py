"""Track B1 Wave 3A Stage 1: Full 500-Question LongMemEval-S Retrieval & Stale-Ghost Benchmark.

Evaluates 6 plug-in episodic memory stores across ALL 500 questions of official LongMemEval-S (ICLR 2025)
using real frozen `BAAI/bge-small-en-v1.5` embeddings (cached under `$HIPPOMEM_CACHE_DIR`):
  1. Flat-RAG         : Dense cosine similarity
  2. RAG+Recency      : Dense cosine + linear recency bonus
  3. BM25             : Sparse BM25Okapi
  4. Hybrid-RRF       : Production Reciprocal Rank Fusion (Dense + BM25)
  5. HippoMem-Dense   : CA3 Kalman Labile Reconsolidation + Provenance (pure dense vs Flat-RAG!)
  6. HippoMem-Hybrid  : CA3 Kalman Labile Reconsolidation + Provenance + BM25 RRF (vs Hybrid-RRF!)

Key Metrics Reported:
  - knowledge-update (78 Qs):
      * Latest-Session Hit@1 / @3 / @5  (did we retrieve the LATEST updated session?)
      * Stale-Only-at-Rank-1 Ghost Rate (how often did Rank 1 retrieve ONLY a superseded stale session?)
      * Both-Sessions-in-Top-3 Rate     (does top-3 give full update trajectory?)
  - ALL 500 Questions broken down by all 6 categories:
      * Any-Evidence Recall@1 / @3 / @5
      * Full-Evidence Recall@3 / @5     (ALL ground-truth answer sessions retrieved — critical for multi-session & temporal!)
  - Memory Compression Ratio (# active attractors vs raw turns)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HOME", str(Path(os.environ.get("HIPPOMEM_CACHE_DIR", str(Path.home() / ".cache" / "hippomem"))) / "hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from hippomem_engine import (
    BM25Store,
    Episode,
    FlatRAGStore,
    HippoMemStore,
    HybridRRFStore,
)


DATASET_PATH = Path(os.environ.get("HIPPOMEM_CACHE_DIR", str(Path.home() / ".cache" / "hippomem"))) / "bio_memory_datasets" / "longmemeval_s_cleaned.json"
EMB_CACHE_DIR = Path(os.environ.get("HIPPOMEM_CACHE_DIR", str(Path.home() / ".cache" / "hippomem"))) / "bio_memory_datasets" / "lme_s_emb_cache"


def extract_turn_pairs(item: Dict[str, Any]) -> Tuple[List[Tuple[str, str, str]], List[str]]:
    """Convert a LongMemEval haystack into chronological (session_id, date, user+assistant pair text) episodes.
    Strictly sorts sessions chronologically by date string `YYYY/MM/DD (...) HH:MM`."""
    sessions = item["haystack_sessions"]
    sids = item["haystack_session_ids"]
    dates = item["haystack_dates"]

    # Sort chronologically by date string (YYYY/MM/DD ... HH:MM sorts lexicographically cleanly!)
    order = sorted(range(len(sids)), key=lambda i: dates[i])
    episodes_raw: List[Tuple[str, str, str]] = []
    ordered_sids = []
    for i in order:
        sid = sids[i]
        dt = dates[i]
        ordered_sids.append(sid)
        turns = sessions[i]
        # Group user + assistant turn pairs into compact episodic units (standard LongMemEval turn-pair granularity)
        t_idx = 0
        while t_idx < len(turns):
            u_txt = turns[t_idx]["content"].strip()
            role = turns[t_idx]["role"]
            if role == "user" and t_idx + 1 < len(turns) and turns[t_idx + 1]["role"] == "assistant":
                a_txt = turns[t_idx + 1]["content"].strip()
                # Keep user utterance intact + concise assistant summary (avoids diluting user facts with 500w assistant fluff)
                chunk = f"User: {u_txt}\nAssistant: {a_txt[:450]}"
                episodes_raw.append((sid, dt, chunk))
                t_idx += 2
            else:
                chunk = f"{role.capitalize()}: {u_txt[:600]}"
                episodes_raw.append((sid, dt, chunk))
                t_idx += 1
    return episodes_raw, ordered_sids


def build_or_load_embeddings(
    data: List[Dict[str, Any]],
    model_name: str = "BAAI/bge-small-en-v1.5",
    limit: int = 0,
) -> Dict[str, Any]:
    """Deduplicate all unique text chunks across LongMemEval-S and embed ONCE on MPS GPU!"""
    EMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = model_name.replace("/", "_")
    subset_tag = f"n{limit}" if limit > 0 else "all500"
    cache_npz = EMB_CACHE_DIR / f"lme_s_{slug}_{subset_tag}.npz"
    cache_idx = EMB_CACHE_DIR / f"lme_s_{slug}_{subset_tag}_meta.json"

    items = data[:limit] if limit > 0 else data
    if cache_npz.exists() and cache_idx.exists():
        print(f"Loading cached embeddings from {cache_npz} ...")
        z = np.load(cache_npz)
        meta = json.loads(cache_idx.read_text())
        return {"vecs": z["vecs"], "q_vecs": z["q_vecs"], "meta": meta}

    # Deduplicate texts across questions (LongMemEval reuses many haystack distractor sessions across questions -> huge speedup!)
    t0 = time.perf_counter()
    text_to_id: Dict[str, int] = {}
    unique_texts: List[str] = []
    item_episode_refs: List[List[Tuple[str, str, int]]] = []
    questions: List[str] = []

    for item in items:
        questions.append(item["question"])
        eps_raw, _ = extract_turn_pairs(item)
        refs = []
        for sid, dt, txt in eps_raw:
            tid = text_to_id.get(txt)
            if tid is None:
                tid = len(unique_texts)
                text_to_id[txt] = tid
                unique_texts.append(txt)
            refs.append((sid, dt, tid))
        item_episode_refs.append(refs)

    print(
        f"Deduplicated {sum(len(r) for r in item_episode_refs):,} episodes across {len(items)} questions "
        f"-> {len(unique_texts):,} unique chunks. Encoding on MPS with {model_name}..."
    )
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    enc = SentenceTransformer(model_name, device=dev)
    vecs = enc.encode(
        unique_texts,
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float16)
    # BGE query prefix improves retrieval cleanly for ALL dense methods equally
    q_prefixed = [f"Represent this sentence for searching relevant passages: {q}" for q in questions]
    q_vecs = enc.encode(
        q_prefixed,
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float16)
    dt_s = time.perf_counter() - t0
    print(f"Encoded {len(unique_texts):,} chunks + {len(questions)} queries in {dt_s:.1f}s!")

    meta = {"unique_texts": unique_texts, "item_episode_refs": item_episode_refs}
    np.savez(cache_npz, vecs=vecs, q_vecs=q_vecs)
    cache_idx.write_text(json.dumps(meta))
    return {"vecs": vecs, "q_vecs": q_vecs, "meta": meta}


def evaluate_all_stores(
    items: List[Dict[str, Any]],
    emb_pack: Dict[str, Any],
    theta_rec: float = 0.72,
) -> Dict[str, Any]:
    vecs = emb_pack["vecs"].astype(np.float32)
    q_vecs = emb_pack["q_vecs"].astype(np.float32)
    unique_texts = emb_pack["meta"]["unique_texts"]
    item_refs = emb_pack["meta"]["item_episode_refs"]

    store_builders = {
        "Flat-RAG": lambda: FlatRAGStore(recency_weight=0.0),
        "RAG+Recency": lambda: FlatRAGStore(recency_weight=0.08),
        "BM25": lambda: BM25Store(),
        "Hybrid-RRF": lambda: HybridRRFStore(rrf_k=60, recency_weight=0.0),
        "Hybrid-RRF+Rec": lambda: HybridRRFStore(rrf_k=60, recency_weight=0.005),
        "HippoMem-Dense": lambda: HippoMemStore(theta_rec=theta_rec, use_bm25_rrf=False, cross_session_only=True, consolidation_boost=0.02),
        "HippoMem-Hybrid": lambda: HippoMemStore(theta_rec=theta_rec, use_bm25_rrf=True, cross_session_only=True, consolidation_boost=0.02),
    }

    stats: Dict[str, Dict[str, List[float]]] = {name: defaultdict(list) for name in store_builders}

    t0 = time.perf_counter()
    for q_idx, item in enumerate(items):
        qtype = item["question_type"]
        is_abs = item["question_id"].endswith("_abs")
        ans_sids = set(item["answer_session_ids"])
        # Determine chronologically LATEST answer session vs STALE earlier answer session(s)!
        sid_to_date = {sid: dt for sid, dt in zip(item["haystack_session_ids"], item["haystack_dates"])}
        sorted_ans_sids = sorted(item["answer_session_ids"], key=lambda s: sid_to_date.get(s, ""))
        latest_sid = sorted_ans_sids[-1] if sorted_ans_sids else ""
        stale_sids = set(sorted_ans_sids[:-1])

        refs = item_refs[q_idx]
        episodes = [
            Episode(idx=i, session_id=sid, date=dt, text=unique_texts[tid], emb=vecs[tid])
            for i, (sid, dt, tid) in enumerate(refs)
        ]
        q_text = item["question"]
        q_emb = q_vecs[q_idx]

        for name, make_store in store_builders.items():
            store = make_store()
            store.ingest_all(episodes)
            hits = store.retrieve(q_text, q_emb, top_k=5)

            if isinstance(store, HippoMemStore) and len(episodes) > 0:
                stats[name]["compression_ratio"].append(len(store.attractors) / len(episodes))
                stats[name]["reconsolidations"].append(store.n_reconsolidations)

            if is_abs or not ans_sids:
                continue

            # Collect retrieved session IDs at k=1, 3, 5:
            # - primary_sids: the active head session at each rank (critical for Rank 1 latest-vs-stale!)
            # - all_sids: active head + consolidated provenance chain (critical for multi-session & temporal!)
            prim_1 = hits[0]["primary_sid"] if hits else ""
            all_1 = set(hits[0]["all_sids"]) if hits else set()
            all_3 = set(s for h in hits[:3] for s in h["all_sids"])
            all_5 = set(s for h in hits[:5] for s in h["all_sids"])
            prim_3 = set(h["primary_sid"] for h in hits[:3])
            prim_5 = set(h["primary_sid"] for h in hits[:5])

            # General metrics across ALL non-abstention questions
            any_1 = 1.0 if (all_1 & ans_sids) else 0.0
            any_3 = 1.0 if (all_3 & ans_sids) else 0.0
            any_5 = 1.0 if (all_5 & ans_sids) else 0.0
            full_3 = 1.0 if ans_sids.issubset(all_3) else 0.0
            full_5 = 1.0 if ans_sids.issubset(all_5) else 0.0

            stats[name]["overall_any@1"].append(any_1)
            stats[name]["overall_any@3"].append(any_3)
            stats[name]["overall_any@5"].append(any_5)
            stats[name]["overall_full@3"].append(full_3)
            stats[name]["overall_full@5"].append(full_5)
            stats[name][f"{qtype}_full@3"].append(full_3)
            stats[name][f"{qtype}_full@5"].append(full_5)
            stats[name][f"{qtype}_any@1"].append(any_1)

            # Specialized Proactive-Interference metrics on knowledge-update (78 Qs)!
            if qtype == "knowledge-update":
                latest_at_1 = 1.0 if prim_1 == latest_sid else 0.0
                # Stale-only ghost at Rank 1: Rank 1 primary head is a SUPERSEDED stale session!
                stale_ghost_1 = 1.0 if (prim_1 in stale_sids) else 0.0
                latest_in_3 = 1.0 if latest_sid in prim_3 or latest_sid in all_3 else 0.0
                latest_in_5 = 1.0 if latest_sid in prim_5 or latest_sid in all_5 else 0.0
                stats[name]["ku_latest@1"].append(latest_at_1)
                stats[name]["ku_stale_ghost@1"].append(stale_ghost_1)
                stats[name]["ku_latest@3"].append(latest_in_3)
                stats[name]["ku_latest@5"].append(latest_in_5)

    elapsed = time.perf_counter() - t0
    print(f"\nEvaluated {len(items)} LongMemEval-S questions across {len(store_builders)} stores in {elapsed:.1f}s (theta_rec={theta_rec}):")

    summary: Dict[str, Any] = {"theta_rec": theta_rec, "n_questions": len(items), "stores": {}}
    hdr = f"{'Store':18s} | {'KU Latest@1':>11s} | {'KU Ghost@1':>10s} | {'KU Full@3':>9s} | {'All Full@3':>10s} | {'All Full@5':>10s} | {'Multi Full@5':>12s} | {'Temp Full@5':>11s}"
    print(hdr)
    print("-" * len(hdr))
    for name in store_builders:
        st = stats[name]
        rec = {k: round(100.0 * float(np.mean(v)), 2) if k not in ("compression_ratio", "reconsolidations") else round(float(np.mean(v)), 3) for k, v in st.items()}
        summary["stores"][name] = rec
        print(
            f"{name:18s} | "
            f"{rec.get('ku_latest@1', 0):10.2f}% | "
            f"{rec.get('ku_stale_ghost@1', 0):9.2f}% | "
            f"{rec.get('knowledge-update_full@3', 0):8.2f}% | "
            f"{rec.get('overall_full@3', 0):9.2f}% | "
            f"{rec.get('overall_full@5', 0):9.2f}% | "
            f"{rec.get('multi-session_full@5', 0):11.2f}% | "
            f"{rec.get('temporal-reasoning_full@5', 0):10.2f}%"
        )
    return summary


def plot_stage1(summary: Dict[str, Any], out_png: Path) -> None:
    stores = ["Flat-RAG", "RAG+Recency", "BM25", "Hybrid-RRF", "Hybrid-RRF+Rec", "HippoMem-Dense", "HippoMem-Hybrid"]
    colors = ["#94a3b8", "#64748b", "#a1a1aa", "#3b82f6", "#6366f1", "#10b981", "#ef4444"]
    x = np.arange(len(stores))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))

    # Panel 1: Knowledge-Update Latest@1 vs Stale-Ghost@1
    ax = axes[0]
    lat = [summary["stores"][s]["ku_latest@1"] for s in stores]
    gh = [summary["stores"][s]["ku_stale_ghost@1"] for s in stores]
    ax.bar(x - 0.18, lat, width=0.35, color=colors, alpha=0.92, label="Latest-Update Hit@1 (↑)")
    ax.bar(x + 0.18, gh, width=0.35, color="#dc2626", alpha=0.45, hatch="//", label="Stale-Ghost Error@1 (↓)")
    ax.set_xticks(x); ax.set_xticklabels(stores, fontsize=8, rotation=22)
    ax.set_ylim(0, 100); ax.set_ylabel("% of 78 Knowledge-Update Qs")
    ax.set_title("LongMemEval-S Knowledge-Update: Latest vs. Stale Ghost @1")
    ax.legend(fontsize=8)

    # Panel 2: Full-Evidence Recall@3 across All 500 Qs & Knowledge-Update
    ax = axes[1]
    ku_f3 = [summary["stores"][s]["knowledge-update_full@3"] for s in stores]
    all_f3 = [summary["stores"][s]["overall_full@3"] for s in stores]
    ax.bar(x - 0.18, ku_f3, width=0.35, color=colors, alpha=0.92, label="Knowledge-Update Full@3")
    ax.bar(x + 0.18, all_f3, width=0.35, color=colors, alpha=0.45, hatch="//", label="All 500 Qs Full@3")
    ax.set_xticks(x); ax.set_xticklabels(stores, fontsize=8, rotation=22)
    ax.set_ylim(0, 100); ax.set_ylabel("All-Evidence Recall@3 %")
    ax.set_title("LongMemEval-S: Complete Evidence Chain Recall@3")
    ax.legend(fontsize=8)

    # Panel 3: Category breakdown (Full@5) for Flat-RAG vs Hybrid-RRF vs HippoMem-Hybrid
    ax = axes[2]
    cats = ["knowledge-update", "multi-session", "temporal-reasoning", "single-session-user", "single-session-assistant", "single-session-preference"]
    short_c = ["KnowUpd", "MultiSess", "Temporal", "User", "Asst", "Pref"]
    cx = np.arange(len(cats))
    for offset, st_name, col in [(-0.25, "Flat-RAG", "#94a3b8"), (0.0, "Hybrid-RRF", "#3b82f6"), (0.25, "HippoMem-Hybrid", "#ef4444")]:
        vals = [summary["stores"][st_name].get(f"{c}_full@5", 0.0) for c in cats]
        ax.bar(cx + offset, vals, width=0.24, color=col, label=st_name)
    ax.set_xticks(cx); ax.set_xticklabels(short_c, fontsize=8.5, rotation=15)
    ax.set_ylim(0, 105); ax.set_ylabel("Full-Evidence Recall@5 %")
    ax.set_title("LongMemEval-S Breakdown Across All 6 Categories (Full@5)")
    ax.legend(fontsize=8)

    fig.suptitle(f"Track B1 Wave 3A Stage 1: HippoMem on Official LongMemEval-S (500 Questions, BGE-small, θ={summary['theta_rec']})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all 500 questions")
    ap.add_argument("--theta-sweep", action="store_true")
    ap.add_argument("--theta", type=float, default=0.72)
    args = ap.parse_args()

    data = json.loads(DATASET_PATH.read_text())
    items = data[: args.limit] if args.limit > 0 else data
    emb_pack = build_or_load_embeddings(data, limit=args.limit)

    if args.theta_sweep:
        sweep_out = {}
        for th in [0.65, 0.70, 0.74, 0.78, 0.82]:
            sweep_out[str(th)] = evaluate_all_stores(items, emb_pack, theta_rec=th)
        out_p = Path(__file__).resolve().parent.parent / "results" / "wave3a_stage1_theta_sweep.json"
        out_p.write_text(json.dumps(sweep_out, indent=2))
        print(f"Saved theta sweep to {out_p}")
        return

    summary = evaluate_all_stores(items, emb_pack, theta_rec=args.theta)
    res_dir = Path(__file__).resolve().parent.parent / "results"
    res_dir.mkdir(exist_ok=True)
    out_json = res_dir / "wave3a_stage1_longmemeval.json"
    out_png = res_dir / "wave3a_stage1_longmemeval.png"
    out_json.write_text(json.dumps(summary, indent=2))
    plot_stage1(summary, out_png)
    print(f"\nSaved Stage 3A.1 results to {out_json} and {out_png}")


if __name__ == "__main__":
    main()
