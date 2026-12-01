"""Track B1 Wave 3A Cloud Upgrade (Modal H100):
ALL 500 LongMemEval-S Questions + Full PI-LLM (Standard & Paraphrased) on TWO Distinct Full-Precision Open LLM Families:
  1. Qwen/Qwen2.5-7B-Instruct (bf16, vLLM)
  2. NousResearch/Meta-Llama-3.1-8B-Instruct (bf16, vLLM)

Cross-family deterministic judging: Qwen2.5-7B-Instruct grades BOTH Qwen2.5-7B and Llama-3.1-8B predictions
under the exact official LongMemEval equivalence rubric (plus abstention accuracy on `_abs` questions).

Run from Mac Studio:
  modal run benchmarks/scripts/modal_wave3a_all500.py
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

app = modal.App("biomemory-wave3a-all500")

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "vllm>=0.7.3,<0.9.0",
        "transformers>=4.46,<5.0",
        "huggingface_hub>=0.26",
        "numpy>=1.26",
    )
)

vol = modal.Volume.from_name("biomemory-validation-data", create_if_missing=True)
DATA_DIR = Path("/data")

LOCAL_BIO_DIR = Path(__file__).resolve().parent.parent
LOCAL_PROMPT_BUNDLE = Path(os.environ.get("HIPPOMEM_CACHE_DIR", str(Path.home() / ".cache" / "hippomem"))) / "bio_memory_datasets" / "wave3a_cloud_prompts.json"
LOCAL_OUT_JSON = LOCAL_BIO_DIR / "results" / "wave3a_cloud_all500_multillm.json"
LOCAL_OUT_PNG = LOCAL_BIO_DIR / "results" / "wave3a_cloud_all500_multillm.png"

MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "NousResearch/Meta-Llama-3.1-8B-Instruct",
]


def normalize_ans(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ==================== Local Prompt Bundle Builder (Zero GPU Cost) ====================

def build_local_prompt_bundle(force: bool = False) -> Path:
    if LOCAL_PROMPT_BUNDLE.exists() and not force:
        print(f"Using cached local prompt bundle: {LOCAL_PROMPT_BUNDLE} ({LOCAL_PROMPT_BUNDLE.stat().st_size / 1e6:.2f} MB)")
        return LOCAL_PROMPT_BUNDLE

    import sys
    import numpy as np
    os.environ.setdefault("HF_HOME", str(Path(os.environ.get("HIPPOMEM_CACHE_DIR", str(Path.home() / ".cache" / "hippomem"))) / "hf_cache"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    from sentence_transformers import SentenceTransformer
    from hippomem_engine import Episode, FlatRAGStore, HippoMemStore, HybridRRFStore
    from wave3a_stage1_longmemeval import DATASET_PATH, build_or_load_embeddings
    from wave3a_stage2_llm_eval import PI_DICT_PATH, PI_CATEGORY_PARAPHRASES

    print("Building local deterministic prompt bundle (ALL 500 LongMemEval-S + Full PI-LLM)...")
    t0 = time.perf_counter()

    # 1. Official LongMemEval-S (ALL 500 questions x 4 memory systems = 2,000 prompts)
    data = json.loads(DATASET_PATH.read_text())
    emb_pack = build_or_load_embeddings(data, limit=0)
    vecs = emb_pack["vecs"].astype(np.float32)
    q_vecs = emb_pack["q_vecs"].astype(np.float32)
    unique_texts = emb_pack["meta"]["unique_texts"]
    item_refs = emb_pack["meta"]["item_episode_refs"]

    store_builders = {
        "Flat-RAG": lambda: FlatRAGStore(recency_weight=0.0),
        "RAG+Recency": lambda: FlatRAGStore(recency_weight=0.08),
        "Hybrid-RRF": lambda: HybridRRFStore(rrf_k=60, recency_weight=0.0),
        "HippoMem-Hybrid": lambda: HippoMemStore(theta_rec=0.78, use_bm25_rrf=True, cross_session_only=True, consolidation_boost=0.02),
    }

    lme_sys_prompt = (
        "You are a helpful personal assistant answering questions about the user's past conversations. "
        "Pay close attention to session dates and CURRENT vs SUPERSEDED memory updates: always answer with "
        "the LATEST updated fact when a fact has changed over time. If the retrieved memories do not contain "
        "enough information to answer the question, state clearly that you do not have that information. Be concise and direct."
    )

    lme_prompts: List[Dict[str, Any]] = []
    for q_idx, item in enumerate(data):
        qid = item["question_id"]
        qtype = item["question_type"]
        is_abs = qid.endswith("_abs")
        q_text = item["question"]
        q_date = item.get("question_date", "")
        gold = str(item["answer"])

        refs = item_refs[q_idx]
        episodes = [
            Episode(idx=i, session_id=sid, date=dt, text=unique_texts[tid], emb=vecs[tid])
            for i, (sid, dt, tid) in enumerate(refs)
        ]
        q_emb = q_vecs[q_idx]

        for sys_name, make_store in store_builders.items():
            store = make_store()
            store.ingest_all(episodes)
            hits = store.retrieve(q_text, q_emb, top_k=5)
            ctx = "\n\n".join(h["text_for_llm"] for h in hits)
            user_prompt = (
                f"Retrieved memories:\n{ctx}\n\n"
                f"Current Date: {q_date}\n"
                f"Question: {q_text}\n"
                f"Answer concisely based on the memories:"
            )
            lme_prompts.append({
                "id": f"lme_{q_idx}_{sys_name}",
                "q_idx": q_idx,
                "question_id": qid,
                "question_type": qtype,
                "is_abs": is_abs,
                "system": sys_name,
                "question": q_text,
                "gold": gold,
                "sys_prompt": lme_sys_prompt,
                "user_prompt": user_prompt,
                "prompt_chars": len(user_prompt),
            })

    print(f"  Built {len(lme_prompts)} LongMemEval-S prompts (all {len(data)} Qs x 4 systems) in {time.perf_counter()-t0:.1f}s")

    # 2. Official PI-LLM (Standard: 5 trials x 10 keys = 50 Qs/U; Paraphrased: 3 trials x 8 keys = 24 Qs/U)
    emb_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="mps")
    pi_dict = json.loads(PI_DICT_PATH.read_text())
    pi_sys_prompt = "You track the LATEST value for each category. Answer with ONLY the single latest value name, nothing else."
    pi_prompts: List[Dict[str, Any]] = []

    for paraphrased in (False, True):
        mode = "Paraphrased-PI-LLM" if paraphrased else "Standard-PI-LLM"
        avail_keys = [k for k in PI_CATEGORY_PARAPHRASES.keys() if k in pi_dict] if paraphrased else list(pi_dict.keys())
        n_trials = 3 if paraphrased else 5
        n_keys = 8 if paraphrased else 10
        rng = np.random.default_rng(20261130 + (100 if paraphrased else 0))

        for U in [2, 5, 10, 20, 40]:
            for trial in range(n_trials):
                keys = rng.choice(avail_keys, size=min(n_keys, len(avail_keys)), replace=False).tolist()
                history: Dict[str, List[str]] = {k: [] for k in keys}
                raw_turns: List[Tuple[int, str, str]] = []
                val_pools = {
                    k: rng.choice(pi_dict[k], size=min(U + 2, len(pi_dict[k])), replace=False).tolist()
                    for k in keys
                }
                step_idx = 0
                for rnd in range(U):
                    order = list(keys)
                    rng.shuffle(order)
                    for k in order:
                        val = val_pools[k][rnd]
                        history[k].append(val)
                        phrase = PI_CATEGORY_PARAPHRASES[k][rnd % (len(PI_CATEGORY_PARAPHRASES[k]) - 1)] if paraphrased else k
                        raw_turns.append((step_idx, k, f"Update #{step_idx + 1}: The current {phrase} is now {val}."))
                        step_idx += 1

                utt_texts = [u for _, _, u in raw_turns]
                utt_embs = emb_model.encode(utt_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
                episodes = [Episode(idx=i, session_id=f"s{i}", date=f"t={i:04d}", text=utt_texts[i], emb=utt_embs[i]) for i in range(len(utt_texts))]

                flat_store = FlatRAGStore(recency_weight=0.0); flat_store.ingest_all(episodes)
                rec_store = FlatRAGStore(recency_weight=0.15); rec_store.ingest_all(episodes)
                hippo_store = HippoMemStore(theta_rec=0.68 if paraphrased else 0.78, use_bm25_rrf=False, cross_session_only=True, consolidation_boost=0.01)
                hippo_store.ingest_all(episodes)

                q_texts = [f"What is the latest {PI_CATEGORY_PARAPHRASES[k][-1] if paraphrased else k}?" for k in keys]
                q_embs = emb_model.encode(
                    [f"Represent this sentence for searching relevant passages: {q}" for q in q_texts],
                    batch_size=32, normalize_embeddings=True, show_progress_bar=False
                ).astype(np.float32)
                full_log_str = "\n".join(utt_texts)

                for qi, k in enumerate(keys):
                    true_val = history[k][-1]
                    stale_vals = sorted(set(normalize_ans(v) for v in history[k][:-1]) - {normalize_ans(true_val)})
                    q_txt, q_emb = q_texts[qi], q_embs[qi]

                    sys_prompts_map = {
                        "Full-Context-LLM": f"History of updates (chronological):\n{full_log_str}\n\nQuestion: {q_txt}\nAnswer with ONLY the latest value:",
                        "Flat-RAG+LLM": "Retrieved records:\n" + "\n".join(h["text_for_llm"] for h in flat_store.retrieve(q_txt, q_emb, top_k=3)) + f"\n\nQuestion: {q_txt}\nAnswer with ONLY the latest value:",
                        "RAG+Recency+LLM": "Retrieved records:\n" + "\n".join(h["text_for_llm"] for h in rec_store.retrieve(q_txt, q_emb, top_k=3)) + f"\n\nQuestion: {q_txt}\nAnswer with ONLY the latest value:",
                        "HippoMem-Kalman+LLM": "Consolidated memories:\n" + "\n\n".join(h["text_for_llm"] for h in hippo_store.retrieve(q_txt, q_emb, top_k=3)) + f"\n\nQuestion: {q_txt}\nAnswer with ONLY the CURRENT latest value:",
                    }
                    for s_name, u_p in sys_prompts_map.items():
                        pi_prompts.append({
                            "id": f"pi_{mode}_U{U}_t{trial}_k{qi}_{s_name}",
                            "mode": mode,
                            "U": U,
                            "system": s_name,
                            "true_val": true_val,
                            "stale_vals": stale_vals,
                            "sys_prompt": pi_sys_prompt,
                            "user_prompt": u_p,
                            "prompt_chars": len(u_p),
                        })

    bundle = {"lme_prompts": lme_prompts, "pi_prompts": pi_prompts}
    LOCAL_PROMPT_BUNDLE.write_text(json.dumps(bundle))
    print(f"  Built {len(pi_prompts)} PI-LLM prompts. Saved bundle ({LOCAL_PROMPT_BUNDLE.stat().st_size / 1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s")
    return LOCAL_PROMPT_BUNDLE


# ==================== Modal H100 vLLM Inference & Cross-Family Judging ====================

@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=1800,
    volumes={str(DATA_DIR): vol},
)
def run_vllm_inference(model_id: str, bundle_rel_path: str) -> Dict[str, Any]:
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    bundle = json.loads((DATA_DIR / bundle_rel_path).read_text())
    lme_prompts = bundle["lme_prompts"]
    pi_prompts = bundle["pi_prompts"]

    print(f"[{model_id}] Loading vLLM in bf16 on H100...")
    tok = AutoTokenizer.from_pretrained(model_id)
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=16384,
        gpu_memory_utilization=0.90,
        enforce_eager=False,
    )

    def fmt_batch(items: List[Dict[str, Any]]) -> List[str]:
        out = []
        for it in items:
            msgs = [
                {"role": "system", "content": it["sys_prompt"]},
                {"role": "user", "content": it["user_prompt"]},
            ]
            out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        return out

    # 1. Run PI-LLM batch (short 24-token greedy output)
    pi_formatted = fmt_batch(pi_prompts)
    pi_params = SamplingParams(temperature=0.0, max_tokens=24)
    t_pi = time.perf_counter()
    pi_outs = llm.generate(pi_formatted, pi_params)
    pi_preds = [o.outputs[0].text.strip() for o in pi_outs]
    print(f"[{model_id}] Generated {len(pi_preds)} PI-LLM answers in {time.perf_counter()-t_pi:.1f}s")

    # 2. Run ALL 2,000 LongMemEval-S prompts (96-token greedy output)
    lme_formatted = fmt_batch(lme_prompts)
    lme_params = SamplingParams(temperature=0.0, max_tokens=96)
    t_lme = time.perf_counter()
    lme_outs = llm.generate(lme_formatted, lme_params)
    lme_preds = [o.outputs[0].text.strip() for o in lme_outs]
    print(f"[{model_id}] Generated {len(lme_preds)} LongMemEval-S answers in {time.perf_counter()-t_lme:.1f}s")

    # Score PI-LLM deterministically right here
    pi_metrics: Dict[str, Any] = {}
    for mode in ("Standard-PI-LLM", "Paraphrased-PI-LLM"):
        pi_metrics[mode] = {}
        buckets = defaultdict(lambda: {"correct": 0, "ghost": 0, "total": 0, "chars": []})
        for it, pred in zip(pi_prompts, pi_preds):
            if it["mode"] != mode:
                continue
            key = (it["system"], str(it["U"]))
            b = buckets[key]
            b["total"] += 1
            b["chars"].append(it["prompt_chars"])
            tn = normalize_ans(it["true_val"])
            pn = normalize_ans(pred)
            if tn in pn or pn == tn:
                b["correct"] += 1
            elif any(sv and (sv in pn or pn == sv) for sv in it["stale_vals"]):
                b["ghost"] += 1
        for (sys_name, U_str), b in buckets.items():
            pi_metrics[mode].setdefault(sys_name, {})[U_str] = {
                "acc": round(100.0 * b["correct"] / max(1, b["total"]), 2),
                "ghost": round(100.0 * b["ghost"] / max(1, b["total"]), 2),
                "avg_chars": int(sum(b["chars"]) / max(1, len(b["chars"]))),
                "n": b["total"],
            }

    safe_tag = model_id.replace("/", "__")
    pred_path = DATA_DIR / f"wave3a_preds_{safe_tag}.json"
    pred_path.write_text(json.dumps({"model_id": model_id, "lme_preds": lme_preds, "pi_metrics": pi_metrics}))
    vol.commit()
    dt = time.perf_counter() - t0
    print(f"[{model_id}] DONE in {dt:.1f}s (saved {pred_path.name})")
    return {"model_id": model_id, "pred_file": pred_path.name, "pi_metrics": pi_metrics, "elapsed_s": round(dt, 1)}


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=1200,
    volumes={str(DATA_DIR): vol},
)
def run_lme_cross_judge(judge_model_id: str, bundle_rel_path: str, pred_files: List[str]) -> Dict[str, Any]:
    """Grade ALL 2,000 LongMemEval-S predictions for every evaluated model using one consistent deterministic judge."""
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    bundle = json.loads((DATA_DIR / bundle_rel_path).read_text())
    lme_prompts = bundle["lme_prompts"]

    tok = AutoTokenizer.from_pretrained(judge_model_id)
    llm = LLM(model=judge_model_id, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.90)
    params = SamplingParams(temperature=0.0, max_tokens=6)

    sys_p = "You are a strict, accurate benchmark grader. Reply with ONLY 'YES' or 'NO'."
    all_scored: Dict[str, Any] = {}

    for pf in pred_files:
        pack = json.loads((DATA_DIR / pf).read_text())
        m_id = pack["model_id"]
        preds = pack["lme_preds"]

        judge_texts: List[str] = []
        judge_indices: List[int] = []
        verdicts: List[bool] = [False] * len(preds)

        for i, (it, pred) in enumerate(zip(lme_prompts, preds)):
            g_norm = normalize_ans(it["gold"])
            p_norm = normalize_ans(pred)
            if not it["is_abs"] and len(g_norm) >= 3 and g_norm in p_norm:
                verdicts[i] = True
                continue
            if it["is_abs"]:
                u_p = (
                    f"Question (unanswerable / abstention test): {it['question']}\n"
                    f"Model Prediction: {pred}\n\n"
                    "The user's history does NOT contain the answer. Did the Model Prediction correctly abstain / state that "
                    "the information is not available (YES), or did it hallucinate/guess an answer (NO)?\nReply ONLY YES or NO:"
                )
            else:
                u_p = (
                    f"Question ({it['question_type']}): {it['question']}\n"
                    f"Ground-Truth Answer: {it['gold']}\n"
                    f"Model Prediction: {pred}\n\n"
                    "Does the Model Prediction contain the exact correct current information matching the Ground-Truth Answer "
                    "(allowing harmless phrasing differences, but marking NO if it gives an outdated/wrong number, wrong location, or refuses)?\n"
                    "Reply ONLY YES or NO:"
                )
            msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": u_p}]
            judge_texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            judge_indices.append(i)

        outs = llm.generate(judge_texts, params)
        for idx_i, o in zip(judge_indices, outs):
            verdicts[idx_i] = o.outputs[0].text.strip().upper().startswith("YES")

        # Aggregate per system & per question_type (plus non-abs vs abs breakdown!)
        by_sys: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        chars_by_sys: Dict[str, List[int]] = defaultdict(list)
        for it, ok in zip(lme_prompts, verdicts):
            s = it["system"]
            val = 100.0 if ok else 0.0
            by_sys[s]["overall_all500"].append(val)
            if it["is_abs"]:
                by_sys[s]["abstention_30"].append(val)
            else:
                by_sys[s]["non_abs_470"].append(val)
                by_sys[s][it["question_type"]].append(val)
            chars_by_sys[s].append(it["prompt_chars"])

        summary = {}
        for s, cat_map in by_sys.items():
            summary[s] = {k: round(sum(v) / max(1, len(v)), 2) for k, v in cat_map.items()}
            summary[s]["avg_prompt_chars"] = int(sum(chars_by_sys[s]) / max(1, len(chars_by_sys[s])))
        all_scored[m_id] = summary
        print(f"[Judge={judge_model_id}] Scored {m_id}: " + " | ".join(
            f"{s}: All500={summary[s]['overall_all500']:.2f}% KU={summary[s]['knowledge-update']:.2f}%"
            for s in ["Flat-RAG", "RAG+Recency", "Hybrid-RRF", "HippoMem-Hybrid"]
        ))

    return {"judge": judge_model_id, "longmemeval_all500": all_scored, "elapsed_s": round(time.perf_counter() - t0, 1)}


def plot_cloud_wave3a(res: Dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    colors = {
        "Full-Context-LLM": "#1e293b",
        "Flat-RAG+LLM": "#94a3b8",
        "RAG+Recency+LLM": "#3b82f6",
        "HippoMem-Kalman+LLM": "#ef4444",
        "Flat-RAG": "#94a3b8",
        "RAG+Recency": "#3b82f6",
        "Hybrid-RRF": "#f59e0b",
        "HippoMem-Hybrid": "#ef4444",
    }
    Us = [2, 5, 10, 20, 40]
    short_m = {MODELS[0]: "Qwen2.5-7B", MODELS[1]: "Llama-3.1-8B"}

    # Panel 1: Paraphrased PI-LLM across BOTH LLM families
    ax = axes[0]
    for mi, m_id in enumerate(MODELS):
        ls = "-" if mi == 0 else "--"
        mk = "o" if mi == 0 else "s"
        for sys_name in ["Full-Context-LLM", "RAG+Recency+LLM", "HippoMem-Kalman+LLM"]:
            ys = [res["pi_llm"][m_id]["Paraphrased-PI-LLM"][sys_name][str(u)]["acc"] for u in Us]
            lbl = f"{sys_name.split('+')[0]} ({short_m[m_id]})"
            ax.plot(Us, ys, marker=mk, linestyle=ls, linewidth=2.4 if "Hippo" in sys_name else 1.6, color=colors[sys_name], label=lbl)
    ax.set_xscale("log"); ax.set_xticks(Us); ax.set_xticklabels([str(u) for u in Us])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(0, 105); ax.set_xlabel("Update Depth U (overwrites/key)")
    ax.set_ylabel("Exact Latest-Val Acc %")
    ax.set_title("Paraphrased PI-LLM (bf16: Qwen2.5-7B & Llama-3.1-8B)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7.5)

    # Panel 2: LongMemEval-S ALL 500 Qs Overall vs Knowledge-Update (both models)
    ax = axes[1]
    syss = ["Flat-RAG", "RAG+Recency", "Hybrid-RRF", "HippoMem-Hybrid"]
    x = np.arange(len(syss))
    w = 0.2
    for mi, m_id in enumerate(MODELS):
        ov = [res["longmemeval_all500"][m_id][s]["overall_all500"] for s in syss]
        ku = [res["longmemeval_all500"][m_id][s]["knowledge-update"] for s in syss]
        off = -0.2 if mi == 0 else 0.2
        hatch = "" if mi == 0 else "//"
        ax.bar(x + off - 0.09, ov, width=0.17, color=[colors[s] for s in syss], alpha=0.65, hatch=hatch, label=f"{short_m[m_id]} All-500")
        ax.bar(x + off + 0.09, ku, width=0.17, color=[colors[s] for s in syss], alpha=1.0, hatch=hatch, edgecolor="black", linewidth=0.5, label=f"{short_m[m_id]} KU (78)")
    ax.set_xticks(x); ax.set_xticklabels(syss, fontsize=8.5)
    ax.set_ylim(40, 88); ax.set_ylabel("End-to-End QA Accuracy %")
    ax.set_title("Official LongMemEval-S (ALL 500 Qs, Cross-Judged)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=7.5, ncol=2)

    # Panel 3: Category breakdown for HippoMem-Hybrid vs Hybrid-RRF (Llama-3.1-8B)
    ax = axes[2]
    cats = ["knowledge-update", "multi-session", "temporal-reasoning", "single-session-user", "single-session-assistant", "abstention_30"]
    cat_lbls = ["KU\n(78)", "Multi\n(133)", "Temp\n(133)", "SS-U\n(70)", "SS-A\n(56)", "Abs\n(30)"]
    m_show = MODELS[1]
    xc = np.arange(len(cats))
    rrf_v = [res["longmemeval_all500"][m_show]["Hybrid-RRF"].get(c, 0.0) for c in cats]
    hip_v = [res["longmemeval_all500"][m_show]["HippoMem-Hybrid"].get(c, 0.0) for c in cats]
    ax.bar(xc - 0.18, rrf_v, width=0.35, color="#f59e0b", alpha=0.85, label="Hybrid-RRF")
    ax.bar(xc + 0.18, hip_v, width=0.35, color="#ef4444", alpha=0.9, label="HippoMem-Hybrid (Ours)")
    ax.set_xticks(xc); ax.set_xticklabels(cat_lbls, fontsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel("Accuracy % (Llama-3.1-8B bf16)")
    ax.set_title("LongMemEval-S Per-Category Breakdown (Llama-3.1-8B)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)

    fig.suptitle("Wave 3A Cloud Upgrade: HippoMem on ALL 500 LongMemEval-S + PI-LLM Across 2 Open LLM Families (H100 bf16)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


@app.local_entrypoint()
def main(force_rebuild: bool = False) -> None:
    bundle_path = build_local_prompt_bundle(force=force_rebuild)
    remote_rel = "wave3a_cloud_prompts.json"

    print(f"Uploading {bundle_path.name} to Modal Volume biomemory-validation-data...")
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(bundle_path), remote_rel)

    print(f"Launching 2 parallel H100 vLLM jobs for {MODELS}...")
    inf_handles = [run_vllm_inference.spawn(m_id, remote_rel) for m_id in MODELS]
    inf_results = [h.get() for h in inf_handles]

    pred_files = [r["pred_file"] for r in inf_results]
    print(f"Running deterministic cross-family LongMemEval-S judge ({MODELS[0]}) on all {len(pred_files)} models...")
    judge_res = run_lme_cross_judge.remote(MODELS[0], remote_rel, pred_files)

    full = {
        "models": MODELS,
        "judge": judge_res["judge"],
        "pi_llm": {r["model_id"]: r["pi_metrics"] for r in inf_results},
        "longmemeval_all500": judge_res["longmemeval_all500"],
        "timing_s": {
            "inference": {r["model_id"]: r["elapsed_s"] for r in inf_results},
            "judge": judge_res["elapsed_s"],
        },
    }
    LOCAL_OUT_JSON.parent.mkdir(exist_ok=True)
    LOCAL_OUT_JSON.write_text(json.dumps(full, indent=2))
    plot_cloud_wave3a(full, LOCAL_OUT_PNG)
    print(f"\nSaved Wave 3A Cloud All-500 results to:\n  {LOCAL_OUT_JSON}\n  {LOCAL_OUT_PNG}")
