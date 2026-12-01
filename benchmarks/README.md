# Paper Benchmarks & Reproduction Guide

This directory contains the exact JSON result logs (`results/`) and sanitized reproduction scripts (`scripts/`) for all five experimental tiers in:

> **Hippocampal Reconsolidation Memory: Defeating Proactive Interference Under Paraphrase Drift in External and Native Neural Language Models** (Ju-un (Julian) Park, 2026)

## Directory Layout

- `results/` — Exact multi-seed JSON metrics reported in Tables 1–5 of `paper/main.pdf`:
  - `wave2a_state_matched.json` — Tier 1 state-byte-matched associative benchmarks + Drift Phase Diagram (3 seeds)
  - `wave2b_real_text_pi.json` — Tier 2 zero-shot real-English paraphrases (`all-MiniLM-L6-v2`, 3 seeds)
  - `wave3a_stage1_longmemeval.json` — Tier 3 all-500 `LongMemEval-S` retrieval (`BAAI/bge-small-en-v1.5`)
  - `wave3a_cloud_all500_multillm.json` — Tier 3 all-500 `LongMemEval-S` + `PI-LLM` (`Qwen2.5-7B-Instruct` & `Meta-Llama-3.1-8B-Instruct`, `bf16` H100)
  - `option1a_mem0_pareto.json` — Tier 3 zero-LLM-write `HippoMem` vs. Mem0-style LLM-write Pareto (`Qwen2.5-7B-Instruct`, `bf16` H100)
  - `wave3b_hybrid_lm.json` — Tier 4A native 6-layer causal LM (`Token-PI-LM` + `enwik8`, 3 seeds)
  - `wave3b_cloud_64m.json` — Tier 4B 12-layer `64.4M` BPE LMs pretrained on `200M` FineWeb-Edu tokens (H100)
  - `option1b_event_chunk_64m.json` — Tier 4B strictly causal Biological Event-Boundary Segmentation on the `64.4M` FineWeb-Edu checkpoints (H100)
- `scripts/` — Sanitized scripts for local GPU/MPS and Modal H100 reproduction.

## Quick Local Reproduction

```bash
# Optional: set cache directory for datasets & HuggingFace models
export HIPPOMEM_CACHE_DIR="$HOME/.cache/hippomem"
export HF_HOME="$HIPPOMEM_CACHE_DIR/hf_cache"

# Tier 1: State-byte-matched associative proofs + Drift Phase Diagram (3 seeds)
python benchmarks/scripts/wave2a_state_matched.py --seeds 0 1 2

# Tier 2: Zero-shot real-English paraphrases (all-MiniLM-L6-v2, 3 seeds)
python benchmarks/scripts/wave2b_real_text_pi.py --seeds 0 1 2

# Tier 3 (Stage 1): All-500 LongMemEval-S retrieval (BAAI/bge-small-en-v1.5)
python benchmarks/scripts/wave3a_stage1_longmemeval.py

# Tier 4A: Native 6-layer hybrid causal LM (strict causality + 3-seed Token-PI-LM & enwik8)
python benchmarks/scripts/wave3b_hybrid_lm.py --seeds 0 1 2 --tpi-steps 450 --lm-steps 500
```

## Cloud H100 Reproduction (Modal)

```bash
pip install modal
modal setup

# Tier 3: All-500 LongMemEval-S + PI-LLM across Qwen2.5-7B-Instruct & Llama-3.1-8B-Instruct
modal run benchmarks/scripts/modal_wave3a_all500.py

# Tier 3: Zero-LLM-write HippoMem vs. Mem0-style LLM-write Pareto
modal run benchmarks/scripts/modal_wave3a_mem0_pareto.py

# Tier 4B: 64.4M FineWeb-Edu 200M-token pretraining + real-prose continual updates
modal run benchmarks/scripts/modal_wave3b_scale.py --mode smoke
modal run benchmarks/scripts/modal_wave3b_scale.py --mode full --pretrain-tokens 200000000

# Tier 4B: Event-Boundary Segmentation on cached 64.4M FineWeb-Edu checkpoints
modal run benchmarks/scripts/modal_wave3b_event_chunk.py --mode full --adapt-steps 750
```
