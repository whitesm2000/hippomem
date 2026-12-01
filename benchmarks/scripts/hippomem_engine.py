"""HippoMem: Plug-in Hippocampal-JEPA Episodic Memory Engine (Kalman Labile Reconsolidation + Provenance).

Drop-in episodic memory layer for LLM agents implementing the exact biological principles validated
in BioMemoryLab Waves 1-2:
  1. CA3 Attractor Recall: incoming episode embeddings query active attractor prototypes in cosine space.
  2. Bayesian Kalman Prototype Consolidation: matched attractors refine their prototype centroid with
     precision-weighted step eta = max(eta_min, 1 / (N + 1)), denoising paraphrased references over time.
  3. Labile Reconsolidation with Provenance Chain: when a newer session updates a matched attractor
     (sim >= theta_rec), the newer episode supersedes the old active_head in place while demoting the
     superseded episode into an explicit chronological `prior_chain`.
     - On `knowledge-update` / `PI-LLM`: eliminates stale ghosts at Rank 1 and explicitly labels
       [CURRENT STATE] vs [SUPERSEDED PRIOR] for the LLM reader.
     - On `multi-session` / `temporal-reasoning`: delivers the full chronological evolution chain
       inside a SINGLE top-K memory slot instead of fragmenting evidence across separate chunks!

Also includes clean, apples-to-apples baseline memory stores:
  - FlatRAG       : Dense cosine similarity over all turns
  - RAGRecency    : Dense cosine + linear chronological recency bonus
  - BM25Store     : Sparse BM25Okapi lexical store
  - HybridRRF     : Reciprocal Rank Fusion (Dense + BM25) — strong production RAG baseline
  - SlidingWindow : Last-K turns baseline
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_bm25(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class Episode:
    idx: int
    session_id: str
    date: str
    text: str
    emb: np.ndarray  # unit-normalized 1D float32 vector


@dataclass
class AttractorTrace:
    attr_id: int
    prototype: np.ndarray          # Kalman-consolidated unit centroid
    count: int                     # number of consolidated episodes
    active_head: Episode           # latest superseding episode
    prior_chain: List[Episode] = field(default_factory=list)  # chronological superseded episodes

    @property
    def all_session_ids(self) -> List[str]:
        # Strictly matches the exact episodes rendered by format_for_llm() (at most 2 superseded priors + active head)
        sids = [ep.session_id for ep in self.prior_chain[-2:]]
        sids.append(self.active_head.session_id)
        return sids

    def format_for_llm(self, max_chars_per_ep: int = 900) -> str:
        """Render attractor trace cleanly for an LLM reader with explicit CURRENT vs SUPERSEDED tags."""
        cur = self.active_head
        cur_txt = cur.text[:max_chars_per_ep]
        if not self.prior_chain:
            return f"[Session {cur.date}]\n{cur_txt}"
        lines = [
            f"[CONSOLIDATED MEMORY — LATEST UPDATE {cur.date} (supersedes {len(self.prior_chain)} earlier record(s))]",
            f"CURRENT ({cur.date}): {cur_txt}",
        ]
        # Include up to 2 most recent superseded priors for temporal-reasoning / multi-session context
        for p in self.prior_chain[-2:]:
            lines.append(f"SUPERSEDED PRIOR ({p.date}): {p.text[:max_chars_per_ep // 2]}")
        return "\n".join(lines)


class BaseMemoryStore:
    def ingest_all(self, episodes: Sequence[Episode]) -> None:
        raise NotImplementedError

    def retrieve(self, query_text: str, query_emb: np.ndarray, top_k: int = 5) -> List[Dict]:
        """Returns ranked list of dicts: {'primary_sid', 'all_sids', 'score', 'text_for_llm', 'is_consolidated'}."""
        raise NotImplementedError


class FlatRAGStore(BaseMemoryStore):
    def __init__(self, recency_weight: float = 0.0):
        self.recency_weight = recency_weight
        self.episodes: List[Episode] = []
        self.mat: Optional[np.ndarray] = None

    def ingest_all(self, episodes: Sequence[Episode]) -> None:
        self.episodes = list(episodes)
        self.mat = np.stack([e.emb for e in self.episodes], axis=0) if self.episodes else None

    def retrieve(self, query_text: str, query_emb: np.ndarray, top_k: int = 5) -> List[Dict]:
        if not self.episodes or self.mat is None:
            return []
        sims = self.mat @ query_emb
        if self.recency_weight > 0.0:
            n = len(self.episodes)
            rec = np.linspace(0.0, 1.0, n, dtype=np.float32)
            sims = sims + self.recency_weight * rec
        top_idx = np.argsort(-sims)[:top_k]
        out = []
        for i in top_idx:
            ep = self.episodes[int(i)]
            out.append({
                "primary_sid": ep.session_id,
                "all_sids": [ep.session_id],
                "score": float(sims[int(i)]),
                "text_for_llm": f"[Session {ep.date}]\n{ep.text[:900]}",
                "is_consolidated": False,
            })
        return out


class BM25Store(BaseMemoryStore):
    def __init__(self):
        self.episodes: List[Episode] = []
        self.bm25: Optional[BM25Okapi] = None

    def ingest_all(self, episodes: Sequence[Episode]) -> None:
        self.episodes = list(episodes)
        corpus = [tokenize_bm25(e.text) or ["empty"] for e in self.episodes]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def retrieve(self, query_text: str, query_emb: np.ndarray, top_k: int = 5) -> List[Dict]:
        if not self.episodes or self.bm25 is None:
            return []
        scores = np.asarray(self.bm25.get_scores(tokenize_bm25(query_text)), dtype=np.float32)
        top_idx = np.argsort(-scores)[:top_k]
        out = []
        for i in top_idx:
            ep = self.episodes[int(i)]
            out.append({
                "primary_sid": ep.session_id,
                "all_sids": [ep.session_id],
                "score": float(scores[int(i)]),
                "text_for_llm": f"[Session {ep.date}]\n{ep.text[:900]}",
                "is_consolidated": False,
            })
        return out


class HybridRRFStore(BaseMemoryStore):
    """Production Hybrid RAG: Reciprocal Rank Fusion of Dense Cosine + BM25 (k=60)."""

    def __init__(self, rrf_k: int = 60, recency_weight: float = 0.0):
        self.rrf_k = rrf_k
        self.recency_weight = recency_weight
        self.episodes: List[Episode] = []
        self.mat: Optional[np.ndarray] = None
        self.bm25: Optional[BM25Okapi] = None

    def ingest_all(self, episodes: Sequence[Episode]) -> None:
        self.episodes = list(episodes)
        self.mat = np.stack([e.emb for e in self.episodes], axis=0) if self.episodes else None
        corpus = [tokenize_bm25(e.text) or ["empty"] for e in self.episodes]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def retrieve(self, query_text: str, query_emb: np.ndarray, top_k: int = 5) -> List[Dict]:
        if not self.episodes or self.mat is None or self.bm25 is None:
            return []
        n = len(self.episodes)
        d_scores = self.mat @ query_emb
        b_scores = np.asarray(self.bm25.get_scores(tokenize_bm25(query_text)), dtype=np.float32)

        d_ranks = np.empty(n, dtype=np.int64)
        d_ranks[np.argsort(-d_scores)] = np.arange(1, n + 1)
        b_ranks = np.empty(n, dtype=np.int64)
        b_ranks[np.argsort(-b_scores)] = np.arange(1, n + 1)

        rrf = (1.0 / (self.rrf_k + d_ranks)) + (1.0 / (self.rrf_k + b_ranks))
        if self.recency_weight > 0.0:
            rrf = rrf + self.recency_weight * np.linspace(0.0, 1.0, n, dtype=np.float32)

        top_idx = np.argsort(-rrf)[:top_k]
        out = []
        for i in top_idx:
            ep = self.episodes[int(i)]
            out.append({
                "primary_sid": ep.session_id,
                "all_sids": [ep.session_id],
                "score": float(rrf[int(i)]),
                "text_for_llm": f"[Session {ep.date}]\n{ep.text[:900]}",
                "is_consolidated": False,
            })
        return out


class HippoMemStore(BaseMemoryStore):
    """HippoMem: CA3 Attractor-Targeted Kalman Labile Reconsolidation + Provenance Chain.

    Parameters:
      theta_rec    : Cosine similarity threshold to trigger cross-session attractor reconsolidation.
      eta_min      : Minimum Kalman prototype learning rate floor (1/(N+1) clamped below by eta_min).
      use_bm25_rrf : If False -> pure dense (apples-to-apples vs FlatRAG);
                     If True  -> Hybrid RRF over consolidated attractors (apples-to-apples vs HybridRRF).
      cross_session_only : Only reconsolidate episodes across DIFFERENT sessions (preserves within-session
                           distinct facts while consolidating cross-session state updates cleanly).
      consolidation_boost: Small recall boost for reconsolidated (repeatedly updated) attractors reflecting
                           higher biological trace stability / rehearsal strength.
    """

    def __init__(
        self,
        theta_rec: float = 0.74,
        eta_min: float = 0.10,
        use_bm25_rrf: bool = False,
        cross_session_only: bool = True,
        consolidation_boost: float = 0.02,
        rrf_k: int = 60,
    ):
        self.theta_rec = theta_rec
        self.eta_min = eta_min
        self.use_bm25_rrf = use_bm25_rrf
        self.cross_session_only = cross_session_only
        self.consolidation_boost = consolidation_boost
        self.rrf_k = rrf_k

        self.attractors: List[AttractorTrace] = []
        self.proto_mat: Optional[np.ndarray] = None
        self.head_mat: Optional[np.ndarray] = None
        self.bm25: Optional[BM25Okapi] = None
        self.n_reconsolidations: int = 0

    def ingest_all(self, episodes: Sequence[Episode]) -> None:
        """Strictly causal chronological ingestion with online CA3 recall & Kalman reconsolidation."""
        self.attractors = []
        self.n_reconsolidations = 0
        proto_list: List[np.ndarray] = []

        for ep in episodes:
            matched_idx = -1
            if proto_list:
                P = np.stack(proto_list, axis=0)
                sims = P @ ep.emb
                if self.cross_session_only:
                    # Only match attractors whose latest head is from an EARLIER session
                    for j, att in enumerate(self.attractors):
                        if att.active_head.session_id == ep.session_id:
                            sims[j] = -2.0
                best_j = int(np.argmax(sims))
                if float(sims[best_j]) >= self.theta_rec:
                    matched_idx = best_j

            if matched_idx >= 0:
                att = self.attractors[matched_idx]
                # 1. Bayesian Kalman Prototype Consolidation: eta = max(eta_min, 1 / (N + 1))
                eta = max(self.eta_min, 1.0 / float(att.count + 1))
                new_proto = (1.0 - eta) * att.prototype + eta * ep.emb
                new_proto /= (float(np.linalg.norm(new_proto)) + 1e-8)
                att.prototype = new_proto.astype(np.float32)
                att.count += 1
                # 2. Labile Superseding: demote old active_head to chronological prior_chain, promote new ep!
                att.prior_chain.append(att.active_head)
                att.active_head = ep
                proto_list[matched_idx] = att.prototype
                self.n_reconsolidations += 1
            else:
                att = AttractorTrace(
                    attr_id=len(self.attractors),
                    prototype=ep.emb.copy(),
                    count=1,
                    active_head=ep,
                )
                self.attractors.append(att)
                proto_list.append(att.prototype)

        if self.attractors:
            self.proto_mat = np.stack([a.prototype for a in self.attractors], axis=0)
            self.head_mat = np.stack([a.active_head.emb for a in self.attractors], axis=0)
            if self.use_bm25_rrf:
                # Index active_head + prior_chain tokens together so lexical queries hit the consolidated trace!
                corpus = []
                for a in self.attractors:
                    full_txt = a.active_head.text + " " + " ".join(p.text for p in a.prior_chain[-2:])
                    corpus.append(tokenize_bm25(full_txt) or ["empty"])
                self.bm25 = BM25Okapi(corpus)
        else:
            self.proto_mat = None
            self.head_mat = None
            self.bm25 = None

    def retrieve(self, query_text: str, query_emb: np.ndarray, top_k: int = 5) -> List[Dict]:
        if not self.attractors or self.proto_mat is None or self.head_mat is None:
            return []
        n = len(self.attractors)
        # Dual-view CA3 readout: max/blend of Kalman-denoised prototype + active latest head
        s_proto = self.proto_mat @ query_emb
        s_head = self.head_mat @ query_emb
        d_scores = 0.65 * s_proto + 0.35 * np.maximum(s_proto, s_head)
        # Mild rehearsal strength bonus for reconsolidated attractors
        rehearsal = np.asarray([min(2, a.count - 1) for a in self.attractors], dtype=np.float32)
        d_scores = d_scores + self.consolidation_boost * rehearsal

        if self.use_bm25_rrf and self.bm25 is not None:
            b_scores = np.asarray(self.bm25.get_scores(tokenize_bm25(query_text)), dtype=np.float32)
            d_ranks = np.empty(n, dtype=np.int64)
            d_ranks[np.argsort(-d_scores)] = np.arange(1, n + 1)
            b_ranks = np.empty(n, dtype=np.int64)
            b_ranks[np.argsort(-b_scores)] = np.arange(1, n + 1)
            final_scores = (1.0 / (self.rrf_k + d_ranks)) + (1.0 / (self.rrf_k + b_ranks))
        else:
            final_scores = d_scores

        top_idx = np.argsort(-final_scores)[:top_k]
        out = []
        for i in top_idx:
            att = self.attractors[int(i)]
            out.append({
                "primary_sid": att.active_head.session_id,
                "all_sids": att.all_session_ids,
                "score": float(final_scores[int(i)]),
                "text_for_llm": att.format_for_llm(),
                "is_consolidated": att.count > 1,
                "count": att.count,
            })
        return out
