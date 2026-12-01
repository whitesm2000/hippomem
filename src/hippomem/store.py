"""Core HippoMem engine: Zero-LLM-Write CA3 Kalman Attractor Reconsolidation with SQLite Persistence.

Key properties:
  - Zero LLM write calls at ingestion (< 0.1 ms vector math per episode).
  - In-place supersession of stale facts when an incoming episode matches an existing attractor
    above cosine threshold `theta_rec`.
  - Precision-weighted Kalman centroid tracking: eta = max(eta_min, 1 / (N + 1)), L2-normalized.
  - Explicit bounded `[CURRENT]` + `[SUPERSEDED]` audit trail (full history persisted in SQLite).
  - Hybrid dense + BM25 Reciprocal Rank Fusion (RRF) retrieval with namespace isolation.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union

import numpy as np

try:
    from rank_bm25 import BM25Okapi as _BM25Okapi
except ImportError:  # pragma: no cover - lightweight pure-Python fallback included
    _BM25Okapi = None


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32)
    if v.ndim == 1:
        n = float(np.linalg.norm(v))
        return v / max(n, 1e-8)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


class Embedder(Protocol):
    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray: ...


class HashingEmbedder:
    """Zero-dependency deterministic character+word n-gram hashing embedder (for offline tests/demos)."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            toks = _tokenize(txt)
            # Combine unigrams and bigrams for realistic phrase overlap
            feats = list(toks) + [f"{toks[j]}_{toks[j+1]}" for j in range(len(toks) - 1)]
            for f in feats:
                h = int(hashlib.blake2b(f.encode("utf-8"), digest_size=8).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
                out[i, idx] += sign
        return _l2_normalize(out)


class SentenceTransformerEmbedder:
    """Production local dense embedder backed by sentence-transformers (default: BAAI/bge-small-en-v1.5)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: Optional[str] = None,
        query_prefix: Optional[str] = None,
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        if query_prefix is None and "bge-" in model_name.lower():
            self.query_prefix = "Represent this sentence for searching relevant passages: "
        else:
            self.query_prefix = query_prefix or ""

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        inp = [f"{self.query_prefix}{t}" for t in texts] if (is_query and self.query_prefix) else list(texts)
        vecs = self.model.encode(inp, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


class _CallableEmbedder:
    def __init__(self, fn: Callable[[Sequence[str]], np.ndarray]):
        self.fn = fn

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        return _l2_normalize(np.asarray(self.fn(texts), dtype=np.float32))


def _simple_bm25_scores(docs: List[List[str]], query: List[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    if _BM25Okapi is not None and docs and any(docs):
        return np.asarray(_BM25Okapi(docs).get_scores(query), dtype=np.float32)
    N = len(docs)
    if N == 0 or not query:
        return np.zeros(N, dtype=np.float32)
    avgdl = sum(len(d) for d in docs) / max(1, N)
    df: Dict[str, int] = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    scores = np.zeros(N, dtype=np.float32)
    for i, d in enumerate(docs):
        dl = len(d)
        if dl == 0:
            continue
        tf_map: Dict[str, int] = {}
        for w in d:
            tf_map[w] = tf_map.get(w, 0) + 1
        s = 0.0
        for q in query:
            tf = tf_map.get(q, 0)
            if tf == 0:
                continue
            n_q = df.get(q, 0)
            idf = math.log((N - n_q + 0.5) / (n_q + 0.5) + 1.0)
            s += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(1e-6, avgdl)))
        scores[i] = s
    return scores


@dataclass
class PriorRevision:
    timestamp: str
    session_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AttractorSlot:
    slot_id: str
    namespace: str
    text: str
    timestamp: str
    session_id: str
    centroid: np.ndarray
    revision_count: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)
    prior_chain: List[PriorRevision] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)

    def format_for_llm(self, max_priors: int = 2) -> str:
        header = f"[CURRENT MEMORY | {self.timestamp}]" if self.timestamp else "[CURRENT MEMORY]"
        lines = [f"{header} {self.text}"]
        for pr in self.prior_chain[-max_priors:] if max_priors > 0 else []:
            p_hdr = f"  [SUPERSEDED PRIOR | {pr.timestamp}]" if pr.timestamp else "  [SUPERSEDED PRIOR]"
            lines.append(f"{p_hdr} {pr.text}")
        return "\n".join(lines)

    def to_public_dict(self, max_priors: int = 2) -> Dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "namespace": self.namespace,
            "text": self.text,
            "timestamp": self.timestamp,
            "session_id": self.session_id,
            "revision_count": self.revision_count,
            "metadata": self.metadata,
            "prior_count": len(self.prior_chain),
            "recent_priors": [
                {"timestamp": p.timestamp, "session_id": p.session_id, "text": p.text}
                for p in (self.prior_chain[-max_priors:] if max_priors > 0 else [])
            ],
            "text_for_llm": self.format_for_llm(max_priors=max_priors),
        }


class HippoMem:
    """Zero-LLM-write hippocampal reconsolidation memory store (in-memory or SQLite-backed)."""

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        embedder: Optional[Union[Embedder, Callable[[Sequence[str]], np.ndarray]]] = None,
        theta_rec: float = 0.78,
        eta_min: float = 0.08,
        cross_session_only: bool = True,
        use_bm25_rrf: bool = True,
        rrf_k: int = 60,
        consolidation_boost: float = 0.02,
        max_priors_in_prompt: int = 2,
    ):
        self.theta_rec = float(theta_rec)
        self.eta_min = float(eta_min)
        self.cross_session_only = bool(cross_session_only)
        self.use_bm25_rrf = bool(use_bm25_rrf)
        self.rrf_k = int(rrf_k)
        self.consolidation_boost = float(consolidation_boost)
        self.max_priors_in_prompt = int(max_priors_in_prompt)

        if embedder is None:
            self.embedder: Embedder = HashingEmbedder(dim=384)
        elif callable(embedder) and not hasattr(embedder, "encode"):
            self.embedder = _CallableEmbedder(embedder)
        else:
            self.embedder = embedder  # type: ignore[assignment]

        self._db_path = Path(db_path) if db_path is not None else None
        self._conn: Optional[sqlite3.Connection] = None
        self._slots: Dict[str, List[AttractorSlot]] = {}
        self._total_ingested: Dict[str, int] = {}

        if self._db_path is not None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
            self._init_db()
            self._load_all_from_db()

    def _init_db(self) -> None:
        assert self._conn is not None
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS attractors (
                slot_id TEXT PRIMARY KEY,
                namespace TEXT NOT NULL,
                text TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                session_id TEXT NOT NULL,
                centroid BLOB NOT NULL,
                centroid_dim INTEGER NOT NULL,
                revision_count INTEGER NOT NULL,
                metadata_json TEXT NOT NULL,
                prior_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_attractors_ns ON attractors(namespace);
            CREATE TABLE IF NOT EXISTS ns_stats (
                namespace TEXT PRIMARY KEY,
                total_ingested INTEGER NOT NULL
            );
            """
        )
        self._conn.commit()

    def _load_all_from_db(self) -> None:
        assert self._conn is not None
        cur = self._conn.execute(
            "SELECT slot_id, namespace, text, timestamp, session_id, centroid, centroid_dim, "
            "revision_count, metadata_json, prior_json, updated_at FROM attractors ORDER BY updated_at ASC"
        )
        for row in cur.fetchall():
            slot_id, ns, text, ts, sid, blob, dim, rev_cnt, meta_j, prior_j, upd_at = row
            vec = np.frombuffer(blob, dtype=np.float32).copy()
            assert vec.shape[0] == dim
            priors = [
                PriorRevision(
                    timestamp=p.get("timestamp", ""),
                    session_id=p.get("session_id", ""),
                    text=p.get("text", ""),
                    metadata=p.get("metadata", {}),
                )
                for p in json.loads(prior_j)
            ]
            slot = AttractorSlot(
                slot_id=slot_id,
                namespace=ns,
                text=text,
                timestamp=ts,
                session_id=sid,
                centroid=vec,
                revision_count=int(rev_cnt),
                metadata=json.loads(meta_j),
                prior_chain=priors,
                updated_at=float(upd_at),
            )
            self._slots.setdefault(ns, []).append(slot)
        for ns, cnt in self._conn.execute("SELECT namespace, total_ingested FROM ns_stats").fetchall():
            self._total_ingested[ns] = int(cnt)

    def _persist_slot(self, slot: AttractorSlot) -> None:
        if self._conn is None:
            return
        priors_ser = json.dumps(
            [{"timestamp": p.timestamp, "session_id": p.session_id, "text": p.text, "metadata": p.metadata} for p in slot.prior_chain]
        )
        self._conn.execute(
            """
            INSERT INTO attractors (
                slot_id, namespace, text, timestamp, session_id, centroid, centroid_dim,
                revision_count, metadata_json, prior_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(slot_id) DO UPDATE SET
                text=excluded.text,
                timestamp=excluded.timestamp,
                session_id=excluded.session_id,
                centroid=excluded.centroid,
                centroid_dim=excluded.centroid_dim,
                revision_count=excluded.revision_count,
                metadata_json=excluded.metadata_json,
                prior_json=excluded.prior_json,
                updated_at=excluded.updated_at
            """,
            (
                slot.slot_id,
                slot.namespace,
                slot.text,
                slot.timestamp,
                slot.session_id,
                slot.centroid.astype(np.float32).tobytes(),
                int(slot.centroid.shape[0]),
                int(slot.revision_count),
                json.dumps(slot.metadata),
                priors_ser,
                float(slot.updated_at),
            ),
        )
        self._conn.execute(
            "INSERT INTO ns_stats (namespace, total_ingested) VALUES (?, ?) "
            "ON CONFLICT(namespace) DO UPDATE SET total_ingested=excluded.total_ingested",
            (slot.namespace, int(self._total_ingested.get(slot.namespace, 0))),
        )
        self._conn.commit()

    def add(
        self,
        text: str,
        *,
        session_id: str = "",
        timestamp: str = "",
        namespace: str = "default",
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Ingest one episode via CA3 Attractor-Targeted Kalman Labile Reconsolidation (zero LLM calls)."""
        vec = _l2_normalize(embedding) if embedding is not None else _l2_normalize(self.embedder.encode([text], is_query=False)[0])
        ns_slots = self._slots.setdefault(namespace, [])
        self._total_ingested[namespace] = self._total_ingested.get(namespace, 0) + 1
        meta = dict(metadata or {})

        best_idx = -1
        best_sim = -1.0
        if ns_slots:
            K = np.stack([s.centroid for s in ns_slots], axis=0)
            sims = K @ vec
            if self.cross_session_only and session_id:
                for i, sl in enumerate(ns_slots):
                    if sl.session_id and sl.session_id == session_id:
                        sims[i] = -2.0
            cand = int(np.argmax(sims))
            if float(sims[cand]) >= self.theta_rec:
                best_idx = cand
                best_sim = float(sims[cand])

        if best_idx >= 0:
            sl = ns_slots[best_idx]
            sl.prior_chain.append(
                PriorRevision(timestamp=sl.timestamp, session_id=sl.session_id, text=sl.text, metadata=sl.metadata)
            )
            sl.text = text
            sl.timestamp = timestamp
            sl.session_id = session_id
            sl.metadata = meta
            sl.revision_count += 1
            eta = max(self.eta_min, 1.0 / (sl.revision_count + 1.0))
            sl.centroid = _l2_normalize((1.0 - eta) * sl.centroid + eta * vec)
            sl.updated_at = time.time()
            self._persist_slot(sl)
            return {
                "action": "reconsolidated",
                "slot_id": sl.slot_id,
                "similarity": round(best_sim, 4),
                "revision_count": sl.revision_count,
            }

        slot = AttractorSlot(
            slot_id=uuid.uuid4().hex[:12],
            namespace=namespace,
            text=text,
            timestamp=timestamp,
            session_id=session_id,
            centroid=vec,
            revision_count=1,
            metadata=meta,
        )
        ns_slots.append(slot)
        self._persist_slot(slot)
        return {
            "action": "created",
            "slot_id": slot.slot_id,
            "similarity": round(best_sim, 4) if best_sim > -1.0 else 0.0,
            "revision_count": 1,
        }

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        namespace: str = "default",
        query_embedding: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k consolidated attractors using Dense or Hybrid Dense+BM25 RRF."""
        ns_slots = self._slots.get(namespace, [])
        if not ns_slots:
            return []
        q_vec = _l2_normalize(query_embedding) if query_embedding is not None else _l2_normalize(self.embedder.encode([query], is_query=True)[0])
        K = np.stack([s.centroid for s in ns_slots], axis=0)
        d_scores = K @ q_vec

        if not self.use_bm25_rrf:
            boost = np.array([self.consolidation_boost * math.log1p(s.revision_count - 1) for s in ns_slots], dtype=np.float32)
            final = d_scores + boost
        else:
            docs = [
                _tokenize(s.text + " " + " ".join(p.text for p in s.prior_chain[-self.max_priors_in_prompt:]))
                for s in ns_slots
            ]
            b_scores = _simple_bm25_scores(docs, _tokenize(query))
            rrf = np.zeros(len(ns_slots), dtype=np.float32)
            for rank, idx in enumerate(np.argsort(-d_scores)):
                rrf[int(idx)] += 1.0 / (self.rrf_k + rank + 1.0)
            for rank, idx in enumerate(np.argsort(-b_scores)):
                rrf[int(idx)] += 1.0 / (self.rrf_k + rank + 1.0)
            boost = np.array([self.consolidation_boost * 0.01 * math.log1p(s.revision_count - 1) for s in ns_slots], dtype=np.float32)
            final = rrf + boost

        top_ids = np.argsort(-final)[:top_k]
        results = []
        for idx in top_ids:
            sl = ns_slots[int(idx)]
            rec = sl.to_public_dict(max_priors=self.max_priors_in_prompt)
            rec["score"] = round(float(final[int(idx)]), 5)
            rec["dense_similarity"] = round(float(d_scores[int(idx)]), 4)
            results.append(rec)
        return results

    def history(self, slot_id: str, *, namespace: str = "default") -> Optional[Dict[str, Any]]:
        """Inspect the complete chronological supersession audit chain for one attractor."""
        for sl in self._slots.get(namespace, []):
            if sl.slot_id == slot_id:
                return {
                    "slot_id": sl.slot_id,
                    "namespace": sl.namespace,
                    "current": {"timestamp": sl.timestamp, "session_id": sl.session_id, "text": sl.text, "metadata": sl.metadata},
                    "revision_count": sl.revision_count,
                    "superseded_history": [
                        {"timestamp": p.timestamp, "session_id": p.session_id, "text": p.text, "metadata": p.metadata}
                        for p in sl.prior_chain
                    ],
                }
        return None

    def delete(self, slot_id: str, *, namespace: str = "default") -> bool:
        ns_slots = self._slots.get(namespace, [])
        for i, sl in enumerate(ns_slots):
            if sl.slot_id == slot_id:
                ns_slots.pop(i)
                if self._conn is not None:
                    self._conn.execute("DELETE FROM attractors WHERE slot_id=? AND namespace=?", (slot_id, namespace))
                    self._conn.commit()
                return True
        return False

    def stats(self, *, namespace: str = "default") -> Dict[str, Any]:
        ns_slots = self._slots.get(namespace, [])
        ing = self._total_ingested.get(namespace, 0)
        recons = sum(max(0, s.revision_count - 1) for s in ns_slots)
        return {
            "namespace": namespace,
            "total_episodes_ingested": ing,
            "active_attractors": len(ns_slots),
            "reconsolidations": recons,
            "compression_ratio": round(len(ns_slots) / max(1, ing), 4) if ing > 0 else 1.0,
            "llm_write_calls": 0,
            "theta_rec": self.theta_rec,
            "persistent": self._db_path is not None,
        }

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
