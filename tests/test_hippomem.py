"""Unit & integration tests for HippoMem (store, SQLite persistence, MCP stdio protocol, and PyTorch layer)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from hippomem import HashingEmbedder, HippoMem
from hippomem.mcp_server import HippoMemMCPServer
from hippomem.torch_layer import DGCA3HippoKalmanBlock, compute_causal_event_layout


def test_kalman_reconsolidation_and_sqlite_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "hippo.db"
    emb = HashingEmbedder(dim=256)
    mem = HippoMem(db_path=db_file, embedder=emb, theta_rec=0.35, cross_session_only=True)

    r1 = mem.add("Dr. Chen's clinic office is currently located in Boston.", session_id="s1", timestamp="2026-01-01")
    assert r1["action"] == "created"

    r2 = mem.add("Update: Dr. Chen's clinic office is now located in Seattle.", session_id="s2", timestamp="2026-02-01")
    assert r2["action"] == "reconsolidated"
    assert r2["slot_id"] == r1["slot_id"]
    assert r2["revision_count"] == 2

    # Unrelated fact should create a distinct attractor slot
    r3 = mem.add("Quarterly payroll budget approved for Q3.", session_id="s3", timestamp="2026-02-05")
    assert r3["action"] == "created"
    assert r3["slot_id"] != r1["slot_id"]

    st = mem.stats()
    assert st["total_episodes_ingested"] == 3
    assert st["active_attractors"] == 2
    assert st["reconsolidations"] == 1
    assert st["llm_write_calls"] == 0
    mem.close()

    # Reload from SQLite and verify exact persistence of current head + superseded audit trail!
    mem2 = HippoMem(db_path=db_file, embedder=emb, theta_rec=0.35, cross_session_only=True)
    hits = mem2.search("Where is Dr. Chen's clinic office located?", top_k=2)
    assert len(hits) == 2
    assert "Seattle" in hits[0]["text"]
    assert "[CURRENT MEMORY | 2026-02-01]" in hits[0]["text_for_llm"]
    assert "[SUPERSEDED PRIOR | 2026-01-01]" in hits[0]["text_for_llm"]

    hist = mem2.history(r1["slot_id"])
    assert hist is not None
    assert hist["revision_count"] == 2
    assert len(hist["superseded_history"]) == 1
    assert "Boston" in hist["superseded_history"][0]["text"]

    assert mem2.delete(r3["slot_id"]) is True
    assert mem2.stats()["active_attractors"] == 1
    mem2.close()


def test_namespace_isolation() -> None:
    mem = HippoMem(embedder=HashingEmbedder(dim=128), theta_rec=0.4)
    mem.add("Patient A prefers morning appointments.", session_id="s1", namespace="clinic_a")
    mem.add("Patient B prefers evening appointments.", session_id="s1", namespace="clinic_b")

    ha = mem.search("appointments", namespace="clinic_a")
    hb = mem.search("appointments", namespace="clinic_b")
    assert len(ha) == 1 and "Patient A" in ha[0]["text"]
    assert len(hb) == 1 and "Patient B" in hb[0]["text"]


def test_mcp_server_jsonrpc_protocol(tmp_path: Path) -> None:
    store = HippoMem(db_path=tmp_path / "mcp.db", embedder=HashingEmbedder(dim=128), theta_rec=0.35)
    srv = HippoMemMCPServer(store)

    init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None and init["result"]["serverInfo"]["name"] == "hippomem-mcp"

    listed = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in listed["result"]["tools"]}
    assert {"memory_add", "memory_search", "memory_history", "memory_delete", "memory_stats"} <= tool_names

    add1 = srv.handle_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "memory_add", "arguments": {"text": "Server port is 8080.", "session_id": "s1", "timestamp": "2026-01-01"}},
    })
    add1_body = json.loads(add1["result"]["content"][0]["text"])
    assert add1_body["action"] == "created"

    add2 = srv.handle_request({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "memory_add", "arguments": {"text": "Server port is now 9090.", "session_id": "s2", "timestamp": "2026-01-02"}},
    })
    add2_body = json.loads(add2["result"]["content"][0]["text"])
    assert add2_body["action"] == "reconsolidated"

    srch = srv.handle_request({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "memory_search", "arguments": {"query": "What is the server port?", "top_k": 2}},
    })
    srch_body = json.loads(srch["result"]["content"][0]["text"])
    assert "9090" in srch_body["formatted_context"]
    assert "SUPERSEDED PRIOR" in srch_body["formatted_context"]
    store.close()


def test_torch_dg_ca3_strict_causality_and_bptt_stability() -> None:
    torch.manual_seed(0)
    layer = DGCA3HippoKalmanBlock(d_model=64, n_heads=4, chunk_size=4, n_slots=16).eval()

    # 1. Fixed-stride strict causality check
    x1 = torch.randn(2, 32, 64)
    x2 = x1.clone()
    t_pert = 19
    x2[:, t_pert:] = torch.randn_like(x2[:, t_pert:])
    with torch.no_grad():
        o1 = layer(x1)
        o2 = layer(x2)
    assert (o1[:, :t_pert] - o2[:, :t_pert]).abs().max().item() < 1e-5

    # 2. Event-boundary strict causality check
    toks1 = np.random.default_rng(0).integers(1, 50, size=(2, 32))
    toks1[:, [7, 15, 23]] = 0  # boundary token = 0
    toks2 = toks1.copy()
    toks2[:, t_pert:] = (toks2[:, t_pert:] + 5) % 50
    ev1 = tuple(torch.from_numpy(a) if isinstance(a, np.ndarray) else a for a in compute_causal_event_layout(toks1, {0}, c_max=10))
    ev2 = tuple(torch.from_numpy(a) if isinstance(a, np.ndarray) else a for a in compute_causal_event_layout(toks2, {0}, c_max=10))
    with torch.no_grad():
        eo1 = layer(x1, event_layout=ev1)
        eo2 = layer(x2, event_layout=ev2)
    assert (eo1[:, :t_pert] - eo2[:, :t_pert]).abs().max().item() < 1e-5

    # 3. Long-horizon BPTT non-expansive gradient check (zero NaNs across T=256!)
    layer.train()
    x_long = torch.randn(2, 256, 64, requires_grad=True)
    y_long = layer(x_long)
    loss = y_long.pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(x_long.grad).all()
    for p in layer.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
