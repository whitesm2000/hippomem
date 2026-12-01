"""Zero-dependency stdio MCP (Model Context Protocol) server for HippoMem.

Exposes 5 tools over standard JSON-RPC 2.0 stdio transport:
  - memory_add     : Ingest an episode (reconsolidates stale facts in-place with 0 LLM write calls)
  - memory_search  : Hybrid Dense+BM25 RRF search returning [CURRENT] + [SUPERSEDED] memories
  - memory_history : Inspect full chronological supersession audit chain for a slot_id
  - memory_delete  : Remove an attractor slot by slot_id
  - memory_stats   : Inspect memory compression, reconsolidation count, and namespace stats

Usage:
  hippomem-mcp --db ~/.hippomem/memory.db --model BAAI/bge-small-en-v1.5
  hippomem-mcp --db ~/.hippomem/memory.db --embedder hashing   # instant zero-download mode
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from .store import HashingEmbedder, HippoMem, SentenceTransformerEmbedder


TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "memory_add",
        "description": (
            "Ingest an episodic fact or user update into HippoMem with zero LLM write calls. "
            "If the fact matches an existing memory above threshold, it reconsolidates in-place "
            "and archives the prior value in the [SUPERSEDED] audit chain."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The fact, episode, or turn text to remember."},
                "session_id": {"type": "string", "description": "Optional session identifier (prevents same-session false merges)."},
                "timestamp": {"type": "string", "description": "Optional ISO date/timestamp string."},
                "namespace": {"type": "string", "default": "default", "description": "Logical user/project partition."},
                "metadata": {"type": "object", "description": "Optional JSON metadata dictionary."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "memory_search",
        "description": (
            "Search HippoMem using Hybrid Dense + BM25 RRF retrieval. Returns top-k consolidated "
            "memories formatted with explicit [CURRENT MEMORY] and recent [SUPERSEDED PRIOR] history."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language search query."},
                "top_k": {"type": "integer", "default": 5, "description": "Maximum number of consolidated memories to return."},
                "namespace": {"type": "string", "default": "default", "description": "Logical user/project partition."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_history",
        "description": "Retrieve the complete chronological [CURRENT] + [SUPERSEDED] audit trail for a given slot_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slot_id": {"type": "string", "description": "Attractor slot_id returned by memory_add or memory_search."},
                "namespace": {"type": "string", "default": "default"},
            },
            "required": ["slot_id"],
        },
    },
    {
        "name": "memory_delete",
        "description": "Delete an attractor memory slot permanently by slot_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slot_id": {"type": "string"},
                "namespace": {"type": "string", "default": "default"},
            },
            "required": ["slot_id"],
        },
    },
    {
        "name": "memory_stats",
        "description": "Return episode count, active attractors, reconsolidations, and compression ratio for a namespace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string", "default": "default"},
            },
        },
    },
]


class HippoMemMCPServer:
    def __init__(self, store: HippoMem):
        self.store = store

    def dispatch_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        ns = str(args.get("namespace", "default"))
        if name == "memory_add":
            return self.store.add(
                str(args["text"]),
                session_id=str(args.get("session_id", "")),
                timestamp=str(args.get("timestamp", "")),
                namespace=ns,
                metadata=args.get("metadata"),
            )
        if name == "memory_search":
            hits = self.store.search(str(args["query"]), top_k=int(args.get("top_k", 5)), namespace=ns)
            return {
                "count": len(hits),
                "formatted_context": "\n\n".join(h["text_for_llm"] for h in hits),
                "hits": hits,
            }
        if name == "memory_history":
            hist = self.store.history(str(args["slot_id"]), namespace=ns)
            return hist if hist is not None else {"error": f"slot_id '{args['slot_id']}' not found in namespace '{ns}'"}
        if name == "memory_delete":
            return {"deleted": self.store.delete(str(args["slot_id"]), namespace=ns), "slot_id": args["slot_id"]}
        if name == "memory_stats":
            return self.store.stats(namespace=ns)
        raise ValueError(f"Unknown tool: {name}")

    def handle_request(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = req.get("method", "")
        req_id = req.get("id")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "hippomem-mcp", "version": "0.1.0"},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SCHEMA}}
        if method == "tools/call":
            t_name = params.get("name", "")
            t_args = params.get("arguments") or {}
            try:
                payload = self.dispatch_tool(t_name, t_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }
        if req_id is None:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
                continue
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="HippoMem stdio MCP server (zero-LLM-write reconsolidation memory).")
    ap.add_argument("--db", default="~/.hippomem/memory.db", help="Path to SQLite persistence file.")
    ap.add_argument("--embedder", choices=["sentence-transformer", "hashing"], default="sentence-transformer")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5", help="SentenceTransformer model id.")
    ap.add_argument("--theta-rec", type=float, default=0.78, help="CA3 attractor reconsolidation cosine threshold.")
    ap.add_argument("--allow-same-session-merge", action="store_true", help="Allow reconsolidation within the same session_id.")
    args = ap.parse_args(argv)

    if args.embedder == "hashing":
        emb = HashingEmbedder(dim=384)
    else:
        emb = SentenceTransformerEmbedder(model_name=args.model)

    import os
    db_expanded = os.path.expanduser(args.db)
    store = HippoMem(
        db_path=db_expanded,
        embedder=emb,
        theta_rec=args.theta_rec,
        cross_session_only=not args.allow_same_session_merge,
    )
    server = HippoMemMCPServer(store)
    try:
        server.serve_stdio()
    finally:
        store.close()


if __name__ == "__main__":
    main()
