from __future__ import annotations

from typing import Any

from brain.rag import HybridRagStore


class MemorySearchTool:
    """Implements `search_memory` over HybridRagStore (FTS5 + sqlite-vec RRF)."""

    def __init__(self, rag_store: HybridRagStore) -> None:
        self.rag_store = rag_store

    def execute(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "Поисковый запрос пуст."}

        source_filter = str(args.get("source_filter") or "all")
        date_from = str(args.get("date_from") or "").strip() or None
        top_k = int(args.get("top_k") or 5)
        top_k = max(1, min(10, top_k))

        try:
            hits = self.rag_store.search(
                query=query,
                top_k=top_k,
                source_filter=source_filter,
                date_from=date_from,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        return {
            "ok": True,
            "query": query,
            "count": len(hits),
            "results": [
                {
                    "source_type": h.source_type,
                    "source_id": h.source_id,
                    "title": h.title,
                    "content": h.content,
                    "metadata": h.metadata,
                    "score": round(h.rrf_score, 5),
                }
                for h in hits
            ],
        }
