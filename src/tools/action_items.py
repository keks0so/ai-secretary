from __future__ import annotations

import re
from typing import Any

from brain.rag import HybridRagStore
from storage.repositories import ActionItemRecord, StorageRepository

_TOKEN_RE = re.compile(r"[^\W_]{3,}", flags=re.UNICODE)


def _match_open_tasks_by_title(
    open_items: list[ActionItemRecord],
    query: str,
) -> list[ActionItemRecord]:
    """Match open tasks by normalized substring or token-stem overlap."""
    norm_q = query.strip().lower().replace("ё", "е")
    if not norm_q:
        return []

    # 1. Direct substring match first
    direct = [item for item in open_items if norm_q in item.title.lower().replace("ё", "е")]
    if direct:
        return direct

    # 2. Token-prefix overlap (handles Russian inflections like "спикерфон" / "спикерфону")
    q_tokens = [tok[:5] for tok in _TOKEN_RE.findall(norm_q)]
    if not q_tokens:
        return []

    scored: list[tuple[int, ActionItemRecord]] = []
    for item in open_items:
        haystack = f"{item.title} {item.assignee or ''}".lower().replace("ё", "е")
        hits = sum(1 for tok in q_tokens if tok in haystack)
        if hits > 0:
            scored.append((hits, item))

    if not scored:
        return []
    scored.sort(key=lambda pair: pair[0], reverse=True)
    best_score = scored[0][0]
    return [item for score, item in scored if score == best_score]


class ActionItemsTool:
    """Create, list, and complete action items with automatic RAG indexing."""

    def __init__(
        self,
        repository: StorageRepository,
        *,
        rag_store: HybridRagStore | None = None,
    ) -> None:
        self.repo = repository
        self.rag_store = rag_store

    def index_action_item(self, item: ActionItemRecord) -> None:
        if self.rag_store is None:
            return
        self.rag_store.delete_source_chunks("action_item", item.id)
        details: list[str] = [item.title]
        if item.assignee:
            details.append(f"Ответственный: {item.assignee}")
        if item.due_date:
            details.append(f"Срок: {item.due_date}")
        if item.source_quote:
            details.append(f"Цитата: {item.source_quote}")
        self.rag_store.index_chunk(
            source_type="action_item",
            source_id=item.id,
            title=item.title,
            content=". ".join(details),
            metadata={
                "date": (item.due_date or item.created_at)[:10],
                "assignee": item.assignee,
                "status": item.status,
                "priority": item.priority,
            },
        )

    def execute(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "")

        if action == "create":
            title = str(args.get("title") or "").strip()
            if not title:
                return {"ok": False, "error": "Для создания задачи нужно указать title."}
            item = self.repo.create_action_item(
                title=title,
                assignee=str(args.get("assignee") or "").strip() or None,
                due_date=str(args.get("due_date") or "").strip() or None,
                priority=str(args.get("priority") or "medium"),
            )
            self.index_action_item(item)
            return {
                "ok": True,
                "task_id": item.id,
                "title": item.title,
                "assignee": item.assignee,
                "due_date": item.due_date,
                "status": item.status,
            }

        if action == "list_open":
            items = self.repo.list_action_items(status="open", limit=20)
            return {
                "ok": True,
                "count": len(items),
                "tasks": [
                    {
                        "task_id": i.id,
                        "title": i.title,
                        "assignee": i.assignee,
                        "due_date": i.due_date,
                        "priority": i.priority,
                    }
                    for i in items
                ],
            }

        if action == "complete":
            task_id = str(args.get("task_id") or "").strip()
            title_query = str(args.get("title") or "").strip()

            updated: ActionItemRecord | None = None
            if task_id:
                updated = self.repo.update_action_item_status(task_id, "done")

            # Fallback: resolve open task by title (or non-UUID text passed in task_id)
            if updated is None:
                lookup_query = title_query or task_id
                if not lookup_query:
                    return {
                        "ok": False,
                        "error": "Укажите название задачи или task_id для завершения.",
                    }
                open_items = self.repo.list_action_items(status="open", limit=50)
                matches = _match_open_tasks_by_title(open_items, lookup_query)
                if len(matches) == 1:
                    updated = self.repo.update_action_item_status(matches[0].id, "done")
                elif len(matches) > 1:
                    return {
                        "ok": False,
                        "error": (
                            "Найдено несколько похожих открытых задач. Уточните, какую именно "
                            "отметить выполненной."
                        ),
                        "candidates": [
                            {"task_id": m.id, "title": m.title, "assignee": m.assignee}
                            for m in matches[:5]
                        ],
                    }
                else:
                    return {
                        "ok": False,
                        "error": f"Открытая задача «{lookup_query}» не найдена.",
                    }

            assert updated is not None
            self.index_action_item(updated)
            return {"ok": True, "task_id": updated.id, "title": updated.title, "status": "done"}

        return {"ok": False, "error": f"Неизвестное действие manage_action_items: {action}"}
