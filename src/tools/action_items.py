from __future__ import annotations

from typing import Any

from brain.rag import HybridRagStore
from storage.repositories import ActionItemRecord, StorageRepository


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
            if not task_id:
                return {"ok": False, "error": "Для завершения задачи нужен task_id."}
            updated = self.repo.update_action_item_status(task_id, "done")
            if updated is None:
                return {"ok": False, "error": f"Задача '{task_id}' не найдена."}
            self.index_action_item(updated)
            return {"ok": True, "task_id": updated.id, "title": updated.title, "status": "done"}

        return {"ok": False, "error": f"Неизвестное действие manage_action_items: {action}"}
