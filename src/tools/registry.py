from __future__ import annotations

from brain.agent import ToolExecutor, VoiceAgentLoop
from brain.rag import HybridRagStore
from config import AppConfig
from core.privacy_gate import PrivacyGate
from storage.repositories import StorageRepository
from tools.action_items import ActionItemsTool
from tools.calendar_caldav import CalDavCalendarTool
from tools.media import MediaControlTool
from tools.memory import MemorySearchTool
from tools.notes import NotesTool
from tools.web_search import WebSearchTool


class ToolRegistry:
    """Central registry wiring all local & PrivacyGate-protected tools into VoiceAgentLoop."""

    def __init__(
        self,
        config: AppConfig,
        *,
        repository: StorageRepository,
        rag_store: HybridRagStore,
        privacy_gate: PrivacyGate,
        meeting_executor: ToolExecutor | None = None,
    ) -> None:
        self.notes_tool = NotesTool(
            repository,
            rag_store=rag_store,
            obsidian_export_dir=config.app.obsidian_export_dir,
        )
        self.action_items_tool = ActionItemsTool(repository, rag_store=rag_store)
        self.memory_tool = MemorySearchTool(rag_store)
        self.calendar_tool = CalDavCalendarTool(
            config.integrations.caldav,
            privacy_gate=privacy_gate,
            repository=repository,
        )
        self.web_search_tool = WebSearchTool(
            config.integrations.web_search,
            privacy_gate=privacy_gate,
        )
        self.media_tool = MediaControlTool(
            config.integrations.music_assistant,
            privacy_gate=privacy_gate,
        )
        self._meeting_executor = meeting_executor

    def as_executors(self) -> dict[str, ToolExecutor]:
        executors: dict[str, ToolExecutor] = {
            "create_note": self.notes_tool.execute,
            "search_memory": self.memory_tool.execute,
            "manage_action_items": self.action_items_tool.execute,
            "create_calendar_event": self.calendar_tool.create_event,
            "list_calendar_events": self.calendar_tool.list_events,
            "web_search": self.web_search_tool.execute,
            "control_media": self.media_tool.execute,
        }
        if self._meeting_executor is not None:
            executors["manage_meeting_recording"] = self._meeting_executor
        return executors

    def register_all(self, agent: VoiceAgentLoop) -> None:
        for name, fn in self.as_executors().items():
            agent.register_tool(name, fn)
