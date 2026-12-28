from __future__ import annotations

from html.parser import HTMLParser
from typing import Any

import httpx

from config import WebSearchIntegrationConfig
from core.privacy_gate import OfflineModeBlockedError, PrivacyGate, PrivacyPolicyBlockedError


class _DuckDuckGoHtmlParser(HTMLParser):
    """Minimal zero-dependency parser for DuckDuckGo HTML search results."""

    def __init__(self, max_results: int = 5) -> None:
        super().__init__()
        self.max_results = max_results
        self.results: list[dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._current_title: list[str] = []
        self._current_url = ""
        self._current_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").split()
        if tag == "a" and "result__a" in cls:
            self._in_title = True
            self._current_title = []
            self._current_url = attr_map.get("href") or ""
        elif tag in {"a", "div", "span"} and "result__snippet" in cls:
            self._in_snippet = True
            self._current_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if self._in_title and tag == "a":
            self._in_title = False
            title = "".join(self._current_title).strip()
            if title and len(self.results) < self.max_results:
                self.results.append({"title": title, "url": self._current_url, "snippet": ""})
        elif self._in_snippet and tag in {"a", "div", "span"}:
            self._in_snippet = False
            snippet = "".join(self._current_snippet).strip()
            if snippet and self.results and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._current_title.append(data)
        elif self._in_snippet:
            self._current_snippet.append(data)


def parse_duckduckgo_html(html_text: str, max_results: int = 5) -> list[dict[str, str]]:
    parser = _DuckDuckGoHtmlParser(max_results=max_results)
    parser.feed(html_text)
    return parser.results


class WebSearchTool:
    """Public web search tool (DuckDuckGo / SearXNG) strictly routed through PrivacyGate."""

    DDG_HTML_URL = "https://html.duckduckgo.com/html/"

    def __init__(
        self,
        config: WebSearchIntegrationConfig,
        *,
        privacy_gate: PrivacyGate,
    ) -> None:
        self.config = config
        self.privacy_gate = privacy_gate

    async def execute(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self.config.enabled:
            return {"ok": False, "error": "Веб-поиск отключён в config.yaml."}

        query = str(args.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "Поисковый запрос пуст."}
        max_results = max(1, min(5, int(args.get("max_results") or 3)))

        try:
            if self.config.provider == "searxng" and self.config.searxng_url:
                return await self._search_searxng(query, max_results)
            return await self._search_duckduckgo(query, max_results)
        except OfflineModeBlockedError:
            return {
                "ok": False,
                "blocked_offline": True,
                "error": "Включён офлайн-режим: веб-поиск заблокирован PrivacyGate.",
            }
        except PrivacyPolicyBlockedError as exc:
            return {"ok": False, "error": str(exc)}
        except httpx.HTTPError as exc:
            return {"ok": False, "error": f"Веб-поиск временно недоступен: {exc}"}

    async def _search_searxng(self, query: str, max_results: int) -> dict[str, Any]:
        url = f"{self.config.searxng_url.rstrip('/')}/search"
        resp = await self.privacy_gate.request(
            module="web_search",
            action="search_query",
            method="GET",
            url=url,
            payload_preview=query,
            params={"q": query, "format": "json"},
        )
        if resp.status_code != 200:
            return {"ok": False, "error": f"SearXNG вернул статус {resp.status_code}."}
        data = resp.json()
        raw_results = data.get("results") or []
        results = [
            {
                "title": str(r.get("title") or "").strip(),
                "snippet": str(r.get("content") or "").strip(),
                "url": str(r.get("url") or "").strip(),
            }
            for r in raw_results[:max_results]
        ]
        return {"ok": True, "provider": "searxng", "query": query, "results": results}

    async def _search_duckduckgo(self, query: str, max_results: int) -> dict[str, Any]:
        resp = await self.privacy_gate.request(
            module="web_search",
            action="search_query",
            method="GET",
            url=self.DDG_HTML_URL,
            payload_preview=query,
            params={"q": query},
            headers={"User-Agent": "PrivateDeskAI/0.1 (local-assistant)"},
        )
        if resp.status_code != 200:
            return {"ok": False, "error": f"DuckDuckGo вернул статус {resp.status_code}."}
        results = parse_duckduckgo_html(resp.text, max_results=max_results)
        return {"ok": True, "provider": "duckduckgo", "query": query, "results": results}
