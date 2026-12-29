from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from config import LlmModelConfig

_THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class LlmResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    raw: dict[str, Any] = field(default_factory=dict)


class LlamaServerError(RuntimeError):
    """Raised when local llama-server is unreachable or returns an error."""


class LlamaServerClient:
    """Async OpenAI-compatible HTTP client for local llama-server (Qwen3-4B Q4_K_M)."""

    def __init__(
        self,
        config: LlmModelConfig,
        *,
        timeout_sec: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self._root_url = (
            self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        )
        self._active_lora_scale: float | None = None
        self._lora_supported: bool | None = None
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_sec, connect=5.0),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health(self) -> bool:
        """Check whether local llama-server responds cleanly."""
        try:
            resp = await self._client.get(f"{self._root_url}/health")
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def set_lora_scale(self, scale: float) -> bool:
        """Hot-toggle LoRA adapter scale on llama-server (`POST /lora-adapters`, <2 ms).

        Gracefully degrades to a silent no-op if llama-server was started without `--lora`.
        """
        target = float(scale)
        if self._lora_supported is False:
            return False
        if self._active_lora_scale is not None and abs(self._active_lora_scale - target) < 1e-4:
            return True
        try:
            resp = await self._client.post(
                f"{self._root_url}/lora-adapters",
                json=[{"id": 0, "scale": target}],
                timeout=httpx.Timeout(5.0, connect=2.0),
            )
            if resp.status_code == 200:
                self._lora_supported = True
                self._active_lora_scale = target
                return True
            self._lora_supported = False
            return False
        except httpx.HTTPError:
            self._lora_supported = False
            return False

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        response_format: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
        lora_scale: float | None = None,
    ) -> LlmResponse:
        if lora_scale is not None and self.config.lora_path is not None:
            await self.set_lora_scale(lora_scale)
        thinking = (
            self.config.interactive_thinking if enable_thinking is None else enable_thinking
        )
        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": thinking},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if response_format is not None:
            payload["response_format"] = response_format

        post_kwargs: dict[str, Any] = {"json": payload}
        if timeout_sec is not None:
            post_kwargs["timeout"] = httpx.Timeout(timeout_sec, connect=5.0)

        try:
            resp = await self._client.post("/chat/completions", **post_kwargs)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            detail = str(exc).strip()
            msg = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
            raise LlamaServerError(f"llama-server request failed ({msg})") from exc

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise LlamaServerError("llama-server returned empty choices")

        choice = choices[0]
        message = choice.get("message") or {}
        raw_content = message.get("content") or ""
        clean_content = _THINK_TAG_RE.sub("", raw_content).strip()

        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args_dict = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args_dict = {}
            elif isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                args_dict = {}
            parsed_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=str(fn.get("name") or ""),
                    arguments=args_dict,
                )
            )

        return LlmResponse(
            content=clean_content,
            tool_calls=parsed_calls,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            raw=data,
        )
