"""Thin wrapper around the local Ollama server.

Everything else takes a `chat` object with the same interface, so tests can use a fake
one and nothing in the pipeline depends on Ollama directly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    seconds: float | None = None


class OllamaChat:
    def __init__(
        self,
        model: str,
        host: str | None = None,
        keep_alive: str | None = None,
        think: bool | None = None,
    ):
        import ollama  # optional dependency: pip install -e ".[llm]"

        self.model = model
        self.keep_alive = keep_alive
        self.think = think  # None = don't send it (models without a thinking mode)
        self._client = ollama.Client(host=host)

    def __call__(
        self,
        messages: list[dict[str, str]],
        *,
        format: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResult:
        t0 = time.perf_counter()
        extra = {} if self.think is None else {"think": self.think}
        resp = self._client.chat(
            model=self.model,
            messages=messages,
            format=format,
            options=options or {},
            keep_alive=self.keep_alive,
            **extra,
        )
        return ChatResult(
            content=resp.message.content,
            prompt_tokens=resp.prompt_eval_count,
            output_tokens=resp.eval_count,
            seconds=time.perf_counter() - t0,
        )

    def model_digest(self) -> str | None:
        """Exact model version, saved with every result."""
        names = {self.model, f"{self.model}:latest"}
        for m in self._client.list().models:
            if m.model in names:
                return m.digest
        return None


def truncation_warning(result: ChatResult, num_ctx: int) -> list[str]:
    # Ollama silently cuts prompts longer than num_ctx; a prompt that fills the window
    # almost completely is a strong sign it happened
    if result.prompt_tokens is not None and result.prompt_tokens >= 0.95 * num_ctx:
        return [f"prompt used {result.prompt_tokens}/{num_ctx} tokens, probably truncated"]
    return []
