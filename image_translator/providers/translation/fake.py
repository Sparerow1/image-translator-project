"""Deterministic translation provider for tests and offline pipeline runs."""

from __future__ import annotations

import json
from collections.abc import Callable


class FakeTranslationProvider:
    """A scriptable LLM stub.

    By default it echoes ``[target] <user>`` for translate passes and returns a
    passing QA JSON object for ``json_mode`` passes, so the full orchestrator
    (translate -> 3 QA passes -> RAG) runs without a network. Tests can inject a
    ``responder`` to simulate QA failures and retries.
    """

    name = "fake"

    def __init__(self, responder: Callable[[str, str, bool], str] | None = None,
                 *, target_tag: str = "xx") -> None:
        self._responder = responder
        self._target_tag = target_tag
        self.calls: list[tuple[str, str, bool]] = []

    def is_available(self) -> bool:
        return True

    def complete(self, system: str, user: str, *, temperature: float = 0.1,
                 json_mode: bool = False) -> str:
        self.calls.append((system, user, json_mode))
        if self._responder is not None:
            return self._responder(system, user, json_mode)
        if json_mode:
            return json.dumps({"pass": True, "issues": [], "confidence": 0.95})
        return f"[{self._target_tag}] {user.strip().splitlines()[-1] if user.strip() else ''}"
