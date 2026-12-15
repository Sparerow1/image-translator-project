"""Deterministic translation provider for tests and offline pipeline runs."""

from __future__ import annotations

import json
from collections.abc import Callable


class FakeTranslationProvider:
    """A scriptable LLM stub.

    By default it answers each kind of call so the full page flow runs without
    a network:

    - page translate (``json_mode``, prompt starts with the translate task
      line): every bubble comes back as ``[target] <text>`` with confidence
      0.95 and no glossary;
    - page review (``json_mode``, review task line): a passing verdict;
    - other ``json_mode`` calls: a passing QA verdict;
    - plain calls (SFX, fallback): ``[target] <last line of the prompt>``.

    Tests can inject a ``responder`` to script failures and retries.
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
            return self._json_reply(user)
        return f"[{self._target_tag}] {user.strip().splitlines()[-1] if user.strip() else ''}"

    def _json_reply(self, user: str) -> str:
        from ...translation.page import PAGE_TRANSLATE_TASK

        if user.startswith(PAGE_TRANSLATE_TASK):
            bubbles = json.loads(user.strip().splitlines()[-1])["regions"]
            return json.dumps({
                "regions": [{"id": b["id"], "translation": f"[{self._target_tag}] {b['text']}",
                             "confidence": 0.95, "note": ""} for b in bubbles],
                "glossary": [],
            }, ensure_ascii=False)
        return json.dumps({"pass": True, "issues": [], "confidence": 0.95})
