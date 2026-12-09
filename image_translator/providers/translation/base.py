"""Translation provider protocol.

Providers are thin LLM clients exposing a single ``complete(system, user)``
call. The multi-agent prompt construction, glossary injection, and QA parsing
all live in :class:`~image_translator.translation.orchestrator.TranslationOrchestrator`
— providers stay dumb so Sakura/Qwen/Claude/OpenAI run the *same* orchestrator
(``PLAN.md`` "same underlying model for all passes").
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class TranslationProvider(Protocol):
    """A chat-completion LLM backend used by the translation orchestrator."""

    name: str

    def is_available(self) -> bool:
        """Whether the provider can serve requests (deps present, key/server up)."""
        ...

    def complete(self, system: str, user: str, *, temperature: float = 0.1,
                 json_mode: bool = False) -> str:
        """Return the model's completion for a system+user prompt.

        Args:
            system: System prompt (skills + instructions).
            user: User content (OCR text, page context, QA feedback).
            temperature: Sampling temperature.
            json_mode: Request a strict JSON object (QA passes); providers that
                cannot enforce it should still return parseable JSON text.
        """
        ...
