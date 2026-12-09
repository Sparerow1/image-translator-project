"""In-process Hugging Face transformers translation provider (local, offline).

Loads a causal-LM pipeline on first use. Heavy: gated behind the relevant
extras and lazy-imported so the app runs without ``transformers``/``torch``.
"""

from __future__ import annotations

import logging

from ...errors import ProviderUnavailableError, TranslationError

logger = logging.getLogger(__name__)


class TransformersProvider:
    """Runs a local chat model in-process via ``transformers``."""

    name = "transformers"

    def __init__(self, *, model: str = "Qwen/Qwen2.5-7B-Instruct",
                 device: str = "cpu", max_new_tokens: int = 512) -> None:
        self.model = model
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._pipe = None

    def is_available(self) -> bool:
        try:
            import transformers  # noqa: F401
        except ImportError:
            return False
        return True

    def _ensure_pipe(self):  # noqa: ANN202  # pragma: no cover - heavy
        if self._pipe is not None:
            return self._pipe
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise ProviderUnavailableError(
                "TransformersProvider requires 'transformers' and 'torch'. "
                "Install 'image-translator[ocr-manga]' or a torch extra."
            ) from exc
        self._pipe = pipeline("text-generation", model=self.model,
                              device_map=self.device)
        return self._pipe

    def complete(self, system: str, user: str, *, temperature: float = 0.1,
                 json_mode: bool = False) -> str:  # pragma: no cover - heavy
        pipe = self._ensure_pipe()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            out = pipe(messages, max_new_tokens=self.max_new_tokens,
                       temperature=max(temperature, 1e-4), do_sample=temperature > 0)
        except Exception as exc:
            raise TranslationError(f"transformers generation failed: {exc}") from exc
        generated = out[0]["generated_text"]
        if isinstance(generated, list):
            return generated[-1]["content"]
        return str(generated)
