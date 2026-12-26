"""Model registry: maps ``(stage, model_id)`` to a lazy factory.

The orchestrator and UI dropdowns go through this — they never reference
concrete provider classes or a static model list (``python-backend``
ModelRegistry). Weights load inside ``create()``/first use, not at
registration, so app startup stays fast.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..compute.backend import ComputeBackend
from ..errors import RegistryError
from ..models.enums import Stage

logger = logging.getLogger(__name__)

ModelFactory = Callable[[ComputeBackend], Any]


@dataclass(frozen=True, slots=True)
class ModelEntry:
    """Metadata + factory for one registered model."""

    stage: Stage
    model_id: str
    factory: ModelFactory
    gpu_only: bool = False
    label: str = ""
    installed: Callable[[], bool] | None = None
    """Checked each time models are listed; None = always offered."""


class ModelRegistry:
    """Registry of model factories keyed by ``(stage, model_id)``."""

    def __init__(self) -> None:
        self._entries: dict[tuple[Stage, str], ModelEntry] = {}

    def register(self, stage: Stage, model_id: str, factory: ModelFactory, *,
                 gpu_only: bool = False, label: str = "",
                 installed: Callable[[], bool] | None = None) -> None:
        """Register a model factory. Overwriting an existing key is an error.

        ``installed`` hides a model from :meth:`available` while it returns
        False (weights that can't be downloaded); :meth:`create` still works.
        """
        key = (stage, model_id)
        if key in self._entries:
            raise RegistryError(f"Duplicate registration for {stage.value}/{model_id}")
        self._entries[key] = ModelEntry(
            stage=stage, model_id=model_id, factory=factory, gpu_only=gpu_only,
            label=label or model_id, installed=installed,
        )
        logger.debug("Registered %s/%s", stage.value, model_id)

    def entry(self, stage: Stage, model_id: str) -> ModelEntry:
        """Return the :class:`ModelEntry` for a key or raise ``RegistryError``."""
        try:
            return self._entries[(stage, model_id)]
        except KeyError as exc:
            raise RegistryError(
                f"No model registered for {stage.value}/{model_id}"
            ) from exc

    def available(self, stage: Stage, compute: ComputeBackend) -> list[str]:
        """Model ids for ``stage`` usable on ``compute``.

        GPU-only models are hidden when the backend is CPU, and models whose
        weights must be installed by hand until they are — this is what the
        Settings dropdowns call, never a static list.
        """
        is_gpu = compute.name != "cpu"
        ids: list[str] = []
        for (entry_stage, model_id), entry in self._entries.items():
            if entry_stage is not stage:
                continue
            if entry.gpu_only and not is_gpu:
                continue
            if entry.installed is not None and not entry.installed():
                continue
            ids.append(model_id)
        return sorted(ids)

    def create(self, stage: Stage, model_id: str, compute: ComputeBackend) -> Any:
        """Instantiate a model via its factory, falling back off GPU if needed."""
        entry = self.entry(stage, model_id)
        if entry.gpu_only and compute.name == "cpu":
            raise RegistryError(
                f"{stage.value}/{model_id} requires a GPU backend; "
                "current backend is CPU."
            )
        return entry.factory(compute)

    def __contains__(self, key: tuple[Stage, str]) -> bool:
        return key in self._entries
