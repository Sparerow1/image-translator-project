"""Skill library: loads bundled read-only system-prompt fragments.

Skills are static resources loaded once and cached (``python-backend`` "load
once, cache" — not per-call file reads). v1 ships the bundled set only; user
overrides are out of scope.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from ..config import RESOURCES_DIR
from ..models.enums import SourceLang, TargetLang

logger = logging.getLogger(__name__)

SKILLS_DIR = RESOURCES_DIR / "skills"


class SkillLibrary:
    """Loads and caches bundled skill markdown files."""

    def __init__(self, root: Path | None = None) -> None:
        self._root = root or SKILLS_DIR
        self._cache: dict[str, str] = {}

    def load(self, relative: str) -> str:
        """Return the text of a skill file (e.g. ``"grammar/ja.md"``), cached."""
        if relative not in self._cache:
            path = self._root / relative
            if not path.exists():
                raise FileNotFoundError(f"Skill file not found: {path}")
            self._cache[relative] = path.read_text(encoding="utf-8")
        return self._cache[relative]

    def source_grammar(self, lang: SourceLang) -> str:
        """Source-language grammar skill (Japanese)."""
        return self.load(f"grammar/{lang.value}.md")

    def target_grammar(self, lang: TargetLang) -> str:
        """Target-language grammar skill (ZH or EN)."""
        return self.load(f"grammar/{lang.value}.md")

    def naturalness(self, lang: TargetLang) -> str:
        """Target-language naturalness skill (ZH or EN)."""
        return self.load(f"naturalness/{lang.value}.md")

    def context_clues(self) -> str:
        """Faithfulness / context-clues skill."""
        return self.load("context_clues.md")

    def qa_checklist(self) -> str:
        """Shared QA rubric used by every QA subagent pass."""
        return self.load("rules/qa_checklist.md")

    def translate_system_prompt(self, source: SourceLang, target: TargetLang) -> str:
        """Compose the system prompt for the primary translate pass."""
        return "\n\n".join([
            self.source_grammar(source),
            self.target_grammar(target),
            self.context_clues(),
            self.naturalness(target),
        ])

    def sfx_system_prompt(self, target: TargetLang) -> str:
        """System prompt for the lightweight SFX pass (naturalness only)."""
        return self.naturalness(target)


@lru_cache(maxsize=1)
def default_skill_library() -> SkillLibrary:
    """Return a process-wide cached :class:`SkillLibrary`."""
    return SkillLibrary()
