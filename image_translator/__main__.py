"""``python -m image_translator`` entry point — launches the desktop app."""

from __future__ import annotations

import multiprocessing
import os
import sys
from pathlib import Path


def main() -> int:
    """Console-script / module entry point.

    ``--self-check [PAGE]`` tests the installation instead of opening the
    window (:mod:`image_translator.selfcheck`).
    """
    # The packaged app: worker processes start through this same executable, and
    # a Windows app without a console has no output streams at all.
    multiprocessing.freeze_support()
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115

    if sys.argv[1:2] == ["--self-check"]:
        from .selfcheck import run_self_check

        return run_self_check(Path(sys.argv[2]) if len(sys.argv) > 2 else None)

    from .app import run

    return run(sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())
