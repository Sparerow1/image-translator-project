"""``python -m image_translator`` entry point — launches the desktop app."""

from __future__ import annotations

import sys


def main() -> int:
    """Console-script / module entry point."""
    from .app import run

    return run(sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())
