"""Entry script of the packaged app (PyInstaller needs a plain script)."""

from image_translator.__main__ import main

raise SystemExit(main())
