#!/usr/bin/env bash
# Launch the Image Translator desktop app.
#
# Works around PySide6 needing system GL libraries (libEGL.so.1, ...) that are
# not installed system-wide on this machine and cannot be installed without
# sudo. A user-local copy of those libs lives under
# ~/.local/lib/image-translator-qt and is put on LD_LIBRARY_PATH here.
#
# If you later install them system-wide
# (sudo apt-get install -y libegl1 libgl1 libxkbcommon0), this script still
# works but is no longer required — `python -m image_translator` will run
# directly.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QT_LIBS="$HOME/.local/lib/image-translator-qt"

if [[ -d "$QT_LIBS" ]]; then
  export LD_LIBRARY_PATH="$QT_LIBS:${LD_LIBRARY_PATH:-}"
fi

# Prefer the project virtualenv if present.
if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
  PYTHON="$SCRIPT_DIR/.venv/bin/python"
else
  PYTHON="$(command -v python3 || command -v python)"
fi

cd "$SCRIPT_DIR"
exec "$PYTHON" -m image_translator "$@"
