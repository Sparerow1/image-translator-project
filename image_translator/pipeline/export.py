"""Export the typeset page to PNG/JPG."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from ..errors import PipelineError

if TYPE_CHECKING:
    from PIL.Image import Image

logger = logging.getLogger(__name__)

_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}


def export_image(image: Image, path: Path, *, jpeg_quality: int = 95) -> Path:
    """Write ``image`` to ``path`` as PNG or JPG inferred from the suffix."""
    fmt = _FORMATS.get(path.suffix.lower())
    if fmt is None:
        raise PipelineError(
            f"Unsupported export format '{path.suffix}'; use .png or .jpg"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    out = image
    if fmt == "JPEG" and image.mode != "RGB":
        out = image.convert("RGB")
    try:
        if fmt == "JPEG":
            out.save(path, fmt, quality=jpeg_quality)
        else:
            out.save(path, fmt)
    except OSError as exc:
        raise PipelineError(f"Failed to write export to {path}") from exc
    logger.info("Exported page to %s", path)
    return path


def output_path_for(source: Path, output_dir: Path | None, *,
                    suffix: str = "_translated") -> Path:
    """Derive the output path for a source image."""
    directory = output_dir or source.parent
    return directory / f"{source.stem}{suffix}{source.suffix}"
