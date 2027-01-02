"""First-run model weight download with SHA-256 verification.

Weights are never committed, and other people's are never bundled
(``docs/DECISIONS.md`` D3 rule 2). They download from the original upstream source into
``~/.cache/image-translator/models/<subdir>/`` the first time a provider
needs them, and every file is checked against a pinned SHA-256 before use.
Sources and licenses are listed in ``THIRD_PARTY_MODELS.md``. The release package
carries our own Inksight weights (D12), found through :data:`BUNDLED_MODELS_DIR`.

Downloads stream to a ``.part`` file that is hashed on the fly and only
renamed into place once the checksum matches, so an interrupted or tampered
download never leaves a file that looks valid.
"""

from __future__ import annotations

import hashlib
import http.client
import logging
import os
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from ..config import RESOURCES_DIR, models_cache_dir
from ..errors import ModelLoadError

logger = logging.getLogger(__name__)

_CHUNK = 1 << 20  # 1 MiB
# Everything a stream can raise mid-download. IncompleteRead (a dropped
# connection) is an HTTPException, not an OSError.
_DOWNLOAD_ERRORS = (urllib.error.URLError, OSError, TimeoutError,
                    http.client.HTTPException)
_TIMEOUT_S = 60

# Where the release package keeps the weights it ships; absent in a source checkout.
BUNDLED_MODELS_DIR = RESOURCES_DIR / "models"

# One lock per target file so two jobs never download the same weights at once.
_locks: dict[Path, threading.Lock] = {}
_locks_guard = threading.Lock()

Opener = Callable[[str], BinaryIO]
ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True, slots=True)
class WeightSpec:
    """A pinned upstream weight file.

    Attributes:
        name: Human-readable model name for messages ("CTD").
        filename: File name inside the cache sub-directory.
        subdir: Cache sub-directory (``detection``, ``restoration``, ...).
        url: Upstream download URL, or "" for a file that has no public
            download yet and must be put in the cache by hand.
        sha256: Expected lowercase hex SHA-256 of the file.
        size_bytes: Expected size in bytes (fast pre-check and progress total).
    """

    name: str
    filename: str
    subdir: str
    url: str
    sha256: str
    size_bytes: int

    @property
    def size_mb(self) -> int:
        """Rounded size in megabytes, for user-facing messages."""
        return round(self.size_bytes / 1_000_000)


# Verified by the 2026-12-11 model spike (docs/spikes/2026-12-11-model-spike.md).
CTD_ONNX = WeightSpec(
    name="CTD (comic-text-detector)",
    filename="comictextdetector.pt.onnx",
    subdir="detection",
    url=("https://github.com/zyddnys/manga-image-translator/releases/download/"
         "beta-0.2.1/comictextdetector.pt.onnx"),
    sha256="1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f",
    size_bytes=94_669_756,
)

# Inksight 4, our own detector (docs/DECISIONS.md D10): det-v4, round 6. It ships in
# the release package and has no URL; otherwise the app offers it only when the file is
# in the cache.
DET_V4_ONNX = WeightSpec(
    name="Inksight 4 text detector",
    filename="det-v4-round06.onnx",
    subdir="detection",
    url="",
    sha256="27319f79681ed073a95005c53fcf0e2c79797be7f8f67002298e3cb32aae379e",
    size_bytes=89_840_884,
)

# Inksight OCR, our own text reader (docs/DECISIONS.md D13). Like Inksight 4: in the
# release package, no URL.
INKSIGHT_OCR_ONNX = WeightSpec(
    name="Inksight OCR",
    filename="inksight-ocr-1.onnx",
    subdir="ocr",
    url="",
    sha256="9531b4417918b611b56963ef65ed214e77c9cfac946b9b2f6c96a844486c1300",
    size_bytes=110_683_494,
)

# IOPaint's TorchScript export of the anime/manga fine-tuned big-LaMa
# (Hugging Face dreMaz/AnimeMangaInpainting, MIT). Verified by the same spike.
BIG_LAMA_MANGA = WeightSpec(
    name="big-LaMa (anime-manga)",
    filename="anime-manga-big-lama.pt",
    subdir="restoration",
    url=("https://github.com/Sanster/models/releases/download/"
         "AnimeMangaInpainting/anime-manga-big-lama.pt"),
    sha256="479d3afdcb7ed2fd944ed4ebcc39ca45b33491f0f2e43eb1000bd623cfb41823",
    size_bytes=205_717_870,
)


def weight_path(spec: WeightSpec, cache_root: Path | None = None) -> Path:
    """Return where ``spec`` lives in the cache (it may not exist yet)."""
    return (cache_root or models_cache_dir()) / spec.subdir / spec.filename


def bundled_path(spec: WeightSpec) -> Path | None:
    """The copy of ``spec`` shipped with the release package, if there is one."""
    path = BUNDLED_MODELS_DIR / spec.subdir / spec.filename
    return path if _has_size(path, spec) else None


def _has_size(path: Path, spec: WeightSpec) -> bool:
    return path.is_file() and path.stat().st_size == spec.size_bytes


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def is_cached(spec: WeightSpec, cache_root: Path | None = None) -> bool:
    """Return True if a file of the expected size is already cached or bundled.

    A cheap check (no hashing) used to decide whether to warn the user that a
    download is about to happen; :func:`ensure_weights` still verifies the hash.
    """
    return bundled_path(spec) is not None or _has_size(weight_path(spec, cache_root), spec)


def _lock_for(path: Path) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(path, threading.Lock())


def _default_opener(url: str) -> BinaryIO:  # pragma: no cover - real network
    request = urllib.request.Request(url, headers={"User-Agent": "image-translator"})
    return urllib.request.urlopen(request, timeout=_TIMEOUT_S)  # noqa: S310 - pinned https URL


def ensure_weights(spec: WeightSpec, *, allow_download: bool = True,
                   cache_root: Path | None = None,
                   progress: ProgressCallback | None = None,
                   opener: Opener | None = None) -> Path:
    """Return a verified local path for ``spec``, downloading it if needed.

    Args:
        spec: The pinned weight file to provide.
        allow_download: If False and the file is missing or invalid, raise
            instead of downloading (Settings → "Download models on first use").
        cache_root: Override for the models cache root (tests).
        progress: Optional ``(bytes_done, bytes_total)`` callback.
        opener: Callable returning a readable binary stream for a URL
            (injected in tests; defaults to :func:`urllib.request.urlopen`).

    Returns:
        Path to the verified weight file.

    Raises:
        ModelLoadError: Downloads are disabled (or ``spec`` has no URL) and
            the file is missing, the download failed, or the checksum did not
            match. A bad file without a URL is left in place. Callers treat this
            like any missing model, so the pipeline falls back to OpenCV.
    """
    path = weight_path(spec, cache_root)
    with _lock_for(path):
        if bundled := bundled_path(spec):
            try:
                if sha256_of(bundled) == spec.sha256:
                    return bundled
            except OSError:
                logger.debug("Could not read %s", bundled, exc_info=True)
            logger.warning("Bundled %s at %s is damaged; ignoring it", spec.name, bundled)
        try:
            if path.is_file():
                if (path.stat().st_size == spec.size_bytes
                        and sha256_of(path) == spec.sha256):
                    return path
                if not spec.url:   # put there by the user: never delete it
                    raise ModelLoadError(
                        f"{path} is not the expected {spec.name} file (wrong size "
                        "or checksum).")
                logger.warning("Cached %s at %s failed verification; removing it",
                               spec.name, path)
                path.unlink(missing_ok=True)
        except OSError as exc:
            raise ModelLoadError(f"Could not check cached {spec.name} at {path}: "
                                 f"{exc}") from exc

        if not spec.url:
            raise ModelLoadError(
                f"{spec.name} has no download yet. Put its weights file at {path}.")
        if not allow_download:
            raise ModelLoadError(
                f"{spec.name} weights are not downloaded and model downloads are "
                "turned off in Settings.")

        _download(spec, path, progress=progress, opener=opener or _default_opener)
        return path


def _discard(part: Path) -> None:
    """Best-effort removal of a partial download; never masks the real error."""
    try:
        part.unlink(missing_ok=True)
    except OSError:
        logger.debug("Could not remove partial download %s", part)


def _download(spec: WeightSpec, path: Path, *, progress: ProgressCallback | None,
              opener: Opener) -> None:
    """Stream ``spec.url`` to ``path`` via a ``.part`` file, verifying SHA-256.

    Any failure (network, dropped connection, disk) raises ModelLoadError and
    removes the ``.part`` file, so the pipeline can fall back cleanly.
    """
    part = path.with_name(path.name + ".part")
    digest = hashlib.sha256()
    done = 0
    logger.info("Downloading %s (%d MB) from %s", spec.name, spec.size_mb, spec.url)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with opener(spec.url) as response, part.open("wb") as out:
            while chunk := response.read(_CHUNK):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, spec.size_bytes)
    except _DOWNLOAD_ERRORS as exc:
        _discard(part)
        raise ModelLoadError(f"Could not download {spec.name}: {exc}") from exc

    actual = digest.hexdigest()
    if actual != spec.sha256:
        _discard(part)
        raise ModelLoadError(
            f"Downloaded {spec.name} failed its checksum (expected {spec.sha256}, "
            f"got {actual}); the file was discarded.")
    try:
        os.replace(part, path)
    except OSError as exc:
        _discard(part)
        raise ModelLoadError(f"Could not save {spec.name} to {path}: {exc}") from exc
    logger.info("Saved %s to %s", spec.name, path)
