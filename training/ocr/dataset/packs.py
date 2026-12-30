"""Packs of text-block pictures: ``0000.tar`` (PNG files) and ``0000.jsonl`` (labels).

Real and drawn blocks use the same format. A real block keeps a margin around its box, and
``box`` in its entry says where the box lies in the picture; drawn blocks have none.
"""

from __future__ import annotations

import io
import json
import os
import tarfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_TAR_BLOCK = 512


class PackWriter:
    """Writes one pack. Use as a context manager.

    The ``.jsonl`` is renamed into place last, and only if no error occurred: a pack that
    has one is complete.
    """

    def __init__(self, out: Path, number: int) -> None:
        self._number, self._count = number, 0
        self._paths = [out / f"{number:04d}.tar", out / f"{number:04d}.jsonl"]

    @staticmethod
    def _part(path: Path) -> Path:
        return path.with_name(path.name + ".part")

    def __enter__(self) -> PackWriter:
        self._paths[0].parent.mkdir(parents=True, exist_ok=True)
        self._tar = tarfile.open(self._part(self._paths[0]), "w")  # noqa: SIM115
        self._listing = self._part(self._paths[1]).open("w", encoding="utf-8")
        return self

    def add(self, image: np.ndarray, entry: dict) -> None:
        """Append one grayscale picture; ``entry`` must hold its ``text``."""
        name = f"{self._number:04d}-{self._count:05d}.png"
        data = io.BytesIO()
        Image.fromarray(image).save(data, format="PNG")
        info = tarfile.TarInfo(name)
        info.size = data.tell()
        data.seek(0)
        self._tar.addfile(info, data)
        self._listing.write(json.dumps({"image": name, **entry}, ensure_ascii=False) + "\n")
        self._count += 1

    def __exit__(self, kind: object, *_: object) -> None:
        self._tar.close()
        self._listing.close()
        if kind is None:
            for path in self._paths:
                self._part(path).replace(path)


def pack_numbers(folder: Path) -> list[int]:
    """The numbers of the complete packs in ``folder``."""
    return sorted(int(path.stem) for path in folder.glob("[0-9]*.jsonl"))


def read_entries(folder: Path, number: int) -> list[dict]:
    """The listing of one pack."""
    with (folder / f"{number:04d}.jsonl").open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def read_pack(folder: Path, number: int) -> Iterator[tuple[np.ndarray, dict]]:
    """Yield ``(picture, listing entry)`` for each block of a pack.

    Raises:
        ValueError: if the pictures and the listing don't match.
    """
    with tarfile.open(folder / f"{number:04d}.tar") as tar:
        for member, entry in zip(tar, read_entries(folder, number), strict=True):
            if member.name != entry["image"]:
                raise ValueError(f"Pack {number}: {member.name} is listed as {entry['image']}")
            yield np.asarray(Image.open(tar.extractfile(member))), entry


def _scan(path: Path) -> Iterator[tuple[str, int, int, int, int]]:
    """``(name, offset, bytes, width, height)`` of each PNG in a tar, without decoding any."""
    with path.open("rb") as file:
        while len(header := file.read(_TAR_BLOCK + 24)) == _TAR_BLOCK + 24 and header[0]:
            size = int(header[124:135], 8)
            start = file.tell() - 24
            width, height = (int.from_bytes(header[at:at + 4], "big")
                             for at in (_TAR_BLOCK + 16, _TAR_BLOCK + 20))
            yield header[:100].rstrip(b"\0").decode(), start, size, width, height
            file.seek(start + -(-size // _TAR_BLOCK) * _TAR_BLOCK)


class PackSet:
    """Random access to every block of some pack folders.

    Attributes:
        texts: The label of each block.
        sizes: ``(n, 2)`` width and height of each block's box.
        boxes: The box in each picture, or ``None`` for the whole picture.
    """

    def __init__(self, folders: list[Path]) -> None:
        self.texts: list[str] = []
        self.boxes: list[tuple[int, ...] | None] = []
        self._tars: list[Path] = []
        self._files: dict[int, int] = {}
        places, sizes = [], []
        for folder in folders:
            for number in pack_numbers(folder):
                tar = folder / f"{number:04d}.tar"
                for found, entry in zip(_scan(tar), read_entries(folder, number), strict=True):
                    name, start, size, width, height = found
                    if name != entry["image"]:
                        raise ValueError(f"{tar}: {name} is listed as {entry['image']}")
                    box = tuple(entry["box"]) if "box" in entry else None
                    self.texts.append(entry["text"])
                    self.boxes.append(box)
                    places.append((len(self._tars), start, size))
                    sizes.append((box[2] - box[0], box[3] - box[1]) if box else (width, height))
                self._tars.append(tar)
        self._places = np.array(places, np.int64).reshape(-1, 3)
        self.sizes = np.array(sizes, np.int32).reshape(-1, 2)

    def __len__(self) -> int:
        return len(self.texts)

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_files": {}}  # Each process opens its own files.

    def image(self, index: int) -> np.ndarray:
        """The whole picture of block ``index``, margin included."""
        tar, start, size = map(int, self._places[index])
        if tar not in self._files:
            self._files[tar] = os.open(self._tars[tar], os.O_RDONLY)
        data = os.pread(self._files[tar], size, start)
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
