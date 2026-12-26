"""Collect the licences of the Rust code compiled into the bundled Python libraries.

    python release/rust_notices.py

Writes ``release/licenses/rust-crates.txt``. Run it in the build environment after a
library in it changed; ``release/build.py`` stops when a crate is not listed. The
published wheels don't include these licences, so they are read from the source
packages on crates.io (needs a network connection).
"""

from __future__ import annotations

import io
import json
import re
import tarfile
import tomllib
import urllib.error
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import Distribution, distributions
from pathlib import Path

OUT = Path(__file__).resolve().parent / "licenses/rust-crates.txt"
# Rust leaves the path of a crate's source file in the libraries built from it.
CRATE_PATH = re.compile(
    rb"index\.crates\.io-[0-9a-f]+/([A-Za-z0-9_-]+?)-(\d+\.\d+\.\d+[0-9A-Za-z.+-]*)/")
LICENCE_NAME = re.compile(r"(licen[cs]e|copying|notice|copyright)", re.IGNORECASE)
CODE = (".rs", ".py", ".toml", ".json", ".yml", ".yaml", ".sh", ".c", ".h", ".go", ".pl")
INTRO = """Rust libraries ("crates") compiled into the Python libraries of this package,
collected by release/rust_notices.py. The source code of each one, including those under
the MPL-2.0, is at https://crates.io/crates/NAME/VERSION. The list can name crates that
are only used to build the libraries.
"""
Crate = tuple[str, str]


def crates_in(library: Path) -> set[Crate]:
    """Name and version of the crates a compiled library mentions."""
    return {(name.decode(), version.decode())
            for name, version in CRATE_PATH.findall(library.read_bytes())}


def crates_in_lock(text: str, package: str, test_only: dict[str, set[str]]) -> set[Crate]:
    """Crates.io dependencies of ``package`` in a ``Cargo.lock``, at any depth.

    Args:
        text: Contents of the ``Cargo.lock``.
        package: Name of the package to start from.
        test_only: Dependencies to leave out, by package: a lock file doesn't say which
            ones are only for tests, and those aren't in the library.
    """
    entries: dict[str, list[dict]] = {}
    for entry in tomllib.loads(text)["package"]:
        entries.setdefault(entry["name"], []).append(entry)
    found: set[Crate] = set()
    seen: set[Crate] = set()
    todo = [package]
    while todo:
        name, *version = todo.pop().split(" ")
        for entry in entries[name]:
            crate = (name, entry["version"])
            if (version and version[0] != entry["version"]) or crate in seen:
                continue
            seen.add(crate)
            if entry.get("source", "").startswith("registry"):
                found.add(crate)
            todo += [needed for needed in entry.get("dependencies", [])
                     if needed.split(" ")[0] not in test_only.get(name, ())]
    return found


def listed_crates(notices: str) -> set[Crate]:
    """Crates that a file written by this script covers."""
    return set(re.findall(r"^crate (\S+) (\S+) \|", notices, re.MULTILINE))


def test_only_dependencies(manifest: dict) -> set[str]:
    """Dependencies in a ``Cargo.toml`` that only its tests use."""
    return set(manifest.get("dev-dependencies", {})) - set(
        manifest.get("dependencies", {})) - set(manifest.get("build-dependencies", {}))


def fetch(url: str) -> bytes:
    """Download ``url``."""
    request = urllib.request.Request(url, headers={"User-Agent": "licence-notices"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def _crates_of(dist: Distribution) -> set[Crate]:
    """Every crate of an installed library: from its binaries, SBOM and Cargo.lock."""
    files = [Path(str(dist.locate_file(file))) for file in dist.files or []]
    found: set[Crate] = set()
    for file in files:
        if file.suffix in (".so", ".pyd"):
            found |= crates_in(file)
        elif "sboms" in file.parts:
            for part in json.loads(file.read_text(encoding="utf-8")).get("components", []):
                if (part.get("purl", "").startswith("pkg:cargo/")
                        and "download_url=file" not in part["purl"]
                        and "vcs_url" not in part["purl"]):
                    found.add((part["name"], part["version"]))
    if not found:
        return found
    name, version = dist.metadata["Name"], dist.version
    info = json.loads(fetch(f"https://pypi.org/pypi/{name}/{version}/json"))
    for item in info["urls"]:
        if item["packagetype"] == "sdist":
            with tarfile.open(fileobj=io.BytesIO(fetch(item["url"]))) as tar:
                locks = [m for m in tar.getmembers() if m.name.endswith("Cargo.lock")]
                manifests = [tomllib.loads(tar.extractfile(m).read().decode())
                             for m in tar.getmembers() if m.name.endswith("Cargo.toml")]
                bindings = {m["package"]["name"] for m in manifests
                            if "package" in m and "pyo3" in str(m.get("dependencies"))}
                test_only = {m["package"]["name"]: test_only_dependencies(m)
                             for m in manifests if "package" in m}
                for lock in locks:
                    text = tar.extractfile(lock).read().decode()
                    for package in bindings & set(re.findall(r'^name = "(.+)"$', text, re.M)):
                        found |= crates_in_lock(text, package, test_only)
    print(f"{name} {version}: {len(found)} crates", flush=True)
    return found


def _licence_of(crate: Crate) -> tuple[Crate, str, list[str]]:
    """The crate with its licence line and licence texts."""
    name, version = crate
    data = fetch(f"https://static.crates.io/crates/{name}/{name}-{version}.crate")
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        files = {m.name.split("/", 1)[1]: m for m in tar.getmembers() if m.isfile()}
        package = tomllib.loads(tar.extractfile(files["Cargo.toml"]).read().decode())["package"]
        texts = [tar.extractfile(member).read().decode("utf-8", "replace").strip()
                 for path, member in sorted(files.items())
                 if LICENCE_NAME.search(path.rsplit("/", 1)[-1]) and not path.endswith(CODE)]
    line = package.get("license") or f"see {package.get('license-file')}"
    if authors := ", ".join(package.get("authors", [])):
        line += f" | {authors}"
    return crate, line, [text for text in texts if text]


def notices(crates: Iterable[tuple[Crate, str, list[str]]], standard: dict[str, str]) -> str:
    """Write out the crates, printing each different licence text once.

    Args:
        crates: Crate, licence line and licence texts.
        standard: Text by SPDX name, for crates that come without one.
    """
    numbers: dict[str, int] = {}
    lines = []
    for (name, version), licence, texts in sorted(crates):
        if not texts:
            texts = [text for key, text in standard.items() if key in licence.split(" | ")[0]]
        if not texts:
            raise SystemExit(f"No licence text for {name} {version}: {licence}")
        if licence.startswith(("GPL", "AGPL")) and " OR " not in licence:
            raise SystemExit(f"{name} {version} is under the {licence}: not allowed")
        used = sorted({numbers.setdefault(text, len(numbers) + 1) for text in texts})
        lines.append(f"crate {name} {version} | {licence} | text {', '.join(map(str, used))}")
    parts = [INTRO, "\n".join(lines)]
    parts += [f"{'-' * 30} text {number} {'-' * 30}\n\n{text}" for text, number in numbers.items()]
    return "\n".join(line.rstrip() for line in "\n\n".join(parts).splitlines()) + "\n"


def main() -> None:
    """Collect the notices of every library in this environment."""
    crates = set().union(*(_crates_of(dist) for dist in distributions()))
    spdx = "https://raw.githubusercontent.com/spdx/license-list-data/v3.27.0/text/"
    standard = {name: fetch(f"{spdx}{name}.txt").decode().strip()
                for name in ("MIT", "Apache-2.0", "MPL-2.0", "BSD-2-Clause", "BSD-3-Clause",
                             "ISC", "Zlib", "CC0-1.0", "Unlicense", "BSL-1.0")}

    def collect(crate: Crate) -> tuple[Crate, str, list[str]] | None:
        try:
            return _licence_of(crate)
        except urllib.error.HTTPError as exc:   # not on crates.io, e.g. the library itself
            print(f"NOT FOUND {crate}: {exc}")
            return None

    with ThreadPoolExecutor(12) as pool:
        found = [item for item in pool.map(collect, sorted(crates)) if item]
    OUT.write_text(notices(found, standard), encoding="utf-8")
    print(f"{len(found)} of {len(crates)} crates written to {OUT}")


if __name__ == "__main__":
    main()
