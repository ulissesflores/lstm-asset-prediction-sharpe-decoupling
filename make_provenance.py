# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Provenance seal: one SHA-256 chain hash over everything the repository distributes.

Usage:
    python make_provenance.py --build    # write manifest/SHA256SUMS.txt, output/provenance.json
                                         # and output/hash-chain.md
    python make_provenance.py --verify   # recompute and compare with the recorded seal
                                         # (exit code 1 on any difference)

What is sealed: every file under the repository root except the seal itself
(``output/provenance.json``, ``output/hash-chain.md``), caches, virtual environments, the scratch
directory of Track 2 (``.track2/``), the paper (``docs/paper/``), the demo recordings of the README
(``assets/demo/``, which show the seal and therefore cannot be inside it) and the files
``.gitignore`` keeps out (the BTC and MSFT price files a user may place in ``data/``, and the
predictions archives ``output/predictions.npz`` and ``output/predictions_btc.npz``, which hold the
test-period close).
The paper is outside the seal
because it cites the repository; the repository comes first.
The frozen results, the tables, the figures and the artwork are inside the seal; the predictions
archives (provider prices) and the demonstration recordings are outside it. Track 1 never
writes to ``output/``: it re-derives everything in a temporary directory.

The frozen record of Part II (``part2/``) is inside the seal too, file by file: protocol, code,
result tables, its own hash chain and the OpenTimestamps receipts (``*.ots``). Symbolic links are
never followed and never hashed: ``part2/repo`` points back to the repository root so that the
relative paths written in the Part II chain resolve in place, and following it would recurse and
count every file twice.

chain_hash = sha256 over, for each file in lexicographic path order, the path, a NUL byte, the
file's sha256 and a newline
(``manifest/SHA256SUMS.txt`` included, with the hash of its own final content).

``output/hash-chain.md`` also carries an "Informational (NOT hashed)" section with the Python and
library versions of the machine that built the seal: they vary by machine and are not part of it.

Inputs
------
Every file under the repository root except the exclusions listed above.

Outputs
-------
``manifest/SHA256SUMS.txt``, ``output/provenance.json`` and ``output/hash-chain.md`` with
``--build``; with ``--verify``, one line and the exit code.

Status
------
Integrity seal of the distribution; it seals files, not their scientific content.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

import hashlib
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
EXCLUDED_DIRS = {
    ".git",
    ".track2",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
}
# part2/repo is a link to the package root. Where a zip extractor or a system without symbolic
# links turns it into a plain file or a copy of the whole package, it must not enter the seal.
EXCLUDED_PREFIXES = ("docs/paper/", "assets/demo/", "part2/repo/")
EXCLUDED_FILES = {
    ".DS_Store",
    "output/provenance.json",
    "output/hash-chain.md",
    "part2/repo",
    # what .gitignore keeps out: provider price files a user may drop in
    "data/msft.csv",
    "data/msft_with_features.csv",
    "data/btc_usd.csv",
    "data/btc_with_features.csv",
    "output/predictions.npz",
    "output/predictions_btc.npz",
}
SUMS = "manifest/SHA256SUMS.txt"


def excluded(rel):
    """Say whether a relative posix path is outside the sealed set.

    Parameters
    ----------
    rel : str
        Path relative to the repository root, with forward slashes.

    Returns
    -------
    bool
        True for caches, virtual environments, Track 2 scratch, the paper and the seal itself.
    """
    parts = rel.split("/")
    return bool(
        EXCLUDED_DIRS & set(parts)
        or rel in EXCLUDED_FILES
        or rel.startswith(EXCLUDED_PREFIXES)
        or parts[-1] == ".DS_Store"
        or rel.endswith(".pyc")
    )


def files():
    """Return the sorted relative paths (posix) of every sealed file, SUMS excluded.

    Symbolic links, to files or to directories, are neither followed nor listed.
    """
    found = []
    for base, dirs, names in os.walk(ROOT, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(base) / d).is_symlink()]
        for name in names:
            path = Path(base) / name
            rel = path.relative_to(ROOT).as_posix()
            if path.is_file() and not path.is_symlink() and not excluded(rel) and rel != SUMS:
                found.append(rel)
    return sorted(found)


def sha(rel):
    """Return the SHA-256 of a file (path relative to the root), read in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(ROOT / rel, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def seal():
    """Compute the content of SHA256SUMS.txt and the chain hash.

    Returns
    -------
    tuple of (str, dict)
        The sums file content and ``{"chain_hash", "n_files", "files"}``.
    """
    paths = files()
    content = "".join(f"{sha(p)}  {p}\n" for p in paths)
    items = [{"file": p, "sha256": sha(p)} for p in paths]
    items.append({"file": SUMS, "sha256": hashlib.sha256(content.encode()).hexdigest()})
    items.sort(key=lambda i: i["file"])
    chain = hashlib.sha256()
    for i in items:
        chain.update(f"{i['file']}\0{i['sha256']}\n".encode())
    return content, {"chain_hash": chain.hexdigest(), "n_files": len(items), "files": items}


def informational():
    """Describe the machine that built the seal (not hashed; varies by machine)."""
    libs = []
    for name in ("numpy", "pandas", "scipy", "matplotlib", "scikit-learn", "pytest"):
        try:
            libs.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            libs.append(f"{name} (not installed)")
    return [
        "## Informational (NOT hashed)",
        "",
        f"- Python {platform.python_version()} on {platform.system()} {platform.machine()}",
        f"- {', '.join(libs)}",
        "- The environment of the frozen training run is in `requirements.lock`.",
    ]


def main():
    """Write the seal (``--build``) or check it (``--verify``); return 0 when it checks out."""
    content, current = seal()
    if "--build" in sys.argv:
        (ROOT / "manifest").mkdir(exist_ok=True)
        OUT.mkdir(exist_ok=True)
        (ROOT / SUMS).write_text(content, encoding="utf-8")
        _, current = seal()  # SHA256SUMS.txt was just written: recompute with its final hash
        (OUT / "provenance.json").write_text(
            json.dumps(current, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        lines = [
            "# Hash chain",
            "",
            f"chain_hash: `{current['chain_hash']}` ({current['n_files']} files)",
            "",
            "Verify: `python make_provenance.py --verify`",
            "",
            *informational(),
            "",
        ]
        (OUT / "hash-chain.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"seal written: {current['chain_hash']} ({current['n_files']} files)")
        return 0
    recorded = json.loads((OUT / "provenance.json").read_text(encoding="utf-8"))
    problems = []
    if (ROOT / SUMS).read_text(encoding="utf-8") != content:
        problems.append("SHA256SUMS.txt DIFFERS from the current content of the files")
    if recorded != json.loads(json.dumps(current)):
        before = {i["file"]: i["sha256"] for i in recorded.get("files", [])}
        now = {i["file"]: i["sha256"] for i in current["files"]}
        diff = sorted(k for k in before.keys() | now.keys() if before.get(k) != now.get(k))
        problems.append(
            "seal DIFFERS in: " + ", ".join(diff[:50]) + (" ..." if len(diff) > 50 else "")
            if diff
            else "output/provenance.json differs from the current seal (chain hash or count)"
        )
    summary = (OUT / "hash-chain.md").read_text(encoding="utf-8")
    if f"chain_hash: `{current['chain_hash']}` ({current['n_files']} files)" not in summary:
        problems.append("output/hash-chain.md does not show the current chain hash")
    if problems:
        print("\n".join(problems))
        return 1
    print(f"provenance verified: {current['chain_hash']} ({current['n_files']} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
