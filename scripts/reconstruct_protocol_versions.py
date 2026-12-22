# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Rebuild the intermediate versions of the Part II protocol and check their hashes.

Purpose
-------
The protocol was amended five times by appending dated text. Each older version is therefore a
prefix of the current file, so it can be rebuilt byte for byte without a stored copy. This script
rebuilds the versions that the hash records of ``part2/`` refer to, and compares each rebuilt
version with the hash written in those records. Only two older versions are stored as files
(the text as first frozen and the text in force while the forecasts ran); the others are
rebuilt here.

Inputs
------
``part2/protocolo-parte-ii/PROTOCOLO-PARTE-II.md`` and the hash records
``CONGELAMENTO-2.sha256``, ``CONGELAMENTO-3.sha256`` and ``part2/parte-ii/CADEIA-1-codigo.sha256``.

Outputs
-------
One line per version on standard output; exit code 0 when every rebuilt version matches the
recorded hash, 1 otherwise. Nothing is written.

Usage
-----
``python scripts/reconstruct_protocol_versions.py`` from the repository root.

Status
------
Added after the pre-release review; it reads the frozen record and never changes it. Each
version below is the first N lines of the current protocol (the terminal newline is part of
the hashed bytes).

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL_DIR = ROOT / "part2" / "protocolo-parte-ii"
PROTOCOL = PROTOCOL_DIR / "PROTOCOLO-PARTE-II.md"
# (label, number of lines of the current protocol, record that holds the expected hash)
VERSIONS = (
    ("after amendment 1", 210, PROTOCOL_DIR / "CONGELAMENTO-2.sha256"),
    ("after amendment 2", 222, PROTOCOL_DIR / "CONGELAMENTO-3.sha256"),
    ("after amendment 3", 250, ROOT / "part2" / "parte-ii" / "CADEIA-1-codigo.sha256"),
)


def rebuilt_hash(n_lines: int) -> str:
    """Return the SHA-256 of the first ``n_lines`` lines of the current protocol.

    Parameters
    ----------
    n_lines : int
        Number of lines kept, counted with their line endings.

    Returns
    -------
    str
        Hexadecimal SHA-256 of the rebuilt bytes.
    """
    lines = PROTOCOL.read_bytes().splitlines(keepends=True)
    return hashlib.sha256(b"".join(lines[:n_lines])).hexdigest()


def recorded(record: Path, digest: str) -> bool:
    """Say whether a hash record lists ``digest`` against a protocol file.

    Parameters
    ----------
    record : pathlib.Path
        A ``sha256sum``-style record.
    digest : str
        Hash to look for.

    Returns
    -------
    bool
        True when a line of the record starts with the digest and names a protocol file.
    """
    for line in record.read_text(encoding="utf-8").splitlines():
        if line.startswith(digest) and "PROTOCOLO-PARTE-II" in line:
            return True
    return False


def main() -> int:
    """Rebuild each version, print the comparison and return the exit code."""
    status = 0
    for label, n_lines, record in VERSIONS:
        digest = rebuilt_hash(n_lines)
        ok = recorded(record, digest)
        status |= 0 if ok else 1
        print(f"{label}: first {n_lines} lines, sha256 {digest[:16]}, in {record.name}: {ok}")
    return status


if __name__ == "__main__":
    sys.exit(main())
