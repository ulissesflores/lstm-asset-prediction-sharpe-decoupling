# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""SHA-256 helper for the frozen data snapshots, and the loader of the frozen predictions.

Inputs
------
A file path (hashing) or ``output/predictions.npz`` (loader).

Outputs
-------
A SHA-256 hex digest, or the arrays of the frozen predictions.

Usage
-----
Imported by the scripts and tests of this package; it has no command line.

Status
------
Helper of Part I; post hoc.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 digest of a file, streamed in chunks.

    Parameters
    ----------
    path : Path
        File to hash.
    chunk_size : int, optional
        Bytes per read.

    Returns
    -------
    str
        SHA-256 hex digest.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def load_predictions(root: Path):
    """Load the frozen predictions: the full archive if present, otherwise the BTC part, if any.

    ``output/predictions.npz`` (both assets) holds the test-period close of both assets, which is
    provider data, so it is not distributed. ``output/predictions_btc.npz`` is its BTC part; it
    carries the BTC test-period close and is not distributed either. Both are in ``.gitignore``
    and outside the seal; a clean copy of the repository has neither.

    Parameters
    ----------
    root : Path
        Repository root.

    Returns
    -------
    numpy.lib.npyio.NpzFile or types.SimpleNamespace
        Archive with the ``BTC_*`` arrays and, only when the full archive is present, ``MSFT_*``;
        when neither file exists, an object whose ``files`` is the empty list.
    """
    for name in ("predictions.npz", "predictions_btc.npz"):
        if (root / "output" / name).is_file():
            return np.load(root / "output" / name)
    return SimpleNamespace(files=[])
