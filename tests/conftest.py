# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Shared fixtures: repo root on sys.path and parsed config.

Inputs
------
``configs/run.json`` and the repository root.

Outputs
-------
Fixtures for the other test modules; it runs no test.

Usage
-----
Loaded by pytest.

Status
------
Test support.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def root() -> Path:
    """Return the absolute path of the repository root."""
    return ROOT


@pytest.fixture(scope="session")
def preds(root):
    """Return the frozen predictions (BTC and MSFT only if the private archives are present)."""
    from hash_utils import load_predictions

    return load_predictions(root)


def need_msft(preds) -> None:
    """Skip the calling test when the full predictions archive (not distributed) is absent."""
    if "MSFT_true_price" not in preds.files:
        pytest.skip("needs output/predictions.npz with MSFT, which is not distributed")


def need_btc(preds) -> None:
    """Skip the calling test when no predictions archive with BTC (not distributed) is present."""
    if "BTC_true_price" not in preds.files:
        pytest.skip("needs output/predictions_btc.npz (or predictions.npz), not distributed")


def need_btc_data(root: Path, *rels: str) -> None:
    """Skip the calling test when a BTC data file (not distributed, see data/README.md) is absent.

    Parameters
    ----------
    root : Path
        Repository root.
    *rels : str
        Paths relative to the root that the test reads; the default is the raw BTC series.
    """
    for rel in rels or ("data/btc_usd.csv",):
        if not (root / rel).is_file():
            pytest.skip(f"needs {rel}, which is not distributed (see data/README.md)")


@pytest.fixture(scope="session")
def cfg() -> dict:
    """Return the parsed configs/run.json."""
    return json.loads((ROOT / "configs" / "run.json").read_text(encoding="utf-8"))
