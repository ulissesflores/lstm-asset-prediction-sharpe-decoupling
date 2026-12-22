# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Track 2 comparator: identical, within tolerance and different retrainings are told apart.

Inputs
------
The frozen ``output/results.json``.

Outputs
-------
Pass or fail.

Usage
-----
python -I -m pytest -q tests/test_compare_track2.py

Status
------
Locks ``scripts/compare_track2.py`` on the frozen file itself, without retraining.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import compare_track2 as c2  # noqa: E402

FROZEN = json.loads((ROOT / "output" / "results.json").read_text(encoding="utf-8"))


def _first_float_path(node, path=()):
    """Return the key path of the first float leaf of a nested structure."""
    if isinstance(node, float):
        return path
    if isinstance(node, dict):
        for k, v in node.items():
            found = _first_float_path(v, (*path, k))
            if found is not None:
                return found
    return None


def _nudge(doc, path, factor):
    """Multiply the float at ``path`` by ``factor`` and return the modified copy."""
    out = copy.deepcopy(doc)
    node = out["assets"]["BTC"]
    for k in path[2:-1]:
        node = node[k]
    node[path[-1]] *= factor
    return out


def test_identical_retraining_is_reported_identical():
    """The frozen file against itself is identical for every asset."""
    lines, ok = c2.compare(copy.deepcopy(FROZEN), FROZEN, 1e-3)
    assert ok
    assert all("identical" in ln for ln in lines if not ln.startswith(" "))


def test_small_and_large_differences_are_told_apart():
    """A 1e-5 change is within 1e-3 and a 10% change is not."""
    path = _first_float_path(FROZEN["assets"]["BTC"], ("assets", "BTC"))
    assert path is not None
    small, ok_small = c2.compare(_nudge(FROZEN, path, 1 + 1e-5), FROZEN, 1e-3)
    large, ok_large = c2.compare(_nudge(FROZEN, path, 1.1), FROZEN, 1e-3)
    assert ok_small and any("within tolerance" in ln for ln in small)
    assert not ok_large and any("differs" in ln for ln in large)


def test_missing_asset_is_an_error():
    """A retraining without an asset of the frozen run fails."""
    partial = copy.deepcopy(FROZEN)
    del partial["assets"]["MSFT"]
    lines, ok = c2.compare(partial, FROZEN, 1e-3)
    assert not ok
    assert any("absent" in ln for ln in lines)
