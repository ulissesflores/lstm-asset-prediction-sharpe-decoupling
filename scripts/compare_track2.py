# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Track 2: compare a retraining in ``.track2/`` with the frozen ``output/results.json``.

Inputs
------
``.track2/results.json`` (written by ``scripts/run_experiment.py --out-dir .track2``) and the frozen
``output/results.json``.

Outputs
-------
One line per asset: ``identical`` (worst relative deviation below ``1e-9``), ``within tolerance``
(below ``--rtol``) or ``differs``. A different structure (missing asset or key) is an error.

Usage: python scripts/compare_track2.py [--rtol 1e-3] [--dir .track2]
Exit code: 0 when the structures match and every compared asset is within ``--rtol``; 1 otherwise.

Status
------
Companion of Track 2 (``REPRODUCIBILITY.md``); post hoc. A retraining on other hardware or another
TensorFlow build is not expected to be bit-identical, so differences are training variance only
after the data hashes and library versions have been checked; this script measures them, it does
not explain them.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import derive_results as dr

ROOT = Path(__file__).resolve().parent.parent


def compare(retrained: dict, frozen: dict, rtol: float) -> tuple[list[str], bool]:
    """Compare two ``results.json`` structures asset by asset.

    Parameters
    ----------
    retrained : dict
        Parsed ``results.json`` of the retraining.
    frozen : dict
        Parsed frozen ``output/results.json``.
    rtol : float
        Relative tolerance for a float to count as unchanged.

    Returns
    -------
    tuple of (list of str, bool)
        One report line per asset, and whether every asset is within the tolerance.
    """
    lines, ok = [], True
    old = dr.RTOL
    dr.RTOL = rtol
    try:
        for name in sorted(frozen["assets"]):
            if name not in retrained.get("assets", {}):
                lines.append(f"{name}: absent from the retraining")
                ok = False
                continue
            cmp_ = dr.Comparison()
            cmp_.walk(retrained["assets"][name], frozen["assets"][name], name)
            if cmp_.mismatches:
                status, ok = "differs", False
            else:
                status = "identical" if cmp_.worst < 1e-9 else "within tolerance"
            lines.append(
                f"{name}: {status} ({cmp_.compared} values, worst relative deviation "
                f"{cmp_.worst:.2e}, tolerance {rtol:.0e})"
            )
            lines.extend(f"  {m}" for m in cmp_.mismatches[:5])
    finally:
        dr.RTOL = old
    return lines, ok


def main(argv: list[str] | None = None) -> int:
    """Compare ``.track2/results.json`` with the frozen results and return the exit code."""
    parser = argparse.ArgumentParser(
        description="Compare a Track 2 retraining with the frozen run."
    )
    parser.add_argument("--rtol", type=float, default=1e-3, help="relative tolerance")
    parser.add_argument("--dir", type=Path, default=ROOT / ".track2", help="retraining directory")
    args = parser.parse_args(argv)
    path = args.dir / "results.json"
    if not path.is_file():
        print(f"no retraining found at {path}")
        return 1
    retrained = json.loads(path.read_text(encoding="utf-8"))
    frozen = json.loads((ROOT / "output" / "results.json").read_text(encoding="utf-8"))
    lines, ok = compare(retrained, frozen, args.rtol)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
