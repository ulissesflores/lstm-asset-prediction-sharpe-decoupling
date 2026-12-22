# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""The intermediate versions of the Part II protocol rebuild to the recorded hashes.

Purpose
-------
Run ``scripts/reconstruct_protocol_versions.py`` and require that every rebuilt version matches
the hash in the frozen records.

Inputs
------
The frozen protocol and its hash records under ``part2/``.

Outputs
-------
A pytest report.

Usage
-----
``python -m pytest tests/test_protocol_versions.py -q`` from the repository root.

Status
------
Regression test added after the pre-release review.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_intermediate_protocol_versions_rebuild():
    """Every rebuilt version matches its recorded hash."""
    done = subprocess.run(
        [sys.executable, "-B", "-I", str(ROOT / "scripts" / "reconstruct_protocol_versions.py")],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stdout
    assert done.stdout.count(": True") == 3
