# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""The seal verifier fails when any of its three representations is inconsistent.

Purpose
-------
Build the seal over a throw-away tree and corrupt, one at a time, the manifest, the recorded file
list and the human-readable summary: each corruption must make ``--verify`` exit with 1, and the
untouched tree must exit with 0.

Inputs
------
``make_provenance.py`` of the repository, copied into a temporary directory with three files.

Outputs
-------
A pytest report; nothing is written outside the temporary directory.

Usage
-----
``python -m pytest tests/test_provenance.py -q`` from the repository root.

Status
------
Regression test of the verifier; not tied to a section of the article.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "make_provenance.py"


def _run(tree: Path, flag: str) -> int:
    """Run ``make_provenance.py`` inside a tree and return its exit code.

    Parameters
    ----------
    tree : pathlib.Path
        Directory that holds a copy of the script.
    flag : str
        ``--build`` or ``--verify``.

    Returns
    -------
    int
        The exit code of the script.
    """
    done = subprocess.run(
        [sys.executable, "-B", "-I", str(tree / "make_provenance.py"), flag],
        capture_output=True,
        text=True,
        cwd=tree,
    )
    return done.returncode


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """Return a sealed throw-away tree.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.

    Returns
    -------
    pathlib.Path
        The tree, already built.
    """
    shutil.copy(SRC, tmp_path / "make_provenance.py")
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("beta\n", encoding="utf-8")
    assert _run(tmp_path, "--build") == 0
    return tmp_path


def test_untouched_tree_verifies(tree):
    """A freshly built seal verifies."""
    assert _run(tree, "--verify") == 0


def test_changed_file_fails(tree):
    """Changing a sealed file breaks the seal."""
    (tree / "a.txt").write_text("changed\n", encoding="utf-8")
    assert _run(tree, "--verify") == 1


def test_changed_manifest_fails(tree):
    """Editing the manifest fails, even when the files are untouched."""
    sums = tree / "manifest" / "SHA256SUMS.txt"
    sums.write_text(sums.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert _run(tree, "--verify") == 1


def test_changed_recorded_file_list_fails(tree):
    """Editing the recorded list while keeping the chain hash fails."""
    record = tree / "output" / "provenance.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["files"][0]["sha256"] = "0" * 64
    record.write_text(json.dumps(data), encoding="utf-8")
    assert _run(tree, "--verify") == 1


def test_changed_summary_fails(tree):
    """A summary that shows another chain hash fails."""
    summary = tree / "output" / "hash-chain.md"
    summary.write_text(
        summary.read_text(encoding="utf-8").replace("chain_hash: `", "chain_hash: `0")
    )
    assert _run(tree, "--verify") == 1
