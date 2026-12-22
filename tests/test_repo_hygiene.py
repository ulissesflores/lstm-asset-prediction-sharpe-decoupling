# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Hygiene of the public tree: what must not be here, and that the README links resolve.

Purpose
-------
Pin the rules that keep the package clean: no agent instruction file, change log, roadmap, cache,
article PDF or DOCX in the tree; no personal absolute path in the files written for the package;
five READMEs that link to one another; every relative image and link of the READMEs points to a
file that exists, except the terminal recordings, which are produced after the final seal.

Inputs
------
The files of the repository.

Outputs
-------
A pytest report; no file is written.

Usage
-----
``python -m pytest tests/test_repo_hygiene.py -q`` from the repository root.

Status
------
Registered check, not tied to a section of the article.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", ".track2", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv"}
FORBIDDEN_NAMES = re.compile(r"(?i)^(claude|agents|changelog|roadmap)\.md$|^\.DS_Store$")
LANGS = ("README.md", "README.pt-BR.md", "README.es.md", "README.it.md", "README.he.md")
TARGET = re.compile(r'(?:src|srcset|href)="([^"#]+)"|\]\(([^)\s#]+)')
TEXT_SUFFIXES = {".py", ".md", ".json", ".toml", ".yml", ".yaml", ".txt", ".ipynb", ".cff", ".svg"}


def _files() -> list[Path]:
    """List every file of the tree except caches and the scratch directory of Track 2.

    Returns
    -------
    list of pathlib.Path
        The files, relative paths resolved against the repository root.
    """
    return [
        p
        for p in ROOT.rglob("*")
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS)
    ]


def test_no_forbidden_file_in_the_tree():
    """No agent instruction file, change log, roadmap or system file is distributed."""
    found = [str(p.relative_to(ROOT)) for p in _files() if FORBIDDEN_NAMES.match(p.name)]
    assert not found, found


def test_article_pdf_and_docx_only_under_docs_paper():
    """The article PDF and DOCX are distributed only as docs/paper/paper-final.* with the DOI."""
    found = sorted(
        p.relative_to(ROOT).as_posix()
        for p in _files()
        if p.suffix.lower() in {".pdf", ".docx"} and "docs" in p.relative_to(ROOT).parts
    )
    assert found == ["docs/paper/paper-final.docx", "docs/paper/paper-final.pdf"], found
    assert (ROOT / "docs/paper/paper-final.pdf").read_bytes()[:5] == b"%PDF-"


def test_no_personal_absolute_path_in_files_written_for_the_package():
    """The files that are not part of the frozen record carry no home-directory path."""
    pat = re.compile(r"/Users/|/home/[a-z]|C:\\Users")
    bad = []
    for p in _files():
        rel = p.relative_to(ROOT)
        if (
            rel.parts[0] == "part2"
            or p.suffix not in TEXT_SUFFIXES
            or rel.name == Path(__file__).name
        ):
            continue
        if pat.search(p.read_text(encoding="utf-8", errors="ignore")):
            bad.append(str(rel))
    assert not bad, bad


@pytest.mark.parametrize("name", LANGS)
def test_readme_exists_and_carries_the_language_selector(name):
    """Each of the five READMEs exists and shows the same selector."""
    text = (ROOT / name).read_text(encoding="utf-8")
    others = [other for other in LANGS if other != name]
    assert all(f"({other})" in text for other in others), name


@pytest.mark.parametrize("name", LANGS)
def test_readme_targets_resolve(name):
    """Every relative image, source and link of a README points to a file that exists."""
    text = (ROOT / name).read_text(encoding="utf-8")
    missing = []
    for a, b in TARGET.findall(text):
        target = a or b
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        if not (ROOT / target).exists():
            missing.append(target)
    assert not missing, missing


def test_article_number_check_matches_whole_numbers_only():
    """``verify_paper_numbers`` finds ``0,5`` as a number, not inside ``10,52``."""
    import sys

    sys.path.insert(0, str(ROOT))
    from verify_paper_numbers import _whole_number

    assert not _whole_number("0,5", "o erro foi de 10,52 pontos")
    assert _whole_number("0,5", "o erro foi de 0,5 ponto")
    assert _whole_number("1.309", "treino de 1.309 dias.")
    assert not _whole_number("1.30", "treino de 1.309 dias")
