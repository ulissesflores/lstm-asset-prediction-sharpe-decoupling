# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Check the numbers the article prints against the frozen artifacts, and against the article.

Purpose
-------
The numbers the article prints are listed, with the expression that computes each one from the
frozen artifacts, in ``tests/test_paper_numbers.py`` (``PAPER_NUMBERS``) and in
``tests/test_paper_numbers_part2.py`` (``PART1_NUMBERS`` and ``PART2_NUMBERS``). This script runs
those two test modules (the artifact side) and, when the article's Markdown is given, checks that
every listed number is printed in it (the text side). A number that is in a test and not in the
article shows up here; the reverse (a number of the article that no test pins) is not checked by
this script.

Inputs
------
- the two test modules above and the frozen artifacts they read
- optional ``--paper PATH``: the Markdown of the article (not distributed in this version)

Outputs
-------
- the pytest report, then one line per number missing from the article, then a summary line;
  exit code 0 when every check holds, 1 otherwise

Usage
-----
``python -I verify_paper_numbers.py [--paper PATH]``

Status
------
Written on 2026-12-22, after the frozen results; a check of the printed numbers, post hoc.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory), ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
MODULES = ("test_paper_numbers", "test_paper_numbers_part2")


def load_rows() -> list[tuple[str, str, str]]:
    """Collect every ``(label, printed number, expression)`` row of the two test modules.

    Returns
    -------
    list of tuple
        The rows, in module order.
    """
    rows: list[tuple[str, str, str]] = []
    for name in MODULES:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tests" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for table in ("PAPER_NUMBERS", "PART1_NUMBERS", "PART2_NUMBERS"):
            rows += list(getattr(module, table, []))
    return rows


def _whole_number(form: str, text: str) -> bool:
    """Return True when ``form`` occurs in ``text`` as a whole number, not inside a longer one.

    Parameters
    ----------
    form : str
        One printed form of a number, such as ``0,5`` or ``1.309``.
    text : str
        The article text.

    Returns
    -------
    bool
        False when every occurrence is glued to a neighbouring digit, comma or dot-digit, so
        that ``0,5`` is not found inside ``10,52``.
    """
    pattern = r"(?<![\w,.])" + re.escape(form) + r"(?!\d)(?![,.]\d)"
    return re.search(pattern, text) is not None


def printed_forms(token: str) -> set[str]:
    """Return the ways the article may print one table token.

    The article drops the leading zero of correlations and *p*-values, writes a fraction as
    "16 de 20", uses the Unicode minus sign, and states the direction of a change in words.

    Parameters
    ----------
    token : str
        The number as the test table stores it.

    Returns
    -------
    set of str
        Spellings to look for in the article.
    """
    forms = {token, token.replace("-", "\u2212"), token.lstrip("-").lstrip("\u2212")}
    forms |= {f.replace("0,", ",") for f in list(forms) if f.lstrip("-\u2212").startswith("0,")}
    forms |= {f.replace("/", " de ") for f in list(forms)}
    return forms


def main(argv: list[str]) -> int:
    """Run the artifact side and, with ``--paper PATH``, the text side.

    Parameters
    ----------
    argv : list of str
        Command-line arguments.

    Returns
    -------
    int
        0 when every check holds, 1 otherwise.
    """
    import pytest

    rows = load_rows()
    status = int(
        pytest.main(
            [
                "-q",
                "-p",
                "no:cacheprovider",
                str(ROOT / "tests" / "test_paper_numbers.py"),
                str(ROOT / "tests" / "test_paper_numbers_part2.py"),
            ]
        )
    )
    missing = []
    if "--paper" in argv:
        text = Path(argv[argv.index("--paper") + 1]).read_text(encoding="utf-8")
        missing = [
            (label, token)
            for label, token, _ in rows
            if not any(_whole_number(form, text) for form in printed_forms(token))
        ]
        for label, token in missing:
            print(f"NOT IN THE ARTICLE: {label} ({token!r})")
    text_side = (
        f"{len(missing)} missing from the article"
        if "--paper" in argv
        else "article not checked (no --paper)"
    )
    print(f"paper numbers: {len(rows)} rows, artifact side exit {status}, {text_side}")
    return 1 if status or missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
