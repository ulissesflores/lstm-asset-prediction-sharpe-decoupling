# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Lock the numbers of ``ERRATA.md`` to the frozen result table.

The errata states the pairs of series that the price MAPE and the normalized MAPE order opposite
when every day is counted (785, 749 and 6,265). They come from ``T-B-metricas.csv`` and are not
printed in the article, so they are checked here and not in the article-number tests.

Inputs
------
``part2/parte-ii/saida/resultados/T-B-metricas.csv`` and ``ERRATA.md``.

Outputs
-------
Pass or fail.

Usage
-----
python -I -m pytest -q tests/test_errata_numbers.py

Status
------
Added in version 1.0.1.

Author
------
Carlos Ulisses Flores, ORCID 0000-0002-6034-7765.
https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "part2" / "parte-ii" / "saida" / "resultados" / "T-B-metricas.csv"


def _reversed_pairs(column_price: str, column_norm: str) -> dict:
    """Return, per forecaster and in total, the pairs of series ordered opposite by two MAPEs."""
    table = pd.read_csv(TABLE)
    table["mape_sens"] = table["mape_n_sens"] / table["rho_sens"]
    counts = {}
    for name, group in table.groupby("previsor"):
        price = group[column_price].to_numpy()
        norm = group[column_norm].to_numpy()
        product = (price[:, None] - price[None, :]) * (norm[:, None] - norm[None, :])
        counts[name] = int((product < 0).sum()) // 2
    counts["all"] = sum(counts.values())
    return counts


def test_errata_every_day_counts():
    """785, 749 and 6265 count every day; the 945, 858 and 7363 of the article mix two samples."""
    wide = _reversed_pairs("mape_sens", "mape_n_sens")
    assert (wide["RW"], wide["LN"], wide["all"]) == (785, 749, 6265)
    mixed = _reversed_pairs("mape", "mape_n_def")
    assert (mixed["RW"], mixed["LN"], mixed["all"]) == (945, 858, 7363)
    primary = _reversed_pairs("mape_def", "mape_n_def")
    assert (primary["RW"], primary["LN"], primary["all"]) == (944, 859, 7357)


def test_errata_quotes_the_counts():
    """The errata text carries the three right values and the three printed ones."""
    text = (ROOT / "ERRATA.md").read_text(encoding="utf-8")
    for token in ("785", "749", "6,265", "945", "858", "7,363", "6.265", "7.363"):
        assert token in text, token
