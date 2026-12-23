# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""The numbers the paper prints are checked against the frozen artifacts.

Each row of ``PAPER_NUMBERS`` is ``(label, number as the paper writes it, expression)``. The
expression is evaluated against the frozen ``results.json``, ``multiseed.json`` and
``predictions.npz``, rounded to the number of decimals the paper prints, and compared with the
printed number. The paper writes decimals with a comma; the tokens below keep that notation.

A row that fails is a divergence between the paper and the artifact: it is listed in
``DIVERGENCES`` as a strict ``xfail`` (it turns red the day the paper or the artifact is
corrected), never silently loosened.

The tests at the bottom lock the numbers that the README quotes, in all five languages, Part II
included (its numbers come from the frozen aggregates in ``part2/``).

Outputs
-------
Pass, fail or skip, each skip naming the missing file.

Usage
-----
python -I -m pytest -q tests/test_paper_numbers.py

Status
------
Locks the numbers printed in the article and in the README to the frozen files.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd
import pytest
from hash_utils import load_predictions

ROOT = Path(__file__).resolve().parent.parent

PAPER_NUMBERS = [
    ("archival MAPE BTC 10,26", "10,26", "BTC['archival_reference']['mape_norm_pct']"),
    ("archival MAPE MSFT 16,25", "16,25", "MSFT['archival_reference']['mape_norm_pct']"),
    ("archival sharpe BTC 0,0064", "0,0064", "BTC['archival_reference']['sharpe_price_nbstyle']"),
    (
        "archival sharpe MSFT -0,0322",
        "-0,0322",
        "MSFT['archival_reference']['sharpe_price_nbstyle']",
    ),
    ("archival RMSE BTC 0,368", "0,368", "BTC['archival_reference']['rmse_norm']"),
    ("replica RMSE norm BTC 0,404", "0,404", "BTC['replicated_normalized_scale']['rmse']"),
    ("replica MAPE norm BTC 10,59", "10,59", "BTC['replicated_normalized_scale']['mape_pct']"),
    ("replica MAPE price BTC 10,49", "10,49", "BTC['price_scale']['mape_pct']"),
    ("replica MAPE norm MSFT 11,79", "11,79", "MSFT['replicated_normalized_scale']['mape_pct']"),
    ("replica MAPE price MSFT 10,03", "10,03", "MSFT['price_scale']['mape_pct']"),
    ("ms norm BTC mean 12,24", "12,24", "pa['BTC']['mape_norm_pct']['mean']"),
    ("ms norm BTC std 1,26", "1,26", "pa['BTC']['mape_norm_pct']['std']"),
    ("ms norm MSFT mean 13,70", "13,70", "pa['MSFT']['mape_norm_pct']['mean']"),
    ("ms norm MSFT std 2,10", "2,10", "pa['MSFT']['mape_norm_pct']['std']"),
    ("ms price BTC mean 12,13", "12,13", "pa['BTC']['mape_price_pct']['mean']"),
    ("ms price BTC std 1,25", "1,25", "pa['BTC']['mape_price_pct']['std']"),
    ("ms price MSFT mean 11,63", "11,63", "pa['MSFT']['mape_price_pct']['mean']"),
    ("ms price MSFT std 1,78", "1,78", "pa['MSFT']['mape_price_pct']['std']"),
    ("ordering norm frac 16/20", "16/20", "o['norm']['frac_seeds_btc_lower']"),
    ("ordering norm t p=0,007", "0,007", "o['norm']['ttest_pvalue']"),
    ("ordering norm wilcoxon p=0,008", "0,008", "o['norm']['wilcoxon_pvalue']"),
    ("ordering price frac 9/20 btc lower", "9/20", "o['price']['frac_seeds_btc_lower']"),
    ("ordering price t p=0,26", "0,26", "o['price']['ttest_pvalue']"),
    ("naive MAPE BTC 3,31", "3,31", "nbB['naive_price']['mape_pct']"),
    ("naive MAPE MSFT 1,40", "1,40", "nbM['naive_price']['mape_pct']"),
    ("model common MAPE BTC 10,51", "10,51", "nbB['model_price']['mape_pct']"),
    ("model common MAPE MSFT 10,04", "10,04", "nbM['model_price']['mape_pct']"),
    ("T1 RMSE BTC 7.649", "7.649", "nbB['model_price']['rmse']"),
    ("T1 naive RMSE BTC 1.270", "1.270", "nbB['naive_price']['rmse']"),
    ("T1 MAE BTC 3.678", "3.678", "nbB['model_price']['mae']"),
    ("T1 naive MAE BTC 676", "676", "nbB['naive_price']['mae']"),
    ("T1 RMSE MSFT 27,18", "27,18", "nbM['model_price']['rmse']"),
    ("T1 naive RMSE MSFT 3,57", "3,57", "nbM['naive_price']['rmse']"),
    ("T1 MAE MSFT 20,88", "20,88", "nbM['model_price']['mae']"),
    ("T1 naive MAE MSFT 2,47", "2,47", "nbM['naive_price']['mae']"),
    ("MASE BTC 36,6", "36,6", "BTC['mase']['mase']"),
    ("MASE MSFT 34,6", "34,6", "MSFT['mase']['mase']"),
    ("MAE ratio BTC 5,44", "5,44", "nbB['model_price']['mae'] / nbB['naive_price']['mae']"),
    ("MAE ratio MSFT 8,46", "8,46", "nbM['model_price']['mae'] / nbM['naive_price']['mae']"),
    (
        "MASE naive BTC 6,73",
        "6,73",
        "nbB['naive_price']['mae'] / (SM.loc['BTC', 'MAE_price'] / BTC['mase']['mase'])",
    ),
    (
        "MASE naive MSFT 4,09",
        "4,09",
        "nbM['naive_price']['mae'] / (SM.loc['MSFT', 'MAE_price'] / MSFT['mase']['mase'])",
    ),
    ("DM sq12 BTC 2,70", "2,70", "dmB['squared_hac12']['dm_stat']"),
    ("DM sq20 BTC 2,16", "2,16", "dmB['squared_hac20']['dm_stat']"),
    ("DM sq12 MSFT 5,30", "5,30", "dmM['squared_hac12']['dm_stat']"),
    ("DM sq20 MSFT 4,21", "4,21", "dmM['squared_hac20']['dm_stat']"),
    ("DM ape12 BTC 4,32", "4,32", "dmB['ape_hac12']['dm_stat']"),
    ("DM ape20 BTC 3,43", "3,43", "dmB['ape_hac20']['dm_stat']"),
    ("DM ape12 MSFT 8,15", "8,15", "dmM['ape_hac12']['dm_stat']"),
    ("DM ape20 MSFT 6,47", "6,47", "dmM['ape_hac20']['dm_stat']"),
    ("dir sym BTC 49,5%", "49,5%", "dsB['hit_rate']"),
    ("dir sym MSFT 47,3%", "47,3%", "dsM['hit_rate']"),
    ("PT z BTC -0,46", "-0,46", "dsB['pt_stat']"),
    ("PT p BTC 0,65", "0,65", "dsB['pt_pvalue']"),
    ("PT z MSFT -1,82", "-1,82", "dsM['pt_stat']"),
    ("PT p MSFT 0,069", "0,069", "dsM['pt_pvalue']"),
    ("always-up BTC 53,1%", "53,1%", "dsB['always_up_rate']"),
    ("always-up MSFT 55,8%", "55,8%", "dsM['always_up_rate']"),
    (
        "LC frac long MSFT 2,7%",
        "2,7%",
        "MSFT['strategies']['long_cash_exposure']['frac_days_long']",
    ),
    (
        "LC frac long BTC 36,9%",
        "36,9%",
        "BTC['strategies']['long_cash_exposure']['frac_days_long']",
    ),
    ("LS sharpe BTC +0,018", "+0,018", "lsB['0bps']['sharpe_daily']"),
    ("LS sharpe MSFT -0,008", "-0,008", "lsM['0bps']['sharpe_daily']"),
    ("LS block lo BTC -0,078", "-0,078", "lsB['0bps']['sharpe_daily_ci95_block'][0]"),
    ("LS block hi BTC +0,101", "+0,101", "lsB['0bps']['sharpe_daily_ci95_block'][1]"),
    ("LS block lo MSFT -0,136", "-0,136", "lsM['0bps']['sharpe_daily_ci95_block'][0]"),
    ("LS block hi MSFT +0,108", "+0,108", "lsM['0bps']['sharpe_daily_ci95_block'][1]"),
    ("LS cumret 0bps BTC -17,1%", "-17,1%", "lsB['0bps']['cumulative_return']"),
    ("LS cumret 0bps MSFT -19,5%", "-19,5%", "lsM['0bps']['cumulative_return']"),
    ("LS cumret 25bps BTC -49,8%", "-49,8%", "lsB['25bps']['cumulative_return']"),
    ("LS cumret 25bps MSFT -32,1%", "-32,1%", "lsM['25bps']['cumulative_return']"),
    ("LC sharpe BTC 0,129", "0,129", "lcB['sharpe_daily']"),
    ("LC sharpe MSFT 0,069", "0,069", "lcM['sharpe_daily']"),
    ("BH sharpe BTC 0,094", "0,094", "bhB['sharpe_daily']"),
    ("BH sharpe MSFT 0,078", "0,078", "bhM['sharpe_daily']"),
    ("LC ci lo BTC +0,055", "+0,055", "lcB['sharpe_daily_ci95_block'][0]"),
    ("LC ci hi BTC +0,199", "+0,199", "lcB['sharpe_daily_ci95_block'][1]"),
    ("LC ci lo MSFT +0,014", "+0,014", "lcM['sharpe_daily_ci95_block'][0]"),
    ("LC ci hi MSFT +0,112", "+0,112", "lcM['sharpe_daily_ci95_block'][1]"),
    ("BH ci lo BTC +0,011", "+0,011", "bhB['sharpe_daily_ci95_block'][0]"),
    ("BH ci hi BTC +0,184", "+0,184", "bhB['sharpe_daily_ci95_block'][1]"),
    ("BH ci lo MSFT +0,018", "+0,018", "bhM['sharpe_daily_ci95_block'][0]"),
    ("BH ci hi MSFT +0,159", "+0,159", "bhM['sharpe_daily_ci95_block'][1]"),
    ("LC cumret BTC +531,7%", "+531,7%", "lcB['cumulative_return']"),
    ("BH cumret BTC +539,8%", "+539,8%", "bhB['cumulative_return']"),
    (
        "unit factor BTC 1,010",
        "1,010",
        "BTC['replicated_normalized_scale']['mape_pct'] / BTC['price_scale']['mape_pct']",
    ),
    (
        "unit factor MSFT 1,176",
        "1,176",
        "MSFT['replicated_normalized_scale']['mape_pct'] / MSFT['price_scale']['mape_pct']",
    ),
    (
        "plain mean of w BTC 1,016",
        "1,016",
        "float((NPZ['BTC_true_price'] / (NPZ['BTC_true_price'] - 178.103)).mean())",
    ),
    (
        "plain mean of w MSFT 1,215",
        "1,215",
        "float((NPZ['MSFT_true_price'] / (NPZ['MSFT_true_price'] - 29.8239)).mean())",
    ),
    (
        "LC cumret BTC 25bps +399,8%",
        "+399,8%",
        "BTC['strategies']['long_cash_described']['25bps']['cumulative_return']",
    ),
    (
        "LC cumret MSFT 25bps +23,5%",
        "+23,5%",
        "MSFT['strategies']['long_cash_described']['25bps']['cumulative_return']",
    ),
    ("BH multiplier BTC (text)", "6,40", "1 + bhB['cumulative_return']"),
    ("LC multiplier BTC (text)", "6,32", "1 + lcB['cumulative_return']"),
    ("BH multiplier MSFT (text)", "2,18", "1 + bhM['cumulative_return']"),
    ("LC multiplier MSFT (text)", "1,30", "1 + lcM['cumulative_return']"),
    ("LC cumret MSFT +30,5%", "+30,5%", "lcM['cumulative_return']"),
    ("BH cumret MSFT +118,1%", "+118,1%", "bhM['cumulative_return']"),
    ("LC-BH diff BTC +0,036", "+0,036", "dfB['diff']"),
    ("LC-BH lo BTC -0,045", "-0,045", "dfB['ci95'][0]"),
    ("LC-BH hi BTC +0,109", "+0,109", "dfB['ci95'][1]"),
    ("LC-BH diff MSFT -0,009", "-0,009", "dfM['diff']"),
    ("LC-BH lo MSFT -0,126", "-0,126", "dfM['ci95'][0]"),
    ("LC-BH hi MSFT +0,083", "+0,083", "dfM['ci95'][1]"),
    ("ms LS sharpe BTC mean +0,004", "+0,004", "pa['BTC']['sharpe_ls_daily']['mean']"),
    ("ms LS sharpe BTC std 0,013", "0,013", "pa['BTC']['sharpe_ls_daily']['std']"),
    ("ms LS sharpe MSFT mean -0,022", "-0,022", "pa['MSFT']['sharpe_ls_daily']['mean']"),
    ("ms LS sharpe MSFT std 0,018", "0,018", "pa['MSFT']['sharpe_ls_daily']['std']"),
    ("ms LS pos frac BTC 70%", "70%", "MS['sharpe_ls_sign_positive_frac']['BTC']"),
    ("ms LS pos frac MSFT 0%", "0%", "MS['sharpe_ls_sign_positive_frac']['MSFT']"),
    ("corr yest BTC 0,9794", "0,9794", "pB['corr_vs_yesterday']"),
    ("corr today BTC 0,9778", "0,9778", "pB['corr_vs_today']"),
    ("corr yest MSFT 0,9838", "0,9838", "pM['corr_vs_yesterday']"),
    ("corr today MSFT 0,9803", "0,9803", "pM['corr_vs_today']"),
    ("rmse yest BTC 7.589", "7.589", "pB['rmse_vs_yesterday']"),
    ("rmse today BTC 7.649", "7.649", "pB['rmse_vs_today']"),
    ("rmse yest MSFT 26,77", "26,77", "pM['rmse_vs_yesterday']"),
    ("rmse today MSFT 27,18", "27,18", "pM['rmse_vs_today']"),
    ("peak true 63.503", "63.503", "pk['real_peak_price']"),
    ("peak pred same day 35.814", "35.814", "pk['pred_on_real_peak_day']"),
    ("peak err -43,6%", "-43,6%", "pk['error_on_real_peak_day_pct']"),
    ("pred max 39.123", "39.123", "pk['pred_max_price']"),
    ("true on pred-max day 61.573", "61.573", "pk['true_on_pred_max_day']"),
    ("scaled max BTC 3,34", "3,34", "float(NPZ['BTC_y_test_scaled'].max())"),
    ("scaled max MSFT 2,83", "2,83", "float(NPZ['MSFT_y_test_scaled'].max())"),
    ("pred-max/real-peak -38%", "-38%", "(pk['pred_max_price'] / pk['real_peak_price'] - 1) * 100"),
]

# Rows whose printed number does not match the frozen artifact: label -> reason.
DIVERGENCES: dict[str, str] = {}


def _part2_names() -> dict:
    """Return the Part II aggregates: the whole file, the forecasters and the protocol verdicts."""
    path = ROOT / "part2" / "parte-ii" / "saida" / "texto" / "numeros-parte-ii.json"
    p2 = json.loads(path.read_text(encoding="utf-8"))
    verdicts = {row["afirmacao"]: json.loads(row["detalhe"]) for row in p2["T-C"]}
    return {"P2": p2, "PV": p2["previsores"], "TC": verdicts, "INV": _every_day_inversions()}


def _every_day_inversions() -> dict:
    """Return the pairs of series ordered opposite by price and normalized MAPE, every day counted.

    Both MAPEs use the days on which the price differs from the window minimum (columns
    ``mape_n_sens`` and ``rho_sens`` of ``T-B-metricas.csv``; the price MAPE is their ratio).
    Keys are the forecaster codes plus ``"all"`` for the sum over the eight.
    """
    table = pd.read_csv(ROOT / "part2" / "parte-ii" / "saida" / "resultados" / "T-B-metricas.csv")
    counts = {}
    for name, group in table.groupby("previsor"):
        norm = group.mape_n_sens.to_numpy()
        price = norm / group.rho_sens.to_numpy()
        dp = price[:, None] - price[None, :]
        dn = norm[:, None] - norm[None, :]
        counts[name] = int(((dp * dn < 0).sum()) // 2)
    counts["all"] = sum(counts.values())
    return counts


@pytest.fixture(scope="module")
def ns() -> dict:
    """Return the names the table expressions use, loaded from the frozen artifacts."""
    results = json.loads((ROOT / "output" / "results.json").read_text(encoding="utf-8"))
    ms = json.loads((ROOT / "output" / "multiseed.json").read_text(encoding="utf-8"))
    btc, msft = results["assets"]["BTC"], results["assets"]["MSFT"]
    strat_b, strat_m = btc["strategies"], msft["strategies"]
    return {
        "BTC": btc,
        "MSFT": msft,
        "MS": ms,
        "NPZ": load_predictions(ROOT),
        "SM": pd.read_csv(ROOT / "output" / "tables" / "summary_metrics.csv").set_index("Ativo"),
        "pa": ms["per_asset"],
        "o": ms["ordering_btc_vs_msft"],
        "nbB": btc["naive_baseline_common_support"],
        "nbM": msft["naive_baseline_common_support"],
        "dmB": btc["diebold_mariano_vs_naive"],
        "dmM": msft["diebold_mariano_vs_naive"],
        "dsB": btc["directional_symmetric"],
        "dsM": msft["directional_symmetric"],
        "lsB": strat_b["long_short_executed"],
        "lsM": strat_m["long_short_executed"],
        "lcB": strat_b["long_cash_described"]["0bps"],
        "lcM": strat_m["long_cash_described"]["0bps"],
        "bhB": strat_b["buy_and_hold"]["0bps"],
        "bhM": strat_m["buy_and_hold"]["0bps"],
        "dfB": strat_b["long_cash_vs_bh_sharpe_diff"],
        "dfM": strat_m["long_cash_vs_bh_sharpe_diff"],
        "pB": btc["persistence"],
        "pM": msft["persistence"],
        "pk": btc["peak_analysis"],
        "HB": json.loads((ROOT / "data" / "historical_bound.json").read_text(encoding="utf-8")),
        **_part2_names(),
    }


def _parse(token: str) -> tuple[float, int, bool]:
    """Parse a printed number into (value, decimals, is_percent).

    The paper writes ``7.649`` for 7649 (thousands dot) and ``0,018`` for 0.018.
    """
    pct = token.endswith("%")
    text = token.rstrip("%").lstrip("+")
    if "," in text:
        decimals = len(text.split(",")[1])
        text = text.replace(".", "").replace(",", ".")
    else:
        decimals = 0
        text = text.replace(".", "")
    return float(text), decimals, pct


def _skip_if_input_missing(expr: str, ns: dict) -> None:
    """Skip when ``expr`` reads a file that is not distributed and is absent."""
    files = ns["NPZ"].files
    for asset in ("BTC", "MSFT"):
        if f"NPZ['{asset}_" in expr and f"{asset}_true_price" not in files:
            pytest.skip(f"needs the {asset} predictions archive, which is not distributed")
    if "btc_usd.csv" in expr and not (ROOT / "data" / "btc_usd.csv").is_file():
        pytest.skip("needs data/btc_usd.csv, which is not distributed (see data/README.md)")


@pytest.mark.parametrize(
    ("label", "token", "expr"),
    [
        pytest.param(*row, marks=pytest.mark.xfail(strict=True, reason=DIVERGENCES[row[0]]))
        if row[0] in DIVERGENCES
        else pytest.param(*row)
        for row in PAPER_NUMBERS
    ],
    ids=[row[0] for row in PAPER_NUMBERS],
)
def test_paper_number_matches_artifact(ns, label, token, expr):
    """The number the paper prints equals the artifact value rounded the way the paper rounds."""
    _skip_if_input_missing(expr, ns)
    value = eval(expr, {"float": float}, ns)  # noqa: S307  (expressions are the table above)
    if "/" in token:
        num, den = token.split("/")
        assert value == int(num) / int(den)
        return
    printed, decimals, pct = _parse(token)
    scale = min((1, 100), key=lambda k: abs(value * k - printed)) if pct else 1
    assert float(f"{value * scale:.{decimals}f}") == printed, (label, value)


def test_diebold_mariano_p_values(ns):
    """Every HAC Diebold-Mariano test rejects equality at 5%; percentage loss at 0.1%."""
    for dm in (ns["dmB"], ns["dmM"]):
        assert all(dm[k]["pvalue"] < 0.05 for k in ("squared_hac12", "squared_hac20"))
        assert all(dm[k]["pvalue"] < 1e-3 for k in ("ape_hac12", "ape_hac20"))


def test_long_cash_vs_buy_and_hold_not_significant(ns):
    """The paired block-bootstrap difference of Sharpe ratios is not significant in either asset."""
    assert ns["dfB"]["significant"] is False
    assert ns["dfM"]["significant"] is False


def test_data_and_split_facts(ns):
    """Sample sizes, split and dates the paper states in its data section."""
    btc, msft, npz = ns["BTC"], ns["MSFT"], ns["NPZ"]
    assert btc["n_obs_after_dropna"] == msft["n_obs_after_dropna"] == 1870
    assert btc["train_size"] == msft["train_size"] == 1309
    assert btc["n_test_predictions"] == msft["n_test_predictions"] == 551
    assert btc["date_range"] == ["2014-01-31", "2021-07-06"]
    if "BTC_test_dates" in npz.files:  # the BTC predictions are not distributed
        assert str(npz["BTC_test_dates"][0]) == "2019-04-30"
        assert str(npz["BTC_test_dates"][-1]) == "2021-07-06"
    assert btc["strategies"]["long_cash_exposure"]["last_long_day"] == "2020-11-30"
    assert msft["strategies"]["long_cash_exposure"]["last_long_day"] == "2020-03-17"
    assert (btc["peak_analysis"]["real_peak_date"], btc["peak_analysis"]["pred_max_date"]) == (
        "2021-04-13",
        "2021-04-16",
    )


def test_multiseed_spread_and_archival_inside_range(ns):
    """Seed spread is 1.2 to 2.1 points; the archived numbers sit inside the 20-seed range."""
    per_asset = ns["pa"]
    stds = [
        per_asset[a][k]["std"] for a in ("BTC", "MSFT") for k in ("mape_norm_pct", "mape_price_pct")
    ]
    assert 1.15 <= min(stds) <= 1.25
    assert 2.05 <= max(stds) <= 2.15
    table = pd.read_csv(ROOT / "output" / "tables" / "multiseed_metrics.csv")
    archival = {
        "BTC": (0.3682649342999943, 10.25914901137312, 0.0064),
        "MSFT": (0.42304925194390164, 16.251900921605056, -0.0322),
    }
    for asset, (rmse, mape, sharpe) in archival.items():
        sub = table[table["asset"] == asset]
        assert sub["rmse_norm"].min() <= rmse <= sub["rmse_norm"].max()
        assert sub["mape_norm_pct"].min() <= mape <= sub["mape_norm_pct"].max()
        assert sub["sharpe_ls_daily"].min() <= sharpe <= sub["sharpe_ls_daily"].max()
    assert len(table) == 40
    assert sorted(table["seed"].unique().tolist()) == list(range(1, 21))


def test_archival_gap_is_more_extreme_than_every_paired_retraining_gap():
    """The archived BTC-minus-MSFT normalized MAPE gap lies below all 20 paired retraining gaps.

    Each archived metric sits inside its marginal 20-seed range, but the archived paired gap
    (-5.99 points) is more extreme than the most negative retraining gap (-5.23, seed 14), so the
    marginal ranges do not establish joint typicality of the archived run.
    """
    table = pd.read_csv(ROOT / "output" / "tables" / "multiseed_metrics.csv")
    btc = table[table["asset"] == "BTC"].set_index("seed")["mape_norm_pct"]
    msft = table[table["asset"] == "MSFT"].set_index("seed")["mape_norm_pct"]
    gaps = (btc - msft).sort_values()
    archival_gap = 10.25914901137312 - 16.251900921605056
    assert round(archival_gap, 2) == -5.99
    assert (int(gaps.index[0]), round(float(gaps.iloc[0]), 2)) == (14, -5.23)
    assert archival_gap < gaps.min()
    assert len(gaps) == 20


def test_network_price_mape_multiple_of_naive_across_seeds():
    """Across 20 seeds the network's price MAPE is 3.0-4.3x (BTC), 5.8-11.0x (MSFT) the naive's."""
    naive = pd.read_csv(ROOT / "output" / "tables" / "summary_metrics.csv").set_index("Ativo")[
        "MAPE_naive_price_pct"
    ]
    table = pd.read_csv(ROOT / "output" / "tables" / "multiseed_metrics.csv")
    expected = {"BTC": (3.0, 4.3), "MSFT": (5.8, 11.0)}
    for asset, (low, high) in expected.items():
        ratio = table[table["asset"] == asset]["mape_price_pct"] / naive[asset]
        assert len(ratio) == 20
        assert round(float(ratio.min()), 1) == low
        assert round(float(ratio.max()), 1) == high


def test_every_seed_sharpe_inside_seed42_interval():
    """Each of the 20 seeds' long-short Sharpe lies inside the seed-42 block-bootstrap interval."""
    results = json.loads((ROOT / "output" / "results.json").read_text(encoding="utf-8"))
    table = pd.read_csv(ROOT / "output" / "tables" / "multiseed_metrics.csv")
    for asset in ("BTC", "MSFT"):
        lo, hi = results["assets"][asset]["strategies"]["long_short_executed"]["0bps"][
            "sharpe_daily_ci95_block"
        ]
        sub = table[table["asset"] == asset]["sharpe_ls_daily"]
        assert lo < 0 < hi
        assert lo <= sub.min() and sub.max() <= hi


def test_unit_factor_classifies_the_ordering_of_every_seed():
    """Section 5.1: the per-seed factor is stable and its ratio classifies all 20 orderings.

    This is a statement about the re-execution. The original study's predictions are not
    preserved, so nothing here says what the unit did to the original ordering.
    """
    table = pd.read_csv(ROOT / "output" / "tables" / "multiseed_metrics.csv")
    btc = table[table["asset"] == "BTC"].set_index("seed")
    msft = table[table["asset"] == "MSFT"].set_index("seed")
    f_btc = btc["mape_norm_pct"] / btc["mape_price_pct"]
    f_msft = msft["mape_norm_pct"] / msft["mape_price_pct"]
    assert (round(f_btc.min(), 3), round(f_btc.max(), 3)) == (1.009, 1.011)
    assert (round(f_msft.min(), 3), round(f_msft.max(), 3)) == (1.173, 1.182)
    price_ratio = btc["mape_price_pct"] / msft["mape_price_pct"]
    lower_norm = btc["mape_norm_pct"] < msft["mape_norm_pct"]
    both, unit_only, neither = price_ratio < 1, (price_ratio > 1) & lower_norm, ~lower_norm
    assert (both.sum(), unit_only.sum(), neither.sum()) == (9, 7, 4)
    assert 1.00 < price_ratio[unit_only].min() and price_ratio[unit_only].max() < 1.16
    assert price_ratio[neither].min() > 1.21
    threshold = f_msft / f_btc  # the ordering flips when 1 < price ratio < threshold
    assert (lower_norm == (price_ratio < threshold)).all()
    assert (round(threshold.min(), 2), round(threshold.max(), 2)) == (1.16, 1.17)
    # seed 42: the unit reverses the ordering (BTC lower in normalized units, higher in price)
    sm = pd.read_csv(ROOT / "output" / "tables" / "summary_metrics.csv").set_index("Ativo")
    assert sm.loc["BTC", "MAPE_norm_pct"] < sm.loc["MSFT", "MAPE_norm_pct"]
    assert sm.loc["BTC", "MAPE_price_pct"] > sm.loc["MSFT", "MAPE_price_pct"]
    # archival MAPEs carried to price units with the mean factors: an estimate, about 10.2 and 13.8
    assert round(10.25914901137312 / f_btc.mean(), 1) == 10.2
    assert round(16.251900921605056 / f_msft.mean(), 1) == 13.8


def test_original_price_ordering_is_bounded_by_the_archived_normalized_mape():
    """Additional analysis, Section 5.1: the archived normalized MAPE bounds the price MAPE.

    The daily normalized error is the price error times ``w``; the mean of the normalized errors
    is archived, so the price MAPE lies between archived/max(w) and archived/min(w). The bound
    assumes the original run used the same test days and scaler minimum as the re-execution.
    """
    record = json.loads((ROOT / "data" / "historical_bound.json").read_text(encoding="utf-8"))
    archived = record["archived_normalized_mape_pct"]
    assert (round(archived["BTC"], 2), round(archived["MSFT"], 2)) == (10.26, 16.25)
    bounds = {}
    for asset in ("BTC", "MSFT"):
        row = record["assets"][asset]
        assert 1 < row["w_min"] < row["w_max"]
        low, high = archived[asset] / row["w_max"], archived[asset] / row["w_min"]
        assert (round(low, 2), round(high, 2)) == (
            row["price_mape_lower_pct"],
            row["price_mape_upper_pct"],
        )
        bounds[asset] = (low, high)
    assert (bounds["BTC"][0] > 9.8) and (bounds["BTC"][1] < 10.3)
    assert (bounds["MSFT"][0] > 11.9) and (bounds["MSFT"][1] < 14.5)
    assert bounds["BTC"][1] < bounds["MSFT"][0]  # BTC stays below MSFT in price units
    # Section 5.5: test days above the training maximum, where the scaled value exceeds 1
    above = {a: record["assets"][a]["n_days_above_training_maximum"] for a in ("BTC", "MSFT")}
    days = {a: record["assets"][a]["n_test_days"] for a in ("BTC", "MSFT")}
    assert (above["BTC"], days["BTC"], above["MSFT"], days["MSFT"]) == (144, 551, 550, 551)


def test_historical_bound_matches_the_frozen_predictions(preds):
    """The recorded factor ranges are recomputed from the frozen archive when it is present."""
    from conftest import need_msft
    from historical_bound import factor_range

    need_msft(preds)
    record = json.loads((ROOT / "data" / "historical_bound.json").read_text(encoding="utf-8"))
    for asset in ("BTC", "MSFT"):
        assert factor_range(preds, asset) == record["assets"][asset]


def test_naive_wins_in_every_seed(ns):
    """Price MAPE of every one of the 20 retrained models is above the random walk's; MASE > 1."""
    table = pd.read_csv(ROOT / "output" / "tables" / "multiseed_metrics.csv")
    for asset, block in (("BTC", ns["nbB"]), ("MSFT", ns["nbM"])):
        sub = table[table["asset"] == asset]
        assert (sub["mape_price_pct"] > block["naive_price"]["mape_pct"]).all()
        assert (sub["mase"] > 1).all()
    msft = table[table["asset"] == "MSFT"]["mape_norm_pct"]
    assert (round(msft.min(), 2), round(msft.max(), 2)) == (9.47, 18.03)


# ---------------------------------------------------------------------------
# Numbers quoted in the READMEs
# ---------------------------------------------------------------------------

README_FILES = ["README.md", "README.pt-BR.md", "README.es.md", "README.it.md", "README.he.md"]

# (number as written, expression, scale, decimals). Percent signs and leading plus signs are
# part of the typography, not of the value: they are stripped before comparing.
README_NUMBERS = [
    ("10.26", "BTC['archival_reference']['mape_norm_pct']", 1, 2),
    ("16.25", "MSFT['archival_reference']['mape_norm_pct']", 1, 2),
    ("+0.0064", "BTC['archival_reference']['sharpe_price_nbstyle']", 1, 4),
    ("-0.0322", "MSFT['archival_reference']['sharpe_price_nbstyle']", 1, 4),
    ("10.51", "nbB['model_price']['mape_pct']", 1, 2),
    ("3.31", "nbB['naive_price']['mape_pct']", 1, 2),
    ("10.04", "nbM['model_price']['mape_pct']", 1, 2),
    ("1.40", "nbM['naive_price']['mape_pct']", 1, 2),
    ("7649", "nbB['model_price']['rmse']", 1, 0),
    ("1270", "nbB['naive_price']['rmse']", 1, 0),
    ("27.18", "nbM['model_price']['rmse']", 1, 2),
    ("3.57", "nbM['naive_price']['rmse']", 1, 2),
    ("3678", "nbB['model_price']['mae']", 1, 0),
    ("676", "nbB['naive_price']['mae']", 1, 0),
    ("20.88", "nbM['model_price']['mae']", 1, 2),
    ("2.47", "nbM['naive_price']['mae']", 1, 2),
    ("36.6", "BTC['mase']['mase']", 1, 1),
    ("5.44", "nbB['model_price']['mae'] / nbB['naive_price']['mae']", 1, 2),
    (
        "6.73",
        "nbB['naive_price']['mae'] / (SM.loc['BTC', 'MAE_price'] / BTC['mase']['mase'])",
        1,
        2,
    ),
    ("34.6", "MSFT['mase']['mase']", 1, 1),
    ("8.46", "nbM['model_price']['mae'] / nbM['naive_price']['mae']", 1, 2),
    (
        "4.09",
        "nbM['naive_price']['mae'] / (SM.loc['MSFT', 'MAE_price'] / MSFT['mase']['mase'])",
        1,
        2,
    ),
    (
        "2.155",
        "min(d[k]['dm_stat'] for d in (dmB, dmM) "
        "for k in ('squared_hac12', 'squared_hac20', 'ape_hac12', 'ape_hac20'))",
        1,
        3,
    ),
    ("10.59", "BTC['replicated_normalized_scale']['mape_pct']", 1, 2),
    ("10.49", "BTC['price_scale']['mape_pct']", 1, 2),
    ("11.79", "MSFT['replicated_normalized_scale']['mape_pct']", 1, 2),
    ("10.03", "MSFT['price_scale']['mape_pct']", 1, 2),
    ("12.24", "pa['BTC']['mape_norm_pct']['mean']", 1, 2),
    ("1.26", "pa['BTC']['mape_norm_pct']['std']", 1, 2),
    ("12.13", "pa['BTC']['mape_price_pct']['mean']", 1, 2),
    ("1.25", "pa['BTC']['mape_price_pct']['std']", 1, 2),
    ("13.70", "pa['MSFT']['mape_norm_pct']['mean']", 1, 2),
    ("2.10", "pa['MSFT']['mape_norm_pct']['std']", 1, 2),
    ("11.63", "pa['MSFT']['mape_price_pct']['mean']", 1, 2),
    ("1.78", "pa['MSFT']['mape_price_pct']['std']", 1, 2),
    ("16", "o['norm']['frac_seeds_btc_lower']", 20, 0),
    ("9", "o['price']['frac_seeds_btc_lower']", 20, 0),
    ("0.007", "o['norm']['ttest_pvalue']", 1, 3),
    ("0.26", "o['price']['ttest_pvalue']", 1, 2),
    (
        "9.8",
        "math.floor(10 * HB['archived_normalized_mape_pct']['BTC']"
        " / HB['assets']['BTC']['w_max']) / 10",
        1,
        1,
    ),
    (
        "10.3",
        "math.ceil(10 * HB['archived_normalized_mape_pct']['BTC']"
        " / HB['assets']['BTC']['w_min']) / 10",
        1,
        1,
    ),
    (
        "11.9",
        "math.floor(10 * HB['archived_normalized_mape_pct']['MSFT']"
        " / HB['assets']['MSFT']['w_max']) / 10",
        1,
        1,
    ),
    (
        "14.5",
        "math.ceil(10 * HB['archived_normalized_mape_pct']['MSFT']"
        " / HB['assets']['MSFT']['w_min']) / 10",
        1,
        1,
    ),
    ("49.5", "dsB['hit_rate']", 100, 1),
    ("47.3", "dsM['hit_rate']", 100, 1),
    ("53.1", "dsB['always_up_rate']", 100, 1),
    ("55.8", "dsM['always_up_rate']", 100, 1),
    ("0.65", "dsB['pt_pvalue']", 1, 2),
    ("0.069", "dsM['pt_pvalue']", 1, 3),
    ("+0.018", "lsB['0bps']['sharpe_daily']", 1, 3),
    ("-0.078", "lsB['0bps']['sharpe_daily_ci95_block'][0]", 1, 3),
    ("+0.101", "lsB['0bps']['sharpe_daily_ci95_block'][1]", 1, 3),
    ("-17.1", "lsB['0bps']['cumulative_return']", 100, 1),
    ("-49.8", "lsB['25bps']['cumulative_return']", 100, 1),
    ("+0.129", "lcB['sharpe_daily']", 1, 3),
    ("+0.055", "lcB['sharpe_daily_ci95_block'][0]", 1, 3),
    ("+0.199", "lcB['sharpe_daily_ci95_block'][1]", 1, 3),
    ("+531.7", "lcB['cumulative_return']", 100, 1),
    ("+399.8", "BTC['strategies']['long_cash_described']['25bps']['cumulative_return']", 100, 1),
    ("+0.094", "bhB['sharpe_daily']", 1, 3),
    ("+0.011", "bhB['sharpe_daily_ci95_block'][0]", 1, 3),
    ("+0.184", "bhB['sharpe_daily_ci95_block'][1]", 1, 3),
    ("+539.8", "bhB['cumulative_return']", 100, 1),
    ("+538.2", "BTC['strategies']['buy_and_hold']['25bps']['cumulative_return']", 100, 1),
    ("-0.008", "lsM['0bps']['sharpe_daily']", 1, 3),
    ("-0.136", "lsM['0bps']['sharpe_daily_ci95_block'][0]", 1, 3),
    ("+0.108", "lsM['0bps']['sharpe_daily_ci95_block'][1]", 1, 3),
    ("-19.5", "lsM['0bps']['cumulative_return']", 100, 1),
    ("-32.1", "lsM['25bps']['cumulative_return']", 100, 1),
    ("+0.069", "lcM['sharpe_daily']", 1, 3),
    ("+0.014", "lcM['sharpe_daily_ci95_block'][0]", 1, 3),
    ("+0.112", "lcM['sharpe_daily_ci95_block'][1]", 1, 3),
    ("+30.5", "lcM['cumulative_return']", 100, 1),
    ("+23.5", "MSFT['strategies']['long_cash_described']['25bps']['cumulative_return']", 100, 1),
    ("+0.078", "bhM['sharpe_daily']", 1, 3),
    ("+0.018", "bhM['sharpe_daily_ci95_block'][0]", 1, 3),
    ("+0.159", "bhM['sharpe_daily_ci95_block'][1]", 1, 3),
    ("+118.1", "bhM['cumulative_return']", 100, 1),
    ("+117.6", "MSFT['strategies']['buy_and_hold']['25bps']['cumulative_return']", 100, 1),
    ("+0.036", "dfB['diff']", 1, 3),
    ("-0.045", "dfB['ci95'][0]", 1, 3),
    ("+0.109", "dfB['ci95'][1]", 1, 3),
    ("-0.009", "dfM['diff']", 1, 3),
    ("-0.126", "dfM['ci95'][0]", 1, 3),
    ("+0.083", "dfM['ci95'][1]", 1, 3),
    ("36.9", "BTC['strategies']['long_cash_exposure']['frac_days_long']", 100, 1),
    ("2.7", "MSFT['strategies']['long_cash_exposure']['frac_days_long']", 100, 1),
    ("0.9794", "pB['corr_vs_yesterday']", 1, 4),
    ("0.9778", "pB['corr_vs_today']", 1, 4),
    ("63503", "pk['real_peak_price']", 1, 0),
    ("35814", "pk['pred_on_real_peak_day']", 1, 0),
    ("-43.6", "pk['error_on_real_peak_day_pct']", 1, 1),
    ("1890", "len(pd.read_csv(ROOT / 'data' / 'btc_usd.csv'))", 1, 0),
    ("1870", "BTC['n_obs_after_dropna']", 1, 0),
    ("1309", "BTC['train_size']", 1, 0),
    ("551", "BTC['n_test_predictions']", 1, 0),
    ("550", "len(NPZ['BTC_true_price']) - 1", 1, 0),
    # Part II: aggregates of part2/parte-ii/saida/texto/numeros-parte-ii.json (P2), its forecasters
    # (PV) and the protocol verdicts of table T-C (TC)
    ("56", "P2['series']['total']", 1, 0),
    ("37", "P2['series']['por_classe']['cambio-BCE']", 1, 0),
    ("12802", "P2['series']['dobras']", 1, 0),
    ("268143", "P2['series']['dias_previstos']", 1, 0),
    ("53", "TC['C1']['n_series']", 1, 0),
    ("0.97", "TC['C1']['spearman']", 1, 2),
    ("0.94", "TC['C1']['ic95_estacionario'][0]", 1, 2),
    ("0.97", "TC['C1']['ic95_estacionario'][1]", 1, 2),
    ("12320", "TC['C2']['pares_classificados']", 1, 0),
    ("0.77", "TC['C3']['spearman_por_classe']['cambio-BCB']", 1, 2),
    ("0.99", "TC['C3']['spearman_por_classe']['cambio-BCE']", 1, 2),
    ("0.68", "TC['C3']['spearman_por_classe']['cripto']", 1, 2),
    ("0.0366", "TC['P5']['limite_B']", 1, 4),
    ("-4.4425", "TC['P5']['limite_S']", 1, 4),
    ("0.0017", "P2['p5']['551']['B']", 1, 4),
    ("-1.03", "P2['p5']['551']['S']", 1, 2),
    ("0.0028", "TC['P5']['B']", 1, 4),
    ("-1.20", "TC['P5']['S']", 1, 2),
    ("799", "TC['P5']['n_dias']", 1, 0),
    ("3.7", "TC['P6']['dias_indefinidos_pct_mediana']", 1, 1),
    ("19.1", "TC['P6']['dias_indefinidos_pct_max']", 1, 1),
    ("51", "P2['unidade']['series_com_indef']", 1, 0),
    ("7357", "P2['pares']['discordantes_total']", 1, 0),
    ("1540", "P2['pares']['por_previsor']", 1, 0),
    ("944", "P2['pares']['discordantes_por_previsor']['RW']", 1, 0),
    ("859", "P2['pares']['discordantes_por_previsor']['LN']", 1, 0),
    ("785", "INV['RW']", 1, 0),
    ("749", "INV['LN']", 1, 0),
    ("6265", "INV['all']", 1, 0),
    ("61", "100 * P2['pares']['discordantes_por_previsor']['RW'] / 1540", 1, 0),
    ("60", "100 * P2['pares']['discordantes_total'] / 12320", 1, 0),
    ("51.0", "100 * INV['RW'] / 1540", 1, 1),
    ("48.6", "100 * INV['LN'] / 1540", 1, 1),
    ("50.9", "100 * INV['all'] / 12320", 1, 1),
    ("-2.50", "PV['LN']['S_min']", 1, 2),
    ("-0.20", "PV['LN']['S_max']", 1, 2),
    ("392", "P2['laudo']['n_testes']", 1, 0),
    ("5.91", "P2['unidade']['w_movel_mediana_por_classe']['cambio-BCB']", 1, 2),
    ("12.89", "P2['unidade']['w_movel_mediana_por_classe']['cambio-BCE']", 1, 2),
    ("1.49", "P2['unidade']['w_movel_mediana_por_classe']['cripto']", 1, 2),
    ("1.34", "P2['unidade']['w_corte_unico_mediana_por_classe']['cambio-BCB']", 1, 2),
    ("3.88", "P2['unidade']['w_corte_unico_mediana_por_classe']['cambio-BCE']", 1, 2),
    ("1.01", "P2['unidade']['w_corte_unico_mediana_por_classe']['cripto']", 1, 2),
    ("4.08", "P2['unidade']['indef_pct_mediana_por_classe']['cambio-BCB']", 1, 2),
    ("4.04", "P2['unidade']['indef_pct_mediana_por_classe']['cambio-BCE']", 1, 2),
    ("2.07", "P2['unidade']['indef_pct_mediana_por_classe']['cripto']", 1, 2),
    ("0.70", "PV['RW']['mape_pct_mediana_por_classe']['cambio-BCB']", 1, 2),
    ("0.39", "PV['RW']['mape_pct_mediana_por_classe']['cambio-BCE']", 1, 2),
    ("3.83", "PV['RW']['mape_pct_mediana_por_classe']['cripto']", 1, 2),
    ("8.03", "PV['RW']['mape_n_pct_mediana_por_classe']['cambio-BCB']", 1, 2),
    ("8.05", "PV['RW']['mape_n_pct_mediana_por_classe']['cambio-BCE']", 1, 2),
    ("6.88", "PV['RW']['mape_n_pct_mediana_por_classe']['cripto']", 1, 2),
    ("11.70", "PV['RW']['rho_mediana_por_classe']['cambio-BCB']", 1, 2),
    ("21.72", "PV['RW']['rho_mediana_por_classe']['cambio-BCE']", 1, 2),
    ("1.70", "PV['RW']['rho_mediana_por_classe']['cripto']", 1, 2),
    ("1.20", "PV['LN']['mape_pct_mediana_por_classe']['cambio-BCB']", 1, 2),
    ("0.65", "PV['LN']['mape_pct_mediana_por_classe']['cambio-BCE']", 1, 2),
    ("9.25", "PV['LN']['mape_pct_mediana_por_classe']['cripto']", 1, 2),
    ("13.41", "PV['LN']['mape_n_pct_mediana_por_classe']['cambio-BCB']", 1, 2),
    ("13.58", "PV['LN']['mape_n_pct_mediana_por_classe']['cambio-BCE']", 1, 2),
    ("16.45", "PV['LN']['mape_n_pct_mediana_por_classe']['cripto']", 1, 2),
    ("11.12", "PV['LN']['rho_mediana_por_classe']['cambio-BCB']", 1, 2),
    ("21.19", "PV['LN']['rho_mediana_por_classe']['cambio-BCE']", 1, 2),
    ("1.80", "PV['LN']['rho_mediana_por_classe']['cripto']", 1, 2),
    ("-0.72", "PV['LN']['S_mediana_por_classe']['cambio-BCB']", 1, 2),
    ("-0.70", "PV['LN']['S_mediana_por_classe']['cambio-BCE']", 1, 2),
    ("-1.26", "PV['LN']['S_mediana_por_classe']['cripto']", 1, 2),
    ("-0.0013", "PV['DR']['S_mediana']", 1, 4),
    ("4", "PV['DR']['S_positivo']", 1, 0),
    ("4", "PV['DR']['holm_contra']", 1, 0),
    ("39", "PV['DR']['mcs_no_conjunto']", 1, 0),
    ("-0.0062", "PV['AR']['S_mediana']", 1, 4),
    ("2", "PV['AR']['S_positivo']", 1, 0),
    ("13", "PV['AR']['holm_contra']", 1, 0),
    ("27", "PV['AR']['mcs_no_conjunto']", 1, 0),
    ("-0.0014", "PV['ETS']['S_mediana']", 1, 4),
    ("6", "PV['ETS']['S_positivo']", 1, 0),
    ("1", "PV['ETS']['holm_contra']", 1, 0),
    ("45", "PV['ETS']['mcs_no_conjunto']", 1, 0),
    ("-0.0008", "PV['TH']['S_mediana']", 1, 4),
    ("15", "PV['TH']['S_positivo']", 1, 0),
    ("2", "PV['TH']['holm_contra']", 1, 0),
    ("45", "PV['TH']['mcs_no_conjunto']", 1, 0),
    ("-0.0168", "PV['NL']['S_mediana']", 1, 4),
    ("1", "PV['NL']['S_positivo']", 1, 0),
    ("49", "PV['NL']['holm_contra']", 1, 0),
    ("6", "PV['NL']['mcs_no_conjunto']", 1, 0),
    ("-0.7195", "PV['LN']['S_mediana']", 1, 4),
    ("0", "PV['LN']['S_positivo']", 1, 0),
    ("56", "PV['LN']['holm_contra']", 1, 0),
    ("3", "PV['LN']['mcs_no_conjunto']", 1, 0),
    ("-0.0406", "PV['LR']['S_mediana']", 1, 4),
    ("0", "PV['LR']['S_positivo']", 1, 0),
    ("50", "PV['LR']['holm_contra']", 1, 0),
    ("8", "PV['LR']['mcs_no_conjunto']", 1, 0),
    ("13", "P2['laudo']['cw_a_favor']", 1, 0),
]

# Tokens that are not results: protocol constants (asserted below), thresholds, version and
# licence numbers, and the years and volumes of the anchor references.
README_ALLOWED = {
    "36",  # page of the article that the README points to
    "858",  # printed on that page, corrected in ERRATA.md
    "945",  # same
    "7363",  # same
    "0.01",  # protocol threshold on the normalized value (the rule that excludes days)
    "1.10",  # protocol threshold of the free stratum (maximum-to-minimum ratio)
    "95",
    "25",
    "0",
    "10",
    "12",
    "20",
    "42",
    "64",
    "70",
    "30",
    "10000",
    "0.05",
    "4.0",
    "2006",
    "22",
    "679",
    "688",
    "1995",
    "13",
    "253",
    "263",
    "1992",
    "461",
    "465",
    "2023",
    "37",
    "788",
    "832",
    "2025",
    "41",
    "1315",
    "1354",
    "3.11",
    "0.1.0",
    # Part II protocol constants (asserted in tests/test_part2.py) and one more reference volume
    "0.90",
    "0.80",
    "500",
    "21",
    "74",
}


def _numeric_tokens(text: str) -> set[str]:
    """Return the numbers a README states, normalized, ignoring code, links, dates and badges."""
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    found = re.findall(r"(?<![\w.-])[+-]?\d+(?:\.\d+)?%?(?![\w-])", text)
    return {t.lstrip("+").rstrip("%") for t in found if len(t.lstrip("+-").rstrip("%")) > 1}


@pytest.mark.parametrize(
    ("token", "expr", "scale", "decimals"), README_NUMBERS, ids=lambda v: str(v)[:40]
)
def test_readme_number_matches_artifact(ns, token, expr, scale, decimals):
    """Each number the README quotes equals the frozen artifact value, rounded as printed."""
    _skip_if_input_missing(expr, ns)
    value = eval(
        expr, {"float": float, "min": min, "len": len, "math": math, "pd": pd, "ROOT": ROOT}, ns
    )  # noqa: S307
    assert f"{value * scale:.{decimals}f}" == token.lstrip("+")


def test_readme_quotes_only_asserted_numbers():
    """Every number in README.md is either asserted above or an allowed non-result constant."""
    asserted = {t.lstrip("+") for t, *_ in README_NUMBERS if len(t.lstrip("+-")) > 1}
    stated = _numeric_tokens((ROOT / "README.md").read_text(encoding="utf-8"))
    assert not stated - asserted - README_ALLOWED, sorted(stated - asserted - README_ALLOWED)
    assert not asserted - stated, sorted(asserted - stated)


@pytest.mark.parametrize("name", README_FILES[1:])
def test_translations_carry_the_same_numbers(name):
    """Each translated README states exactly the numbers of the English one."""
    english = _numeric_tokens((ROOT / "README.md").read_text(encoding="utf-8"))
    assert _numeric_tokens((ROOT / name).read_text(encoding="utf-8")) == english


def test_protocol_constants_quoted_in_readme(cfg):
    """The protocol constants the README quotes come from the frozen config."""
    proto, ext = cfg["protocol_faithful"], cfg["extensions"]
    assert (proto["window"], proto["epochs"], proto["batch_size"]) == (10, 20, 16)
    assert proto["train_frac"] == 0.7
    assert proto["model"] == "LSTM(64) + Dense(1)"
    assert ext["seed"] == 42
    assert ext["multiseed"] == list(range(1, 21))
    assert ext["bootstrap_resamples"] == 10000
    assert ext["bootstrap_block_days"] == 20
    assert ext["bootstrap_ci"] == 0.95
    assert ext["transaction_costs_bps"] == [0, 10, 25]


def test_paired_difference_of_mape_between_assets_has_no_detectable_sign_in_price():
    """Additional analysis: the paired MAPE difference (BTC minus MSFT) over the 20 seeds.

    In price units the 95% t-interval of the mean difference contains zero; in the normalized
    unit it excludes zero. Descriptive, computed from the frozen per-seed table.
    """
    from scipy import stats

    table = pd.read_csv(ROOT / "output" / "tables" / "multiseed_metrics.csv")
    btc = table[table["asset"] == "BTC"].set_index("seed")
    msft = table[table["asset"] == "MSFT"].set_index("seed")
    out = {}
    for col in ("mape_price_pct", "mape_norm_pct"):
        diff = (btc[col] - msft[col]).to_numpy()
        half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / len(diff) ** 0.5
        out[col] = (
            round(diff.mean(), 3),
            round(diff.mean() - half, 3),
            round(diff.mean() + half, 3),
        )
    assert out["mape_price_pct"] == (0.494, -0.406, 1.394)
    assert out["mape_norm_pct"] == (-1.46, -2.48, -0.44)
