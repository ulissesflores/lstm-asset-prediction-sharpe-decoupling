# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Results-contract tests.

``results.json`` is internally consistent with the persisted predictions, and the headline
scientific claims hold in the data.

Inputs
------
``output/results.json``, ``output/multiseed.json`` and the frozen predictions.

Outputs
-------
Pass, fail or skip.

Usage
-----
python -I -m pytest -q tests/test_results.py

Status
------
Locks the frozen results of Part I.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import need_btc, need_btc_data, need_msft
from hash_utils import sha256_file
from pipeline import error_metrics


@pytest.fixture(scope="module")
def results(root):
    """Return the parsed output/results.json."""
    return json.loads((root / "output" / "results.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("asset", ["BTC", "MSFT"])
def test_reported_metrics_recompute_from_persisted_predictions(results, preds, asset):
    """results.json numbers == metrics recomputed from the frozen predictions."""
    if asset == "MSFT":
        need_msft(preds)
    else:
        need_btc(preds)
    block = results["assets"][asset]
    norm = error_metrics(preds[f"{asset}_y_test_scaled"], preds[f"{asset}_y_pred_scaled"])
    price = error_metrics(preds[f"{asset}_true_price"], preds[f"{asset}_pred_price"])
    for key in ("rmse", "mae", "mape_pct"):
        assert block["replicated_normalized_scale"][key] == pytest.approx(norm[key], rel=1e-9)
        assert block["price_scale"][key] == pytest.approx(price[key], rel=1e-9)


@pytest.mark.parametrize("asset", ["BTC", "MSFT"])
def test_naive_beats_model_and_mase_above_one(results, asset):
    """Headline claim: random-walk baseline dominates the LSTM on price MAPE."""
    block = results["assets"][asset]
    nb = block["naive_baseline_common_support"]
    assert nb["naive_price"]["mape_pct"] < nb["model_price"]["mape_pct"]
    assert block["mase"]["mase"] > 1.0


@pytest.mark.parametrize("asset", ["BTC", "MSFT"])
def test_long_short_sharpe_ci_crosses_zero(results, asset):
    """Headline claim: executed-strategy Sharpe is indistinguishable from zero.

    Uses the block bootstrap, the serial-dependence-honest interval.
    """
    strat = results["assets"][asset]["strategies"]["long_short_executed"]["0bps"]
    for key in ("sharpe_daily_ci95_block", "sharpe_daily_ci95_iid"):
        ci = strat[key]
        assert ci[0] < 0 < ci[1], key


@pytest.mark.parametrize("asset", ["BTC", "MSFT"])
def test_directional_power_not_significant(results, asset):
    """Symmetric directional accuracy: PT never significant, hit rate below always-up."""
    d = results["assets"][asset]["directional_symmetric"]
    assert d["pt_pvalue"] > 0.05
    assert d["hit_rate"] < d["always_up_rate"]


@pytest.mark.parametrize("asset", ["BTC", "MSFT"])
def test_dm_hac_still_favours_naive(results, asset):
    """With HAC variance (the defensible test), naive still wins at 5%."""
    dm = results["assets"][asset]["diebold_mariano_vs_naive"]
    for key in ("squared_hac12", "squared_hac20", "ape_hac12", "ape_hac20"):
        assert dm[key]["dm_stat"] > 0, key
        assert dm[key]["pvalue"] < 0.05, key


def test_long_cash_vs_bh_difference_not_significant(results):
    """The described strategy's Sharpe does not differ significantly from Buy-and-Hold.

    Paired block bootstrap, the honest reading of the described strategy.
    """
    for asset in ("BTC", "MSFT"):
        diff = results["assets"][asset]["strategies"]["long_cash_vs_bh_sharpe_diff"]
        assert diff["significant"] is False, asset


@pytest.mark.parametrize("asset", ["BTC", "MSFT"])
def test_persistence_pred_closer_to_yesterday(results, asset):
    """Prediction correlates more with yesterday's close than with today's."""
    p = results["assets"][asset]["persistence"]
    assert p["corr_vs_yesterday"] > p["corr_vs_today"]
    assert p["rmse_vs_yesterday"] < p["rmse_vs_today"]


def test_archival_reference_numbers_are_frozen(results):
    """The archival (original notebook) numbers stay pinned.

    Error metrics are in the normalized scale, Sharpe is price-scale and notebook-style.
    """
    ref = results["assets"]["BTC"]["archival_reference"]
    assert ref["mape_norm_pct"] == pytest.approx(10.25914901137312)
    assert ref["sharpe_price_nbstyle"] == pytest.approx(0.0064)
    ref_m = results["assets"]["MSFT"]["archival_reference"]
    assert ref_m["mape_norm_pct"] == pytest.approx(16.251900921605056)
    assert ref_m["sharpe_price_nbstyle"] == pytest.approx(-0.0322)


def test_peak_analysis_dates_are_paired_consistently(results):
    """The peak comparison never mixes dates.

    The same-day pair is recorded for the real peak, and the pred-max day carries its own true.
    """
    peak = results["assets"]["BTC"]["peak_analysis"]
    assert (peak["real_peak_date"], peak["pred_max_date"]) == ("2021-04-13", "2021-04-16")
    assert peak["pred_on_real_peak_day"] < peak["real_peak_price"]
    assert peak["error_on_real_peak_day_pct"] < -30
    assert peak["true_on_pred_max_day"] > peak["pred_max_price"]


def test_data_hashes_recorded_in_results(results, cfg):
    """results.json carries the frozen data hashes (provenance chain)."""
    assert results["data_sha256"] == cfg["data"]["expected_sha256"]


def test_frozen_files_match_the_determinism_record(root):
    """The frozen results and predictions carry the hashes recorded in output/determinism.json."""
    record = json.loads((root / "output" / "determinism.json").read_text(encoding="utf-8"))
    for run in ("run1", "run2"):
        for rel, digest in record[run].items():
            if (root / rel).is_file():  # the full predictions archive is not distributed
                assert sha256_file(root / rel) == digest, (run, rel)
    assert (root / "output" / "results.json").is_file()
    assert record["results_json_identical"] is True


def test_evaluation_path_without_stored_prices_reproduces_the_btc_block(root, cfg, results, preds):
    """Inverting the scaler (the Track 2 path) gives the frozen BTC block exactly."""
    from derive_results import Comparison
    from run_experiment import evaluate_asset, prepare_asset

    need_btc(preds)
    need_btc_data(root, cfg["data"]["btc_features"])
    prep = prepare_asset(root / cfg["data"]["btc_features"], cfg)
    block = evaluate_asset(
        "BTC", prep, preds["BTC_y_pred_scaled"], cfg, np.random.default_rng(results["seed"])
    )
    comparison = Comparison()
    comparison.walk(block, results["assets"]["BTC"])
    assert comparison.mismatches == []
    assert comparison.compared > 100


def test_btc_predictions_part_carries_no_msft_series(root):
    """The BTC part of the predictions (not distributed) holds the BTC arrays only."""
    part = root / "output" / "predictions_btc.npz"
    if not part.is_file():
        pytest.skip("needs output/predictions_btc.npz, which is not distributed")
    files = np.load(part).files
    assert files and all(name.startswith("BTC_") for name in files)


def test_btc_predictions_part_is_the_btc_part_of_the_full_archive(root, preds):
    """With both private archives present, the BTC arrays of the full one equal the part's."""
    need_msft(preds)
    if not (root / "output" / "predictions_btc.npz").is_file():
        pytest.skip("needs output/predictions_btc.npz, which is not distributed")
    part = np.load(root / "output" / "predictions_btc.npz")
    for name in part.files:
        np.testing.assert_array_equal(part[name], preds[name])
