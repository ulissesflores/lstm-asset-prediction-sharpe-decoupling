# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Data-contract tests: frozen snapshots, date range, step2 fidelity.

None of the four price files (BTC and MSFT) is distributed (see ``data/README.md``); tests that
need them are skipped, and reported as skipped, when the file is absent. Their hashes stay pinned
in ``configs/run.json`` and in the frozen ``results.json``.

Inputs
------
The price snapshots and ``configs/run.json`` (skipped when a file is absent).

Outputs
-------
Pass, fail or skip, each skip naming the missing file.

Usage
-----
python -I -m pytest -q tests/test_data.py

Status
------
Locks the data contract of Part I.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import pandas as pd
import pytest
from conftest import need_btc_data
from hash_utils import sha256_file
from run_experiment import fidelity_check_features


@pytest.mark.parametrize(
    "rel",
    [
        "data/btc_usd.csv",
        "data/btc_with_features.csv",
        "data/msft.csv",
        "data/msft_with_features.csv",
    ],
)
def test_snapshot_hashes_match_contract(root, cfg, rel):
    """Every frozen CSV that is present hashes to the value pinned in configs/run.json."""
    path = root / rel
    if not path.is_file():
        pytest.skip(f"{rel} is not distributed (provider terms)")
    assert sha256_file(path) == cfg["data"]["expected_sha256"][rel]


def test_every_snapshot_hash_is_pinned(cfg):
    """The contract pins the four snapshots, distributed or not, as 64-hex digests."""
    pinned = cfg["data"]["expected_sha256"]
    assert sorted(pinned) == sorted(
        [
            "data/btc_usd.csv",
            "data/btc_with_features.csv",
            "data/msft.csv",
            "data/msft_with_features.csv",
        ]
    )
    assert all(len(v) == 64 and int(v, 16) >= 0 for v in pinned.values())


def test_date_range_is_2014_to_jul2021_not_2024(root, cfg):
    """The inherited prose claims data through 2024; the data end on 2021-07-06."""
    need_btc_data(root, cfg["data"]["btc_raw"])
    df = pd.read_csv(root / cfg["data"]["btc_raw"], parse_dates=["Date"])
    assert str(df["Date"].iloc[0].date()) == "2014-01-02"
    assert str(df["Date"].iloc[-1].date()) == "2021-07-06"
    assert len(df) == 1890
    msft = root / cfg["data"]["msft_raw"]
    if msft.is_file():
        other = pd.read_csv(msft, parse_dates=["Date"])
        assert other["Date"].tolist() == df["Date"].tolist()


def test_calendars_are_intersected_not_expanded(root, preds):
    """Test-window calendars of BTC and MSFT coincide and hold no weekend day."""
    npz = preds
    checked = False
    if "BTC_test_dates" in npz.files:
        btc = pd.to_datetime(npz["BTC_test_dates"].astype(str))
        assert not btc.dayofweek.isin([5, 6]).any()
        if "MSFT_test_dates" in npz.files:
            msft = pd.to_datetime(npz["MSFT_test_dates"].astype(str))
            assert btc.tolist() == msft.tolist()
        checked = True
    if (root / "data" / "btc_usd.csv").is_file():
        raw = pd.read_csv(root / "data" / "btc_usd.csv", parse_dates=["Date"])
        assert not raw["Date"].dt.weekday.isin([5, 6]).any()
        checked = True
    if not checked:
        pytest.skip("needs data/btc_usd.csv or a predictions archive, none distributed")


def test_feature_columns_are_7_21_without_bollinger(root, cfg):
    """Archived features are SMA/EMA 7/21 + RSI_14 + MACD(+signal); no Bollinger."""
    need_btc_data(root, cfg["data"]["btc_features"])
    df = pd.read_csv(root / cfg["data"]["btc_features"], nrows=1)
    expected = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "SMA_7",
        "SMA_21",
        "EMA_7",
        "EMA_21",
        "RSI_14",
        "MACD",
        "MACD_Signal",
    ]
    assert list(df.columns) == expected


def test_step2_fidelity_recompute_matches_archive(root, cfg):
    """Recomputed indicators match the archived CSVs to float precision."""
    need_btc_data(root, cfg["data"]["btc_raw"], cfg["data"]["btc_features"])
    devs = fidelity_check_features(
        root / cfg["data"]["btc_raw"], root / cfg["data"]["btc_features"]
    )
    assert max(devs.values()) < 1e-9
    if (root / cfg["data"]["msft_features"]).is_file():
        devs = fidelity_check_features(
            root / cfg["data"]["msft_raw"], root / cfg["data"]["msft_features"]
        )
        assert max(devs.values()) < 1e-9
