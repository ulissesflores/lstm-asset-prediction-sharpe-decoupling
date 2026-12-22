# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Protocol-faithfulness tests: split, scaler, windowing, leakage guards.

They read the BTC data, which are not distributed (see ``data/README.md``): they are skipped when
``data/btc_with_features.csv`` is absent.

Inputs
------
``data/btc_with_features.csv`` (skipped when absent) and ``configs/run.json``.

Outputs
-------
Pass, fail or skip.

Usage
-----
python -I -m pytest -q tests/test_protocol.py

Status
------
Locks the protocol of Part I.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import numpy as np
from conftest import need_btc, need_btc_data
from run_experiment import prepare_asset


def test_split_scaler_and_shapes(root, cfg):
    """70/30 split; scaler fitted on train only; window arithmetic as step3."""
    need_btc_data(root, cfg["data"]["btc_features"])
    prep = prepare_asset(root / cfg["data"]["btc_features"], cfg)
    n, tr = prep["n_obs"], prep["train_size"]
    assert n == 1870  # 1890 rows minus 20 warm-up NaN rows
    assert tr == int(n * 0.7)
    window = cfg["protocol_faithful"]["window"]
    assert prep["x_train"].shape == (tr - window, window, 7)
    assert prep["x_test"].shape == (n - tr - window, window, 7)
    assert prep["n_obs"] - tr - window == len(prep["y_test"]) == 551


def test_scaler_stats_come_from_train_only(root, cfg):
    """MinMax min/max equal the train slice's min/max, not the full series."""
    need_btc_data(root, cfg["data"]["btc_features"])
    import pandas as pd
    from pipeline import FEATURES, TARGET

    prep = prepare_asset(root / cfg["data"]["btc_features"], cfg)
    df = pd.read_csv(root / cfg["data"]["btc_features"]).dropna()
    matrix = df[FEATURES + [TARGET]].to_numpy(dtype=float)
    train = matrix[: prep["train_size"]]
    np.testing.assert_allclose(prep["scaler"].data_min_, train.min(axis=0), rtol=1e-12)
    np.testing.assert_allclose(prep["scaler"].data_max_, train.max(axis=0), rtol=1e-12)
    # the BTC test tail exceeds the train max => scaled values above 1 exist
    full_max = matrix.max(axis=0)
    assert (full_max > prep["scaler"].data_max_).any()


def test_test_windows_never_touch_train_labels(root, cfg):
    """First test label sits window days after the split boundary."""
    need_btc_data(root, cfg["data"]["btc_features"])
    prep = prepare_asset(root / cfg["data"]["btc_features"], cfg)
    window = cfg["protocol_faithful"]["window"]
    import pandas as pd

    df = pd.read_csv(root / cfg["data"]["btc_features"], parse_dates=["Date"]).dropna()
    expected_first_test_label_date = df["Date"].iloc[prep["train_size"] + window]
    assert prep["test_dates"][0] == expected_first_test_label_date.strftime("%Y-%m-%d")


def test_frozen_btc_predictions_align_with_the_data(root, cfg, preds):
    """The BTC arrays stored in predictions.npz are the test windows the data produce."""
    need_btc(preds)
    need_btc_data(root, cfg["data"]["btc_features"])
    prep = prepare_asset(root / cfg["data"]["btc_features"], cfg)
    npz = preds
    np.testing.assert_array_equal(npz["BTC_y_test_scaled"], prep["y_test"])
    assert npz["BTC_test_dates"].astype(str).tolist() == prep["test_dates"]
    np.testing.assert_allclose(
        npz["BTC_true_price"],
        prep["scaler"].inverse_transform(
            np.column_stack([np.zeros((len(prep["y_test"]), 7)), prep["y_test"]])
        )[:, -1],
        rtol=1e-12,
    )
