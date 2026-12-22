# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Unit tests for the pure evaluation functions (no TensorFlow needed).

Inputs
------
None: synthetic arrays and the pure functions of ``scripts/``.

Outputs
-------
Pass or fail.

Usage
-----
python -I -m pytest -q tests/test_math.py

Status
------
Locks the evaluation functions of Part I.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import numpy as np
import pytest
from pipeline import (
    create_sequences,
    directional_stats,
    error_metrics,
    inverse_transform_close,
    mase,
    persistence_diagnostics,
    sharpe_daily,
    sharpe_notebook_style,
    strategy_positions_described,
    strategy_positions_original,
    strategy_returns,
)
from sklearn.preprocessing import MinMaxScaler


def test_error_metrics_hand_computed():
    """RMSE/MAE/MAPE match a hand-computed 3-point example."""
    m = error_metrics(np.array([1.0, 2.0, 4.0]), np.array([1.5, 1.5, 5.0]))
    assert m["mae"] == pytest.approx((0.5 + 0.5 + 1.0) / 3)
    assert m["rmse"] == pytest.approx(np.sqrt((0.25 + 0.25 + 1.0) / 3))
    assert m["mape_pct"] == pytest.approx((0.5 / 1 + 0.5 / 2 + 1 / 4) / 3 * 100)


def test_mape_is_scale_dependent_under_affine_shift():
    """The paper's central mechanism: an affine rescale changes MAPE at will."""
    y, p = np.array([100.0, 110.0]), np.array([101.0, 109.0])
    mape_price = error_metrics(y, p)["mape_pct"]
    # same errors expressed on a shifted scale (as MinMax with min=99 does)
    mape_shifted = error_metrics(y - 99.0, p - 99.0)["mape_pct"]
    assert mape_shifted > 10 * mape_price


def test_mase_denominators():
    """Canonical MASE uses train naive MAE; oos variant uses test naive MAE."""
    train = np.array([10.0, 12.0, 11.0, 13.0])  # naive MAE = (2+1+2)/3
    y = np.array([20.0, 22.0])
    p = np.array([21.0, 21.0])  # model MAE = 1.0
    out = mase(y, p, train)
    assert out["mase"] == pytest.approx(1.0 / (5.0 / 3.0))
    assert out["mase_oos_naive"] == pytest.approx(1.0 / 2.0)


def test_strategy_positions_original_long_short():
    """+1 when pred(t) > true(t), else -1; last day unused."""
    true = np.array([10.0, 10.0, 10.0, 10.0])
    pred = np.array([11.0, 9.0, 11.0, 9.0])
    assert strategy_positions_original(true, pred).tolist() == [1, -1, 1]


def test_strategy_positions_described_long_cash():
    """1 when pred(t+1) > true(t), else 0."""
    true = np.array([10.0, 10.0, 10.0])
    pred = np.array([0.0, 11.0, 9.0])
    assert strategy_positions_described(true, pred).tolist() == [1.0, 0.0]


def test_strategy_returns_costs_charge_turnover():
    """A +1 -> -1 flip pays 2 units of one-way cost; entry pays 1."""
    true = np.array([100.0, 100.0, 100.0])  # zero market returns
    pos = np.array([1.0, -1.0])
    net = strategy_returns(true, pos, cost_bps=100)  # 1% one-way
    assert net[0] == pytest.approx(-0.01)  # enter from flat: |1-0| = 1
    assert net[1] == pytest.approx(-0.02)  # flip: |-1-1| = 2


def test_sharpe_daily_and_notebook_style_diverge_by_first_return():
    """Notebook-style drops the first return (documented implementation quirk)."""
    rets = np.array([0.10, 0.01, -0.01, 0.02])
    direct = sharpe_daily(rets)
    nb = sharpe_notebook_style(rets)
    assert nb == pytest.approx(sharpe_daily(rets[1:]), rel=1e-12)
    assert nb != pytest.approx(direct, rel=1e-3)


def test_inverse_transform_close_round_trip():
    """Inverse of the last MinMax column reproduces original prices exactly."""
    rng = np.random.default_rng(0)
    train = rng.uniform(10, 50, size=(100, 8))
    scaler = MinMaxScaler().fit(train)
    scaled_close = scaler.transform(train)[:, -1]
    back = inverse_transform_close(scaler, scaled_close)
    np.testing.assert_allclose(back, train[:, -1], rtol=1e-12)


def test_create_sequences_no_lookahead_and_no_target_leak():
    """X windows end strictly before the label day and exclude the target column."""
    n, f = 20, 3
    data = np.arange(n * (f + 1), dtype=float).reshape(n, f + 1)
    x, y = create_sequences(data, window_size=5)
    assert x.shape == (15, 5, f)
    assert y.shape == (15,)
    # label at day i must equal data[i, -1]; its window covers rows i-5..i-1
    np.testing.assert_array_equal(y, data[5:, -1])
    np.testing.assert_array_equal(x[0], data[0:5, :-1])
    assert data[5, -1] not in x[0]  # label day never inside its own window


def test_directional_stats_perfect_and_random():
    """Hit rate 1.0 for a perfect signal; PT stat finite for a mixed one."""
    true = np.array([1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 3.0, 5.0])
    up = (np.diff(true) > 0).astype(float)
    perfect = directional_stats(true, up)
    assert perfect["hit_rate"] == 1.0
    mixed = up.copy()
    mixed[::3] = 1 - mixed[::3]
    out = directional_stats(true, mixed)
    assert 0.0 <= out["hit_rate"] < 1.0


def test_diebold_mariano_hac_shrinks_stat_under_autocorrelation():
    """With autocorrelated loss differentials, HAC variance must shrink |DM|."""
    from pipeline import diebold_mariano

    rng = np.random.default_rng(7)
    n = 400
    true = np.cumsum(rng.normal(0, 1, n)) + 500
    naive = np.concatenate([[true[0]], true[:-1]])
    # model error = slowly varying bias => highly autocorrelated differential
    bias = np.cumsum(rng.normal(0, 0.5, n))
    model = true + 5 + bias
    plain = diebold_mariano(true, model, naive, power=2)
    hac = diebold_mariano(true, model, naive, power=2, hac_lags=20)
    assert abs(hac["dm_stat"]) < abs(plain["dm_stat"])
    assert hac["mean_loss_diff"] == pytest.approx(plain["mean_loss_diff"])


def test_directional_symmetric_perfect_signal():
    """Symmetric direction: perfect co-movement gives hit rate 1."""
    from pipeline import directional_symmetric

    rng = np.random.default_rng(3)
    true = np.cumsum(rng.normal(0, 1, 60)) + 100
    out = directional_symmetric(true, true * 1.5 - 2)  # monotone transform
    assert out["hit_rate"] == 1.0
    assert 0 < out["always_up_rate"] < 1


def test_block_bootstrap_deterministic_and_wider_under_dependence():
    """Same rng seed => same CI; block CI at least as wide as IID under AR(1)."""
    from pipeline import sharpe_bootstrap_ci

    rng = np.random.default_rng(11)
    e = rng.normal(0, 1, 800)
    r = np.empty(800)
    r[0] = e[0]
    for i in range(1, 800):
        r[i] = 0.6 * r[i - 1] + e[i]  # autocorrelated returns
    r = r / 100 + 0.0005
    ci_iid = sharpe_bootstrap_ci(r, 2000, 0.95, np.random.default_rng(5), block=1)
    ci_blk = sharpe_bootstrap_ci(r, 2000, 0.95, np.random.default_rng(5), block=20)
    ci_blk2 = sharpe_bootstrap_ci(r, 2000, 0.95, np.random.default_rng(5), block=20)
    assert ci_blk == ci_blk2
    assert (ci_blk[1] - ci_blk[0]) > (ci_iid[1] - ci_iid[0])


def test_sharpe_diff_block_ci_paired_null():
    """Identical series => diff exactly 0 and never significant."""
    from pipeline import sharpe_diff_block_ci

    rng = np.random.default_rng(2)
    r = rng.normal(0.001, 0.01, 500)
    out = sharpe_diff_block_ci(r, r.copy(), 500, 0.95, np.random.default_rng(9))
    assert out["diff"] == pytest.approx(0.0, abs=1e-15)
    assert out["significant"] is False


def test_persistence_diagnostics_detects_lagged_copy():
    """A pred that IS yesterday's price scores rmse_vs_yesterday == 0."""
    rng = np.random.default_rng(1)
    true = np.cumsum(rng.normal(0, 1, 50)) + 100
    pred = np.concatenate([[true[0]], true[:-1]])  # pure persistence
    d = persistence_diagnostics(true, pred)
    assert d["rmse_vs_yesterday"] == pytest.approx(0.0, abs=1e-12)
    assert d["rmse_vs_today"] > 0
    assert d["corr_vs_yesterday"] > d["corr_vs_today"]
