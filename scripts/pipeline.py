"""Pure, framework-free building blocks of the LSTM asset-prediction study.

Everything here is deterministic NumPy/pandas code: feature engineering
(faithful to ``step2_feature_engineering.ipynb``), windowing and scaling
helpers (faithful to ``step3_modeling_lstm.ipynb``), the original strategy
simulation, and the evaluation extensions added by the Codex Hash
re-execution (price-scale metrics, naive random-walk baseline, MASE,
directional accuracy with the Pesaran-Timmermann test, transaction-cost
sensitivity, Sharpe with bootstrap confidence intervals, persistence
diagnostics).

The Keras model itself lives in ``run_experiment.py``; keeping this module
import-safe without TensorFlow makes the test suite fast and hermetic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["SMA_7", "SMA_21", "EMA_7", "EMA_21", "RSI_14", "MACD", "MACD_Signal"]
TARGET = "Close"


# ---------------------------------------------------------------------------
# Feature engineering — faithful re-implementation of step2
# ---------------------------------------------------------------------------


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index exactly as computed in the source notebook.

    Simple rolling means of gains/losses (Cutler's RSI), not Wilder's
    smoothing — this matters for byte-level fidelity with the archived CSVs.

    Parameters
    ----------
    series:
        Close-price series with a RangeIndex (as read from CSV).
    period:
        Rolling window length in days.

    Returns
    -------
    pd.Series
        RSI in [0, 100], NaN during the warm-up window.
    """
    delta = series.diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain).rolling(window=period).mean()
    avg_loss = pd.Series(loss).rolling(window=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append the 7 technical indicators of step2 to an OHLCV frame.

    SMA/EMA over 7 and 21 days, RSI-14, MACD(12,26) and its 9-day signal —
    the columns actually present in ``*_with_features.csv``. No Bollinger
    bands, no 20/50/200 windows (those exist only in the inherited prose).

    Parameters
    ----------
    df:
        OHLCV frame with a ``Close`` column and RangeIndex.

    Returns
    -------
    pd.DataFrame
        The same frame with the 7 indicator columns appended.
    """
    out = df.copy()
    out["SMA_7"] = out["Close"].rolling(window=7).mean()
    out["SMA_21"] = out["Close"].rolling(window=21).mean()
    out["EMA_7"] = out["Close"].ewm(span=7, adjust=False).mean()
    out["EMA_21"] = out["Close"].ewm(span=21, adjust=False).mean()
    out["RSI_14"] = compute_rsi(out["Close"], 14)
    exp1 = out["Close"].ewm(span=12, adjust=False).mean()
    exp2 = out["Close"].ewm(span=26, adjust=False).mean()
    out["MACD"] = exp1 - exp2
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    return out


# ---------------------------------------------------------------------------
# Windowing / scaling — faithful to step3
# ---------------------------------------------------------------------------


def create_sequences(data: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Sliding windows exactly as in the source notebook.

    ``X`` holds the previous ``window_size`` rows of the *feature* columns
    (all but the last); ``y`` is the last column (scaled Close) at the
    prediction day.

    Parameters
    ----------
    data:
        Scaled matrix of shape (n, n_features + 1); target in last column.
    window_size:
        Number of look-back days.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``X`` of shape (n - window, window, n_features) and ``y`` of shape
        (n - window,).
    """
    x, y = [], []
    for i in range(window_size, len(data)):
        x.append(data[i - window_size : i, :-1])
        y.append(data[i, -1])
    return np.array(x), np.array(y)


def inverse_transform_close(scaler, y_scaled: np.ndarray) -> np.ndarray:
    """Map scaled Close values back to price via the fitted MinMax scaler.

    Mathematically identical to the notebook's padded-matrix
    ``inverse_transform_predictions`` for the last column: the MinMax
    inverse of column ``j`` depends only on that column's train min/max.

    Parameters
    ----------
    scaler:
        Fitted ``MinMaxScaler`` over the 8-column (features + Close) matrix.
    y_scaled:
        Scaled Close values.

    Returns
    -------
    np.ndarray
        Prices in original units.
    """
    lo = scaler.data_min_[-1]
    hi = scaler.data_max_[-1]
    return np.asarray(y_scaled, dtype=float) * (hi - lo) + lo


# ---------------------------------------------------------------------------
# Error metrics
# ---------------------------------------------------------------------------


def error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE / MAE / MAPE exactly as in the notebook's ``evaluate_predictions``.

    Parameters
    ----------
    y_true, y_pred:
        Aligned 1-D arrays (any scale; the notebook applied this to
        MinMax-scaled values, which is the defect the paper dissects).

    Returns
    -------
    dict[str, float]
        Keys ``rmse``, ``mae``, ``mape_pct``.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float).flatten()
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return {"rmse": float(np.sqrt(mse)), "mae": mae, "mape_pct": mape}


def mase(
    y_true_test: np.ndarray, y_pred_test: np.ndarray, y_train_prices: np.ndarray
) -> dict[str, float]:
    """Mean Absolute Scaled Error (Hyndman & Koehler, 2006).

    Canonical denominator: in-sample MAE of the one-step naive forecast on
    the *training* prices. An out-of-sample-naive variant is also reported
    for transparency.

    Parameters
    ----------
    y_true_test, y_pred_test:
        Test prices and model predictions (original units, aligned).
    y_train_prices:
        Training-set price series (original units).

    Returns
    -------
    dict[str, float]
        ``mase`` (canonical) and ``mase_oos_naive``.
    """
    y_true_test = np.asarray(y_true_test, dtype=float)
    y_pred_test = np.asarray(y_pred_test, dtype=float).flatten()
    denom_train = float(np.mean(np.abs(np.diff(np.asarray(y_train_prices, dtype=float)))))
    num = float(np.mean(np.abs(y_true_test - y_pred_test)))
    denom_test = float(np.mean(np.abs(np.diff(y_true_test))))
    return {"mase": num / denom_train, "mase_oos_naive": num / denom_test}


# ---------------------------------------------------------------------------
# Strategies — the original one and the extensions
# ---------------------------------------------------------------------------


def strategy_positions_original(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Positions of the strategy the notebook actually executed (long-short).

    ``+1`` when the day-t prediction exceeds the day-t realized close,
    ``-1`` otherwise; the day-t position is applied to the t -> t+1 return.
    Note the two divergences from the inherited prose: it compares pred(t)
    with realized(t) (not pred(t+1) vs close(t)) and it goes short instead
    of flat.

    Parameters
    ----------
    y_true, y_pred:
        Price-scale test series (aligned, length n).

    Returns
    -------
    np.ndarray
        Positions of length n-1 in {-1, +1}.
    """
    signal = np.where(np.asarray(y_pred).flatten() > np.asarray(y_true), 1, -1)
    return signal[:-1]


def strategy_positions_described(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Positions of the strategy the inherited prose *describes* (long-cash).

    Long (1) when tomorrow's prediction exceeds today's realized close,
    flat (0) otherwise.

    Parameters
    ----------
    y_true, y_pred:
        Price-scale test series (aligned, length n).

    Returns
    -------
    np.ndarray
        Positions of length n-1 in {0, 1}.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float).flatten()
    return (y_pred[1:] > y_true[:-1]).astype(float)


def strategy_returns(
    y_true: np.ndarray, positions: np.ndarray, cost_bps: float = 0.0
) -> np.ndarray:
    """Daily strategy returns for a position series, net of linear costs.

    Costs charge ``cost_bps`` per unit of turnover ``|pos_t - pos_{t-1}|``
    (a long-short flip is 2 units); the initial position is charged from
    flat.

    Parameters
    ----------
    y_true:
        Price series (length n).
    positions:
        Positions (length n-1) applied to the t -> t+1 returns.
    cost_bps:
        One-way transaction cost in basis points.

    Returns
    -------
    np.ndarray
        Net daily returns (length n-1).
    """
    y_true = np.asarray(y_true, dtype=float)
    positions = np.asarray(positions, dtype=float)
    rets = np.diff(y_true) / y_true[:-1]
    gross = rets * positions
    turnover = np.abs(np.diff(np.concatenate([[0.0], positions])))
    return gross - (cost_bps / 1e4) * turnover


def sharpe_notebook_style(daily_returns: np.ndarray) -> float:
    """Sharpe exactly as ``compute_sharpe`` in the notebook.

    The notebook re-derives daily returns from the *cumulative* curve,
    which silently drops the first return; rf = 0; no annualization;
    population std (ddof=0).

    Parameters
    ----------
    daily_returns:
        Daily strategy returns.

    Returns
    -------
    float
        Notebook-style daily Sharpe.
    """
    cumulative = np.cumprod(1 + np.asarray(daily_returns, dtype=float))
    daily = np.diff(cumulative) / cumulative[:-1]
    sd = float(np.std(daily))
    return float(np.mean(daily) / sd) if sd > 0 else float("nan")


def sharpe_daily(daily_returns: np.ndarray) -> float:
    """Plain daily Sharpe (rf = 0, ddof=0) over the full return series.

    Parameters
    ----------
    daily_returns:
        Daily strategy returns.

    Returns
    -------
    float
        mean / std of the daily returns.
    """
    r = np.asarray(daily_returns, dtype=float)
    sd = float(np.std(r))
    return float(np.mean(r) / sd) if sd > 0 else float("nan")


def _block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap index sample of length n."""
    starts = rng.integers(0, n, int(np.ceil(n / block)))
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel() % n
    return idx[:n]


def sharpe_bootstrap_ci(
    daily_returns: np.ndarray, n_boot: int, ci: float, rng: np.random.Generator, block: int = 1
) -> tuple[float, float]:
    """Bootstrap percentile CI for the daily Sharpe ratio.

    ``block=1`` is the IID bootstrap; ``block>1`` is the circular block
    bootstrap, which respects the serial dependence of strategy returns
    (validator finding: IID understates uncertainty under autocorrelation).

    Parameters
    ----------
    daily_returns:
        Daily strategy returns.
    n_boot:
        Number of bootstrap resamples.
    ci:
        Central coverage (e.g. 0.95).
    rng:
        Seeded generator (determinism).
    block:
        Block length in days.

    Returns
    -------
    tuple[float, float]
        Lower and upper percentile bounds of the daily Sharpe.
    """
    r = np.asarray(daily_returns, dtype=float)
    n = len(r)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n) if block <= 1 else _block_indices(n, block, rng)
        s = r[idx]
        sd = s.std()
        stats[b] = s.mean() / sd if sd > 0 else np.nan
    alpha = (1 - ci) / 2
    return (float(np.nanquantile(stats, alpha)), float(np.nanquantile(stats, 1 - alpha)))


def sharpe_diff_block_ci(
    returns_a: np.ndarray,
    returns_b: np.ndarray,
    n_boot: int,
    ci: float,
    rng: np.random.Generator,
    block: int = 20,
) -> dict[str, float | list[float]]:
    """Paired circular-block-bootstrap CI for Sharpe(a) - Sharpe(b).

    The SAME resampled day indices are applied to both return series, so the
    contemporaneous dependence between the two strategies is preserved —
    the honest test for "does strategy a beat strategy b?".

    Parameters
    ----------
    returns_a, returns_b:
        Aligned daily return series (same days).
    n_boot, ci, rng, block:
        Bootstrap controls (block length in days).

    Returns
    -------
    dict
        ``diff`` (point estimate), ``ci95`` [lo, hi], ``significant``.
    """
    a = np.asarray(returns_a, dtype=float)
    b = np.asarray(returns_b, dtype=float)
    n = len(a)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = _block_indices(n, block, rng)
        sa, sb = a[idx], b[idx]
        da = sa.mean() / sa.std() if sa.std() > 0 else np.nan
        db = sb.mean() / sb.std() if sb.std() > 0 else np.nan
        stats[i] = da - db
    alpha = (1 - ci) / 2
    lo, hi = float(np.nanquantile(stats, alpha)), float(np.nanquantile(stats, 1 - alpha))
    point = sharpe_daily(a) - sharpe_daily(b)
    return {"diff": point, "ci95": [lo, hi], "significant": bool(lo > 0 or hi < 0)}


# ---------------------------------------------------------------------------
# Directional accuracy — Pesaran-Timmermann (1992)
# ---------------------------------------------------------------------------


def directional_stats(y_true: np.ndarray, positions_described: np.ndarray) -> dict[str, float]:
    """Hit rate of the described long signal against realized direction.

    Uses the long-cash signal (1 = predicted up) against the realized sign
    of the t -> t+1 return, plus the Pesaran-Timmermann (1992) test of
    directional independence.

    Parameters
    ----------
    y_true:
        Price series (length n).
    positions_described:
        Long-cash positions (length n-1), 1 = predicted up.

    Returns
    -------
    dict[str, float]
        ``hit_rate``, ``pt_stat`` (NaN when degenerate), ``pt_pvalue``,
        ``n_days``.
    """
    y_true = np.asarray(y_true, dtype=float)
    up_real = (np.diff(y_true) > 0).astype(float)
    up_pred = np.asarray(positions_described, dtype=float)
    n = len(up_real)
    phat = float(np.mean(up_real == up_pred))
    py = float(np.mean(up_real))
    px = float(np.mean(up_pred))
    pstar = py * px + (1 - py) * (1 - px)
    var_phat = pstar * (1 - pstar) / n
    var_pstar = (
        (2 * py - 1) ** 2 * px * (1 - px) / n
        + (2 * px - 1) ** 2 * py * (1 - py) / n
        + 4 * py * px * (1 - py) * (1 - px) / n**2
    )
    denom = var_phat - var_pstar
    if denom <= 0:
        return {
            "hit_rate": phat,
            "pt_stat": float("nan"),
            "pt_pvalue": float("nan"),
            "n_days": float(n),
        }
    z = (phat - pstar) / np.sqrt(denom)
    return {
        "hit_rate": phat,
        "pt_stat": float(z),
        "pt_pvalue": _normal_two_sided_p(float(z)),
        "n_days": float(n),
    }


def directional_symmetric(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Symmetric directional accuracy: sign(ΔPred) vs sign(ΔTrue), with PT.

    The primary directional metric (validator finding: the long-cash signal
    is quasi-degenerate — 2.7% long days on MSFT makes its PT test
    powerless and its hit rate uninterpretable). Also reports the trivial
    "always up" base rate, which any directional claim must beat.

    Parameters
    ----------
    y_true, y_pred:
        Price-scale test series (aligned, length n).

    Returns
    -------
    dict[str, float]
        ``hit_rate``, ``pt_stat``, ``pt_pvalue``, ``always_up_rate``,
        ``n_days``.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float).flatten()
    up_real = (np.diff(y_true) > 0).astype(float)
    up_pred = (np.diff(y_pred) > 0).astype(float)
    n = len(up_real)
    phat = float(np.mean(up_real == up_pred))
    py, px = float(np.mean(up_real)), float(np.mean(up_pred))
    pstar = py * px + (1 - py) * (1 - px)
    var_phat = pstar * (1 - pstar) / n
    var_pstar = (
        (2 * py - 1) ** 2 * px * (1 - px) / n
        + (2 * px - 1) ** 2 * py * (1 - py) / n
        + 4 * py * px * (1 - py) * (1 - px) / n**2
    )
    denom = var_phat - var_pstar
    z = (phat - pstar) / np.sqrt(denom) if denom > 0 else float("nan")
    return {
        "hit_rate": phat,
        "pt_stat": float(z),
        "pt_pvalue": _normal_two_sided_p(float(z)) if np.isfinite(z) else float("nan"),
        "always_up_rate": py,
        "n_days": float(n),
    }


def _normal_two_sided_p(z: float) -> float:
    """Two-sided p-value under the standard normal."""
    from math import erf, sqrt

    return 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))


def diebold_mariano(
    y_true: np.ndarray,
    y_pred_model: np.ndarray,
    y_pred_naive: np.ndarray,
    power: int = 2,
    loss: str = "power",
    hac_lags: int = 0,
) -> dict[str, float]:
    """Diebold-Mariano (1995) test of equal predictive accuracy, h = 1.

    Loss differential d_t = L(model_t) - L(naive_t). Even at h = 1 the loss
    differential of a badly misspecified forecaster can be strongly
    autocorrelated (here: ~0.96, dominated by the out-of-support regime), so
    the plain-variance statistic wildly overstates significance; the HAC
    (Newey-West, Bartlett kernel) long-run variance is the defensible
    version. Positive statistic favours the naive.

    Parameters
    ----------
    y_true:
        Realized values (aligned).
    y_pred_model, y_pred_naive:
        Competing forecasts on the same support.
    power:
        1 for absolute loss, 2 for squared loss (when ``loss='power'``).
    loss:
        ``'power'`` for |e|^power on levels; ``'ape'`` for absolute
        percentage error (more stationary across price regimes).
    hac_lags:
        0 for the plain variance; L>0 for Newey-West with L lags.

    Returns
    -------
    dict[str, float]
        ``dm_stat``, ``pvalue`` (two-sided normal), ``mean_loss_diff``, ``n``.
    """
    y_true = np.asarray(y_true, dtype=float)
    e_m = y_true - np.asarray(y_pred_model, dtype=float).flatten()
    e_n = y_true - np.asarray(y_pred_naive, dtype=float).flatten()
    if loss == "ape":
        d = np.abs(e_m / y_true) - np.abs(e_n / y_true)
    else:
        d = np.abs(e_m) ** power - np.abs(e_n) ** power
    n = len(d)
    dc = d - d.mean()
    lrv = float(np.mean(dc * dc))
    for lag in range(1, int(hac_lags) + 1):
        w = 1.0 - lag / (hac_lags + 1.0)
        gamma = float(np.mean(dc[lag:] * dc[:-lag]))
        lrv += 2.0 * w * gamma
    if lrv <= 0:
        return {
            "dm_stat": float("nan"),
            "pvalue": float("nan"),
            "mean_loss_diff": float(np.mean(d)),
            "n": float(n),
        }
    stat = float(np.mean(d) / np.sqrt(lrv / n))
    return {
        "dm_stat": stat,
        "pvalue": _normal_two_sided_p(stat),
        "mean_loss_diff": float(np.mean(d)),
        "n": float(n),
    }


# ---------------------------------------------------------------------------
# Persistence diagnostics — is the model a lagged copy of the price?
# ---------------------------------------------------------------------------


def persistence_diagnostics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Quantify how much the prediction tracks *yesterday's* price.

    Compares the prediction against today's realized close vs yesterday's:
    a near-persistence forecaster is closer (lower RMSE, higher
    correlation) to the lagged series than to the target itself.

    Parameters
    ----------
    y_true, y_pred:
        Price-scale test series (aligned, length n).

    Returns
    -------
    dict[str, float]
        RMSE and Pearson correlation of pred vs today and vs yesterday,
        on the common support t = 1..n-1.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float).flatten()
    pred, today, yesterday = y_pred[1:], y_true[1:], y_true[:-1]

    def _rmse(a: np.ndarray, b: np.ndarray) -> float:
        """Root mean squared error between two aligned arrays."""
        return float(np.sqrt(np.mean((a - b) ** 2)))

    return {
        "rmse_vs_today": _rmse(pred, today),
        "rmse_vs_yesterday": _rmse(pred, yesterday),
        "corr_vs_today": float(np.corrcoef(pred, today)[0, 1]),
        "corr_vs_yesterday": float(np.corrcoef(pred, yesterday)[0, 1]),
    }
