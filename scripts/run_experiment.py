# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Faithful, deterministic re-execution of the LSTM asset-prediction study.

Reproduces the exact protocol of ``step3_modeling_lstm.ipynb`` (window 10,
70/30 temporal split, MinMax fit on train, LSTM(64)+Dense(1), Adam/MSE,
20 epochs, batch 16) over the frozen data snapshots archived from the
author's supplementary archive, then layers the Codex Hash evaluation
extensions on top of the SAME predictions: price-scale metrics, naive
random-walk baseline, MASE, directional accuracy with Pesaran-Timmermann,
both strategy variants (executed long-short and described long-cash) plus
Buy-and-Hold, transaction-cost sensitivity, Sharpe bootstrap CIs and
persistence diagnostics.

This is Track 2 of ``REPRODUCIBILITY.md`` (retrains the model, needs TensorFlow). Track 1
(``scripts/derive_results.py``) re-derives the metrics from the frozen predictions without it
when the repository owner's private predictions are present (neither asset's predictions is
distributed; see ``data/README.md``).

Usage: python scripts/run_experiment.py [--seed 42] [--assets BTC MSFT] [--out-dir output]
Outputs: <out-dir>/results.json, <out-dir>/predictions.npz, <out-dir>/tables/summary_metrics.csv

Inputs
------
``configs/run.json`` and the frozen price snapshots (not distributed).

Status
------
Track 2 of Part I (article, Sections 3 to 5); post hoc re-execution of an earlier study, not
pre-registered.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from hash_utils import sha256_file  # noqa: E402
from pipeline import (  # noqa: E402
    FEATURES,
    TARGET,
    add_features,
    create_sequences,
    diebold_mariano,
    directional_stats,
    directional_symmetric,
    error_metrics,
    inverse_transform_close,
    mase,
    persistence_diagnostics,
    sharpe_bootstrap_ci,
    sharpe_daily,
    sharpe_diff_block_ci,
    sharpe_notebook_style,
    strategy_positions_described,
    strategy_positions_original,
    strategy_returns,
)

# Archival numbers from the author's original notebook run. NOTE the scales:
# rmse/mae/mape were computed on MinMax-NORMALIZED values (before inversion);
# the Sharpe was computed on PRICE-scale returns, notebook-style (re-derived
# from the cumulative curve, dropping the first return), rf=0, daily.
ARCHIVAL = {
    "BTC": {
        "rmse_norm": 0.3682649342999943,
        "mae_norm": 0.18171739872306822,
        "mape_norm_pct": 10.25914901137312,
        "sharpe_price_nbstyle": 0.0064,
    },
    "MSFT": {
        "rmse_norm": 0.42304925194390164,
        "mae_norm": 0.33519851338901163,
        "mape_norm_pct": 16.251900921605056,
        "sharpe_price_nbstyle": -0.0322,
    },
}


def verify_data(cfg: dict, assets: tuple[str, ...] = ("BTC", "MSFT")) -> dict[str, str]:
    """Hash-check the frozen data snapshots against the config contract.

    Parameters
    ----------
    cfg : dict
        Parsed ``configs/run.json``.
    assets : tuple of str, optional
        Assets whose snapshots are required (``BTC``, ``MSFT``).

    Returns
    -------
    dict[str, str]
        Verified sha256 per relative path.

    Raises
    ------
    RuntimeError
        If a required snapshot is missing or its hash diverges from the frozen contract. The
        snapshots (BTC and MSFT) are not distributed (see ``data/README.md``).
    """
    wanted = {cfg["data"][f"{a.lower()}_{kind}"] for a in assets for kind in ("raw", "features")}
    verified = {}
    for rel, expected in cfg["data"]["expected_sha256"].items():
        if rel not in wanted:
            continue
        if not (ROOT / rel).is_file():
            raise RuntimeError(f"missing data snapshot: {rel} (see data/README.md)")
        actual = sha256_file(ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"data snapshot mismatch: {rel} {actual} != {expected}")
        verified[rel] = actual
    return verified


def fidelity_check_features(raw_csv: Path, features_csv: Path) -> dict[str, float]:
    """Prove that the archived feature CSV derives from the raw CSV via step2.

    Recomputes the 7 indicators from the raw OHLCV snapshot and compares
    them column-by-column against the archived ``*_with_features.csv``.

    Parameters
    ----------
    raw_csv, features_csv:
        Paths to the frozen raw and feature snapshots.

    Returns
    -------
    dict[str, float]
        Max absolute relative deviation per indicator column.

    Raises
    ------
    RuntimeError
        If any column deviates beyond float-serialization tolerance.
    """
    raw = pd.read_csv(raw_csv)
    archived = pd.read_csv(features_csv)
    recomputed = add_features(raw)
    devs: dict[str, float] = {}
    for col in FEATURES:
        a = archived[col].to_numpy(dtype=float)
        b = recomputed[col].to_numpy(dtype=float)
        mask = ~(np.isnan(a) | np.isnan(b))
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise RuntimeError(f"{features_csv.name}:{col}: NaN pattern differs")
        scale = np.maximum(np.abs(a[mask]), 1e-12)
        dev = float(np.max(np.abs(a[mask] - b[mask]) / scale))
        devs[col] = dev
        if dev > 1e-9:
            raise RuntimeError(f"{features_csv.name}:{col}: max rel dev {dev:.3e} > 1e-9")
    return devs


def train_lstm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    cfg: dict,
    seed: int,
    verbose: int = 0,
) -> np.ndarray:
    """Train the notebook's LSTM(64)+Dense(1) deterministically; predict test.

    Parameters
    ----------
    x_train, y_train, x_test, y_test:
        Windowed, scaled arrays from ``create_sequences``.
    cfg:
        Parsed config (``protocol_faithful`` section).
    seed:
        Global Keras/NumPy/Python seed for this training run.
    verbose:
        Keras fit verbosity.

    Returns
    -------
    np.ndarray
        Scaled test predictions, shape (n_test,).
    """
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    proto = cfg["protocol_faithful"]
    model = tf.keras.Sequential(
        [
            tf.keras.layers.LSTM(
                64, input_shape=(x_train.shape[1], x_train.shape[2]), return_sequences=False
            ),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=proto["optimizer"], loss=proto["loss"])
    model.fit(
        x_train,
        y_train,
        epochs=proto["epochs"],
        batch_size=proto["batch_size"],
        validation_data=(x_test, y_test),
        verbose=verbose,
    )
    return model.predict(x_test, verbose=0).flatten()


def prepare_asset(features_csv: Path, cfg: dict) -> dict:
    """Load, split, scale and window one asset exactly as step3 does.

    Parameters
    ----------
    features_csv:
        Frozen ``*_with_features.csv`` snapshot.
    cfg:
        Parsed config.

    Returns
    -------
    dict
        Arrays and metadata: x/y train/test, scaler, price series, dates.
    """
    from sklearn.preprocessing import MinMaxScaler

    proto = cfg["protocol_faithful"]
    df = pd.read_csv(features_csv)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.dropna()
    matrix = df[FEATURES + [TARGET]]
    train_size = int(len(df) * proto["train_frac"])
    train, test = matrix.iloc[:train_size], matrix.iloc[train_size:]
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train)
    test_scaled = scaler.transform(test)
    window = proto["window"]
    x_train, y_train = create_sequences(train_scaled, window)
    x_test, y_test = create_sequences(test_scaled, window)
    test_dates = df["Date"].iloc[train_size + window :].dt.strftime("%Y-%m-%d").tolist()
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "scaler": scaler,
        "train_prices": train[TARGET].to_numpy(dtype=float),
        "n_obs": len(df),
        "train_size": train_size,
        "date_first": str(df["Date"].iloc[0].date()),
        "date_last": str(df["Date"].iloc[-1].date()),
        "test_dates": test_dates,
    }


def evaluate_asset(
    name: str,
    prep: dict,
    y_pred_scaled: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    prices: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Full evaluation of one asset: faithful metrics + all extensions.

    Parameters
    ----------
    name:
        Asset label ("BTC"/"MSFT").
    prep:
        Output of ``prepare_asset``.
    y_pred_scaled:
        Scaled test predictions from ``train_lstm``.
    cfg:
        Parsed config.
    rng:
        Seeded generator for the bootstrap.
    prices:
        Optional frozen ``(true_price, pred_price)`` pair used instead of inverting the
        scaler; Track 1 passes the prices stored in ``predictions.npz`` this way.

    Returns
    -------
    dict
        Nested results block for ``results.json``.
    """
    ext = cfg["extensions"]
    ann = float(np.sqrt(ext["annualization_days"]))
    y_test = prep["y_test"]

    norm = error_metrics(y_test, y_pred_scaled)
    if prices is None:
        true_price = inverse_transform_close(prep["scaler"], y_test)
        pred_price = inverse_transform_close(prep["scaler"], y_pred_scaled)
    else:
        true_price, pred_price = prices
    price = error_metrics(true_price, pred_price)

    # naive random-walk on the common support t=1..n-1 (fair comparison)
    naive_price = error_metrics(true_price[1:], true_price[:-1])
    model_common = error_metrics(true_price[1:], pred_price[1:])
    naive_norm = error_metrics(y_test[1:], y_test[:-1])
    model_norm_common = error_metrics(y_test[1:], y_pred_scaled[1:])
    scaled = mase(true_price, pred_price, prep["train_prices"])

    pos_orig = strategy_positions_original(true_price, pred_price)
    pos_desc = strategy_positions_described(true_price, pred_price)
    pos_bh = np.ones(len(true_price) - 1)

    block = int(ext.get("bootstrap_block_days", 20))
    strategies = {}
    for label, pos in (
        ("long_short_executed", pos_orig),
        ("long_cash_described", pos_desc),
        ("buy_and_hold", pos_bh),
    ):
        per_cost = {}
        for bps in ext["transaction_costs_bps"]:
            rets = strategy_returns(true_price, pos, cost_bps=bps)
            sd = sharpe_daily(rets)
            lo_i, hi_i = sharpe_bootstrap_ci(
                rets, ext["bootstrap_resamples"], ext["bootstrap_ci"], rng, block=1
            )
            lo_b, hi_b = sharpe_bootstrap_ci(
                rets, ext["bootstrap_resamples"], ext["bootstrap_ci"], rng, block=block
            )
            per_cost[f"{bps}bps"] = {
                "sharpe_daily": sd,
                "sharpe_annualized": sd * ann if np.isfinite(sd) else None,
                "sharpe_daily_ci95_block": [lo_b, hi_b],
                "sharpe_daily_ci95_iid": [lo_i, hi_i],
                "cumulative_return": float(np.prod(1 + rets) - 1),
                "mean_daily_return": float(np.mean(rets)),
            }
        strategies[label] = per_cost
    strategies["long_short_executed"]["sharpe_notebook_style_0bps"] = sharpe_notebook_style(
        strategy_returns(true_price, pos_orig, cost_bps=0.0)
    )
    # honest test for the long-cash-vs-B&H reading (paired block bootstrap)
    rets_lc = strategy_returns(true_price, pos_desc, cost_bps=0.0)
    rets_bh = strategy_returns(true_price, pos_bh, cost_bps=0.0)
    strategies["long_cash_vs_bh_sharpe_diff"] = sharpe_diff_block_ci(
        rets_lc, rets_bh, ext["bootstrap_resamples"], ext["bootstrap_ci"], rng, block=block
    )
    strategies["long_cash_exposure"] = {
        "frac_days_long": float(np.mean(pos_desc)),
        "last_long_day": (
            prep["test_dates"][int(np.max(np.nonzero(pos_desc)[0])) + 1] if pos_desc.any() else None
        ),
    }

    # peak analysis with CONSISTENT date pairing
    i_peak = int(np.argmax(true_price))
    i_pmax = int(np.argmax(pred_price))
    peak = {
        "real_peak_date": prep["test_dates"][i_peak],
        "real_peak_price": float(true_price[i_peak]),
        "pred_on_real_peak_day": float(pred_price[i_peak]),
        "error_on_real_peak_day_pct": float((pred_price[i_peak] / true_price[i_peak] - 1) * 100),
        "pred_max_date": prep["test_dates"][i_pmax],
        "pred_max_price": float(pred_price[i_pmax]),
        "true_on_pred_max_day": float(true_price[i_pmax]),
    }

    return {
        "peak_analysis": peak,
        "n_obs_after_dropna": prep["n_obs"],
        "train_size": prep["train_size"],
        "n_test_predictions": int(len(y_test)),
        "date_range": [prep["date_first"], prep["date_last"]],
        "archival_reference": ARCHIVAL[name],
        "replicated_normalized_scale": norm,
        "price_scale": price,
        "naive_baseline_common_support": {
            "model_price": model_common,
            "naive_price": naive_price,
            "model_normalized": model_norm_common,
            "naive_normalized": naive_norm,
        },
        "mase": scaled,
        "diebold_mariano_vs_naive": {
            # HAC is the defensible statistic (loss differential autocorr ~0.96);
            # plain variance kept only for transparency of the naive computation
            "squared_hac12": diebold_mariano(
                true_price[1:], pred_price[1:], true_price[:-1], power=2, hac_lags=12
            ),
            "squared_hac20": diebold_mariano(
                true_price[1:], pred_price[1:], true_price[:-1], power=2, hac_lags=20
            ),
            "ape_hac12": diebold_mariano(
                true_price[1:], pred_price[1:], true_price[:-1], loss="ape", hac_lags=12
            ),
            "ape_hac20": diebold_mariano(
                true_price[1:], pred_price[1:], true_price[:-1], loss="ape", hac_lags=20
            ),
            "squared_plain": diebold_mariano(
                true_price[1:], pred_price[1:], true_price[:-1], power=2
            ),
        },
        "directional_symmetric": directional_symmetric(true_price, pred_price),
        "directional_longcash_signal": directional_stats(true_price, pos_desc),
        "strategies": strategies,
        "persistence": persistence_diagnostics(true_price, pred_price),
    }


def summary_table(out: dict) -> pd.DataFrame:
    """Build the one-row-per-asset headline table from a results block.

    Parameters
    ----------
    out : dict
        Parsed ``results.json`` content.

    Returns
    -------
    pd.DataFrame
        Table written to ``output/tables/summary_metrics.csv``.
    """
    rows = []
    for name, a in out["assets"].items():
        rows.append(
            {
                "Ativo": name,
                "RMSE_norm": a["replicated_normalized_scale"]["rmse"],
                "MAE_norm": a["replicated_normalized_scale"]["mae"],
                "MAPE_norm_pct": a["replicated_normalized_scale"]["mape_pct"],
                "RMSE_price": a["price_scale"]["rmse"],
                "MAE_price": a["price_scale"]["mae"],
                "MAPE_price_pct": a["price_scale"]["mape_pct"],
                "MAPE_naive_price_pct": a["naive_baseline_common_support"]["naive_price"][
                    "mape_pct"
                ],
                "MASE": a["mase"]["mase"],
                "hit_rate_symmetric": a["directional_symmetric"]["hit_rate"],
                "sharpe_LS_0bps_daily": a["strategies"]["long_short_executed"]["0bps"][
                    "sharpe_daily"
                ],
                "sharpe_BH_0bps_daily": a["strategies"]["buy_and_hold"]["0bps"]["sharpe_daily"],
            }
        )
    return pd.DataFrame(rows)


def main(seed_override: int | None, assets: tuple[str, ...], out_dir: Path) -> None:
    """Run the faithful re-execution and write results/predictions.

    Parameters
    ----------
    seed_override:
        Optional seed replacing the config default (used by multiseed).
    assets:
        Assets to retrain, in processing order (the bootstrap generator is shared, so BTC
        alone reproduces the BTC block of the full run exactly).
    out_dir:
        Directory receiving ``results.json``, ``predictions.npz`` and ``tables/``.
    """
    cfg = json.loads((ROOT / "configs" / "run.json").read_text(encoding="utf-8"))
    seed = seed_override if seed_override is not None else cfg["extensions"]["seed"]
    verified = verify_data(cfg, assets)

    fidelity = {
        a.lower(): fidelity_check_features(
            ROOT / cfg["data"][f"{a.lower()}_raw"], ROOT / cfg["data"][f"{a.lower()}_features"]
        )
        for a in assets
    }

    out: dict = {
        "experiment": cfg["experiment"],
        "seed": seed,
        "data_sha256": verified,
        "fidelity_max_rel_dev": {k: max(v.values()) for k, v in fidelity.items()},
        "assets": {},
    }
    npz: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(seed)
    for name in assets:
        prep = prepare_asset(ROOT / cfg["data"][f"{name.lower()}_features"], cfg)
        y_pred = train_lstm(
            prep["x_train"], prep["y_train"], prep["x_test"], prep["y_test"], cfg, seed
        )
        out["assets"][name] = evaluate_asset(name, prep, y_pred, cfg, rng)
        npz[f"{name}_y_test_scaled"] = prep["y_test"]
        npz[f"{name}_y_pred_scaled"] = y_pred
        npz[f"{name}_true_price"] = inverse_transform_close(prep["scaler"], prep["y_test"])
        npz[f"{name}_pred_price"] = inverse_transform_close(prep["scaler"], y_pred)
        npz[f"{name}_test_dates"] = np.array(prep["test_dates"])

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(out_dir / "predictions.npz", **npz)

    (out_dir / "tables").mkdir(exist_ok=True)
    summary_table(out).to_csv(out_dir / "tables" / "summary_metrics.csv", index=False)
    print(f"[OK] seed={seed} results and predictions -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Faithful re-execution of the LSTM study.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--assets", nargs="+", choices=("BTC", "MSFT"), default=["BTC", "MSFT"])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    main(args.seed, tuple(args.assets), args.out_dir)
