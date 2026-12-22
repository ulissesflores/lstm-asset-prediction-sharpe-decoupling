# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Multi-seed stability study of the headline claims (is any one an initialization fluke?).

Re-trains the faithful LSTM protocol under N seeds per asset and records the
distribution of every headline metric (normalized/price MAPE, MASE, hit
rate, Sharpe of both strategy variants and Buy-and-Hold). Motivated by two
facts: the original notebook fixed no seed, and the single-seed replication
gave, for seed 42, a normalized-MAPE ordering (BTC < MSFT) that reverses in price
units; the original's own seed is unknown, so the per-seed spread is reported as a finding.

Training the 20 seeds is Track 2 of ``REPRODUCIBILITY.md`` (TensorFlow, both assets, needs the
MSFT snapshot that is not distributed). Track 1 re-derives ``multiseed.json`` from the frozen
per-seed table with ``--from-csv`` (see ``scripts/derive_results.py``).

Usage: python scripts/multiseed_lstm.py [--out-dir output] [--from-csv]
Output: <out-dir>/multiseed.json + <out-dir>/tables/multiseed_metrics.csv

Status
------
Part I stability study, 20 seeds (article, Section 5.1); post hoc.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from pipeline import (  # noqa: E402
    directional_stats,
    error_metrics,
    inverse_transform_close,
    mase,
    sharpe_daily,
    strategy_positions_described,
    strategy_positions_original,
    strategy_returns,
)
from run_experiment import prepare_asset, train_lstm, verify_data  # noqa: E402


def one_seed(name: str, prep: dict, cfg: dict, seed: int) -> dict:
    """Train under one seed and extract the headline metrics.

    Parameters
    ----------
    name:
        Asset label.
    prep:
        Output of ``prepare_asset`` (reused across seeds — data is fixed).
    cfg:
        Parsed config.
    seed:
        Keras/NumPy global seed for this training.

    Returns
    -------
    dict
        Flat metric row for the per-seed table.
    """
    y_pred = train_lstm(prep["x_train"], prep["y_train"], prep["x_test"], prep["y_test"], cfg, seed)
    y_test = prep["y_test"]
    scaler = prep["scaler"]
    true_price = inverse_transform_close(scaler, y_test)
    pred_price = inverse_transform_close(scaler, y_pred)
    norm = error_metrics(y_test, y_pred)
    price = error_metrics(true_price, pred_price)
    scaled = mase(true_price, pred_price, prep["train_prices"])
    pos_ls = strategy_positions_original(true_price, pred_price)
    pos_lc = strategy_positions_described(true_price, pred_price)
    direc = directional_stats(true_price, pos_lc)
    return {
        "asset": name,
        "seed": seed,
        "rmse_norm": norm["rmse"],
        "mape_norm_pct": norm["mape_pct"],
        "rmse_price": price["rmse"],
        "mape_price_pct": price["mape_pct"],
        "mase": scaled["mase"],
        "hit_rate": direc["hit_rate"],
        "pt_pvalue": direc["pt_pvalue"],
        "sharpe_ls_daily": sharpe_daily(strategy_returns(true_price, pos_ls)),
        "sharpe_lc_daily": sharpe_daily(strategy_returns(true_price, pos_lc)),
    }


def main(out_dir: Path) -> None:
    """Run the multi-seed sweep and write summary statistics.

    Parameters
    ----------
    out_dir : Path
        Directory receiving ``tables/multiseed_metrics.csv`` and ``multiseed.json``.
    """
    cfg = json.loads((ROOT / "configs" / "run.json").read_text(encoding="utf-8"))
    verify_data(cfg)
    seeds = cfg["extensions"]["multiseed"]
    rows: list[dict] = []
    for name, key in (("BTC", "btc_features"), ("MSFT", "msft_features")):
        prep = prepare_asset(ROOT / cfg["data"][key], cfg)
        bh = sharpe_daily(
            np.diff(inverse_transform_close(prep["scaler"], prep["y_test"]))
            / inverse_transform_close(prep["scaler"], prep["y_test"])[:-1]
        )
        for seed in seeds:
            row = one_seed(name, prep, cfg, seed)
            row["sharpe_bh_daily"] = bh
            rows.append(row)
            print(
                f"[seed {seed:>3}] {name}: mape_norm={row['mape_norm_pct']:.2f}% "
                f"mape_price={row['mape_price_pct']:.2f}% mase={row['mase']:.1f} "
                f"sharpe_ls={row['sharpe_ls_daily']:.4f}",
                flush=True,
            )

    df = pd.DataFrame(rows)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "tables" / "multiseed_metrics.csv", index=False)
    summarize(df, seeds, out_dir / "multiseed.json")


def summarize(df: pd.DataFrame, seeds: list[int], out_path: Path) -> None:
    """Write multiseed.json from the per-seed table.

    Includes the paired ordering analysis in BOTH scales (the price-scale
    ordering is computed per seed, not asserted from the means).

    Parameters
    ----------
    df : pd.DataFrame
        Per-seed metrics table (``multiseed_metrics.csv``).
    seeds : list of int
        Seeds present in the table.
    out_path : Path
        Destination of the summary JSON.
    """
    from scipy import stats as st

    summary: dict = {"n_seeds": len(seeds), "seeds": seeds, "per_asset": {}}
    for name in ("BTC", "MSFT"):
        sub = df[df["asset"] == name]
        summary["per_asset"][name] = {
            col: {
                "mean": float(sub[col].mean()),
                "std": float(sub[col].std(ddof=1)),
                "min": float(sub[col].min()),
                "max": float(sub[col].max()),
            }
            for col in (
                "mape_norm_pct",
                "mape_price_pct",
                "mase",
                "hit_rate",
                "sharpe_ls_daily",
                "sharpe_lc_daily",
            )
        }
    ordering: dict = {}
    for col, label in (("mape_norm_pct", "norm"), ("mape_price_pct", "price")):
        btc = df[df["asset"] == "BTC"].set_index("seed")[col].sort_index()
        msft = df[df["asset"] == "MSFT"].set_index("seed")[col].sort_index()
        diff = btc - msft
        t = st.ttest_rel(btc, msft)
        w = st.wilcoxon(btc, msft)
        ordering[label] = {
            "frac_seeds_btc_lower": float((btc < msft).mean()),
            "paired_diff_mean": float(diff.mean()),
            "paired_diff_std": float(diff.std(ddof=1)),
            "ttest_pvalue": float(t.pvalue),
            "wilcoxon_pvalue": float(w.pvalue),
            "per_seed_diff": [float(x) for x in diff.tolist()],
        }
    summary["ordering_btc_vs_msft"] = ordering
    # retro-compat key (norm-scale fraction)
    summary["ordering_btc_lower_mape_norm_frac"] = ordering["norm"]["frac_seeds_btc_lower"]
    summary["sharpe_ls_sign_positive_frac"] = {
        name: float((df[(df["asset"] == name)]["sharpe_ls_daily"] > 0).mean())
        for name in ("BTC", "MSFT")
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] multiseed -> {out_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Multi-seed stability study.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output")
    parser.add_argument(
        "--from-csv", action="store_true", help="re-derive multiseed.json from the per-seed table"
    )
    args = parser.parse_args()
    if args.from_csv:
        _df = pd.read_csv(args.out_dir / "tables" / "multiseed_metrics.csv")
        summarize(_df, sorted(_df["seed"].unique().tolist()), args.out_dir / "multiseed.json")
    else:
        main(args.out_dir)
