# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Generate every paper figure (PDF + SVG + PNG) from the frozen results.

Inputs: output/results.json, the frozen predictions and output/tables/multiseed_metrics.csv.
The figures that plot a test-period price series (fig2, fig6, and fig3, fig5) are drawn only when
the predictions that hold it are present (they are provider data and are not distributed), and
only as PNG: a vector file would carry the plotted values. fig1 and fig4 plot no price series and
need only the frozen results.
No figure without a claim; each figure maps to a specific claim in the paper. Axis labels and
legends are in Portuguese, as in the paper.

Claim map (numbered in order of first mention in the paper — APA strict):
- fig1_scale_artifact       -> (Sec 5.1) multiseed MAPE in normalized vs price scale: the
                               BTC<MSFT ordering is systematic in norm, vanishes in price
- fig2_btc_forecast_price   -> (Sec 5.2) BTC forecast in PRICE scale with the naive
                               random-walk overlaid (visually indistinguishable)
- fig3_msft_forecast_price  -> (Sec 5.2) same for MSFT
- fig4_multiseed_sharpe     -> (Sec 5.4) per-seed daily Sharpe of the executed strategy vs
                               zero line and vs Buy-and-Hold (indistinguishable from zero)
- fig5_cumulative_strategies-> (Sec 5.4) executed long-short vs described long-cash vs
                               Buy-and-Hold, gross and net of 25 bps (economic irrelevance)
- fig6_persistence_zoom     -> (Sec 5.5) mechanism: prediction ~ yesterday's close inside
                               the support, level collapse outside it

Usage: python scripts/make_figures.py [--out-dir output/figures]

Outputs
-------
``output/figures/fig*.{pdf,svg,png}``; the price-series figures are PNG only.

Status
------
Figures 1 to 6 of the article; post hoc.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hash_utils import load_predictions

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "output" / "figures"

COLOR_REAL = "#33393f"
COLOR_PRED = "#c44e52"
COLOR_NAIVE = "#4878a8"
COLOR_BH = "#55a868"
COLOR_LC = "#dd8452"


def save(fig, name: str, exts: tuple[str, ...] = ("pdf", "svg", "png")) -> None:
    """Persist a figure with tight layout, as PDF + SVG + PNG unless ``exts`` says otherwise."""
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in exts:
        fig.savefig(FIG / f"{name}.{ext}", dpi=150)
    plt.close(fig)
    print(f"[OK] {name}.{{{','.join(exts)}}}")


# Close max of the TRAIN slice (scaler ceiling) — anchors the "support" line
TRAIN_MAX = {"BTC": 19114.2, "MSFT": 114.05}


def _dates(npz, asset: str) -> np.ndarray:
    """Test-set dates of one asset as matplotlib-friendly datetimes."""
    return pd.to_datetime(npz[f"{asset}_test_dates"].astype(str)).to_numpy()


def _fmt_xdate(ax, maxticks: int = 7) -> None:
    """Readable date axis: few ticks, small font, no label collision."""
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=maxticks))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax.tick_params(axis="x", labelsize=8)


def _forecast_figure(npz, asset: str, ylabel: str, name: str) -> None:
    """Price-scale forecast figure with the naive baseline and train ceiling."""
    d = _dates(npz, asset)
    true = npz[f"{asset}_true_price"]
    pred = npz[f"{asset}_pred_price"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(d, true, color=COLOR_REAL, linewidth=1.2, label="real")
    ax.plot(d[1:], true[:-1], color=COLOR_NAIVE, linewidth=1.0, alpha=0.9, label="ingênua (ontem)")
    ax.plot(d, pred, color=COLOR_PRED, linewidth=1.1, alpha=0.9, label="LSTM")
    ax.axhline(TRAIN_MAX[asset], color="#888888", linestyle=":", linewidth=1.0)
    ax.annotate(
        "teto do treino",
        xy=(d[-1], TRAIN_MAX[asset]),
        xytext=(-2, 4),
        textcoords="offset points",
        ha="right",
        fontsize=7,
        color="#555555",
        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85),
    )
    ax.set_ylabel(ylabel)
    _fmt_xdate(ax)
    ax.legend(fontsize=8, loc="upper left")
    save(fig, name, ("png",))


def _cumulative_figure(npz) -> None:
    """Cumulative return of the strategies per asset (gross, and long-short net of 25 bps)."""
    from pipeline import (
        strategy_positions_described,
        strategy_positions_original,
        strategy_returns,
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax, asset_name in ((axes[0], "BTC"), (axes[1], "MSFT")):
        d = _dates(npz, asset_name)[1:]
        true = npz[f"{asset_name}_true_price"]
        pred = npz[f"{asset_name}_pred_price"]
        pos_ls = strategy_positions_original(true, pred)
        pos_lc = strategy_positions_described(true, pred)
        curves = {
            "comprar e manter": np.cumprod(1 + np.diff(true) / true[:-1]),
            "long-short (executada)": np.cumprod(1 + strategy_returns(true, pos_ls)),
            "long-short, 25 pontos-base": np.cumprod(1 + strategy_returns(true, pos_ls, 25)),
            "long-cash (descrita)": np.cumprod(1 + strategy_returns(true, pos_lc)),
        }
        styles = {
            "comprar e manter": (COLOR_BH, "-"),
            "long-short (executada)": (COLOR_PRED, "-"),
            "long-short, 25 pontos-base": (COLOR_PRED, ":"),
            "long-cash (descrita)": (COLOR_LC, "--"),
        }
        for label, curve in curves.items():
            color, ls = styles[label]
            ax.plot(d, curve, color=color, linestyle=ls, linewidth=1.2, label=label)
        ax.set_yscale("log")
        from matplotlib.ticker import FuncFormatter, LogLocator

        ax.yaxis.set_major_locator(LogLocator(base=2))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
        ax.set_title(asset_name, fontsize=10)
        _fmt_xdate(ax)
    axes[0].set_ylabel("retorno acumulado (escala log)")
    axes[0].legend(fontsize=7, loc="upper left")
    save(fig, "fig5_cumulative_strategies", ("png",))


def main(fig_dir: Path = FIG) -> None:
    """Build all figures from the persisted run artifacts.

    Parameters
    ----------
    fig_dir : Path, optional
        Directory receiving the figures (Track 1 points it at a temporary directory so the
        sealed ``output/figures`` stays untouched).
    """
    global FIG
    FIG = fig_dir
    results = json.loads((ROOT / "output" / "results.json").read_text(encoding="utf-8"))
    npz = load_predictions(ROOT)
    has_btc = "BTC_true_price" in npz.files
    has_msft = "MSFT_true_price" in npz.files
    ms = pd.read_csv(ROOT / "output" / "tables" / "multiseed_metrics.csv")

    # fig1/fig2 — forecasts in price scale, naive overlaid
    if has_btc:
        _forecast_figure(npz, "BTC", "BTC-USD (US$)", "fig2_btc_forecast_price")
    else:
        print("[SKIP] fig2, fig6: need the BTC predictions (BTC is not distributed)")
    if has_msft:
        _forecast_figure(npz, "MSFT", "MSFT (US$, ajustado)", "fig3_msft_forecast_price")
    else:
        print("[SKIP] fig3, fig5: need the full predictions archive (MSFT is not distributed)")

    # fig3 — the two error regimes, side by side (BTC): inside the train support
    # the forecast is persistence-shaped; outside it collapses in level
    if has_btc:
        asset = "BTC"
        d_all = _dates(npz, asset)
        true_all = npz[f"{asset}_true_price"]
        pred_all = npz[f"{asset}_pred_price"]
        inside = slice(60, 150)  # 2019 H2: prices well below the train ceiling
        outside = slice(-90, None)  # 2021: far above the ceiling
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
        for ax, sl, title in (
            (axes[0], inside, "dentro do suporte do treino"),
            (axes[1], outside, "fora do suporte (colapso de nível)"),
        ):
            idx = np.arange(len(true_all))[sl]
            d, true, pred = d_all[sl], true_all[sl], pred_all[sl]
            lagged = true_all[np.maximum(idx - 1, 0)]
            ax.plot(d, true, color=COLOR_REAL, linewidth=1.3, label="real (hoje)")
            ax.plot(
                d,
                lagged,
                color=COLOR_NAIVE,
                linewidth=1.1,
                linestyle="--",
                label="real deslocado 1 dia",
            )
            ax.plot(d, pred, color=COLOR_PRED, linewidth=1.1, label="LSTM")
            ax.set_title(title, fontsize=9)
            _fmt_xdate(ax, maxticks=4)
        axes[1].axhline(TRAIN_MAX[asset], color="#888888", linestyle=":", linewidth=1.0)
        axes[0].set_ylabel("BTC-USD (US$)")
        axes[1].legend(fontsize=7, loc="lower left")
        save(fig, "fig6_persistence_zoom", ("png",))

    # fig4 — the scale artifact: multiseed MAPE, normalized vs price scale
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.4), sharey=True)
    for ax, col, title in (
        (axes[0], "mape_norm_pct", "escala normalizada"),
        (axes[1], "mape_price_pct", "escala de preço (US$)"),
    ):
        for i, asset_name in enumerate(("BTC", "MSFT")):
            vals = ms[ms["asset"] == asset_name][col]
            x = np.full(len(vals), i, dtype=float)
            x += np.linspace(-0.12, 0.12, len(vals))
            ax.plot(
                x,
                vals,
                "o",
                ms=4,
                alpha=0.55,
                color=COLOR_PRED if asset_name == "BTC" else COLOR_NAIVE,
            )
            ax.hlines(vals.mean(), i - 0.22, i + 0.22, color="#222222", linewidth=1.6)
        ax.set_xticks([0, 1], ["BTC", "MSFT"])
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("MAPE (%) — 20 sementes")
    naive_btc = results["assets"]["BTC"]["naive_baseline_common_support"]["naive_price"]["mape_pct"]
    naive_msft = results["assets"]["MSFT"]["naive_baseline_common_support"]["naive_price"][
        "mape_pct"
    ]
    axes[1].hlines(naive_btc, -0.3, 0.3, color=COLOR_PRED, linestyle=":", linewidth=1.4)
    axes[1].hlines(naive_msft, 0.7, 1.3, color=COLOR_NAIVE, linestyle=":", linewidth=1.4)
    axes[1].annotate("ingênua", xy=(0.02, naive_btc + 0.35), fontsize=8, color="#333333")
    save(fig, "fig1_scale_artifact")

    # fig5 — cumulative strategies per asset (gross + 25 bps net long-short)
    if has_msft:
        _cumulative_figure(npz)

    # fig6 — per-seed daily Sharpe of the executed strategy vs zero and B&H
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    for i, asset_name in enumerate(("BTC", "MSFT")):
        sub = ms[ms["asset"] == asset_name]
        x = np.full(len(sub), i, dtype=float) + np.linspace(-0.14, 0.14, len(sub))
        ax.plot(
            x,
            sub["sharpe_ls_daily"],
            "o",
            ms=4,
            alpha=0.6,
            color=COLOR_PRED,
            label="long-short por semente" if i == 0 else None,
        )
        bh = float(sub["sharpe_bh_daily"].iloc[0])
        ax.hlines(
            bh,
            i - 0.26,
            i + 0.26,
            color=COLOR_BH,
            linewidth=1.8,
            label="comprar e manter" if i == 0 else None,
        )
        ci = results["assets"][asset_name]["strategies"]["long_short_executed"]["0bps"][
            "sharpe_daily_ci95_block"
        ]
        ax.vlines(
            i + 0.3,
            ci[0],
            ci[1],
            color="#666666",
            linewidth=2.2,
            label="IC 95%, bootstrap em blocos (semente 42)" if i == 0 else None,
        )
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_xticks([0, 1], ["BTC", "MSFT"])
    ax.set_ylabel("Sharpe diário (rf = 0)")
    ax.set_xlim(-0.5, 1.5)
    # legenda abaixo do eixo, em linha: dentro do quadro ela cobria a barra do intervalo
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
    save(fig, "fig4_multiseed_sharpe")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate the paper figures.")
    parser.add_argument("--out-dir", type=Path, default=FIG)
    main(parser.parse_args().out_dir)
