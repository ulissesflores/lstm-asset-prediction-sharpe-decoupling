# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Track 1: re-derive every result from the frozen predictions, without TensorFlow.

Takes the frozen predictions (the 551 test-day predictions of each model): the full
``output/predictions.npz`` or its BTC part ``output/predictions_btc.npz``. Both carry the
test-period close of provider data, so neither is distributed: a clean copy of the repository has
neither, and then the whole of ``results.json`` is carried from the frozen file. When they are
present (the author has them), it recomputes, with the same functions and the same
seeded bootstrap generator the training run used:

* every metric, test and strategy simulation of ``output/results.json``;
* ``output/tables/summary_metrics.csv``;
* ``output/multiseed.json`` from the frozen per-seed table ``output/tables/multiseed_metrics.csv``;
* the figures (rendered to a temporary directory and checked to exist; figure bytes depend on
  the matplotlib build and are not compared). Figures 2, 3, 5 and 6 plot a price series, are PNG
  only and are redrawn only with the predictions that hold it (3 and 5 need the full archive).

Everything is written to a temporary directory and compared with the frozen files, so the sealed
``output/`` is never touched. Floats are compared with a relative tolerance of ``1e-9`` (the
frozen run and a CI machine may differ in the last binary digit); the runner prints the largest
deviation it saw.

What is carried from the frozen ``results.json`` instead of recomputed, because it needs price files
that are not distributed (see ``data/README.md``): the MSFT row count, split size and date range,
the data hashes, and the canonical MSFT MASE (its denominator is the in-sample naive error of the
MSFT training prices). Without the predictions of an asset, or without the BTC price files, the
whole block of that asset is carried from the frozen file (``[carried] BTC block``, ``[carried]
MSFT block``); with them, everything else is recomputed from the predictions. BTC, including its
canonical MASE, is recomputed from ``data/`` and ``output/predictions_btc.npz``. In a clean copy
nothing is recomputed: the run then checks only the frozen files against each other (the 20-seed
summary, the tables) and that the figures that need no series can be drawn.

Usage: python scripts/derive_results.py [--keep DIR]
Exit code: 0 if every derived number matches the frozen one, 1 otherwise.

Status
------
Track 1 of Part I (article, Sections 4 and 5); post hoc.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import make_figures  # noqa: E402
from hash_utils import load_predictions, sha256_file  # noqa: E402
from multiseed_lstm import summarize  # noqa: E402
from run_experiment import (  # noqa: E402
    evaluate_asset,
    fidelity_check_features,
    prepare_asset,
    summary_table,
)

RTOL = 1e-9
# no price series in them: vector and raster
FIGURES = [
    f"{name}.{ext}"
    for name in ("fig1_scale_artifact", "fig4_multiseed_sharpe")
    for ext in ("pdf", "svg", "png")
]
# plot a price series (the predictions are not distributed): PNG only, drawn only when present
FIGURES_BTC = ["fig2_btc_forecast_price.png", "fig6_persistence_zoom.png"]
FIGURES_MSFT = ["fig3_msft_forecast_price.png", "fig5_cumulative_strategies.png"]


class Comparison:
    """Accumulate numeric mismatches between derived and frozen structures."""

    def __init__(self) -> None:
        """Start with no mismatches and zero worst deviation."""
        self.mismatches: list[str] = []
        self.compared = 0
        self.worst = 0.0

    def walk(self, derived, frozen, path: str = "") -> None:
        """Compare two parsed-JSON structures leaf by leaf.

        Parameters
        ----------
        derived, frozen
            Structures of dict, list, float, int, str, bool or None.
        path : str, optional
            Location label used in mismatch messages.
        """
        if isinstance(frozen, dict):
            if not isinstance(derived, dict) or set(derived) != set(frozen):
                self.mismatches.append(f"{path}: keys differ")
                return
            for key in frozen:
                self.walk(derived[key], frozen[key], f"{path}/{key}")
        elif isinstance(frozen, list):
            if not isinstance(derived, list) or len(derived) != len(frozen):
                self.mismatches.append(f"{path}: list length differs")
                return
            for i, (d, f) in enumerate(zip(derived, frozen, strict=True)):
                self.walk(d, f, f"{path}[{i}]")
        elif isinstance(frozen, float) and not isinstance(frozen, bool):
            self.compared += 1
            if not isinstance(derived, (int, float)):
                self.mismatches.append(f"{path}: {derived!r} != {frozen!r}")
            elif math.isnan(frozen) or math.isnan(derived):
                if not (math.isnan(frozen) and math.isnan(derived)):
                    self.mismatches.append(f"{path}: {derived!r} != {frozen!r}")
            else:
                dev = abs(derived - frozen) / max(abs(frozen), 1e-300)
                self.worst = max(self.worst, dev if frozen != 0 else abs(derived))
                if dev > RTOL and abs(derived - frozen) > 1e-300:
                    self.mismatches.append(f"{path}: {derived!r} != {frozen!r}")
        else:
            self.compared += 1
            if derived != frozen:
                self.mismatches.append(f"{path}: {derived!r} != {frozen!r}")


def derive_results(cfg: dict, frozen: dict, npz) -> dict:
    """Recompute the full ``results.json`` structure from the frozen predictions.

    Parameters
    ----------
    cfg : dict
        Parsed ``configs/run.json``.
    frozen : dict
        Parsed frozen ``output/results.json`` (source of the carried fields).
    npz
        Loaded predictions (``output/predictions.npz`` or ``output/predictions_btc.npz``); may
        hold no array at all in a clean copy.

    Returns
    -------
    dict
        Structure with the same keys as the frozen ``results.json``.
    """
    rng = np.random.default_rng(frozen["seed"])
    out: dict = {
        "experiment": cfg["experiment"],
        "seed": frozen["seed"],
        "data_sha256": frozen["data_sha256"],
        "fidelity_max_rel_dev": frozen["fidelity_max_rel_dev"],
        "assets": {},
    }
    btc_recomputed = False
    for name in ("BTC", "MSFT"):
        carried = frozen["assets"][name]
        # the bootstrap generator is shared and BTC runs first: MSFT is recomputed only after BTC
        have_data = name == "MSFT" or (ROOT / cfg["data"]["btc_features"]).is_file()
        if (
            f"{name}_true_price" not in npz.files
            or not have_data
            or (name == "MSFT" and not btc_recomputed)
        ):
            # the predictions (and the BTC price files) are not distributed: frozen evidence
            out["assets"][name] = carried
            print(f"[carried] {name} block: predictions or price files absent, frozen values kept")
            continue
        btc_recomputed = btc_recomputed or name == "BTC"
        if name == "BTC":
            prep = prepare_asset(ROOT / cfg["data"]["btc_features"], cfg)
        else:
            prep = {
                "y_test": npz["MSFT_y_test_scaled"],
                "train_prices": np.array([0.0, 1.0]),  # placeholder, canonical MASE is carried
                "n_obs": carried["n_obs_after_dropna"],
                "train_size": carried["train_size"],
                "date_first": carried["date_range"][0],
                "date_last": carried["date_range"][1],
                "test_dates": npz["MSFT_test_dates"].astype(str).tolist(),
            }
        block = evaluate_asset(
            name,
            prep,
            npz[f"{name}_y_pred_scaled"],
            cfg,
            rng,
            prices=(npz[f"{name}_true_price"], npz[f"{name}_pred_price"]),
        )
        if name == "MSFT":
            block["mase"]["mase"] = carried["mase"]["mase"]
        out["assets"][name] = block
    return out


def check_data_contract(cfg: dict, frozen: dict) -> list[str]:
    """Check the BTC snapshots against the contract and the step-2 feature derivation.

    Parameters
    ----------
    cfg : dict
        Parsed ``configs/run.json``.
    frozen : dict
        Parsed frozen ``output/results.json``.

    Returns
    -------
    list of str
        Problems found (empty when the BTC data are exactly the frozen ones, or absent: they are
        not distributed, see ``data/README.md``).
    """
    problems = []
    rels = [
        r for r in (cfg["data"]["btc_raw"], cfg["data"]["btc_features"]) if (ROOT / r).is_file()
    ]
    if len(rels) < 2:
        print("[carried] BTC data contract: price files absent (not distributed), not checked")
    for rel in rels:
        digest = sha256_file(ROOT / rel)
        if digest != cfg["data"]["expected_sha256"][rel] or digest != frozen["data_sha256"][rel]:
            problems.append(f"{rel}: sha256 differs from the frozen contract")
    if len(rels) < 2:
        return problems
    devs = fidelity_check_features(
        ROOT / cfg["data"]["btc_raw"], ROOT / cfg["data"]["btc_features"]
    )
    if max(devs.values()) >= 1e-9:
        problems.append("BTC step-2 features differ from the archived file")
    return problems


def main(keep: Path | None) -> int:
    """Run Track 1 and report whether every derived number matches the frozen one.

    Parameters
    ----------
    keep : Path or None
        Directory where the derived files are kept; a temporary directory is used when None.

    Returns
    -------
    int
        0 when everything matches, 1 otherwise.
    """
    cfg = json.loads((ROOT / "configs" / "run.json").read_text(encoding="utf-8"))
    frozen = json.loads((ROOT / "output" / "results.json").read_text(encoding="utf-8"))
    frozen_ms = json.loads((ROOT / "output" / "multiseed.json").read_text(encoding="utf-8"))
    npz = load_predictions(ROOT)

    with tempfile.TemporaryDirectory() as tmp:
        work = keep if keep is not None else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        problems = check_data_contract(cfg, frozen)

        derived = derive_results(cfg, frozen, npz)
        n_carried = sum(derived["assets"][a] is frozen["assets"][a] for a in derived["assets"])
        results_cmp = Comparison()
        results_cmp.walk(derived, frozen)
        (work / "results.json").write_text(
            json.dumps(derived, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        table = summary_table(derived)
        table_frozen = pd.read_csv(ROOT / "output" / "tables" / "summary_metrics.csv")
        table_cmp = Comparison()
        table_cmp.walk(
            json.loads(table.to_json(orient="records")),
            json.loads(table_frozen.to_json(orient="records")),
            "summary_metrics",
        )

        per_seed = pd.read_csv(ROOT / "output" / "tables" / "multiseed_metrics.csv")
        summarize(per_seed, sorted(per_seed["seed"].unique().tolist()), work / "multiseed.json")
        ms_cmp = Comparison()
        ms_cmp.walk(json.loads((work / "multiseed.json").read_text(encoding="utf-8")), frozen_ms)

        make_figures.main(work / "figures")
        expected = (
            FIGURES
            + (FIGURES_BTC if "BTC_true_price" in npz.files else [])
            + (FIGURES_MSFT if "MSFT_true_price" in npz.files else [])
        )
        missing = [f for f in expected if not (work / "figures" / f).stat().st_size]

    for label, cmp_ in (
        ("results.json", results_cmp),
        ("tables/summary_metrics.csv", table_cmp),
        ("multiseed.json", ms_cmp),
    ):
        status = "match" if not cmp_.mismatches else "MISMATCH"
        print(
            f"[{status}] {label}: {cmp_.compared} values, worst relative deviation {cmp_.worst:.2e}"
        )
        problems.extend(f"{label}{m}" for m in cmp_.mismatches[:10])
    if missing:
        problems.append(f"empty figures: {missing}")
    print(f"[figures] {len(expected)} files rendered")
    for p in problems:
        print(f"[FAIL] {p}")
    if n_carried:
        print(
            f"[carried] {n_carried} of {len(frozen['assets'])} asset blocks were copied from the "
            "frozen results.json, so the [match] line for results.json compares them with "
            "themselves; only the summary table and the 20-seed summary are recomputed here"
        )
    note = f" ({n_carried} asset block(s) carried, not recomputed)" if n_carried else ""
    print("derivation " + ("verified" if not problems else "FAILED") + note)
    return 1 if problems else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Track 1: re-derive results from predictions.")
    parser.add_argument("--keep", type=Path, default=None, help="keep derived files in DIR")
    sys.exit(main(parser.parse_args().keep))
