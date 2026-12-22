# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Bound the price-unit MAPE of the original study from its archived normalized MAPE.

Purpose
-------
The original study's daily predictions were not preserved, so its price-unit MAPE cannot be
recomputed. It can still be bounded. On every test day the normalized absolute percentage error
equals the price-unit one times ``w = y / (y - m)``, with ``y`` the price and ``m`` the training
minimum that the min-max scaler subtracts. The archived normalized MAPE is the mean of the daily
normalized errors, so it lies between ``MAPE_price * min(w)`` and ``MAPE_price * max(w)``, and the
price-unit MAPE lies between ``archived / max(w)`` and ``archived / min(w)``.

The bound holds only if the original run used the same test days and the same scaler minimum as
the re-execution. The repository documents that identity (``data/README.md``) but cannot prove it.
It is an additional analysis, declared as such; the study's data, protocol and seal are untouched.

Inputs
------
The frozen predictions archive (``output/predictions.npz``, not distributed) to recompute the
factor range; ``data/historical_bound.json`` to read it back.

Outputs
-------
``data/historical_bound.json`` when run with ``--write``.

Usage
-----
``python scripts/historical_bound.py --write`` (needs the archive); the test suite reads the file.

Status
------
Additional analysis (post hoc), Section 5.1 of the paper.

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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

ARCHIVED_NORMALIZED_MAPE = {"BTC": 10.25914901137312, "MSFT": 16.251900921605056}


def factor_range(archive, asset: str) -> dict[str, float]:
    """Return the training minimum and the range of ``w`` over the test days of one asset.

    Parameters
    ----------
    archive : numpy.lib.npyio.NpzFile
        Frozen predictions archive with ``<asset>_true_price`` and ``<asset>_y_test_scaled``.
    asset : str
        ``"BTC"`` or ``"MSFT"``.

    Returns
    -------
    dict of str to float
        Training minimum ``m`` (recovered from the scaled series), the number of test days above
        the training maximum, ``w_min``, ``w_max`` and the bounds on the price-unit MAPE that
        the archived normalized MAPE implies.
    """
    price = np.asarray(archive[f"{asset}_true_price"], dtype=float)
    scaled = np.asarray(archive[f"{asset}_y_test_scaled"], dtype=float)
    _, minimum = np.polyfit(scaled, price, 1)
    w = price / (price - minimum)
    archived = ARCHIVED_NORMALIZED_MAPE[asset]
    above = scaled > 1.0  # the min-max scaler maps the training maximum to exactly 1
    return {
        "n_test_days": int(price.size),
        "n_days_above_training_maximum": int(above.sum()),
        "train_minimum_price": round(float(minimum), 2),
        "w_min": round(float(w.min()), 4),
        "w_max": round(float(w.max()), 4),
        "price_mape_lower_pct": round(archived / float(w.max()), 2),
        "price_mape_upper_pct": round(archived / float(w.min()), 2),
    }


def main() -> None:
    """Recompute the factor ranges and, with ``--write``, record them."""
    from hash_utils import load_predictions

    archive = load_predictions(ROOT)
    if "MSFT_true_price" not in archive.files:
        raise SystemExit("needs the full predictions archive, which is not distributed")
    out = {
        "method": (
            "price-unit MAPE of the original study bounded by archived normalized MAPE divided "
            "by the extremes of w = y/(y-m) over the test days; valid only if the original run "
            "used the same test days and scaler minimum as the re-execution"
        ),
        "archived_normalized_mape_pct": ARCHIVED_NORMALIZED_MAPE,
        "assets": {a: factor_range(archive, a) for a in ("BTC", "MSFT")},
    }
    print(json.dumps(out, indent=2))
    if "--write" in sys.argv:
        (ROOT / "data" / "historical_bound.json").write_text(
            json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
