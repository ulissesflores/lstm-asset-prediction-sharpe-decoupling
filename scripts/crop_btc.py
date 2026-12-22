# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Rebuild data/btc_usd.csv from the Kaggle file coin_Bitcoin.csv and the MSFT trading days.

Rule: keep the rows of coin_Bitcoin.csv (dataset version 3) whose calendar day is a date of
data/msft.csv (the MSFT trading days, 2014-01-02 to 2021-07-06), columns Date, Open, High, Low,
Close, Volume, date written as YYYY-MM-DD.

The byte-for-byte file depends on the float parser: the original crop was made in a notebook
with the default CSV reader of pandas 1.x, which is not round-trip exact and moves some values
by one unit in the last place. With pandas 1.5.3 this script reproduces SHA-256
ffbf60e7...e65a exactly; pandas 2.2.3 and 3.1.1 differ in 166 and 260 of 1890 lines, always in
the last digit (measured 2026-11-16). Run it as:

    uv run --no-project --python 3.11 --with "pandas==1.5.3" --with "numpy<2" \
        python scripts/crop_btc.py PATH/coin_Bitcoin.csv data/msft.csv data/btc_usd.csv

Exit code 0 only if the file written has the expected hash. Neither input is distributed with
this repository.

Status
------
Data preparation of Part I (article, Section 3); post hoc, not pre-registered.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

import hashlib
import sys

import pandas as pd

EXPECTED = "ffbf60e756b36594427b5b4ebd8e3005b3e40ce433ca4ad43a58564a9dd5e65a"
COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def crop(kaggle_csv, msft_csv):
    """Return the CSV text of the Bitcoin rows that fall on MSFT trading days.

    Parameters
    ----------
    kaggle_csv : str
        Path of coin_Bitcoin.csv.
    msft_csv : str
        Path of the MSFT file whose ``Date`` column gives the trading days.

    Returns
    -------
    str
        The cropped table as CSV text, header included.
    """
    days = set(pd.read_csv(msft_csv, usecols=["Date"])["Date"].str[:10])
    btc = pd.read_csv(kaggle_csv)
    btc["Date"] = btc["Date"].str[:10]
    return btc[btc["Date"].isin(days)][COLUMNS].to_csv(index=False)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    text = crop(sys.argv[1], sys.argv[2])
    got = hashlib.sha256(text.encode()).hexdigest()
    if got != EXPECTED:
        sys.exit(f"hash differs (pandas {pd.__version__}): got {got}; nothing written")
    with open(sys.argv[3], "w", newline="") as f:
        f.write(text)
    rows = text.count(chr(10)) - 1
    print(f"written {sys.argv[3]}: {rows} rows, SHA-256 {got} (pandas {pd.__version__})")
