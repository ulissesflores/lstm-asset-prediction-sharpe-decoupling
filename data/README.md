# Data

Two price series, daily, 2014-01-02 to 2021-07-06, 1890 paired observations each (the BTC series is
restricted to the trading days of MSFT, a calendar intersection). Open, high, low, close, volume.

**None of the four price files is in this repository.** Both series are provider data whose terms do
not allow redistribution to third parties (BTC: CoinMarketCap; MSFT: Yahoo Finance), and the same
criterion was applied to both. The files stay in `.gitignore` and outside the provenance seal; the
author keeps them locally. This directory holds only this file and `historical_bound.json` (the historical bound of Part I).

| File | In this repository | SHA-256 |
|---|---|---|
| `data/btc_usd.csv` | **no** | `ffbf60e756b36594427b5b4ebd8e3005b3e40ce433ca4ad43a58564a9dd5e65a` |
| `data/btc_with_features.csv` | **no** | `a79fd7f718c0cde6afb3f01db19eff6fc444d0fb1138d3a206321e0fcac95e59` |
| `data/msft.csv` | **no** | `dd6a4ee67c64911e558b5a559acb939057a9c895013769f88381d07f3b17528b` |
| `data/msft_with_features.csv` | **no** | `c18b5f56e96bc777bdc1a9bc7bb4f15c0cf124ec0e7044e7c899e5e9600183ad` |

The same four hashes are pinned in `configs/run.json` and recorded in the frozen
`output/results.json`.

**What this costs.** Without the data (and without the predictions archives listed below), a third
party cannot recompute the numbers of either asset. What a clean copy of the repository allows is
to check the integrity of the distributed files and the internal consistency of the frozen results:
the 20-seed summary against its per-seed table, the numbers the README and the paper print against
the frozen files, and the tests that need no price series. The run prints `[carried] BTC block` and
`[carried] MSFT block` and the tests that need the missing files are reported as skipped, each
naming the file. Whoever obtains the files below, with the expected hashes, gets the full
recomputation back.

This file is about the two series of Part I. The price data of Part II (56 exchange-rate and
crypto-asset series) are not distributed either; how to obtain them and their expected hashes are
in [`part2/README.md`](../part2/README.md) and `part2/dados-parte-ii/`.

**What a third party can obtain.**

| Input | Can a third party obtain it? | From where, or how |
|---|---|---|
| `coin_Bitcoin.csv`, version 3 | yes | Kaggle (see below); the original source is CoinMarketCap, under its terms |
| Calendar of the 1890 trading days | only through `data/msft.csv` | not distributed; no separate list is published |
| MSFT price files | not identical | the provider revises adjusted prices, so a new download differs from the frozen files |
| `output/predictions.npz`, `output/predictions_btc.npz` | no | held by the author; the SHA-256 of the first is below in this file |
| Part II price data | yes | `part2/dados-parte-ii/baixar_cambio.py` and the Kaggle file, version 3; the ECB series keeps growing, so its hash will differ (`part2/README.md`) |

**What each command needs.**

| Command | Needs | Can a third party obtain it? |
|---|---|---|
| `scripts/crop_btc.py` | `coin_Bitcoin.csv`, version 3, and a file with the 1890 trading dates (`data/msft.csv`) | the first, yes; the calendar, not distributed |
| `scripts/derive_results.py`, recomputation of the Part I results (hashes, fidelity deviation, MSFT sample metadata and canonical MASE are copied) | the BTC feature file and `output/predictions.npz` (the MSFT block is recomputed only after the BTC block) | the predictions archive is held by the author; its SHA-256 is below |
| `scripts/run_experiment.py` | the price files, with the recorded hashes | BTC yes; MSFT not identical |

## BTC: how to obtain it

Source: the Kaggle dataset "Cryptocurrency Historical Prices" (Rajkumar, 2021), slug
`sudalairajkumar/cryptocurrencypricehistory`, **version 3**, file `coin_Bitcoin.csv`
(<https://www.kaggle.com/datasets/sudalairajkumar/cryptocurrencypricehistory>). Its source is
CoinMarketCap. Kaggle labels the dataset CC0 (the paper, section 3, cites that label; it was not
re-checked online for this package), but a CC0 label on a re-publication does not cure the terms of
the original provider, which forbid redistribution; that is why the file is not here. Download it
yourself, under the terms that apply to you.

What this repository documents about `data/btc_usd.csv`, and nothing beyond it:

- daily rows from 2014-01-02 to 2021-07-06, 1890 of them, restricted to the trading days of MSFT
  (a calendar intersection: no weekend day);
- columns `Date, Open, High, Low, Close, Volume`.

The original cut came from the author's notebooks (`step1_data_preparation.ipynb`), which are not
distributed. `scripts/crop_btc.py` rebuilds it: it keeps the rows of `coin_Bitcoin.csv` (dataset
version 3) whose day is a trading day of `data/msft.csv` and writes the six columns above. Run with
pandas 1.5.3, it reproduces the frozen file byte for byte (SHA-256 above, also pinned in
`configs/run.json`); the script refuses to write a file with any other hash. The pandas version
matters: the default CSV reader of pandas 1.x is not round-trip exact, and with pandas 2.2.3 or
3.1.1 the result differs from the frozen file in 166 and 260 of the 1890 lines, always in the last
digit (measured 2026-11-16). The script needs `data/msft.csv` for the calendar, which is not
distributed either.

`btc_with_features.csv` adds seven indicators (SMA and EMA over 7 and 21 days, RSI over 14 days,
MACD and its signal line) to `btc_usd.csv`. `scripts/pipeline.py` (`add_features`) computes them
from `btc_usd.csv`, and `tests/test_data.py` recomputes them and checks that the maximum relative
deviation from the archived file is below 1e-9. That is a numerical match, not a promise that a
re-serialised file has the same bytes; the SHA-256 above is the check of the archived file.

If you obtain a file whose hash equals the one in the table and place it at the path in the table,
the tests that read it stop being skipped; `scripts/derive_results.py` recomputes the BTC block when the BTC feature file and the predictions archive are present as well.

## MSFT: frozen evidence, not redistributed

The MSFT series was downloaded through the `yfinance` library (Yahoo Finance). The Apache-2.0
licence of `yfinance` covers the software, not the data, which stay under the provider's terms, so
the two MSFT files are not in this repository. What is recorded instead:

- the SHA-256 of both files (table above), so a file you hold can be checked against the frozen one;
- the call that obtained them, literally as it appears in the study's data-preparation notebook:

  ```python
  msft_data = yf.download("MSFT", start="2014-01-01", end="2024-12-31", group_by="ticker")
  ```

  The call passes no `auto_adjust` argument. The executed notebook printed the library's warning
  that the default of `auto_adjust` had changed to `True`, and `configs/run.json` records the
  snapshot as `yfinance auto_adjust=True`: the prices are adjusted for dividends and splits;
- the column order of the snapshot: `Date, Open, High, Low, Close, Volume`.

Not recorded and not recoverable from the package: the yfinance version, the flattening of the returned
columns, the rounding and serialization, and the trim to 2014-01-02..2021-07-06 (the notebook
`step1_data_preparation.ipynb` is not distributed). Two procedures are open to a reader: (a) an exact check,
holding a file whose SHA-256 equals the table above; (b) a new replication, downloading again, accepting
different prices, replacing the expected hashes in `configs/run.json` (`data.expected_sha256`; without this step
`scripts/run_experiment.py` stops before training with `data snapshot mismatch`) and rerunning it; the frozen numbers
are then not expected to match.

Adjusted prices are recomputed by the provider whenever a dividend or split occurs, and the provider
may revise history, so a fresh download will not reproduce these files bit for bit. The MSFT result
is therefore frozen evidence (see `REPRODUCIBILITY.md`, "What cannot be re-run"). If you obtain a
file whose hash equals the one above and place it at the path in the table, the tests that read it
stop being skipped and `scripts/run_experiment.py` can retrain MSFT.

## What the distributed outputs still hold about the prices

Decision of 2026-11-15: the MSFT series is withdrawn from the distribution,
and the same day the BTC series, by the same criterion.

The two predictions archives are **not distributed**:

- `output/predictions.npz` stores, for the 551 test days (2019-04-30 to 2021-07-06), the test-period
  close of both assets (`BTC_true_price`, `MSFT_true_price`), the model prediction in price and in
  scaled units, and the dates (the scaled close `*_y_test_scaled` is an affine function of the
  price), so it carries provider data. Its SHA-256 is

  ```text
  912681bc934b6ef3f335bbfa2a57341e8ee0f73284fc6ef460fa04e191125748  output/predictions.npz
  ```

  (the same hash is recorded in `output/determinism.json`);
- `output/predictions_btc.npz` is its BTC part, the five `BTC_*` vectors, and carries the BTC
  test-period close for the same reason. Its SHA-256 is not pinned anywhere in this repository.

Both are in `.gitignore` and outside the seal. Likewise `fig2_btc_forecast_price`,
`fig3_msft_forecast_price`, `fig5_cumulative_strategies` and `fig6_persistence_zoom` exist only as
PNG in `output/figures/`: their SVG and PDF versions were removed because vector files carry the
plotted values (the Buy-and-Hold curve of figure 5 is the test-period price divided by its first
value). Figures 1 and 4 plot per-seed metrics, not a price series, and keep their vector versions.

Still in the repository, declared and not removed:

- single prices in `output/results.json`: under `assets.BTC.peak_analysis` the two BTC closes
  (`real_peak_price`, `true_on_pred_max_day`), and under `assets.MSFT.peak_analysis` the test-period
  maximum close and the prediction on that day;
- the maximum close of the training slice of each asset (BTC 19114.2, MSFT 114.05), hard-coded in
  `scripts/make_figures.py` to draw the training ceiling;
- the minimum close of the training slice of each asset, which appears as a constant in
  `tests/test_paper_numbers.py` (the plain mean of the unit factor);
- the PNG images of the four figures above, which show the test-period curves as raster images.

Open, high, low, volume and the first 70% of each sample (the training period) are not in the
repository. The `NOTICE` file carves the remaining values out of the CC-BY-4.0 licence.

**Consequence.** The BTC and the MSFT blocks of `output/results.json` are frozen evidence: without
the predictions and the price files, `scripts/derive_results.py` carries both from the frozen file
(it prints `[carried] BTC block` and `[carried] MSFT block`). They can be checked only by someone who
obtains the data (hashes in the table above) and the predictions archive; the full archive's SHA-256
is above. Placed at `output/predictions.npz` (with the BTC files in `data/`), it makes the tests that
need the vectors stop being skipped, makes `derive_results.py` re-derive both blocks, and lets the
four price figures be redrawn.
