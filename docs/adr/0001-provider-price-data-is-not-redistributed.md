# ADR 0001: Provider price data is not redistributed; the results are frozen evidence

- Status: accepted
- Date: 2026-11-15

## Context

The study re-executes a forecaster on the daily prices of Bitcoin (BTC-USD) and Microsoft (MSFT).
The BTC series comes from a Kaggle listing labelled CC0 whose source is CoinMarketCap, and its
terms forbid redistribution; the MSFT series comes from Yahoo Finance through `yfinance`, whose
Apache-2.0 licence covers the software and not the data. Part II uses exchange-rate series of
central banks and the same crypto-asset listing. The predictions archives hold the test-period
close of both assets, so they carry the price as well.

## Decision

None of the four price files and none of the predictions archives is in the repository, and
neither are the price files and the per-day forecasts of Part II. `data/README.md` gives each
file's SHA-256 and how to obtain the BTC source; the same hashes are pinned in `configs/run.json`
and in the frozen `output/results.json`. The figures that plot a price series are distributed as
PNG only, because a vector file carries the plotted values. Isolated prices that remain in
`output/results.json`, in the code and in those PNG files are declared in `NOTICE`.

## Alternatives considered

- Redistribute the BTC file under the CC0 label: rejected, because a label on a re-publication
  does not cure the terms of the original provider.
- Redistribute adjusted MSFT prices: rejected for the same reason, and because adjusted prices
  change over time, so the file would not be the one the study used.
- Ship vector figures: rejected, because SVG and PDF carry the plotted series.

## Consequences

A third party who does not download the data checks the integrity of the distributed files and the
internal consistency of the frozen results, but recomputes the numbers of neither asset:
`scripts/derive_results.py` prints `[carried] BTC block` and `[carried] MSFT block`, and the tests
that need the missing files are skipped, each naming the file. Whoever obtains the data and the
full predictions archive (hashes in `data/README.md`) gets the full recomputation back.
