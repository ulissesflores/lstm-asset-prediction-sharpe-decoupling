# Reproducibility

This repository re-executes, and then audits, an LSTM price forecaster. Reproducing Part I (two
assets, one split) has two tracks and one set of steps that cannot be re-run. Part II (56 series
under a protocol fixed before running) is a frozen record with its own hash chain; what a third
party can redo of it without data is in "Part II: a frozen record" below.

## Two seals

1. **Reproducible derivation (Track 1).** Every number the repository publishes is a function of
   the frozen model predictions (`output/predictions.npz`, and its BTC part
   `output/predictions_btc.npz`; both carry the test-period close of the assets, so neither is
   distributed, see below), the price files (not distributed either) and the frozen per-seed table
   (`output/tables/multiseed_metrics.csv`). `scripts/derive_results.py` recomputes
   `results.json`, `tables/summary_metrics.csv` and `multiseed.json` from them, with the same
   functions and the same seeded bootstrap generator, in a temporary directory, and compares
   value by value with the frozen files (relative tolerance 1e-9). With the private files present
   (the author has them), the BTC and MSFT blocks are re-derived value by value. They are
   provider data and are not distributed, so in a clean copy both blocks of `results.json` are
   carried from the frozen file (the run prints `[carried] BTC block` and `[carried] MSFT block`) and
   Track 1 checks only the frozen files against each other (the 20-seed summary and the tables). The
   figures that plot no price series (1 and 4) are re-rendered to the same temporary directory and
   checked to exist; figures 2 and 6 (BTC, PNG only) need the BTC predictions and figures 3 and 5
   (MSFT, PNG only) need the full archive. Figure bytes depend on
   the matplotlib build and are not compared. On the machine that built the seal (macOS arm64, Python 3.11,
   numpy 2.1.3) the worst deviation is 0: the derived values are identical to the frozen ones. On Python
   3.12 with newer libraries (numpy 2.5.4, scipy 1.18.1, pandas 3.1.1) it was 1.9e-14, from the
   summary statistics of the 20-seed table.
2. **Frozen evidence, not re-runnable (Track 2 and the MSFT data).** The MSFT numbers are frozen
   evidence that third parties cannot re-derive, and since 2026-11-15 the BTC numbers are the same:
   they can be checked only by someone who obtains the price data (hashes and how to obtain the BTC
   file in `data/README.md`) and the full predictions archive (SHA-256 in `data/README.md`). The predictions themselves come
   from training a TensorFlow model. They are frozen, and retraining is a separate, heavy track
   whose result can differ in the last digits on other hardware (see below).

The **integrity seal** is a third, separate thing: `python make_provenance.py --verify` checks that
every distributed file has the SHA-256 recorded in `manifest/SHA256SUMS.txt` and that the chain
hash in `output/provenance.json` closes. In a clean copy this seal and the tests establish integrity and the internal consistency of the
frozen results: a third party who does not download the data recomputes the numbers of neither
asset. With the private files, Track 1 proves that the published numbers follow from the
frozen predictions; it does not prove that the frozen predictions come from the training described
in the paper. Only Track 2 can do that.

## Track 1: light (no TensorFlow, about a minute)

```bash
python -m pip install -r requirements.txt pytest   # Python >= 3.11
python run_all.py
```

No local setup: `colab/replication.ipynb` does the same in Google Colab (clone, hash-pinned install,
seal check, `run_all.py`, the number tests), with the same limits.

`run_all.py` runs, in order: the integrity check, `scripts/derive_results.py`, `pytest`, and the
integrity check again. A successful run ends with:

```text
provenance verified: <chain hash> (<n> files)
```

`pytest` (`tests/test_paper_numbers.py`, `tests/test_paper_numbers_part2.py`) locks the enumerated list of
numbers the paper prints (297 rows; `verify_paper_numbers.py --paper` checks that each is printed in the paper), and every number
the README quotes in its five languages, to the frozen files. The tests that need the price files
or the prediction vectors (none distributed) are skipped, each with the name of the missing file,
when they are absent. With them, it also checks the protocol (split, scaler fitted on the training
slice only, windowing, no leakage) on the BTC data, and the evaluation functions against
hand-computed cases.

## Track 2: full retraining (heavy, needs TensorFlow, not run in CI)

```bash
# WARNING: this environment pins packages with known vulnerabilities (docs/adr/0007); use a
# disposable virtual environment and never a shared or networked one.
python -m pip install -r requirements.lock          # the environment of the frozen run
python run_all.py --full                            # Track 1, then retrain into .track2/
# or, directly:
python scripts/run_experiment.py --out-dir .track2 [--assets BTC]
python scripts/multiseed_lstm.py --out-dir .track2  # 20 seeds, both assets
```

`.track2/` is outside the seal and ignored by git. The frozen run fixed seed 42 and enabled
TensorFlow's deterministic operations; two consecutive executions of `run_experiment.py --seed 42`
on the machine of that run produced identical `results.json` and `predictions.npz` (the full archive, not distributed; its SHA-256 is in `data/README.md`)
(`output/determinism.json`). The same seed on other hardware or another TensorFlow build is not
guaranteed to give the same bytes; compare `.track2/results.json` with `output/results.json` and
read the differences as training variance, which the 20-seed study quantifies (`multiseed.json`).

Retraining needs the price files, which are not distributed (see `data/README.md`). With the BTC
files only, `--assets BTC` retrains BTC only (the bootstrap generator is shared, BTC is processed
first, so the BTC block of the full run is reproduced) and the multi-seed sweep, which needs both
assets, cannot run. With neither, `run_all.py --full` stops with exit code 1 and says why.
The frozen environment is in `requirements.lock`; its header says how it was reconstructed.

## Part II: a frozen record

Part II ran once, under a protocol that was hashed and externally timestamped before any forecast
existed. `part2/` holds the files of that experiment byte for byte (which is why their names are
in Portuguese and nothing there is translated or reformatted): the protocol and its five dated
amendments, the code, the hash chain with its OpenTimestamps receipts, and the result tables. The
price files and the per-day forecast files are not distributed; their hashes are in the chain.

The 2025 study audited here (its 10-page report, the three notebooks, the executed copy of the third, and five output artifacts) is the
author's archival material and is not distributed; `manifest/SOURCE-2025.sha256` records the SHA-256 of each of
those ten files, so that a copy obtained from the author can be checked against what was audited.

What a third party can redo without any data:

```bash
python -m pytest tests/test_part2.py          # chain links against the files, verdicts, aggregates against the tables
cd part2/parte-ii
shasum -a 256 -c CADEIA-3-resultados.sha256 2>&1 | grep -v ': OK$'   # prints only the exception: avaliar.log is not distributed (FAILED open or read)
shasum -a 256 -c CADEIA-4-emenda5.sha256      # protocol in force, the P5 check and the independent check
shasum -a 256 -c CADEIA-5-numeros-texto.sha256 # the aggregates the paper quotes and the script that derives them
ots verify CADEIA-3-resultados.sha256.ots     # needs the OpenTimestamps client and access to a Bitcoin node or explorer
python numeros_texto.py                       # rewrites saida/texto/numeros-parte-ii.json from the tables (needs pandas)
```

`tests/test_part2.py` checks that every distributed file listed in the links of results and of
amendment 5 has the recorded hash, that each link carries the hash of the previous one, that the
verdicts of the six protocol claims are the ones the README states, and that the aggregates quoted
in the README follow from the result tables. `tests/test_paper_numbers.py` locks each Part II
number of the README, in its five languages, to `part2/parte-ii/saida/texto/numeros-parte-ii.json`;
`tests/test_paper_numbers_part2.py` locks the numbers of Part II as the article prints them (series
counts, class medians, protocol verdicts, rejection counts, pair counts) to the result tables.
`numeros_texto.py` writes that file in place: run it in a copy, or compare afterwards with
`python make_provenance.py --verify`.

What the timestamps establish, and what they do not. A receipt proves that a file existed by the
time of the Bitcoin block that anchors it, which can take hours. By block time, the external proof
covers one ordering: the frozen protocol was anchored before the execution was launched. The code
link was anchored after that launch, and the links of forecasts and of results fall in the same
block, after the evaluation ran; for those orderings only the author's record stands. Part II is
not a pre-registration in a public registry: it is a protocol dated by hash, written after the
author had seen the prices and before any forecast.

What a third party cannot redo without obtaining the data is in the table below. With the data
placed as `part2/dados-parte-ii/` expects (see [`part2/README.md`](part2/README.md)),
`part2/parte-ii/lancar2.sh` runs the forecasts (about 128,000 network fits; hours of processor
time) and `part2/parte-ii/avaliar.py` rebuilds the tables, in the environment of
`part2/parte-ii/requirements-parte-ii.txt` (Python 3.11). Network training is not bit-exact across
hardware, so a re-run is compared with the frozen tables as a replication, not byte for byte.

## What cannot be re-run

| Step | Why | What the repository holds |
|---|---|---|
| Retraining either asset and the 20-seed sweep | the BTC (CoinMarketCap) and MSFT (Yahoo Finance) price files are provider data and are not redistributed | their SHA-256 (`configs/run.json`, `data/README.md`), how to obtain the BTC file, the frozen results and the per-seed table |
| Re-deriving the BTC and MSFT blocks of `results.json` from the predictions | the predictions contain the providers' test-day closes (`output/predictions.npz`, `output/predictions_btc.npz`) and are not distributed | the frozen blocks, carried by `scripts/derive_results.py` (`[carried] BTC block`, `[carried] MSFT block`); the SHA-256 of the full archive (`data/README.md`) to check it if obtained |
| Redrawing figures 2, 3, 5 and 6 (price series) | they plot the test-period series; only PNG is distributed, as vector files would carry the values | the PNG images; they are redrawn when the predictions are present |
| A fresh download of MSFT | adjusted prices are recomputed by the provider after each dividend or split, and history may be revised | the literal download call and the hashes of the frozen files (`data/README.md`) |
| Canonical MASE, row counts, split size and date range | their inputs are the price files | the values in the frozen `results.json`; Track 1 carries them and says so in `scripts/derive_results.py` |
| The study this audits (Flores, 2025) | it was run without a fixed seed, in notebooks that are not distributed | its reported numbers, pinned as constants (`ARCHIVAL` in `scripts/run_experiment.py`) and tested |
| The Part II forecasts and their evaluation, without obtaining the data | the price files of the 56 series (Banco Central do Brasil, European Central Bank, and the Kaggle set whose source is CoinMarketCap) are obtained by the reader and not redistributed; the 1,120 per-day forecast files and the execution log hold or allow reconstructing the observed price | the scripts that obtain the exchange-rate data and the expected hashes (`part2/dados-parte-ii/`), the hash of every forecast file (`part2/parte-ii/CADEIA-2-previsoes.sha256`), the result tables and the aggregates |
| The moment the Part II protocol was frozen | it happened once | the protocol as first frozen, each later version, their hashes and their OpenTimestamps receipts (`part2/protocolo-parte-ii/`) |
| Bit-exact retraining on other hardware | floating-point and kernel differences across machines and builds | the determinism record of the frozen run and the 20-seed spread |

## Not done

- No pre-registration exists for Part I: the audit was designed after the original results were
  known. Part II has a protocol frozen by hash and externally timestamped before any forecast
  (`part2/protocolo-parte-ii/`); it was not deposited in a public registry, and it was written after
  the author had seen the prices.
- Part II is not re-run by `run_all.py` or by CI: only its record is checked.
- The figures keep the Portuguese labels of the paper; they were not regenerated for this
  repository, and Track 1 re-renders them only to a temporary directory (figures 2, 3, 5 and 6 only with the private predictions).

## Conventions and limits of the numbers

These notes state conventions that the frozen code applies and that a reader needs to interpret the
tables. None of them changes a published number or a verdict.

- **Three signals, three equations.** The symmetric directional accuracy compares the sign of the change
  in the forecast (`ŷ_t - ŷ_{t-1}`) with the sign of the change in the price. The executed long-short
  strategy holds `+1` when `ŷ_t > y_t` and `-1` otherwise, and earns the return from `t` to `t+1`. The
  described long-cash strategy holds the asset when `ŷ_{t+1} > y_t`. The directional test of the
  long-cash signal is also frozen in `output/results.json` and points the same way.
- **Execution is idealized.** Trades happen at the close that formed the signal, with a linear cost
  per unit of turnover and no delay, financing or liquidation at the end; the position is not closed on
  the last day, which bounds the omitted cost at one unit of turnover.
- **Two Sharpe conventions.** The archival figures follow the notebook (cumulative product, differenced,
  first return dropped); the 20-seed study uses the full daily series. On seed 42 the two differ by
  about 0.0004 (BTC) and 0.0018 (MSFT), an order of magnitude below the distance between the archival
  values and the edges of the 20-seed range.
- **Exploratory intervals.** Four of the six daily-Sharpe intervals (long-cash and buy-and-hold, both
  assets) exclude zero on the positive side. None is adjusted for multiplicity and they reflect the drift
  of the assets; the only comparison that measures the model is the paired difference against
  buy-and-hold, and its interval contains zero in both assets.
- **Counts are descriptions.** "16 of 20" and "9 of 20" describe seeds. The paired tests are on the mean
  difference of the per-seed MAPE; in price units its 95% interval is wide (about plus or minus 1.4
  percentage points), so "no ordering" means "no detectable difference in this sample".
- **The `hit_rate` of the 20-seed study** is the hit rate of the long-cash signal, not the symmetric
  directional accuracy quoted in the paper. MSFT seed 20 never takes a position, so its long-cash
  Sharpe ratio and its Pesaran-Timmermann p-value are undefined: those two means use 19 seeds.
- **Newey-West divisors.** Part I divides the lagged cross-products by `n - lag`; Part II divides by
  `n`. The difference is at most 3.8% per lag term.
- **Exact p-values.** `pipeline.py` computes the normal p-value as `2(1 - Phi(|z|))`, which cancels to
  `0.0` for very large `z` (BTC and MSFT with the plain variance: about 1.3e-20 and 2.0e-75 by
  `erfc`). Part II's JSON tables round some p-values to `0.0`; the CSV tables are the authoritative
  representation. No decision depends on these digits.
- **Part II definitions.** `mape` is the percentage error over all forecast days; `mape_def` uses only
  the days on which the normalized value exceeds 0.01. The class table uses `mape`, the pair counts
  use `mape_def` (with every day the counts are 945, 858 and 7363 instead of 944, 859 and 7357). The
  "undefined" days are those excluded by that threshold, not only the days of a zero denominator.
  The check C2 is an algebraic identity verified in the code; the empirical result is the frequency of
  reversals.
- **Stratum "free".** It means a maximum-to-minimum ratio of at least 1.10 in the segment, not a
  floating exchange-rate regime (it includes USDT/USD).
- **Holm.** The Clark-West count labelled Holm in the text tables applies a single Bonferroni
  threshold; the step-down Holm correction gives the same single survivor (USDT/USD, a stablecoin).
- **Validation data.** The test set is passed to the training call as `validation_data` for monitoring
  only: there is no callback and no early stopping, and the 20 epochs are inherited from the original
  study.
- **Scope of the unit-of-measure finding.** The re-execution shows that the unit of the MAPE reverses
  the ordering between the two assets on seed 42 and on 7 of the 20 further seeds. The original
  study's predictions are not preserved, so its price MAPE cannot be recomputed; it can be bounded.
  `scripts/historical_bound.py` divides the archived normalized MAPE by the extremes of the daily
  factor `w` over the test days (`data/historical_bound.json`): 9.9% to 10.2% for BTC and 12.0% to
  14.4% for MSFT, so BTC stays below MSFT in price. The bound holds only if the original run used the
  same test days and scaler minimum as the re-execution, which `data/README.md` documents and nothing
  here can prove. It is an additional analysis; the original data, protocol and seal do not change.
- **What each Part II receipt stamps.** An OpenTimestamps receipt proves that the stamped bytes existed
  by the anchor block; it does not date the launch of the execution or the absence of earlier
  forecasts, which rest on the author's execution record. `PROTOCOLO-PARTE-II.md.ots` stamps the text
  as amended four times (SHA-256 `c25d3db9…`), not the current file (amendment 5, which the
  `CADEIA-4` link covers); `CADEIA-1-codigo.sha256.ots` stamps the earlier
  `CADEIA-1-codigo.carimbado-0c5580dd.sha256`; the forecast and result links share an anchor block.
  The intermediate protocol versions that the hash records name are rebuilt, and checked against
  those records, by `python scripts/reconstruct_protocol_versions.py` (each is the first 210, 222
  or 250 lines of the current protocol).
- **What `run_all.py` recomputes in a clean copy.** Nothing that needs the predictions or the price
  files, which are not distributed: there `scripts/derive_results.py` carries the frozen
  `results.json` blocks, checks the frozen files against each other (the 20-seed summary and the
  tables) and checks that the figures that need no price series can be drawn. With the author's
  predictions and price files it recomputes every metric, test and strategy simulation, with the same
  functions and the same seeded generator.
