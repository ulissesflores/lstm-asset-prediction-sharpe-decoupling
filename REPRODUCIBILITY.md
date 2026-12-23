# Reproducibility

This repository re-executes, and then audits, an LSTM price forecaster. Reproducing Part I (two
assets, one split) has two tracks and one set of steps that cannot be re-run. Part II (56 series
under a protocol fixed before running) is a frozen record with its own hash chain; what a third
party can redo of it without data is in "Part II: a frozen record" below.

## Two seals

1. **Reproducible derivation (Track 1).** Every number of the Part I results is a function of
   the frozen model predictions (`output/predictions.npz`, and its BTC part
   `output/predictions_btc.npz`; both carry the test-period close of the assets, so neither is
   distributed, see below), the price files (not distributed either) and the frozen per-seed table
   (`output/tables/multiseed_metrics.csv`). `scripts/derive_results.py` recomputes
   `results.json`, `tables/summary_metrics.csv` and `multiseed.json` from them, with the same
   functions and the same seeded bootstrap generator, in a temporary directory, and compares
   value by value with the frozen files (relative tolerance 1e-9). With the private files present
   (the author has them), the BTC and MSFT blocks are re-derived value by value, except the data hashes, the fidelity deviation, the MSFT sample metadata and the canonical MASE of MSFT, which are copied from the frozen results (see `scripts/derive_results.py`). They are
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
every sealed file (all distributed files except the article, the demonstration recordings, caches, the files that record the seal and the `part2/repo` link: see the README, section Integrity) has the SHA-256 recorded in `manifest/SHA256SUMS.txt` and that the chain
hash in `output/provenance.json` closes. In a clean copy this seal and the tests establish integrity and the internal consistency of the
frozen results: a third party who does not download the data recomputes the numbers of neither
asset. With the private files, Track 1 proves that the published numbers follow from the
frozen predictions; it does not prove that the frozen predictions come from the training described
in the paper. Only Track 2 can do that, and `scripts/compare_track2.py` compares the retrained `results.json`
with the frozen one within a tolerance; it does not compare the prediction vectors.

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
numbers the paper prints (307 rows; `verify_paper_numbers.py --paper` checks that each is printed in the paper), and every multi-digit number
the README quotes in its five languages, except the declared constants and the textual categories the extraction skips (as a set, not row by row), to the frozen files. The tests that need the price files
or the prediction vectors (none distributed) are skipped, each with the name of the missing file,
when they are absent. In a clean copy 27 of 702 tests are skipped in the pinned environment of `requirements.lock` (675 pass, two of them only with TensorFlow installed); each skip names the missing file (the
price files or the predictions archives), and together they cover the recomputation of the BTC and MSFT blocks,
the protocol checks on the BTC data (split, scaler, windowing, no leakage) and the price-scale figures.
`python -m pytest -q -rs` lists them; the count changes whenever tests are added. With the files, it also checks the protocol (split, scaler fitted on the training
slice only, windowing, no leakage) on the BTC data, and the evaluation functions against
hand-computed cases.

## Track 2: full retraining (heavy, needs TensorFlow, not run in CI)

```bash
# NOTE: five pins are newer than the frozen run used (docs/adr/0010) and the retraining was not redone with
# them; the lock's header lists the earlier versions. Use a disposable virtual environment.
python -m pip install -r requirements.lock          # the environment of the frozen run, five pins raised
python run_all.py --full                            # Track 1, then retrain into .track2/
# or, directly:
python scripts/run_experiment.py --out-dir .track2 --assets BTC MSFT   # or --assets BTC alone
python scripts/multiseed_lstm.py --out-dir .track2  # 20 seeds, both assets
```

`.track2/` is outside the seal and ignored by git. The frozen run fixed seed 42 and enabled
TensorFlow's deterministic operations; two consecutive executions of `run_experiment.py --seed 42`
on the machine of that run produced identical `results.json` and `predictions.npz` (the full archive, not distributed; its SHA-256 is in `data/README.md`)
(`output/determinism.json`). The same seed on other hardware or another TensorFlow build is not
guaranteed to give the same bytes; compare `.track2/results.json` with `output/results.json` and
read the differences as training variance only after checking the data hashes and the library versions; `python scripts/compare_track2.py` prints, per asset, whether the retraining is identical, within a stated tolerance or different from the frozen run, and `run_all.py --full` runs it. The 20-seed study (`multiseed.json`) quantifies the training variance.

Retraining needs the price files, which are not distributed (see `data/README.md`). With the BTC
files only, `--assets BTC` retrains BTC only (the bootstrap generator is shared, BTC is processed
first, so the BTC block of the full run is reproduced) and the multi-seed sweep, which needs both
assets, cannot run. With neither, `run_all.py --full` stops with exit code 1 and says why.
The frozen environment is in `requirements.lock`; its header says how it was reconstructed.

## Part II: a frozen record

Part II ran once, under a protocol that was hashed and externally timestamped; by the author's
log of the execution (`part2/parte-ii/saida/execucao.jsonl.gz`; its times are declared by the log itself) the execution started after the stamp. `part2/` holds the files of that experiment byte for byte (which is why their names are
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

The exit status of the `shasum ... | grep` pipe is that of `grep`, not of `shasum`;
`python -m pytest tests/test_part2.py` is the check that returns a status.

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
time of the Bitcoin block that anchors it, which can take hours. The external proof covers one fact: the frozen
protocol existed by the anchor block. That the execution was launched after it, and that no forecast
existed earlier, rests on the author's record (not distributed). The code link was anchored after the
launch, and the links of forecasts and of results fall in the same block, after the evaluation ran; for
those orderings too only the author's record stands. Part II is
not a pre-registration in a public registry: it is a protocol dated by hash, written after the
author had seen the prices and, on the author's record, before any forecast.

What a third party cannot redo without obtaining the data is in the table below. With the data
placed as `part2/dados-parte-ii/` expects (see [`part2/README.md`](part2/README.md)),
`part2/parte-ii/lancar2.sh` runs the forecasts (about 128,000 network fits; hours of processor
time) and `part2/parte-ii/avaliar.py` rebuilds the tables, in the environment of
`part2/requirements-rerun.txt` (Python 3.11; `part2/parte-ii/requirements-parte-ii.txt` is the frozen record of the versions of the original run; `part2/README.md` says how to swap them in the copy). Network training is not bit-exact across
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
| The Part II forecasts and their evaluation, without obtaining the data | the price files of the 56 series (Banco Central do Brasil, European Central Bank, and the Kaggle set whose source is CoinMarketCap) are obtained by the reader and not redistributed; the 1,120 per-day forecast files hold or allow reconstructing the observed price (the execution log is not distributed either; it holds no price: times, process numbers, counts, CPU times and the hash of each forecast file) | the scripts that obtain the exchange-rate data and the expected hashes (`part2/dados-parte-ii/`), the hash of every forecast file (`part2/parte-ii/CADEIA-2-previsoes.sha256`), the result tables and the aggregates |
| The moment the Part II protocol was frozen | it happened once | the protocol as first frozen, each later version, their hashes and their OpenTimestamps receipts (`part2/protocolo-parte-ii/`) |
| Bit-exact retraining on other hardware | floating-point and kernel differences across machines and builds | the determinism record of the frozen run and the 20-seed spread |

## Not done

- No pre-registration exists for Part I: the audit was designed after the original results were
  known. Part II has a protocol frozen by hash and externally timestamped (the execution started after the stamp, by the author's record;
  `part2/protocolo-parte-ii/`); it was not deposited in a public registry, and it was written after
  the author had seen the prices.
- Part II is not re-run by `run_all.py` or by CI: only its record is checked.
- The figures keep the Portuguese labels of the paper; they were not regenerated for this
  repository, and Track 1 re-renders them only to a temporary directory (figures 2, 3, 5 and 6 only with the private predictions).

## Conventions and limits of the numbers

These notes state conventions that the frozen code applies and that a reader needs to interpret the
tables. None of them changes a published number or a verdict.

- **Two MASE-style ratios.** `results.json` stores `mase.mase_oos_naive` (5.43 for BTC, 8.45 for MSFT), which divides the
  model's mean absolute error over 551 test days by the reference's over 550. The article's 5.44 and 8.46 compare both on
  the same 550-day common support, which is the comparison that decides. Canonical MASE (scaled by the training-set naive
  error) is a different quantity: the model's value is read against the reference's own test value (6.73 and 4.09), not
  against 1.
- **Three signals, three equations.** The symmetric directional accuracy compares the sign of the change
  in the forecast (`ŷ_t - ŷ_{t-1}`) with the sign of the change in the price. The executed long-short
  strategy holds `+1` when `ŷ_t > y_t` and `-1` otherwise, and earns the return from `t` to `t+1`. The
  described long-cash strategy holds the asset when `ŷ_{t+1} > y_t`. The directional test of the
  long-cash signal is also frozen in `output/results.json` and points the same way.
- **Execution is idealized.** Trades happen at the close that formed the signal, with a linear cost
  per unit of turnover and no delay, financing or liquidation at the end; the position is not closed on
  the last day, which bounds the omitted cost at one unit of turnover. Turnover is
  `|pos_t - pos_(t-1)|` with the first position entered from 0, so one unit is a full position change from
  flat to long and two units from long to short; short positions are held at -1 unit with no borrow cost;
  returns are close-to-close on the observation calendar of the test period (551 days, the trading days
  of MSFT).
- **Two Sharpe conventions.** The archival figures follow the notebook (cumulative product, differenced,
  first return dropped); the 20-seed study uses the full daily series. On seed 42 the two differ by
  about 0.0004 (BTC) and 0.0018 (MSFT), an order of magnitude below the distance between the archival
  values and the edges of the 20-seed range.
- **Exploratory intervals.** Four of the six daily-Sharpe intervals (long-cash and buy-and-hold, both
  assets) exclude zero on the positive side. None is adjusted for multiplicity; the buy-and-hold intervals reflect the drift
  of the assets, and the long-cash was exposed on a minority of days (36.9% for BTC, 2.7% for MSFT),
  so none of them is evidence of skill; the only comparison that measures the model is the paired difference against
  buy-and-hold, and its interval contains zero in both assets.
- **Counts are descriptions.** "16 of 20" and "9 of 20" describe seeds. The paired tests are on the mean
  difference of the per-seed MAPE; in price units its 95% interval is wide ([-0.41, +1.39] around +0.49 percentage points, that is,
  0.9 points on either side), so "no ordering" means "no detectable difference in this sample".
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
  use `mape_def` (with every day on which the price differs from the window minimum, in both MAPEs, the counts are 785, 749 and 6265 instead of 944, 859 and 7357; page 36 of the article prints 945, 858 and 7363, which mix two samples, see `ERRATA.md`). The
  "undefined" days are those excluded by that threshold, not only the days of a zero denominator.
  The check C2 is an algebraic identity verified in the code; the empirical result is the frequency of
  reversals.
- **Stratum "free".** It means a maximum-to-minimum ratio of at least 1.10 in the segment, not a
  floating exchange-rate regime (it includes USDT/USD).
- **Holm.** The Clark-West count labelled Holm in the text tables applies a single Bonferroni
  threshold; the step-down Holm correction gives the same single survivor (USDT/USD, a stablecoin).
- **Bootstrap, directional test and multiplicity.** The bootstrap block length is 20 days
  (`configs/run.json`, `bootstrap_block_days`) and there is no sensitivity run of the bootstrap to it; the
  sensitivity reported for the Diebold-Mariano test is the pair of HAC lags, 12 and 20. The Pesaran-Timmermann
  directional test assumes stationary series and independent signals. The families of the Holm correction are
  the 56 series, one family per forecaster.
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
  predictions and price files it recomputes the metrics, tests and strategy simulations of `results.json` (except the items
  copied from the frozen file, listed above), with the same functions and the same seeded generator.
- **Did the two networks train in the historical run?** Yes, by two records. (1) In the frozen table
  `T-B-metricas.csv`, for both networks and all 56 series, `falhas_dias` and `falhas_dobras` are 0, `identico_rw` is
  False and the five seeds have a non-zero spread; a network that had fallen back to the random-walk forecast would be
  identical to it and would have no spread. `tests/test_part2_networks_trained.py` locks this. (2) The execution log
  (distributed compressed as `saida/execucao.jsonl.gz`; the SHA-256 of the uncompressed file, `5399f84f…`, is in line 7 of `CADEIA-2-previsoes.sha256` and
  `tests/test_part2_execution_log.py` checks it) records, for each session of the run, the aggregate CPU time and the number of folds newly completed in it (from 1.7 to 16.6 seconds of CPU per completed fold, on aggregate; it does not time individual folds). `tests/test_part2_execution_log.py` also recounts the folds from the log. The summary of the check is
  `part2/parte-ii/CADEIA-2-conferencia.txt`: for each network (280 units: 56 series, 5 seeds) it lists
  64,010 folds in all and zero failed folds, zero failed days and zero series with a failure.
  The older test `part2/parte-ii/testes/test_b_sem_futuro.py` does not show this: it discards the failure flags of
  `previsores.prever`, which substitutes the random walk when training raises or TensorFlow is missing, so its network
  cases pass without a network. That file is hashed in the timestamped chain `CADEIA-1-codigo` and is not edited; the
  new test checks the flags, and its real-training case is skipped, not passed, without TensorFlow.
- **Differences and intervals behind the seed counts.** In price units the paired mean difference
  (BTC minus MSFT) over the 20 retrainings is +0.49 percentage points, 95% interval [-0.41, +1.39]
  (paired t, p = 0.26; Wilcoxon p = 0.43); in the normalized unit it is -1.46 points, interval
  [-2.48, -0.44] (p = 0.007). The counts describe the 20 retrainings; the intervals describe
  variation across training seeds, conditional on the one data sample.
- **Signals, indexing the day by t.** Directional accuracy compares the sign of the forecast change
  (forecast of day t minus forecast of day t-1) with the sign of the actual change. The executed
  long-short takes +1 when the forecast of day t exceeds the close of day t and -1 otherwise, and
  earns the return from t to t+1. The described long-cash holds the asset over t to t+1 when the
  forecast of day t+1 exceeds the close of day t. Execution is idealized: at the close that formed
  the signal, with no one-day execution delay (not tested), the entry charged and the final
  liquidation not (at most 0.25 percentage points at 25 basis points); BTC returns are computed on
  the MSFT trading calendar, so one return can span a weekend or a holiday.
- **Sharpe convention.** The archival Sharpe ratios follow the notebook convention (cumulative
  product, differenced, first return dropped); the 20-seed study uses the full daily series. On
  seed 42 the two differ by +0.0004 (BTC) and -0.0018 (MSFT), an order of magnitude below the
  distance between the archival values and the edges of the 20-seed range.
- **Persistence is modest.** The forecast is slightly closer to yesterday's close than to today's
  (RMSE 7589 against 7649 US$ for BTC; 26.77 against 27.18 for MSFT), but far from a copy of it: its
  RMSE against yesterday's close is about 6 times the random walk's RMSE on BTC and about 7.5 times
  on MSFT.
- **What the Part II choices rest on.** The sample cut, the rolling window and the 1.10 stratum
  threshold were chosen with prices alone, after the Part I results were known and before any Part
  II model output existed; they could still have affected the rate of prediction P4. The
  expanding-window sensitivity is the only check with another window. The smaller level collapse
  of P5 is observed under the whole Part II procedure (rolling window, median of five seeds, daily
  calendar); attributing it to refitting the scaler at each fold would need a controlled ablation,
  which was not run.
- **Like-for-like factor.** With the same statistic (mean of w within each series) the rolling
  window gives medians of 12.78, 24.32 and 2.08 for the three classes against 1.34, 3.88 and 1.01
  for the single 70/30 split; eligibility still differs (defined days above 0.01 in one case,
  test prices above the training minimum in the other), so the comparison is descriptive.
- **Validation data.** The test set is passed to the training call as `validation_data` for
  monitoring only: there is no callback and no early stopping; the 20 epochs and the other
  hyperparameters are inherited from the original study and were not tuned here.
- **The frozen causality test and the failure flags.** `part2/parte-ii/testes/test_b_sem_futuro.py`
  checks that forecasts up to day *t* do not change when the data after *t* change; it discards the
  per-day failure flags that `previsores.py` returns when a forecaster raises an error and falls back
  to the naive forecast, so it would still pass if a forecaster failed on every fold; whether any
  forecaster fell back during the frozen run is not asserted by that test, and the frozen test is
  not edited.

## Part II receipts: what each one stamps

The digest each receipt carries was read from its header; `ots info FILE.ots` prints it. The Bitcoin anchor
is not verified in this map: use `ots verify`. Abbreviated SHA-256 prefixes are of the stamped bytes.

| Receipt (in `part2/protocolo-parte-ii/` unless noted) | Stamped bytes |
|---|---|
| `PROTOCOLO-PARTE-II.congelado-7def78c317d05789.md.ots` | the protocol as first frozen (`7def78c3`), preserved file |
| `CONGELAMENTO.sha256.ots` | that hash list (`23c91dd1`) |
| `PROTOCOLO-PARTE-II.emenda-1.md.ots` | the protocol after amendment 1 (`1c033f0c`): the first 210 lines of the current protocol, no file kept |
| `CONGELAMENTO-2.sha256.ots` | that hash list (`16a94222`) |
| `PROTOCOLO-PARTE-II.emenda-2.md.ots` | the protocol after amendment 2 (`5023b669`): the first 222 lines, no file kept |
| `CONGELAMENTO-3.sha256.ots` | that hash list (`0191c7a6`) |
| `PROTOCOLO-PARTE-II.emenda-3.md.ots` | the protocol after amendment 3 (`24667909`): the first 250 lines, the protocol line of `CADEIA-1-codigo` |
| `PROTOCOLO-PARTE-II.emenda-4.md.ots` and `PROTOCOLO-PARTE-II.md.ots` | the protocol after amendment 4 (`c25d3db9`), preserved as `…emenda-4-c25d3db98cb3399e.md`. Neither stamps the current protocol (`4fb73080`), which `CADEIA-4` (line 5) covers |
| `parte-ii/CADEIA-1-codigo.sha256.ots` | `CADEIA-1-codigo.carimbado-0c5580dd.sha256` (`0c5580dd`), which differs from the current file only by the `lancar.sh` line; the current `CADEIA-1` (`11acef40`) is covered indirectly, by line 4 of `CADEIA-1b` |
| `parte-ii/CADEIA-1b-emenda4.sha256.ots` | `3459ed49` |
| `parte-ii/CADEIA-2-previsoes.sha256.ots` | `2f269708` |
| `parte-ii/CADEIA-3-resultados.sha256.ots` | `9afd86bd` |
| `parte-ii/CADEIA-4-emenda5.sha256.ots` | `57369699` |
| `parte-ii/CADEIA-4-emenda5.descartado-sem-a-emenda-44b30077.sha256.ots` | `44b30077` |
| `parte-ii/CADEIA-5-numeros-texto.sha256.ots` | `23110224` |

Records that exist but are not distributed: the independent review of the protocol (its hash is in
`CONGELAMENTO.sha256`, line 5) and the first version of the candidate-series tables, before that review (the
hashes in `MANIFESTO.sha256`, lines 19-20; they identify those two table files, not an earlier text of the
protocol, whose hash is not recorded here; see also `part2/README.md`). The Bitcoin block of each anchor is not listed here.

The times in the headings of the amendments (21:15 and 22:25 GMT-3) are the author's approximate clock
times; the authoritative times are the UTC lines in the chain files (`CADEIA-1b`: 2026-11-16T00:14:17Z;
`CADEIA-4`: 2026-11-17T01:21:01Z). The heading of amendment 5 is 4 minutes after its manifest time, so it
cannot be a recording time.

## Verify a release

1. Download the archive of the release and unpack it.
2. `python -I make_provenance.py --verify` checks every sealed file against `manifest/SHA256SUMS.txt` (the article and the demonstration recordings are not covered by the seal)
   and closes the chain hash.
3. The chain hash in `output/hash-chain.md` must equal the one in the release notes.
4. `gh attestation verify manifest/SHA256SUMS.txt -R ulissesflores/lstm-asset-prediction-sharpe-decoupling`
   checks the signed build-provenance attestation of the seal (published by `.github/workflows/ci.yml`).
5. The exclusions from the seal are listed in `EXCLUDED_FILES` in `make_provenance.py`; the historical
   receipts in `part2/` are checked with the commands in "Part II: a frozen record" and the map above.
6. If the archive does not preserve the symbolic link `part2/repo`, recreate it with `ln -s .. part2/repo`
   before running `tests/test_part2.py`.
