<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-en-dark.svg">
  <img src="assets/brand/banner-en-light.svg" width="100%" alt="Accuracy without economic edge. In price units the LSTM loses to yesterday's price in every asset tested.">
</picture>

<h3>Anatomy of an LSTM price forecaster audited against the random walk: forecast accuracy did not convert into risk-adjusted return</h3>

![License: Apache-2.0 (code)](https://img.shields.io/badge/code-Apache--2.0-blue)
![License: CC BY 4.0 (text, figures, results)](https://img.shields.io/badge/text%20%26%20results-CC%20BY%204.0-lightgrey)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![verify](https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling/actions/workflows/ci.yml/badge.svg)](https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling/actions/workflows/ci.yml)
[![REUSE compliant](https://img.shields.io/badge/REUSE-compliant-green.svg)](REUSE.toml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ulissesflores/lstm-asset-prediction-sharpe-decoupling/blob/main/colab/replication.ipynb)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18547/badge)](https://www.bestpractices.dev/projects/18547)

**English** · [Português (Brasil)](README.pt-BR.md) · [Español](README.es.md) · [Italiano](README.it.md) · [עברית](README.he.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/findings-en-dark.svg">
  <img src="assets/brand/findings-en-light.svg" width="100%" alt="Four findings. In price units the LSTM's MAPE is 10.51% against 3.31% for the random walk on BTC and 10.04% against 1.40% on MSFT. The 95% interval of the executed long-short strategy's daily Sharpe ratio contains zero in both assets, and with 25 basis points of costs the cumulative return is -49.8% and -32.1%. In the normalized unit BTC has the lower MAPE in 16 of 20 seeds (p = 0.007), in price units in 9 of 20 (p = 0.26). In Part II the network loses to the random walk in all 56 series.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo/replicate-dark.gif">
  <img src="assets/demo/replicate-light.gif" width="100%" alt="Terminal recording: make_provenance.py --verify confirms the chain hash of the distributed files, then run_all.py checks the frozen results against each other, runs the tests that lock the published numbers and ends with provenance verified.">
</picture>
<p align="center"><sub>Real run, recorded with <a href="https://github.com/charmbracelet/vhs">vhs</a> from the scripts in <a href="assets/demo/">assets/demo/</a> after the final seal.</sub></p>

> [!IMPORTANT]
> An LSTM that forecast the daily price of Bitcoin and Microsoft was re-executed and measured in price units against a
> rule that repeats yesterday's price, the random walk. The network loses in both: on Bitcoin its MAPE is 10.51% against
> 3.31%. After costs the long-short strategy built on it loses money in both assets. The original case study, by the same author, had
> measured errors on normalized values, not on prices.
>
> Part II repeats the test on other data, under a protocol fixed, by the author's record, before execution: the network loses to the random walk in
> all 56 exchange-rate and crypto-asset series, and none of the other forecasters beats it significantly in the main test.

## The paper

The paper behind this repository (Portuguese, with an English abstract) is distributed in [`docs/paper/`](docs/paper/) (PDF and DOCX), with the DOI of its own record: https://doi.org/10.5281/zenodo.25532922.
Every number of two or more digits quoted on this page, except a few declared constants (for example page 36 and the year 2006) and some textual categories that the extraction skips (checked as a set, not row by row), is listed, with the artifact expression that computes it, in [`tests/test_paper_numbers.py`](tests/test_paper_numbers.py) and [`tests/test_paper_numbers_part2.py`](tests/test_paper_numbers_part2.py),
which check them against the frozen artifacts (checks that need the undistributed data are skipped); `python verify_paper_numbers.py --paper PATH` searches the Markdown of the article, which is not distributed, for the listed table numbers, without checking sign or context. The figures carry Portuguese labels, as in the paper.

| Edition | Status |
|---|---|
| Portuguese (Brazil), original: *Acurácia sem vantagem econômica: anatomia de um previsor LSTM auditado contra o passeio aleatório* | Final; PDF and DOCX in `docs/paper/`, DOI https://doi.org/10.5281/zenodo.25532922 |
| English, Spanish, Italian, Hebrew | No edition in these languages is part of this package |

## What this contributes

1. **A deterministic re-execution with the whole chain exposed.** The pipeline of the original study (seven technical
   indicators, 10-day windows, one LSTM layer, a strategy simulation) is re-run on frozen data with a fixed seed, and
   every prediction is persisted, so every reported number can be re-derived from the frozen predictions without
   TensorFlow by whoever holds the price data and the predictions archive (except the data hashes, the fidelity bound and, for MSFT, the canonical MASE, the row counts and the dates, which are carried from the frozen file; the multi-seed summary comes from the per-seed table `output/tables/multiseed_metrics.csv`, which is distributed); the data and the predictions are not distributed, so in this repository the numbers are
   frozen evidence (see "Frozen, not re-derivable by third parties").
2. **The evaluation layers the original study omitted, on the same predictions.** Metrics in price units, the
   random-walk baseline with MASE, the Diebold-Mariano test with autocorrelation-robust variance, the
   Pesaran-Timmermann directional test, transaction costs, block-bootstrap Sharpe intervals and a 20-seed stability
   study.
3. **A measured anatomy of the gap between accuracy and return.** In this re-execution the unit of the MAPE alone reverses
   the ordering between the two assets; the original study read its normalized ordering as "cryptocurrency more
   predictable than a blue-chip stock", and the exact price MAPEs of that historical ordering cannot be recovered without its prediction vectors, which are not available; assuming the same test prices and the same scaler minimum, the archived normalized MAPEs imply that Bitcoin also had the lower price MAPE. The paper presents this as one instance of a principle already formalized in the forecast-evaluation
   literature, not as a new principle; the contribution is confirmatory and a self-audit.
4. **A second test under rules fixed before running (Part II).** A protocol with decision criteria for five of its six claims (the sixth is
   a measurement) was hashed and externally timestamped (the execution log, `part2/parte-ii/saida/execucao.jsonl.gz`, records the start of the execution after the stamp by its own clock; the log declares those times itself and does not prove on its own that the execution came after the stamp), and then run on 56
   series. Its frozen record (protocol with its dated amendments, code, hash chain, result tables) is in
   [`part2/`](part2/README.md).

## At a glance

| Item | Value |
|---|---|
| Assets | BTC-USD (Kaggle, source CoinMarketCap) and MSFT (Yahoo Finance through `yfinance`, adjusted prices) |
| Sample | 1890 paired daily observations from 2014-01-02 to 2021-07-06; 1870 after the indicator warm-up |
| Split | 70/30 in time: 1309 for training, 551 predictions from 2019-04-30 to 2021-07-06 |
| Model | LSTM(64) + Dense(1), window of 10 days, 20 epochs, batch 16, Adam, MSE |
| Seeds | 42 for the main run; 20 seeds (1 to 20) for the stability study |
| Baseline | random walk: yesterday's close as today's forecast |
| Uncertainty | 10000 bootstrap resamples, circular blocks of 20 days, 95% intervals |
| Costs | 0, 10 and 25 basis points per unit of turnover |
| Part II: series | 56 daily series: 10 exchange rates against the Brazilian real (Banco Central do Brasil, PTAX), 37 against the euro (European Central Bank) and 9 crypto-assets (the Kaggle set of Part I) |
| Part II: scheme | rolling window: each fold trains on the previous 500 observations and forecasts each of the next 21 days one step ahead (the last fold of almost every series is shorter) (the network is not refitted inside the fold), with the scaler fitted on the fold's training window only; 12802 folds, 268143 forecast days |
| Part II: forecasters | random walk, drift, ARIMA, exponential smoothing, Theta, NLinear, the LSTM of Part I with its original hyperparameters (level LSTM) and the same LSTM with a log-return target; the LSTMs run with five seeds and the median forecast is used |
| Part II: main test | per series, mean difference of the scaled absolute error (the absolute error over the mean absolute daily change in the fold's training window) against the random walk over its long-run standard error (Newey-West), two-sided at 5%, Holm correction over the 56 series; in a rolling window this is the unconditional test of Giacomini and White (2006) |

## Quick start

```bash
python -m pip install -r requirements.txt pytest   # Python 3.11 or newer; no TensorFlow needed
python run_all.py                                  # Track 1: integrity -> derived results -> tests -> seal
```

Expected end of the output:

```text
derivation verified
...
provenance verified: <chain hash> (<n> files)
```

Track 2 (retraining, slow) needs TensorFlow and the original price and feature files of at least one asset, which are
not distributed: `python run_all.py --full`. What each track proves, and what cannot be
re-run, is in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

No local setup: [`colab/replication.ipynb`](colab/replication.ipynb) ([open in Colab](https://colab.research.google.com/github/ulissesflores/lstm-asset-prediction-sharpe-decoupling/blob/main/colab/replication.ipynb)) clones the repository, installs the hash-pinned requirements and runs Track 1, with the same limits (no price data is distributed).

## Results

All values are from the frozen run (seed 42) unless stated; test period, price units.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/results-en-dark.svg">
  <img src="assets/brand/results-en-light.svg" width="100%" alt="MAPE in price units, LSTM against the random walk: BTC 10.51% and 3.31%; MSFT 10.04% and 1.40%.">
</picture>

**Error against the random walk (550 common days; the canonical MASE of the LSTM uses its 551).** The canonical MASE is read against the random walk's own value (6.73 and 4.09), not against 1; the ratio of mean absolute errors above 1 means losing to the random walk.

| Metric | BTC LSTM | BTC random walk | MSFT LSTM | MSFT random walk |
|---|---|---|---|---|
| MAPE in price (%) | 10.51 | 3.31 | 10.04 | 1.40 |
| RMSE in price (US$) | 7649 | 1270 | 27.18 | 3.57 |
| MAE in price (US$) | 3678 | 676 | 20.88 | 2.47 |
| MASE, canonical (training denominator) | 36.6 | 6.73 | 34.6 | 4.09 |
| Mean absolute error against the random walk (test denominator) | 5.44 | 1 (reference) | 8.46 | 1 (reference) |

The Diebold-Mariano test with Newey-West variance (12 and 20 lags) rejects equal accuracy in favour of the random walk
in every combination of loss (squared or percentage) and asset: z of at least 2.155, p below 0.05.

**The unit of the metric.** MAPE (%) of the same 551 predictions in two units.

| | Original study (normalized) | Re-execution, normalized | Re-execution, price | 20 seeds, normalized | 20 seeds, price |
|---|---|---|---|---|---|
| BTC | 10.26 | 10.59 | 10.49 | 12.24 ± 1.26 | 12.13 ± 1.25 |
| MSFT | 16.25 | 11.79 | 10.03 | 13.70 ± 2.10 | 11.63 ± 1.78 |

In the normalized unit BTC has the lower MAPE in 16 of 20 seeds (paired t-test, p = 0.007), the ordering the original
study found counter-intuitive. In price units BTC is lower in 9 of 20 seeds (p = 0.26, no detectable difference in this sample), so the ordering
reverses in 7 of those 16 seeds, as at seed 42. The original study's predictions were not preserved, but its archived normalized MAPEs bound its price MAPE (additional
analysis, `scripts/historical_bound.py`): between 9.8% and 10.3% for BTC and between 11.9% and 14.5% for MSFT, if the original run used
the same test prices and scaler minimum. BTC stays below MSFT in price, so the unit does not explain the ordering the original
study read.

![Figure 1: MAPE per training seed in the two units](output/figures/fig1_scale_artifact.png)

**Direction.** Symmetric directional accuracy (sign of the predicted change against the sign of the real change):
49.5% for BTC (Pesaran-Timmermann p = 0.65) and 47.3% for MSFT (p = 0.069), against 53.1% and 55.8% for the trivial
rule "always up".

**Strategies.** Daily Sharpe ratio (risk-free rate zero) with 95% block-bootstrap interval, and cumulative return over
the test period. The long-short strategy is the one the original code executed; the long-cash one is what the original
text described.

| Strategy | Sharpe | 95% interval | Return, 0 bps | Return, 25 bps |
|---|---|---|---|---|
| BTC long-short (executed) | +0.018 | [-0.078, +0.101] | -17.1% | -49.8% |
| BTC long-cash (described) | +0.129 | [+0.055, +0.199] | +531.7% | +399.8% |
| BTC buy-and-hold | +0.094 | [+0.011, +0.184] | +539.8% | +538.2% |
| MSFT long-short (executed) | -0.008 | [-0.136, +0.108] | -19.5% | -32.1% |
| MSFT long-cash (described) | +0.069 | [+0.014, +0.112] | +30.5% | +23.5% |
| MSFT buy-and-hold | +0.078 | [+0.018, +0.159] | +118.1% | +117.6% |

The long-cash Sharpe of BTC is higher than buy-and-hold's, but the paired difference is not significant in either asset
(BTC +0.036, interval [-0.045, +0.109]; MSFT -0.009, interval [-0.126, +0.083]), and the strategy is invested on only a
fraction of the days (36.9% for BTC, 2.7% for MSFT).

![Cumulative return of the strategies](output/figures/fig5_cumulative_strategies.png)

**Two mechanisms.** The forecast tracks the previous close with a modest lag (correlation with yesterday's close 0.9794
against 0.9778 with today's, for BTC), and outside the range the scaler saw in training it collapses in level: on the
BTC peak of 2021-04-13 (US$ 63503) the model predicted US$ 35814, an error of -43.6%.

### Part II: 56 series under rules fixed before running

The protocol fixed six claims, five with the criterion that would confirm them and one (P6) as a measurement, in a document frozen before the execution (by the author's record). C marks a check, which depends
little or not at all on the models' skill (only *w* comes from prices alone; C1 and C3 compare quantities with the errors of the forecasts, and the empirical count of C2 classifies the comparisons by those errors, although C2 itself is an algebraic identity); P marks a prediction, which depends on model
output that, on the author's record, nobody had seen; P6 is the exception, a measurement from prices alone that had already been seen. In what follows *w* is the factor by which the normalized unit multiplies a day's percentage
error (the price divided by its distance to the minimum of the training window; it depends on prices only), ρ is the
ratio between a series' normalized and price MAPE on the same eligible days (normalized value above 0.01; the price MAPE rows below use all days), *S* = 1 - MAE of the forecaster / MAE of the random walk (zero or
less means the forecaster does not win), and *B* is the mean relative level bias.

| Claim | Criterion to confirm | Result | Verdict |
|---|---|---|---|
| C1. The ratio ρ of the level LSTM follows the median of *w*, computed from prices alone (53 series of the "free" stratum: maximum-to-minimum ratio of at least 1.10, which includes USDT/USD) | rank correlation of at least 0.90 | 0.97, 95% interval [0.94, 0.97] | confirmed |
| C2. The discordance condition classifies every pair | all pairs | 12320 of 12320 | identity, verified in the code |
| C3. Within each class, the price error of the level LSTM follows that of the random walk | rank correlation of at least 0.80 in the three classes | 0.77, 0.99, 0.68 | inconclusive |
| P4. The level LSTM beats the random walk in no series | *S* of zero or less in all 56 | no series with positive *S* | confirmed |
| P5. With the scaler refitted at every fold, the level collapse on BTC shrinks | absolute *B* below 0.0366 and *S* above -4.4425 | 0.0017 and -1.03 (the 551 test dates of Part I); 0.0028 and -1.20 (the 799 calendar days of the same span) | confirmed |
| P6. In a rolling window the rule on small normalized values excludes part of the days | measured, no criterion | median of 3.7% of the days | reported |

In C3 the three correlations are, in order, exchange rates against the real, against the euro, and crypto-assets. In P5
the evaluation program applied the criterion to the 799 calendar days where the protocol text said the 551 test dates
of Part I; both readings satisfy it and the difference is recorded as an amendment.

**The unit factor by asset class** (medians across the series of each class; descriptive, not among the protocol's claims).

| Quantity | Against the real | Against the euro | Crypto-assets |
|---|---|---|---|
| Series | 10 | 37 | 9 |
| Factor *w*, median within each series, rolling window | 5.91 | 12.89 | 1.49 |
| Factor *w*, mean within each series over the days above the training minimum, single 70/30 split | 1.34 | 3.88 | 1.01 |
| Days excluded by the rule, normalized value up to 0.01 (%) | 4.08 | 4.04 | 2.07 |
| Random walk: MAPE in price (%) | 0.70 | 0.39 | 3.83 |
| Random walk: normalized MAPE (%) | 8.03 | 8.05 | 6.88 |
| Random walk: ratio ρ | 11.70 | 21.72 | 1.70 |
| Level LSTM: MAPE in price (%) | 1.20 | 0.65 | 9.25 |
| Level LSTM: normalized MAPE (%) | 13.41 | 13.58 | 16.45 |
| Level LSTM: ratio ρ | 11.12 | 21.19 | 1.80 |
| Level LSTM: gain *S* | -0.72 | -0.70 | -1.26 |

With the random walk alone, the normalized unit makes crypto-assets the class of lowest error, while in price their error is
five to ten times that of the exchange rates. Across the eight forecasters, 7357 of the 12320 comparisons between two
series are ordered by the normalized unit opposite to price: 944 of the 1540 pairs with the random walk and 859 with
the level LSTM. The rule that excludes days with a normalized value of at most 0.01 removes a median of 3.7% of the days (about 19.1% in the series with most), and 51 of the 56
series have at least one such day. Counting every day on which the price differs from the window minimum, the same comparisons give 785 of the 1540 pairs with the random walk, 749 with the level LSTM and 6265 of the 12320: 51.0% of the pairs with the random walk, 48.6% with the level LSTM and 50.9% of all comparisons, against 61%, 56% and 60% under the protocol's rule: the reversal stays a bare majority in aggregate and falls below half for the level LSTM.

**The seven forecasters against the random walk** (main test after Holm correction over the 56 series; "against" when
the forecaster's mean loss is the larger one).

| Forecaster | Gain *S*, median | Series with positive *S* | Rejections against | Rejections in favour | Series in the model confidence set |
|---|---|---|---|---|---|
| Drift | -0.0013 | 4 | 4 | 0 | 39 |
| ARIMA | -0.0062 | 2 | 13 | 0 | 27 |
| Exponential smoothing | -0.0014 | 6 | 1 | 0 | 45 |
| Theta | -0.0008 | 15 | 2 | 0 | 45 |
| NLinear | -0.0168 | 1 | 49 | 0 | 6 |
| Level LSTM | -0.7195 | 0 | 56 | 0 | 3 |
| LSTM with log-return target | -0.0406 | 0 | 50 | 0 | 8 |

The gain *S* of the level LSTM runs from -2.50 to -0.20. The model confidence set (secondary analysis) keeps the random
walk in all 56 series. Two analyses outside the main test point the other way and are reported: the Clark-West test,
which the protocol foresaw for ARIMA only, one-sided and without Holm correction, under a different null hypothesis,
rejects in favour of ARIMA in 13 of the 56 series (one would remain with Holm correction: USDT/USD, a stablecoin); and the expanding-window
sensitivity has one rejection in favour of a forecaster (drift, Turkish lira against the euro). The Harvey correction
changes none of the 392 decisions of the uncorrected test.

## What is and isn't claimed

| Claimed | Not claimed |
|---|---|
| In this case the original accuracy figures came from a normalized unit, and in price units the LSTM is worse than the random walk in every asset and loss tested | That deep learning cannot add value in finance: the literature finds it in cross-sections of many assets and in order-book data, which this study does not touch |
| In this re-execution the cross-asset ordering reverses with the unit of the metric | That the same holds for other assets, other periods or a walk-forward protocol: this is two assets, one fixed 70/30 split and one single-layer LSTM |
| Directional accuracy is indistinguishable from chance and below the "always up" rule; the executed strategy's Sharpe ratio is indistinguishable from zero | That the Sharpe ratios are corrected for multiple testing: they are not; four of the six daily-Sharpe intervals exclude zero on the positive side (long-cash and buy-and-hold, both assets), which supports no claim of skill: the paired difference against buy-and-hold contains zero in both assets |
| In Part II, on 56 series and under criteria written before running, the level LSTM does not beat the random walk in any series, and the factor by which the normalized unit multiplies the percentage error can be computed from prices alone | That the level LSTM is the best this architecture can do: it runs with the original hyperparameters, untuned; what is stated is the historical performance of these forecasts in these periods |
| The protocol of Part II was frozen by hash and anchored by an external timestamp; the execution log (`part2/parte-ii/saida/execucao.jsonl.gz`) records the launch of the execution after it, by its own clock | That Part II is a pre-registration in a public registry: it is a protocol dated by hash, written after the author had seen the prices and, on the author's record, before any forecast. The timestamps show that the protocol existed by the anchor block; they do not date the launch of the execution or rule out earlier forecasts, and the order of the later links (code, forecasts, results) rests on the author's record |
| C1, C2 and P6 are checks and a measurement, not predictions | That the series were chosen blind: the admission rule (minimum length, window size, thresholds) was fixed after seeing the unit factor computed from prices alone |
| Every number quoted on this page is carried by the frozen artifacts; with the private data and predictions, `scripts/derive_results.py` re-derives most Part I results; `part2/parte-ii/numeros_texto.py` rewrites the Part II aggregates of the article from the distributed result tables and the P5 log, and `tests/test_errata_numbers.py` computes the counts over every day; the original study's figures are constants of the code, and the historical bounds are computed by `scripts/historical_bound.py` from the archived predictions and stored in `data/historical_bound.json`; in a clean copy all of them are carried from the frozen results | That this is a trading recommendation, or that costs here (linear, 10 to 25 bps) are those of any real venue |

**Frozen, not re-derivable by third parties.** Both series: the BTC and MSFT price files are provider data and are not in
this repository (BTC: CoinMarketCap terms forbid redistribution, and the CC0 label of the Kaggle listing does not cure
that; MSFT: Yahoo Finance), and adjusted prices change over time (see [`data/README.md`](data/README.md), which says how
to obtain the BTC file). The predictions archives (`output/predictions.npz` and its BTC part `output/predictions_btc.npz`)
are not distributed either, because they hold the test-period close. The cost is plain: without downloading the data, a
third party recomputes the numbers of neither asset. What a clean copy supports is the integrity of the distributed files
and the internal consistency of the frozen results; `derive_results.py` prints `[carried] BTC block` and `[carried] MSFT
block`, and the tests that need the missing files are skipped, each naming the file. Whoever obtains the data (hashes in
`data/README.md`) and the full archive (hash in `data/README.md`; placed at `output/predictions.npz`) gets the
derivation of the Part I results back (the hashes, the fidelity deviation, the MSFT sample metadata and the canonical MASE are copied, not recomputed). Four figures are distributed as PNG only, and a few isolated prices remain and are declared in
[`NOTICE`](NOTICE) and `data/README.md`. The numbers of the
original study (10.26%, 16.25%, +0.0064, -0.0322) are quoted from it: it ran without a fixed seed.

**Part II is a frozen record too.** The price files of the 56 series and the per-day forecast files are not distributed
(the forecasts hold or allow reconstructing the observed price); their hashes are in the chain. What is distributed is
the protocol, the code, the hash chain with its timestamp receipts and the result tables, from which the aggregates
quoted above are rebuilt without any data. Re-running the forecasts needs the data, obtained by the reader, and hours
of processor time (see [`part2/README.md`](part2/README.md)).

## Integrity

A SHA-256 chain hash seals every distributed file except the paper, the demonstration recordings, caches,
the provider price files that are not distributed and the two files that record the seal itself (`EXCLUDED_FILES` in `make_provenance.py`), and no symbolic link is followed (`part2/repo` points back to the package root). The chain hash of
this version is in [`output/hash-chain.md`](output/hash-chain.md).

```bash
python make_provenance.py --verify
```

Part II carries its own chain, written while the experiment ran: protocol -> code -> forecasts -> results -> amendment,
each link recording the hash of the previous one, each with an OpenTimestamps receipt. The files in `part2/` are
byte-for-byte the ones that were hashed, which is why they keep their Portuguese names and are not translated.

```bash
cd part2/parte-ii
shasum -a 256 -c CADEIA-3-resultados.sha256 2>&1 | grep -v ': OK$'   # prints only the exception: avaliar.log is not distributed (FAILED open or read)
shasum -a 256 -c CADEIA-4-emenda5.sha256      # protocol in force, the P5 check and the independent check
shasum -a 256 -c CADEIA-5-numeros-texto.sha256 # the aggregates the paper quotes and the script that derives them
ots verify CADEIA-3-resultados.sha256.ots     # needs the OpenTimestamps client and a Bitcoin node or block explorer
```

## Layout

```text
README*.md              this page in five languages
REPRODUCIBILITY.md      two tracks, two seals, what cannot be re-run
run_all.py              single entry point (Track 1; --full adds Track 2)
make_provenance.py      SHA-256 chain: --build writes the seal, --verify checks it
configs/run.json        protocol, seeds, data hashes
data/                   data/README.md and historical_bound.json (price files not distributed; how to obtain them)
scripts/                pipeline, training, multi-seed study, figures, Track 1 derivation
tests/                  protocol, evaluation functions, frozen results, paper numbers, Part II chain and numbers
output/                 frozen results, tables, figures, the seal
part2/                  Part II, frozen record: protocol and amendments, code, hash chain and receipts, result tables
manifest/               SHA256SUMS.txt, SOURCE-2025.sha256
LICENSES/, NOTICE       licences and third-party notices
verify_paper_numbers.py checks the printed numbers against the article text
docs/                   code reference of the frozen files, architecture decisions (adr/)
assets/                 README art drawn by code (brand/), the laboratory's mark, terminal recordings (demo/)
colab/                  replication notebook for Google Colab
.github/                CI, CodeQL, Scorecard, Dependabot and the hash-pinned requirements
SECURITY.md             private reporting and disclosure timeline
CONTRIBUTING.md         what is useful to contribute
REUSE.toml              licence map of the files that cannot carry a header
```

## Author

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/lab-lockup-dark.png">
  <img src="assets/brand/lab-lockup-light.png" width="300" alt="Codex Hash Research Laboratory">
</picture>

Carlos Ulisses Flores · Codex Hash Research Laboratory, Codex Hash Ltda., Brazil ·
[ORCID 0000-0002-6034-7765](https://orcid.org/0000-0002-6034-7765) · [ulissesflores.com](https://ulissesflores.com) ·
[Lattes](https://lattes.cnpq.br/6905246706890561)

## Citation

```bibtex
@software{flores_lstm_asset_prediction_sharpe_decoupling,
  author  = {Flores, Carlos Ulisses},
  title   = {Accuracy without economic edge: anatomy of an LSTM price forecaster audited against the random walk},
  year    = {2026},
  version = {1.0.1},
  doi     = {10.5281/zenodo.25532860},
  url     = {https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling}
}
```

Cite the concept DOI, which always resolves to the latest version: https://doi.org/10.5281/zenodo.25532860. See also
[`CITATION.cff`](CITATION.cff).

## License

Code: Apache-2.0 ([`LICENSE`](LICENSE), [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)). Text, figures and results
derived from the author's computations: CC BY 4.0 ([`LICENSES/CC-BY-4.0.txt`](LICENSES/CC-BY-4.0.txt)). The BTC series is
labelled CC0 on Kaggle, but its origin (CoinMarketCap) forbids redistribution, and MSFT data stay under the provider's terms: neither series is distributed; the few prices that remain in `output/` and in the code (isolated values and raster figures) are
not covered by CC BY 4.0 (see [`NOTICE`](NOTICE) and [`data/README.md`](data/README.md)).

The laboratory's mark (`assets/brand/lab-lockup-*.png`) is not covered by either licence (see [`NOTICE`](NOTICE)).

## Anchor references

- Hyndman, R. J. & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of
  Forecasting*, 22(4), 679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Diebold, F. X. & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*,
  13(3), 253-263. https://doi.org/10.1080/07350015.1995.10524599
- Pesaran, M. H. & Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business &
  Economic Statistics*, 10(4), 461-465. https://doi.org/10.1080/07350015.1992.10509922
- Hewamalage, H., Ackermann, K. & Bergmeir, C. (2023). Forecast evaluation for data scientists: common pitfalls and best
  practices. *Data Mining and Knowledge Discovery*, 37(2), 788-832. https://doi.org/10.1007/s10618-022-00894-5
- Giacomini, R. & White, H. (2006). Tests of conditional predictive ability. *Econometrica*, 74(6), 1545-1578.
  https://doi.org/10.1111/j.1468-0262.2006.00718.x
- Makridakis, S. et al. (2025). The M6 forecasting competition: bridging the gap between forecasting and investment
  decisions. *International Journal of Forecasting*, 41(4), 1315-1354. https://doi.org/10.1016/j.ijforecast.2024.11.002

## Correction

2026-12-22. Page 36 of the article prints 945, 858 and 7363 for the check that counts every day; the right counts are 785, 749 and 6265. The conclusions stand, with a smaller majority. See [`ERRATA.md`](ERRATA.md).
