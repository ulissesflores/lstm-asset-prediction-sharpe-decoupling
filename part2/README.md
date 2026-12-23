# Part II: 56 series under rules fixed before running

Part II extends the two-asset case of Part I to 56 exchange-rate and crypto-asset series, with a rolling
window and eight forecasters, under a protocol that was written, reviewed, hashed and externally timestamped
(the execution log, `saida/execucao.jsonl.gz`, records the execution after the stamp by its own clock; it declares those times itself and does not prove on its own that the execution came after the stamp). This folder is the frozen record of that experiment.

The folder mirrors the layout in which the experiment ran, and its files are byte-for-byte the ones that were
hashed. That is why file and folder names here are in Portuguese and why nothing in this folder is translated
or reformatted: a dated protocol, frozen outputs and hash chains keep their original bytes. The link `repo`
points to the package root, so that the relative paths written in the chain files resolve in place, except those that name files that are not distributed (the forecast files); the execution log is distributed as `saida/execucao.jsonl.gz` and `gunzip -k` restores the path that the chain names.

## What is here

| Path | Content |
|---|---|
| `protocolo-parte-ii/PROTOCOLO-PARTE-II.md` | The protocol with its five dated amendments. `PROTOCOLO-PARTE-II.congelado-7def78c317d05789.md` is the text as first frozen; `…emenda-4-c25d3db98cb3399e.md` is the text in force while the forecasts ran |
| `protocolo-parte-ii/*.sha256`, `*.ots` | Hash of each version of the protocol and its OpenTimestamps receipt |
| `dados-parte-ii/` | Scripts that obtain the exchange-rate data and build the series list, the manifest of the raw files and the list of the 74 candidate series (unit factor computed from prices only) |
| `parte-ii/*.py`, `parte-ii/testes/` | Execution code (`rodar.py`, `previsores.py`, `series.py`), evaluation code (`avaliar.py`), the checks written after the results (`conferencia_independente.py`, `p5_datas_parte_i.py`, `numeros_texto.py`) and the tests of the code |
| `parte-ii/CADEIA-*.sha256`, `*.ots` | The hash chain: code -> forecasts -> results -> amendment 5 -> numbers quoted in the text, each link carrying the hash of the previous one, each with its timestamp receipt |
| `parte-ii/saida/resultados/` | Result tables T-A to T-E, per series and per forecaster, and the secondary analyses. The CSV tables are the authoritative representation of the p-values: the JSON tables are written at default precision and round some very small values to 0.0 (for example CHF/BRL, log-return LSTM: 2.98711335e-14 in the CSV, 0.0 in the JSON) |
| `parte-ii/saida/texto/numeros-parte-ii.json` | The aggregates the paper quotes, derived from the result tables and from the P5 log `saida/logs/p5-datas-parte-i.txt` |

## What is not here, and why

- **Price files.** The three data sources are obtained by the reader (`dados-parte-ii/baixar_cambio.py`; the
  crypto-asset set is the Kaggle set of Part I). `dados-parte-ii/MANIFESTO.sha256` gives the expected hashes.
- **Per-day forecast files** (1,120 files). They hold or allow reconstructing the observed price. Their hashes
  are in `parte-ii/CADEIA-2-previsoes.sha256`.
- **The execution log** (distributed as `saida/execucao.jsonl.gz`, gzip with a zero modification time, 1,629,535 bytes, SHA-256 `db70abe82feb08dfa341554dfbb04f0e492b8e0b4ea9dd5bca344c2728310102`; the SHA-256 of the uncompressed file, `5399f84fecba029fdb24b0331751d66493f92749d45531d891829839ed19d984`, is in line 7 of `parte-ii/CADEIA-2-previsoes.sha256`).
  It holds no price: each line has a time, a process number, a series, a forecaster and counts; the line that closes a series also has
  the number of folds, of failed folds and of failed days, the CPU time and the hash of the forecast file. It is the record of the run
  and of the order of the later links, with times that the log declares itself: it does not prove on its own that the execution came after the stamp (see `REPRODUCIBILITY.md`, what each Part II receipt stamps).
- **`saida/logs/avaliar.log`**, listed in `CADEIA-3-resultados.sha256`: five lines, one of them a path of the
  author's machine.
- The independent review of the protocol, listed by hash in `protocolo-parte-ii/CONGELAMENTO.sha256`; the protocol text names it and the version that preceded it (two files that are not distributed).

## Verify

```bash
cd part2/parte-ii
shasum -a 256 -c CADEIA-3-resultados.sha256 2>&1 | grep -v ': OK$'   # every result table; prints only the exception (avaliar.log is not distributed)
shasum -a 256 -c CADEIA-4-emenda5.sha256      # protocol in force, the P5 check and the independent check
shasum -a 256 -c CADEIA-5-numeros-texto.sha256 # the aggregates the paper quotes and the script that derives them
ots verify CADEIA-3-resultados.sha256.ots     # needs the OpenTimestamps client and a Bitcoin node or block explorer
```

`CADEIA-1-codigo.sha256` and `CADEIA-1b-emenda4.sha256` list the protocol as it was at that moment; the line of
the protocol does not match the current file because amendments were appended later. Only the amendment-4 line
(`CADEIA-1b`, `c25d3db9…`) matches a preserved copy (`…emenda-4-c25d3db98cb3399e.md`); the text as first frozen
(`7def78c3…`, `CONGELAMENTO.sha256`) is also preserved. The protocol lines of `CADEIA-1-codigo` (amendment 3,
`24667909…`) and of `CONGELAMENTO-2` and `-3` (`1c033f0c…`, `5023b669…`) match the first 250, 210 and 222 lines
of the current protocol, rebuilt and checked by `python scripts/reconstruct_protocol_versions.py`. The receipt `CADEIA-1-codigo.sha256.ots` stamps
`CADEIA-1-codigo.carimbado-0c5580dd.sha256`, the file before one line (a launcher that was not used) was added.

## Re-run

With the data obtained and placed as `dados-parte-ii/` expects, `parte-ii/lancar2.sh` runs the forecasts
(about 128,000 network fits; hours of processor time) and `parte-ii/avaliar.py` rebuilds the tables.
`python parte-ii/numeros_texto.py` rebuilds the aggregates from the tables and the P5 log in this folder without
any price data. After re-running `avaliar.py`, rerun `p5_datas_parte_i.py` first (it needs `data/btc_usd.csv` and
the forecast files), then `numeros_texto.py`; otherwise new tables meet the historical P5 log.
Python 3.11. `parte-ii/requirements-parte-ii.txt` is the frozen record of the versions of the original run; five of them have
public advisories, so it is kept as a record. For a new run install `requirements-rerun.txt`, which raises those five: in the disposable copy, copy it
over `parte-ii/requirements-parte-ii.txt`, the file that `lancar2.sh` reads. The forecasts were not re-run with it.

Getting the data (do this in a disposable copy of the package, never in the historical folder; the routines
read the package root through the link `part2/repo`, which `cp -R` keeps; paths below are relative to `part2/`):

1. `mkdir -p dados-parte-ii/bcb-ptax dados-parte-ii/bce dados-parte-ii/cripto-kaggle` (the download script does
   not create these folders).
2. `python -I dados-parte-ii/baixar_cambio.py dados-parte-ii` (from `part2/`). It downloads the BCB exchange-rate
   files (PTAX, one file per currency, plus `Moedas.json`) and the ECB zip (`eurofxref-hist.zip`), and writes
   `MANIFESTO.sha256` and `baixar.log` before the next two steps. Extract the file the series loader reads with
   `unzip -p dados-parte-ii/bce/eurofxref-hist.zip eurofxref-hist.csv > dados-parte-ii/bce/eurofxref-hist.csv`.
3. Place the Kaggle file (version 3) as `dados-parte-ii/cripto-kaggle/cryptocurrencypricehistory-v3.zip`.
4. Read `dados-parte-ii/baixar.log`: a failed download is a line marked `FALHA`, and the script still exits with status 0, so
   any `FALHA` line means the data are incomplete (a failure while fetching the initial currency list aborts the script before the log is written).
5. Compare the new `MANIFESTO.sha256` with the published one by file name and hash (the new one has no leading
   `./`). The BCB files and the ECB zip are the entries to compare; the ECB zip will differ, because the series
   keeps growing, and the BCB request ends at 2026-11-14. The published manifest also lists files that the script
   does not hash when it runs: the extracted ECB file, the Kaggle zip and the first version of the candidate-series
   tables (`versao-1-antes-do-laudo/`, not distributed), so those entries are expected to be absent from the new one.
6. Run `python series.py` in `parte-ii/`; it aborts if the length, the dates or the folds disagree with T-A.

Notes on the launcher and on reruns:

- `lancar2.sh` as hashed never returns by itself on macOS (its final `wait` also waits for `caffeinate -w $$`)
  and retries a failing worker without a limit. Stop it with `touch saida/logs/PARAR`, then `pkill caffeinate`.
- Reruns must start from an empty `saida/`: the checkpoint header does not bind the raw data, the configuration
  or the library versions, and `avaliar.py` reads every `<forecaster>_s*.jsonl` it finds. Before `avaliar.py`,
  run `manifesto_previsoes.py` and treat any "fora do manifesto" warning as an error.
