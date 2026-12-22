# Part II: 56 series under rules fixed before running

Part II extends the two-asset case of Part I to 56 exchange-rate and crypto-asset series, with a rolling
window and eight forecasters, under a protocol that was written, reviewed, hashed and externally timestamped
before any forecast existed. This folder is the frozen record of that experiment.

The folder mirrors the layout in which the experiment ran, and its files are byte-for-byte the ones that were
hashed. That is why file and folder names here are in Portuguese and why nothing in this folder is translated
or reformatted: a dated protocol, frozen outputs and hash chains keep their original bytes. The link `repo`
points to the package root, so that every relative path written in the chain files resolves in place.

## What is here

| Path | Content |
|---|---|
| `protocolo-parte-ii/PROTOCOLO-PARTE-II.md` | The protocol with its five dated amendments. `PROTOCOLO-PARTE-II.congelado-7def78c317d05789.md` is the text as first frozen; `…emenda-4-c25d3db98cb3399e.md` is the text in force while the forecasts ran |
| `protocolo-parte-ii/*.sha256`, `*.ots` | Hash of each version of the protocol and its OpenTimestamps receipt |
| `dados-parte-ii/` | Scripts that obtain the exchange-rate data and build the series list, the manifest of the raw files and the list of the 74 candidate series (unit factor computed from prices only) |
| `parte-ii/*.py`, `parte-ii/testes/` | Execution code (`rodar.py`, `previsores.py`, `series.py`), evaluation code (`avaliar.py`), the checks written after the results (`conferencia_independente.py`, `p5_datas_parte_i.py`, `numeros_texto.py`) and the tests of the code |
| `parte-ii/CADEIA-*.sha256`, `*.ots` | The hash chain: code -> forecasts -> results -> amendment 5 -> numbers quoted in the text, each link carrying the hash of the previous one, each with its timestamp receipt |
| `parte-ii/saida/resultados/` | Result tables T-A to T-E, per series and per forecaster, and the secondary analyses |
| `parte-ii/saida/texto/numeros-parte-ii.json` | The aggregates the paper quotes, derived from the tables only |

## What is not here, and why

- **Price files.** The three data sources are obtained by the reader (`dados-parte-ii/baixar_cambio.py`; the
  crypto-asset set is the Kaggle set of Part I). `dados-parte-ii/MANIFESTO.sha256` gives the expected hashes.
- **Per-day forecast files** (1,120 files) and the execution log. They hold or allow reconstructing the
  observed price. Their hashes are in `parte-ii/CADEIA-2-previsoes.sha256`.
- **`saida/logs/avaliar.log`**, listed in `CADEIA-3-resultados.sha256`: five lines, one of them a path of the
  author's machine.
- The independent review of the protocol, listed by hash in `protocolo-parte-ii/CONGELAMENTO.sha256`; the protocol text names it and the version that preceded it (two files that are not distributed).

## Verify

```bash
cd part2/parte-ii
shasum -a 256 -c CADEIA-3-resultados.sha256   # every result table; one line (avaliar.log) is reported missing
shasum -a 256 -c CADEIA-4-emenda5.sha256      # protocol in force, the P5 check and the independent check
shasum -a 256 -c CADEIA-5-numeros-texto.sha256 # the aggregates the paper quotes and the script that derives them
ots verify CADEIA-3-resultados.sha256.ots     # needs the OpenTimestamps client and a Bitcoin node or block explorer
```

`CADEIA-1-codigo.sha256` and `CADEIA-1b-emenda4.sha256` list the protocol as it was at that moment; the line of
the protocol does not match the current file because amendments were appended later. The matching bytes are the
two preserved copies named above. The receipt `CADEIA-1-codigo.sha256.ots` stamps
`CADEIA-1-codigo.carimbado-0c5580dd.sha256`, the file before one line (a launcher that was not used) was added.

## Re-run

With the data obtained and placed as `dados-parte-ii/` expects, `parte-ii/lancar2.sh` runs the forecasts
(about 128,000 network fits; hours of processor time) and `parte-ii/avaliar.py` rebuilds the tables.
`python parte-ii/numeros_texto.py` rebuilds the aggregates from the tables in this folder without any data.
Python 3.11 and the versions in `parte-ii/requirements-parte-ii.txt`.
