# ADR 0003: Two reproducibility tracks and a separate integrity seal

- Status: accepted
- Date: 2026-11-15

## Context

The numbers of Part I come from training a TensorFlow model, which is slow, needs the price data
and can differ in the last digits on other hardware. Everything the paper reports after training
is a function of the frozen predictions.

## Decision

Track 1 (`python -I run_all.py`) needs no TensorFlow: it re-derives every reported number from the
frozen predictions in a temporary directory, compares it value by value with the frozen files and
runs the tests that lock each published number. Track 2 (`--full`) retrains the model into
`.track2/`, outside the seal. The integrity seal (`make_provenance.py`) is a third and separate
thing: one SHA-256 per distributed file and one chain hash over them. It proves that the files are
the ones that were sealed, not that their content is right, and Track 1 does not prove that the
frozen predictions come from the training described in the paper.

## Alternatives considered

- A single script that retrains: rejected, because few readers have the time, the data and the
  platform to run it.
- Seal only the results: rejected, because a changed test or script would go unnoticed.

## Consequences

`REPRODUCIBILITY.md` says what each track proves and what cannot be re-run. A clean copy of the
repository supports the integrity of the files and the consistency of the frozen results.
