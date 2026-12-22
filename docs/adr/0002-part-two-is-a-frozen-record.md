# ADR 0002: Part II is a frozen record, kept byte for byte

- Status: accepted
- Date: 2026-11-16

## Context

Part II tests the claim on 56 series under a protocol that was hashed and sent to an external
timestamp service before any forecast existed; each later link (code, forecasts, results,
amendment, numbers quoted in the paper) records the hash of the previous one. The hash lists name
the files by relative path and the Portuguese names that the experiment ran with.

## Decision

`part2/` keeps the bytes that were hashed: file and folder names stay in Portuguese, nothing is
translated, reformatted or given a licence header, and the link `part2/repo` points to the package
root so that every relative path in the chain files resolves in place. Linting and docstring
coverage exclude `part2/`. `scripts/pipeline.py`, hashed by one chain, is linted and covered like the other scripts but is never reformatted. What those
files do, one by one, is written in `docs/code-reference.md`, and their licence is decided by
`REUSE.toml` and `NOTICE`.

## Alternatives considered

- Translate the folder and rewrite the paths in the chains: rejected, because the receipts stamp
  the old hashes and the new files would prove nothing.
- Add an SPDX header to each file: rejected, because one added line changes the hash.
- Leave the code out and ship only the result tables: rejected, because the order of the links
  and the code that produced the forecasts are the point of the record.

## Consequences

The package has two coding conventions: the files written for the package (English, headers,
numpy docstrings, linted) and the frozen ones (Portuguese names, original bytes). Two hash lists
(`CADEIA-1-codigo.sha256` and `CADEIA-1b-emenda4.sha256`) list the protocol as it was at that
moment and no longer match the current file, which received amendments afterwards; the matching
bytes are the preserved copies named in `part2/README.md`.
