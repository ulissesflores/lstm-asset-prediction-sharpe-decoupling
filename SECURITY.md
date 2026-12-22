# Security and privacy policy

This repository is a replication package: frozen results, code, tests, a protocol with its hash
chain and timestamp receipts. It runs no service and holds no credentials. Two kinds of report
are in scope.

## What to report

1. **Integrity.** A shipped file that does not match `manifest/SHA256SUMS.txt` or the `chain_hash`
   of `output/provenance.json`; a Part II hash chain or timestamp receipt that does not verify;
   a test or a check of `run_all.py` that passes when it should fail; a published number that
   differs from the frozen artifact it is locked to.
2. **Privacy and licensing.** Anything in the package that exposes a person or the author's
   private working environment, or that redistributes provider price data the package says it
   does not distribute (see [`data/README.md`](data/README.md) and [`NOTICE`](NOTICE)).

## How to report

Report a vulnerability privately through GitHub's private vulnerability reporting:
https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling/security/advisories/new

Please do not open a public issue for a privacy or licensing report. Say which file and line, what
it exposes or breaks, and how you found it.

## Disclosure timeline

A report is acknowledged within 14 days. A confirmed problem is fixed in a new version within 90
days, and the fix is described in that version's release notes; coordinated disclosure follows
after the fix is published. Zenodo does not remove a published version on request except in narrow cases; the correction
says what changed.

## Known advisories in pinned dependencies

- Pillow 13.0.0 (pulled in by matplotlib to write figures): GHSA-rr9w-vmjp-9cg9, integer division
  in `ImageMath` can raise a hardware exception. No script in this package calls `ImageMath` or
  opens images from outside the repository. The pin moves when a fixed release appears.
- `requirements.lock` (Track 2 only): from version 1.0.1 its vulnerable pins (pillow, urllib3, certifi, werkzeug,
  setuptools) are raised; the one open advisory is the Pillow one above. The decision, and the fact that the
  retraining was not redone with the new versions, are in `docs/adr/0010-the-lock-moves-to-patched-versions.md`
  (it replaces in part `docs/adr/0007-frozen-environment-lock-and-known-vulnerabilities.md`).

## Supported versions

Only the latest version is corrected.
