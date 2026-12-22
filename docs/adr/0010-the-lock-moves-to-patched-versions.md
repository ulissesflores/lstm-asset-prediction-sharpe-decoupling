# ADR 0010: The lock moves to patched versions; the retraining was not redone with them

- Status: accepted (version 1.0.1); replaces in part ADR 0007
- Date: 2026-12-22

## Context

ADR 0007 kept `requirements.lock` as it was, a reconstructed record of the environment of the frozen Track 2 run, and
accepted the 50 advisories that `pip-audit` lists against it (pillow, urllib3, certifi, werkzeug, setuptools). The
advisories are public and most are older than 60 days; leaving them open has a cost for every reader who installs the
lock, and the record of the old versions can be kept in the file itself.

## Decision

- Five pins are raised: pillow 12.3.0 -> 13.0.0, certifi 2026.6.17 -> 2026.11.20, urllib3 2.7.0 -> 2.8.1, werkzeug
  3.1.8 -> 3.1.9, setuptools 83.0.0 -> 84.2.1. Every other pin is unchanged. The header of the lock lists the earlier
  versions, so the record of the frozen run stays readable.
- `pip-audit -r requirements.lock --no-deps` now reports one advisory (pillow 13.0.0, CVE-2026-137940, published
  2026-12-22, no patched release yet; the package calls neither `ImageMath` nor any image from outside the repository).
- Version 1.0.1; the seal is new. The frozen results, predictions tables, Part II record and article are untouched.

## What was measured, and what was not

Measured, in two environments that differ only in these four packages (Python 3.11.18, numpy 2.1.3, the other pins as in
the lock; setuptools only imported by the build tools): `python run_all.py` (Track 1) gives 656 passed and 27 skipped
(files that are not distributed) in both, with the same seal, and `part2/parte-ii/numeros_texto.py` rewrites a file that
is identical to the committed one. `tests/test_part2.py` passes (19 tests) in both.

Not measured: the TensorFlow retraining (Track 2) was not redone with these versions. TensorFlow 2.19.1, Keras 3.15.0 and
tensorboard resolve with them (`pip install --dry-run` succeeds), but whether the retrained predictions are the same,
or differ only in the last digits as `REPRODUCIBILITY.md` already warns, is not known. A reader who needs the exact
environment of the frozen run installs the earlier versions listed in the header of the lock.

## Alternatives considered

- Keep ADR 0007 as it was: rejected, the cost falls on every reader and the old versions can be recorded in the header.
- Redo the retraining first: rejected for this version, it is the heavy track and does not change a published number.

## Consequences

The lock no longer describes, byte for byte, the environment that produced the frozen predictions, and says so in its
header. The v1.0.0 tag and its Zenodo record keep the earlier lock.
