# Contributing

**English** · [Português (Brasil)](docs/community/CONTRIBUTING.pt-BR.md) · [Español](docs/community/CONTRIBUTING.es.md) · [Italiano](docs/community/CONTRIBUTING.it.md) · [עברית](docs/community/CONTRIBUTING.he.md)

This package records two experiments that have already run, so most of it cannot change: the
files under `part2/` are the bytes that were hashed and timestamped, and any edit breaks their
proof.

Useful contributions:

- **Replication reports.** Run `python -I run_all.py` (Python 3.11, the versions of
  `.github/requirements/ci.txt`) and open an issue with the summary it prints, your platform and
  the result. With the price data you obtained yourself (`data/README.md` says how), also report
  what `scripts/derive_results.py` prints.
- **The seal.** Every change to a distributed file changes the chain hash, so a pull request that
  touches one fails `make_provenance.py --verify` until the maintainer rebuilds the seal
  (`python make_provenance.py --build`). Files under `part2/` and `scripts/pipeline.py` are hashed by
  records outside the seal and are never edited.
- **Corrections.** A correction to a distributed file, a table or the text is a new version with a new
  seal and a new Zenodo version; the release notes say what changed and why. Frozen records (`part2/`,
  `scripts/pipeline.py`, the frozen `output/` tables) are never edited: an error in them is stated in
  `REPRODUCIBILITY.md` ("Conventions and limits of the numbers") and, if it changes a number, in a corrected
  derivative file added next to the original, with both kept.
- **Bugs in the checkers** (`run_all.py`, `make_provenance.py`, `verify_paper_numbers.py`,
  `scripts/derive_results.py`, `tests/`): a pull request with a test that fails before the fix.
- **A repetition on other assets or another split** is a new experiment: please publish it as
  such and cite this package.

Code follows `ruff` (line length 100, numpy docstrings) and `interrogate` at 100%. Commits are
signed. Security and privacy reports: see [SECURITY.md](SECURITY.md).

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
