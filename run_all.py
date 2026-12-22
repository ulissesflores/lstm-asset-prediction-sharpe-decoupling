# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Single entry point: integrity -> derived results -> tests -> provenance.

Track 1 (default, light, no TensorFlow, about a minute):

1. ``make_provenance.py --verify``: every sealed file (the distributed files except the article, the
   demonstration recordings, caches and the files that record the seal) has the recorded SHA-256.
2. ``scripts/derive_results.py``: re-derives results, tables, multi-seed summary and figures
   from the frozen predictions and compares them with the frozen files (the BTC and MSFT blocks
   are carried from the frozen file unless the predictions and price files, not distributed, are
   present; a clean copy of the repository has none of them).
3. ``pytest``: locks every published number to the frozen artifacts, Part II included
   (``tests/test_part2.py`` checks the hash chain of ``part2/`` against its files and the
   aggregates against the result tables; Part II itself is a frozen record and is never re-run
   here, see ``part2/README.md``).
4. ``make_provenance.py --verify`` again; the last line is ``provenance verified: ...``.

Track 2 (``--full``, heavy, needs TensorFlow): after Track 1, retrains the model into ``.track2/``
(outside the seal, ignored by git). It needs the price files, which are not distributed (see
``data/README.md``): only the assets whose file is present are retrained, the multi-seed sweep
needs both, and with neither file Track 2 stops with exit code 1 and a message. See
``REPRODUCIBILITY.md``.

Usage:
    python run_all.py
    python run_all.py --full

Inputs
------
Every file of the repository, as sealed by ``manifest/SHA256SUMS.txt``.

Outputs
-------
A step-by-step report on the console; the last line is ``provenance verified``.
Track 2 (``--full``) writes only to ``.track2/``, which is outside the seal.

Status
------
Replication contract of the article (Data and code availability); post hoc.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}


def run(*args):
    """Run a command from the repository root and return its exit code."""
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=ENV).returncode


def track2():
    """Retrain into ``.track2/`` (needs TensorFlow); return the first non-zero exit code."""
    scratch = ROOT / ".track2"
    files = {
        "BTC": ("btc_usd.csv", "btc_with_features.csv"),
        "MSFT": ("msft.csv", "msft_with_features.csv"),
    }
    assets = [a for a, fs in files.items() if all((ROOT / "data" / f).is_file() for f in fs)]
    if not assets:
        print("Track 2 needs the price files, which are not distributed: see data/README.md")
        return 1
    code = run("scripts/run_experiment.py", "--out-dir", scratch, "--assets", *assets)
    if code == 0 and len(assets) == 2:
        code = run("scripts/multiseed_lstm.py", "--out-dir", scratch)
    elif len(assets) == 1:
        print(f"other snapshot absent: retrained {assets[0]} only, multi-seed sweep skipped")
    if code == 0:
        print(f"Track 2 outputs in {scratch}; comparing with the frozen output/")
        code = run("scripts/compare_track2.py")
    return code


def main():
    """Run the chain and return 0 only if every step passes."""
    if run("make_provenance.py", "--verify"):
        print("integrity FAILED: a file changed after the seal was written")
        return 1
    if run("scripts/derive_results.py"):
        print("derivation FAILED")
        return 1
    if run("-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider"):
        print("tests FAILED")
        return 1
    if "--full" in sys.argv and track2():
        print("Track 2 FAILED")
        return 1
    return run("make_provenance.py", "--verify")


if __name__ == "__main__":
    sys.exit(main())
