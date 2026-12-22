# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
#
# Record the README demo GIF (light theme): seal check, then the Track 1 replication.
#
# This VHS tape types two commands in a clean shell from the repository root: the check of the
# SHA-256 seal, then run_all.py, which verifies the frozen files, re-derives the results from the
# frozen predictions, runs the tests that lock every published number and checks the seal again.
# The BTC and MSFT price files are not distributed, so the tests that need them are skipped and
# the run says so.
#
# Inputs
# ------
# - the repository at its final seal (make_provenance.py and run_all.py are executed by the tape)
#
# Outputs
# -------
# - assets/demo/replicate-light.gif
#
# Usage
# -----
# vhs assets/demo/replicate-light.tape
#
# Status
# ------
# Recorded after the final seal; not part of the sealed evidence.
#
# Author
# ------
# Carlos Ulisses Flores (Codex Hash Research Laboratory),
# ORCID https://orcid.org/0000-0002-6034-7765.
# Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling

Output assets/demo/replicate-light.gif
Set Shell "bash"
Set FontSize 15
Set Width 1280
Set Height 440
Set Padding 24
Set Theme "Builtin Light"
Set TypingSpeed 30ms
Env PS1 "$ "
Env PYTHONDONTWRITEBYTECODE "1"
Env TMPDIR "/tmp"
Hide
Type "clear" Enter
Show
Type "# 1. The seal: SHA-256 of every distributed file and one chain hash (standard library only)" Enter
Sleep 400ms
Type "python3 -I make_provenance.py --verify" Enter
Sleep 3s
Type "# 2. Track 1: verify, re-derive from the frozen predictions, run the tests, verify again" Enter
Sleep 400ms
Type "uv run -q --no-project --python 3.11 --with-requirements requirements.txt --with pytest python -I run_all.py" Enter
# wait for the pytest summary (the seal line follows at once), then hold the final screen
Wait+Screen@180s /skipped in/
Sleep 8s
