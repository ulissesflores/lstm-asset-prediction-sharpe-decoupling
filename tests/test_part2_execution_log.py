# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Part II: the distributed execution log shows 64,010 folds per network and no failure.

Inputs
------
``part2/parte-ii/saida/execucao.jsonl.gz`` (the execution log of the frozen run, gzip with a zero
modification time) and line 7 of ``part2/parte-ii/CADEIA-2-previsoes.sha256``.

Outputs
-------
Pass or fail.

Usage
-----
python -I -m pytest -q tests/test_part2_execution_log.py

Status
------
Added in version 1.0.1. The log declares its own times: the checks below do not prove that the
execution came after the timestamp of the protocol, only what the run recorded about folds.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

import gzip
import hashlib
import json
from pathlib import Path

PARTE_II = Path(__file__).resolve().parents[1] / "part2" / "parte-ii"
LOG = PARTE_II / "saida" / "execucao.jsonl.gz"


def _bytes():
    """Return the uncompressed bytes of the execution log."""
    return gzip.decompress(LOG.read_bytes())


def test_the_uncompressed_log_has_the_hash_of_the_chain():
    """The SHA-256 of the uncompressed log is the one in line 7 of CADEIA-2-previsoes.sha256."""
    linha = (PARTE_II / "CADEIA-2-previsoes.sha256").read_text(encoding="utf-8").splitlines()[6]
    digest, nome = linha.split(maxsplit=1)
    assert nome.strip() == "saida/execucao.jsonl"
    assert hashlib.sha256(_bytes()).hexdigest() == digest


def test_each_network_has_64010_folds_and_no_failure():
    """LN and LR: 280 units (56 series x 5 seeds), 64,010 folds in all, no failed fold or day."""
    ultimo = {}
    falhas = 0
    for linha in _bytes().decode("utf-8").splitlines():
        ev = json.loads(linha)
        if ev["evento"] != "unidade" or ev["previsor"] not in ("LN", "LR"):
            continue
        falhas += ev["falhas_dobras"] + ev["falhas_dias"]
        ultimo[(ev["previsor"], ev["serie"], ev["semente"])] = ev
    assert falhas == 0
    for rede in ("LN", "LR"):
        unidades = [ev for chave, ev in ultimo.items() if chave[0] == rede]
        assert len(unidades) == 280
        assert all(ev["completa"] for ev in unidades)
        assert sum(ev["dobras"] for ev in unidades) == 64010
