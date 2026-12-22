# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Part II: the frozen tables match the hash chain and carry the stated headline results.

Inputs
------
``part2/``: hash chain files, result tables and the aggregates.

Outputs
-------
Pass or fail.

Usage
-----
python -I -m pytest -q tests/test_part2.py

Status
------
Locks the frozen record of Part II.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

P2 = Path(__file__).resolve().parent.parent / "part2" / "parte-ii"
NOT_DISTRIBUTED = {"saida/logs/avaliar.log"}


def _lines(name: str) -> list[tuple[str, str]]:
    """Return the (hash, path) pairs of a chain file."""
    rows = [
        ln.split(maxsplit=1)
        for ln in (P2 / name).read_text(encoding="utf-8").splitlines()
        if ln and ln[0] != "#"
    ]
    return [(h, p.strip()) for h, p in rows]


@pytest.mark.parametrize("chain", ["CADEIA-3-resultados.sha256", "CADEIA-4-emenda5.sha256"])
def test_chain_link_matches_the_files(chain):
    """Every distributed file listed in the link has the hash the link records."""
    checked = 0
    for digest, rel in _lines(chain):
        if rel in NOT_DISTRIBUTED:
            continue
        assert hashlib.sha256((P2 / rel).read_bytes()).hexdigest() == digest, rel
        checked += 1
    assert checked >= 7


LINKS = [
    ("CADEIA-1b-emenda4.sha256", "CADEIA-1-codigo.sha256"),
    ("CADEIA-2-previsoes.sha256", "CADEIA-1-codigo.sha256"),
    ("CADEIA-2-previsoes.sha256", "CADEIA-1b-emenda4.sha256"),
    ("CADEIA-3-resultados.sha256", "CADEIA-2-previsoes.sha256"),
    ("CADEIA-4-emenda5.sha256", "CADEIA-3-resultados.sha256"),
    ("CADEIA-5-numeros-texto.sha256", "CADEIA-4-emenda5.sha256"),
]


@pytest.mark.parametrize(("later", "earlier"), LINKS)
def test_each_link_carries_the_previous_one(later, earlier):
    """Each link records the hash of the link before it, for every declared dependency."""
    digest = hashlib.sha256((P2 / earlier).read_bytes()).hexdigest()
    assert (digest, earlier) in _lines(later)


# The receipt of the code link stamps the first version of that link, which one line later changed.
STAMPED_COPY = {
    "CADEIA-1-codigo.sha256.ots": "CADEIA-1-codigo.carimbado-0c5580dd.sha256",
    "CADEIA-4-emenda5.descartado-sem-a-emenda-44b30077.sha256.ots": (
        "CADEIA-4-emenda5.descartado-sem-a-emenda-44b30077.sha256"
    ),
}


@pytest.mark.parametrize(
    "ots",
    sorted(p.name for p in P2.glob("CADEIA-*.sha256.ots")),
)
def test_receipt_digest_matches_its_subject(ots):
    """The digest in the header of each receipt equals the SHA-256 of the file it stamps.

    This reads the digest from the receipt header only; it does not verify the Bitcoin anchor,
    which needs an OpenTimestamps client (see ``REPRODUCIBILITY.md``).
    """
    raw = (P2 / ots).read_bytes()
    # header magic (31 bytes), version byte, file-hash op byte (0x08 = SHA-256), then the digest
    digest = raw[32 + 1 : 32 + 1 + 32].hex()
    subject = P2 / STAMPED_COPY.get(ots, ots.removesuffix(".ots"))
    assert digest == hashlib.sha256(subject.read_bytes()).hexdigest()


def test_verdicts_and_headline_counts():
    """The protocol verdicts and the counts quoted from Part II."""
    n = json.loads((P2 / "saida" / "texto" / "numeros-parte-ii.json").read_text(encoding="utf-8"))
    assert {r["afirmacao"]: r["veredito"] for r in n["T-C"]} == {
        "C1": "confirma",
        "C2": "confirma",
        "C3": "inconclusivo",
        "P4": "confirma",
        "P5": "confirma",
        "P6": "relatada, nao testada",
    }
    prev = n["previsores"]
    assert (
        n["series"]["total"] == 56
        and prev["LN"]["S_positivo"] == 0
        and prev["LN"]["holm_contra"] == 56
    )
    assert all(prev[k]["holm_a_favor"] == 0 for k in prev if k != "RW")
    assert n["pares"]["discordantes_total"] == 7357 and n["pares"]["total"] == 12320


def test_no_price_file_in_the_package():
    """Forecast files and raw data stay out of the distribution."""
    root = P2.parent
    assert (
        not (P2 / "saida" / "previsoes").exists() and not (P2 / "saida" / "execucao.jsonl").exists()
    )
    assert not any(
        (root / "dados-parte-ii" / d).exists() for d in ("bcb-ptax", "bce", "cripto-kaggle")
    )


def test_protocol_constants_quoted_in_readme():
    """The Part II constants the README quotes are the ones the protocol and the series list fix."""
    protocol = (P2.parent / "protocolo-parte-ii" / "PROTOCOLO-PARTE-II.md").read_text(
        encoding="utf-8"
    )
    assert "Spearman ≥ 0,90" in protocol and "Spearman ≥ 0,80 nas três classes" in protocol
    # window of 500 observations, folds of 21 days: the parameters in the name of the series list
    assert (P2.parent / "dados-parte-ii" / "T-A-m500-k21-lmin1500.csv").is_file()


def test_aggregates_follow_from_the_tables():
    """The aggregates the README quotes are recomputed here from the result tables."""
    n = json.loads((P2 / "saida" / "texto" / "numeros-parte-ii.json").read_text(encoding="utf-8"))
    res = P2 / "saida" / "resultados"
    series, metrics, tests, pairs = (
        pd.read_csv(res / f) for f in ("T-A.csv", "T-B-metricas.csv", "T-B-testes.csv", "T-D.csv")
    )
    assert (len(series), int(series.dobras.sum()), int(series.n_dias.sum())) == (
        n["series"]["total"],
        n["series"]["dobras"],
        n["series"]["dias_previstos"],
    )
    assert len(pairs) == n["pares"]["discordantes_total"]
    assert pairs.groupby("previsor").size().to_dict() == n["pares"]["discordantes_por_previsor"]
    for name, agg in n["previsores"].items():
        rows = metrics[metrics.previsor == name]
        assert int((rows.S > 0).sum()) == agg["S_positivo"]
        assert float(rows.S.median()) == pytest.approx(agg["S_mediana"], rel=1e-9, abs=1e-12)
        if name != "RW":
            mine = tests[tests.previsor == name]
            against = int(((mine.p_holm < 0.05) & (mine.dbar > 0)).sum())
            assert against == agg["holm_contra"]
