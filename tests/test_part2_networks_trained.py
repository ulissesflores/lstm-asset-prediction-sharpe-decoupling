# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Part II: the two networks really train, in the frozen run and in the code.

``part2/parte-ii/testes/test_b_sem_futuro.py`` checks that no forecaster uses the future, but it
discards the failure flags of ``previsores.prever``. When TensorFlow is missing or training raises,
``prever`` returns the random-walk forecast with every flag set, and that test still passes. This
module closes the gap without editing the timestamped test file.

Inputs
------
``part2/parte-ii/saida/resultados/T-B-metricas.csv`` (frozen result table) and the code of
``part2/parte-ii/previsores.py`` (TensorFlow only for the last test, which is skipped without it).

Outputs
-------
Pass, fail or skip.

Usage
-----
python -I -m pytest -q tests/test_part2_networks_trained.py

Status
------
Added in version 1.0.1. The frozen run is checked on its stored table: no failed fold or day,
forecasts different from the random walk, five seeds with a non-zero spread, for every series
and both networks.

Author
------
Carlos Ulisses Flores, ORCID 0000-0002-6034-7765.
https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

PARTE = Path(__file__).resolve().parent.parent / "part2" / "parte-ii"
TABELA = PARTE / "saida" / "resultados" / "T-B-metricas.csv"
REDES = ("LN", "LR")


@pytest.fixture(scope="module")
def modulos():
    """Import ``previsores`` and ``series`` from ``part2/parte-ii`` (they are not packages)."""
    sys.path.insert(0, str(PARTE))
    try:
        import previsores
        import series
    finally:
        sys.path.remove(str(PARTE))
    return previsores, series


def _passeio(n=560):
    """Positive random walk (seed 7), the same synthetic series the Part II tests use."""
    return 100 * np.exp(np.cumsum(0.01 * np.random.default_rng(7).standard_normal(n)))


def rede_treinou(modulos, nome):
    """Return True when the network forecast is its own: no failure flag and not the random walk."""
    previsores, series = modulos
    x = series.matriz_util(_passeio())
    prev, falha = previsores.prever(nome, x, series.M, 21, semente=1)
    rw, _ = previsores.prever("RW", x, series.M, 21)
    return (not falha.any()) and (not np.array_equal(prev, rw))


def test_frozen_run_networks_never_fell_back_to_the_random_walk():
    """The stored table has no failure, no random-walk copy and a seed spread for both networks."""
    with TABELA.open(encoding="utf-8") as f:
        linhas = [r for r in csv.DictReader(f) if r["previsor"] in REDES]
    assert len(linhas) == 2 * 56
    for r in linhas:
        assert float(r["falhas_dias"]) == 0 and float(r["falhas_dobras"]) == 0, r["id"]
        assert r["identico_rw"] == "False", r["id"]
        assert r["n_sementes"] == "5", r["id"]
        assert float(r["faixa_sementes_media"]) > 0, r["id"]


@pytest.mark.parametrize("nome", REDES)
def test_the_check_fails_when_training_raises(modulos, monkeypatch, nome):
    """A network whose training raises must not count as trained (the old test passed here)."""
    previsores, _ = modulos

    def quebrada(*args, **kwargs):
        """Stand in for ``treinar_lstm`` and fail as a missing TensorFlow would."""
        raise RuntimeError("TensorFlow is not available")

    monkeypatch.setattr(previsores, "treinar_lstm", quebrada)
    assert rede_treinou(modulos, nome) is False


@pytest.mark.parametrize("nome", REDES)
def test_the_check_passes_when_training_returns_forecasts(modulos, monkeypatch, nome):
    """With a stand-in trainer that returns finite forecasts the same check says trained."""
    previsores, _ = modulos
    monkeypatch.setattr(
        previsores,
        "treinar_lstm",
        lambda x_train, y_train, x_real, semente: np.full(len(x_real), 0.5),
    )
    assert rede_treinou(modulos, nome) is True


@pytest.mark.parametrize("nome", REDES)
def test_network_really_trains_with_tensorflow(modulos, monkeypatch, nome):
    """Track 2 environment: one real epoch on a synthetic series gives forecasts of the network."""
    pytest.importorskip("tensorflow")
    previsores, _ = modulos
    monkeypatch.setattr(previsores, "EPOCAS", 1)
    assert rede_treinou(modulos, nome) is True
