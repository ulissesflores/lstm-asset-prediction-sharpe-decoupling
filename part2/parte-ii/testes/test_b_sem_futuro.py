"""(b) Nenhum previsor usa o dado do dia t ou posterior para prever o dia t (perturbacao)."""
import numpy as np
import pytest

import previsores as P
import series as S
from conftest import passeio

B, H = S.M, 21
NOMES = P.NOMES


def previsoes(nome, y, expansiva=False):
    return P.prever(nome, S.matriz_util(y), B, H, semente=1, expansiva=expansiva)[0]


@pytest.fixture(autouse=True)
def poucas_epocas(monkeypatch):
    monkeypatch.setattr(P, "EPOCAS", 1)


@pytest.mark.parametrize("nome", NOMES)
@pytest.mark.parametrize("k", [0, 5])
def test_perturbar_de_t_em_diante_nao_muda_a_previsao_de_t(nome, k):
    y = passeio(560)
    t_raw = S.AQ + B + k  # dia t = k-esimo dia previsto da dobra
    z = y.copy()
    z[t_raw:] *= 1.37
    a, b = previsoes(nome, y), previsoes(nome, z)
    np.testing.assert_array_equal(a[:k + 1], b[:k + 1])  # dias ate t inclusive: iguais
    assert not np.array_equal(a[k + 1:], b[k + 1:])  # nao e teste vazio: depois de t a previsao muda


@pytest.mark.parametrize("nome", P.EXPANSIVA)
def test_expansiva_sem_futuro(nome):
    y = passeio(560)
    z = y.copy()
    z[S.AQ + B + 3:] *= 1.37
    a, b = previsoes(nome, y, True), previsoes(nome, z, True)
    np.testing.assert_array_equal(a[:4], b[:4])


@pytest.mark.parametrize("nome", ["LN", "LR"])
def test_rede_so_depende_da_semente_e_dos_dados(nome):
    y = passeio(560)
    assert np.array_equal(previsoes(nome, y), previsoes(nome, y))  # mesma semente, mesmos dados: mesmos bits
