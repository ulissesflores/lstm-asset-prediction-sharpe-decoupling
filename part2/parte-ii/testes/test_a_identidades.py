"""(a) Identidades da secao 5 em dados sinteticos."""
import numpy as np

import avaliar as A
import series as S
from conftest import passeio


def dados(semente):
    """Dobras sinteticas: precos, previsoes ruidosas e janela (m, M) por dia."""
    rng = np.random.default_rng(semente)
    X = S.matriz_util(passeio(900, semente))
    y = X[S.M:, -1]
    mj, Mj = np.empty(len(y)), np.empty(len(y))
    for b, h in S.grade(len(X)):
        mj[b - S.M:b - S.M + h], Mj[b - S.M:b - S.M + h] = X[b - S.M:b, -1].min(), X[b - S.M:b, -1].max()
    p = y * (1 + 0.02 * rng.standard_normal(len(y)))
    return y, p, mj, Mj, X[S.M - 1:-1, -1]


def test_e_normalizado_igual_w_vezes_e():
    y, p, mj, Mj, yprev = dados(1)
    de = A.definido(y, mj, Mj)
    e = np.abs(y - p) / y
    en = np.abs(y - p) / np.abs(y - mj)
    w = y / (y - mj)
    assert de.sum() > 50
    np.testing.assert_allclose(en[de], (w * e)[de], rtol=1e-12)


def test_rho_entre_min_e_max_de_w_e_e_media_ponderada():
    for sem in range(1, 8):
        y, p, mj, Mj, yprev = dados(sem)
        m = A.metricas(y, p, mj, Mj, yprev)
        assert m["w_min"] - 1e-9 <= m["rho"] <= m["w_max"] + 1e-9
        assert m["w_min"] - 1e-9 <= m["rho_sens"] <= np.inf  # sensibilidade inclui y < m
        de = A.definido(y, mj, Mj)
        w, e = (y / (y - mj))[de], (np.abs(y - p) / y)[de]
        assert abs(m["rho"] - (w * e).sum() / e.sum()) < 1e-12


def test_dia_indefinido_e_limiar_de_1_por_cento():
    y = np.array([10.0, 10.05, 10.2, 12.0, 9.0])
    mj, Mj = np.full(5, 10.0), np.full(5, 20.0)
    assert A.definido(y, mj, Mj).tolist() == [False, False, True, True, False]  # 0, 0,005, 0,02, 0,2, < 0
    assert not A.definido(np.array([5.0]), np.array([5.0]), np.array([5.0])).any()  # janela degenerada


def test_condicao_de_discordancia_classifica_todos_os_pares():
    """Para MAPE_A, rho_A, MAPE_B, rho_B quaisquer (inclui F < 1): a condicao decide se os dois ordenamentos diferem."""
    rng = np.random.default_rng(3)
    for _ in range(20000):
        ma, mb = np.exp(rng.normal(-3, 1, 2))
        ra, rb = np.exp(rng.normal(2, 1.2, 2))
        R, F = ma / mb, rb / ra
        na, nb = ma * ra, mb * rb
        if A.empate(R, F):
            continue
        assert A.discorda(R, F) == (np.sign(ma - mb) != np.sign(na - nb))


def test_empates_e_f_menor_que_1():
    assert A.empate(1.0, 5.0) and not A.discorda(1.0, 5.0)  # R = 1
    assert A.empate(3.0, 3.0) and not A.discorda(3.0, 3.0)  # R = F
    assert [A.discorda(r, 0.5) for r in (0.7, 0.3, 1.5)] == [True, False, False]  # F < 1: intervalo (0,5; 1)
    assert [A.discorda(r, 2.0) for r in (1.5, 0.5, 3.0)] == [True, False, False]  # F > 1: intervalo (1; 2)


def test_pares_de_series_sinteticas_sem_erro():
    cs, TBrows = [], []
    for sem in (1, 2, 3, 4, 5):
        y, p, mj, Mj, yprev = dados(sem)
        TBrows.append({"classe": "c", "id": f"s{sem}", "serie": f"s{sem}", "previsor": "LN", **A.metricas(y, p, mj, Mj, yprev)})
    import pandas as pd
    TB = pd.DataFrame(TBrows)
    cs = [{"serie": type("o", (), {"id": r["id"]})(), "datas": pd.date_range("2020-01-01", periods=3)} for r in TBrows]
    TD, c2 = A.pares(TB, cs)
    assert c2["pares_classificados"] == 10 and c2["fora_da_condicao"] == 0
