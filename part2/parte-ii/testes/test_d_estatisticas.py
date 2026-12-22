"""(d) Teste principal, HLN, condicional de GW, Clark-West e Holm conferem com contas independentes e simples."""
import math

import numpy as np
from scipy import stats

import avaliar as A


def nw_ingenuo(d, L):
    """Variancia de longo prazo por soma explicita de autocovariancias (lacos puros)."""
    n, m = len(d), sum(d) / len(d)
    g = lambda l: sum((d[t] - m) * (d[t - l] - m) for t in range(l, n)) / n
    return g(0) + 2 * sum((1 - l / (L + 1)) * g(l) for l in range(1, L + 1))


def dados(n=300, semente=5):
    rng = np.random.default_rng(semente)
    e = rng.standard_normal(n + 1)
    return list(0.1 + e[1:] + 0.5 * e[:-1])  # MA(1) com media 0,1


def test_principal_e_hln_batem_com_calculo_ingenuo():
    d = dados()
    n = len(d)
    L = math.floor(4 * (n / 100) ** (2 / 9))
    t = (sum(d) / n) / math.sqrt(nw_ingenuo(d, L) / n)
    r = A.teste_principal(np.array(d))
    assert r["L"] == L == 5
    assert abs(r["t"] - t) < 1e-12
    assert abs(r["p"] - math.erfc(abs(t) / math.sqrt(2))) < 1e-12  # normal bilateral sem scipy
    th = t * math.sqrt((n - 1) / n)
    assert abs(r["t_hln"] - th) < 1e-12 and abs(r["p_hln"] - 2 * stats.t.sf(abs(th), n - 1)) < 1e-12


def test_condicional_gw_bate_com_calculo_ingenuo():
    d = dados(200, 9)
    n = len(d)
    z = [(d[t + 1], d[t] * d[t + 1]) for t in range(n - 1)]  # Z_{t+1} = h_t * d_{t+1}, h_t = (1, d_t)
    m = len(z)
    zb = [sum(v[i] for v in z) / m for i in range(2)]
    om = [[sum(v[i] * v[j] for v in z) / m for j in range(2)] for i in range(2)]
    det = om[0][0] * om[1][1] - om[0][1] * om[1][0]
    inv = [[om[1][1] / det, -om[0][1] / det], [-om[1][0] / det, om[0][0] / det]]
    est = m * sum(zb[i] * inv[i][j] * zb[j] for i in range(2) for j in range(2))
    r = A.teste_gw_condicional(np.array(d))
    assert abs(r["gw_estat"] - est) < 1e-9 * max(1, est)
    assert abs(r["gw_p"] - math.exp(-est / 2)) < 1e-12  # qui-quadrado com 2 g.l.: cauda = exp(-x/2)


def test_clark_west_bate_com_formula_direta():
    rng = np.random.default_rng(2)
    y = 100 + np.cumsum(rng.standard_normal(250))
    rw = np.r_[100.0, y[:-1]]
    m = rw + 0.3 * rng.standard_normal(250)
    f = [(y[t] - rw[t]) ** 2 - ((y[t] - m[t]) ** 2 - (rw[t] - m[t]) ** 2) for t in range(250)]
    t = (sum(f) / 250) / math.sqrt(nw_ingenuo(f, math.floor(4 * 2.5 ** (2 / 9))) / 250)
    r = A.clark_west(y, rw, m)
    assert abs(r["cw_t"] - t) < 1e-9 and abs(r["cw_p"] - 0.5 * math.erfc(t / math.sqrt(2))) < 1e-12


def test_holm_exemplo_conhecido_e_nan_conta_como_um():
    np.testing.assert_allclose(A.holm(np.array([0.01, 0.04, 0.03, 0.005])), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(A.holm(np.array([0.01, np.nan])), [0.02, 1.0])


def test_identico_ao_ingenuo_nao_vira_nan():
    assert A.teste_principal(np.zeros(50))["status"] == "identico_ao_ingenuo"
    assert A.teste_gw_condicional(np.zeros(50))["status"] == "identico_ao_ingenuo"
    y = np.arange(1.0, 60.0)
    assert A.clark_west(y, y - 1, y - 1)["status"] == "identico_ao_ingenuo"


def test_reamostragem_estacionaria_tem_bloco_medio_perto_de_21():
    rng = np.random.default_rng(1)
    idx = A.idx_estacionario(200000, 21, rng)
    saltos = (np.diff(idx) % 200000) != 1
    assert 0.8 / 21 < saltos.mean() * 1.0 < 1.2 / 21
    assert idx.min() >= 0 and idx.max() < 200000
