"""(f) Regra de falha: excecao ou previsao nao finita -> previsao do RW naqueles dias, contada; aviso nao e falha."""
import warnings

import numpy as np

import previsores as P
import rodar
import series as S


def test_excecao_vira_rw_em_toda_a_dobra(monkeypatch, X):
    def quebra(*a):
        raise RuntimeError("falha simulada")
    monkeypatch.setitem(P.FUNCOES, "AR", quebra)
    p, f = P.prever("AR", X, 500, 21)
    np.testing.assert_array_equal(p, X[499:520, -1])
    assert f.all()


def test_previsao_nao_finita_vira_rw_so_nos_dias_afetados(monkeypatch, X):
    def parcial(y, ini, b, h):
        p = y[b - 1:b + h - 1] + 1.0
        p[[2, 7]] = [np.nan, np.inf]
        return p
    monkeypatch.setitem(P.FUNCOES, "DR", parcial)
    p, f = P.prever("DR", X, 500, 21)
    assert f.nonzero()[0].tolist() == [2, 7]
    np.testing.assert_array_equal(p[[2, 7]], X[[501, 506], -1])
    assert np.all(p[[0, 1, 3]] == X[[499, 500, 502], -1] + 1.0)


def test_aviso_de_convergencia_nao_e_falha(monkeypatch, X):
    def avisa(y, ini, b, h):
        warnings.warn("ConvergenceWarning simulado")
        return y[b - 1:b + h - 1] * 1.01
    monkeypatch.setitem(P.FUNCOES, "ETS", avisa)
    p, f = P.prever("ETS", X, 500, 21)
    assert not f.any() and np.allclose(p, X[499:520, -1] * 1.01)


def test_rede_lr_com_log_retorno_constante_falha(monkeypatch):
    monkeypatch.setattr(P, "EPOCAS", 1)
    Xc = np.column_stack([np.linspace(1, 2, 540)] * 8)
    Xc[:, -1] = 10.0  # fechamento constante: log-retorno constante, sem escala min-max
    p, f = P.prever("LR", Xc, 500, 21, semente=1)
    assert f.all() and np.array_equal(p, Xc[499:520, -1])


def test_falhas_sao_contadas_na_unidade(monkeypatch, tmp_path):
    s = S.carregar_fumaca()[3]
    def uma_por_dobra(y, ini, b, h):
        p = y[b - 1:b + h - 1].copy()
        p[0] = np.nan
        return p
    monkeypatch.setitem(P.FUNCOES, "DR", uma_por_dobra)
    r = rodar.rodar_unidade(s, "DR", None, tmp_path, max_dobras=None)
    assert r["falhas_dobras"] == r["dobras"] == 19 and r["falhas_dias"] == 19


def test_rsi_zero_sobre_zero_vale_50():
    y = np.r_[100 + np.arange(25.0), np.full(30, 124.0), 124 + np.arange(1, 25.0)]
    X = S.matriz_util(y)
    assert np.isfinite(X).all() and (X[:, 4] == 50.0).any()
