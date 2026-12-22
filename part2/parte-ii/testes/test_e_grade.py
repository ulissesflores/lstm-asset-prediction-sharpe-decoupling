"""(e) A grade de dobras das 56 series bate com a T-A (le dados reais SO para contar dobras e conferir formato)."""
import pandas as pd

import series as S


def test_56_series_e_12802_dobras_batem_com_a_ta():
    reais = S.carregar_reais()  # aborta (SystemExit) se n, inicio, fim ou dobras de alguma serie nao baterem
    ta = pd.read_csv(S.TA_CSV)
    ta = ta[ta.estrato.isin(["livre", "atrelada"])].set_index(["classe", "serie"])
    assert len(reais) == 56 and len(ta) == 56 and len({s.id for s in reais}) == 56 and len({s.pasta for s in reais}) == 56
    for s in reais:
        assert len(S.grade(len(s.X))) == int(ta.loc[(s.classe, s.nome), "dobras"])
    assert sum(len(S.grade(len(s.X))) for s in reais) == 12802
    assert sum(s.estrato == "livre" for s in reais) == 53


def test_rsi_zero_sobre_zero_vira_50_so_nas_series_nomeadas():
    from pipeline import add_features
    com_nan = []
    for s in S.carregar_reais():
        f = add_features(pd.DataFrame({"Close": s.y_trecho}))
        if f["RSI_14"].iloc[S.AQ:].isna().any():
            com_nan.append(s.nome)
    assert sorted(com_nan) == ["EUR/CYP", "EUR/CZK", "EUR/ISK", "USDT/USD"], com_nan


def test_grade_ultima_dobra_tem_de_1_a_21_dias():
    for n in (880, 881, 900, 520, 521, 522):
        g = S.grade(n)
        assert g[0][0] == 500 and all(b2 - b1 == 21 for (b1, _), (b2, _) in zip(g, g[1:]))
        assert 1 <= g[-1][1] <= 21 and sum(h for _, h in g) == n - 500
