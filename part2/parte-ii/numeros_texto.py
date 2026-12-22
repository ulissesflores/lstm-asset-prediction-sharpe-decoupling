"""Numeros da Parte II que o texto do artigo cita, tirados SO das tabelas de saida/resultados/ (elo 'resultados' da
cadeia) e do registro da conferencia de P5 (Emenda 5). Nao le previsao nem preco e nao importa o avaliar.py.
Tudo o que aqui e agregado entre series (medianas por classe, contagens) e DESCRITIVO: o protocolo so decide C1, C2,
C3, P4 e P5 (T-C). Escrito depois dos resultados. Saida: saida/texto/numeros-parte-ii.json.
Uso: python numeros_texto.py"""
import json, re
from pathlib import Path
import pandas as pd
AQUI = Path(__file__).resolve().parent; R = AQUI / "saida" / "resultados"
M, T, D, A = (pd.read_csv(R / f) for f in ("T-B-metricas.csv", "T-B-testes.csv", "T-D.csv", "T-A.csv"))
X, E, C = pd.read_csv(R / "secundario-MCS.csv"), pd.read_csv(R / "sensibilidade-expansiva.csv"), pd.read_csv(R / "exploratorio-teste-medio-por-classe.csv")
TC = {r["afirmacao"]: r for r in json.load(open(R / "T-C.json"))} if isinstance(json.load(open(R / "T-C.json")), list) else json.load(open(R / "T-C.json"))
PREV = ["RW", "DR", "AR", "ETS", "TH", "NL", "LN", "LR"]; CL = ["cambio-BCB", "cambio-BCE", "cripto"]
T["contra"] = (T.p_holm < 0.05) & (T.dbar > 0); T["favor"] = (T.p_holm < 0.05) & (T.dbar < 0)
E["contra"] = (E.p_holm < 0.05) & (E.dbar > 0); E["favor"] = (E.p_holm < 0.05) & (E.dbar < 0)
n_pares = len(A) * (len(A) - 1) // 2
out = {"_nota": "agregados descritivos derivados das tabelas; o que decide esta em T-C",
       "series": {"total": len(A), "por_classe": A.groupby("classe").size().to_dict(),
                  "por_classe_estrato": {f"{c}|{e}": int(n) for (c, e), n in A.groupby(["classe", "estrato"]).size().items()},
                  "dias_previstos": int(A.n_dias.sum()), "dobras": int(A.dobras.sum()),
                  "inicio_min": A.inicio_dias_previstos.min(), "fim_max": A.fim.max()},
       "unidade": {"w_movel_mediana_por_classe": A.groupby("classe").w_mediana_calc.median().to_dict(),
                   "w_movel_mediana_livres_por_classe": A[A.estrato == "livre"].groupby("classe").w_mediana_calc.median().to_dict(),
                   "w_corte_unico_mediana_por_classe": A.groupby("classe").w_corte_unico.median().to_dict(),
                   "w_movel_mediana_min": float(A.w_mediana_calc.min()), "w_movel_mediana_max": float(A.w_mediana_calc.max()),
                   "w_movel_serie_min": A.loc[A.w_mediana_calc.idxmin(), "id"], "w_movel_serie_max": A.loc[A.w_mediana_calc.idxmax(), "id"],
                   "indef_pct_mediana": float(A.dias_indefinidos_pct.median()), "indef_pct_max": float(A.dias_indefinidos_pct.max()),
                   "indef_serie_max": A.loc[A.dias_indefinidos_pct.idxmax(), "id"], "indef_pct_min": float(A.dias_indefinidos_pct.min()),
                   "indef_pct_mediana_por_classe": A.groupby("classe").dias_indefinidos_pct.median().to_dict(),
                   "series_com_indef": int((A.dias_indefinidos_n > 0).sum())},
       "pares": {"por_previsor": n_pares, "total": n_pares * len(PREV), "discordantes_total": len(D),
                 "discordantes_por_previsor": D.groupby("previsor").size().to_dict()},
       "previsores": {}, "expansiva": {}, "classe_media": {}, "p5": {}}
for p in PREV:
    m = M[M.previsor == p]; d = {"S_positivo": int((m.S > 0).sum()), "S_mediana": float(m.S.median()), "S_min": float(m.S.min()), "S_max": float(m.S.max()),
        "S_mediana_por_classe": m.groupby("classe").S.median().to_dict(), "rho_mediana_por_classe": m.groupby("classe").rho.median().to_dict(),
        "mape_pct_mediana_por_classe": (100 * m.groupby("classe").mape.median()).to_dict(),
        "mape_n_pct_mediana_por_classe": (100 * m.groupby("classe").mape_n_def.median()).to_dict(),
        "falhas_dias": int(m.falhas_dias.sum()), "mcs_no_conjunto": int(X[X.previsor == p].no_conjunto_10pct.sum())}
    if p != "RW":
        t = T[T.previsor == p]
        d.update({"holm_contra": int(t.contra.sum()), "holm_a_favor": int(t.favor.sum()), "bruto_contra": int(((t.p < 0.05) & (t.dbar > 0)).sum()),
                  "bruto_a_favor": int(((t.p < 0.05) & (t.dbar < 0)).sum()), "t_min": float(t.t.min()), "t_max": float(t.t.max()),
                  "gw_cond_p_menor_05": int((t.gw_p < 0.05).sum()), "series_S_positivo": sorted(m[m.S > 0].id)})
    if p == "AR": d["clark_west_rejeita"] = int(T[T.previsor == "AR"].cw_rejeita_5pct.sum())
    if p in ("LN", "LR"): d["faixa_sementes_mediana"] = float(m.faixa_sementes_media.median())
    out["previsores"][p] = d
for p in sorted(E.previsor.unique()):
    e = E[E.previsor == p]; out["expansiva"][p] = {"holm_contra": int(e.contra.sum()), "holm_a_favor": int(e.favor.sum()), "series_a_favor": sorted(e[e.favor].id), "n": len(e)}
for _, r in C.iterrows():
    out["classe_media"][f"{r.classe}|{r.previsor}"] = {"dbar": float(r.dbar), "t": float(r.t), "p": float(r.p), "n": int(r.n)}
btc = M[M.id == "cripto:BTC/USD"].set_index("previsor")
out["btc"] = {p: {"mape_pct": float(100 * btc.loc[p, "mape"]), "mape_n_pct": float(100 * btc.loc[p, "mape_n_def"]), "S": float(btc.loc[p, "S"]), "B": float(btc.loc[p, "B"])} for p in ("RW", "LN", "LR")}
out["btc"]["n_dias"] = int(btc.loc["RW", "n_dias"])
for ln in open(AQUI / "saida" / "logs" / "p5-datas-parte-i.txt"):
    g = re.search(r"n=(\d+)\s+B=(-?[\d.]+).*S=(-?[\d.]+)", ln)
    if g: out["p5"][g.group(1)] = {"B": float(g.group(2)), "S": float(g.group(3))}
out["T-C"] = json.load(open(R / "T-C.json"))
cw = T[(T.previsor == "AR") & (T.cw_rejeita_5pct == True)]  # noqa: E712
out["laudo"] = {"hln_muda_decisao": int(((T.p < 0.05) != (T.p_hln < 0.05)).sum()), "n_testes": len(T),
                "cw_a_favor": len(cw), "cw_a_favor_por_classe": cw.classe.value_counts().to_dict(),
                "cw_holm56": sorted(cw[cw.cw_p < 0.05 / len(A)].id),
                "w_usdt": float(A.loc[A.id == "cripto:USDT/USD", "w_mediana_calc"].iloc[0]),
                "rho_sens_RW_mediana_por_classe": M[M.previsor == "RW"].groupby("classe").rho_sens.median().to_dict(),
                "faixa_sementes_pct_mediana": {k: float(100 * M[M.previsor == k].faixa_sementes_media.median()) for k in ("LN", "LR")}}
(AQUI / "saida" / "texto" / "numeros-parte-ii.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
print(json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True))
