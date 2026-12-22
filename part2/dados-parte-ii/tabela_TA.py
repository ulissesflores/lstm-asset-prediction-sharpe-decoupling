"""Tabela T-A: series candidatas da Parte II e fator da unidade w = y/(y - m), calculado SO com precos (sem modelo).

Regras aplicadas (as mesmas do protocolo; parametros na linha de comando para a sensibilidade):
  serie = maior trecho contiguo (sem intervalo > GAP dias corridos entre observacoes) de valores positivos;
  entra se o trecho tem >= LMIN observacoes; janela movel de M observacoes, reajuste do escalonador a cada K;
  as 20 primeiras observacoes do trecho nao tem atributo (media de 21) e ficam fora da grade de dobras;
  dia "indefinido" se (y - m_k)/(M_k - m_k) <= EPS; janela degenerada se M_k == m_k.
Uso: python -I tabela_TA.py PASTA [M K LMIN GAP EPS]
"""
import csv, io, json, pathlib, sys, zipfile
import numpy as np, pandas as pd

base = pathlib.Path(sys.argv[1]); a = sys.argv[2:]
AQ = 20
M, K, LMIN, GAP, EPS = int(a[0]) if a else 500, int(a[1]) if len(a) > 1 else 21, int(a[2]) if len(a) > 2 else 1500, int(a[3]) if len(a) > 3 else 10, float(a[4]) if len(a) > 4 else 0.01
series = []
for f in sorted((base / "bcb-ptax").glob("???.json")):
    r = pd.DataFrame(json.load(open(f)))
    s = pd.Series(r["cotacaoVenda"].to_numpy(float), index=pd.to_datetime(r["dataHoraCotacao"].str[:10]))
    series.append(("cambio-BCB", f.stem + "/BRL", s))
e = pd.read_csv(base / "bce" / "eurofxref-hist.csv", na_values=["N/A"]).dropna(axis=1, how="all")
e["Date"] = pd.to_datetime(e["Date"]); e = e.sort_values("Date").set_index("Date")
for c in e.columns:
    series.append(("cambio-BCE", "EUR/" + c, pd.to_numeric(e[c], errors="coerce").dropna()))
z = zipfile.ZipFile(base / "cripto-kaggle" / "cryptocurrencypricehistory-v3.zip")
for n in sorted(z.namelist()):
    r = pd.read_csv(io.BytesIO(z.read(n)))
    series.append(("cripto", r["Symbol"].iloc[0] + "/USD", pd.Series(r["Close"].to_numpy(float), index=pd.to_datetime(r["Date"].str[:10]))))

rows = []
for classe, nome, s in series:
    s = s[~s.index.duplicated()].sort_index(); n_bruto = len(s); dup = n_bruto - len(s)
    s = s[s > 0]
    d = s.index.to_series().diff().dt.days.fillna(1).to_numpy()
    cortes = np.flatnonzero(d > GAP); ini = np.concatenate([[0], cortes]); fim = np.concatenate([cortes, [len(s)]])
    j = int(np.argmax(fim - ini)); t = s.iloc[ini[j]:fim[j]]; y = t.to_numpy()
    r = {"classe": classe, "serie": nome, "n_bruto": n_bruto, "trechos": len(ini), "n": len(y), "inicio": str(t.index[0].date()), "fim": str(t.index[-1].date()),
         "maior_intervalo_d": int(d[ini[j] + 1:fim[j]].max()) if len(y) > 1 else 0, "max_sobre_min": float(y.max() / y.min())}
    r["entra"] = len(y) >= LMIN
    if len(y) >= 50:
        c = int(len(y) * 0.7); m = y[:c].min(); te = y[c:]; ok = te > m
        r["w_corte_unico_medio"] = float(np.mean(te[ok] / (te[ok] - m))) if ok.any() else np.nan
        r["corte_unico_dias_abaixo_min_pct"] = float(100 * (~ok).mean())
    if len(y) >= M + K + AQ:
        w = []; indef = 0; abaixo = 0; deg = 0; tot = 0; yu = y[AQ:]  # serie util: sem as AQ linhas iniciais sem atributo (SMA_21)
        for b in range(M, len(yu), K):
            tr = yu[b - M:b]; mk, Mk = tr.min(), tr.max(); te = yu[b:b + K]; tot += len(te)
            if Mk == mk:
                deg += 1; indef += len(te); continue
            yn = (te - mk) / (Mk - mk); bad = yn <= EPS
            indef += int(bad.sum()); abaixo += int((te <= mk).sum()); w.extend((te[~bad] / (te[~bad] - mk)).tolist())
        w = np.array(w)
        r.update({"dobras": len(range(M, len(yu), K)), "dias_teste": tot, "janelas_degeneradas": deg, "dias_indefinidos_pct": 100 * indef / tot, "dias_no_min_ou_abaixo_pct": 100 * abaixo / tot,
                  "w_movel_media": float(np.mean(w)) if len(w) else np.nan, "w_movel_mediana": float(np.median(w)) if len(w) else np.nan, "w_movel_p90": float(np.percentile(w, 90)) if len(w) else np.nan,
                  "w_movel_p99": float(np.percentile(w, 99)) if len(w) else np.nan})
    rows.append(r)
T = pd.DataFrame(rows)
T["estrato"] = np.where(~T["entra"], "fora (curta)", np.where(T["janelas_degeneradas"].fillna(0) > 0, "fora (janela constante)", np.where(T["max_sobre_min"] < 1.10, "atrelada", "livre")))
out = base / f"T-A-m{M}-k{K}-lmin{LMIN}.csv"; T.to_csv(out, index=False, float_format="%.4f")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(f"parametros: M={M} K={K} LMIN={LMIN} GAP={GAP} EPS={EPS}; series candidatas={len(T)}")
print(T.groupby(["classe", "estrato"]).size().to_string())
cols = ["classe", "serie", "n", "inicio", "fim", "trechos", "max_sobre_min", "estrato", "w_corte_unico_medio", "dias_indefinidos_pct", "dias_no_min_ou_abaixo_pct", "w_movel_mediana", "w_movel_p90", "w_movel_p99"]
print(T[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
ent = T[T["estrato"].isin(["livre", "atrelada"])]
print("\nresumo das que entram, por classe e estrato (mediana entre series):")
print(ent.groupby(["classe", "estrato"])[["n", "dobras", "w_corte_unico_medio", "dias_indefinidos_pct", "w_movel_mediana", "w_movel_p99"]].median().to_string(float_format=lambda v: f"{v:.3f}"))
print("total de dobras (ajustes por semente e variante):", int(ent["dobras"].sum()))
