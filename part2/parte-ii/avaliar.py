"""Avaliacao da Parte II: metricas e testes das secoes 5, 6 e 7 e tabelas T-A a T-E da secao 8.

Le as previsoes de `saida/previsoes/` (ou `saida-fumaca/`) e escreve JSON + CSV em `<saida>/resultados/`.
Os arquivos de resultado nao trazem preco por dia: so metricas por serie, por dobra agregada, por par.
Uso: python avaliar.py [--fumaca] [--reps 2000]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import series as S  # noqa: E402

RAIZ = Path(__file__).resolve().parent
NOMES = ["RW", "DR", "AR", "ETS", "TH", "NL", "LN", "LR"]
REDES = ["LN", "LR"]
EXPANSIVA = ["RW", "DR", "AR", "NL"]
EPS = 0.01
SEMENTE = 20261115  # semente da reamostragem estacionaria (secao 7)
BLOCO, REPS = 21, 2000
# Valores da Parte I usados em P5 (secao 6) e suas datas de teste.
B_I, S_I = -0.0732, -4.4425
P5_INI, P5_FIM = "2019-04-30", "2021-07-06"
MAXREL = 1e-12


# ---------------------------------------------------------------- leitura
def ler_unidade(arq: Path) -> dict:
    """Une as dobras de um arquivo de previsao em vetores por dia; exige arquivo completo."""
    linhas = arq.read_text(encoding="utf-8").strip().split("\n")
    cab = json.loads(linhas[0])
    ds = [json.loads(t) for t in linhas[1:]]
    if len(ds) != cab["dobras"]:
        raise SystemExit(f"{arq}: incompleto ({len(ds)} de {cab['dobras']} dobras)")
    rep = lambda k: np.concatenate([np.full(d["h"], d[k]) for d in ds])
    return {"p": np.concatenate([d["p"] for d in ds]), "f": np.concatenate([d["f"] for d in ds]).astype(bool),
            "mj": rep("mj"), "Mj": rep("Mj"), "Qj": rep("Qj"), "dobras_falha": sum(any(d["f"]) for d in ds)}


def carregar_previsoes(serie: S.Serie, pasta: Path, nomes) -> dict:
    """Previsoes por previsor: classicos de um arquivo; redes = mediana das sementes por dia (+ faixa entre sementes)."""
    out = {}
    for nome in nomes:
        if nome in REDES:
            arqs = sorted(pasta.glob(f"{nome}_s*.jsonl"))
            us = [ler_unidade(a) for a in arqs]
            P = np.vstack([u["p"] for u in us])  # AMBIGUO: mediana das sementes com as previsoes ja trocadas pelo RW nos dias de falha (nao se descartam sementes falhas)
            out[nome] = {"p": np.median(P, axis=0), "n_sementes": len(us), "faixa": np.nan,
                         "falhas_dias": sum(int(u["f"].sum()) for u in us), "falhas_dobras": sum(u["dobras_falha"] for u in us),
                         "mj": us[0]["mj"], "Mj": us[0]["Mj"], "Qj": us[0]["Qj"], "P": P}
        else:
            u = ler_unidade(pasta / f"{nome}.jsonl")
            out[nome] = {"p": u["p"], "n_sementes": 0, "faixa": np.nan, "falhas_dias": int(u["f"].sum()),
                         "falhas_dobras": u["dobras_falha"], "mj": u["mj"], "Mj": u["Mj"], "Qj": u["Qj"]}
    return out


def contexto(serie: S.Serie, pasta: Path, nomes) -> dict:
    """Tudo de uma serie: precos dos dias previstos, janela por dia e previsoes."""
    pr = carregar_previsoes(serie, pasta, nomes)
    ref = pr["RW"]
    y = serie.X[S.M:, -1]
    if len(y) != len(ref["p"]):
        raise SystemExit(f"{serie.nome}: {len(ref['p'])} previsoes para {len(y)} dias")
    return {"serie": serie, "y": y, "yprev": serie.X[S.M - 1:-1, -1], "datas": serie.datas[S.M:], "mj": ref["mj"], "Mj": ref["Mj"],
            "Qj": ref["Qj"], "pr": pr}


# ---------------------------------------------------------------- secao 5: grandezas
def definido(y, mj, Mj):
    """Dia definido: (y - m)/(M - m) > 0,01 (e janela nao degenerada)."""
    amp = np.where(Mj > mj, Mj - mj, np.nan)
    return np.nan_to_num((y - mj) / amp, nan=-1.0) > EPS


def metricas(y, p, mj, Mj, yprev) -> dict:
    """MAPE, MAPE^n (dias definidos e sensibilidade y != m), rho, S, B, w minimo e maximo."""
    e = np.abs(y - p) / y
    de = definido(y, mj, Mj)
    w = y / np.abs(y - mj)  # w = y/(y-m) nos dias definidos (y > m); |.| so afeta a sensibilidade
    ne = y != mj
    f = lambda m_: float(np.mean(m_)) if m_.size else np.nan
    mape_d, mapen_d = f(e[de]), f((w * e)[de])
    mape_s, mapen_s = f(e[ne]), f((w * e)[ne])
    mae_rw = np.mean(np.abs(y - yprev))
    return {"n_dias": len(y), "n_definidos": int(de.sum()), "dias_indefinidos_pct": float(100 * (1 - de.mean())),
            "mape": f(e), "mape_def": mape_d, "mape_n_def": mapen_d, "rho": mapen_d / mape_d if mape_d > 0 else np.nan,
            "mape_n_sens": mapen_s, "rho_sens": mapen_s / mape_s if mape_s > 0 else np.nan,
            "w_min": float(w[de].min()) if de.any() else np.nan, "w_max": float(w[de].max()) if de.any() else np.nan,
            "S": float(1 - np.mean(np.abs(y - p)) / mae_rw) if mae_rw > 0 else np.nan, "B": float(np.mean((p - y) / y))}


def discorda(R, F) -> bool:
    """Condicao de discordancia: R no intervalo aberto entre min(1,F) e max(1,F)."""
    return bool(min(1.0, F) < R < max(1.0, F))


def empate(R, F) -> bool:
    """R = 1 ou R = F (com tolerancia de ponto flutuante)."""
    return abs(R - 1) <= MAXREL * max(1.0, abs(R)) or abs(R - F) <= MAXREL * max(1.0, abs(R), abs(F))


# ---------------------------------------------------------------- secao 7: testes
def lrv_nw(d, L) -> float:
    """Variancia de longo prazo de Newey e West (Bartlett), centrada, divisor n."""
    n = len(d)
    e = d - d.mean()
    v = float(e @ e) / n
    for l in range(1, L + 1):
        v += 2 * (1 - l / (L + 1)) * float(e[l:] @ e[:-l]) / n
    return v


def defasagem(n) -> int:
    """L = piso de 4 (n/100)^(2/9)."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def teste_principal(d) -> dict:
    """Incondicional de acuracia: t = dbar/sqrt(V/n), normal bilateral; robustez HLN com t de Student (n-1)."""
    d = np.asarray(d, float)
    n = len(d)
    if np.all(d == 0):  # AMBIGUO: "coincide em todos os dias" = diferenca de perda exatamente nula, sem tolerancia
        return {"status": "identico_ao_ingenuo", "n": n}
    L = defasagem(n)
    V = lrv_nw(d, L)
    if not V > 0:
        return {"status": "variancia_nula", "n": n, "L": L, "dbar": float(d.mean())}
    t = float(d.mean() / np.sqrt(V / n))
    th = t * np.sqrt((n - 1) / n)
    return {"status": "ok", "n": n, "L": L, "dbar": float(d.mean()), "t": t, "p": float(2 * stats.norm.sf(abs(t))),
            "t_hln": float(th), "p_hln": float(2 * stats.t.sf(abs(th), n - 1))}


def teste_gw_condicional(d) -> dict:
    """Giacomini-White condicional, h = 1, h_t = (1, d_t): (n-1) Zbar' Omega^-1 Zbar, qui-quadrado 2."""
    d = np.asarray(d, float)
    if np.all(d == 0):
        return {"status": "identico_ao_ingenuo"}
    Z = np.column_stack([d[1:], d[:-1] * d[1:]])
    zb = Z.mean(0)
    om = Z.T @ Z / len(Z)  # nao centrada
    try:
        est = float(len(Z) * zb @ np.linalg.solve(om, zb))
    except np.linalg.LinAlgError:
        return {"status": "singular"}
    return {"status": "ok", "gw_estat": est, "gw_p": float(stats.chi2.sf(est, 2))}


def clark_west(y, p_rw, p_m) -> dict:
    """Clark-West, perda quadratica em preco, variancia de Newey e West, unilateral a 5% (rejeita se t > 1,645)."""
    f = (y - p_rw) ** 2 - ((y - p_m) ** 2 - (p_rw - p_m) ** 2)
    if np.all(f == 0):
        return {"status": "identico_ao_ingenuo"}
    n = len(f)
    V = lrv_nw(f, defasagem(n))
    if not V > 0:
        return {"status": "variancia_nula"}
    t = float(f.mean() / np.sqrt(V / n))
    return {"status": "ok", "cw_t": t, "cw_p": float(stats.norm.sf(t)), "cw_rejeita_5pct": bool(t > stats.norm.isf(0.05))}


def holm(p) -> np.ndarray:
    """P-valores ajustados de Holm sobre len(p) hipoteses; NaN conta como 1 (teste inexistente nao rejeita)."""
    p = np.where(np.isnan(p), 1.0, p)
    m = len(p)
    adj, corr = np.empty(m), 0.0
    for r, i in enumerate(np.argsort(p)):
        corr = max(corr, (m - r) * p[i])
        adj[i] = min(1.0, corr)
    return adj


def spearman(a, b) -> float:
    """Spearman ignorando pares com NaN; NaN se menos de 3 pares ou constante."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return float(stats.spearmanr(a[ok], b[ok])[0])


def idx_estacionario(N, bloco, rng) -> np.ndarray:
    """Indices da reamostragem estacionaria de Politis e Romano (blocos geometricos, media `bloco`, circular)."""
    pos = np.arange(N)
    novo = rng.random(N) < 1.0 / bloco
    novo[0] = True
    ini = np.maximum.accumulate(np.where(novo, pos, 0))
    return (rng.integers(0, N, N)[ini] + pos - ini) % N


# ---------------------------------------------------------------- tabelas por serie
def q_perda(c, nome):
    """Erro escalado q_t = |y - yhat|/Q_j."""
    return np.abs(c["y"] - c["pr"][nome]["p"]) / c["Qj"]


def linhas_metricas(c) -> list[dict]:
    """T-B: uma linha por previsor."""
    s, out = c["serie"], []
    for nome, r in c["pr"].items():
        m = metricas(c["y"], r["p"], c["mj"], c["Mj"], c["yprev"])
        out.append({"id": s.id, "classe": s.classe, "serie": s.nome, "estrato": s.estrato, "previsor": nome, **m,
                    "falhas_dias": r["falhas_dias"], "falhas_dobras": r["falhas_dobras"], "n_sementes": r["n_sementes"],
                    "faixa_sementes_media": float(np.mean((r["P"].max(0) - r["P"].min(0)) / c["y"])) if nome in REDES else np.nan,
                    "identico_rw": bool(np.all(r["p"] == c["pr"]["RW"]["p"]))})
    return out


def linhas_testes(c) -> list[dict]:
    """Testes de cada previsor contra o RW: principal, HLN, GW condicional e (so AR) Clark-West."""
    s, out = c["serie"], []
    qrw = q_perda(c, "RW")
    for nome in c["pr"]:
        if nome == "RW":
            continue
        d = q_perda(c, nome) - qrw
        r = {"id": s.id, "classe": s.classe, "serie": s.nome, "previsor": nome, "rotulo_principal": "principal", "rotulo_gw": "secundario"}
        r.update(teste_principal(d))
        g = teste_gw_condicional(d)
        r.update({k: v for k, v in g.items() if k != "status"})
        r["status_gw"] = g["status"]
        if nome == "AR":  # AMBIGUO: Holm nao e aplicado ao Clark-West (o protocolo so manda Holm "por previsor" sem dizer sobre qual teste); sai o p bruto e a rejeicao unilateral a 5%.
            cw = clark_west(c["y"], c["yprev"], c["pr"]["AR"]["p"])
            r.update({k: v for k, v in cw.items() if k != "status"})
            r["status_cw"] = cw["status"]
        out.append(r)
    return out


def adicionar_holm(T: pd.DataFrame, col="p") -> pd.DataFrame:
    """Holm por previsor sobre todas as series (m = numero de series; identicas ao ingenuo entram com p = 1)."""
    # AMBIGUO: "Holm sobre as 56": m = numero total de series, inclusive as sem teste (idêntico ao ingenuo), que contam como p = 1.
    T = T.copy()
    T["p_holm"] = np.nan
    for _, g in T.groupby("previsor"):
        T.loc[g.index, "p_holm"] = holm(g[col].to_numpy(float))
    T["rejeita_a_favor_5pct"] = (T["p_holm"] < 0.05) & (T["dbar"] < 0)
    return T


def sensibilidade_corte_unico(s: S.Serie, ano=None) -> float:
    """Fator w medio em corte unico 70/30 (so precos); com `ano`, o trecho comeca em 1 de janeiro desse ano."""
    y = s.y_trecho if ano is None else s.y_trecho[np.asarray(s.datas_trecho >= f"{ano}-01-01")]
    if len(y) < 50:
        return np.nan
    m = y[:int(len(y) * 0.7)].min()
    te = y[int(len(y) * 0.7):]
    te = te[te > m]
    return float(np.mean(te / (te - m))) if te.size else np.nan


def tabela_TA(cs) -> pd.DataFrame:
    """T-A: serie, periodo, w so com precos, dias indefinidos."""
    rows = []
    for c in cs:
        s = c["serie"]
        de = definido(c["y"], c["mj"], c["Mj"])
        w = (c["y"] / (c["y"] - c["mj"]))[de]
        rows.append({"id": s.id, "classe": s.classe, "serie": s.nome, "estrato": s.estrato, "inicio_trecho": str(s.datas_trecho[0].date()),
                     "inicio_dias_previstos": str(c["datas"][0].date()), "fim": str(c["datas"][-1].date()),
                     "n_dias": len(c["y"]), "dobras": len(S.grade(len(s.X))), "dias_indefinidos_n": int((~de).sum()),
                     "dias_indefinidos_pct": float(100 * (~de).mean()), "w_mediana_calc": float(np.median(w)) if w.size else np.nan,
                     "w_mediana_T-A": s.w_mediana_ta, "w_medio": float(w.mean()) if w.size else np.nan,
                     "w_p90": float(np.percentile(w, 90)) if w.size else np.nan, "w_p99": float(np.percentile(w, 99)) if w.size else np.nan,
                     "w_corte_unico": sensibilidade_corte_unico(s), "w_corte_unico_1999": sensibilidade_corte_unico(s, 1999),
                     "w_corte_unico_2009": sensibilidade_corte_unico(s, 2009), "w_corte_unico_2014": sensibilidade_corte_unico(s, 2014)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- pares (C2, T-D)
def pares(TB: pd.DataFrame, cs) -> tuple[pd.DataFrame, dict]:
    """Classifica todos os pares de series, por previsor, pela condicao de discordancia (C2) e lista os discordantes (T-D)."""
    per = {c["serie"].id: (str(c["datas"][0].date()), str(c["datas"][-1].date())) for c in cs}
    disc, n_par, n_emp, n_fora = [], 0, 0, 0
    for nome, g in TB.groupby("previsor"):
        g = g.set_index("id")
        for a, b in itertools.combinations(g.index, 2):
            A, B = g.loc[a], g.loc[b]
            R, F = A.mape_def / B.mape_def, B.rho / A.rho
            if not (np.isfinite(R) and np.isfinite(F)):
                continue
            n_par += 1
            if empate(R, F):
                n_emp += 1
                continue
            direto = np.sign(A.mape_def - B.mape_def) != np.sign(A.mape_n_def - B.mape_n_def)
            f = discorda(R, F)
            n_fora += int(f != direto)
            if f:
                disc.append({"previsor": nome, "serie_A": A.serie, "serie_B": B.serie, "classe_A": A.classe, "classe_B": B.classe, "R": R, "F": F,
                             "periodo_A": " a ".join(per[a]), "periodo_B": " a ".join(per[b]), "rotulo": "secundario"})
    return pd.DataFrame(disc), {"pares_classificados": n_par, "empates": n_emp, "fora_da_condicao": n_fora}


# ---------------------------------------------------------------- bootstrap de C1 e C3
def bootstrap_spearman(cs, reps, seed=SEMENTE) -> dict:
    """Intervalos percentil de 95% dos Spearman de C1 e C3: reamostragem estacionaria (bloco medio 21) das DATAS, a mesma para todas as series."""
    # AMBIGUO: "aplicada as datas" com series de periodos diferentes: reamostra-se o calendario uniao dos dias previstos; cada serie
    # recebe como peso o numero de vezes que cada um dos seus dias foi sorteado (dia nao sorteado pesa 0). w e as razoes sao
    # recalculados com esses pesos; a mediana de w e a mediana ponderada.
    cal = np.sort(np.unique(np.concatenate([c["datas"].values for c in cs])))
    N, rng = len(cal), np.random.default_rng(seed)
    pre = []
    for c in cs:
        de = definido(c["y"], c["mj"], c["Mj"])
        w = (c["y"] / np.abs(c["y"] - c["mj"]))
        eln = np.abs(c["y"] - c["pr"]["LN"]["p"]) / c["y"]
        erw = np.abs(c["y"] - c["pr"]["RW"]["p"]) / c["y"]
        ordem = np.argsort(w[de])
        pre.append({"pos": np.searchsorted(cal, c["datas"].values), "de": de, "we": (w * eln)[de], "e": eln[de], "eln": eln, "erw": erw,
                    "ws": w[de][ordem], "ordem": ordem, "livre": c["serie"].estrato == "livre", "classe": c["serie"].classe})
    wta = np.array([c["serie"].w_mediana_ta for c in cs])
    classes = sorted({p["classe"] for p in pre})
    c1, c3 = [], {k: [] for k in classes}
    for _ in range(reps):
        cnt = np.bincount(idx_estacionario(N, BLOCO, rng), minlength=N)
        rho, mln, mrw = [], [], []
        for p in pre:
            wgt = cnt[p["pos"]].astype(float)
            wd = wgt[p["de"]]
            rho.append((wd @ p["we"]) / (wd @ p["e"]) if wd @ p["e"] > 0 else np.nan)
            mln.append((wgt @ p["eln"]) / wgt.sum() if wgt.sum() > 0 else np.nan)
            mrw.append((wgt @ p["erw"]) / wgt.sum() if wgt.sum() > 0 else np.nan)
        rho, mln, mrw = map(np.array, (rho, mln, mrw))
        # C1 compara rho com a mediana de w calculada so com precos (coluna da T-A); nas replicas, a mediana ponderada
        medw = []
        for p in pre:
            cs_ = np.cumsum(cnt[p["pos"]][p["de"]][p["ordem"]])
            medw.append(p["ws"][np.searchsorted(cs_, 0.5 * cs_[-1])] if cs_.size and cs_[-1] > 0 else np.nan)
        livre = np.array([p["livre"] for p in pre])
        c1.append(spearman(rho[livre], np.array(medw)[livre]))
        for k in classes:
            m = np.array([p["classe"] == k for p in pre])
            c3[k].append(spearman(mln[m], mrw[m]))
    ic = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] if np.isfinite(v).any() else [np.nan, np.nan]
    return {"C1": ic(c1), "C3": {k: ic(v) for k, v in c3.items()}, "reps": reps, "semente": seed, "bloco_medio": BLOCO, "dias_calendario": N}


# ---------------------------------------------------------------- vereditos
def veredito_c1(cs, TB, ic) -> dict:
    """C1: Spearman entre rho de LN e a mediana de w (T-A), series do estrato livre."""
    ln = TB[(TB.previsor == "LN") & (TB.estrato == "livre")].set_index("id")
    nomes = list(ln.index)
    w = np.array([next(c["serie"].w_mediana_ta for c in cs if c["serie"].id == n) for n in nomes])
    r = spearman(ln["rho"].to_numpy(), w)
    v = "inconclusivo" if not np.isfinite(r) else "confirma" if r >= 0.90 else "refuta" if r < 0.70 else "inconclusivo"
    return {"afirmacao": "C1", "n_series": len(nomes), "spearman": r, "ic95_estacionario": ic, "veredito": v}


def veredito_c3(TB, ic) -> dict:
    """C3: Spearman, por classe, entre MAPE em preco de LN e do RW."""
    # AMBIGUO: "series de uma classe" = todas as series da classe que entram (livres e atreladas), MAPE sobre todos os dias.
    r = {}
    for k, g in TB[TB.previsor.isin(["LN", "RW"])].groupby("classe"):
        w = g.pivot(index="id", columns="previsor", values="mape")
        r[k] = spearman(w["LN"].to_numpy(), w["RW"].to_numpy())
    vals = np.array(list(r.values()))
    v = "inconclusivo" if not np.isfinite(vals).all() else "confirma" if (vals >= 0.80).all() else "refuta" if (vals < 0.50).any() else "inconclusivo"
    return {"afirmacao": "C3", "spearman_por_classe": r, "ic95_estacionario": ic, "veredito": v}


def veredito_p4(TB, TT) -> dict:
    """P4: LN nao ganha do ingenuo em nenhuma serie (S <= 0 em todas) / refuta se alguma tem S > 0 e rejeicao a favor (Holm, 5%)."""
    s = TB[TB.previsor == "LN"].set_index("id")["S"]
    # AMBIGUO: "ao menos uma serie com S > 0 e rejeicao a favor": uma MESMA serie com S > 0 E rejeicao (Holm sobre as series, 5%, dbar < 0).
    rej = TT[(TT.previsor == "LN") & TT["rejeita_a_favor_5pct"] & (TT.id.map(s) > 0)]
    v = "refuta" if len(rej) else "confirma" if (s <= 0).all() else "inconclusivo"
    return {"afirmacao": "P4", "n_series": len(s), "series_com_S_positivo": int((s > 0).sum()), "series_rejeitadas_a_favor": list(rej.id), "veredito": v}


def veredito_p5(cs) -> dict:
    """P5: no BTC/USD, nos dias de teste da Parte I que existem na Parte II: |B| < 0,0366 e S > -4,4425 (LN)."""
    c = next((c for c in cs if c["serie"].id == "cripto:BTC/USD"), None)
    if c is None:
        return {"afirmacao": "P5", "veredito": "inconclusivo", "motivo": "serie BTC/USD ausente"}
    m = np.asarray((c["datas"] >= P5_INI) & (c["datas"] <= P5_FIM))
    if m.sum() < 2:
        return {"afirmacao": "P5", "veredito": "inconclusivo", "motivo": "sem dias em comum com a Parte I", "n_dias": int(m.sum())}
    r = metricas(c["y"][m], c["pr"]["LN"]["p"][m], c["mj"][m], c["Mj"][m], c["yprev"][m])
    ok_b, ok_s = abs(r["B"]) < abs(B_I) / 2, r["S"] > S_I
    return {"afirmacao": "P5", "n_dias": int(m.sum()), "B": r["B"], "S": r["S"], "limite_B": abs(B_I) / 2, "limite_S": S_I,
            "B_confere": bool(ok_b), "S_confere": bool(ok_s), "veredito": "confirma" if ok_b and ok_s else "refuta"}


# ---------------------------------------------------------------- exploratorio e secundarios
def tabela_TE(cs) -> pd.DataFrame:
    """T-E (exploratorio): mediana entre series de S, rho e MAPE, por classe, estrato e terco do periodo (terços por numero de dias)."""
    # AMBIGUO: "terços do período": dividem-se os dias previstos de cada serie em tres blocos contiguos de igual numero de dias.
    rows = []
    for c in cs:
        s, n = c["serie"], len(c["y"])
        for t, (i, j) in enumerate([(0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)], 1):
            for nome, r in c["pr"].items():
                m = metricas(c["y"][i:j], r["p"][i:j], c["mj"][i:j], c["Mj"][i:j], c["yprev"][i:j])
                rows.append({"classe": s.classe, "estrato": s.estrato, "previsor": nome, "terco": t, "S": m["S"], "rho": m["rho"], "mape": m["mape"]})
    D = pd.DataFrame(rows)
    out = []
    for chave, nome_ in (("classe", "classe"), ("estrato", "estrato")):
        g = D.groupby([chave, "previsor", "terco"])[["S", "rho", "mape"]].agg(["median", "count"])
        g.columns = ["S_mediana", "n_series", "rho_mediana", "_n2", "mape_mediana", "_n3"]
        g = g.drop(columns=["_n2", "_n3"]).reset_index().rename(columns={chave: "grupo"})
        g.insert(0, "agrupado_por", nome_)
        out.append(g)
    T = pd.concat(out, ignore_index=True)
    T["rotulo"] = "exploratorio"
    return T


def teste_classe(cs) -> pd.DataFrame:
    """Exploratorio: teste principal sobre a media de d entre as series da classe em cada dia."""
    rows = []
    for k in sorted({c["serie"].classe for c in cs}):
        for nome in NOMES[1:]:
            ds = [pd.Series(q_perda(c, nome) - q_perda(c, "RW"), index=c["datas"]) for c in cs if c["serie"].classe == k]
            d = pd.concat(ds, axis=1).mean(axis=1).sort_index().to_numpy()
            rows.append({"classe": k, "previsor": nome, "n_series": len(ds), **teste_principal(d), "rotulo": "exploratorio"})
    return pd.DataFrame(rows)


def conjunto_confianca(cs, reps) -> pd.DataFrame:
    """Conjunto de confianca de modelos (arch, estatistica R, 10%, estacionaria bloco 21), perda q, por serie (secundario)."""
    from arch.bootstrap import MCS
    rows = []
    for c in cs:
        L = pd.DataFrame({n: q_perda(c, n) for n in NOMES})
        dup = {n: next(m for m in NOMES if np.array_equal(L[m], L[n])) for n in NOMES}  # coluna igual a uma anterior
        U = L[[n for n in NOMES if dup[n] == n]]
        if U.shape[1] < 2:
            inc, pv = list(U.columns), {U.columns[0]: 1.0}
        else:
            # AMBIGUO: o protocolo nao da semente do conjunto de confianca; usa-se a mesma da reamostragem, 20261115.
            m = MCS(U, size=0.10, reps=reps, block_size=BLOCO, method="R", bootstrap="stationary", seed=SEMENTE)
            m.compute()
            inc, pv = list(m.included), m.pvalues["Pvalue"].to_dict()
        for n in NOMES:
            rows.append({"id": c["serie"].id, "classe": c["serie"].classe, "serie": c["serie"].nome, "previsor": n, "no_conjunto_10pct": dup[n] in inc,
                         "pvalor_mcs": pv.get(dup[n], np.nan), "colunas_identicas_a": dup[n], "rotulo": "secundario"})
    return pd.DataFrame(rows)


def expansiva(series, pasta: Path) -> pd.DataFrame:
    """Sensibilidade de janela expansiva: so RW, DR, AR, NL; so o teste principal (fora do alcance do teorema de GW)."""
    rows = []
    for s in series:
        c = contexto(s, pasta / s.pasta, EXPANSIVA)
        # AMBIGUO: Q_j da perda escalada = media de |variacao| na janela de treino do ESQUEMA (aqui u[0:b]); nao a da janela movel.
        qrw = q_perda(c, "RW")
        for nome in EXPANSIVA[1:]:
            rows.append({"id": s.id, "classe": s.classe, "serie": s.nome, "previsor": nome, **teste_principal(q_perda(c, nome) - qrw)})
    T = adicionar_holm(pd.DataFrame(rows))
    T["rotulo"] = "sensibilidade_expansiva_fora_do_alcance_de_GW"
    return T


# ---------------------------------------------------------------- saida
def salvar(df: pd.DataFrame, pasta: Path, nome: str) -> None:
    """Grava CSV e JSON (NaN vira null)."""
    df.to_csv(pasta / f"{nome}.csv", index=False, float_format="%.10g")
    (pasta / f"{nome}.json").write_text(df.to_json(orient="records", force_ascii=False, indent=1), encoding="utf-8")


def principal(fumaca: bool, reps: int) -> Path:
    """Roda a avaliacao completa e devolve a pasta de resultados."""
    saida = RAIZ / ("saida-fumaca" if fumaca else "saida")
    res = saida / "resultados"
    res.mkdir(parents=True, exist_ok=True)
    series = S.carregar(fumaca)
    cs = [contexto(s, saida / "previsoes" / s.pasta, NOMES) for s in series]
    TA = tabela_TA(cs)
    TB = pd.DataFrame([r for c in cs for r in linhas_metricas(c)])
    TT = adicionar_holm(pd.DataFrame([r for c in cs for r in linhas_testes(c)]))
    TD, c2 = pares(TB, cs)
    ic = bootstrap_spearman(cs, reps)
    c1, c3, p4, p5 = veredito_c1(cs, TB, ic["C1"]), veredito_c3(TB, ic["C3"]), veredito_p4(TB, TT), veredito_p5(cs)
    c2v = {"afirmacao": "C2", **c2, "veredito": "confirma" if c2["fora_da_condicao"] == 0 else "refuta (erro de codigo)"}
    p6 = {"afirmacao": "P6", "dias_indefinidos_pct_mediana": float(TA["dias_indefinidos_pct"].median()),
          "dias_indefinidos_pct_max": float(TA["dias_indefinidos_pct"].max()), "veredito": "relatada, nao testada"}
    TC = pd.DataFrame([{"afirmacao": v["afirmacao"], "veredito": v["veredito"], "detalhe": json.dumps(v, default=float, ensure_ascii=False)} for v in (c1, c2v, c3, p4, p5, p6)])
    salvar(TA, res, "T-A")
    salvar(TB, res, "T-B-metricas")
    salvar(TT, res, "T-B-testes")
    salvar(TC, res, "T-C")
    salvar(TD, res, "T-D") if len(TD) else salvar(pd.DataFrame(columns=["previsor", "serie_A", "serie_B"]), res, "T-D")
    salvar(tabela_TE(cs), res, "T-E")
    salvar(teste_classe(cs), res, "exploratorio-teste-medio-por-classe")
    salvar(conjunto_confianca(cs, reps), res, "secundario-MCS")
    if (saida / "previsoes-expansiva").exists():
        salvar(expansiva(series, saida / "previsoes-expansiva"), res, "sensibilidade-expansiva")
    (res / "intervalos-bootstrap.json").write_text(json.dumps(ic, indent=1), encoding="utf-8")
    print("vereditos:", {v["afirmacao"]: v["veredito"] for v in (c1, c2v, c3, p4, p5, p6)})
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fumaca", action="store_true")
    ap.add_argument("--reps", type=int, default=REPS)
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    print("resultados em", principal(a.fumaca, a.reps))
