"""Series da Parte II: carga das 56 series, serie util (secao 3) e grade de dobras.

Nao importa `tabela_TA.py` (e um roteiro que regrava a T-A); copia a sua logica de leitura.
Modo fumaca: passeios aleatorios simulados (semente 7) no lugar dos dados reais.
"""
import io
import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
PARTE_I = RAIZ.parent
DADOS = PARTE_I / "dados-parte-ii"
TA_CSV = DADOS / "T-A-m500-k21-lmin1500.csv"
sys.path.insert(0, str(PARTE_I / "repo" / "scripts"))
from pipeline import FEATURES, TARGET, add_features  # noqa: E402

M, K, GAP, AQ, EPS = 500, 21, 10, 20, 0.01  # janela, reajuste, intervalo maximo, linhas sem atributo, limiar do dia indefinido
COLUNAS = FEATURES + [TARGET]  # 8 colunas: o Close e a ultima


@dataclass
class Serie:
    classe: str
    nome: str
    estrato: str
    datas_trecho: pd.DatetimeIndex  # trecho inteiro (inclui as 20 primeiras linhas)
    y_trecho: np.ndarray
    X: np.ndarray  # serie util: (n_u, 8), FEATURES + Close
    datas: pd.DatetimeIndex  # datas da serie util
    w_mediana_ta: float  # w_movel_mediana da T-A (real) ou da formula da T-A (fumaca)
    dobras_ta: int | None  # coluna `dobras` da T-A (None na fumaca)

    @property
    def id(self) -> str:
        """Identificador unico: o nome sozinho repete (EUR/BRL esta no BCB e no BCE)."""
        return f"{self.classe}:{self.nome}"

    @property
    def pasta(self) -> str:
        """Nome de pasta da serie."""
        return f"{self.classe}__{self.nome.replace('/', '_')}"


def maior_trecho(s: pd.Series, gap: int = GAP) -> pd.Series:
    """Maior trecho contiguo de valores positivos, sem intervalo > gap dias (regra 1 da secao 2)."""
    s = s[~s.index.duplicated()].sort_index()
    s = s[s > 0]
    d = s.index.to_series().diff().dt.days.fillna(1).to_numpy()
    cortes = np.flatnonzero(d > gap)
    ini = np.concatenate([[0], cortes])
    fim = np.concatenate([cortes, [len(s)]])
    j = int(np.argmax(fim - ini))
    return s.iloc[ini[j]:fim[j]]


def fontes_brutas() -> list[tuple[str, str, pd.Series]]:
    """As tres fontes cruas, na mesma ordem e com os mesmos nomes de `tabela_TA.py`."""
    out = []
    for f in sorted((DADOS / "bcb-ptax").glob("???.json")):
        r = pd.DataFrame(json.load(open(f)))
        s = pd.Series(r["cotacaoVenda"].to_numpy(float), index=pd.to_datetime(r["dataHoraCotacao"].str[:10]))
        out.append(("cambio-BCB", f.stem + "/BRL", s))
    e = pd.read_csv(DADOS / "bce" / "eurofxref-hist.csv", na_values=["N/A"]).dropna(axis=1, how="all")
    e["Date"] = pd.to_datetime(e["Date"])
    e = e.sort_values("Date").set_index("Date")
    for c in e.columns:
        out.append(("cambio-BCE", "EUR/" + c, pd.to_numeric(e[c], errors="coerce").dropna()))
    z = zipfile.ZipFile(DADOS / "cripto-kaggle" / "cryptocurrencypricehistory-v3.zip")
    for n in sorted(z.namelist()):
        r = pd.read_csv(io.BytesIO(z.read(n)))
        out.append(("cripto", r["Symbol"].iloc[0] + "/USD", pd.Series(r["Close"].to_numpy(float), index=pd.to_datetime(r["Date"].str[:10]))))
    return out


def matriz_util(y: np.ndarray) -> np.ndarray:
    """Atributos de `add_features` no trecho inteiro; RSI 0/0 = 50; descarta as AQ primeiras linhas.

    Devolve (n - AQ, 8) com as colunas FEATURES + Close. A regra do 50 nao edita pipeline.py.
    """
    df = add_features(pd.DataFrame({TARGET: np.asarray(y, float)}))
    zero14 = (df[TARGET].diff().abs().rolling(14).max() == 0).to_numpy()  # 14 variacoes nulas: ganho = perda = 0
    nan_rsi = df["RSI_14"].isna().to_numpy().copy()
    nan_rsi[:AQ] = False  # aquecimento: sai com as AQ linhas
    if (nan_rsi & ~zero14).any():
        raise RuntimeError("RSI NaN fora do caso 0/0")
    df.loc[nan_rsi, "RSI_14"] = 50.0
    X = df[COLUNAS].iloc[AQ:].to_numpy(float)
    if not np.isfinite(X).all():
        raise RuntimeError("serie util com valor nao finito")
    return X


def grade(n_u: int, m: int = M, k: int = K) -> list[tuple[int, int]]:
    """Dobras (b_j, h_j): b_j = m + k*j; a ultima prevê os dias que restarem (1 a k)."""
    return [(b, min(k, n_u - b)) for b in range(m, n_u, k)]


def montar(classe, nome, estrato, t: pd.Series, w_ta, dobras_ta) -> Serie:
    X = matriz_util(t.to_numpy(float))
    return Serie(classe, nome, estrato, t.index, t.to_numpy(float), X, t.index[AQ:], w_ta, dobras_ta)


def carregar_reais() -> list[Serie]:
    """As 56 series de estrato livre/atrelada da T-A; aborta se n, inicio, fim ou dobras nao baterem."""
    ta = pd.read_csv(TA_CSV)
    ta = ta[ta["estrato"].isin(["livre", "atrelada"])]
    brutas = {(c, n): s for c, n, s in fontes_brutas()}
    out = []
    for r in ta.itertuples():
        t = maior_trecho(brutas[(r.classe, r.serie)])
        t = t.loc[r.inicio:r.fim]
        if len(t) != int(r.n) or str(t.index[0].date()) != r.inicio or str(t.index[-1].date()) != r.fim:
            raise SystemExit(f"{r.serie}: trecho nao bate com a T-A (n={len(t)} vs {r.n})")
        s = montar(r.classe, r.serie, r.estrato, t, float(r.w_movel_mediana), int(r.dobras))
        if len(grade(len(s.X))) != s.dobras_ta:
            raise SystemExit(f"{r.serie}: {len(grade(len(s.X)))} dobras, T-A diz {s.dobras_ta}")
        out.append(s)
    return out


def w_mediana_formula(X: np.ndarray) -> float:
    """Mediana de w = y/(y - m_j) nos dias definidos, pela formula da T-A (so precos)."""
    y = X[:, -1]
    w = []
    for b, h in grade(len(y)):
        tr = y[b - M:b]
        mk, Mk = tr.min(), tr.max()
        te = y[b:b + h]
        bom = (te - mk) / (Mk - mk) > EPS
        w.extend((te[bom] / (te[bom] - mk)).tolist())
    return float(np.median(w))


def carregar_fumaca(n_obs: int = 900) -> list[Serie]:
    """Nove passeios aleatorios simulados (semente 7): 3 por classe; a primeira cripto e o 'BTC/USD'."""
    rng = np.random.default_rng(7)
    out = []
    specs = [("cripto", "BTC/USD", "D", "2019-01-01"), ("cripto", "SIMC1/USD", "D", "2018-06-01"), ("cripto", "SIMC2/USD", "D", "2018-03-01"),
             ("cambio-BCB", "SIMB1/BRL", "B", "2017-01-02"), ("cambio-BCB", "SIMB2/BRL", "B", "2016-05-02"), ("cambio-BCB", "SIMB3/BRL", "B", "2017-09-01"),
             ("cambio-BCE", "EUR/SIME1", "B", "2017-02-01"), ("cambio-BCE", "EUR/SIME2", "B", "2016-11-01"), ("cambio-BCE", "EUR/SIME3", "B", "2017-03-01")]
    for i, (classe, nome, freq, ini) in enumerate(specs):
        y = (50 + 20 * i) * np.exp(np.cumsum((0.004 + 0.003 * i) * rng.standard_normal(n_obs)))
        t = pd.Series(y, index=pd.date_range(ini, periods=n_obs, freq=freq))
        X = matriz_util(y)
        out.append(Serie(classe, nome, "livre", t.index, y, X, t.index[AQ:], w_mediana_formula(X), None))
    return out


def carregar(fumaca: bool = False) -> list[Serie]:
    """Series do experimento: reais (56) ou simuladas (fumaca)."""
    return carregar_fumaca() if fumaca else carregar_reais()


if __name__ == "__main__":
    ss = carregar_reais()
    print(f"{len(ss)} series; dobras = {sum(len(grade(len(s.X))) for s in ss)}")
