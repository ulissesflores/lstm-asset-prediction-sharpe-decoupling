"""P5 nas DATAS de teste da Parte I (Emenda 5 do protocolo). O avaliar.py aplicou P5 a todos os dias do intervalo
2019-04-30 a 2021-07-06 da serie diaria (799 dias); o protocolo fala nas datas de teste da Parte I (551 pregoes).
Este roteiro, separado do avaliar.py (nada dele e importado; de series.py so o carregador), recalcula o vies B e o
ganho S de LN (mediana de 5 sementes) no BTC/USD das duas formas e escreve as duas. Escrito DEPOIS de ver o resultado
do avaliar.py; nao muda nenhum arquivo da cadeia. O ingenuo e o da Parte II (valor do dia corrido anterior).
Uso: python p5_datas_parte_i.py"""
import csv, json, statistics
from pathlib import Path
import series as S
AQUI = Path(__file__).resolve().parent
INI, FIM, LIM_B, LIM_S = "2019-04-30", "2021-07-06", 0.0366, -4.4425
datas_i = {r["Date"] for r in csv.DictReader(open(AQUI.parent / "repo" / "data" / "btc_usd.csv")) if INI <= r["Date"] <= FIM}
s = next(x for x in S.carregar(False) if x.id == "cripto:BTC/USD")
def prev(arq):
    return [v for ln in open(arq).read().splitlines()[1:] for v in json.loads(ln)["p"]]
pasta = AQUI / "saida" / "previsoes" / s.pasta
sem = [prev(a) for a in sorted(pasta.glob("LN_s*.jsonl"))]; assert len(sem) == 5
p = [statistics.median(c) for c in zip(*sem)]
y = [float(v) for v in s.X[S.M:, -1]]; ya = [float(v) for v in s.X[S.M - 1:-1, -1]]
d = [str(t)[:10] for t in s.datas[S.M:]]; assert len(d) == len(y) == len(p)
def BS(idx):
    B = sum((p[i] - y[i]) / y[i] for i in idx) / len(idx)
    Sx = 1 - sum(abs(y[i] - p[i]) for i in idx) / sum(abs(y[i] - ya[i]) for i in idx)
    return B, Sx
linhas = [f"datas de teste da Parte I em repo/data/btc_usd.csv no intervalo {INI} a {FIM}: {len(datas_i)}"]
for nome, idx in (("intervalo corrido (leitura do avaliar.py)", [i for i, t in enumerate(d) if INI <= t <= FIM]),
                  ("so as datas de teste da Parte I (texto do protocolo)", [i for i, t in enumerate(d) if t in datas_i])):
    B, Sx = BS(idx)
    linhas.append(f"{nome}: n={len(idx)}  B={B:.6f} (limite |B| < {LIM_B}: {'confere' if abs(B) < LIM_B else 'NAO confere'})"
                  f"  S={Sx:.6f} (limite S > {LIM_S}: {'confere' if Sx > LIM_S else 'NAO confere'})")
faltam = sorted(datas_i - set(d))
linhas.append(f"datas da Parte I ausentes da serie da Parte II: {len(faltam)} {faltam[:5]}")
(AQUI / "saida" / "logs" / "p5-datas-parte-i.txt").write_text("\n".join(linhas) + "\n")
print("\n".join(linhas))
