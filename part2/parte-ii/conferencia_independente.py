"""Conferencia independente de avaliar.py: recalcula, por codigo separado, o ganho S = 1 - MAE_modelo / MAE_ingenuo de
LN e LR nas 56 series, lendo direto os arquivos de previsao, e compara com T-B-metricas.csv. Confere tambem que a
previsao do ingenuo (RW) e o valor do dia anterior. De avaliar.py NADA e importado; de series.py so o carregador dos
precos. Uso: python conferencia_independente.py"""
import csv, json, statistics, sys
from pathlib import Path
import series as S
R = Path(__file__).resolve().parent / "saida"
tb = {(r["id"], r["previsor"]): float(r["S"]) for r in csv.DictReader(open(R / "resultados" / "T-B-metricas.csv"))}
def prev(arq):
    return [v for ln in open(arq).read().splitlines()[1:] for v in json.loads(ln)["p"]]
pior, pos, rw_dif = 0.0, {"LN": 0, "LR": 0}, 0.0
for s in S.carregar(False):
    y = [float(v) for v in s.X[S.M:, -1]]; ya = [float(v) for v in s.X[S.M - 1:-1, -1]]; pasta = R / "previsoes" / s.pasta
    rw = prev(pasta / "RW.jsonl"); assert len(rw) == len(y), s.id
    rw_dif = max(rw_dif, max(abs(a - b) / b for a, b in zip(rw, ya)))
    mae_rw = sum(abs(a - b) for a, b in zip(y, ya)) / len(y)
    for nome in ("LN", "LR"):
        sem = [prev(a) for a in sorted(pasta.glob(f"{nome}_s*.jsonl"))]; assert len(sem) == 5, s.id
        p = [statistics.median(c) for c in zip(*sem)]
        Sx = 1 - (sum(abs(a - b) for a, b in zip(y, p)) / len(y)) / mae_rw
        pior = max(pior, abs(Sx - tb[(s.id, nome)])); pos[nome] += Sx > 0
print(f"series=56; maior diferenca entre o S recalculado e o de T-B-metricas (LN e LR): {pior:.2e}")
print(f"maior diferenca relativa entre a previsao do ingenuo e o valor do dia anterior: {rw_dif:.2e}")
print(f"series com S > 0 no recalculo: LN={pos['LN']} LR={pos['LR']}")
sys.exit(0 if pior < 1e-9 else 1)
