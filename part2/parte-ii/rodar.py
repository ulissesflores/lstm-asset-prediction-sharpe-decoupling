"""Executor da Parte II com ponto de controle por (serie, previsor, semente, dobra).

Uso (um processo por serie; processos distintos nao compartilham arquivo):
  python rodar.py --series-indice 0 --de 14 [--sementes 5] [--expansiva]
  python rodar.py --series EUR/USD AUD/BRL
  python rodar.py --fumaca --sementes 2      (passeios aleatorios simulados, saida em saida-fumaca/)

Cada unidade (serie, previsor, semente) e um arquivo JSONL: cabecalho + uma linha por dobra, cada uma com SHA-256.
O arquivo e reescrito inteiro a cada dobra num temporario e renomeado (atomico). Retoma da ultima dobra integra.
Nada com relogio entra nos arquivos de previsao (so em execucao.jsonl), para a reexecucao dar os mesmos bytes.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import previsores as P  # noqa: E402
import series as S  # noqa: E402

RAIZ = Path(__file__).resolve().parent
CLASSICOS = ["RW", "DR", "AR", "ETS", "TH", "NL"]


def sha(obj: dict) -> str:
    """SHA-256 do JSON canonico de uma dobra (sem o campo `sha`)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def linha(obj: dict) -> str:
    """Linha JSON canonica (bytes reprodutiveis)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def ler_integras(arq: Path, cabecalho: dict) -> list[dict]:
    """Dobras integras do arquivo, da primeira ate a ultima antes de linha corrompida/truncada/fora de ordem."""
    if not arq.exists():
        return []
    linhas = arq.read_text(encoding="utf-8").split("\n")
    if linhas[0] != linha(cabecalho):
        raise SystemExit(f"{arq}: cabecalho diferente do esperado; nao sobrescrevo")
    out = []
    for i, txt in enumerate(linhas[1:]):
        try:
            d = json.loads(txt)
            ok = d["j"] == i and d["sha"] == sha({k: v for k, v in d.items() if k != "sha"})
        except Exception:
            ok = False
        if not ok:
            break
        out.append(d)
    return out


def gravar(arq: Path, cabecalho: dict, dobras: list[dict]) -> None:
    """Escrita atomica: temporario ao lado, depois renomeia."""
    tmp = arq.with_name(arq.name + ".tmp")
    tmp.write_text("\n".join([linha(cabecalho)] + [linha(d) for d in dobras]) + "\n", encoding="utf-8")
    os.replace(tmp, arq)


def registrar(arq_log: Path, obj: dict) -> None:
    """Acrescenta uma linha ao execucao.jsonl (O_APPEND; seguro entre processos)."""
    obj = {"t": datetime.now(timezone.utc).isoformat(timespec="seconds"), "pid": os.getpid(), **obj}
    fd = os.open(arq_log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(obj, sort_keys=True) + "\n").encode())
    finally:
        os.close(fd)


def dobra_registro(serie: S.Serie, j: int, b: int, h: int, nome, semente, expansiva) -> dict:
    """Calcula uma dobra: previsoes, falhas e m_j, M_j, Q_j da janela de treino do esquema."""
    ini = 0 if expansiva else b - S.M
    jan = serie.X[ini:b, -1]
    p, f = P.prever(nome, serie.X, b, h, semente, expansiva)
    d = {"j": j, "b": b, "h": h, "mj": float(jan.min()), "Mj": float(jan.max()), "Qj": float(np.abs(np.diff(jan)).mean()),
         "p": [float(v) for v in p], "f": [int(v) for v in f]}
    d["sha"] = sha(d)
    return d


def rodar_unidade(serie: S.Serie, nome: str, semente, pasta: Path, expansiva=False, max_dobras=None, log=None) -> dict:
    """Roda (ou retoma) uma unidade. `max_dobras` interrompe depois de N dobras novas (uso nos testes)."""
    pasta.mkdir(parents=True, exist_ok=True)
    arq = pasta / ((nome if semente is None else f"{nome}_s{semente}") + ".jsonl")
    dobras = S.grade(len(serie.X))
    cab = {"serie": serie.id, "previsor": nome, "semente": semente, "variante": "expansiva" if expansiva else "movel",
           "m": S.M, "k": S.K, "n_util": len(serie.X), "dobras": len(dobras)}
    feitas = ler_integras(arq, cab)
    novas, t0 = 0, time.process_time()
    for j in range(len(feitas), len(dobras)):
        if max_dobras is not None and novas >= max_dobras:
            break
        b, h = dobras[j]
        feitas.append(dobra_registro(serie, j, b, h, nome, semente, expansiva))
        gravar(arq, cab, feitas)
        novas += 1
    cpu = time.process_time() - t0
    res = {"serie": serie.id, "previsor": nome, "semente": semente, "dobras": len(dobras), "dobras_feitas": len(feitas),
           "dobras_novas": novas, "cpu_s": round(cpu, 3), "falhas_dobras": sum(any(d["f"]) for d in feitas),
           "falhas_dias": sum(sum(d["f"]) for d in feitas), "completa": len(feitas) == len(dobras)}
    if res["completa"] and arq.exists():
        res["sha256_arquivo"] = hashlib.sha256(arq.read_bytes()).hexdigest()
    if log is not None:
        registrar(log, {"evento": "unidade", "expansiva": expansiva, **res})
    return res


def rodar_serie(serie: S.Serie, sementes: list[int], saida: Path, expansiva=False, previsores=None) -> None:
    """Todas as unidades de uma serie: classicos uma vez; LN e LR por semente."""
    pasta = saida / ("previsoes-expansiva" if expansiva else "previsoes") / serie.pasta
    log = saida / "execucao.jsonl"
    saida.mkdir(parents=True, exist_ok=True)
    unidades = [(n, None) for n in (P.EXPANSIVA if expansiva else CLASSICOS)]
    if not expansiva:
        unidades += [(n, s) for n in P.REDES for s in sementes]
    if previsores:
        unidades = [u for u in unidades if u[0] in previsores]
    registrar(log, {"evento": "inicio_serie", "serie": serie.id, "expansiva": expansiva, "unidades": len(unidades)})
    t0, falhas = time.process_time(), {}
    for nome, sem in unidades:
        r = rodar_unidade(serie, nome, sem, pasta, expansiva, log=log)
        f = falhas.setdefault(nome, {"dobras": 0, "dias": 0})
        f["dobras"] += r["falhas_dobras"]
        f["dias"] += r["falhas_dias"]
    registrar(log, {"evento": "fim_serie", "serie": serie.id, "expansiva": expansiva, "cpu_s": round(time.process_time() - t0, 3), "falhas": falhas})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fumaca", action="store_true")
    ap.add_argument("--expansiva", action="store_true")
    ap.add_argument("--series-indice", type=int)
    ap.add_argument("--de", type=int)
    ap.add_argument("--series", nargs="+")
    ap.add_argument("--sementes", type=int, default=5, help="usa as sementes 1..N")
    ap.add_argument("--previsores", nargs="+")
    a = ap.parse_args()
    P.fixar_threads()
    todas = S.carregar(a.fumaca)
    if a.series:
        sel = [s for s in todas if s.nome in a.series or s.id in a.series]
        if not sel or any(not any(n in (s.nome, s.id) for s in todas) for n in a.series):
            raise SystemExit("serie desconhecida (use classe:nome se o nome repetir)")
    elif a.series_indice is not None:
        sel = [s for i, s in enumerate(todas) if i % a.de == a.series_indice]
    else:
        sel = todas
    saida = RAIZ / ("saida-fumaca" if a.fumaca else "saida")
    for s in sel:
        rodar_serie(s, list(range(1, a.sementes + 1)), saida, a.expansiva, a.previsores)


if __name__ == "__main__":
    main()
