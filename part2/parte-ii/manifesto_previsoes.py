"""Elo 'previsoes' da cadeia de hash da Parte II (protocolo, secao 12).

Confere a completude e a integridade de cada arquivo de previsao e escreve o manifesto. So le estrutura (cabecalho,
indice e hash de cada dobra, marcas de falha): NAO le preco de referencia nem compara previsao com valor observado.
So biblioteca padrao. Uso: python3 -I manifesto_previsoes.py   (sai com 1 se qualquer conferencia falhar)
Escreve CADEIA-2-previsoes.sha256 (formato do shasum, caminhos relativos a esta pasta) e CADEIA-2-conferencia.txt.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
SEMENTES = range(1, 6)
MOVEL = ["RW", "DR", "AR", "ETS", "TH", "NL"] + [f"{r}_s{s}" for r in ("LN", "LR") for s in SEMENTES]
EXPANSIVA = ["RW", "DR", "AR", "NL"]
N_SERIES, DOBRAS_TOTAL = 56, 12802  # tabela T-A depois do laudo (protocolo, secao 2)
ELO_ANTERIOR = ["CADEIA-1-codigo.sha256", "CADEIA-1b-emenda4.sha256"]


def sha_arq(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha_dobra(d: dict) -> str:  # mesma regra de rodar.py: JSON canonico sem o campo `sha`
    return hashlib.sha256(json.dumps({k: v for k, v in d.items() if k != "sha"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def conferir(arq: Path, variante: str, erros: list) -> dict:
    """Confere um arquivo de unidade. Devolve o cabecalho mais as contagens de falha."""
    linhas = arq.read_text(encoding="utf-8").split("\n")
    if linhas[-1] != "":
        erros.append(f"{arq}: nao termina em quebra de linha")
    linhas = linhas[:-1]
    cab = json.loads(linhas[0])
    nome = arq.stem
    esperado = (cab["previsor"] if cab["semente"] is None else f"{cab['previsor']}_s{cab['semente']}")
    if esperado != nome or cab["variante"] != variante or cab["m"] != 500 or cab["k"] != 21:
        erros.append(f"{arq}: cabecalho nao bate com o nome ou com a variante")
    if len(linhas) - 1 != cab["dobras"]:
        erros.append(f"{arq}: {len(linhas) - 1} dobras de {cab['dobras']}")
    fd = fdias = 0
    for i, txt in enumerate(linhas[1:]):
        d = json.loads(txt)
        if d["j"] != i or d["sha"] != sha_dobra(d) or len(d["p"]) != d["h"] or len(d["f"]) != d["h"]:
            erros.append(f"{arq}: dobra {i} nao integra"); break
        fd += any(d["f"]); fdias += sum(d["f"])
    return {**cab, "falhas_dobras": fd, "falhas_dias": fdias}


def main() -> int:
    erros, avisos, linhas_m, resumo = [], [], [], {}
    # ultimo registro de unidade completa por (serie, previsor, semente, variante) em execucao.jsonl
    reg = {}
    for txt in (RAIZ / "saida" / "execucao.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(txt)
        if e.get("evento") == "unidade" and e.get("completa"):
            reg[(e["serie"], e["previsor"], e["semente"], bool(e["expansiva"]))] = e
    tot_dobras = {}
    for pasta, variante, nomes in (("previsoes", "movel", MOVEL), ("previsoes-expansiva", "expansiva", EXPANSIVA)):
        base = RAIZ / "saida" / pasta
        series = sorted(p for p in base.iterdir() if p.is_dir())
        if len(series) != N_SERIES:
            erros.append(f"{base}: {len(series)} pastas de serie, esperadas {N_SERIES}")
        fora = [p for p in base.iterdir() if not p.is_dir()]
        for s in series:
            presentes = sorted(p.name for p in s.iterdir())
            sobra = [n for n in presentes if n not in {x + ".jsonl" for x in nomes}]
            falta = [x for x in nomes if x + ".jsonl" not in presentes]
            if falta:
                erros.append(f"{s}: faltam {falta}")
            if sobra:
                avisos.append(f"{s}: fora do manifesto (nao apagado): {sobra}")
            dobras_serie = set()
            for x in nomes:
                arq = s / (x + ".jsonl")
                if not arq.exists():
                    continue
                c = conferir(arq, variante, erros)
                dobras_serie.add(c["dobras"])
                h = sha_arq(arq)
                e = reg.get((c["serie"], c["previsor"], c["semente"], variante == "expansiva"))
                if e is None:
                    erros.append(f"{arq}: sem registro de unidade completa em execucao.jsonl")
                elif e["sha256_arquivo"] != h or e["falhas_dias"] != c["falhas_dias"] or e["falhas_dobras"] != c["falhas_dobras"]:
                    erros.append(f"{arq}: hash ou falhas diferem do registro em execucao.jsonl")
                linhas_m.append(f"{h}  {arq.relative_to(RAIZ).as_posix()}")
                r = resumo.setdefault((variante, c["previsor"]), {"unidades": 0, "dobras": 0, "falhas_dobras": 0, "falhas_dias": 0, "series_com_falha": set()})
                r["unidades"] += 1; r["dobras"] += c["dobras"]; r["falhas_dobras"] += c["falhas_dobras"]; r["falhas_dias"] += c["falhas_dias"]
                if c["falhas_dias"]:
                    r["series_com_falha"].add(c["serie"])
            if len(dobras_serie) > 1:
                erros.append(f"{s}: numero de dobras difere entre unidades: {sorted(dobras_serie)}")
            tot_dobras[variante] = tot_dobras.get(variante, 0) + (dobras_serie.pop() if len(dobras_serie) == 1 else 0)
        if fora:
            avisos.append(f"{base}: arquivos soltos fora do manifesto: {[p.name for p in fora]}")
    if tot_dobras.get("movel") != DOBRAS_TOTAL:
        erros.append(f"dobras por unidade somadas nas series (movel): {tot_dobras.get('movel')}, esperadas {DOBRAS_TOTAL}")

    agora = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    conf = [f"Conferencia das previsoes da Parte II, {agora}", f"arquivos no manifesto: {len(linhas_m)}",
            f"dobras por unidade somadas nas series: {tot_dobras}", "",
            "variante previsor | unidades | dobras | dobras com falha | dias com falha | series com alguma falha"]
    for (v, n), r in sorted(resumo.items()):
        conf.append(f"{v} {n} | {r['unidades']} | {r['dobras']} | {r['falhas_dobras']} | {r['falhas_dias']} | {len(r['series_com_falha'])}")
    conf += ["", f"avisos: {len(avisos)}"] + avisos + ["", f"erros: {len(erros)}"] + erros
    (RAIZ / "CADEIA-2-conferencia.txt").write_text("\n".join(conf) + "\n", encoding="utf-8")
    print("\n".join(conf))
    if erros:
        print("\nNAO escrevi o manifesto: ha erros."); return 1
    cab = ["# Cadeia de hash da Parte II, elo 'previsoes' (antes de qualquer avaliacao: avaliar.py ainda nao rodou em serie real)",
           f"# {agora}", "# elo anterior: codigo (CADEIA-1) e acrescimo da Emenda 4 (CADEIA-1b)"]
    cab += [f"{sha_arq(RAIZ / n)}  {n}" for n in ELO_ANTERIOR]
    cab += ["# registro de execucao, roteiro deste manifesto e conferencia",
            f"{sha_arq(RAIZ / 'saida' / 'execucao.jsonl')}  saida/execucao.jsonl",
            f"{sha_arq(Path(__file__).resolve())}  manifesto_previsoes.py",
            f"{sha_arq(RAIZ / 'CADEIA-2-conferencia.txt')}  CADEIA-2-conferencia.txt",
            "# previsoes por dobra (privadas: permitem reconstruir preco; so o hash e publico)"]
    (RAIZ / "CADEIA-2-previsoes.sha256").write_text("\n".join(cab + linhas_m) + "\n", encoding="utf-8")
    print(f"\nmanifesto: {RAIZ / 'CADEIA-2-previsoes.sha256'} ({len(linhas_m)} arquivos de previsao)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
