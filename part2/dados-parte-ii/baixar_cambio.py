"""Baixa cambio do BCB (PTAX, todas as moedas listadas pelo servico) e do BCE (historico de referencia).

Regra: nenhuma moeda escolhida a mao; entra tudo o que o servico lista. Grava o cru como veio + manifesto SHA-256.
Uso: python -I baixar_cambio.py <pasta>
"""
import hashlib, json, pathlib, sys, time, urllib.parse, urllib.request
out = pathlib.Path(sys.argv[1]); UA = {"User-Agent": "research-client"}
def get(url, tries=4):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
        except Exception as e:  # rede: tenta de novo, depois desiste e registra
            err = e; time.sleep(3 * (k + 1))
    raise err
log = []
base = "https://olinda.bcb.gov.br/olinda/servico/PTAX/versao/v1/odata/"
moedas = json.loads(get(base + "Moedas?$format=json"))["value"]
(out / "bcb-ptax" / "Moedas.json").write_bytes(json.dumps(moedas, ensure_ascii=False, indent=1).encode())
for m in moedas:
    s = m["simbolo"]; rows = []
    for a, b in [("01-01-1999", "12-31-2005"), ("01-01-2006", "12-31-2012"), ("01-01-2013", "12-31-2019"), ("01-01-2020", "11-14-2026")]:
        q = ("CotacaoMoedaPeriodo(moeda=@moeda,dataInicial=@di,dataFinalCotacao=@df)?@moeda=%27" + s + "%27&@di=%27" + a + "%27&@df=%27" + b
             + "%27&$format=json&$filter=" + urllib.parse.quote("tipoBoletim eq 'Fechamento'"))
        try:
            rows += json.loads(get(base + q))["value"]
        except Exception as e:
            log.append(f"FALHA BCB {s} {a}..{b}: {e}")
    (out / "bcb-ptax" / f"{s}.json").write_bytes(json.dumps(rows, ensure_ascii=False).encode())
    log.append(f"BCB {s}: {len(rows)} linhas" + (f" de {rows[0]['dataHoraCotacao'][:10]} a {rows[-1]['dataHoraCotacao'][:10]}" if rows else ""))
try:
    (out / "bce" / "eurofxref-hist.zip").write_bytes(get("https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"))
    log.append("BCE eurofxref-hist.zip: ok")
except Exception as e:
    log.append(f"FALHA BCE: {e}")
files = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in ("MANIFESTO.sha256", "baixar.log"))
(out / "MANIFESTO.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n" for p in files))
(out / "baixar.log").write_text("coleta em 2026-11-15\n" + "\n".join(log) + "\n"); print("\n".join(log))
