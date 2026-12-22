"""(c) Interromper e retomar da o mesmo arquivo, byte a byte, que a execucao direta (inclui rede e processo novo)."""
import subprocess
import sys
from pathlib import Path

import pytest

import previsores as P
import rodar
import series as S

RAIZ = Path(__file__).resolve().parent.parent
UNIDADES = [("RW", None), ("AR", None), ("LN", 1), ("LR", 2)]


@pytest.fixture(scope="module")
def serie():
    return S.carregar_fumaca()[3]


@pytest.fixture(autouse=True)
def poucas_epocas(monkeypatch):
    monkeypatch.setattr(P, "EPOCAS", 1)


def arq(pasta, nome, sem):
    return pasta / "cambio-BCB__SIMB1_BRL" / ((nome if sem is None else f"{nome}_s{sem}") + ".jsonl")


def test_retomada_identica_a_execucao_direta(tmp_path, serie):
    direto, parcial = tmp_path / "direto", tmp_path / "parcial"
    for nome, sem in UNIDADES:
        rodar.rodar_unidade(serie, nome, sem, direto / serie.pasta)
        r = rodar.rodar_unidade(serie, nome, sem, parcial / serie.pasta, max_dobras=3)
        assert r["dobras_feitas"] == 3 and not r["completa"]
    # retoma num processo novo (estado escondido do TensorFlow nao pode aparecer)
    codigo = ("import sys; sys.path.insert(0, %r); import previsores as P, rodar, series as S; P.EPOCAS = 1; "
              "s = S.carregar_fumaca()[3]; [rodar.rodar_unidade(s, n, m, __import__('pathlib').Path(%r) / s.pasta) for n, m in %r]"
              % (str(RAIZ), str(parcial), UNIDADES))
    subprocess.run([sys.executable, "-c", codigo], check=True, capture_output=True)
    for nome, sem in UNIDADES:
        assert arq(direto, nome, sem).read_bytes() == arq(parcial, nome, sem).read_bytes(), nome


def test_retomada_descarta_linha_truncada_ou_adulterada(tmp_path, serie):
    d = tmp_path / "x"
    rodar.rodar_unidade(serie, "AR", None, d)
    bom = (d / "AR.jsonl").read_bytes()
    corpo = bom.decode().split("\n")
    (d / "AR.jsonl").write_text("\n".join(corpo[:6] + [corpo[6][:40]]))  # trunca no meio da dobra 5
    r = rodar.rodar_unidade(serie, "AR", None, d)
    assert r["dobras_novas"] == len(corpo) - 2 - 5  # refaz so da dobra 5 em diante
    assert (d / "AR.jsonl").read_bytes() == bom
    corpo[3] = corpo[3].replace('"h":21', '"h":22')  # adultera a dobra 2: o hash nao confere
    (d / "AR.jsonl").write_text("\n".join(corpo))
    rodar.rodar_unidade(serie, "AR", None, d)
    assert (d / "AR.jsonl").read_bytes() == bom
