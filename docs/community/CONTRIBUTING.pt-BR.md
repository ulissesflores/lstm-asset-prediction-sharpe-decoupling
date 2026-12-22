<!--
SPDX-License-Identifier: CC-BY-4.0
SPDX-FileCopyrightText: 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
-->

# Como contribuir

[English](../../CONTRIBUTING.md) · **Português (Brasil)** · [Español](CONTRIBUTING.es.md) · [Italiano](CONTRIBUTING.it.md) · [עברית](CONTRIBUTING.he.md)

Este pacote registra dois experimentos que já foram executados, de modo que quase nada nele pode mudar: os
arquivos de `part2/` são os bytes que foram calculados em hash e carimbados no tempo, e qualquer edição quebra a prova deles.

Contribuições úteis:

- **Relatos de replicação.** Rode `python -I run_all.py` (Python 3.11, as versões de
  `.github/requirements/ci.txt`) e abra uma issue com o resumo que ele imprime, a sua plataforma e o
  resultado. Com os dados de preço que você mesmo obteve (`data/README.md` diz como), relate também o que
  `scripts/derive_results.py` imprime.
- **O selo.** Toda mudança em um arquivo distribuído muda o hash encadeado, de modo que um pull request que
  toque um deles falha em `make_provenance.py --verify` até que quem mantém o repositório refaça o selo
  (`python make_provenance.py --build`). Os arquivos de `part2/` e `scripts/pipeline.py` têm hash em
  registros fora do selo e nunca são editados.
- **Correções.** Uma correção a um arquivo distribuído, a uma tabela ou ao texto é uma versão nova, com selo
  novo e uma nova versão no Zenodo; as notas da versão dizem o que mudou e por quê. Registros congelados
  (`part2/`, `scripts/pipeline.py`, as tabelas congeladas de `output/`) nunca são editados: um erro neles é
  declarado em `REPRODUCIBILITY.md` ("Conventions and limits of the numbers") e, se muda um número, em um
  arquivo derivado corrigido, ao lado do original, mantendo os dois.
- **Defeitos nos verificadores** (`run_all.py`, `make_provenance.py`, `verify_paper_numbers.py`,
  `scripts/derive_results.py`, `tests/`): um pull request com um teste que falha antes da correção.
- **Uma repetição em outros ativos ou outra divisão** é um experimento novo: publique-a como tal e cite
  este pacote.

O código segue `ruff` (linha de 100 caracteres, docstrings numpy) e `interrogate` a 100%. Os commits são
assinados. Relatos de segurança e de privacidade: veja [SECURITY.md](../../SECURITY.md).

A participação é regida pelo [Código de Conduta](CODE_OF_CONDUCT.pt-BR.md).
