<!--
SPDX-License-Identifier: CC-BY-4.0
SPDX-FileCopyrightText: 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
-->

# Cómo contribuir

[English](../../CONTRIBUTING.md) · [Português (Brasil)](CONTRIBUTING.pt-BR.md) · **Español** · [Italiano](CONTRIBUTING.it.md) · [עברית](CONTRIBUTING.he.md)

Este paquete registra dos experimentos que ya se ejecutaron, por lo que casi nada en él puede cambiar: los
archivos de `part2/` son los bytes de los que se calculó el hash y se selló la hora, y cualquier edición rompe su prueba.

Contribuciones útiles:

- **Informes de replicación.** Ejecute `python -I run_all.py` (Python 3.11, las versiones de
  `.github/requirements/ci.txt`) y abra una issue con el resumen que imprime, su plataforma y el
  resultado. Con los datos de precios que usted mismo obtuvo (`data/README.md` explica cómo), informe también
  lo que imprime `scripts/derive_results.py`.
- **El sello.** Todo cambio en un archivo distribuido cambia el hash encadenado, de modo que un pull request que
  toque uno falla en `make_provenance.py --verify` hasta que quien mantiene el repositorio rehaga el sello
  (`python make_provenance.py --build`). Los archivos de `part2/` y `scripts/pipeline.py` tienen su hash en
  registros fuera del sello y nunca se editan.
- **Correcciones.** Una corrección a un archivo distribuido, a una tabla o al texto es una versión nueva, con un
  sello nuevo y una versión nueva en Zenodo; las notas de la versión dicen qué cambió y por qué. Los registros
  congelados (`part2/`, `scripts/pipeline.py`, las tablas congeladas de `output/`) nunca se editan: un error en
  ellos se declara en `REPRODUCIBILITY.md` ("Conventions and limits of the numbers") y, si cambia un número, en
  un archivo derivado corregido junto al original, conservando ambos.
- **Errores en los verificadores** (`run_all.py`, `make_provenance.py`, `verify_paper_numbers.py`,
  `scripts/derive_results.py`, `tests/`): un pull request con una prueba que falla antes de la corrección.
- **Una repetición con otros activos u otra partición** es un experimento nuevo: publíquelo como tal y cite
  este paquete.

El código sigue `ruff` (línea de 100 caracteres, docstrings numpy) e `interrogate` al 100 %. Los commits van
firmados. Informes de seguridad y privacidad: vea [SECURITY.md](../../SECURITY.md).

La participación se rige por el [Código de Conducta](CODE_OF_CONDUCT.es.md).
