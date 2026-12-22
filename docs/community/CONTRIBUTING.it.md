<!--
SPDX-License-Identifier: CC-BY-4.0
SPDX-FileCopyrightText: 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
-->

# Come contribuire

[English](../../CONTRIBUTING.md) · [Português (Brasil)](CONTRIBUTING.pt-BR.md) · [Español](CONTRIBUTING.es.md) · **Italiano** · [עברית](CONTRIBUTING.he.md)

Questo pacchetto documenta due esperimenti già eseguiti, per cui quasi nulla può cambiare: i file di
`part2/` sono i byte di cui è stato calcolato l'hash e marcato il tempo, e qualsiasi modifica ne rompe la prova.

Contributi utili:

- **Rapporti di replica.** Esegui `python -I run_all.py` (Python 3.11, le versioni di
  `.github/requirements/ci.txt`) e apri una issue con il riepilogo che stampa, la tua piattaforma e il
  risultato. Con i dati di prezzo che hai ottenuto tu stesso (`data/README.md` spiega come), riporta anche
  ciò che stampa `scripts/derive_results.py`.
- **Il sigillo.** Ogni modifica a un file distribuito cambia l'hash concatenato, quindi una pull request che
  ne tocchi uno non supera `make_provenance.py --verify` finché chi mantiene il repository non rifà il sigillo
  (`python make_provenance.py --build`). I file di `part2/` e `scripts/pipeline.py` hanno l'hash in
  registri esterni al sigillo e non vengono mai modificati.
- **Correzioni.** Una correzione a un file distribuito, a una tabella o al testo è una versione nuova, con un
  sigillo nuovo e una nuova versione su Zenodo; le note di versione dicono che cosa è cambiato e perché. I
  registri congelati (`part2/`, `scripts/pipeline.py`, le tabelle congelate di `output/`) non si modificano
  mai: un errore in essi viene dichiarato in `REPRODUCIBILITY.md` ("Conventions and limits of the numbers") e,
  se cambia un numero, in un file derivato corretto accanto all'originale, conservando entrambi.
- **Difetti nei verificatori** (`run_all.py`, `make_provenance.py`, `verify_paper_numbers.py`,
  `scripts/derive_results.py`, `tests/`): una pull request con un test che fallisce prima della correzione.
- **Una ripetizione su altri asset o con un'altra suddivisione** è un esperimento nuovo: pubblicala come tale
  e cita questo pacchetto.

Il codice segue `ruff` (righe di 100 caratteri, docstring numpy) e `interrogate` al 100%. I commit sono
firmati. Segnalazioni di sicurezza e privacy: vedi [SECURITY.md](../../SECURITY.md).

La partecipazione è regolata dal [Codice di Condotta](CODE_OF_CONDUCT.it.md).
