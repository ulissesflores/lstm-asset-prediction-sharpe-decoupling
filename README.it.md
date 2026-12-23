<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-it-dark.svg">
  <img src="assets/brand/banner-it-light.svg" width="100%" alt="Accuratezza senza vantaggio economico. In unità di prezzo, la LSTM perde contro il prezzo di ieri in tutte le attività testate.">
</picture>

<h3>Anatomia di un previsore LSTM dei prezzi sottoposto ad audit contro la passeggiata casuale: l'accuratezza della previsione non si è convertita in rendimento corretto per il rischio</h3>

![License: Apache-2.0 (code)](https://img.shields.io/badge/code-Apache--2.0-blue)
![License: CC BY 4.0 (text, figures, results)](https://img.shields.io/badge/text%20%26%20results-CC%20BY%204.0-lightgrey)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![verify](https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling/actions/workflows/ci.yml/badge.svg)](https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling/actions/workflows/ci.yml)
[![REUSE compliant](https://img.shields.io/badge/REUSE-compliant-green.svg)](REUSE.toml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ulissesflores/lstm-asset-prediction-sharpe-decoupling/blob/main/colab/replication.ipynb)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18547/badge)](https://www.bestpractices.dev/projects/18547)

[English](README.md) · [Português (Brasil)](README.pt-BR.md) · [Español](README.es.md) · **Italiano** · [עברית](README.he.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/findings-it-dark.svg">
  <img src="assets/brand/findings-it-light.svg" width="100%" alt="Quattro risultati. In unità di prezzo, il MAPE della LSTM è 10,51% contro 3,31% della passeggiata casuale su BTC e 10,04% contro 1,40% su MSFT. L'intervallo al 95% dello Sharpe giornaliero della strategia long-short eseguita contiene zero in entrambe le attività, e con 25 punti base di costi il rendimento cumulato è -49,8% e -32,1%. Nell'unità normalizzata BTC ha il MAPE minore in 16 semi su 20 (p = 0,007), in unità di prezzo in 9 su 20 (p = 0,26). Nella Parte II la rete perde contro la passeggiata casuale in tutte le 56 serie.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo/replicate-dark.gif">
  <img src="assets/demo/replicate-light.gif" width="100%" alt="Registrazione del terminale: make_provenance.py --verify controlla l'hash della catena dei file distribuiti, poi run_all.py confronta tra loro i risultati congelati, esegue i test che fissano i numeri pubblicati e termina con provenance verified.">
</picture>
<p align="center"><sub>Esecuzione reale, registrata con <a href="https://github.com/charmbracelet/vhs">vhs</a> dagli script in <a href="assets/demo/">assets/demo/</a> dopo il sigillo finale.</sub></p>

> [!IMPORTANT]
> Una LSTM che aveva previsto il prezzo giornaliero di Bitcoin e di Microsoft è stata rieseguita e misurata in unità di
> prezzo contro una regola che ripete il prezzo di ieri, la passeggiata casuale. La rete perde in entrambi: su Bitcoin il
> suo MAPE è 10.51% contro 3.31%. Dopo i costi, la strategia long-short basata su di essa perde denaro in entrambi gli asset.
> Il caso di studio originale, dello stesso autore, aveva misurato gli errori su valori normalizzati, non su prezzi.
>
> La Parte II ripete il test su altri dati, sotto un protocollo fissato, secondo il registro dell'autore, prima dell'esecuzione: la rete perde contro la
> passeggiata casuale in tutte le 56 serie di tassi di cambio e di criptoattività, e nessuno degli altri previsori la batte
> in modo significativo nel test principale.

## L'articolo

L'articolo alla base di questo repository (in portoghese, con abstract in inglese) è distribuito in [`docs/paper/`](docs/paper/) (PDF e DOCX), con il DOI del proprio record: https://doi.org/10.5281/zenodo.25532922.
Ogni numero di due o più cifre citato in questa pagina (tranne alcune costanti dichiarate, come la pagina 36 e l'anno 2006, e certe categorie testuali che l'estrazione salta; verificato come insieme, non riga per riga) è elencato, con l'espressione dell'artefatto che lo calcola, in [`tests/test_paper_numbers.py`](tests/test_paper_numbers.py) e [`tests/test_paper_numbers_part2.py`](tests/test_paper_numbers_part2.py), che li verificano rispetto agli artefatti congelati (le verifiche che richiedono i dati non distribuiti sono saltate); `python verify_paper_numbers.py --paper PERCORSO` cerca nel Markdown dell'articolo, che non è distribuito, i numeri di tabella elencati, senza verificare segno né contesto. Le figure hanno etichette in portoghese, come
nell'articolo.

| Edizione | Stato |
|---|---|
| Portoghese (Brasile), originale: *Acurácia sem vantagem econômica: anatomia de um previsor LSTM auditado contra o passeio aleatório* | Definitiva; PDF e DOCX in `docs/paper/`, DOI https://doi.org/10.5281/zenodo.25532922 |
| Inglese, spagnolo, italiano, ebraico | Nessuna edizione in queste lingue fa parte di questo pacchetto |

## Che cosa apporta questo lavoro

1. **Una riesecuzione deterministica con l'intera catena esposta.** La pipeline dello studio originale (sette
   indicatori tecnici, finestre di 10 giorni, uno strato LSTM, una simulazione di strategia) viene rieseguita su dati
   congelati con seme fisso, e ogni previsione è conservata, così che ogni numero riportato può essere rideterminato
   dalle previsioni congelate senza TensorFlow da chi ha i dati di prezzo e l'archivio delle previsioni (salvo gli hash dei dati, il limite di fedeltà e, per MSFT, il MASE canonico, i conteggi di righe e le date, che vengono dal file congelato; il riepilogo di più semi viene dalla tabella per seme `output/tables/multiseed_metrics.csv`, che è distribuita); i dati e le previsioni non sono distribuiti, quindi in questo repository i numeri sono evidenza congelata (vedi
   "Congelato, non rideterminabile da terzi").
2. **Gli strati di valutazione che lo studio originale aveva omesso, sulle stesse previsioni.** Metriche in unità di
   prezzo, il riferimento della passeggiata casuale con MASE, il test di Diebold-Mariano con varianza robusta
   all'autocorrelazione, il test direzionale di Pesaran-Timmermann, costi di transazione, intervalli di Sharpe con block
   bootstrap e uno studio di stabilità con 20 semi.
3. **Un'anatomia misurata della distanza tra accuratezza e rendimento.** In questa riesecuzione, l'unità del MAPE da sola
   inverte l'ordinamento tra i due asset; lo studio originale aveva letto il suo ordinamento normalizzato come
   "criptovaluta più prevedibile di un'azione blue-chip", e i MAPE esatti in prezzo di quell'ordinamento storico non si recuperano senza i suoi vettori di previsione, che non sono disponibili; supponendo gli stessi prezzi di test e lo stesso minimo di addestramento, i MAPE normalizzati archiviati implicano che anche Bitcoin avesse il MAPE più basso in prezzo. L'articolo lo presenta come un'istanza di un principio già formalizzato nella letteratura sulla
   valutazione delle previsioni, non come un principio nuovo; il contributo è confermativo e un'autoverifica.
4. **Un secondo test sotto regole fissate prima di eseguire (Parte II).** Un protocollo con un criterio di decisione per
   cinque delle sei affermazioni (la sesta è una misura) ha ricevuto hash e marca temporale esterna (il registro dell'esecuzione, `part2/parte-ii/saida/execucao.jsonl.gz`, annota l'inizio dell'esecuzione dopo la marca secondo il proprio orologio; il registro dichiara da sé quegli orari e non prova da solo che l'esecuzione sia venuta dopo la marca), ed è stato poi eseguito su 56 serie. Il registro congelato (protocollo con i suoi
   emendamenti datati, codice, catena di hash, tabelle dei risultati) è in [`part2/`](part2/README.md).

## In sintesi

| Voce | Valore |
|---|---|
| Asset | BTC-USD (Kaggle, fonte CoinMarketCap) e MSFT (Yahoo Finance tramite `yfinance`, prezzi rettificati) |
| Campione | 1890 osservazioni giornaliere appaiate dal 2014-01-02 al 2021-07-06; 1870 dopo il riscaldamento degli indicatori |
| Partizione | 70/30 nel tempo: 1309 per l'addestramento, 551 previsioni dal 2019-04-30 al 2021-07-06 |
| Modello | LSTM(64) + Dense(1), finestra di 10 giorni, 20 epoche, batch 16, Adam, MSE |
| Semi | 42 per l'esecuzione principale; 20 semi (da 1 a 20) per lo studio di stabilità |
| Riferimento | passeggiata casuale: la chiusura di ieri come previsione di oggi |
| Incertezza | 10000 ricampionamenti bootstrap, blocchi circolari di 20 giorni, intervalli al 95% |
| Costi | 0, 10 e 25 punti base per unità di turnover |
| Parte II: serie | 56 serie giornaliere: 10 tassi di cambio contro il real brasiliano (Banco Central do Brasil, PTAX), 37 contro l'euro (Banca centrale europea) e 9 criptoattività (l'insieme Kaggle della Parte I) |
| Parte II: schema | finestra mobile: ogni fold si addestra sulle 500 osservazioni precedenti e prevede ciascuno dei 21 giorni successivi un passo avanti (l'ultimo fold di quasi tutte le serie è più corto) (la rete non viene riaddestrata dentro il fold), con lo scalatore adattato solo sulla finestra di addestramento del fold; 12802 fold, 268143 giorni previsti |
| Parte II: previsori | passeggiata casuale, deriva, ARIMA, livellamento esponenziale, Theta, NLinear, la LSTM della Parte I con gli iperparametri originali (LSTM di livello) e la stessa LSTM con obiettivo in rendimento logaritmico; le LSTM sono eseguite con cinque semi e si usa la mediana delle previsioni |
| Parte II: test principale | per serie, differenza media dell'errore assoluto scalato (l'errore assoluto sulla variazione assoluta giornaliera media nella finestra di addestramento del fold) rispetto alla passeggiata casuale divisa per il suo errore standard di lungo periodo (Newey-West), bilaterale al 5%, correzione di Holm sulle 56 serie; in finestra mobile è il test incondizionato di Giacomini e White (2006) |

## Avvio rapido

```bash
python -m pip install -r requirements.txt pytest   # Python 3.11 o successivo; TensorFlow non serve
python run_all.py                                  # Percorso 1: integrità -> risultati derivati -> test -> sigillo
```

Fine attesa dell'output:

```text
derivation verified
...
provenance verified: <chain hash> (<n> files)
```

Percorso 2 (riaddestramento, lento) richiede TensorFlow e i file originali di prezzi e attributi di almeno un asset, che
non sono distribuiti: `python run_all.py --full`. Che cosa dimostra ciascun percorso,
e che cosa non può essere rieseguito, è in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) (in inglese).

Senza installare nulla: [`colab/replication.ipynb`](colab/replication.ipynb) ([apri in Colab](https://colab.research.google.com/github/ulissesflores/lstm-asset-prediction-sharpe-decoupling/blob/main/colab/replication.ipynb)) clona il repository, installa i requisiti fissati per hash ed esegue il Percorso 1, con gli stessi limiti (nessun dato di prezzo è distribuito).

## Risultati

Tutti i valori provengono dall'esecuzione congelata (seme 42) salvo indicazione; periodo di test, unità di prezzo.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/results-it-dark.svg">
  <img src="assets/brand/results-it-light.svg" width="100%" alt="MAPE in unità di prezzo, LSTM contro la passeggiata casuale: BTC 10,51% e 3,31%; MSFT 10,04% e 1,40%.">
</picture>

**Errore contro la passeggiata casuale (550 giorni comuni; il MASE canonico della LSTM usa i suoi 551).** Il MASE canonico si legge rispetto al valore della passeggiata casuale
stessa (6.73 e 4.09), non rispetto a 1; il rapporto degli errori assoluti medi superiore a 1 significa perdere contro la passeggiata casuale.

| Metrica | BTC LSTM | BTC passeggiata casuale | MSFT LSTM | MSFT passeggiata casuale |
|---|---|---|---|---|
| MAPE in prezzo (%) | 10.51 | 3.31 | 10.04 | 1.40 |
| RMSE in prezzo (US$) | 7649 | 1270 | 27.18 | 3.57 |
| MAE in prezzo (US$) | 3678 | 676 | 20.88 | 2.47 |
| MASE, canonico (denominatore dell'addestramento) | 36.6 | 6.73 | 34.6 | 4.09 |
| Errore assoluto medio rispetto alla passeggiata casuale (denominatore del test) | 5.44 | 1 (riferimento) | 8.46 | 1 (riferimento) |

Il test di Diebold-Mariano con varianza di Newey-West (12 e 20 ritardi) rifiuta l'uguale accuratezza a favore della
passeggiata casuale in ogni combinazione di perdita (quadratica o percentuale) e asset: z di almeno 2.155, p inferiore a
0.05.

**L'unità della metrica.** MAPE (%) delle stesse 551 previsioni in due unità.

| | Studio originale (normalizzato) | Riesecuzione, normalizzato | Riesecuzione, prezzo | 20 semi, normalizzato | 20 semi, prezzo |
|---|---|---|---|---|---|
| BTC | 10.26 | 10.59 | 10.49 | 12.24 ± 1.26 | 12.13 ± 1.25 |
| MSFT | 16.25 | 11.79 | 10.03 | 13.70 ± 2.10 | 11.63 ± 1.78 |

Nell'unità normalizzata BTC ha il MAPE più basso in 16 semi su 20 (test t appaiato, p = 0.007), l'ordinamento che lo
studio originale aveva trovato controintuitivo. In unità di prezzo BTC è più basso in 9 semi su 20 (p = 0.26, nessuna differenza rilevabile in questo campione), quindi l'ordine
si inverte in 7 di quei 16 semi, come al seme 42. Le previsioni dello studio originale non sono state conservate, ma i suoi MAPE normalizzati archiviati limitano il suo MAPE
in prezzo (analisi aggiuntiva, `scripts/historical_bound.py`): tra 9.8% e 10.3% per BTC e tra 11.9% e 14.5% per MSFT, se
l'esecuzione originale ha usato gli stessi prezzi di test e lo stesso minimo dello scaler. BTC resta sotto MSFT in prezzo,
quindi l'unità non spiega l'ordine che lo studio originale ha letto.

![Figura 1: MAPE per seme di addestramento nelle due unità](output/figures/fig1_scale_artifact.png)

**Direzione.** Accuratezza direzionale simmetrica (segno della variazione prevista contro il segno della variazione
reale): 49.5% per BTC (Pesaran-Timmermann p = 0.65) e 47.3% per MSFT (p = 0.069), contro 53.1% e 55.8% della regola
banale "sempre al rialzo".

**Strategie.** Sharpe giornaliero (tasso privo di rischio zero) con intervallo al 95% da block bootstrap, e rendimento
cumulato nel periodo di test. La long-short è quella che il codice originale ha eseguito; la long-cash è quella che il
testo originale descriveva.

| Strategia | Sharpe | Intervallo al 95% | Rendimento, 0 bps | Rendimento, 25 bps |
|---|---|---|---|---|
| BTC long-short (eseguita) | +0.018 | [-0.078, +0.101] | -17.1% | -49.8% |
| BTC long-cash (descritta) | +0.129 | [+0.055, +0.199] | +531.7% | +399.8% |
| BTC buy-and-hold | +0.094 | [+0.011, +0.184] | +539.8% | +538.2% |
| MSFT long-short (eseguita) | -0.008 | [-0.136, +0.108] | -19.5% | -32.1% |
| MSFT long-cash (descritta) | +0.069 | [+0.014, +0.112] | +30.5% | +23.5% |
| MSFT buy-and-hold | +0.078 | [+0.018, +0.159] | +118.1% | +117.6% |

Lo Sharpe della long-cash su BTC è più alto di quello del buy-and-hold, ma la differenza appaiata non è significativa in
nessuno dei due asset (BTC +0.036, intervallo [-0.045, +0.109]; MSFT -0.009, intervallo [-0.126, +0.083]), e la strategia
è investita solo in una frazione dei giorni (36.9% per BTC, 2.7% per MSFT).

![Rendimento cumulato delle strategie](output/figures/fig5_cumulative_strategies.png)

**Due meccanismi.** La previsione segue la chiusura precedente con un ritardo modesto (correlazione con la chiusura di ieri
0.9794 contro 0.9778 con quella di oggi, per BTC) e, fuori dall'intervallo che lo scaler ha visto nell'addestramento,
collassa di livello: sul massimo di BTC del 2021-04-13 (US$ 63503) il modello ha previsto US$ 35814, un errore di -43.6%.

### Parte II: 56 serie sotto regole fissate prima di eseguire

Il protocollo ha fissato sei affermazioni, cinque con il criterio che le confermerebbe e una (P6) come misura, in un documento congelato prima dell'esecuzione (secondo il registro dell'autore).
C indica una verifica, che dipende poco o nulla dall'abilità dei modelli (solo *w* viene dai soli prezzi; C1 e C3 confrontano grandezze con gli errori delle previsioni, e il conteggio empirico di C2 classifica i confronti secondo quegli errori, anche se C2 in sé è un'identità algebrica); P indica una previsione,
che dipende da un output di modello che, secondo il registro dell'autore, nessuno aveva visto; P6 è l'eccezione, una misura con i soli prezzi già vista. Nel seguito, *w* è il fattore per cui l'unità normalizzata
moltiplica l'errore percentuale di un giorno (il prezzo diviso per la sua distanza dal minimo della finestra di
addestramento; dipende solo dai prezzi), ρ è il rapporto tra il MAPE normalizzato e il MAPE in prezzo di una serie negli stessi giorni ammissibili (valore normalizzato sopra 0.01; le righe di MAPE in prezzo qui sotto usano tutti i giorni),
*S* = 1 - MAE del previsore / MAE della passeggiata casuale (zero o meno significa che il previsore non vince), e *B* è
la distorsione relativa media di livello.

| Affermazione | Criterio di conferma | Risultato | Verdetto |
|---|---|---|---|
| C1. Il rapporto ρ della LSTM di livello segue la mediana di *w*, calcolata con i soli prezzi (53 serie dello strato «libero»: rapporto massimo/minimo di almeno 1.10, che include USDT/USD) | correlazione di rango di almeno 0.90 | 0.97, intervallo al 95% [0.94, 0.97] | confermata |
| C2. La condizione di discordanza classifica tutte le coppie | tutte le coppie | 12320 su 12320 | identità, verificata nel codice |
| C3. All'interno di ciascuna classe, l'errore in prezzo della LSTM di livello segue quello della passeggiata casuale | correlazione di rango di almeno 0.80 nelle tre classi | 0.77, 0.99, 0.68 | non conclusiva |
| P4. La LSTM di livello non batte la passeggiata casuale in nessuna serie | *S* pari a zero o inferiore in tutte le 56 | nessuna serie con *S* positivo | confermata |
| P5. Con lo scalatore riadattato a ogni fold, il collasso di livello su BTC si riduce | *B* sotto 0.0366 in valore assoluto e *S* sopra -4.4425 | 0.0017 e -1.03 (le 551 date di test della Parte I); 0.0028 e -1.20 (i 799 giorni di calendario dello stesso intervallo) | confermata |
| P6. In finestra mobile la regola sui valori normalizzati piccoli esclude una parte dei giorni | misurata, senza criterio | mediana del 3.7% dei giorni | riportata |

In C3 le tre correlazioni sono, nell'ordine, quelle del cambio contro il real, del cambio contro l'euro e delle
criptoattività. In P5 il programma di valutazione ha applicato il criterio ai 799 giorni di calendario dove il testo del
protocollo diceva le 551 date di test della Parte I; entrambe le letture soddisfano il criterio e la differenza è
registrata come emendamento.

**Il fattore dell'unità per classe di attività** (mediane tra le serie di ciascuna classe; descrittivo, fuori dalle affermazioni del protocollo).

| Grandezza | Contro il real | Contro l'euro | Criptoattività |
|---|---|---|---|
| Serie | 10 | 37 | 9 |
| Fattore *w*, mediana entro ogni serie, finestra mobile | 5.91 | 12.89 | 1.49 |
| Fattore *w*, media entro ogni serie nei giorni sopra il minimo di addestramento, taglio unico 70/30 | 1.34 | 3.88 | 1.01 |
| Giorni esclusi dalla regola, valore normalizzato fino a 0.01 (%) | 4.08 | 4.04 | 2.07 |
| Passeggiata casuale: MAPE in prezzo (%) | 0.70 | 0.39 | 3.83 |
| Passeggiata casuale: MAPE normalizzato (%) | 8.03 | 8.05 | 6.88 |
| Passeggiata casuale: rapporto ρ | 11.70 | 21.72 | 1.70 |
| LSTM di livello: MAPE in prezzo (%) | 1.20 | 0.65 | 9.25 |
| LSTM di livello: MAPE normalizzato (%) | 13.41 | 13.58 | 16.45 |
| LSTM di livello: rapporto ρ | 11.12 | 21.19 | 1.80 |
| LSTM di livello: guadagno *S* | -0.72 | -0.70 | -1.26 |

Con la sola passeggiata casuale, l'unità normalizzata fa delle criptoattività la classe con l'errore più basso, mentre in prezzo il
loro errore è da cinque a dieci volte quello dei tassi di cambio. Sugli otto previsori, 7357 dei 12320 confronti tra
due serie sono ordinati dall'unità normalizzata in modo opposto al prezzo: 944 delle 1540 coppie con la passeggiata
casuale e 859 con la LSTM di livello. La regola che esclude i giorni con valore normalizzato fino a 0.01 elimina una mediana del 3.7% dei giorni (circa il 19.1% nella serie che ne ha di più), e 51 delle 56 serie hanno almeno un giorno così. Contando tutti i giorni in cui il prezzo differisce dal minimo della finestra, gli stessi confronti danno 785 delle 1540 coppie con la passeggiata casuale, 749 con la LSTM di livello e 6265 delle 12320: 51.0% delle coppie con la passeggiata casuale, 48.6% con la LSTM di livello e 50.9% di tutti i confronti, contro 61%, 56% e 60% con la regola del protocollo: l'inversione resta una maggioranza risicata nell'aggregato e scende sotto la metà per la LSTM di livello.

**I sette previsori contro la passeggiata casuale** (test principale dopo la correzione di Holm sulle 56 serie;
"contro" quando la perdita media del previsore è la maggiore).

| Previsore | Guadagno *S*, mediana | Serie con *S* positivo | Rifiuti contro | Rifiuti a favore | Serie nell'insieme di confidenza dei modelli |
|---|---|---|---|---|---|
| Deriva | -0.0013 | 4 | 4 | 0 | 39 |
| ARIMA | -0.0062 | 2 | 13 | 0 | 27 |
| Livellamento esponenziale | -0.0014 | 6 | 1 | 0 | 45 |
| Theta | -0.0008 | 15 | 2 | 0 | 45 |
| NLinear | -0.0168 | 1 | 49 | 0 | 6 |
| LSTM di livello | -0.7195 | 0 | 56 | 0 | 3 |
| LSTM con obiettivo in rendimento logaritmico | -0.0406 | 0 | 50 | 0 | 8 |

Il guadagno *S* della LSTM di livello va da -2.50 a -0.20. L'insieme di confidenza dei modelli (analisi secondaria)
mantiene la passeggiata casuale in tutte le 56 serie. Due analisi fuori dal test principale vanno in senso contrario e
sono riportate: il test di Clark-West, che il protocollo prevedeva solo per ARIMA, unilaterale e senza correzione di
Holm, sotto un'altra ipotesi nulla, rifiuta a favore di ARIMA in 13 delle 56 serie (ne resterebbe una con la correzione di Holm: USDT/USD, una stablecoin); e la sensibilità con finestra espandibile ha un rifiuto a favore di un previsore (deriva, lira turca contro
l'euro). La correzione di Harvey non cambia nessuna delle 392 decisioni del test senza correzione.
## Che cosa si afferma e che cosa no

| Affermato | Non affermato |
|---|---|
| In questo caso le cifre di accuratezza originali provenivano da un'unità normalizzata, e in unità di prezzo la LSTM è peggiore della passeggiata casuale in ogni asset e perdita provati | Che il deep learning non possa aggiungere valore in finanza: la letteratura lo trova in sezioni trasversali di molti asset e in dati del book di negoziazione, che questo studio non tocca |
| In questa riesecuzione l'ordinamento tra gli asset si inverte con l'unità della metrica | Che lo stesso valga per altri asset, altri periodi o un protocollo walk-forward: sono due asset, una partizione fissa 70/30 e una LSTM a uno strato |
| L'accuratezza direzionale è indistinguibile dal caso e sta sotto la regola "sempre al rialzo"; lo Sharpe della strategia eseguita è indistinguibile da zero | Che gli indici di Sharpe siano corretti per test multipli: non lo sono, quattro dei sei intervalli dello Sharpe giornaliero escludono lo zero sul lato positivo (long-cash e compra e mantieni, in entrambi gli asset), il che non sostiene alcuna affermazione di abilità: la differenza appaiata contro compra e mantieni contiene lo zero in entrambi gli asset |
| Nella Parte II, su 56 serie e sotto criteri scritti prima di eseguire, la LSTM di livello non batte la passeggiata casuale in nessuna serie, e il fattore per cui l'unità normalizzata moltiplica l'errore percentuale si può calcolare con i soli prezzi | Che la LSTM di livello sia il meglio che questa architettura può dare: è eseguita con gli iperparametri originali, senza messa a punto; ciò che si afferma è la prestazione storica di queste previsioni in questi periodi |
| Il protocollo della Parte II è stato congelato tramite hash e ancorato da una marca temporale esterna; il registro dell'esecuzione (`part2/parte-ii/saida/execucao.jsonl.gz`) annota il lancio dell'esecuzione dopo di essa, secondo il proprio orologio | Che la Parte II sia una preregistrazione in un registro pubblico: è un protocollo datato tramite hash, scritto dopo che l'autore aveva visto i prezzi e prima di qualsiasi previsione, secondo il registro dell'autore. Le marche temporali mostrano che il protocollo esisteva entro il blocco di ancoraggio; non datano il lancio dell'esecuzione né escludono previsioni precedenti, e l'ordine degli anelli successivi (codice, previsioni, risultati) poggia sul registro dell'autore |
| C1, C2 e P6 sono verifiche e una misura, non previsioni | Che le serie siano state scelte alla cieca: la regola di ammissione (lunghezza minima, dimensione della finestra, soglie) è stata fissata dopo aver visto il fattore dell'unità calcolato con i soli prezzi |
| Ogni numero citato in questa pagina è portato dagli artefatti congelati; con i dati e le previsioni privati, `scripts/derive_results.py` ridetermina la maggior parte dei risultati della Parte I; `part2/parte-ii/numeros_texto.py` riscrive gli aggregati della Parte II dell'articolo dalle tabelle dei risultati distribuite e dal registro di P5, e `tests/test_errata_numbers.py` calcola i conteggi su tutti i giorni; le cifre dello studio originale sono costanti del codice, e i limiti storici sono calcolati da `scripts/historical_bound.py` dalle previsioni archiviate e salvati in `data/historical_bound.json`; in una copia pulita tutti sono caricati dai risultati congelati | Che questa sia una raccomandazione di investimento, o che i costi qui (lineari, da 10 a 25 bps) siano quelli di un mercato reale |

**Congelato, non rideterminabile da terzi.** Entrambe le serie: i file dei prezzi di BTC e di MSFT sono dati del fornitore e
non sono in questo repository (BTC: i termini di CoinMarketCap vietano la ridistribuzione, e l'etichetta CC0 della scheda di
Kaggle non lo sana; MSFT: Yahoo Finance), e i prezzi rettificati cambiano nel tempo (vedi [`data/README.md`](data/README.md),
che spiega come ottenere il file di BTC). Nemmeno gli archivi delle previsioni (`output/predictions.npz` e la sua parte di BTC
`output/predictions_btc.npz`) sono distribuiti, perché contengono la chiusura del periodo di test. Il costo è diretto: senza
scaricare i dati, un terzo non ricalcola i numeri di nessuno dei due asset. Ciò che una copia pulita sostiene è l'integrità
dei file distribuiti e la coerenza interna dei risultati congelati; `derive_results.py` stampa `[carried] BTC block` e
`[carried] MSFT block`, e i test che hanno bisogno dei file assenti sono saltati, ciascuno col nome del file. Chi ottiene i
dati (hash in `data/README.md`) e l'archivio completo (hash in `data/README.md`; messo in `output/predictions.npz`) riottiene
la derivazione dei risultati della Parte I (gli hash, la deviazione di fedeltà, i metadati del campione MSFT e il MASE canonico sono copiati, non ricalcolati). Quattro figure sono distribuite solo in PNG, e restano alcuni prezzi isolati, dichiarati in
[`NOTICE`](NOTICE) e `data/README.md`. I
numeri dello studio originale (10.26%, 16.25%, +0.0064, -0.0322) sono citati da esso: è stato eseguito senza seme fisso.

**Anche la Parte II è un registro congelato.** I file dei prezzi delle 56 serie e i file di previsione per giorno non
sono distribuiti (le previsioni contengono il prezzo osservato o permettono di ricostruirlo); i loro hash sono nella
catena. Ciò che è distribuito è il protocollo, il codice, la catena di hash con le ricevute di marca temporale e le
tabelle dei risultati, da cui gli aggregati citati sopra si ricostruiscono senza alcun dato. Rieseguire le previsioni
richiede i dati, ottenuti dal lettore, e ore di processore (vedi [`part2/README.md`](part2/README.md)).

## Integrità

Un hash di catena SHA-256 sigilla ogni file distribuito, tranne l'articolo, le registrazioni del terminale, le cache, i file dei prezzi di terze parti non distribuiti e i due file che registrano il sigillo stesso (`EXCLUDED_FILES` in `make_provenance.py`), e nessun collegamento simbolico viene seguito (`part2/repo` punta alla radice del pacchetto). L'hash di
catena di questa versione è in [`output/hash-chain.md`](output/hash-chain.md).

```bash
python make_provenance.py --verify
```

La Parte II ha una catena propria, scritta mentre l'esperimento era in esecuzione: protocollo -> codice -> previsioni ->
risultati -> emendamento, ogni anello registra l'hash del precedente, ciascuno con una ricevuta OpenTimestamps. I file in
`part2/` sono byte per byte quelli che hanno ricevuto l'hash, e per questo mantengono i nomi in portoghese e non sono
tradotti.

```bash
cd part2/parte-ii
shasum -a 256 -c CADEIA-3-resultados.sha256 2>&1 | grep -v ': OK$'   # stampa solo l'eccezione: avaliar.log non è distribuito (FAILED open or read)
shasum -a 256 -c CADEIA-4-emenda5.sha256      # protocollo in vigore, la verifica di P5 e la verifica indipendente
shasum -a 256 -c CADEIA-5-numeros-texto.sha256 # gli aggregati citati dall'articolo e lo script che li deriva
ots verify CADEIA-3-resultados.sha256.ots     # richiede il client OpenTimestamps e un nodo Bitcoin o un esploratore di blocchi
```

## Struttura

```text
README*.md              questa pagina in cinque lingue
REPRODUCIBILITY.md      due percorsi, due sigilli, ciò che non può essere rieseguito
run_all.py              unico punto di ingresso (Percorso 1; --full aggiunge il Percorso 2)
make_provenance.py      catena SHA-256: --build scrive il sigillo, --verify lo verifica
configs/run.json        protocollo, semi, hash dei dati
data/                   data/README.md e historical_bound.json (file dei prezzi non distribuiti; come ottenerli)
scripts/                pipeline, addestramento, studio multi-seme, figure, derivazione del Percorso 1
tests/                  protocollo, funzioni di valutazione, risultati congelati, numeri dell'articolo, catena e numeri della Parte II
output/                 risultati congelati, tabelle, figure, il sigillo
part2/                  Parte II, registro congelato: protocollo ed emendamenti, codice, catena di hash e ricevute, tabelle
manifest/               SHA256SUMS.txt, SOURCE-2025.sha256
LICENSES/, NOTICE       licenze e avvisi di terzi
verify_paper_numbers.py verifica i numeri stampati rispetto al testo dell'articolo
docs/                   riferimento del codice congelato, decisioni di architettura (adr/)
assets/                 grafica del README disegnata dal codice (brand/), il marchio del laboratorio, registrazioni del terminale (demo/)
colab/                  notebook di replicazione per Google Colab
.github/                CI, CodeQL, Scorecard, Dependabot e requisiti fissati per hash
SECURITY.md             segnalazione privata e tempi
CONTRIBUTING.md         quali contributi sono utili
REUSE.toml              mappa delle licenze dei file che non possono portare un'intestazione
```

## Autore

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/lab-lockup-dark.png">
  <img src="assets/brand/lab-lockup-light.png" width="300" alt="Codex Hash Research Laboratory">
</picture>

Carlos Ulisses Flores · Codex Hash Research Laboratory, Codex Hash Ltda., Brasile ·
[ORCID 0000-0002-6034-7765](https://orcid.org/0000-0002-6034-7765) · [ulissesflores.com](https://ulissesflores.com) ·
[Lattes](https://lattes.cnpq.br/6905246706890561)

## Citazione

```bibtex
@software{flores_lstm_asset_prediction_sharpe_decoupling,
  author  = {Flores, Carlos Ulisses},
  title   = {Accuracy without economic edge: anatomy of an LSTM price forecaster audited against the random walk},
  year    = {2026},
  version = {1.0.1},
  doi     = {10.5281/zenodo.25532860},
  url     = {https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling}
}
```

Citare il DOI di concetto, che punta sempre alla versione più recente: https://doi.org/10.5281/zenodo.25532860. Vedi anche
[`CITATION.cff`](CITATION.cff).

## Licenza

Codice: Apache-2.0 ([`LICENSE`](LICENSE), [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)). Testo, figure e
risultati derivati dai calcoli dell'autore: CC BY 4.0 ([`LICENSES/CC-BY-4.0.txt`](LICENSES/CC-BY-4.0.txt)). La serie di
BTC ha l'etichetta CC0 su Kaggle, ma l'origine (CoinMarketCap) vieta la ridistribuzione, e i dati di MSFT seguono i termini del fornitore: nessuna delle due serie è distribuita; i pochi prezzi che restano in
`output/` e nel codice (valori isolati e figure raster) non sono coperti da CC BY 4.0 (vedi [`NOTICE`](NOTICE) e [`data/README.md`](data/README.md)).

Il marchio del laboratorio (`assets/brand/lab-lockup-*.png`) non è coperto da nessuna delle due licenze (si veda [`NOTICE`](NOTICE)).

## Riferimenti di ancoraggio

- Hyndman, R. J. & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of
  Forecasting*, 22(4), 679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Diebold, F. X. & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*,
  13(3), 253-263. https://doi.org/10.1080/07350015.1995.10524599
- Pesaran, M. H. & Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business &
  Economic Statistics*, 10(4), 461-465. https://doi.org/10.1080/07350015.1992.10509922
- Hewamalage, H., Ackermann, K. & Bergmeir, C. (2023). Forecast evaluation for data scientists: common pitfalls and best
  practices. *Data Mining and Knowledge Discovery*, 37(2), 788-832. https://doi.org/10.1007/s10618-022-00894-5
- Giacomini, R. & White, H. (2006). Tests of conditional predictive ability. *Econometrica*, 74(6), 1545-1578.
  https://doi.org/10.1111/j.1468-0262.2006.00718.x
- Makridakis, S. et al. (2025). The M6 forecasting competition: bridging the gap between forecasting and investment
  decisions. *International Journal of Forecasting*, 41(4), 1315-1354. https://doi.org/10.1016/j.ijforecast.2024.11.002

## Nota di correzione

2026-12-22. La pagina 36 dell'articolo stampa 945, 858 e 7363 nel controllo che conta tutti i giorni; i conteggi giusti sono 785, 749 e 6265. Le conclusioni restano, con una maggioranza minore. Vedi [`ERRATA.md`](ERRATA.md).
