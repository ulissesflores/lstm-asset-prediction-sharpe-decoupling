# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""The Part II numbers of the paper, and the Part I numbers the other test module does not pin.

Each row of ``PART2_NUMBERS`` and ``PART1_NUMBERS`` is ``(label, number as the paper prints it,
expression)``. The expression is evaluated against the frozen artifacts, already in the unit the
paper prints (percent values are multiplied by 100 inside the expression), rounded to the number
of decimals the paper prints and compared with the printed number. The paper writes decimals with
a comma, thousands with a dot, drops the leading zero of correlations and *p*-values (",97") and
uses the Unicode minus sign in places; the comparison normalizes the sign and nothing else.

Purpose
-------
Lock every measured result of Part II (series counts, class medians of Tables 4 and 5, protocol
verdicts, rejection counts, pair counts, the seed spread and the stratum thresholds) to the
frozen tables, and lock the Part I figures that ``test_paper_numbers.py`` only pins in the
decimal-point notation. A figure that the paper prints and the artifact does not reproduce turns
the matching test red; nothing is loosened or marked as an expected failure.

Inputs
------
``output/results.json``, ``output/multiseed.json`` and ``output/tables/multiseed_metrics.csv``
(Part I); ``part2/parte-ii/saida/resultados/*.csv``,
``part2/parte-ii/saida/texto/numeros-parte-ii.json``, ``part2/parte-ii/saida/logs/*.txt``,
``part2/dados-parte-ii/T-A-m500-k21-lmin1500.csv`` and the frozen protocol (Part II). The price
data and the prediction archives are not distributed: a row that needs one is skipped with a
message.

Outputs
-------
A pytest report; no file is written.

Usage
-----
``python -m pytest tests/test_paper_numbers_part2.py -q`` from the repository root.

Status
------
Post hoc check of the printed numbers against the frozen artifacts.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hash_utils import load_predictions

ROOT = Path(__file__).resolve().parent.parent
P2 = ROOT / "part2" / "parte-ii"
RES = P2 / "saida" / "resultados"
CLASSES = ("cambio-BCB", "cambio-BCE", "cripto")
CLASSIC = ("DR", "AR", "ETS", "TH", "NL")

# Part I: the figures that the decimal-point tests of ``test_paper_numbers.py`` pin as 1.009,
# 9.47 and so on, and the ones it does not pin at all (the raw sample size).
PART1_NUMBERS = [
    ("raw paired observations 1.890", "1.890", "len(pd.read_csv(ROOT / 'data' / 'btc_usd.csv'))"),
    ("observations after warm-up 1.870", "1.870", "BTC['n_obs_after_dropna']"),
    ("train size 1.309", "1.309", "BTC['train_size']"),
    ("test predictions 551", "551", "BTC['n_test_predictions']"),
    ("common-support days 550", "550", "dsB['n_days']"),
    (
        "MSFT normalized MAPE, lowest seed 9,47",
        "9,47",
        "MM[MM.asset == 'MSFT'].mape_norm_pct.min()",
    ),
    (
        "MSFT normalized MAPE, highest seed 18,03",
        "18,03",
        "MM[MM.asset == 'MSFT'].mape_norm_pct.max()",
    ),
    ("unit factor BTC, lowest seed 1,009", "1,009", "fB.min()"),
    ("unit factor BTC, highest seed 1,011", "1,011", "fB.max()"),
    ("unit factor MSFT, lowest seed 1,173", "1,173", "fM.min()"),
    ("unit factor MSFT, highest seed 1,182", "1,182", "fM.max()"),
    ("flip threshold, lowest seed 1,16", "1,16", "thr.min()"),
    ("flip threshold, highest seed 1,17", "1,17", "thr.max()"),
    ("price ratio, unit-only seeds, lowest 1,01", "1,01", "pr[unit_only].min()"),
    ("price ratio, unit-only seeds, highest 1,16", "1,16", "pr[unit_only].max()"),
    ("price ratio, BTC loses in both units, lowest 1,21", "1,21", "pr[neither].min()"),
    ("seeds where the unit alone creates the order 7", "7", "int(unit_only.sum())"),
    ("seeds where BTC wins in both units 9", "9", "int(both.sum())"),
    ("seeds where BTC loses in both units 4", "4", "int(neither.sum())"),
    ("seeds where BTC is lower in the normalized unit 16", "16", "int(lower.sum())"),
    ("bound on the original BTC price MAPE, lower 9,9%", "9,9%", "HBA['BTC'] / HB['BTC']['w_max']"),
    (
        "bound on the original BTC price MAPE, upper 10,2%",
        "10,2%",
        "HBA['BTC'] / HB['BTC']['w_min']",
    ),
    (
        "bound on the original MSFT price MAPE, lower 12,0%",
        "12,0%",
        "HBA['MSFT'] / HB['MSFT']['w_max']",
    ),
    (
        "bound on the original MSFT price MAPE, upper 14,4%",
        "14,4%",
        "HBA['MSFT'] / HB['MSFT']['w_min']",
    ),
    ("test-day factor range BTC, lowest 1,003", "1,003", "HB['BTC']['w_min']"),
    ("test-day factor range BTC, highest 1,037", "1,037", "HB['BTC']['w_max']"),
    ("test-day factor range MSFT, lowest 1,125", "1,125", "HB['MSFT']['w_min']"),
    ("test-day factor range MSFT, highest 1,357", "1,357", "HB['MSFT']['w_max']"),
    (
        "test days above the training maximum, BTC 144",
        "144",
        "HB['BTC']['n_days_above_training_maximum']",
    ),
    (
        "test days above the training maximum, MSFT 550",
        "550",
        "HB['MSFT']['n_days_above_training_maximum']",
    ),
    ("USDT/USD rho, ETS 23,6", "23,6", "USDT['ETS']"),
    ("USDT/USD rho, NLinear 108,4", "108,4", "USDT['NL']"),
    ("naive wins in every seed, BTC 20", "20", "int((MMB.mape_price_pct > nbB_mape).sum())"),
    ("naive wins in every seed, MSFT 20", "20", "int((MMM.mape_price_pct > nbM_mape).sum())"),
    ("MAPE ratio model/naive, BTC, rounds to 3", "3", "nbB['model_price']['mape_pct'] / nbB_mape"),
    ("MAPE ratio model/naive, MSFT, rounds to 7", "7", "nbM['model_price']['mape_pct'] / nbM_mape"),
    (
        "level gain S of the Part I network, seed 42, -4,44",
        "\u22124,44",
        "1 - nbB['model_price']['mae'] / nbB['naive_price']['mae']",
    ),
    (
        "level bias B of the Part I network, seed 42, -0,0732 (predictions)",
        "\u22120,0732",
        "float(((NPZ['BTC_pred_price'] - NPZ['BTC_true_price']) / NPZ['BTC_true_price']).mean())",
    ),
    (
        "lag-1 autocorrelation of the BTC squared-loss differential ,96",
        ",96",
        "lag1(loss_diff('BTC'))",
    ),
    (
        "level bias B of the Part I network, seed 42, -0,0732 (frozen protocol)",
        "\u22120,0732",
        "float(re.search(r'vi\u00e9s B = \u2212([\\d,]+)', PROTO)[1].replace(',', '.')) * -1",
    ),
]

PART2_NUMBERS = [
    # --- the sample: abstract, Section 3.2 and Table 4, row "Series"
    ("series 56", "56", "len(A)"),
    ("candidates 74", "74", "len(CAND)"),
    ("BCB currencies 10", "10", "(CAND.classe == 'cambio-BCB').sum()"),
    ("ECB currencies 41", "41", "(CAND.classe == 'cambio-BCE').sum()"),
    ("crypto files 23", "23", "(CAND.classe == 'cripto').sum()"),
    ("admitted against the real 10", "10", "(A.classe == 'cambio-BCB').sum()"),
    ("admitted against the euro 37", "37", "(A.classe == 'cambio-BCE').sum()"),
    ("admitted crypto-assets 9", "9", "(A.classe == 'cripto').sum()"),
    ("excluded short crypto-assets 14", "14", "(CAND.estrato == 'fora (curta)').sum()"),
    ("excluded constant window 4", "4", "(CAND.estrato == 'fora (janela constante)').sum()"),
    ("pegged stratum 3", "3", "(A.estrato == 'atrelada').sum()"),
    ("free stratum 53", "53", "(A.estrato == 'livre').sum()"),
    ("forecast days 268.143", "268.143", "A.n_dias.sum()"),
    ("folds 12.802", "12.802", "A.dobras.sum()"),
    (
        "network folds 128.020",
        "128.020",
        "A.dobras.sum() * NETS.groupby('previsor').n_sementes.first().sum()",
    ),
    ("network folds that failed 0", "0", "M[M.previsor.isin(['LN', 'LR'])].falhas_dobras.sum()"),
    ("pairs of series 1.540", "1.540", "len(A) * (len(A) - 1) // 2"),
    ("pairs of series, aggregate 1.540", "1.540", "N['pares']['por_previsor']"),
    ("comparisons 12.320", "12.320", "len(A) * (len(A) - 1) // 2 * M.previsor.nunique()"),
    ("comparisons classified by C2 12.320", "12.320", "TC['C2']['pares_classificados']"),
    # --- Section 9: what the stratum rule and the cut-offs left out
    ("pegged threshold falls above the kuna 1,087", "1,087", "cand('EUR/HRK', 'max_sobre_min')"),
    (
        "pegged threshold falls below the Maltese lira 1,142",
        "1,142",
        "cand('EUR/MTL', 'max_sobre_min')",
    ),
    ("first admitted free series, the tolar 1,283", "1,283", "cand('EUR/SIT', 'max_sobre_min')"),
    (
        "crypto-assets within 110 observations of the cut-off 4",
        "4",
        "((CAND.estrato == 'fora (curta)') & (CAND.n > 1500 - 110)).sum()",
    ),
    # --- Section 6.1: unit factor, undefined days, Table 4
    ("C1 series 53", "53", "TC['C1']['n_series']"),
    ("C1 rank correlation ,97", ",97", "TC['C1']['spearman']"),
    ("C1 interval lower ,94", ",94", "TC['C1']['ic95_estacionario'][0]"),
    ("C1 interval upper ,97", ",97", "TC['C1']['ic95_estacionario'][1]"),
    ("w rolling median against the real 5,91", "5,91", "ca('w_mediana_calc', 'cambio-BCB')"),
    ("w rolling median against the euro 12,89", "12,89", "ca('w_mediana_calc', 'cambio-BCE')"),
    ("w rolling median crypto 1,49", "1,49", "ca('w_mediana_calc', 'cripto')"),
    ("w single-split median against the real 1,34", "1,34", "ca('w_corte_unico', 'cambio-BCB')"),
    ("w single-split median against the euro 3,88", "3,88", "ca('w_corte_unico', 'cambio-BCE')"),
    ("w single-split median crypto 1,01", "1,01", "ca('w_corte_unico', 'cripto')"),
    ("w median of the Danish krone 469", "469", "ser('EUR/DKK', 'w_mediana_calc')"),
    ("w median of Tether 26", "26", "ser('USDT/USD', 'w_mediana_calc')"),
    ("undefined days against the real 4,08", "4,08", "ca('dias_indefinidos_pct', 'cambio-BCB')"),
    ("undefined days against the euro 4,04", "4,04", "ca('dias_indefinidos_pct', 'cambio-BCE')"),
    ("undefined days crypto 2,07", "2,07", "ca('dias_indefinidos_pct', 'cripto')"),
    ("undefined days, median of the series 3,7%", "3,7%", "A.dias_indefinidos_pct.median()"),
    ("undefined days, maximum 19,1%", "19,1%", "A.dias_indefinidos_pct.max()"),
    ("series with at least one undefined day 51", "51", "(A.dias_indefinidos_n > 0).sum()"),
    ("naive MAPE in price, against the real 0,70", "0,70", "100 * cm('RW', 'mape', 'cambio-BCB')"),
    ("naive MAPE in price, against the euro 0,39", "0,39", "100 * cm('RW', 'mape', 'cambio-BCE')"),
    ("naive MAPE in price, crypto 3,83", "3,83", "100 * cm('RW', 'mape', 'cripto')"),
    (
        "naive normalized MAPE, against the real 8,03",
        "8,03",
        "100 * cm('RW', 'mape_n_def', 'cambio-BCB')",
    ),
    (
        "naive normalized MAPE, against the euro 8,05",
        "8,05",
        "100 * cm('RW', 'mape_n_def', 'cambio-BCE')",
    ),
    ("naive normalized MAPE, crypto 6,88", "6,88", "100 * cm('RW', 'mape_n_def', 'cripto')"),
    (
        "network MAPE in price, against the real 1,20",
        "1,20",
        "100 * cm('LN', 'mape', 'cambio-BCB')",
    ),
    (
        "network MAPE in price, against the euro 0,65",
        "0,65",
        "100 * cm('LN', 'mape', 'cambio-BCE')",
    ),
    ("network MAPE in price, crypto 9,25", "9,25", "100 * cm('LN', 'mape', 'cripto')"),
    (
        "network normalized MAPE, against the real 13,41",
        "13,41",
        "100 * cm('LN', 'mape_n_def', 'cambio-BCB')",
    ),
    (
        "network normalized MAPE, against the euro 13,58",
        "13,58",
        "100 * cm('LN', 'mape_n_def', 'cambio-BCE')",
    ),
    ("network normalized MAPE, crypto 16,45", "16,45", "100 * cm('LN', 'mape_n_def', 'cripto')"),
    ("network ratio rho, against the real 11,12", "11,12", "cm('LN', 'rho', 'cambio-BCB')"),
    ("network ratio rho, against the euro 21,19", "21,19", "cm('LN', 'rho', 'cambio-BCE')"),
    ("network ratio rho, crypto 1,80", "1,80", "cm('LN', 'rho', 'cripto')"),
    ("network gain S, against the real -0,718", "\u22120,718", "cm('LN', 'S', 'cambio-BCB')"),
    ("network gain S, against the euro -0,701", "\u22120,701", "cm('LN', 'S', 'cambio-BCE')"),
    ("network gain S, crypto -1,260", "\u22121,260", "cm('LN', 'S', 'cripto')"),
    (
        "return-target network gain S, against the real -0,037",
        "\u22120,037",
        "cm('LR', 'S', 'cambio-BCB')",
    ),
    (
        "return-target network gain S, against the euro -0,036",
        "\u22120,036",
        "cm('LR', 'S', 'cambio-BCE')",
    ),
    ("return-target network gain S, crypto -0,223", "\u22120,223", "cm('LR', 'S', 'cripto')"),
    ("naive ratio rho, against the real 11,70", "11,70", "cm('RW', 'rho', 'cambio-BCB')"),
    ("naive ratio rho, against the euro 21,72", "21,72", "cm('RW', 'rho', 'cambio-BCE')"),
    ("naive ratio rho, crypto 1,70", "1,70", "cm('RW', 'rho', 'cripto')"),
    ("abstract: factor against the real 12", "12", "cm('RW', 'rho', 'cambio-BCB')"),
    ("abstract: factor against the euro 22", "22", "cm('RW', 'rho', 'cambio-BCE')"),
    ("abstract: factor crypto 1,7", "1,7", "cm('RW', 'rho', 'cripto')"),
    (
        "naive ratio rho with undefined days counted, against the real 25,59",
        "25,59",
        "cm('RW', 'rho_sens', 'cambio-BCB')",
    ),
    (
        "naive ratio rho with undefined days counted, against the euro 42,52",
        "42,52",
        "cm('RW', 'rho_sens', 'cambio-BCE')",
    ),
    (
        "naive ratio rho with undefined days counted, crypto 2,37",
        "2,37",
        "cm('RW', 'rho_sens', 'cripto')",
    ),
    # --- Section 6.1: C2 and pair counts
    ("discordant comparisons 7.357", "7.357", "len(D)"),
    ("discordant comparisons share 60%", "60%", "100 * len(D) / (len(A) * (len(A) - 1) // 2 * 8)"),
    ("discordant pairs, naive 944", "944", "(D.previsor == 'RW').sum()"),
    ("discordant pairs, naive share 61%", "61%", "100 * (D.previsor == 'RW').sum() / 1540"),
    ("discordant pairs, network 859", "859", "(D.previsor == 'LN').sum()"),
    ("discordant pairs, network share 56%", "56%", "100 * (D.previsor == 'LN').sum() / 1540"),
    # --- Section 6.1: C3
    (
        "C3 rank correlation against the real ,77",
        ",77",
        "TC['C3']['spearman_por_classe']['cambio-BCB']",
    ),
    (
        "C3 rank correlation against the euro ,99",
        ",99",
        "TC['C3']['spearman_por_classe']['cambio-BCE']",
    ),
    ("C3 rank correlation crypto ,68", ",68", "TC['C3']['spearman_por_classe']['cripto']"),
    (
        "C3 interval against the euro, lower ,98",
        ",98",
        "TC['C3']['ic95_estacionario']['cambio-BCE'][0]",
    ),
    (
        "C3 interval against the euro, upper ,99",
        ",99",
        "TC['C3']['ic95_estacionario']['cambio-BCE'][1]",
    ),
    (
        "C3 interval against the real, lower ,59",
        ",59",
        "TC['C3']['ic95_estacionario']['cambio-BCB'][0]",
    ),
    (
        "C3 interval against the real, upper ,94",
        ",94",
        "TC['C3']['ic95_estacionario']['cambio-BCB'][1]",
    ),
    ("C3 interval crypto, lower ,45", ",45", "TC['C3']['ic95_estacionario']['cripto'][0]"),
    ("C3 interval crypto, upper ,87", ",87", "TC['C3']['ic95_estacionario']['cripto'][1]"),
    # --- Section 6.2: P4 and the level network
    ("P4 series with S above zero 0", "0", "TC['P4']['series_com_S_positivo']"),
    ("level network S at most zero in 56 series", "56", "(M[M.previsor == 'LN'].S <= 0).sum()"),
    ("level network S, median -0,72", "\u22120,72", "pm('LN', 'S')"),
    ("level network S, lowest -2,50", "\u22122,50", "M[M.previsor == 'LN'].S.min()"),
    ("level network S, highest -0,20", "\u22120,20", "M[M.previsor == 'LN'].S.max()"),
    ("level network error above the naive, median 72%", "72%", "-100 * pm('LN', 'S')"),
    ("return-target network S, median -0,041", "\u22120,041", "pm('LR', 'S')"),
    ("highest S of any classic forecaster 0,070", "0,070", "M[M.previsor.isin(CLASSIC)].S.max()"),
    # --- Section 6.2 and Table 5: one row per forecaster (median S, S above zero, Holm, MCS)
    ("Table 5 drift S median -0,0013", "\u22120,0013", "pm('DR', 'S')"),
    ("Table 5 drift S above zero 4", "4", "spos('DR')"),
    ("Table 5 drift rejections against 4", "4", "contra('DR')"),
    ("Table 5 drift in the confidence set 39", "39", "mcs('DR')"),
    ("Table 5 ARIMA S median -0,0062", "\u22120,0062", "pm('AR', 'S')"),
    ("Table 5 ARIMA S above zero 2", "2", "spos('AR')"),
    ("Table 5 ARIMA rejections against 13", "13", "contra('AR')"),
    ("Table 5 ARIMA in the confidence set 27", "27", "mcs('AR')"),
    ("Table 5 exponential smoothing S median -0,0014", "\u22120,0014", "pm('ETS', 'S')"),
    ("Table 5 exponential smoothing S above zero 6", "6", "spos('ETS')"),
    ("Table 5 exponential smoothing rejections against 1", "1", "contra('ETS')"),
    ("Table 5 exponential smoothing in the confidence set 45", "45", "mcs('ETS')"),
    ("Table 5 Theta S median -0,0008", "\u22120,0008", "pm('TH', 'S')"),
    ("Table 5 Theta S above zero 15", "15", "spos('TH')"),
    ("Table 5 Theta rejections against 2", "2", "contra('TH')"),
    ("Table 5 Theta in the confidence set 45", "45", "mcs('TH')"),
    ("Table 5 NLinear S median -0,0168", "\u22120,0168", "pm('NL', 'S')"),
    ("Table 5 NLinear S above zero 1", "1", "spos('NL')"),
    ("Table 5 NLinear rejections against 49", "49", "contra('NL')"),
    ("Table 5 NLinear in the confidence set 6", "6", "mcs('NL')"),
    ("Table 5 level network S median -0,7195", "\u22120,7195", "pm('LN', 'S')"),
    ("Table 5 level network S above zero 0", "0", "spos('LN')"),
    ("Table 5 level network rejections against 56", "56", "contra('LN')"),
    ("Table 5 level network in the confidence set 3", "3", "mcs('LN')"),
    ("Table 5 return-target network S median -0,0406", "\u22120,0406", "pm('LR', 'S')"),
    ("Table 5 return-target network S above zero 0", "0", "spos('LR')"),
    ("Table 5 return-target network rejections against 50", "50", "contra('LR')"),
    ("Table 5 return-target network in the confidence set 8", "8", "mcs('LR')"),
    ("Table 5 naive in the confidence set 56", "56", "mcs('RW')"),
    (
        "rejections in favor of any forecaster 0",
        "0",
        "int(((T.p_holm < 0.05) & (T.dbar < 0)).sum())",
    ),
    # --- Section 6.2: the four analyses outside the main test
    ("Clark-West rejections in favor of ARIMA 13", "13", "T.cw_rejeita_5pct.eq(True).sum()"),
    (
        "Clark-West rejections, against the real 8",
        "8",
        "T[T.classe == 'cambio-BCB'].cw_rejeita_5pct.eq(True).sum()",
    ),
    ("Clark-West rejections surviving Holm 1", "1", "holm_count(T[T.previsor == 'AR'].cw_p)"),
    ("expanding-window rejections in favor 1", "1", "EXPA.rejeita_a_favor_5pct.sum()"),
    (
        "class-mean test, network p below ,001 in six cases 6",
        "6",
        "((EXPL.previsor.isin(['LN', 'LR'])) & (EXPL.p < 0.001)).sum()",
    ),
    ("tests without Holm 392", "392", "len(T)"),
    ("Harvey correction changes decisions 0", "0", "((T.p < 0.05) != (T.p_hln < 0.05)).sum()"),
    (
        "conditional test rejects for the level network 56",
        "56",
        "(T[T.previsor == 'LN'].gw_p < 0.05).sum()",
    ),
    (
        "conditional test rejects for the return-target network 56",
        "56",
        "(T[T.previsor == 'LR'].gw_p < 0.05).sum()",
    ),
    # --- Section 6.3: P5
    ("P5 bias limit 0,0366", "0,0366", "TC['P5']['limite_B']"),
    ("P5 gain limit -4,4425", "\u22124,4425", "TC['P5']['limite_S']"),
    ("P5 bias on the 551 dates 0,0017", "0,0017", "N['p5']['551']['B']"),
    ("P5 gain on the 551 dates -1,03", "\u22121,03", "N['p5']['551']['S']"),
    ("P5 bias on the 799 days 0,0028", "0,0028", "TC['P5']['B']"),
    ("P5 gain on the 799 days -1,20", "\u22121,20", "TC['P5']['S']"),
    ("P5 days 799", "799", "TC['P5']['n_dias']"),
    ("P5 test dates of Part I 551", "551", "int(re.search(r'protocolo\\): n=(\\d+)', LOG_P5)[1])"),
    # --- Section 9: seed spread
    (
        "seed range of the level network, median 0,68%",
        "0,68%",
        "100 * pm('LN', 'faixa_sementes_media')",
    ),
    (
        "seed range of the return-target network, median 0,27%",
        "0,27%",
        "100 * pm('LR', 'faixa_sementes_media')",
    ),
]

ROWS = PART1_NUMBERS + PART2_NUMBERS


def _parse(token: str) -> tuple[float, int]:
    """Parse a printed number into ``(value, decimals)``.

    The paper writes ``7.649`` for 7649, ``0,018`` for 0.018, ``,97`` for 0.97 and the Unicode
    minus sign in front of negative values; percent signs are typography, not value.

    Parameters
    ----------
    token : str
        The number exactly as the paper prints it.

    Returns
    -------
    tuple[float, int]
        The value and the number of decimals the paper prints.
    """
    text = token.rstrip("%").replace("\u2212", "-").lstrip("+")
    if "," in text:
        decimals = len(text.split(",")[1])
        return float(text.replace(".", "").replace(",", ".")), decimals
    return float(text.replace(".", "")), 0


def _lag1(series: np.ndarray) -> float:
    """Return the lag-1 autocorrelation of a series (Pearson correlation with its own lag).

    Parameters
    ----------
    series : np.ndarray
        The series.

    Returns
    -------
    float
        Correlation between ``series[1:]`` and ``series[:-1]``.
    """
    return float(np.corrcoef(series[1:], series[:-1])[0, 1])


def _squared_loss_differential(npz, asset: str) -> np.ndarray:
    """Return the squared-loss differential, model minus naive, on the common support.

    Parameters
    ----------
    npz : numpy.lib.npyio.NpzFile
        The frozen predictions.
    asset : str
        ``"BTC"`` or ``"MSFT"``.

    Returns
    -------
    np.ndarray
        ``(model - actual)**2 - (naive - actual)**2``, with the naive forecast the previous close.
    """
    true, pred = npz[f"{asset}_true_price"], npz[f"{asset}_pred_price"]
    return (pred[1:] - true[1:]) ** 2 - (true[:-1] - true[1:]) ** 2


def _holm_count(pvalues: pd.Series, alpha: float = 0.05) -> int:
    """Count the rejections of Holm's step-down procedure over a family of p-values.

    Parameters
    ----------
    pvalues : pd.Series
        The raw p-values of the family.
    alpha : float
        Family-wise level.

    Returns
    -------
    int
        Number of hypotheses rejected.
    """
    ordered = np.sort(pvalues.to_numpy(dtype=float))
    size = len(ordered)
    rejected = 0
    for rank, p in enumerate(ordered):
        if p > alpha / (size - rank):
            break
        rejected += 1
    return rejected


def _part2_namespace() -> dict:
    """Load the Part II tables and the helpers that the expressions use.

    Returns
    -------
    dict
        Names of the tables (``A``, ``M``, ``T``, ``D``, ``CAND``, ...) and of the helpers
        (``ca``, ``cm``, ``pm``, ``spos``, ``contra``, ``mcs``, ``ser``, ``cand``, ``holm_count``).
    """
    a, m, t, d = (
        pd.read_csv(RES / f"{n}.csv") for n in ("T-A", "T-B-metricas", "T-B-testes", "T-D")
    )
    mcs_table = pd.read_csv(RES / "secundario-MCS.csv")
    cand = pd.read_csv(ROOT / "part2" / "dados-parte-ii" / "T-A-m500-k21-lmin1500.csv")
    tc = pd.read_csv(RES / "T-C.csv")
    numbers = json.loads(
        (P2 / "saida" / "texto" / "numeros-parte-ii.json").read_text(encoding="utf-8")
    )

    def ca(col: str, cls: str) -> float:
        """Return the median of a T-A column over the series of a class."""
        return float(a[a.classe == cls][col].median())

    def cm(prev: str, col: str, cls: str) -> float:
        """Return the median of a T-B column over the series of a class, for one forecaster."""
        return float(m[(m.previsor == prev) & (m.classe == cls)][col].median())

    def pm(prev: str, col: str) -> float:
        """Return the median of a T-B column over the 56 series, for one forecaster."""
        return float(m[m.previsor == prev][col].median())

    def spos(prev: str) -> int:
        """Return the number of series where the forecaster has a gain above zero."""
        return int((m[m.previsor == prev].S > 0).sum())

    def contra(prev: str) -> int:
        """Return the Holm rejections against the forecaster (its loss is larger)."""
        return int(((t.previsor == prev) & (t.p_holm < 0.05) & (t.dbar > 0)).sum())

    def mcs(prev: str) -> int:
        """Return the number of series where the forecaster is in the confidence set."""
        return int(mcs_table[mcs_table.previsor == prev].no_conjunto_10pct.sum())

    def ser(name: str, col: str) -> float:
        """Return a T-A value of one admitted series, by the series name."""
        return float(a[a.serie == name][col].iloc[0])

    def cnd(name: str, col: str) -> float:
        """Return a candidate-list value of one series, by the series name."""
        return float(cand[cand.serie == name][col].iloc[0])

    return {
        "A": a,
        "M": m,
        "T": t,
        "D": d,
        "CAND": cand,
        "MCS": mcs_table,
        "EXPA": pd.read_csv(RES / "sensibilidade-expansiva.csv"),
        "EXPL": pd.read_csv(RES / "exploratorio-teste-medio-por-classe.csv"),
        "NETS": m[m.previsor.isin(["LN", "LR"])],
        "N": numbers,
        "TC": {row.afirmacao: json.loads(row.detalhe) for row in tc.itertuples()},
        "LOG_P5": (P2 / "saida" / "logs" / "p5-datas-parte-i.txt").read_text(encoding="utf-8"),
        "CLASSIC": list(CLASSIC),
        "ca": ca,
        "cm": cm,
        "pm": pm,
        "spos": spos,
        "contra": contra,
        "mcs": mcs,
        "ser": ser,
        "cand": cnd,
        "holm_count": _holm_count,
    }


def _part1_namespace() -> dict:
    """Load the Part I artifacts and derive the per-seed unit factors.

    Returns
    -------
    dict
        ``BTC``, ``MSFT``, the common-support blocks, the multi-seed table ``MM`` and the per-seed
        series ``fB``, ``fM`` (unit factors), ``pr`` (price ratio BTC/MSFT), ``thr`` (flip
        threshold) and the three boolean masks that classify the 20 seeds.
    """
    results = json.loads((ROOT / "output" / "results.json").read_text(encoding="utf-8"))
    btc, msft = results["assets"]["BTC"], results["assets"]["MSFT"]
    table = pd.read_csv(ROOT / "output" / "tables" / "multiseed_metrics.csv")
    mmb = table[table["asset"] == "BTC"].set_index("seed")
    mmm = table[table["asset"] == "MSFT"].set_index("seed")
    f_btc = mmb["mape_norm_pct"] / mmb["mape_price_pct"]
    f_msft = mmm["mape_norm_pct"] / mmm["mape_price_pct"]
    price_ratio = mmb["mape_price_pct"] / mmm["mape_price_pct"]
    lower = mmb["mape_norm_pct"] < mmm["mape_norm_pct"]
    _hb = json.loads((ROOT / "data" / "historical_bound.json").read_text(encoding="utf-8"))
    _tb = pd.read_csv(RES / "T-B-metricas.csv")
    _usdt = _tb[_tb.serie == "USDT/USD"].set_index("previsor")["rho"].to_dict()
    return {
        "BTC": btc,
        "MSFT": msft,
        "MM": table,
        "MMB": mmb,
        "MMM": mmm,
        "nbB": btc["naive_baseline_common_support"],
        "nbM": msft["naive_baseline_common_support"],
        "nbB_mape": btc["naive_baseline_common_support"]["naive_price"]["mape_pct"],
        "nbM_mape": msft["naive_baseline_common_support"]["naive_price"]["mape_pct"],
        "dsB": btc["directional_symmetric"],
        "fB": f_btc,
        "fM": f_msft,
        "pr": price_ratio,
        "thr": f_msft / f_btc,
        "lower": lower,
        "both": price_ratio < 1,
        "unit_only": (price_ratio > 1) & lower,
        "neither": ~lower,
        "PROTO": (ROOT / "part2" / "protocolo-parte-ii" / "PROTOCOLO-PARTE-II.md").read_text(
            encoding="utf-8"
        ),
        "NPZ": load_predictions(ROOT),
        "HB": _hb["assets"],
        "HBA": _hb["archived_normalized_mape_pct"],
        "USDT": _usdt,
        "lag1": _lag1,
        "ROOT": ROOT,
        "pd": pd,
        "re": re,
    }


@pytest.fixture(scope="module")
def ns() -> dict:
    """Return the names the table expressions use, loaded from the frozen artifacts."""
    names = {**_part1_namespace(), **_part2_namespace()}
    names["loss_diff"] = lambda asset: _squared_loss_differential(names["NPZ"], asset)
    return names


@pytest.mark.parametrize(("label", "token", "expr"), ROWS, ids=[row[0] for row in ROWS])
def test_printed_number_matches_artifact(ns, label, token, expr):
    """The number the paper prints equals the artifact value rounded the way the paper rounds."""
    if ("NPZ[" in expr or "loss_diff(" in expr) and "BTC_true_price" not in ns["NPZ"].files:
        pytest.skip("needs the BTC predictions archive, which is not distributed")
    if "btc_usd.csv" in expr and not (ROOT / "data" / "btc_usd.csv").is_file():
        pytest.skip("needs data/btc_usd.csv, which is not distributed (see data/README.md)")
    value = eval(expr, ns)  # noqa: S307  (expressions are the table above)
    printed, decimals = _parse(token)
    assert float(f"{value:.{decimals}f}") == printed, (label, value)


def test_every_row_is_distinct():
    """No label repeats: a duplicated label would hide one of the rows in the report."""
    labels = [row[0] for row in ROWS]
    assert len(labels) == len(set(labels))


def test_stratum_rule_follows_the_threshold(ns):
    """The pegged stratum is exactly the admitted series whose max/min ratio is below 1,10."""
    cand = ns["CAND"]
    admitted = cand[cand.estrato.isin(["livre", "atrelada"])]
    assert set(admitted[admitted.max_sobre_min < 1.10].estrato) == {"atrelada"}
    assert set(admitted[admitted.max_sobre_min >= 1.10].estrato) == {"livre"}
    pegged = admitted[admitted.estrato == "atrelada"].serie
    assert sorted(pegged) == ["EUR/CYP", "EUR/DKK", "EUR/HRK"]


def test_excluded_series_are_the_ones_the_paper_names(ns):
    """The 14 short crypto-assets and the 4 constant-window currencies are the listed ones."""
    cand = ns["CAND"]
    short = cand[cand.estrato == "fora (curta)"]
    assert sorted(short.serie.str.split("/").str[0]) == sorted(
        "AAVE ADA ATOM BNB CRO DOT EOS LINK MIOTA SOL TRX UNI USDC WBTC".split()
    )
    near = short[short.n > 1500 - 110].serie.str.split("/").str[0]
    assert sorted(near) == ["BNB", "EOS", "MIOTA", "TRX"]
    constant = cand[cand.estrato == "fora (janela constante)"].serie
    assert sorted(constant) == ["EUR/BGN", "EUR/EEK", "EUR/LTL", "EUR/MTL"]


def test_sample_dates_and_largest_undefined_share(ns):
    """The forecast period runs from January 2001 to November 2026; the Slovak koruna peaks."""
    series, units = ns["N"]["series"], ns["A"]
    assert str(series["inicio_min"]).startswith("2001-01")
    assert str(series["fim_max"]).startswith("2026-11")
    assert units.loc[units.dias_indefinidos_pct.idxmax(), "serie"] == "EUR/SKK"
    assert units.loc[units.w_mediana_calc.idxmax(), "serie"] == "EUR/DKK"


def test_c2_has_no_ties_and_no_exception(ns):
    """C2 classifies every comparison, with no tie and none outside the condition."""
    c2 = ns["TC"]["C2"]
    assert (c2["empates"], c2["fora_da_condicao"]) == (0, 0)
    assert c2["veredito"] == "confirma"


def test_unit_orders_crypto_lowest_for_the_naive_and_highest_for_the_network(ns):
    """With the naive reference the normalized unit makes crypto the lowest-error class."""
    cm = ns["cm"]
    naive = {c: cm("RW", "mape_n_def", c) for c in CLASSES}
    assert naive["cripto"] < min(naive["cambio-BCB"], naive["cambio-BCE"])
    for col in ("mape", "mape_n_def"):
        network = {c: cm("LN", col, c) for c in CLASSES}
        assert network["cripto"] > max(network["cambio-BCB"], network["cambio-BCE"])
    ratios = [cm("RW", "mape", "cripto") / cm("RW", "mape", c) for c in CLASSES[:2]]
    assert 5 <= min(ratios) and max(ratios) <= 10


def test_the_two_exchange_classes_are_indistinguishable_in_the_normalized_unit(ns):
    """The naive normalized MAPE of the two exchange classes differs by less than 0,05 point."""
    cm = ns["cm"]
    gap = cm("RW", "mape_n_def", "cambio-BCE") - cm("RW", "mape_n_def", "cambio-BCB")
    assert abs(100 * gap) < 0.05


def test_class_order_of_w_is_the_same_in_both_schemes(ns):
    """The order of the classes by the median of w is the same with rolling and single split."""
    ca = ns["ca"]
    for col in ("w_mediana_calc", "w_corte_unico"):
        values = {c: ca(col, c) for c in CLASSES}
        assert values["cripto"] < values["cambio-BCB"] < values["cambio-BCE"]


def test_main_test_never_rejects_in_favor_and_c1_scope(ns):
    """No forecaster wins after Holm; the 56 tests of each forecaster form one family."""
    tests = ns["T"]
    assert not ((tests.p_holm < 0.05) & (tests.dbar < 0)).any()
    assert (tests.groupby("previsor").size() == 56).all()


def test_exploratory_class_tests_reject_where_the_paper_says(ns):
    """Class-mean tests at 5% without correction: the pairs the paper lists, and no other."""
    expl = ns["EXPL"]
    hit = expl[(expl.p < 0.05) & (expl.dbar > 0) & ~expl.previsor.isin(["LN", "LR"])]
    assert set(zip(hit.classe, hit.previsor, strict=True)) == {
        ("cambio-BCE", "DR"),
        ("cambio-BCE", "ETS"),
        ("cambio-BCE", "TH"),
        ("cambio-BCE", "NL"),
        ("cambio-BCB", "AR"),
        ("cambio-BCB", "NL"),
        ("cripto", "DR"),
        ("cripto", "AR"),
        ("cripto", "NL"),
    }
    assert (expl[expl.previsor.isin(["LN", "LR"])].p < 0.001).all()


def test_expanding_window_rejection_is_the_drift_on_the_lira_against_the_euro(ns):
    """The one rejection in favor under the expanding window is the drift on EUR/TRY."""
    expa = ns["EXPA"]
    won = expa[expa.rejeita_a_favor_5pct.eq(True)]
    assert list(zip(won.serie, won.previsor, strict=True)) == [("EUR/TRY", "DR")]
    assert set(expa.previsor) == {"DR", "AR", "NL"}


def test_clark_west_survivor_of_holm_is_tether(ns):
    """After Holm over the 56 series the only Clark-West rejection left is Tether's."""
    arima = ns["T"][ns["T"].previsor == "AR"].sort_values("cw_p")
    assert arima.iloc[0].serie == "USDT/USD"
    assert ns["N"]["laudo"]["cw_holm56"] == ["cripto:USDT/USD"]


def test_tether_has_the_most_classic_forecasters_with_a_positive_gain(ns):
    """Tether is the series where most classic forecasters have a positive gain."""
    m = ns["M"]
    positive = m[m.previsor.isin(CLASSIC) & (m.S > 0)].groupby("serie").size()
    assert positive.idxmax() == "USDT/USD"
    assert positive.max() > positive.drop("USDT/USD").max()


def test_independent_recomputation_of_s_differs_by_less_than_a_billionth(ns):
    """The independent check of the gain S differs from the evaluation program by under 1e-9."""
    log = (P2 / "saida" / "logs" / "conferencia-independente.txt").read_text(encoding="utf-8")
    worst = float(re.search(r"\(LN e LR\): ([\d.e+-]+)", log)[1])
    assert worst < 1e-9


def test_table_aggregates_equal_the_frozen_summary_file(ns):
    """The class medians recomputed from the tables equal the aggregate file the paper cites."""
    cm, n = ns["cm"], ns["N"]["previsores"]
    for prev in ("RW", "LN", "LR"):
        for cls in CLASSES:
            assert 100 * cm(prev, "mape", cls) == pytest.approx(
                n[prev]["mape_pct_mediana_por_classe"][cls], rel=1e-8
            )
            assert 100 * cm(prev, "mape_n_def", cls) == pytest.approx(
                n[prev]["mape_n_pct_mediana_por_classe"][cls], rel=1e-8
            )
            assert cm(prev, "rho", cls) == pytest.approx(
                n[prev]["rho_mediana_por_classe"][cls], rel=1e-8
            )


def test_english_abstract_writes_the_pair_count_with_a_comma(ns):
    """The English abstract prints the pairs of series as 1,540 (comma as thousands separator)."""
    assert f"{ns['N']['pares']['por_previsor']:,}" == "1,540"
    assert f"{len(ns['A']) * (len(ns['A']) - 1) // 2:,}" == "1,540"


def test_c3_crypto_rank_correlation_without_tether():
    """Additional, post hoc: dropping USDT/USD lowers the level-network C3 rank correlation.

    The crypto-class rank correlation between the level network (LN) and the naive reference (RW)
    in price MAPE falls from .6833 (nine series) to .5476 (eight series). It stays above .50, so
    the inconclusive verdict of C3 does not change.
    """
    table = pd.read_csv(RES / "T-B-metricas.csv")
    crypto = table[table["classe"] == "cripto"]

    def rho(frame):
        """Return the number of series and the rank correlation of RW and LN price MAPE."""
        wide = frame.pivot(index="serie", columns="previsor", values="mape")
        return len(wide), float(wide["RW"].rank().corr(wide["LN"].rank()))

    n_all, rho_all = rho(crypto)
    n_ex, rho_ex = rho(crypto[crypto["serie"] != "USDT/USD"])
    assert (n_all, round(rho_all, 4)) == (9, 0.6833)
    assert (n_ex, round(rho_ex, 4)) == (8, 0.5476)
    assert rho_ex > 0.50
