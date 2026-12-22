# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Draw the README artwork as code: banner, finding cards and results figure in five languages.

Purpose
-------
Draws, with matplotlib, the SVG banner, the four finding cards and the results figure for each
README language (en, pt-BR, es, it, he; Hebrew mirrored right to left) in a light and a dark
theme, and derives the dark laboratory lockup from the light one. Every number on the cards and
on the figure is read from the frozen result files of the package (see Inputs), never typed, and
``tests/test_readme_art.py`` asserts that the values read here equal the ones in those files and
that every language prints the same numbers.

Claim map (no picture without a claim)
--------------------------------------
- ``banner-<lang>-<theme>.svg``: title and thesis of the article (in price units the LSTM loses
  to yesterday's price in every asset tested; forecast accuracy did not convert into
  risk-adjusted return). The icon is a project mark, not data: a stylised line and a second one,
  the forecast, that is the same line moved one step later (persistence). Both are drawn from
  constants in this file; no price series is read or drawn.
- ``findings-<lang>-<theme>.svg``, four cards, each number from ``dados()``:
  (a) MAPE in price units, LSTM against the random walk that repeats yesterday's price: BTC 10.51
  against 3.31, MSFT 10.04 against 1.40 <- ``output/results.json``,
  ``assets.<A>.naive_baseline_common_support.{model_price,naive_price}.mape_pct``;
  (b) executed long-short strategy: the 95% block-bootstrap interval of the daily Sharpe ratio
  contains zero in both assets (BTC -0.078 to +0.101, MSFT -0.136 to +0.108) and the cumulative
  return with 25 basis points of costs is -49.8% and -32.1% <- ``output/results.json``,
  ``assets.<A>.strategies.long_short_executed.{0bps.sharpe_daily,
  0bps.sharpe_daily_ci95_block, 25bps.cumulative_return}``;
  (c) the unit of the metric: BTC has the lower normalized MAPE than MSFT in 16 of 20 seeds
  (p = 0.007) and, in price units, in 9 of 20 (p = 0.26); one square per seed, from the sign of
  the paired difference <- ``output/multiseed.json``, ``ordering_btc_vs_msft.{norm,price}``
  (``per_seed_diff``, ``ttest_pvalue``) and ``n_seeds``;
  (d) Part II, 56 series under a protocol fixed before the run: the LSTM loses to the random
  walk in 56 of 56 series (Holm-corrected rejections against) and, with the random walk alone, the
  normalized unit orders 944 of 1540 pairs of series opposite to price
  <- ``part2/parte-ii/saida/texto/numeros-parte-ii.json``, ``previsores.LN.holm_contra``,
  ``series.total``, ``pares.discordantes_por_previsor.RW`` and ``pares.por_previsor``.
- ``results-<lang>-<theme>.svg``: grouped bars of the MAPE in price units, LSTM against the
  random walk, for BTC and MSFT; the four values of card (a).

Inputs
------
- output/results.json, output/multiseed.json (frozen results of the package)
- part2/parte-ii/saida/texto/numeros-parte-ii.json (frozen aggregates of Part II)
- assets/brand/lab-lockup-light.png (the laboratory's original mark; never rewritten)

Outputs
-------
- assets/brand/{banner,findings,results}-<lang>-<light|dark>.svg (30 files)
- assets/brand/lab-lockup-dark.png
- prints the number of files written

Usage
-----
``python -I -B assets/brand/make_brand.py``

Hebrew needs matplotlib 3.11 or newer built with libraqm (bidirectional text). Text is drawn as
outlines (``svg.fonttype = path``) and ``svg.hashsalt`` is fixed, so the SVGs depend on no
installed font and two runs give the same bytes. The art is not part of the seal: it is drawn
once and kept in git.

Status
------
Drawn from the frozen results; not part of the sealed evidence.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ft2font
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RESULTS = ROOT / "output" / "results.json"
MULTISEED = ROOT / "output" / "multiseed.json"
PART2 = ROOT / "part2" / "parte-ii" / "saida" / "texto" / "numeros-parte-ii.json"
ASSETS = ("BTC", "MSFT")
COST_KEY = "25bps"  # the cost scenario of card (b): 25 basis points per trade
CI_LEVEL = 95  # level of the block-bootstrap interval (the key is ``sharpe_daily_ci95_block``)
THEMES = {
    "light": {
        "bg": "#F6F8FA",
        "ink": "#0B1B2B",
        "muted": "#57606A",
        "line": "#D0D7DE",
        "card": "#FFFFFF",
        "accent": "#0969DA",
        "accent2": "#1A7F37",
        "warn": "#BC4C00",
        "series": ("#0969DA", "#54AEFF", "#1A7F37", "#4AC26B"),
    },
    "dark": {
        "bg": "#0D1117",
        "ink": "#E6EDF3",
        "muted": "#9BA7B4",
        "line": "#30363D",
        "card": "#161B22",
        "accent": "#58A6FF",
        "accent2": "#3FB950",
        "warn": "#F0883E",
        "series": ("#58A6FF", "#A5D6FF", "#3FB950", "#7EE787"),
    },
}
matplotlib.rcParams.update(
    {"font.family": "DejaVu Sans", "svg.fonttype": "path", "svg.hashsalt": "lstm-asset-prediction"}
)

# Strings that are the same in every language (asset tickers and axis labels).
COMMON = ("BTC", "MSFT", "0", "0%", "5%", "10%")

# Text of each language. Fields in braces receive numbers already formatted by ``num``. "dec" is
# the decimal mark; "rtl" mirrors the drawing. LRM (U+200E) keeps Latin codes and numbers in
# order inside Hebrew text. The translations follow the READMEs of the package.
_LRM = "\u200e"
TEXTS = {
    "en": {
        "dec": ".",
        "rtl": False,
        "banner": (
            "Accuracy without economic edge",
            "Anatomy of an LSTM price forecaster audited against the random walk",
            "In price units the LSTM loses to yesterday's price in every asset tested;",
            "forecast accuracy did not convert into risk-adjusted return.",
            "Frozen evidence · SHA-256 hash chain · Part II protocol timestamped before the run",
        ),
        "pct": "{v}%",
        "a": ("ERROR IN PRICE UNITS", "The LSTM loses to yesterday's price"),
        "a_rows": ("BTC · LSTM", "BTC · random walk", "MSFT · LSTM", "MSFT · random walk"),
        "a_foot": "MAPE in price units, test period; the random walk repeats yesterday's price",
        "b": ("RISK-ADJUSTED RETURN · EXECUTED LONG-SHORT", "The Sharpe interval contains zero"),
        "b_ci": "[{lo}; {hi}]",
        "b_ret": "Cumulative return with {bp} bp of costs",
        "b_foot": "Daily Sharpe: dot = estimate; bar = {ci}% block-bootstrap interval",
        "c": ("UNIT OF THE METRIC · {n} SEEDS", "Normalized MAPE favors BTC; price units do not"),
        "c_rows": ("Normalized unit (min-max)", "Price units"),
        "c_val": "{k} of {n} seeds · p = {p}",
        "c_foot": "Filled square: a seed where BTC has a lower MAPE than MSFT",
        "d": ("PART II · PROTOCOL FIXED BEFORE THE RUN", "The LSTM loses in every series"),
        "d_rows": ("Series lost to the random walk", "Pairs ordered opposite to price"),
        "d_val": ("{k} of {n} series", "{k} of {n} pairs"),
        "d_foot": "Pairs: normalized unit, random walk alone; protocol hashed and timestamped",
        "r_label": "MAPE IN PRICE UNITS",
        "r_title": "The LSTM against the random walk, which repeats yesterday's price",
        "r_net": "LSTM",
        "r_rw": "Random walk",
        "r_foot": "Same test days for both forecasts; lower is better.",
    },
    "pt-BR": {
        "dec": ",",
        "rtl": False,
        "banner": (
            "Acurácia sem vantagem econômica",
            "Anatomia de um previsor LSTM de preços auditado contra o passeio aleatório",
            "Em unidades de preço, a LSTM perde para o preço de ontem em todos os ativos testados;",
            "a acurácia da previsão não se converteu em retorno ajustado ao risco.",
            "Evidência congelada · cadeia de hash SHA-256 · "
            "protocolo da Parte II carimbado antes da execução",
        ),
        "pct": "{v}%",
        "a": ("ERRO EM UNIDADES DE PREÇO", "A LSTM perde para o preço de ontem"),
        "a_rows": (
            "BTC · LSTM",
            "BTC · passeio aleatório",
            "MSFT · LSTM",
            "MSFT · passeio aleatório",
        ),
        "a_foot": "MAPE em unidades de preço, período de teste; o passeio aleatório repete ontem",
        "b": (
            "RETORNO AJUSTADO AO RISCO · LONG-SHORT EXECUTADA",
            "O intervalo do Sharpe contém zero",
        ),
        "b_ci": "[{lo}; {hi}]",
        "b_ret": "Retorno acumulado com {bp} pontos-base de custos",
        "b_foot": "Sharpe diário: ponto = estimativa; barra = intervalo de {ci}% (blocos)",
        "c": (
            "UNIDADE DA MÉTRICA · {n} SEMENTES",
            "O MAPE normalizado favorece o BTC; o preço não",
        ),
        "c_rows": ("Unidade normalizada (min-max)", "Unidades de preço"),
        "c_val": "{k} de {n} sementes · p = {p}",
        "c_foot": "Quadrado cheio: semente em que o BTC tem MAPE menor que a MSFT",
        "d": ("PARTE II · PROTOCOLO FIXADO ANTES DA EXECUÇÃO", "A LSTM perde em todas as séries"),
        "d_rows": ("Séries perdidas para o passeio aleatório", "Pares em ordem oposta à do preço"),
        "d_val": ("{k} de {n} séries", "{k} de {n} pares"),
        "d_foot": "Pares: unidade normalizada, só o passeio aleatório; protocolo com carimbo",
        "r_label": "MAPE EM UNIDADES DE PREÇO",
        "r_title": "A LSTM contra o passeio aleatório, que repete o preço de ontem",
        "r_net": "LSTM",
        "r_rw": "Passeio aleatório",
        "r_foot": "Os mesmos dias de teste para as duas previsões; menor é melhor.",
    },
    "es": {
        "dec": ",",
        "rtl": False,
        "banner": (
            "Precisión sin ventaja económica",
            "Anatomía de un pronosticador LSTM de precios auditado contra el paseo aleatorio",
            "En unidades de precio, la LSTM pierde frente al precio de ayer en todos los activos "
            "probados;",
            "la precisión del pronóstico no se convirtió en retorno ajustado por riesgo.",
            "Evidencia congelada · cadena de hash SHA-256 · "
            "protocolo de la Parte II sellado en el tiempo antes de la ejecución",
        ),
        "pct": "{v}%",
        "a": ("ERROR EN UNIDADES DE PRECIO", "La LSTM pierde frente al precio de ayer"),
        "a_rows": (
            "BTC · LSTM",
            "BTC · paseo aleatorio",
            "MSFT · LSTM",
            "MSFT · paseo aleatorio",
        ),
        "a_foot": "MAPE en unidades de precio, período de prueba; el paseo aleatorio repite ayer",
        "b": (
            "RETORNO AJUSTADO POR RIESGO · LONG-SHORT EJECUTADA",
            "El intervalo del Sharpe contiene cero",
        ),
        "b_ci": "[{lo}; {hi}]",
        "b_ret": "Retorno acumulado con {bp} puntos básicos de costos",
        "b_foot": "Sharpe diario: punto = estimación; barra = intervalo del {ci}% (bloques)",
        "c": (
            "UNIDAD DE LA MÉTRICA · {n} SEMILLAS",
            "El MAPE normalizado favorece a BTC; el precio no",
        ),
        "c_rows": ("Unidad normalizada (min-max)", "Unidades de precio"),
        "c_val": "{k} de {n} semillas · p = {p}",
        "c_foot": "Cuadrado lleno: semilla en que BTC tiene un MAPE menor que MSFT",
        "d": (
            "PARTE II · PROTOCOLO FIJADO ANTES DE LA EJECUCIÓN",
            "La LSTM pierde en todas las series",
        ),
        "d_rows": (
            "Series perdidas frente al paseo aleatorio",
            "Pares en orden opuesto al del precio",
        ),
        "d_val": ("{k} de {n} series", "{k} de {n} pares"),
        "d_foot": "Pares: unidad normalizada, solo el paseo aleatorio; protocolo con hash y sello",
        "r_label": "MAPE EN UNIDADES DE PRECIO",
        "r_title": "La LSTM frente al paseo aleatorio, que repite el precio de ayer",
        "r_net": "LSTM",
        "r_rw": "Paseo aleatorio",
        "r_foot": "Los mismos días de prueba para los dos pronósticos; menor es mejor.",
    },
    "it": {
        "dec": ",",
        "rtl": False,
        "banner": (
            "Accuratezza senza vantaggio economico",
            "Anatomia di un previsore LSTM dei prezzi sottoposto ad audit contro la passeggiata "
            "casuale",
            "In unità di prezzo, la LSTM perde contro il prezzo di ieri in tutti gli asset "
            "testati;",
            "l'accuratezza della previsione non si è convertita in rendimento corretto per il "
            "rischio.",
            "Evidenza congelata · catena di hash SHA-256 · "
            "protocollo della Parte II marcato nel tempo prima dell'esecuzione",
        ),
        "pct": "{v}%",
        "a": ("ERRORE IN UNITÀ DI PREZZO", "La LSTM perde contro il prezzo di ieri"),
        "a_rows": (
            "BTC · LSTM",
            "BTC · passeggiata casuale",
            "MSFT · LSTM",
            "MSFT · passeggiata casuale",
        ),
        "a_foot": "MAPE in unità di prezzo, periodo di test; la passeggiata casuale ripete ieri",
        "b": (
            "RENDIMENTO CORRETTO PER IL RISCHIO · LONG-SHORT",
            "L'intervallo dello Sharpe contiene lo zero",
        ),
        "b_ci": "[{lo}; {hi}]",
        "b_ret": "Rendimento cumulato con {bp} punti base di costi",
        "b_foot": "Sharpe giornaliero: punto = stima; barra = intervallo al {ci}% (blocchi)",
        "c": ("UNITÀ DELLA METRICA · {n} SEMI", "Il MAPE normalizzato favorisce BTC; il prezzo no"),
        "c_rows": ("Unità normalizzata (min-max)", "Unità di prezzo"),
        "c_val": "{k} semi su {n} · p = {p}",
        "c_foot": "Quadrato pieno: seme in cui BTC ha un MAPE minore di MSFT",
        "d": ("PARTE II · PROTOCOLLO FISSATO PRIMA DELL'ESECUZIONE", "La LSTM perde in ogni serie"),
        "d_rows": (
            "Serie perse contro la passeggiata casuale",
            "Coppie in ordine opposto a quello del prezzo",
        ),
        "d_val": ("{k} serie su {n}", "{k} coppie su {n}"),
        "d_foot": (
            "Coppie: unità normalizzata, solo passeggiata casuale; protocollo con marca temporale"
        ),
        "r_label": "MAPE IN UNITÀ DI PREZZO",
        "r_title": "La LSTM contro la passeggiata casuale, che ripete il prezzo di ieri",
        "r_net": "LSTM",
        "r_rw": "Passeggiata casuale",
        "r_foot": "Gli stessi giorni di test per le due previsioni; minore è meglio.",
    },
    "he": {
        "dec": ".",
        "rtl": True,
        "banner": (
            "דיוק בלי יתרון כלכלי",
            f"אנטומיה של מנבא מחירים מסוג {_LRM}LSTM{_LRM} שנבדק מול ההילוך האקראי",
            f"ביחידות מחיר, ה-{_LRM}LSTM{_LRM} מפסיד למחיר של אתמול בכל הנכסים שנבדקו;",
            "דיוק התחזית לא תורגם לתשואה מותאמת סיכון.",
            f"ראיות קפואות · שרשרת גיבוב {_LRM}SHA-256{_LRM} · "
            "פרוטוקול חלק ב' נחתם בזמן לפני ההרצה",
        ),
        "pct": f"{_LRM}{{v}}%{_LRM}",
        "a": (
            "שגיאה ביחידות מחיר",
            f"ה-{_LRM}LSTM{_LRM} מפסיד למחיר של אתמול",
        ),
        "a_rows": (
            f"{_LRM}BTC{_LRM} · {_LRM}LSTM{_LRM}",
            f"{_LRM}BTC{_LRM} · הילוך אקראי",
            f"{_LRM}MSFT{_LRM} · {_LRM}LSTM{_LRM}",
            f"{_LRM}MSFT{_LRM} · הילוך אקראי",
        ),
        "a_foot": f"{_LRM}MAPE{_LRM} ביחידות מחיר, תקופת המבחן; ההילוך האקראי חוזר על מחיר האתמול",
        "b": (
            f"תשואה מותאמת סיכון · {_LRM}long-short{_LRM} שבוצעה",
            f"רווח הסמך של {_LRM}Sharpe{_LRM} כולל אפס",
        ),
        "b_ci": f"{_LRM}[{{lo}}; {{hi}}]{_LRM}",
        "b_ret": f"תשואה מצטברת עם {_LRM}{{bp}}{_LRM} נקודות בסיס של עלויות",
        "b_foot": (
            f"{_LRM}Sharpe{_LRM} יומי: נקודה = אומדן; פס = רווח סמך של {_LRM}{{ci}}%{_LRM} "
            f"({_LRM}bootstrap{_LRM} בבלוקים)"
        ),
        "c": (
            f"יחידת המדד · {_LRM}{{n}}{_LRM} זרעים",
            f"{_LRM}MAPE{_LRM} מנורמל מעדיף את {_LRM}BTC{_LRM}; יחידות מחיר לא",
        ),
        "c_rows": (f"יחידה מנורמלת ({_LRM}min-max{_LRM})", "יחידות מחיר"),
        "c_val": f"{_LRM}{{k}}{_LRM} מתוך {_LRM}{{n}}{_LRM} זרעים · {_LRM}p = {{p}}{_LRM}",
        "c_foot": (
            f"ריבוע מלא: זרע שבו ל-{_LRM}BTC{_LRM} יש {_LRM}MAPE{_LRM} נמוך מזה של {_LRM}MSFT{_LRM}"
        ),
        "d": (
            "חלק ב' · פרוטוקול שנקבע לפני ההרצה",
            f"ה-{_LRM}LSTM{_LRM} מפסיד בכל הסדרות",
        ),
        "d_rows": ("סדרות שבהן ההילוך האקראי מנצח", "זוגות בסדר הפוך לזה של המחיר"),
        "d_val": (
            f"{_LRM}{{k}}{_LRM} מתוך {_LRM}{{n}}{_LRM} סדרות",
            f"{_LRM}{{k}}{_LRM} מתוך {_LRM}{{n}}{_LRM} זוגות",
        ),
        "d_foot": "זוגות: יחידה מנורמלת, ההילוך האקראי בלבד; הפרוטוקול נחתם בזמן",
        "r_label": f"{_LRM}MAPE{_LRM} ביחידות מחיר",
        "r_title": f"ה-{_LRM}LSTM{_LRM} מול ההילוך האקראי, החוזר על מחיר האתמול",
        "r_net": f"{_LRM}LSTM{_LRM}",
        "r_rw": "הילוך אקראי",
        "r_foot": "אותם ימי מבחן לשתי התחזיות; נמוך יותר הוא טוב יותר.",
    },
}

# The stylised price line of the project icon: levels in 0..1 of the drawing area, one per step.
# Hand-set constants: the icon is a mark, not data.
ICON_LEVELS = (0.28, 0.50, 0.38, 0.66, 0.54, 0.80)


def num(v, places, lang, signed=False):
    """Format a number with the language's decimal mark and a true minus sign.

    Parameters
    ----------
    v : float
        Value.
    places : int
        Decimal places.
    lang : dict
        Entry of ``TEXTS``.
    signed : bool
        Print ``+`` before a positive value.

    Returns
    -------
    str
        ``10.51`` and ``-0.078`` in English and Hebrew, ``10,51`` and ``−0,078`` in the others
        (U+2212 for the minus). There is no thousands separator.
    """
    s = f"{abs(v):.{places}f}"
    if lang["dec"] == ",":
        s = s.replace(".", ",")
    if round(v, places) < 0:
        return "\u2212" + s
    return "+" + s if signed else s


def read_json(path):
    """Read a UTF-8 JSON file.

    Parameters
    ----------
    path : pathlib.Path
        File to read.

    Returns
    -------
    dict
        Parsed content.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def dados():
    """Read from the frozen result files every number the art shows.

    Returns
    -------
    dict
        ``mape`` (asset -> ``net`` and ``rw``: MAPE in price units of the LSTM and of the random
        walk, in %), ``sharpe`` (asset -> ``est``, ``lo``, ``hi``: executed long-short daily
        Sharpe ratio and its 95% block-bootstrap interval), ``cost_return`` (asset -> cumulative
        return with the costs of ``COST_KEY``, in %), ``bp`` (the cost in basis points),
        ``n_seeds``, ``wins`` (``norm`` and ``price`` -> one boolean per seed, true when BTC has
        the lower MAPE), ``p`` (``norm`` and ``price`` -> paired t-test p-value), ``lost``
        (series where the LSTM loses to the random walk after Holm correction), ``series``
        (series in Part II), ``opposite`` (pairs the normalized unit orders opposite to price,
        random walk alone) and ``pairs`` (pairs per forecaster).
    """
    assets = read_json(RESULTS)["assets"]
    ms = read_json(MULTISEED)
    p2 = read_json(PART2)
    ordering = ms["ordering_btc_vs_msft"]
    out = {"mape": {}, "sharpe": {}, "cost_return": {}}
    for a in ASSETS:
        nb = assets[a]["naive_baseline_common_support"]
        out["mape"][a] = {"net": nb["model_price"]["mape_pct"], "rw": nb["naive_price"]["mape_pct"]}
        ls = assets[a]["strategies"]["long_short_executed"]
        lo, hi = ls["0bps"]["sharpe_daily_ci95_block"]
        out["sharpe"][a] = {"est": ls["0bps"]["sharpe_daily"], "lo": lo, "hi": hi}
        out["cost_return"][a] = 100 * ls[COST_KEY]["cumulative_return"]
    out["bp"] = int(COST_KEY.removesuffix("bps"))
    out["n_seeds"] = ms["n_seeds"]
    out["wins"] = {k: [x < 0 for x in ordering[k]["per_seed_diff"]] for k in ("norm", "price")}
    out["p"] = {k: ordering[k]["ttest_pvalue"] for k in ("norm", "price")}
    out["lost"] = p2["previsores"]["LN"]["holm_contra"]
    out["series"] = p2["series"]["total"]
    out["opposite"] = p2["pares"]["discordantes_por_previsor"]["RW"]
    out["pairs"] = p2["pares"]["por_previsor"]
    return out


class Canvas:
    """A figure whose axes cover the whole canvas, in points, drawn left to right or mirrored.

    All drawing goes through ``text``, ``box`` and ``line``: with ``rtl`` true the x coordinate is
    mirrored (``x -> width - x``) and horizontal alignment flips, so one layout serves Hebrew.

    Parameters
    ----------
    width, height : int
        Size in points (one unit = one point, the scale of font sizes).
    colour : str
        Background colour.
    rtl : bool
        Draw mirrored, right to left.
    """

    def __init__(self, width, height, colour, rtl=False):
        """Create the figure, the full-canvas axes and the list of shrunk texts."""
        self.fig = Figure(figsize=(width / 72, height / 72), facecolor=colour)
        self.canvas = FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")
        self.width, self.height, self.colour, self.rtl = width, height, colour, rtl
        self.shrunk = []

    def box(self, x, y, w, h, fc, ec="none", lw=0.0, r=6, raw=False, **kw):
        """Draw a rounded rectangle, mirrored under ``rtl``.

        Parameters
        ----------
        x, y, w, h : float
            Lower-left corner, width and height, in left-to-right orientation.
        fc, ec : str
            Fill and edge colours.
        lw : float
            Edge width.
        r : float
            Corner radius.
        raw : bool
            Take ``x`` as final, without mirroring (a numeric axis keeps its direction).
        **kw
            Passed to ``FancyBboxPatch`` (for example ``linestyle``).
        """
        x = self.width - x - w if self.rtl and not raw else x
        self.ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, **kw
            )
        )

    def line(self, xs, ys, colour, lw=1.0, dash=None, raw=False, **kw):
        """Draw a polyline, mirrored under ``rtl`` unless ``raw``.

        Parameters
        ----------
        xs, ys : sequence of float
            Vertices, in left-to-right orientation.
        colour : str
            Line colour.
        lw : float
            Line width.
        dash : tuple, optional
            Matplotlib dash pattern; solid when absent.
        raw : bool
            Take the coordinates as final, without mirroring (the icon keeps time running to the
            right even in Hebrew).
        **kw
            Passed to ``Axes.plot``.
        """
        if self.rtl and not raw:
            xs = [self.width - x for x in xs]
        self.ax.plot(
            xs, ys, color=colour, lw=lw, linestyle=dash or "-", solid_capstyle="round", **kw
        )

    def text(self, x, y, s, maxw=None, ha="left", **kw):
        """Write ``s`` at (x, y); if it is wider than ``maxw`` points, shrink the font.

        Parameters
        ----------
        x, y : float
            Anchor point, in left-to-right orientation.
        s : str
            Text.
        maxw : float, optional
            Maximum width in points; translations differ in length and must not overflow.
        ha : str
            Horizontal alignment (``left``, ``right`` or ``center``), flipped under ``rtl``.
        **kw
            Passed to ``Axes.text``.
        """
        if self.rtl:
            # RLM first: the paragraph direction is set by the first strong character, and an
            # LRM or a Latin code at the start would otherwise lay the Hebrew sentence out left
            # to right
            x, ha, s = self.width - x, {"left": "right", "right": "left"}.get(ha, ha), "\u200f" + s
        t = self.ax.text(x, y, s, ha=ha, **kw)
        if maxw:
            w = t.get_window_extent(self.canvas.get_renderer()).width * 72 / self.fig.dpi
            if w > maxw:
                factor = maxw / w * 0.98
                t.set_fontsize(t.get_fontsize() * factor)
                self.shrunk.append((factor, s))

    def save(self, path):
        """Write the SVG with no date in the metadata.

        Parameters
        ----------
        path : pathlib.Path
            Output file.
        """
        self.fig.savefig(path, facecolor=self.colour, metadata={"Date": None})


def icon(cv, x, y, s, t):
    """Draw the project icon: a stylised line and its forecast, the same line one step later.

    The forecast of the random walk is yesterday's price, so it is the line moved one step to
    the right. Both are built from ``ICON_LEVELS``; no price series is involved. Under ``rtl`` the
    box moves to the right edge but the drawing inside keeps time running to the right.

    Parameters
    ----------
    cv : Canvas
        Target canvas.
    x, y : float
        Lower-left corner.
    s : float
        Side of the square.
    t : dict
        Theme colours.
    """
    cv.box(x, y, s, s, t["card"], t["line"], 1.5, r=s * 0.18)
    ox = cv.width - x - s if cv.rtl else x
    n = len(ICON_LEVELS) - 1
    step = s * 0.56 / n
    xs = [ox + s * 0.14 + i * step for i in range(n + 1)]
    ys = [y + s * (0.14 + 0.72 * v) for v in ICON_LEVELS]
    cv.line([px + step for px in xs], ys, t["warn"], 3.0, (0, (3.2, 2.6)), raw=True)
    cv.line(xs, ys, t["accent"], 3.6, raw=True)
    cv.ax.plot(xs[-1], ys[-1], "o", color=t["accent"], ms=6.5)


def banner(lg, t):
    """Draw the README banner for one language.

    Parameters
    ----------
    lg : str
        Language code (key of ``TEXTS``).
    t : dict
        Theme colours.

    Returns
    -------
    Canvas
        The finished drawing.
    """
    L = TEXTS[lg]
    cv = Canvas(1280, 240, t["bg"], L["rtl"])
    icon(cv, 64, 56, 128, t)
    title, sub, thesis1, thesis2, seal = L["banner"]
    cv.text(232, 184, title, 990, color=t["ink"], fontsize=40, fontweight="bold")
    cv.text(232, 144, sub, 990, color=t["ink"], fontsize=22)
    cv.text(232, 104, thesis1, 990, color=t["accent"], fontsize=18)
    cv.text(232, 78, thesis2, 990, color=t["accent"], fontsize=18)
    cv.text(232, 34, seal, 990, color=t["muted"], fontsize=14)
    return cv


def card(cv, x, y, t, label, title):
    """Draw the frame of one finding card (600 x 300) with its source line and statement.

    Parameters
    ----------
    cv : Canvas
        Target canvas.
    x, y : float
        Lower-left corner of the card.
    t : dict
        Theme colours.
    label, title : str
        Small-caps source line and the card's statement.
    """
    cv.box(x, y, 600, 300, t["card"], t["line"], 1.4, r=14)
    cv.text(x + 28, y + 262, label, 544, color=t["accent"], fontsize=13, fontweight="bold")
    cv.text(x + 28, y + 228, title, 544, color=t["ink"], fontsize=19, fontweight="bold")


def card_a(cv, x, y, t, L, d):
    """Draw card (a): MAPE in price units, LSTM against the random walk, one bar per pair.

    Parameters
    ----------
    cv : Canvas
        Target canvas.
    x, y : float
        Lower-left corner of the card.
    t : dict
        Theme colours.
    L : dict
        Entry of ``TEXTS``.
    d : dict
        Output of ``dados()``.
    """
    card(cv, x, y, t, *L["a"])
    rows = [(a, k) for a in ASSETS for k in ("net", "rw")]
    for i, (a, k) in enumerate(rows):
        v = d["mape"][a][k]
        yy = y + 160 - i * 34
        cv.text(x + 28, yy + 3, L["a_rows"][i], 200, color=t["muted"], fontsize=13)
        cv.box(x + 240, yy, 250, 18, t["line"], r=4)
        cv.box(x + 240, yy, max(250 * v / 12, 3), 18, t["series"][0 if k == "net" else 2], r=4)
        lab = L["pct"].format(v=num(v, 2, L))
        cv.text(x + 502, yy + 2, lab, 80, color=t["ink"], fontsize=14, fontweight="bold")
    cv.text(x + 28, y + 22, L["a_foot"], 544, color=t["muted"], fontsize=12)


def card_b(cv, x, y, t, L, d):
    """Draw card (b): the Sharpe interval of each asset on a zero-centred axis, and the return.

    Parameters
    ----------
    cv : Canvas
        Target canvas.
    x, y : float
        Lower-left corner of the card.
    t : dict
        Theme colours.
    L : dict
        Entry of ``TEXTS``.
    d : dict
        Output of ``dados()``.
    """
    card(cv, x, y, t, *L["b"])
    span, half = 270.0, 0.15  # the axis runs from -0.15 to +0.15 on 270 points
    zero = x + 110 + span / 2
    # the numeric axis keeps its direction in Hebrew: only its centre follows the mirrored layout
    zero_final = cv.width - zero if cv.rtl else zero

    def at(v):
        """Return the final x coordinate of a Sharpe value on the axis."""
        return zero_final + v / half * span / 2

    for i, a in enumerate(ASSETS):
        s = d["sharpe"][a]
        yy = y + 160 - i * 78
        cv.box(at(-half), yy, span, 6, t["line"], r=3, raw=True)
        cv.line([zero_final, zero_final], [yy - 8, yy + 14], t["muted"], 1.2, raw=True)
        bar = (at(s["lo"]), yy - 3, at(s["hi"]) - at(s["lo"]), 12)
        cv.box(*bar, t["series"][i * 2 + 1], r=6, raw=True)
        cv.ax.plot(
            at(s["est"]),
            yy + 3,
            "o",
            color=t["series"][i * 2],
            ms=9,
            mec=t["card"],
            mew=1.5,
        )
        cv.text(x + 28, yy - 2, a, 70, color=t["ink"], fontsize=15, fontweight="bold")
        ci = L["b_ci"].format(lo=num(s["lo"], 3, L, True), hi=num(s["hi"], 3, L, True))
        cv.text(x + 400, yy - 2, ci, 172, color=t["ink"], fontsize=14, fontweight="bold")
        cv.text(x + 28, yy - 30, L["b_ret"].format(bp=d["bp"]), 400, color=t["muted"], fontsize=13)
        ret = L["pct"].format(v=num(d["cost_return"][a], 1, L))
        cv.text(
            x + 572, yy - 30, ret, 120, ha="right", color=t["warn"], fontsize=15, fontweight="bold"
        )
    cv.text(zero, y + 192, "0", 40, ha="center", color=t["muted"], fontsize=11)
    cv.text(x + 28, y + 22, L["b_foot"].format(ci=CI_LEVEL), 544, color=t["muted"], fontsize=12)


def card_c(cv, x, y, t, L, d):
    """Draw card (c): one square per seed, filled where BTC has the lower MAPE, in two units.

    Parameters
    ----------
    cv : Canvas
        Target canvas.
    x, y : float
        Lower-left corner of the card.
    t : dict
        Theme colours.
    L : dict
        Entry of ``TEXTS``.
    d : dict
        Output of ``dados()``.
    """
    n = d["n_seeds"]
    card(cv, x, y, t, L["c"][0].format(n=n), L["c"][1])
    pitch = 544 / n
    for i, key in enumerate(("norm", "price")):
        yy = y + 120 - i * 66
        wins = d["wins"][key]
        cv.text(x + 28, yy + 38, L["c_rows"][i], 230, color=t["muted"], fontsize=13)
        val = L["c_val"].format(k=sum(wins), n=n, p=num(d["p"][key], 3 - i, L))
        cv.text(
            x + 572, yy + 38, val, 300, ha="right", color=t["ink"], fontsize=14, fontweight="bold"
        )
        for j, won in enumerate(wins):
            fc = t["series"][0] if won else t["line"]
            cv.box(x + 28 + j * pitch, yy, pitch - 4, 24, fc, r=4)
    cv.text(x + 28, y + 22, L["c_foot"], 544, color=t["muted"], fontsize=12)


def card_d(cv, x, y, t, L, d):
    """Draw card (d): Part II, one tick per series lost and a share bar for the ordered pairs.

    Parameters
    ----------
    cv : Canvas
        Target canvas.
    x, y : float
        Lower-left corner of the card.
    t : dict
        Theme colours.
    L : dict
        Entry of ``TEXTS``.
    d : dict
        Output of ``dados()``.
    """
    card(cv, x, y, t, *L["d"])
    n = d["series"]
    pitch = 544 / n
    cv.text(x + 28, y + 182, L["d_rows"][0], 340, color=t["muted"], fontsize=13)
    cv.text(
        x + 572,
        y + 182,
        L["d_val"][0].format(k=d["lost"], n=n),
        200,
        ha="right",
        color=t["warn"],
        fontsize=14,
        fontweight="bold",
    )
    for j in range(n):
        fc = t["warn"] if j < d["lost"] else t["line"]
        cv.box(x + 28 + j * pitch, y + 148, pitch - 2.6, 24, fc, r=2)
    cv.text(x + 28, y + 108, L["d_rows"][1], 340, color=t["muted"], fontsize=13)
    cv.text(
        x + 572,
        y + 108,
        L["d_val"][1].format(k=d["opposite"], n=d["pairs"]),
        200,
        ha="right",
        color=t["ink"],
        fontsize=14,
        fontweight="bold",
    )
    cv.box(x + 28, y + 74, 544, 24, t["line"], r=4)
    cv.box(x + 28, y + 74, 544 * d["opposite"] / d["pairs"], 24, t["series"][0], r=4)
    cv.text(x + 28, y + 22, L["d_foot"], 544, color=t["muted"], fontsize=12)


def findings(lg, t, d):
    """Draw the four finding cards (2 x 2) for one language.

    Parameters
    ----------
    lg : str
        Language code (key of ``TEXTS``).
    t : dict
        Theme colours.
    d : dict
        Output of ``dados()``.

    Returns
    -------
    Canvas
        The finished drawing.
    """
    L = TEXTS[lg]
    cv = Canvas(1280, 660, t["bg"], L["rtl"])
    card_a(cv, 30, 340, t, L, d)
    card_b(cv, 650, 340, t, L, d)
    card_c(cv, 30, 20, t, L, d)
    card_d(cv, 650, 20, t, L, d)
    return cv


def results(lg, t, d):
    """Draw the results figure: MAPE in price units, LSTM against the random walk, per asset.

    Parameters
    ----------
    lg : str
        Language code (key of ``TEXTS``).
    t : dict
        Theme colours.
    d : dict
        Output of ``dados()``.

    Returns
    -------
    Canvas
        The finished drawing.
    """
    L = TEXTS[lg]
    cv = Canvas(1280, 400, t["bg"], L["rtl"])
    cv.box(30, 16, 1220, 368, t["card"], t["line"], 1.4, r=14)
    cv.text(58, 346, L["r_label"], 1160, color=t["accent"], fontsize=13, fontweight="bold")
    cv.text(58, 314, L["r_title"], 1160, color=t["ink"], fontsize=19, fontweight="bold")
    base, top, vmax = 116, 270, 12.0  # 0% and 12% of the bars
    for tick in (0, 5, 10):
        yy = base + (top - base) * tick / vmax
        cv.line((70, 1170), (yy, yy), t["muted"], 0.7, (0, (2, 3)), zorder=1.5)
        cv.text(1222, yy - 4, f"{tick}%", ha="right", color=t["muted"], fontsize=11)
    for g, a in enumerate(ASSETS):
        centre = 375 + g * 530
        for i, k in enumerate(("net", "rw")):
            v = d["mape"][a][k]
            bx = centre - 160 + i * 170
            h = (top - base) * v / vmax
            cv.box(bx, base, 150, h, t["series"][0 if k == "net" else 2], r=5, zorder=3)
            lab = L["pct"].format(v=num(v, 2, L))
            cv.text(
                bx + 75,
                base + h + 8,
                lab,
                140,
                ha="center",
                color=t["ink"],
                fontsize=20,
                fontweight="bold",
            )
        cv.text(
            centre, base - 28, a, 150, ha="center", color=t["ink"], fontsize=17, fontweight="bold"
        )
    for k, (key, colour) in enumerate((("r_net", t["series"][0]), ("r_rw", t["series"][2]))):
        lx = 70 + k * 290
        cv.box(lx, 56, 14, 14, colour, r=3)
        cv.text(lx + 22, 58, L[key], 250, color=t["muted"], fontsize=12)
    cv.text(58, 28, L["r_foot"], 1160, color=t["muted"], fontsize=12)
    return cv


def dark_lockup():
    """Derive ``lab-lockup-dark.png`` from the light original: black strokes take the dark ink."""
    from PIL import Image  # a matplotlib dependency; only opens the laboratory's own file

    light = Image.open(OUT / "lab-lockup-light.png").convert("RGBA")
    r, g, b = (int(THEMES["dark"]["ink"][i : i + 2], 16) for i in (1, 3, 5))
    dark = Image.new("RGBA", light.size, (r, g, b, 0))
    dark.putalpha(light.getchannel("A"))
    dark.save(OUT / "lab-lockup-dark.png", optimize=True)


def main():
    """Draw banners, cards and results figure in every language and theme, and the dark mark."""
    if not hasattr(matplotlib.ft2font, "__libraqm_version__"):
        raise SystemExit("Hebrew needs matplotlib >= 3.11 built with libraqm for the text order")
    d = dados()
    for lg in TEXTS:
        for theme, t in THEMES.items():
            for piece, cv in (
                ("banner", banner(lg, t)),
                ("findings", findings(lg, t, d)),
                ("results", results(lg, t, d)),
            ):
                cv.save(OUT / f"{piece}-{lg}-{theme}.svg")
                for factor, s in cv.shrunk:
                    print(f"  {piece}-{lg}-{theme}: font x{factor:.2f}: {s}")
    dark_lockup()
    print(f"{3 * len(TEXTS) * len(THEMES)} SVG files and 1 PNG -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
