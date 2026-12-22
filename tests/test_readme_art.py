# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Every number drawn on the README art equals the number in the frozen result files.

Purpose
-------
``assets/brand/make_brand.py`` reads its numbers from ``output/results.json``,
``output/multiseed.json`` and the Part II aggregates; this test reads the same files on its own
(never through the module's reader) and checks, for the 30 delivered SVG files, that:

1. importing the module draws nothing;
2. each value the art uses equals the value in the artifact, and the printed form is the rounded
   one the README prints (10.51, 3.31, 10.04, 1.40, -0.078 to +0.101, -0.136 to +0.108, -49.8,
   -32.1, 16 of 20 with p = 0.007, 9 of 20 with p = 0.26, 56 of 56, 944 of 1540);
3. every text of the art exists in the dictionary of strings of its language, and the five
   languages print the same numbers, each with the decimal mark of its language;
4. the files exist, are valid XML, have the expected size, and the Hebrew drawing is mirrored
   (positions flipped, right-to-left mark, numeric axis kept left to right);
5. no file holds a local path, text elements, an image, or a number that belongs to a price series.

Inputs
------
The three result files above, ``assets/brand/*.svg`` and ``assets/brand/lab-lockup-*.png``.

Outputs
-------
Pass, fail or skip (the regeneration check skips when matplotlib differs from the one that drew
the files).

Usage
-----
``python -I -B -m pytest -q tests/test_readme_art.py``

Status
------
Locks the numbers of the README art to the frozen files.

Author
------
Carlos Ulisses Flores (Codex Hash Research Laboratory),
ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import matplotlib.ft2font
import pytest
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
BRAND = ROOT / "assets" / "brand"
LANGS = ("en", "pt-BR", "es", "it", "he")
THEMES = ("light", "dark")
PIECES = ("banner", "findings", "results")
SIZES = {"banner": (1280, 240), "findings": (1280, 660), "results": (1280, 400)}
LOCKUP_LIGHT_SHA256 = "1bae1015304866dc03fbc1b75757d8d89d633143b72d75880af36785033672fe"
MARKS = str.maketrans("", "", "\u200e\u200f")
NUMBER = re.compile(r"(?<!\w)[+\-]?\d+(?:[.,]\d+)?")
FIELD = re.compile(r"\{[a-z]+\}")
SVG_NS = "{http://www.w3.org/2000/svg}"
# built by concatenation so that this file itself carries no personal path
LOCAL_PATHS = ("/" + "Users/", "/" + "home/", "/private/", "C:" + "\\")


def _make_brand():
    """Import ``assets/brand/make_brand.py`` without running it (it draws only in ``main``)."""
    spec = importlib.util.spec_from_file_location("make_brand", BRAND / "make_brand.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _json(rel: str) -> dict:
    """Return the parsed JSON file at ``rel`` (relative to the repository root)."""
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _svg_texts(path: Path) -> list[str]:
    """Return the strings the SVG draws: matplotlib writes each one as an XML comment."""
    return re.findall(r"<!-- (.*?) -->", path.read_text(encoding="utf-8"), re.S)


def _clean(s: str) -> str:
    """Drop the direction marks and use the ASCII minus, so strings compare across languages."""
    return s.translate(MARKS).replace("\u2212", "-")


def _numbers(strings, canonical=True) -> list[str]:
    """Return the sorted numeric tokens of ``strings``; with ``canonical``, decimals use a dot."""
    found = [m for s in strings for m in NUMBER.findall(_clean(s))]
    return sorted(m.replace(",", ".") if canonical else m for m in found)


def _f(v: float, places: int, signed: bool = False) -> str:
    """Format ``v`` rounded to ``places`` decimals, with a dot and an ASCII sign."""
    return f"{round(v, places):+.{places}f}" if signed else f"{round(v, places):.{places}f}"


MB = _make_brand()
D = MB.dados()
RES = _json("output/results.json")["assets"]
MS = _json("output/multiseed.json")
P2 = _json("part2/parte-ii/saida/texto/numeros-parte-ii.json")
ORD = MS["ordering_btc_vs_msft"]
LIGHT, DARK = MB.THEMES["light"], MB.THEMES["dark"]


def _expected_numbers() -> dict[str, list[str]]:
    """Return, per piece, the numbers the art must print, built here from the raw artifacts."""
    mape = [
        _f(RES[a]["naive_baseline_common_support"][k]["mape_pct"], 2)
        for a in ("BTC", "MSFT")
        for k in ("model_price", "naive_price")
    ]
    ls = {a: RES[a]["strategies"]["long_short_executed"] for a in ("BTC", "MSFT")}
    ci = [
        _f(v, 3, True) for a in ls for v in ls[a]["0bps"]["sharpe_daily_ci95_block"]
    ]  # lo and hi of each asset
    cost = [_f(100 * ls[a]["25bps"]["cumulative_return"], 1) for a in ls]
    n = str(MS["n_seeds"])
    wins = {k: sum(x < 0 for x in ORD[k]["per_seed_diff"]) for k in ("norm", "price")}
    findings = (
        mape
        + ci
        + cost
        + ["25", "25", "95", "0"]
        + [n, n, n, str(wins["norm"]), str(wins["price"])]
        + [_f(ORD["norm"]["ttest_pvalue"], 3), _f(ORD["price"]["ttest_pvalue"], 2)]
        + [str(P2["previsores"]["LN"]["holm_contra"]), str(P2["series"]["total"])]
        + [str(P2["pares"]["discordantes_por_previsor"]["RW"]), str(P2["pares"]["por_previsor"])]
    )
    return {
        "banner": ["256"],
        "findings": sorted(findings),
        "results": sorted(mape + ["0", "5", "10"]),
    }


EXPECTED = _expected_numbers()


def _builders(lang: str, theme: dict) -> dict:
    """Return the drawing functions of ``lang`` as zero-argument callables, one per piece."""
    return {
        "banner": lambda: MB.banner(lang, theme),
        "findings": lambda: MB.findings(lang, theme, D),
        "results": lambda: MB.results(lang, theme, D),
    }


def _template_regex(template: str) -> re.Pattern:
    """Compile a dictionary string into a regex where each ``{field}`` is a number."""
    parts = FIELD.split(_clean(template))
    return re.compile(r"[+\-]?\d+(?:[.,]\d+)?".join(re.escape(p) for p in parts))


def _dictionary(lang: str) -> list[re.Pattern]:
    """Return one regex for every string of ``TEXTS[lang]`` plus the common strings."""
    out = []
    for value in MB.TEXTS[lang].values():
        for item in (
            (value,) if isinstance(value, str) else (value if isinstance(value, tuple) else ())
        ):
            out.append(_template_regex(item))
    out.extend(re.compile(re.escape(c)) for c in MB.COMMON)
    return out


def test_import_draws_nothing():
    """Importing ``make_brand`` writes no file: the committed art is left byte for byte."""
    paths = [BRAND / f"{p}-{lg}-{th}.svg" for p in PIECES for lg in LANGS for th in THEMES]
    before = [p.stat().st_mtime_ns for p in paths]
    _make_brand()
    assert [p.stat().st_mtime_ns for p in paths] == before


@pytest.mark.parametrize("asset", ["BTC", "MSFT"])
def test_card_a_values(asset):
    """Card (a) and the results figure: MAPE in price units of the LSTM and of the random walk."""
    nb = RES[asset]["naive_baseline_common_support"]
    assert D["mape"][asset]["net"] == nb["model_price"]["mape_pct"]
    assert D["mape"][asset]["rw"] == nb["naive_price"]["mape_pct"]
    # the README prints 10.51 / 3.31 (BTC) and 10.04 / 1.40 (MSFT)
    printed = {"BTC": ("10.51", "3.31"), "MSFT": ("10.04", "1.40")}[asset]
    assert (_f(nb["model_price"]["mape_pct"], 2), _f(nb["naive_price"]["mape_pct"], 2)) == printed


@pytest.mark.parametrize(
    ("asset", "lo", "hi", "cost"),
    [("BTC", "-0.078", "+0.101", "-49.8"), ("MSFT", "-0.136", "+0.108", "-32.1")],
)
def test_card_b_values(asset, lo, hi, cost):
    """Card (b): the 95% interval of the daily Sharpe contains zero; the return with 25 bp."""
    ls = RES[asset]["strategies"]["long_short_executed"]
    ci = ls["0bps"]["sharpe_daily_ci95_block"]
    assert D["sharpe"][asset] == {"est": ls["0bps"]["sharpe_daily"], "lo": ci[0], "hi": ci[1]}
    assert D["cost_return"][asset] == 100 * ls["25bps"]["cumulative_return"]
    assert (_f(ci[0], 3, True), _f(ci[1], 3, True)) == (lo, hi)
    assert ci[0] < 0 < ci[1]
    assert _f(D["cost_return"][asset], 1) == cost
    assert (D["bp"], MB.CI_LEVEL) == (25, 95)


def test_card_c_values():
    """Card (c): 16 of 20 seeds (p = 0.007) normalized and 9 of 20 (p = 0.26) in price units."""
    assert D["n_seeds"] == MS["n_seeds"] == len(ORD["norm"]["per_seed_diff"]) == 20
    for key, k, p in (("norm", 16, "0.007"), ("price", 9, "0.26")):
        wins = D["wins"][key]
        assert wins == [x < 0 for x in ORD[key]["per_seed_diff"]]
        assert sum(wins) == k == round(ORD[key]["frac_seeds_btc_lower"] * MS["n_seeds"])
        assert D["p"][key] == ORD[key]["ttest_pvalue"]
        assert _f(ORD[key]["ttest_pvalue"], 3 if key == "norm" else 2) == p


def test_card_d_values():
    """Card (d): 56 of 56 series lost to the random walk; 944 of 1540 pairs opposite to price."""
    ln = P2["previsores"]["LN"]
    assert (D["lost"], D["series"]) == (ln["holm_contra"], P2["series"]["total"]) == (56, 56)
    assert ln["S_positivo"] == 0 and ln["bruto_contra"] == 56  # no series with a positive gain
    assert (D["opposite"], D["pairs"]) == (P2["pares"]["discordantes_por_previsor"]["RW"], 1540)
    assert D["pairs"] == P2["pares"]["por_previsor"]
    assert D["opposite"] == 944


@pytest.mark.parametrize("lang", LANGS)
def test_files_exist_are_valid_xml_and_sized(lang):
    """Each language has banner, cards and results in both themes: XML, expected canvas size."""
    for piece in PIECES:
        for theme in THEMES:
            svg = BRAND / f"{piece}-{lang}-{theme}.svg"
            root = ET.parse(svg).getroot()
            assert root.tag == f"{SVG_NS}svg", svg.name
            w, h = SIZES[piece]
            assert root.get("viewBox") == f"0 0 {w} {h}", svg.name


def test_thirty_svg_and_the_dark_mark_exist():
    """The art is the 30 SVG files, and nothing else of that kind, plus the dark lockup."""
    found = sorted(p.name for p in BRAND.glob("*.svg"))
    assert found == sorted(f"{p}-{lg}-{th}.svg" for p in PIECES for lg in LANGS for th in THEMES)
    assert len(found) == 30
    assert (BRAND / "lab-lockup-dark.png").is_file()


@pytest.mark.parametrize("lang", LANGS)
def test_every_text_is_in_the_dictionary(lang):
    """Each text the delivered SVG draws is a string of its language's dictionary."""
    patterns = _dictionary(lang)
    for piece in PIECES:
        for theme in THEMES:
            svg = BRAND / f"{piece}-{lang}-{theme}.svg"
            for text in _svg_texts(svg):
                assert any(p.fullmatch(_clean(text)) for p in patterns), (svg.name, text)
    for text in MB.TEXTS[lang]["banner"]:  # the banner prints exactly its five lines
        drawn = {_clean(t) for t in _svg_texts(BRAND / f"banner-{lang}-light.svg")}
        assert _clean(text) in drawn


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("piece", PIECES)
def test_numbers_match_the_artifacts_in_every_language(piece, theme, lang):
    """The numbers printed in a language are the ones read from the artifacts, with its mark."""
    texts = _svg_texts(BRAND / f"{piece}-{lang}-{theme}.svg")
    assert _numbers(texts) == EXPECTED[piece]
    joined = " ".join(_clean(t) for t in texts)
    decimal = MB.TEXTS[lang]["dec"]
    wrong = "." if decimal == "," else ","
    assert not re.search(rf"\d{re.escape(wrong)}\d", joined), joined
    if decimal == ",":
        assert re.search(r"\d,\d", joined) or piece == "banner"


def test_languages_agree_with_each_other():
    """The five languages print the same numbers piece by piece (same sorted tokens)."""
    for piece in PIECES:
        runs = {lg: _numbers(_svg_texts(BRAND / f"{piece}-{lg}-light.svg")) for lg in LANGS}
        assert all(r == runs["en"] for r in runs.values()), piece


@pytest.mark.parametrize("piece", PIECES)
def test_hebrew_is_mirrored(piece):
    """Hebrew: texts at the mirrored x, alignment flipped, RLM first; the icon box flipped."""
    en = _builders("en", LIGHT)[piece]()
    he = _builders("he", LIGHT)[piece]()
    assert he.rtl and not en.rtl
    flip = {"left": "right", "right": "left", "center": "center"}
    assert len(en.ax.texts) == len(he.ax.texts)
    for te, th in zip(en.ax.texts, he.ax.texts, strict=True):
        assert th.get_position()[0] == pytest.approx(en.width - te.get_position()[0])
        assert th.get_position()[1] == te.get_position()[1]
        assert th.get_ha() == flip[te.get_ha()]
        assert th.get_text().startswith("\u200f") and not te.get_text().startswith("\u200f")
    if piece == "banner":  # the icon moves to the right edge
        be, bh = en.ax.patches[0], he.ax.patches[0]
        assert bh.get_x() == pytest.approx(en.width - be.get_x() - be.get_width())


def test_hebrew_numeric_axis_keeps_its_direction():
    """Card (b) in Hebrew: the interval sits on the same side of zero as in English."""
    sides = []
    for lang in ("en", "he"):
        cv = MB.findings(lang, LIGHT, D)
        zeros = [ln.get_xdata()[0] for ln in cv.ax.lines if ln.get_linewidth() == 1.2]
        bars = [p for p in cv.ax.patches if p.get_height() == 12]
        assert len(zeros) == len(bars) == 2
        sides.append([(b.get_x() - z) / b.get_width() for b, z in zip(bars, zeros, strict=True)])
    assert sides[0] == pytest.approx(sides[1])
    assert all(left < 0 for left in sides[0])  # the interval starts left of zero


def test_nothing_is_shrunk_below_readable():
    """No translation needed a font smaller than 85% of the designed size."""
    for lang in LANGS:
        for theme in (LIGHT, DARK):
            for piece, draw in _builders(lang, theme).items():
                for factor, text in draw().shrunk:
                    assert factor > 0.85, (lang, piece, factor, text)


def _price_level_values() -> list[float]:
    """Return the values of the results file that are in price units (levels, not percentages)."""
    out = []
    for a in ("BTC", "MSFT"):
        r = RES[a]
        for block in (r["price_scale"], r["naive_baseline_common_support"]["model_price"]):
            out += [block["rmse"], block["mae"]]
        out += [r["naive_baseline_common_support"]["naive_price"][k] for k in ("rmse", "mae")]
    pk = RES["BTC"]["peak_analysis"]
    out += [pk[k] for k in pk if k.endswith("price") or k.startswith(("pred_on", "true_on"))]
    return [v for v in out if isinstance(v, float)]


@pytest.mark.parametrize("lang", LANGS)
def test_no_local_path_text_element_image_or_price(lang):
    """No SVG has a local path, a text element, an image, or a number from a price series."""
    levels = _price_level_values()
    for piece in PIECES:
        for theme in THEMES:
            svg = BRAND / f"{piece}-{lang}-{theme}.svg"
            raw = svg.read_text(encoding="utf-8")
            for bad in (*LOCAL_PATHS, "file://", "<text", "<image"):
                assert bad not in raw, (svg.name, bad)
            for token in _numbers(_svg_texts(svg)):
                value = abs(float(token))
                assert all(abs(value - lv) > 0.005 for lv in levels), (svg.name, token)


def test_the_icon_and_the_module_read_no_price_series():
    """The module opens only the three result files; the icon is built from constants."""
    source = (BRAND / "make_brand.py").read_text(encoding="utf-8")
    for forbidden in ("npz", "predictions", "btc_usd", "msft.csv", "hash_utils", "read_csv"):
        assert forbidden not in source, forbidden
    assert len(MB.ICON_LEVELS) >= 5 and all(0 <= v <= 1 for v in MB.ICON_LEVELS)
    assert {p.name for p in (MB.RESULTS, MB.MULTISEED, MB.PART2)} == {
        "results.json",
        "multiseed.json",
        "numeros-parte-ii.json",
    }


def test_lab_lockup_light_is_untouched_and_dark_derives_from_it():
    """The light mark is the laboratory's original byte for byte; the dark one only recolours it."""
    light = BRAND / "lab-lockup-light.png"
    assert hashlib.sha256(light.read_bytes()).hexdigest() == LOCKUP_LIGHT_SHA256
    a = Image.open(light).convert("RGBA")
    b = Image.open(BRAND / "lab-lockup-dark.png").convert("RGBA")
    assert a.size == b.size
    assert ImageChops.difference(a.getchannel("A"), b.getchannel("A")).getbbox() is None
    ink = tuple(int(DARK["ink"][i : i + 2], 16) for i in (1, 3, 5))
    expected = Image.new("RGBA", a.size, (*ink, 0))
    expected.putalpha(a.getchannel("A"))
    assert ImageChops.difference(b, expected).getbbox() is None


@pytest.mark.parametrize("lang", LANGS)
def test_committed_art_equals_a_fresh_drawing(lang, tmp_path):
    """Drawing again gives the committed bytes (skipped when matplotlib is not the drawing one)."""
    sample = (BRAND / f"banner-{lang}-light.svg").read_text(encoding="utf-8")
    drawn_with = re.search(r"Matplotlib v([\d.]+)", sample)
    if not hasattr(matplotlib.ft2font, "__libraqm_version__"):
        pytest.skip("matplotlib built without libraqm: Hebrew cannot be laid out")
    if drawn_with is None or drawn_with.group(1) != matplotlib.__version__:
        pytest.skip("the committed art was drawn with another matplotlib version")
    for theme_name, theme in MB.THEMES.items():
        for piece, draw in _builders(lang, theme).items():
            name = f"{piece}-{lang}-{theme_name}.svg"
            draw().save(tmp_path / name)
            assert (tmp_path / name).read_bytes() == (BRAND / name).read_bytes(), name
