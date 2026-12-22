<!--
SPDX-License-Identifier: CC-BY-4.0
SPDX-FileCopyrightText: 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
-->

# תרומה

[English](../../CONTRIBUTING.md) · [Português (Brasil)](CONTRIBUTING.pt-BR.md) · [Español](CONTRIBUTING.es.md) · [Italiano](CONTRIBUTING.it.md) · **עברית**

> הנוסח המחייב הוא האנגלית; התרגום לעברית לא נבדק בידי דובר שפת אם.

החבילה הזו מתעדת שני ניסויים שכבר רצו, ולכן כמעט דבר בה אינו יכול להשתנות: הקבצים שב-`part2/` הם הבתים
שחושב להם גיבוב (hash) וקיבלו חותמת זמן, וכל עריכה שוברת את ההוכחה שלהם.

תרומות שימושיות:

- **דוחות שחזור.** הריצו `python -I run_all.py` (פייתון 3.11, הגרסאות שב-`.github/requirements/ci.txt`)
  ופתחו issue עם הסיכום שהוא מדפיס, הפלטפורמה שלכם והתוצאה. עם נתוני המחיר שהשגתם בעצמכם
  (`data/README.md` מסביר איך), דווחו גם מה ש-`scripts/derive_results.py` מדפיס.
- **החותם.** כל שינוי בקובץ מופץ משנה את שרשרת הגיבוב, ולכן pull request שנוגע באחד מהם נכשל ב-
  `make_provenance.py --verify` עד שמי שמתחזק את המאגר בונה את החותם מחדש (`python make_provenance.py --build`).
  הקבצים שב-`part2/` וכן `scripts/pipeline.py` מגובבים ברישומים מחוץ לחותם ולעולם אינם נערכים.
- **תיקונים.** תיקון לקובץ מופץ, לטבלה או לטקסט הוא גרסה חדשה, עם חותם חדש וגרסה חדשה ב-Zenodo; הערות
  הגרסה אומרות מה השתנה ומדוע. רישומים קפואים (`part2/`, `scripts/pipeline.py`, הטבלאות הקפואות שב-`output/`)
  לעולם אינם נערכים: טעות בהם מוצהרת ב-`REPRODUCIBILITY.md` ("Conventions and limits of the numbers") ואם היא
  משנה מספר, בקובץ נגזר מתוקן לצד המקור, ושניהם נשמרים.
- **פגמים במאמתים** (`run_all.py`, `make_provenance.py`, `verify_paper_numbers.py`,
  `scripts/derive_results.py`, `tests/`): pull request עם בדיקה שנכשלת לפני התיקון.
- **חזרה על הניסוי בנכסים אחרים או בחלוקה אחרת** היא ניסוי חדש: פרסמו אותה ככזו וצטטו את החבילה הזו.

הקוד עוקב אחרי `ruff` (שורה של 100 תווים, docstrings בסגנון numpy) ו-`interrogate` ב-100%. הקומיטים חתומים.
דיווחי אבטחה ופרטיות: ראו [SECURITY.md](../../SECURITY.md).

ההשתתפות כפופה ל[קוד ההתנהגות](CODE_OF_CONDUCT.he.md).
