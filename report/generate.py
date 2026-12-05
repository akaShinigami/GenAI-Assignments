import argparse
from html import escape
from pathlib import Path
from string import Template

import fitz

from src.dataset import manifests
from src.evaluate import evaluated_rows
from src.prompts import PROMPT_DIR, STRATEGIES
from src.schema import CATEGORIES


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/assignment1/20261204T190705Z-2618852bb708"
LABELS = dict(zip(STRATEGIES, ("Direct", "Structured")))

CSS = """
body { font-family: serif; color: #17212b; font-size: 10.2pt; line-height: 1.17; }
p { margin: 0 0 6pt; }
h1 { font-family: sans-serif; font-size: 23pt; line-height: 1.04; color: #142a40;
     margin: 0 0 4pt; }
h2 { font-family: sans-serif; font-size: 12.6pt; color: #142a40; margin: 11pt 0 4pt; }
.first { margin-top: 0; }
.course, .subtitle, .note { font-family: sans-serif; font-size: 9pt; color: #42515f; }
.course { margin-bottom: 12pt; }
.subtitle { margin-bottom: 11pt; }
.prompt { font-size: 9.35pt; margin-bottom: 5pt; }
code { font-family: monospace; font-size: 0.9em; }
a { color: #174e74; text-decoration: underline; }
table { border-collapse: collapse; border-spacing: 0; margin-bottom: 8pt; }
th, td { padding: 3pt 6pt; text-align: left; border: 0.45pt solid #bac6cf; }
th { font-family: sans-serif; background: #e8eef3; color: #142a40; font-size: 9pt; }
td { font-size: 9.7pt; }
"""


def prompt_html(text: str) -> str:
    return escape(text.strip()).replace("\n", "<br>")


def metrics(rows: list) -> tuple:
    size = len(rows)
    type_correct = sum(row["type_correct"] == "yes" for row in rows)
    claim_correct = sum(row["claim_correct"] == "yes" for row in rows)
    score = sum(int(row["explanation_score"]) for row in rows) / size
    return type_correct, claim_correct, score, size


def accuracy(count: int, size: int) -> str:
    return f"{count}/{size} ({100 * count / size:.1f}%)"


def report_html(rows: list) -> str:
    headings = ("Pair", "Strategy", "Type correct", "Claim correct", "Explanation (1-5)")
    widths = (38, 90, 92, 94, 123)
    table = ["<table><tr>" + "".join(
        f'<th style="width: {width}pt">{heading}</th>' for heading, width in zip(headings, widths)
    ) + "</tr>"]
    for row in rows:
        cells = (row["pair_id"].rsplit("-pair", 1)[-1], LABELS[row["strategy"]],
                 row["type_correct"].title(), row["claim_correct"].title(), row["explanation_score"])
        table.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in cells) + "</tr>")
    table.append("</table>")
    type_correct, claim_correct, score, size = metrics(rows)
    overall = (
        f"Overall, conflict type was correct in {accuracy(type_correct, size)} and the claim in "
        f"{accuracy(claim_correct, size)}. Mean explanation quality was {score:.2f}/5."
    )
    summaries = []
    for strategy in STRATEGIES:
        types, claims, mean, count = metrics([row for row in rows if row["strategy"] == strategy])
        summaries.append(f"{LABELS[strategy]} scored {accuracy(types, count)} for type, "
                         f"{accuracy(claims, count)} for claim, and {mean:.2f}/5 for explanation.")
    category_lines = "\n".join(f"- {key}: {value}" for key, value in CATEGORIES.items())
    shared = (PROMPT_DIR / "shared-v1.txt").read_text(encoding="utf-8").format(categories=category_lines)
    source = Template((ROOT / "report/report_source.html").read_text(encoding="utf-8"))
    return source.substitute(
        direct_prompt=prompt_html((PROMPT_DIR / "direct-v1.txt").read_text(encoding="utf-8")),
        structured_prompt=prompt_html((PROMPT_DIR / "structured-v1.txt").read_text(encoding="utf-8")),
        shared_prompt=prompt_html(shared),
        comparison="".join(table), overall_results=overall, strategy_results=" ".join(summaries),
    )


def generate(output: Path) -> None:
    rows = evaluated_rows(RUN / "evaluation.csv", set(manifests(ROOT / "data/pairs")))
    sections = report_html(rows).split("<!-- pagebreak -->")
    if len(sections) != 2:
        raise ValueError("the report source must contain two pages")
    with fitz.open() as document:
        for number, content in enumerate(sections, start=1):
            page = document.new_page(width=595, height=842)
            body = fitz.Rect(46, 39, 549, 798)
            space, scale = page.insert_htmlbox(body, content, css=CSS, scale_low=1)
            if space < 0 or scale != 1:
                raise ValueError(f"report page {number} does not fit at full size")
            page.insert_text((46, 817), "RPTU · Assignment 1", fontname="helv", fontsize=8,
                             color=(0.30, 0.35, 0.40))
            page.insert_text((527, 817), f"{number} / 2", fontname="helv", fontsize=8,
                             color=(0.30, 0.35, 0.40))
        document.set_metadata({"title": "Detecting Scientific Conflicts with Prompting",
                               "subject": "RPTU Engineering with Generative AI, Assignment 1"})
        document.save(output, garbage=4, deflate=True, no_new_id=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the two-page Assignment 1 report")
    parser.add_argument("--output", type=Path, default=ROOT / "report/report.pdf")
    generate(parser.parse_args().output)
