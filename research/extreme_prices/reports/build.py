"""Joins the parts of the report, adds the cited references from the literature review, and writes REPORT.md and REPORT.pdf (pandoc, xelatex)."""
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CITED = [3, 4, 2, 1, 5, 10, 14, 15, 16, 17, 33, 34, 35, 36, 44, 66, 70, 12, 24, 29, 50, 52, 59, 60]
HEAD = """---
title: "Can We Anticipate Extreme Electricity Prices?"
subtitle: "A Comparative Study of Statistical Learning, Extreme Value Theory and Foundation Models"
date: "27 December 2026"
---

## Abstract

"""
rows = {int(m[1]): m for m in re.finditer(r"^\| (\d+) \| (.+?) \| (.+?) \| [A-Z] \| (.+?) \|", (HERE.parent / "documentation/LITERATURE_REVIEW.md").read_text(), re.M)}
refs = "\n".join(f"- {rows[k][2]}. {rows[k][3]}. {rows[k][4]}" for k in sorted(CITED, key=lambda k: rows[k][2]))
part = lambda n: (HERE / "parts" / f"{n}.md").read_text().strip()
text = HEAD + part("abstract") + "\n\n" + part("a") + "\n\n" + part("b") + "\n\n" + refs + "\n\n" + part("appendix") + "\n"
(HERE / "REPORT.md").write_text(text)
# print version: links to local files become plain text
pdf = re.sub(r"(?<!!)\[([^\]]+)\]\((?!http)[^)]+\)", r"\1", text)
subprocess.run(["pandoc", "-f", "markdown-implicit_figures", "-o", "REPORT.pdf", "--pdf-engine=xelatex", "-V", "mainfont=Helvetica Neue", "-V", "geometry:margin=2.2cm", "-V", "fontsize=10pt", "-V", "colorlinks=true"], input=pdf, text=True, cwd=HERE, check=True)
print("report written:", len(text.split()), "words")
