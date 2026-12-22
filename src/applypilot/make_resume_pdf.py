"""
make_resume_pdf.py — turn resume.txt into resume.pdf for ApplyPilot.

Fixes the fpdf2 "Not enough horizontal space to render a single character"
error, which happens when a line contains a long unspaced token (a URL,
email, or long path) that's wider than the page. This pre-wraps every
line at a safe character width before handing it to fpdf, so nothing
ever exceeds the printable width.

Usage:
    python make_resume_pdf.py
    python make_resume_pdf.py --txt path\to\resume.txt --pdf path\to\resume.pdf
"""
import argparse
import textwrap
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos

DEFAULT_DIR = Path.home() / ".applypilot"

ap = argparse.ArgumentParser()
ap.add_argument("--txt", default=str(DEFAULT_DIR / "resume.txt"))
ap.add_argument("--pdf", default=str(DEFAULT_DIR / "resume.pdf"))
args = ap.parse_args()

txt_path = Path(args.txt)
pdf_path = Path(args.pdf)

if not txt_path.exists():
    raise SystemExit(f"Not found: {txt_path}")

raw_text = txt_path.read_text(encoding="utf-8", errors="replace")

# Replace characters outside fpdf2's core-font (latin-1) range so nothing
# silently breaks -- smart quotes, em-dashes, bullets, etc.
replacements = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2022": "-", "\u00a0": " ",
}
for bad, good in replacements.items():
    raw_text = raw_text.replace(bad, good)
raw_text = raw_text.encode("latin-1", errors="replace").decode("latin-1")

pdf = FPDF(format="Letter")
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()
pdf.set_font("Helvetica", size=10)

max_width = pdf.epw  # effective printable width in mm, accounts for margins


def wrap_to_width(line: str) -> list[str]:
    """Wrap a line so every piece actually fits pdf.epw, measured with
    the real font metrics -- not a guessed character count. Handles
    long unspaced tokens (URLs, emails) by hard-splitting them too.
    """
    words = line.split(" ")
    out_lines: list[str] = []
    current = ""

    def fits(s: str) -> bool:
        return pdf.get_string_width(s) <= max_width

    for word in words:
        # Hard-split any single word that alone is wider than the page
        while not fits(word):
            lo, hi = 1, len(word)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if fits(word[:mid]):
                    lo = mid
                else:
                    hi = mid - 1
            out_lines.append(word[:lo])
            word = word[lo:]

        candidate = f"{current} {word}".strip()
        if fits(candidate):
            current = candidate
        else:
            if current:
                out_lines.append(current)
            current = word

    if current:
        out_lines.append(current)
    return out_lines or [""]


for line in raw_text.splitlines():
    if not line.strip():
        pdf.ln(4)
        continue
    for sub_line in wrap_to_width(line):
        pdf.multi_cell(0, 5, sub_line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

pdf.output(str(pdf_path))
print(f"Wrote {pdf_path}")