"""Text-to-PDF conversion for tailored resumes and cover letters.

Parses the structured text resume format, renders via an HTML/CSS template,
and exports to PDF using headless Chromium via Playwright.
"""

import logging
import re
from pathlib import Path

from applypilot.config import TAILORED_DIR

log = logging.getLogger(__name__)


# ── Section Header Aliases ───────────────────────────────────────────────
# Mirrors validator.py's section_variants -- different resumes/LLM outputs
# use different header phrasing for the same section. Map every known
# variant to the canonical name build_html()/build_docx() actually check for.
SECTION_ALIASES: dict[str, str] = {
    "summary": "SUMMARY",
    "professional summary": "SUMMARY",
    "profile": "SUMMARY",
    "technical skills": "TECHNICAL SKILLS",
    "skills": "TECHNICAL SKILLS",
    "tech stack": "TECHNICAL SKILLS",
    "core skills": "TECHNICAL SKILLS",
    "technologies": "TECHNICAL SKILLS",
    "experience": "EXPERIENCE",
    "work experience": "EXPERIENCE",
    "professional experience": "EXPERIENCE",
    "projects": "PROJECTS",
    "personal projects": "PROJECTS",
    "key projects": "PROJECTS",
    "selected projects": "PROJECTS",
    "technical projects": "PROJECTS",
    "education": "EDUCATION",
    "academic background": "EDUCATION",
}


def _canonical_section(line: str) -> str | None:
    """Return the canonical section name for a header line, or None if it
    isn't a recognized section header at all (e.g. an entry title)."""
    return SECTION_ALIASES.get(line.strip().lower())


# ── Resume Parser ────────────────────────────────────────────────────────

def parse_resume(text: str) -> dict:
    """Parse a structured text resume into sections.

    Expects a format with header lines (name, title, location, contact)
    followed by ALL-CAPS section headers (SUMMARY, TECHNICAL SKILLS, etc.).

    Args:
        text: Full resume text.

    Returns:
        {"name": str, "title": str, "location": str, "contact": str, "sections": dict}
    """
    lines = [line.rstrip() for line in text.strip().split("\n")]

    # Header: first few lines before the first recognized section header
    header_lines: list[str] = []
    body_start = 0
    for i, line in enumerate(lines):
        if _canonical_section(line.strip()):
            body_start = i
            break
        if line.strip():
            header_lines.append(line.strip())

    name = header_lines[0] if len(header_lines) > 0 else ""

    # Content-based classification instead of assuming a fixed line order --
    # not every resume has a separate "title" line between name and contact.
    contact_like = re.compile(
        r"@|linkedin\.com|github\.com|\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}",
        re.IGNORECASE,
    )
    title = ""
    location = ""
    contact_parts: list[str] = []
    for line in header_lines[1:]:
        if contact_like.search(line):
            contact_parts.append(line)
        elif not title:
            title = line
        elif not location:
            location = line
    contact = " | ".join(contact_parts)

    # Split body into sections by ALL-CAPS headers
    sections: dict[str, str] = {}
    current_section: str | None = None
    current_lines: list[str] = []

    for line in lines[body_start:]:
        stripped = line.strip()
        # Detect section headers (all caps, no leading dash/bullet, longer than 3 chars)
        if (
            stripped
            and stripped == stripped.upper()
            and not stripped.startswith("-")
            and len(stripped) > 3
            and not stripped.startswith("\u2022")
        ):
            canonical = _canonical_section(stripped)
            if canonical:
                if current_section:
                    sections[current_section] = "\n".join(current_lines).strip()
                current_section = canonical
                current_lines = []
                continue
            # All-caps line that isn't a known section header (e.g. an
            # ALL-CAPS company name in an entry title) -- treat as content,
            # not a new section.
        current_lines.append(line)

    if current_section:
        sections[current_section] = "\n".join(current_lines).strip()

    return {
        "name": name,
        "title": title,
        "location": location,
        "contact": contact,
        "sections": sections,
    }


def parse_skills(text: str) -> list[tuple[str, str]]:
    """Parse skills section into (category, value) pairs.

    Args:
        text: The TECHNICAL SKILLS section text.

    Returns:
        List of (category_name, skills_string) tuples.
    """
    skills: list[tuple[str, str]] = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if ":" in line:
            cat, val = line.split(":", 1)
            skills.append((cat.strip(), val.strip()))
    return skills


def parse_entries(text: str) -> list[dict]:
    """Parse experience/project entries from section text.

    Args:
        text: The EXPERIENCE or PROJECTS section text.

    Returns:
        List of {"title": str, "subtitle": str, "bullets": list[str]} dicts.
    """
    entries: list[dict] = []
    lines = text.strip().split("\n")
    current: dict | None = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("- ") or stripped.startswith("\u2022 "):
            if current:
                current["bullets"].append(stripped[2:].strip())
        elif current is None or (
            not stripped.startswith("-")
            and not stripped.startswith("\u2022")
            and len(current.get("bullets", [])) > 0
        ):
            # New entry
            if current:
                entries.append(current)
            current = {"title": stripped, "subtitle": "", "bullets": []}
        elif current and not current["subtitle"]:
            current["subtitle"] = stripped
        else:
            if current:
                current["bullets"].append(stripped)

    if current:
        entries.append(current)

    return entries


# ── HTML Template ────────────────────────────────────────────────────────

_MONTHS = (
    "jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec"
)
_DATE_RE = re.compile(
    rf"(?:\b(?:{_MONTHS})[a-z]*\.?\s*\d{{4}}\b|\b\d{{4}}\b|\bpresent\b|\bcurrent\b)",
    re.IGNORECASE,
)


def _looks_like_dates(part: str) -> bool:
    """True if a header segment reads like a date or date range."""
    return bool(_DATE_RE.search(part))


def _split_entry_header(title: str) -> tuple[str, str, str, str] | None:
    """Split a 4-part pipe-delimited entry header into its parts.

    Handles both supported orderings by locating the date segment rather than
    trusting a fixed position:
      - 'Title | Dates | Company | Location'
      - 'Title | Company | Location | Dates'  (legacy)

    Returns (title, company, location, dates), or None if the header isn't a
    4-part pipe-delimited format (e.g. a PROJECTS entry with no company).
    """
    parts = [p.strip() for p in title.split("|")]
    if len(parts) != 4:
        return None
    head, a, b, c = parts
    # Date segment position disambiguates the two orderings.
    if _looks_like_dates(a) and not _looks_like_dates(c):
        return head, b, c, a
    return head, a, b, c


def parse_education(text: str) -> list[dict]:
    """Parse EDUCATION section lines into structured degree entries.

    Each non-empty line is expected to be pipe-delimited, in either
    'Degree | Dates | School | Location' or the legacy
    'Degree | School | Location | Dates' order. Lines that don't match the
    4-part shape are kept as a plain degree line so nothing is ever dropped.
    """
    entries: list[dict] = []
    for line in text.strip().split("\n"):
        stripped = line.strip().lstrip("-\u2022").strip()
        if not stripped:
            continue
        parsed = _split_entry_header(stripped)
        if parsed:
            degree, school, location, dates = parsed
        else:
            parts = [p.strip() for p in stripped.split("|")]
            degree = parts[0]
            school = parts[1] if len(parts) > 1 else ""
            location = parts[2] if len(parts) > 2 else ""
            dates = ""
            for p in parts[1:]:
                if _looks_like_dates(p):
                    dates = p
                    if p == school:
                        school = location
                        location = ""
                    elif p == location:
                        location = ""
                    break
        entries.append(
            {"degree": degree, "school": school, "location": location, "dates": dates}
        )
    return entries


def _linkify_contact_part(part: str) -> str:
    """Turn a contact-line piece into a real hyperlink if it's an email,
    LinkedIn, or GitHub URL. Plain text (e.g. phone number) passes through.
    """
    lowered = part.lower()
    if "@" in part:
        return f'<a href="mailto:{part}">{part}</a>'
    if "linkedin.com" in lowered:
        url = part if part.startswith("http") else f"https://{part.lstrip('/')}"
        return f'<a href="{url}">{part}</a>'
    if "github.com" in lowered:
        url = part if part.startswith("http") else f"https://{part.lstrip('/')}"
        return f'<a href="{url}">GitHub</a>'
    return part


def build_html(resume: dict) -> str:
    """Build professional resume HTML from parsed data.

    Args:
        resume: Parsed resume dict from parse_resume().

    Returns:
        Complete HTML string ready for PDF rendering.
    """
    sections = resume["sections"]

    # Skills
    skills_html = ""
    if "TECHNICAL SKILLS" in sections:
        skills = parse_skills(sections["TECHNICAL SKILLS"])
        rows = ""
        for cat, val in skills:
            rows += f'<div class="skill-row"><span class="skill-cat">{cat}:</span> {val}</div>\n'
        skills_html = f'<div class="section"><div class="section-title">Technical Skills</div>{rows}</div>'

    # Experience
    exp_html = ""
    if "EXPERIENCE" in sections:
        entries = parse_entries(sections["EXPERIENCE"])
        items = ""
        for e in entries:
            bullets = "".join(f"<li>{b}</li>" for b in e["bullets"])
            parsed = _split_entry_header(e["title"])
            if parsed:
                job_title, company, location, dates = parsed
                header_html = (
                    f'<div class="entry-row"><span class="entry-title">{job_title}</span>'
                    f'<span class="entry-date">{dates}</span></div>'
                    f'<div class="entry-row"><span class="entry-company">{company}</span>'
                    f'<span class="entry-location">{location}</span></div>'
                )
            else:
                subtitle = f'<div class="entry-subtitle">{e["subtitle"]}</div>' if e["subtitle"] else ""
                header_html = f'<div class="entry-title">{e["title"]}</div>{subtitle}'
            items += f'<div class="entry">{header_html}<ul>{bullets}</ul></div>'
        exp_html = f'<div class="section"><div class="section-title">Experience</div>{items}</div>'

    # Projects
    proj_html = ""
    if "PROJECTS" in sections:
        entries = parse_entries(sections["PROJECTS"])
        items = ""
        for e in entries:
            bullets = "".join(f"<li>{b}</li>" for b in e["bullets"])
            parsed = _split_entry_header(e["title"])
            if parsed:
                job_title, company, location, dates = parsed
                header_html = (
                    f'<div class="entry-row"><span class="entry-title">{job_title}</span>'
                    f'<span class="entry-date">{dates}</span></div>'
                    f'<div class="entry-row"><span class="entry-company">{company}</span>'
                    f'<span class="entry-location">{location}</span></div>'
                )
            else:
                subtitle = f'<div class="entry-subtitle">{e["subtitle"]}</div>' if e["subtitle"] else ""
                header_html = f'<div class="entry-title">{e["title"]}</div>{subtitle}'
            items += f'<div class="entry">{header_html}<ul>{bullets}</ul></div>'
        proj_html = f'<div class="section"><div class="section-title">Projects</div>{items}</div>'

    # Education
    edu_html = ""
    if "EDUCATION" in sections:
        items = ""
        for e in parse_education(sections["EDUCATION"]):
            items += (
                f'<div class="entry">'
                f'<div class="entry-row"><span class="entry-title">{e["degree"]}</span>'
                f'<span class="entry-date">{e["dates"]}</span></div>'
                f'<div class="entry-row"><span class="entry-company">{e["school"]}</span>'
                f'<span class="entry-location">{e["location"]}</span></div>'
                f'</div>'
            )
        edu_html = f'<div class="section"><div class="section-title">Education</div>{items}</div>'

    # Summary
    summary_html = ""
    if "SUMMARY" in sections:
        summary_html = f'<div class="section"><div class="section-title">Summary</div><div class="summary">{sections["SUMMARY"].strip()}</div></div>'

    # Contact line parsing -- linkify email/LinkedIn/GitHub
    contact = resume["contact"]
    contact_parts = [p.strip() for p in contact.split("|")] if contact else []
    contact_html = " &nbsp;|&nbsp; ".join(_linkify_contact_part(p) for p in contact_parts)

    # Location line (may be empty)
    location_html = f'<div class="location">{resume["location"]}</div>' if resume["location"] else ""

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
@page {{
    size: letter;
    margin: 0.35in 0.5in;
}}
* {{
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}}
body {{
    font-family: 'Calibri', 'Segoe UI', Arial, sans-serif;
    font-size: 10pt;
    line-height: 1.35;
    color: #1a1a1a;
}}
.header {{
    text-align: center;
    margin-bottom: 4px;
    padding-bottom: 4px;
    border-bottom: 1.5px solid #2a7ab5;
}}
.name {{
    font-size: 18pt;
    font-weight: 700;
    color: #1a3a5c;
    letter-spacing: 0.5px;
}}
.title {{
    font-size: 10.5pt;
    color: #3a6b8c;
    margin: 1px 0;
}}
.location {{
    font-size: 9pt;
    color: #555;
}}
.contact {{
    font-size: 9pt;
    color: #444;
    margin-top: 1px;
}}
.contact a {{
    color: #2c3e50;
    text-decoration: none;
}}
.section {{
    margin-top: 5px;
}}
.section-title {{
    font-size: 10pt;
    font-weight: 700;
    color: #1a3a5c;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    border-bottom: 1.5px solid #2a7ab5;
    padding-bottom: 1px;
    margin-bottom: 3px;
}}
.summary {{
    font-size: 9.5pt;
    color: #333;
    line-height: 1.4;
}}
.skill-row {{
    font-size: 9.5pt;
    margin: 0;
    line-height: 1.35;
}}
.skill-cat {{
    font-weight: 600;
    color: #1a3a5c;
}}
.entry {{
    margin-bottom: 4px;
}}
.entry-title {{
    font-weight: 600;
    font-size: 10pt;
    color: #1a3a5c;
    break-after: avoid;
}}
.entry-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    break-after: avoid;
}}
.entry-row .entry-title {{
    break-after: unset;
}}
.entry-date, .entry-location {{
    font-size: 9pt;
    color: #555;
    white-space: nowrap;
    padding-left: 8px;
}}
.entry-company {{
    font-size: 9.5pt;
    font-style: italic;
    color: #4a7a9b;
}}
.entry-subtitle {{
    font-size: 9pt;
    color: #4a7a9b;
    font-style: italic;
    margin-bottom: 1px;
}}
ul {{
    margin-left: 14px;
    padding: 0;
}}
li {{
    font-size: 9.5pt;
    margin-bottom: 1px;
    line-height: 1.35;
    break-inside: avoid;
}}
.edu {{
    font-size: 10pt;
}}
</style>
</head>
<body>
<div class="header">
    <div class="name">{resume['name']}</div>
    <div class="title">{resume['title']}</div>
    {location_html}
    <div class="contact">{contact_html}</div>
</div>
{summary_html}
{skills_html}
{exp_html}
{proj_html}
{edu_html}
</body>
</html>"""


# ── PDF Renderer ─────────────────────────────────────────────────────────

def render_pdf(html: str, output_path: str) -> None:
    """Render HTML to PDF using Playwright's headless Chromium.

    Args:
        html: Complete HTML string.
        output_path: Path to write the PDF file.
    """
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(html, wait_until="networkidle")
        page.pdf(
            path=output_path,
            format="Letter",
            margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
            print_background=True,
        )
        browser.close()


# ── Public API ───────────────────────────────────────────────────────────

def convert_to_pdf(
    text_path: Path, output_path: Path | None = None, html_only: bool = False
) -> Path:
    """Convert a text resume/cover letter to PDF.

    Args:
        text_path: Path to the .txt file to convert.
        output_path: Optional override for the output path. Defaults to same
            name with .pdf extension.
        html_only: If True, output HTML instead of PDF.

    Returns:
        Path to the generated PDF (or HTML) file.
    """
    text_path = Path(text_path)
    text = text_path.read_text(encoding="utf-8")
    resume = parse_resume(text)
    html = build_html(resume)

    if html_only:
        out = output_path or text_path.with_suffix(".html")
        out = Path(out)
        out.write_text(html, encoding="utf-8")
        log.info("HTML generated: %s", out)
        return out

    out = output_path or text_path.with_suffix(".pdf")
    out = Path(out)
    render_pdf(html, str(out))
    log.info("PDF generated: %s", out)
    return out


def batch_convert(limit: int = 50) -> int:
    """Convert .txt files in TAILORED_DIR that don't have corresponding PDFs.

    Scans for .txt files (excluding _JOB.txt and _REPORT.json), checks if a
    .pdf with the same stem already exists, and converts any that are missing.

    Args:
        limit: Maximum number of files to convert.

    Returns:
        Number of PDFs generated.
    """
    if not TAILORED_DIR.exists():
        log.warning("Tailored directory does not exist: %s", TAILORED_DIR)
        return 0

    txt_files = sorted(TAILORED_DIR.glob("*.txt"))
    # Exclude _JOB.txt and _CL.txt files from resume conversion
    # (they get their own conversion calls)
    candidates = [
        f for f in txt_files
        if not f.name.endswith("_JOB.txt")
    ]

    # Filter to those without a corresponding PDF
    to_convert: list[Path] = []
    for f in candidates:
        pdf_path = f.with_suffix(".pdf")
        if not pdf_path.exists():
            to_convert.append(f)
        if len(to_convert) >= limit:
            break

    if not to_convert:
        log.info("All text files already have PDFs.")
        return 0

    log.info("Converting %d files to PDF...", len(to_convert))
    converted = 0
    for f in to_convert:
        try:
            convert_to_pdf(f)
            converted += 1
        except Exception as e:
            log.error("Failed to convert %s: %s", f.name, e)

    log.info("Done: %d/%d PDFs generated in %s", converted, len(to_convert), TAILORED_DIR)
    return converted