#!/usr/bin/env python3
"""
augment_resume.py — add a couple of JD-relevant bullet points to an EXISTING
resume. Does NOT rewrite the resume like tailor.py does (no summary rewrite,
no reordering, no rewording every bullet). It leaves your resume text exactly
as-is and inserts 1-3 new bullets into the most relevant existing EXPERIENCE
or PROJECTS entry, grounded only in your real skills/metrics/companies from
profile.json.

Requires the same environment as the rest of ApplyPilot:
  - `pip install applypilot` (for applypilot.config, applypilot.llm)
  - profile.json set up (~/.applypilot/profile.json)
  - resume.txt in the same structured format tailor.py expects
    (NAME / TITLE / CONTACT header, then ALL-CAPS section headers:
    SUMMARY, TECHNICAL SKILLS, EXPERIENCE, PROJECTS, EDUCATION)

Usage:
    python augment_resume.py --url "https://app.careerpuck.com/job-board/lyft/job/8761940002"
    python augment_resume.py --jd-file jd.txt
    python augment_resume.py --jd-file jd.txt --title "Senior Backend Engineer" --company "Acme"
    python augment_resume.py --url "<job link>" --max-bullets 3 --in-place
    python augment_resume.py --url "<job link>" --resume-txt path\\to\\resume.txt --out path\\to\\updated.txt

What it does NOT do:
  - Does not touch the SUMMARY, TITLE, or existing bullets
  - Does not reorder sections, skills, or experience entries
  - Does not add tools/languages outside your skills_boundary in profile.json
  - Does not invent metrics -- only rephrases/highlights real ones from
    resume_facts.real_metrics, or omits numbers if none fit naturally
"""

import argparse
import difflib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from applypilot.config import RESUME_PATH, load_profile, load_env

# The immutable, canonical starting point for EVERY tailoring run. Tailoring
# always reads from here by default -- never from RESUME_PATH -- so that
# bullets added for one job can't compound onto bullets added for a
# previous job. RESUME_PATH remains the separate "live" resume that
# --in-place updates and that apply_one.py falls back to when no per-job
# archived resume is specified.
BASE_RESUME_PATH = RESUME_PATH.with_name("base_resume.txt")
from applypilot.llm import get_client
from applypilot import sponsorship
from applypilot.scoring.validator import (
    FABRICATION_WATCHLIST,
    BANNED_WORDS,
    sanitize_text,
)


def _build_prompt(profile: dict, resume_text: str, jd_text: str, max_bullets: int) -> str:
    boundary = profile.get("skills_boundary", {})
    resume_facts = profile.get("resume_facts", {})

    all_skills: list[str] = []
    for items in boundary.values():
        if isinstance(items, list):
            all_skills.extend(items)
    skills_str = ", ".join(all_skills) if all_skills else "N/A"

    real_metrics = resume_facts.get("real_metrics", [])
    metrics_str = ", ".join(real_metrics) if real_metrics else "N/A"

    companies = resume_facts.get("preserved_companies", [])
    companies_str = ", ".join(companies) if companies else "N/A"

    banned_str = ", ".join(BANNED_WORDS)

    return f"""You are helping add a SMALL number of new resume bullets -- NOT rewriting the resume.

You will be given the candidate's EXISTING resume text (do not change anything except adding bullets)
and a target JOB DESCRIPTION.

## YOUR ONLY JOB:
Suggest at most {max_bullets} NEW bullet points that:
1. Describe REAL work the candidate already did (visible in their existing resume, or implied by
   their real companies/projects below) -- just told from an angle that speaks to THIS job description.
2. Use ONLY skills/tools from this allowed list: {skills_str}
   You may mention up to 2 closely related tools if genuinely implied by the existing work
   (e.g. Kubernetes if Docker is already there), but do not introduce a new language or framework.
3. Only use these real metrics if a number is needed: {metrics_str}
   Do not invent new numbers.
4. Only attach a new bullet to an EXISTING entry from these real companies/projects: {companies_str}
   or an existing PROJECTS entry already in the resume below.

## DO NOT:
- Rewrite, reword, or touch any existing bullet, the summary, or the title.
- Add a new company, project, role, or degree that isn't already in the resume.
- Suggest a bullet that says essentially the same thing as a bullet ALREADY in the resume below, even
  with different wording. Read every existing bullet under an entry before proposing a new one for it.
- Use any of these banned words/phrases: {banned_str}
- Use em dashes.

## EXISTING RESUME (for reference only -- do not modify, just pick where new bullets attach):
{resume_text}

## TARGET JOB DESCRIPTION:
{jd_text}

## OUTPUT FORMAT:
Return ONLY valid JSON, no markdown fences, no commentary:
{{"bullets": [{{"section": "EXPERIENCE or PROJECTS", "target_header": "<exact header line copied from the resume above, e.g. 'Software Engineer at Acme Corp'>", "bullet": "<the new bullet text, no leading dash>"}}]}}

Return fewer than {max_bullets} bullets if you can't find that many genuinely-grounded additions. Never pad with weak or generic bullets just to hit the count."""


def _extract_company_from_url(url: str) -> str:
    """Guess the company name from the job posting URL's path.

    Most ATS platforms put the company slug directly in the URL:
      jobs.ashbyhq.com/<company>/...
      job-boards.greenhouse.io/<company>/jobs/...
      jobs.lever.co/<company>/...
      app.careerpuck.com/job-board/<company>/job/...
      <company>.wd1.myworkdayjobs.com/...   (subdomain, not path)
    Returns "" if nothing recognizable is found (caller should fall back
    to the page title or a manual --company).
    """
    if not url:
        return ""

    from urllib.parse import urlparse
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path_parts = [p for p in parsed.path.split("/") if p]

    def _titleize(slug: str) -> str:
        return slug.replace("-", " ").replace("_", " ").strip().title()

    if "ashbyhq.com" in host and path_parts:
        return _titleize(path_parts[0])
    if "greenhouse.io" in host and path_parts:
        return _titleize(path_parts[0])
    if "lever.co" in host and path_parts:
        return _titleize(path_parts[0])
    if "careerpuck.com" in host and len(path_parts) >= 2 and path_parts[0] == "job-board":
        return _titleize(path_parts[1])
    if "myworkdayjobs.com" in host:
        # company is the subdomain prefix, e.g. acme.wd1.myworkdayjobs.com
        sub = host.split(".")[0]
        if sub and sub not in ("www", "jobs"):
            return _titleize(sub)

    return ""


def _clean_page_title(page_title: str, company: str) -> str:
    """Strip a trailing '- Company' / '| Company' / 'at Company' suffix
    from a browser tab title, if it matches the detected company, leaving
    just the job title itself."""
    if not page_title:
        return page_title
    title = page_title.strip()
    if company:
        for sep in (" - ", " | ", " at ", " @ "):
            suffix = f"{sep}{company}"
            if title.lower().endswith(suffix.lower()):
                return title[: -len(suffix)].strip()
    # Generic fallback: drop a trailing "- Something" segment if present,
    # since that's almost always the company/site name on job boards.
    for sep in (" - ", " | "):
        if sep in title:
            return title.split(sep)[0].strip()
    return title


def fetch_jd_from_url(url: str, headless: bool = True, timeout_ms: int = 30000,
                       max_attempts: int = 3) -> tuple[str, str]:
    """Fetch a job posting page and extract its visible text as the JD.

    Uses headless Chromium (via Playwright) rather than a plain HTTP request
    because most ATS job boards (Greenhouse, Ashby, Lever, CareerPuck, etc.)
    render the actual posting client-side with JS -- a raw requests.get()
    would just return an empty shell.

    Retries on transient connection failures (ERR_CONNECTION_RESET, timeouts)
    with backoff, and sets a realistic desktop user agent since some ATS
    platforms rate-limit or block Playwright's default headless UA.

    Args:
        url: The job posting URL.
        headless: Run Chromium headless (set False to watch it load, e.g.
            for debugging a page that never reaches "networkidle").
        timeout_ms: Navigation timeout in milliseconds.
        max_attempts: Retry attempts on connection failure before giving up.

    Returns:
        (page_title, extracted_text) -- page_title can be used as a fallback
        for --title/--company if not passed explicitly.
    """
    import time
    from playwright.sync_api import sync_playwright

    real_ua = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=headless)
                context = browser.new_context(user_agent=real_ua)
                page = context.new_page()
                try:
                    page.goto(url, wait_until="networkidle", timeout=timeout_ms)
                except Exception:
                    # Some SPAs never go fully idle (polling, websockets, etc.) --
                    # fall back to a basic load + short settle wait.
                    page.goto(url, wait_until="load", timeout=timeout_ms)
                    page.wait_for_timeout(2000)

                title = page.title()
                text = page.evaluate("() => document.body.innerText")
                browser.close()

            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            return title, text

        except Exception as e:
            last_error = e
            if attempt < max_attempts:
                wait_s = 2 * attempt
                print(f"  Fetch attempt {attempt}/{max_attempts} failed ({type(e).__name__}). "
                      f"Retrying in {wait_s}s...")
                time.sleep(wait_s)

    raise RuntimeError(
        f"Failed to fetch {url} after {max_attempts} attempts. Last error: {last_error}\n"
        "This looks like a network-level failure (connection reset), not a rendering issue. "
        "Try: checking your internet/VPN/firewall, waiting a bit if the site may be rate-limiting, "
        "or re-running with --show-browser to see what happens."
    ) from last_error


def extract_json(raw: str) -> dict:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    if "```" in raw:
        for part in raw.split("```")[1::2]:
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            try:
                return json.loads(part)
            except json.JSONDecodeError:
                continue
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(raw[start:end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError("No valid JSON found in LLM response")


def _check_fabrication(bullet: str) -> list[str]:
    """Flag any bullet that introduces a watchlisted tool/language."""
    text = bullet.lower()
    return [w for w in FABRICATION_WATCHLIST if len(w) > 2 and w in text]


def _existing_bullets_under(lines: list[str], header_idx: int) -> list[str]:
    """Collect normalized text of every existing bullet under a header block,
    so new suggestions can be checked against them for near-duplicates."""
    existing: list[str] = []
    for j in range(header_idx + 1, len(lines)):
        stripped = lines[j].strip()
        if stripped.startswith("- ") or stripped.startswith("\u2022 "):
            existing.append(" ".join(stripped[2:].lower().split()))
            continue
        if existing and (stripped == "" or (stripped == stripped.upper() and len(stripped) > 3)):
            break
    return existing


def _is_near_duplicate(bullet: str, existing: list[str], threshold: float = 0.75) -> bool:
    normalized = " ".join(bullet.lower().split())
    return any(
        difflib.SequenceMatcher(None, normalized, prev).ratio() >= threshold
        for prev in existing
    )


def insert_bullets(resume_text: str, suggestions: list[dict]) -> tuple[str, list[dict], list[str]]:
    """Insert each suggested bullet right after the last existing bullet under
    its target_header block. Returns (updated_text, accepted, rejected_reasons).
    """
    lines = resume_text.split("\n")
    rejected: list[str] = []
    accepted: list[dict] = []

    # Group suggestions by exact header match, insert in reverse line order
    # so earlier insertions don't shift indices for later ones.
    insertions: list[tuple[int, str, dict]] = []  # (line_index_to_insert_after, bullet_line, suggestion)

    for s in suggestions:
        target = s.get("target_header", "").strip()
        bullet = sanitize_text(s.get("bullet", "").strip())

        if not target or not bullet:
            rejected.append(f"Skipped empty target/bullet: {s}")
            continue

        fab_hits = _check_fabrication(bullet)
        if fab_hits:
            rejected.append(f"Rejected (fabrication watchlist {fab_hits}): {bullet[:80]}")
            continue

        # Find the header line
        header_idx = None
        for i, line in enumerate(lines):
            if line.strip() == target:
                header_idx = i
                break
        if header_idx is None:
            rejected.append(f"Could not find target header '{target}' in resume -- skipped bullet: {bullet[:80]}")
            continue

        existing = _existing_bullets_under(lines, header_idx)
        if _is_near_duplicate(bullet, existing):
            rejected.append(f"Rejected (near-duplicate of an existing bullet under '{target}'): {bullet[:80]}")
            continue

        # Walk forward from header to find the last "- " bullet in this block
        # (stop at first blank line after we've seen at least one bullet, or
        # at the next ALL-CAPS section header / next entry header)
        last_bullet_idx = header_idx
        seen_bullet = False
        for j in range(header_idx + 1, len(lines)):
            stripped = lines[j].strip()
            if stripped.startswith("- ") or stripped.startswith("\u2022 "):
                last_bullet_idx = j
                seen_bullet = True
                continue
            if seen_bullet and (stripped == "" or (stripped == stripped.upper() and len(stripped) > 3)):
                break
            if not seen_bullet and stripped == "":
                # blank line before any bullet found -- entry has no bullets, insert right after header
                break

        insertions.append((last_bullet_idx, f"- {bullet}", s))
        accepted.append({"section": s.get("section", ""), "target_header": target, "bullet": bullet})

    # Apply insertions from bottom to top so indices stay valid
    for idx, bullet_line, _s in sorted(insertions, key=lambda x: -x[0]):
        lines.insert(idx + 1, bullet_line)

    return "\n".join(lines), accepted, rejected


def _slugify(text: str, max_len: int = 40) -> str:
    """Turn a company/title string into a filesystem-safe folder segment."""
    text = (text or "").strip()
    text = re.sub(r'[<>:"/\\|?*,.]', "", text)  # strip Windows-illegal + punctuation
    text = re.sub(r"\s+", "_", text)
    text = text.strip("_")
    if len(text) > max_len:
        truncated = text[:max_len]
        # prefer cutting at a word boundary if one exists reasonably close
        last_us = truncated.rfind("_")
        if last_us > max_len * 0.6:
            truncated = truncated[:last_us]
        text = truncated.strip("_")
    return text or "Unknown"


def _extract_job_id(url: str) -> str:
    """Pull a short, stable job identifier out of a posting URL.

    Tries common ATS URL shapes first (Ashby UUID, Greenhouse gh_jid=,
    trailing numeric ID). Falls back to a short hash of the URL so every
    job still gets a unique, stable folder even on an unrecognized format.
    """
    if not url:
        return "unknown"

    # Greenhouse: ?gh_jid=1234567
    m = re.search(r"gh_jid=(\d+)", url)
    if m:
        return m.group(1)

    # Ashby / generic UUID at the end of the path
    m = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", url, re.IGNORECASE)
    if m:
        return m.group(1)[:8]  # short form is enough to be unique per posting

    # Trailing numeric ID: .../jobs/8761940002
    m = re.search(r"/(\d{5,})(?:[/?#]|$)", url)
    if m:
        return m.group(1)

    # Fallback: short stable hash of the full URL
    import hashlib
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]


def _build_archive_dir(output_root: Path, company: str, title: str, job_id: str) -> Path:
    """Build (and create) the Date/Company/JobTitle_JobID/ folder for this run."""
    date_str = datetime.now().strftime("%Y-%m-%d")
    folder = output_root / date_str / _slugify(company) / f"{_slugify(title)}_{job_id}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _archive_resume(args, final_text: str, source_txt_path: Path) -> Path | None:
    """Save Resume_<FirstName>.txt/.pdf/.docx into a dated
    Date/Company/JobTitle_JobID/ folder for this specific application, in
    addition to whatever --out/--in-place already did to the live resume.

    Returns the path to the archived .txt file (its sibling .pdf, if
    --pdf was requested, is what apply_one.py's build_job() needs), or
    None if archiving was skipped (--no-archive).
    """
    if args.no_archive:
        return None

    try:
        profile = load_profile()
        full_name = profile.get("personal", {}).get("full_name", "Candidate")
        first_name = profile.get("personal", {}).get("preferred_name") or full_name.split()[0]
    except Exception:
        first_name = "Candidate"

    output_root = Path(args.output_root) if args.output_root else (Path.home() / ".applypilot" / "applications")
    job_id = _extract_job_id(args.url or "")
    folder = _build_archive_dir(output_root, args.company or "UnknownCompany", args.title or "UnknownRole", job_id)

    stem = f"Resume_{first_name}"
    txt_path = folder / f"{stem}.txt"
    txt_path.write_text(final_text, encoding="utf-8")

    if args.pdf:
        try:
            from applypilot.scoring.pdf import convert_to_pdf
            convert_to_pdf(txt_path, output_path=folder / f"{stem}.pdf")
        except Exception as e:
            print(f"Archive PDF generation failed: {e}")

    if args.docx:
        try:
            build_docx(txt_path, folder / f"{stem}.docx")
        except ImportError:
            print("Archive DOCX generation failed: python-docx not installed. Run: pip install python-docx")
        except Exception as e:
            print(f"Archive DOCX generation failed: {e}")

    print(f"Archived to: {folder}")
    return txt_path


def _write_log(args, run_meta: dict, added: list[dict], rejected: list[str], status: str) -> Path:
    """Write a JSON log of exactly what was added/rejected for this run."""
    log_entry = {**run_meta, "status": status, "added": added, "rejected": rejected}

    if args.log_path:
        log_path = Path(args.log_path)
    else:
        base = Path(args.out) if args.out else BASE_RESUME_PATH.with_name(BASE_RESUME_PATH.stem + "_augmented.txt")
        log_path = Path(base).with_name(Path(base).stem + "_LOG.json")

    # Append to a running log (list of entries) if it already exists, so
    # repeated runs against the same resume build a history instead of
    # clobbering each other.
    history = []
    if log_path.exists():
        try:
            history = json.loads(log_path.read_text(encoding="utf-8"))
            if not isinstance(history, list):
                history = [history]
        except (json.JSONDecodeError, ValueError):
            history = []
    history.append(log_entry)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return log_path


def _add_hyperlink(paragraph, url: str, text: str, font_size=None, color: str = "2C3E50", underline: bool = False):
    """Insert a real clickable hyperlink into a docx paragraph.

    python-docx has no built-in hyperlink support -- this is the standard
    OOXML-level workaround (add a relationship + raw <w:hyperlink> element).
    """
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    from docx.opc.constants import RELATIONSHIP_TYPE as RT

    part = paragraph.part
    r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)

    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")

    color_el = OxmlElement("w:color")
    color_el.set(qn("w:val"), color)
    rpr.append(color_el)

    u_el = OxmlElement("w:u")
    u_el.set(qn("w:val"), "single" if underline else "none")
    rpr.append(u_el)

    if font_size is not None:
        sz_el = OxmlElement("w:sz")
        sz_el.set(qn("w:val"), str(int(font_size.pt * 2)))  # half-points
        rpr.append(sz_el)

    run.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)
    return hyperlink


def _add_contact_part(paragraph, part: str, font_size) -> None:
    """Add one contact-line piece to a paragraph, as a real hyperlink for
    email/LinkedIn/GitHub, or plain text otherwise (mirrors pdf.py's
    _linkify_contact_part so PDF and DOCX contact lines match)."""
    lowered = part.lower()
    if "@" in part:
        _add_hyperlink(paragraph, f"mailto:{part}", part, font_size=font_size)
    elif "linkedin.com" in lowered:
        url = part if part.startswith("http") else f"https://{part.lstrip('/')}"
        _add_hyperlink(paragraph, url, part, font_size=font_size)
    elif "github.com" in lowered:
        url = part if part.startswith("http") else f"https://{part.lstrip('/')}"
        _add_hyperlink(paragraph, url, "GitHub", font_size=font_size)
    else:
        r = paragraph.add_run(part)
        r.font.size = font_size


def build_docx(text_path: Path, output_path: Path) -> Path:
    """Convert a text resume to a Word (.docx) document.

    Reuses applypilot.scoring.pdf's parse_resume/parse_skills/parse_entries
    so the DOCX and PDF outputs are structured identically -- one parser,
    two renderers.
    """
    from docx import Document
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    from applypilot.scoring.pdf import (
        parse_resume, parse_skills, parse_entries, parse_education,
        _split_entry_header,
    )

    text = text_path.read_text(encoding="utf-8")
    resume = parse_resume(text)
    sections = resume["sections"]

    def add_bottom_border(paragraph) -> None:
        """Add a single black rule under a paragraph -- the section-divider
        line under each heading, matching the target resume's style."""
        pPr = paragraph._p.get_or_add_pPr()
        pbdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "12")
        bottom.set(qn("w:space"), "1")
        bottom.set(qn("w:color"), "000000")
        pbdr.append(bottom)
        pPr.append(pbdr)

    doc = Document()
    for section in doc.sections:
        section.top_margin = Pt(25)
        section.bottom_margin = Pt(25)
        section.left_margin = Pt(36)
        section.right_margin = Pt(36)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10)

    # Header
    name_p = doc.add_paragraph()
    name_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = name_p.add_run(resume["name"])
    run.bold = True
    run.font.size = Pt(18)

    if resume["title"]:
        title_p = doc.add_paragraph()
        title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = title_p.add_run(resume["title"])
        r.font.size = Pt(10)

    if resume["location"]:
        loc_p = doc.add_paragraph()
        loc_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = loc_p.add_run(resume["location"])
        r.font.size = Pt(10)

    if resume["contact"]:
        contact_p = doc.add_paragraph()
        contact_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        parts = [p.strip() for p in resume["contact"].split("|")]
        for i, part in enumerate(parts):
            if i > 0:
                sep = contact_p.add_run("  |  ")
                sep.font.size = Pt(10)
            _add_contact_part(contact_p, part, font_size=Pt(10))
        add_bottom_border(contact_p)

    section = doc.sections[0]
    usable_width = section.page_width - section.left_margin - section.right_margin

    def add_two_row_header(primary: str, dates: str, secondary: str,
                           location: str) -> None:
        """Write the standard two-line entry header: bold primary text with
        right-tabbed dates, then secondary text with right-tabbed location."""
        p1 = doc.add_paragraph()
        p1.paragraph_format.space_after = Pt(0)
        p1.paragraph_format.tab_stops.add_tab_stop(usable_width, WD_TAB_ALIGNMENT.RIGHT)
        r1 = p1.add_run(primary)
        r1.bold = True
        r1.font.size = Pt(10)
        r1t = p1.add_run(f"\t{dates}")
        r1t.font.size = Pt(10)

        p2 = doc.add_paragraph()
        p2.paragraph_format.space_after = Pt(2)
        p2.paragraph_format.tab_stops.add_tab_stop(usable_width, WD_TAB_ALIGNMENT.RIGHT)
        r2 = p2.add_run(secondary)
        r2.font.size = Pt(10)
        r2t = p2.add_run(f"\t{location}")
        r2t.font.size = Pt(10)

    def add_entry_header(entry: dict) -> None:
        parsed = _split_entry_header(entry["title"])
        if parsed:
            job_title, company, location, dates = parsed
            add_two_row_header(job_title, dates, company, location)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(entry["title"])
            r.bold = True
            r.font.size = Pt(10)
            if entry["subtitle"]:
                sp = doc.add_paragraph()
                sp.paragraph_format.space_after = Pt(2)
                sr = sp.add_run(entry["subtitle"])
                sr.font.size = Pt(10)

    def add_section_title(label: str) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(label.upper())
        r.bold = True
        r.font.size = Pt(10)
        add_bottom_border(p)

    def add_bullets(bullets: list[str]) -> None:
        for b in bullets:
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(b)
            r.font.size = Pt(10)

    if "SUMMARY" in sections:
        add_section_title("Professional Summary")
        summary_lines = [
            line.strip().lstrip("-\u2022").strip()
            for line in sections["SUMMARY"].strip().split("\n")
            if line.strip()
        ]
        add_bullets(summary_lines)

    if "TECHNICAL SKILLS" in sections:
        add_section_title("Technical Skills")
        for cat, val in parse_skills(sections["TECHNICAL SKILLS"]):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(1)
            r1 = p.add_run(f"{cat}: ")
            r1.bold = True
            r1.font.size = Pt(10)
            r2 = p.add_run(val)
            r2.font.size = Pt(10)

    if "EXPERIENCE" in sections:
        add_section_title("Professional Experience")
        for entry in parse_entries(sections["EXPERIENCE"]):
            add_entry_header(entry)
            add_bullets(entry["bullets"])

    if "PROJECTS" in sections:
        add_section_title("Technical Projects")
        for entry in parse_entries(sections["PROJECTS"]):
            add_entry_header(entry)
            add_bullets(entry["bullets"])

    if "EDUCATION" in sections:
        add_section_title("Education")
        for e in parse_education(sections["EDUCATION"]):
            add_two_row_header(e["degree"], e["dates"], e["school"], e["location"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


def _maybe_export(args, txt_path: Path) -> None:
    """Generate PDF/DOCX from whatever resume text currently exists at
    txt_path, if --pdf/--docx were requested -- regardless of whether this
    run added any new bullets. Lets you re-render after a template fix
    (e.g. a pdf.py patch) without needing new content to trigger it."""
    if args.pdf:
        try:
            from applypilot.scoring.pdf import convert_to_pdf
            pdf_path = convert_to_pdf(txt_path)
            print(f"PDF generated: {pdf_path}")
        except Exception as e:
            print(f"PDF generation failed: {e}")

    if args.docx:
        try:
            docx_path = txt_path.with_suffix(".docx")
            build_docx(txt_path, docx_path)
            print(f"Word document generated: {docx_path}")
        except ImportError:
            print("DOCX generation failed: python-docx not installed. Run: pip install python-docx")
        except Exception as e:
            print(f"DOCX generation failed: {e}")


def run_tailor(args) -> Path:
    """Core tailoring pipeline, factored out of main() so other scripts
    (e.g. a combined tailor-then-apply command) can call it directly and
    get back the path to the resume that was actually produced.

    Returns the resume .txt path to use for applying:
      - the archived per-job Resume_<FirstName>.txt (with matching .pdf if
        --pdf was set), if archiving is enabled (the default)
      - otherwise, the --out/--in-place resume path that was written
    Raises SystemExit on unrecoverable errors, same as the old main() did.
    """
    sources = [args.url, args.jd_file, args.jd_text]
    if sum(1 for s in sources if s) != 1:
        sys.exit("Provide exactly one of --url, --jd-file, or --jd-text.")

    if args.url:
        print(f"Fetching job posting: {args.url}")
        try:
            page_title, jd_text = fetch_jd_from_url(args.url, headless=not args.show_browser)
        except RuntimeError as e:
            sys.exit(str(e))
        if not jd_text.strip():
            sys.exit("Fetched page but extracted no visible text -- the page may need manual "
                      "interaction (login wall, cookie banner) or use --show-browser to debug.")
        if not args.company:
            detected_company = _extract_company_from_url(args.url)
            if detected_company:
                args.company = detected_company
        if not args.title:
            args.title = _clean_page_title(page_title, args.company)
        print(f"Extracted {len(jd_text)} characters of page text.")
        if args.company or args.title:
            print(f"Detected: {args.title or '(untitled)'} @ {args.company or '(unknown company)'}")
    elif args.jd_file:
        jd_text = Path(args.jd_file).read_text(encoding="utf-8")
    else:
        jd_text = args.jd_text

    # Screen for postings that rule out the sponsorship this candidate needs,
    # BEFORE the truncation below -- sponsorship clauses usually sit near the
    # bottom of a posting, past the 4000-char cap. Doing it here also saves
    # the tailoring LLM call, the PDF render and the whole browser session.
    if not getattr(args, "ignore_sponsorship", False):
        sponsorship.screen(jd_text, load_profile())

    # Job description pages often include nav/footer/other-listings noise --
    # cap length so it doesn't drown the prompt. Kept tighter than a typical
    # cloud-LLM cap (was 8000) specifically because local inference (Ollama)
    # pays for every input token in prefill time -- the relevant skills/
    # requirements are almost always in the first portion of a posting.
    # Raise this back up if you notice the model missing JD details that
    # appear later in longer postings.
    jd_text = jd_text[:4000]
    # Make the fetched JD text available to callers that hold onto this
    # same args object (e.g. a combined tailor+apply pipeline) without
    # changing run_tailor()'s Path return contract.
    args.jd_text_fetched = jd_text

    resume_path = Path(args.resume_txt) if args.resume_txt else BASE_RESUME_PATH
    if not resume_path.exists():
        sys.exit(
            f"Resume not found at {resume_path}\n"
            f"This should be your fixed, canonical resume that every tailoring run "
            f"starts fresh from. Save it there once, and don't let tailoring output "
            f"overwrite it."
        )
    resume_text = resume_path.read_text(encoding="utf-8")

    profile = load_profile()
    load_env()  # populate os.environ from .env (GEMINI_API_KEY, LLM_MODEL, etc.)

    print(f"Analyzing JD ({args.title or 'untitled'} @ {args.company or 'unknown'})...")
    prompt = _build_prompt(profile, resume_text, jd_text, args.max_bullets)
    client = get_client()
    import time as _time
    _llm_start = _time.time()
    raw = client.chat(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": "Return the JSON:"},
        ],
        max_tokens=512,   # a handful of bullet strings in JSON rarely needs anywhere near 1024
        temperature=0.3,
    )
    print(f"  (LLM call took {_time.time() - _llm_start:.1f}s)")

    try:
        data = extract_json(raw)
    except ValueError as e:
        sys.exit(f"LLM did not return valid JSON: {e}\nRaw output:\n{raw}")

    suggestions = data.get("bullets", [])[: args.max_bullets]
    run_meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "job_title": args.title or None,
        "company": args.company or None,
        "source_url": args.url or None,
        "resume_source": str(resume_path),
        "max_bullets_requested": args.max_bullets,
    }

    if not suggestions:
        print("No grounded bullets suggested -- resume left unchanged.")
        if not args.no_log:
            _write_log(args, run_meta, added=[], rejected=[], status="no_suggestions")
        _maybe_export(args, resume_path)
        archived = _archive_resume(args, resume_text, resume_path)
        return archived or resume_path

    updated_text, added, rejected = insert_bullets(resume_text, suggestions)

    for r in rejected:
        print(f"  [skipped] {r}")

    if args.in_place:
        # Write to the LIVE resume (RESUME_PATH), never back to the
        # immutable base_resume.txt -- otherwise the next tailoring run
        # would read this job's bullets as if they were the starting
        # point, compounding across jobs.
        out_path = RESUME_PATH
    else:
        out_path = Path(args.out) if args.out else resume_path.with_name(resume_path.stem + "_augmented.txt")

    if not added:
        print("All suggested bullets were rejected -- resume left unchanged.")
        if not args.no_log:
            log_path = _write_log(args, run_meta, added=[], rejected=rejected, status="all_rejected")
            print(f"Log written to: {log_path}")
        # Nothing new was added, but still export whatever resume already
        # exists at out_path (or the source, if out_path was never written
        # before) -- e.g. to pick up a pdf.py fix without needing a bullet
        # change to trigger it.
        _maybe_export(args, out_path if out_path.exists() else resume_path)
        archived = _archive_resume(args, resume_text, resume_path)
        return archived or (out_path if out_path.exists() else resume_path)

    out_path.write_text(updated_text, encoding="utf-8")
    print(f"\nAdded {len(added)} bullet(s). Updated resume written to: {out_path}")
    for a in added:
        print(f"  + [{a['section']}] {a['target_header']}: {a['bullet']}")

    if not args.no_log:
        log_path = _write_log(args, run_meta, added=added, rejected=rejected, status="success")
        print(f"Log written to: {log_path}")

    _maybe_export(args, out_path)
    archived = _archive_resume(args, updated_text, resume_path)
    return archived or out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="Job posting URL -- fetches and extracts the JD automatically (headless Chromium).")
    ap.add_argument("--jd-file", help="Path to a text file with the job description (alternative to --url).")
    ap.add_argument("--jd-text", help="Job description text directly (alternative to --url/--jd-file).")
    ap.add_argument("--title", default="", help="Job title (for logging/context only; auto-filled from page title if using --url and not set).")
    ap.add_argument("--company", default="", help="Company name (for logging/context only).")
    ap.add_argument("--show-browser", action="store_true", help="With --url: run Chromium visibly instead of headless (useful if a page needs manual interaction, e.g. a cookie banner).")
    ap.add_argument("--resume-txt", default=None, help="Path to resume .txt. Defaults to ~/.applypilot/resume.txt.")
    ap.add_argument("--out", default=None, help="Output path. Defaults to <resume>_augmented.txt next to the source.")
    ap.add_argument("--in-place", action="store_true", help="Overwrite the source resume.txt directly instead of writing a new file.")
    ap.add_argument("--max-bullets", type=int, default=2, help="Max new bullets to add (default: 2).")
    ap.add_argument("--pdf", action="store_true", help="Also generate a PDF of the updated resume.")
    ap.add_argument("--docx", action="store_true", help="Also generate a Word (.docx) version of the updated resume.")
    ap.add_argument("--no-log", action="store_true", help="Skip writing the JSON log file (logging is on by default).")
    ap.add_argument("--log-path", default=None, help="Log file path. Defaults to <out>_LOG.json next to the updated resume.")
    ap.add_argument("--no-archive", action="store_true", help="Skip saving a dated Date/Company/JobTitle_JobID/ archive copy (archiving is on by default).")
    ap.add_argument("--output-root", default=None, help="Root folder for archived per-application resumes. Defaults to ~/.applypilot/applications.")
    args = ap.parse_args()

    run_tailor(args)


if __name__ == "__main__":
    main()