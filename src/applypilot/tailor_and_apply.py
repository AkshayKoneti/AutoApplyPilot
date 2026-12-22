#!/usr/bin/env python3
"""
tailor_and_apply.py — ONE command: tailor the resume for a specific job,
then immediately apply to that job using the freshly tailored resume.

This combines augment_resume.py (JD-aware resume tailoring, with the
Date/Company/JobTitle_JobID/ archive) and apply_one.py (Chrome + Claude
Code auto-apply) into a single pipeline, structured as a JobApplicationPipeline
class. The resume used to apply is guaranteed to be the one tailored for
THIS specific job -- the archived Resume_<FirstName>.txt + matching .pdf
for this job's folder -- not whatever your global ~/.applypilot/resume.txt
happens to contain at the time.

Both original scripts still work standalone and are unaffected by this;
this just chains them together via augment_resume.run_tailor().

Requires the same environment as both underlying scripts:
  - profile.json / resume.txt / resume.pdf under ~/.applypilot (`applypilot init`)
  - Node.js (npx) for the Playwright MCP server
  - Claude Code CLI installed and authenticated (`claude` on PATH)
  - Chrome/Chromium
  - python-docx installed if you want the archived .docx too

Usage:
    python tailor_and_apply.py "<job URL>" --dry-run
    python tailor_and_apply.py "<job URL>" --max-bullets 5 --dry-run
    python tailor_and_apply.py "<job URL>" --company "Acme" --title "Senior Engineer" --dry-run
    python tailor_and_apply.py "<job URL>"                      # tailors + applies for real
    python tailor_and_apply.py "<job URL>" --skip-tailor         # apply only, using base resume.txt

Programmatic use (e.g. from another script or a batch runner):
    from tailor_and_apply import JobApplicationPipeline
    pipeline = JobApplicationPipeline(url="...", dry_run=True, max_bullets=5)
    result = pipeline.run()
    print(result.status, result.tailored_resume_path)
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import augment_resume
from applypilot import config
from applypilot import sponsorship
from applypilot.apply import chrome
from applypilot.apply.launcher import BASE_CDP_PORT
from applypilot.ollama_browser_agent import run_job


def _extract_bracketed_paragraphs(docx_path: Path) -> list[dict]:
    """Return {index, style, text} for every paragraph in a docx that
    contains a [bracketed] placeholder -- these are the only ones a
    template-fill pass is allowed to touch."""
    import docx
    doc = docx.Document(str(docx_path))
    out = []
    for i, p in enumerate(doc.paragraphs):
        if "[" in p.text and "]" in p.text:
            out.append({"index": i, "style": p.style.name if p.style else "Normal", "text": p.text})
    return out


def _sanitize_dashes(text: str) -> str:
    """Remove mid-sentence dash breaks from cover letter prose.

    Double hyphens and em/en dashes read as a formatting artifact in a cover
    letter (". . . by 40% -- relevant to Python"), so they are rewritten as
    ordinary punctuation. Hyphenated words ("large-scale") and negative or
    ranged numbers are untouched because only double hyphens and true dash
    characters are matched, and only when used as a separator.
    """
    if not text:
        return text
    # Dash used as a sentence break -> comma. Only double hyphens and true
    # dash characters match, so hyphenated words ("large-scale") and spaced
    # date ranges ("Feb 2022 - April 2026") are left alone.
    cleaned = re.sub(r"\s*(?:-{2,}|[\u2014\u2013])\s*", ", ", text)
    # Tidy punctuation the substitution may have doubled up.
    cleaned = re.sub(r",\s*,+", ",", cleaned)
    cleaned = re.sub(r",\s*([.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s+,", ",", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _fill_cover_letter_template(
    template_path: Path, job: dict, profile: dict, resume_text: str,
) -> dict[int, str]:
    """Ask the LLM to fill in ONLY the [bracketed] placeholders in a base
    cover letter template, using the job description and resume/profile
    as grounding. Everything outside brackets must come back unchanged --
    this fills a template, it does not rewrite the letter.

    [Date] is handled directly in code (today's real date), never sent to
    the LLM -- LLMs are unreliable at "what is today's date" and will
    happily hallucinate a wrong or stale one.

    Returns {paragraph_index: final_text} for every bracketed paragraph.
    """
    from datetime import datetime
    from applypilot.llm import get_client

    bracketed = _extract_bracketed_paragraphs(template_path)
    if not bracketed:
        return {}

    result: dict[int, str] = {}

    # [Date] -- filled deterministically, excluded from the LLM prompt entirely.
    llm_bracketed = []
    for b in bracketed:
        if b["text"].strip() == "[Date]":
            result[b["index"]] = datetime.now().strftime("%B %d, %Y")
        else:
            llm_bracketed.append(b)

    if not llm_bracketed:
        return result

    numbered = "\n".join(f"[{b['index']}] {b['text']}" for b in llm_bracketed)

    prompt = f"""You are filling in the blanks in an EXISTING cover letter template. You are NOT
writing a new letter -- every word outside [brackets] must be returned EXACTLY as given.

## RULES:
1. Replace each [bracketed placeholder] with the correct real value.
2. Do not change, rephrase, or add to any text outside the brackets.
3. For [Hiring Manager Name] / [Hiring Manager Title] / [Company Address] / [City, State ZIP] --
   if the job posting doesn't state these, leave that exact bracket text unchanged (do not guess).
4. For [Company Name] -- use the real company name from the job info below.
5. For [Job Title] -- use the real job title from the job info below.
6. For [requirement from the job description] (appears after each achievement bullet) --
   replace with a short phrase (3-8 words) naming the specific requirement from THIS job
   posting that the achievement speaks to. Do not invent a requirement that isn't in the JD.
7. For [specific product, mission, or technical challenge from the job posting or their
   engineering blog] -- replace with ONE concrete, specific detail actually present in the
   job description below (a product name, a stated technical challenge, a team/mission line).
   If nothing specific is stated in the JD, write a brief, genuine-sounding but generic
   interest line instead of leaving a bracket -- never leave this one unfilled.
8. For [team/product] -- similar to above, a short 2-4 word reference to something concrete
   from the JD if available.
9. Never use a dash (--, em dash, or en dash) inside any replacement text. Use ordinary
   commas and full sentences so the letter reads naturally.

## CANDIDATE RESUME (for context only, do not copy from this):
{resume_text[:3000]}

## JOB INFO:
Title: {job.get('title', 'N/A')}
Company: {job.get('site', 'N/A')}
Location: {job.get('location', 'N/A')}
Description: {(job.get('full_description') or '')[:5000]}

## TEMPLATE PARAGRAPHS TO FILL (numbered by paragraph index):
{numbered}

## OUTPUT FORMAT:
Return ONLY valid JSON, no markdown fences, no commentary:
{{"filled": {{"<index>": "<final paragraph text with brackets replaced>", ...}}}}
Include an entry for every paragraph index shown above, even ones needing minimal changes."""

    client = get_client()
    raw = client.chat(
        [{"role": "system", "content": prompt}, {"role": "user", "content": "Return the JSON:"}],
        max_tokens=1500, temperature=0.4,
    )

    raw = raw.strip()
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    start, end = raw.find("{"), raw.rfind("}")
    data = json.loads(raw[start:end + 1])
    for k, v in data.get("filled", {}).items():
        result[int(k)] = _sanitize_dashes(v)
    return result


def _apply_filled_template(template_path: Path, filled: dict[int, str], output_path: Path) -> Path:
    """Write the filled text back into a fresh copy of the template docx,
    touching ONLY the paragraphs that were identified as bracketed --
    everything else (including the hyperlinked contact line) is left
    completely untouched, byte-for-byte."""
    import docx
    doc = docx.Document(str(template_path))
    paras = doc.paragraphs
    for idx, text in filled.items():
        if idx >= len(paras):
            continue
        p = paras[idx]
        for r in list(p.runs):
            r._element.getparent().remove(r._element)
        p.add_run(text)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


def _render_cover_letter_pdf(docx_path: Path, output_pdf_path: Path) -> Path:
    """Render a cover letter docx to PDF. Cover letters are freeform
    paragraphs/bullets, not resume sections, so this does NOT reuse
    pdf.py's parse_resume()-based pipeline (which expects SUMMARY/
    EXPERIENCE/etc. section headers) -- it builds simple HTML from the
    docx's own paragraphs/styles and reuses pdf.py's generic render_pdf()
    HTML-to-PDF renderer."""
    import docx
    from applypilot.scoring.pdf import render_pdf

    doc = docx.Document(str(docx_path))
    body_parts = []
    for p in doc.paragraphs:
        text = p.text.strip()
        if not text:
            body_parts.append("<div style='height:8px'></div>")
            continue
        style = p.style.name if p.style else "Normal"
        if style == "Heading 1":
            lines = text.split("\n")
            name_line = lines[0]
            contact_line = lines[1] if len(lines) > 1 else ""
            body_parts.append(
                f"<div style='text-align:center;font-size:16pt;font-weight:700'>{name_line}</div>"
                f"<div style='text-align:center;font-size:9.5pt;margin-bottom:10px'>{contact_line}</div>"
            )
        elif style == "List Bullet":
            body_parts.append(f"<li style='margin-bottom:6px'>{text}</li>")
        else:
            body_parts.append(f"<p style='margin:0 0 8px 0'>{text}</p>")

    # Wrap consecutive bullets in a single <ul>
    html_parts, in_list = [], False
    for part in body_parts:
        is_li = part.strip().startswith("<li")
        if is_li and not in_list:
            html_parts.append("<ul style='margin:0 0 8px 18px;padding:0'>")
            in_list = True
        elif not is_li and in_list:
            html_parts.append("</ul>")
            in_list = False
        html_parts.append(part)
    if in_list:
        html_parts.append("</ul>")

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: letter; margin: 0.75in 0.75in; }}
body {{ font-family: 'Calibri','Segoe UI',Arial,sans-serif; font-size: 10.5pt; line-height: 1.4; color: #000; }}
</style></head><body>{''.join(html_parts)}</body></html>"""

    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    render_pdf(html, str(output_pdf_path))
    return output_pdf_path


# Guards the review prompt. Review is meant to run sequentially (batch_apply
# forces --workers 1 for it), but this module is also importable as a library,
# so the lock keeps two pipelines in the same process from interleaving their
# prompts and racing for the same keystroke if someone does run them in
# parallel threads.
_REVIEW_LOCK = threading.Lock()


def _open_for_editing(path: Path) -> bool:
    """Open a file in whatever the OS considers its default editor."""
    try:
        if os.name == "nt":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=True)
        else:
            subprocess.run(["xdg-open", str(path)], check=True)
        return True
    except Exception as e:
        print(f"  Could not open {path.name} automatically ({e}) -- open it manually.")
        return False


@dataclass
class PipelineResult:
    """Outcome of a JobApplicationPipeline run."""
    status: str
    duration_seconds: float
    tailored_resume_path: Path | None
    job: dict = field(default_factory=dict)


class JobApplicationPipeline:
    """Tailors a resume for one job posting, then applies using it.

    Each instance handles exactly one job URL end to end: fetch the JD,
    add grounded bullets, archive the result, launch Chrome, and run the
    apply agent -- reusing augment_resume.py and apply_one.py's existing,
    unmodified machinery rather than duplicating any of their logic.
    """

    def __init__(
        self,
        url: str,
        *,
        max_bullets: int = 5,
        company: str = "",
        title: str = "",
        show_browser: bool = False,
        skip_tailor: bool = False,
        no_archive: bool = False,
        output_root: str | None = None,
        also_update_base: bool = False,
        jd_file: str | None = None,
        location: str = "",
        cover_letter: str | None = None,
        cover_letter_template: str | None = None,
        no_cover_letter: bool = False,
        cover_letter_validation: str = "normal",
        resume_format: str | None = None,
        headless: bool = False,
        dry_run: bool = False,
        worker_id: int = 0,
        ignore_sponsorship: bool = False,
        review: bool = False,
    ) -> None:
        self.url = url
        self.max_bullets = max_bullets
        self.company = company
        self.title = title
        self.show_browser = show_browser
        self.skip_tailor = skip_tailor
        self.no_archive = no_archive
        self.output_root = output_root
        self.also_update_base = also_update_base
        self.jd_file = jd_file
        self.location = location
        self.cover_letter = cover_letter
        self.cover_letter_template = cover_letter_template
        self.no_cover_letter = no_cover_letter
        self.cover_letter_validation = cover_letter_validation
        # Upload the .docx by default: ATS resume parsers extract text from it
        # far more reliably than from a rendered PDF. --resume-format pdf
        # overrides this.
        self.resume_format = resume_format or "docx"
        self.headless = headless
        self.dry_run = dry_run
        self.worker_id = worker_id
        self.ignore_sponsorship = ignore_sponsorship
        self.review = review

        # Populated as the pipeline runs
        self.tailored_resume_path: Path | None = None
        self.jd_text_for_apply: str = ""
        self.job: dict = {}

    def _resolve_cover_letter_template(self) -> Path | None:
        """Explicit --cover-letter-template wins. Otherwise, fall back to
        ~/.applypilot/base_cover_letter.docx if it exists."""
        if self.cover_letter_template:
            p = Path(self.cover_letter_template)
            return p if p.exists() else None
        default = Path.home() / ".applypilot" / "base_cover_letter.docx"
        return default if default.exists() else None

    def _generate_cover_letter(self, resume_text: str, folder: Path, jd_text: str) -> Path | None:
        """Produce a cover letter for this job. If a base template exists
        (~/.applypilot/base_cover_letter.docx, or --cover-letter-template),
        fills in ONLY its [bracketed] placeholders using the JD -- your
        real wording and achievements are reused verbatim, never rewritten.
        Otherwise falls back to fully free generation via the real
        applypilot.scoring.cover_letter.generate_cover_letter() (same
        function the DB-batch run_cover_letters() uses, called for one job
        instead of pulling from the SQLite queue).

        Saves CoverLetter_<FirstName>.docx/.txt/.pdf into the SAME per-job
        archive folder as the tailored resume. Returns the .txt path (its
        sibling .pdf is what the apply agent uploads), or None if skipped
        or generation failed.
        """
        if self.no_cover_letter:
            return None
        if self.cover_letter:
            # An explicit pre-written file was provided -- use it as-is.
            return Path(self.cover_letter)

        try:
            from applypilot.config import load_profile
        except ImportError as e:
            print(f"Cover letter generation unavailable (import failed): {e}")
            return None

        profile = load_profile()
        try:
            full_name = profile.get("personal", {}).get("full_name", "Candidate")
            first_name = profile.get("personal", {}).get("preferred_name") or full_name.split()[0]
        except Exception:
            first_name = "Candidate"

        job_dict = {
            "title": self.title or "the role",
            "site": self.company or "the company",
            "location": self.location,
            "full_description": jd_text,
        }

        template_path = self._resolve_cover_letter_template()

        if template_path:
            print(f"Filling cover letter template: {template_path}")
            try:
                filled = _fill_cover_letter_template(template_path, job_dict, profile, resume_text)
                if not filled:
                    print("Template had no [bracketed] placeholders to fill -- using it as-is.")
                cl_docx_path = folder / f"CoverLetter_{first_name}.docx"
                _apply_filled_template(template_path, filled, cl_docx_path)

                import docx
                cl_text = "\n\n".join(p.text for p in docx.Document(str(cl_docx_path)).paragraphs if p.text.strip())
                cl_txt_path = folder / f"CoverLetter_{first_name}.txt"
                cl_txt_path.write_text(cl_text, encoding="utf-8")

                try:
                    _render_cover_letter_pdf(cl_docx_path, folder / f"CoverLetter_{first_name}.pdf")
                except Exception as e:
                    print(f"Cover letter PDF render failed (text/docx still saved): {e}")

                print(f"Cover letter ready: {cl_txt_path}")
                return cl_txt_path
            except Exception as e:
                print(f"Template fill failed ({e}) -- falling back to free generation.")

        # No template, or template fill failed -- free-generate from scratch.
        try:
            from applypilot.scoring.cover_letter import generate_cover_letter as gen_cl
            from applypilot.scoring.pdf import convert_to_pdf
        except ImportError as e:
            print(f"Cover letter generation unavailable (import failed): {e}")
            return None

        print("Generating cover letter...")
        try:
            letter_text = gen_cl(resume_text, job_dict, profile, validation_mode=self.cover_letter_validation)
        except Exception as e:
            print(f"Cover letter generation failed (continuing without one): {e}")
            return None

        cl_txt_path = folder / f"CoverLetter_{first_name}.txt"
        cl_txt_path.write_text(letter_text, encoding="utf-8")
        try:
            convert_to_pdf(cl_txt_path)
        except Exception as e:
            print(f"Cover letter PDF generation failed (text still saved): {e}")

        print(f"Cover letter ready: {cl_txt_path}")
        return cl_txt_path

    # ------------------------------------------------------------------
    # Stage 1: tailoring
    # ------------------------------------------------------------------
    def tailor(self) -> Path | None:
        """Run the resume-tailoring stage. Updates self.company/self.title
        from URL auto-detection if they weren't already set, and returns
        the path to the resume that should be used for applying (the
        archived per-job copy, unless --no-archive was set)."""
        if self.skip_tailor:
            print("Skipping tailoring step (skip_tailor) -- using base resume.txt as-is.")
            return None

        print("=" * 60)
        print("STEP 1/2: Tailoring resume for this job")
        print("=" * 60)

        tailor_args = SimpleNamespace(
            url=self.url,
            jd_file=self.jd_file,
            jd_text=None,
            title=self.title,
            company=self.company,
            show_browser=self.show_browser,
            resume_txt=None,
            out=None,
            # Only touch the global base resume.txt if explicitly asked --
            # by default this only produces the per-job archive copy, so
            # tailoring for one job never silently changes what another
            # in-flight application would use.
            in_place=self.also_update_base,
            max_bullets=self.max_bullets,
            pdf=True,   # apply stage requires a sibling .pdf -- always generate one
            docx=True,
            no_log=False,
            log_path=None,
            no_archive=self.no_archive,
            output_root=self.output_root,
            ignore_sponsorship=self.ignore_sponsorship,
        )

        resume_path = augment_resume.run_tailor(tailor_args)

        # run_tailor() may have auto-detected company/title from the URL --
        # carry those back onto self so the apply stage's job dict matches.
        self.company = tailor_args.company or self.company
        self.title = tailor_args.title or self.title
        self.tailored_resume_path = resume_path

        # Reuse the JD text that was already fetched during tailoring --
        # for the cover letter prompt, and also as richer screening
        # context for the apply agent (previously only available via a
        # manually-supplied --jd-file).
        fetched_jd = getattr(tailor_args, "jd_text_fetched", "")
        if fetched_jd and not self.jd_text_for_apply:
            self.jd_text_for_apply = fetched_jd

        print(f"\nTailored resume ready: {resume_path}")

        cl_path = self._generate_cover_letter(
            resume_text=Path(resume_path).read_text(encoding="utf-8"),
            folder=Path(resume_path).parent,
            jd_text=fetched_jd,
        )
        if cl_path and not self.cover_letter:
            self.cover_letter = str(cl_path)

        return resume_path

    # ------------------------------------------------------------------
    # Stage 1.5: optional human review
    # ------------------------------------------------------------------
    def _rerender_resume(self, txt_path: Path) -> None:
        """Rebuild the .docx and .pdf from the (possibly edited) .txt.

        The .txt is the resume's source of truth -- augment_resume derives
        both other formats from it -- so re-deriving here is what makes a
        hand edit actually reach the upload.
        """
        try:
            augment_resume.build_docx(txt_path, txt_path.with_suffix(".docx"))
        except Exception as e:
            print(f"  DOCX re-render failed: {e}")
        try:
            from applypilot.scoring.pdf import convert_to_pdf
            convert_to_pdf(txt_path, output_path=txt_path.with_suffix(".pdf"))
        except Exception as e:
            print(f"  PDF re-render failed: {e}")

    def _rerender_cover_letter(self, cl_txt_path: Path) -> None:
        """Resync the cover letter's formats after an edit.

        Unlike the resume, a templated cover letter's .docx is the source
        (it carries the original formatting), so when one exists the .txt
        is regenerated FROM it. Free-generated letters have only a .txt,
        which drives the .pdf directly.
        """
        docx_path = cl_txt_path.with_suffix(".docx")
        if docx_path.exists():
            try:
                import docx
                text = "\n\n".join(
                    p.text for p in docx.Document(str(docx_path)).paragraphs if p.text.strip()
                )
                cl_txt_path.write_text(text, encoding="utf-8")
                _render_cover_letter_pdf(docx_path, cl_txt_path.with_suffix(".pdf"))
            except Exception as e:
                print(f"  Cover letter re-render failed: {e}")
            return
        try:
            from applypilot.scoring.pdf import convert_to_pdf
            convert_to_pdf(cl_txt_path)
        except Exception as e:
            print(f"  Cover letter PDF re-render failed: {e}")

    def _review_files(self) -> list[Path]:
        """The files a human should edit: the resume .txt, and the cover
        letter in whichever format is authoritative for it."""
        files: list[Path] = []
        if self.tailored_resume_path:
            files.append(Path(self.tailored_resume_path))
        if self.cover_letter:
            cl = Path(self.cover_letter)
            cl_docx = cl.with_suffix(".docx")
            files.append(cl_docx if cl_docx.exists() else cl)
        return [f for f in files if f.exists()]

    def _review_pause(self) -> bool:
        """Pause before applying so the generated documents can be edited.

        Returns True to continue to the apply stage, False to skip this job.
        Whatever is on disk when you continue is re-rendered into the
        upload formats, so edits are never silently dropped.
        """
        files = self._review_files()
        if not files:
            return True

        with _REVIEW_LOCK:
            print()
            print("=" * 60)
            print("REVIEW -- edit these before applying")
            print("=" * 60)
            print(f"Job: {self.title or 'Untitled role'} @ {self.company or 'unknown'}")
            for f in files:
                print(f"  {f}")
            print()
            print("  [Enter] save your edits, then continue and apply")
            print("  o       open the files in your editor")
            print("  s       skip this job (do not apply)")
            sys.stdout.flush()

            while True:
                try:
                    choice = input("> ").strip().lower()
                except EOFError:
                    # Non-interactive stdin (piped input, nohup, or another
                    # thread having already consumed it). Continuing would
                    # silently apply un-reviewed documents, which is the
                    # opposite of what --review was asked for -- but silently
                    # dropping the job is also wrong, so say so loudly.
                    print("  !! stdin closed -- cannot show the review prompt, so this job was NOT applied to.")
                    print("     Run --review from an interactive terminal (it also needs --workers 1).")
                    return False

                if choice in ("", "y", "yes", "c", "continue"):
                    break
                if choice in ("o", "open", "e", "edit"):
                    for f in files:
                        _open_for_editing(f)
                    print("  Edit and SAVE the files, then press Enter to apply (or s to skip).")
                    continue
                if choice in ("s", "skip", "n", "no"):
                    return False
                print("  Press Enter to apply, 'o' to open the files, or 's' to skip.")

        if self.tailored_resume_path:
            print("Re-rendering edited documents...")
            self._rerender_resume(Path(self.tailored_resume_path))
        if self.cover_letter:
            self._rerender_cover_letter(Path(self.cover_letter))
        return True

    # ------------------------------------------------------------------
    # Stage 2: applying
    # ------------------------------------------------------------------
    def _resolve_resume_path(self) -> Path:
        resume_path = self.tailored_resume_path or config.RESUME_PATH
        resume_pdf = Path(resume_path).with_suffix(".pdf")
        if not Path(resume_path).exists() or not resume_pdf.exists():
            sys.exit(
                f"Resume not found at {resume_path} / {resume_pdf}\n"
                f"If tailoring was skipped or no_archive was set, make sure "
                f"~/.applypilot/resume.txt and its .pdf exist, or drop --no-archive."
            )
        return Path(resume_path)

    def _build_job_dict(self, resume_path: Path) -> dict:
        if self.jd_file:
            self.jd_text_for_apply = Path(self.jd_file).read_text(encoding="utf-8")

        return {
            "url": self.url,
            "title": self.title or "Untitled role",
            "site": self.company or "unknown",
            "application_url": self.url,
            "fit_score": 10,
            "location": self.location or "",
            "full_description": self.jd_text_for_apply,
            "tailored_resume_path": str(resume_path),
            "cover_letter_path": self.cover_letter,
            "resume_upload_format": self.resume_format,
        }

    def apply(self) -> PipelineResult:
        """Run the apply stage using self.tailored_resume_path (or the base
        resume if tailoring was skipped). Launches and cleans up its own
        Chrome worker."""
        print()
        print("=" * 60)
        print("STEP 2/2: Applying to the job")
        print("=" * 60)

        resume_path = self._resolve_resume_path()
        self.job = self._build_job_dict(resume_path)

        config.ensure_dirs()
        port = BASE_CDP_PORT + self.worker_id
        print(f"Launching Chrome (worker {self.worker_id}, CDP port {port})...")
        chrome_proc = chrome.launch_chrome(self.worker_id, port=port, headless=self.headless)

        try:
            print(f"Opening agent on: {self.job['url']}")
            status, duration_ms = run_job(
                self.job,
                port=port,
                worker_id=self.worker_id,
                dry_run=self.dry_run,
            )
            duration_s = duration_ms / 1000
            print(f"\nResult: {status}  ({duration_s:.1f}s)")
            print(f"Full transcript: {config.LOG_DIR}")
            if self.tailored_resume_path:
                print(f"Resume used: {resume_path}")
            return PipelineResult(
                status=status,
                duration_seconds=duration_s,
                tailored_resume_path=self.tailored_resume_path,
                job=self.job,
            )
        finally:
            chrome.cleanup_worker(self.worker_id, chrome_proc)

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------
    def run(self) -> PipelineResult:
        """Run both stages in order: tailor(), then apply().

        A posting that rules out the sponsorship this candidate requires is
        reported as a skip rather than an error -- nothing went wrong, the
        job is simply not applicable, and the apply stage is never started.
        """
        started = time.perf_counter()
        try:
            self.tailor()
        except sponsorship.SponsorshipMismatchError as exc:
            print(f"\nSkipping this job -- {exc}")
            print("Re-run with --ignore-sponsorship to apply anyway.")
            return PipelineResult(
                status=f"skipped_{exc.reason}",
                duration_seconds=time.perf_counter() - started,
                tailored_resume_path=None,
                job={"url": self.url, "title": self.title or "", "site": self.company or ""},
            )

        if self.review:
            if not self._review_pause():
                print("\nSkipping this job at your request (review).")
                return PipelineResult(
                    status="skipped_user_review",
                    duration_seconds=time.perf_counter() - started,
                    tailored_resume_path=self.tailored_resume_path,
                    job={"url": self.url, "title": self.title or "", "site": self.company or ""},
                )

        return self.apply()


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", help="Job posting URL -- used for BOTH tailoring the resume and applying.")

    tailor_group = ap.add_argument_group("tailoring")
    tailor_group.add_argument("--max-bullets", type=int, default=5, help="Max new bullets to add during tailoring (default: 5).")
    tailor_group.add_argument("--company", default="", help="Company name (auto-detected from the URL if not given).")
    tailor_group.add_argument("--title", default="", help="Job title (auto-detected from the page if not given).")
    tailor_group.add_argument("--show-browser", action="store_true", help="Show the JD-fetch browser (tailoring stage) instead of headless.")
    tailor_group.add_argument("--skip-tailor", action="store_true", help="Skip tailoring entirely; apply with the existing base ~/.applypilot/resume.txt as-is.")
    tailor_group.add_argument("--no-archive", action="store_true", help="Skip the dated Date/Company/JobTitle_JobID/ archive copy (archiving is on by default).")
    tailor_group.add_argument("--output-root", default=None, help="Root folder for archived per-application resumes. Defaults to ~/.applypilot/applications.")
    tailor_group.add_argument("--also-update-base", action="store_true", help="ALSO overwrite the global ~/.applypilot/resume.txt in-place (off by default).")
    tailor_group.add_argument("--ignore-sponsorship", action="store_true", help="Apply even if the posting says visa sponsorship is unavailable. By default such jobs are skipped before tailoring when your profile sets work_authorization.require_sponsorship.")

    apply_group = ap.add_argument_group("applying")
    apply_group.add_argument("--jd-file", default=None, help="Optional local JD text file, used for the apply agent's screening context.")
    apply_group.add_argument("--location", default="", help="Job location (passed to the apply agent for screening context).")
    apply_group.add_argument("--cover-letter", default=None, help="Path to a specific cover letter text file -- skips auto-generation and uses this instead.")
    apply_group.add_argument("--cover-letter-template", default=None, help="Path to a base cover letter .docx with [bracketed] placeholders -- fills in only the brackets per job. Defaults to ~/.applypilot/base_cover_letter.docx if it exists.")
    apply_group.add_argument("--no-cover-letter", action="store_true", help="Skip cover letter entirely (auto-generation is ON by default).")
    apply_group.add_argument("--cover-letter-validation", choices=["strict", "normal", "lenient"], default="normal", help="Validation strictness for the auto-generated cover letter (default: normal).")
    apply_group.add_argument("--resume-format", choices=["pdf", "docx"], default=None, help="Which file format to upload for the resume/cover letter (default: docx -- ATS parsers read it more reliably). Both are generated during tailoring either way; this only controls which one gets uploaded.")
    apply_group.add_argument("--headless", action="store_true", help="Run the APPLY-stage Chrome headless (harder to debug CAPTCHAs).")
    apply_group.add_argument("--dry-run", action="store_true", help="Fill the form but stop before clicking Submit.")
    apply_group.add_argument("--review", action="store_true", help="Pause after tailoring so you can edit the resume and cover letter, then continue (or skip the job). Your saved edits are re-rendered into the uploaded .docx/.pdf before applying.")
    apply_group.add_argument("--worker-id", type=int, default=0, help="Worker slot (change if running more than one of these at once).")

    return ap


def main() -> None:
    args = _build_arg_parser().parse_args()

    pipeline = JobApplicationPipeline(
        url=args.url,
        max_bullets=args.max_bullets,
        company=args.company,
        title=args.title,
        show_browser=args.show_browser,
        skip_tailor=args.skip_tailor,
        no_archive=args.no_archive,
        output_root=args.output_root,
        also_update_base=args.also_update_base,
        jd_file=args.jd_file,
        location=args.location,
        cover_letter=args.cover_letter,
        cover_letter_template=args.cover_letter_template,
        no_cover_letter=args.no_cover_letter,
        cover_letter_validation=args.cover_letter_validation,
        resume_format=args.resume_format,
        headless=args.headless,
        dry_run=args.dry_run,
        worker_id=args.worker_id,
        ignore_sponsorship=args.ignore_sponsorship,
        review=args.review,
    )
    pipeline.run()


if __name__ == "__main__":
    main()
