#!/usr/bin/env python3
"""
apply_one.py — give it ONE job link, it opens Chrome and fills the form.

This is ApplyPilot's real auto-apply stage (chrome.py + prompt.py +
launcher.run_job) reused directly, with the SQLite job-queue requirement
stripped out. `applypilot apply --url X` only works if X is already in
ApplyPilot's local DB with a tailored resume attached (i.e. it went
through discover -> enrich -> score -> tailor first). This script skips
all of that: you hand it a URL (+ optional title/company/JD text) and it
builds a fake job record on the fly, then runs the exact same
Chrome + LLM + Playwright-MCP flow ApplyPilot uses.

Requires (same as ApplyPilot itself):
  - `pip install applypilot` already done, profile set up via `applypilot init`
    (profile.json / resume.txt / resume.pdf under ~/.applypilot)
  - Node.js (npx) for the Playwright MCP server
  - Chrome/Chromium
  - Whichever LLM provider(s) you've configured in applypilot/llm.py
    (see LLM_PROVIDER_ORDER and each provider's *_API_KEY / *_MODEL env
    vars) -- there is no --model flag here anymore; provider/model
    selection is controlled entirely by that configuration, with
    automatic failover across whichever providers you've set up.

Usage:
    python apply_one.py "https://job-boards.greenhouse.io/acme/jobs/12345"

    python apply_one.py "https://jobs.ashbyhq.com/acme/xyz" \\
        --title "Senior Backend Engineer" \\
        --company "Acme Health" \\
        --location "Raleigh, NC" \\
        --jd-file jd.txt \\
        --dry-run

    # Use a specific already-tailored resume instead of your base resume
    python apply_one.py "<url>" --resume-txt path/to/tailored.txt

Result codes printed at the end match ApplyPilot's own vocabulary:
  applied | expired | captcha | login_issue | failed:<reason> | skipped
"""

import argparse
import sys
from pathlib import Path

# These are the real, unmodified project modules -- installed via
# `pip install applypilot`. We are not duplicating their logic, only
# skipping the DB-backed job queue in front of them.
from applypilot import config
from applypilot.apply import chrome
from applypilot.apply.launcher import BASE_CDP_PORT
from applypilot.ollama_browser_agent import run_job


def build_job(url: str, title: str, company: str, location: str,
              description: str, resume_txt: Path | None,
              cover_letter_path: str | None) -> dict:
    """Build a job dict shaped exactly like what ApplyPilot's own
    acquire_job() pulls from the DB -- this is the only contract
    run_job() and prompt.build_prompt() actually care about.
    """
    resume_path = resume_txt or config.RESUME_PATH  # ~/.applypilot/resume.txt
    resume_pdf = resume_path.with_suffix(".pdf")

    if not resume_path.exists() or not resume_pdf.exists():
        sys.exit(
            f"Resume not found at {resume_path} / {resume_pdf}\n"
            f"Run `applypilot init` first, or pass --resume-txt pointing "
            f"at a <name>.txt with a sibling <name>.pdf."
        )

    return {
        "url": url,
        "title": title or "Untitled role",
        "site": company or "unknown",
        "application_url": url,
        "fit_score": 10,
        "location": location or "",
        "full_description": description or "",
        # run_job / build_prompt derive both the .txt (for prompt text)
        # and .pdf (for upload) from this single path via .with_suffix()
        "tailored_resume_path": str(resume_path),
        "cover_letter_path": cover_letter_path,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", help="Job application URL to open and fill.")
    ap.add_argument("--title", default="", help="Job title (used in prompt/logs).")
    ap.add_argument("--company", default="", help="Company/site name.")
    ap.add_argument("--location", default="", help="Job location.")
    ap.add_argument("--jd-file", default=None,
                     help="Path to a text file with the job description (optional but helps the agent answer screening questions accurately).")
    ap.add_argument("--resume-txt", default=None,
                     help="Path to a resume .txt with a sibling .pdf of the same name. Defaults to your base ~/.applypilot/resume.txt.")
    ap.add_argument("--cover-letter", default=None, help="Path to a cover letter text file, if you have one.")
    ap.add_argument("--headless", action="store_true", help="Run Chrome headless (harder to debug CAPTCHAs).")
    ap.add_argument("--dry-run", action="store_true", help="Fill the form but stop before clicking Submit.")
    ap.add_argument("--worker-id", type=int, default=0, help="Worker slot (change if running >1 of these at once).")
    args = ap.parse_args()

    description = ""
    if args.jd_file:
        description = Path(args.jd_file).read_text(encoding="utf-8")

    resume_txt = Path(args.resume_txt) if args.resume_txt else None

    config.ensure_dirs()
    job = build_job(
        url=args.url,
        title=args.title,
        company=args.company,
        location=args.location,
        description=description,
        resume_txt=resume_txt,
        cover_letter_path=args.cover_letter,
    )

    port = BASE_CDP_PORT + args.worker_id
    print(f"Launching Chrome (worker {args.worker_id}, CDP port {port})...")
    chrome_proc = chrome.launch_chrome(args.worker_id, port=port, headless=args.headless)

    try:
        print(f"Opening agent on: {job['url']}")
        status, duration_ms = run_job(
            job,
            port=port,
            worker_id=args.worker_id,
            dry_run=args.dry_run,
        )
        print(f"\nResult: {status}  ({duration_ms/1000:.1f}s)")
        print(f"Full transcript: {config.LOG_DIR}")
    finally:
        chrome.cleanup_worker(args.worker_id, chrome_proc)


if __name__ == "__main__":
    main()
