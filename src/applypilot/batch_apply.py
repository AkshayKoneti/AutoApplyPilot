#!/usr/bin/env python3
"""
batch_apply.py — run tailor_and_apply.py's JobApplicationPipeline across a
LIST of job URLs, one after another (default) or with a small amount of
controlled parallelism (--workers N).

Sequential is the recommended default for this pipeline: CAPTCHAs and login
walls need a human to look at them, LLM calls can hit rate limits under
concurrent load, and one-job-at-a-time is far easier to debug when
something goes wrong. --workers > 1 is there if you want to trade some of
that reliability for speed once you trust the pipeline for a given batch
of jobs -- each worker gets its own Chrome profile and CDP port (same
mechanism apply_one.py's --worker-id already provides), so parallelism
itself is safe; it's rate limits and attention-splitting that make series
the safer default.

Usage:
    # One URL per line in a text file (blank lines and #comments ignored)
    python batch_apply.py --urls-file jobs.txt --dry-run

    # Or pass URLs directly
    python batch_apply.py "<url1>" "<url2>" "<url3>" --dry-run

    # Controlled parallelism (use sparingly -- see caveats above)
    python batch_apply.py --urls-file jobs.txt --workers 2 --dry-run

Any flag accepted by tailor_and_apply.py (--max-bullets, --headless,
--cover-letter-template, --no-archive, etc.) is passed through unchanged
and applied identically to every job in the batch.
"""

import argparse
import queue
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tailor_and_apply import JobApplicationPipeline, PipelineResult

MAX_SANE_WORKERS = 3  # soft ceiling -- see module docstring for why


def _load_urls(args) -> list[str]:
    urls: list[str] = []
    if args.urls_file:
        for line in Path(args.urls_file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)
    urls.extend(args.urls)
    # de-dupe while preserving order
    seen = set()
    deduped = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            deduped.append(u)
    return deduped


def _run_one(url: str, worker_id: int, args) -> tuple[str, PipelineResult | None, str | None]:
    """Run a single job through the pipeline. Returns (url, result, error)."""
    try:
        pipeline = JobApplicationPipeline(
            url=url,
            max_bullets=args.max_bullets,
            show_browser=args.show_browser,
            skip_tailor=args.skip_tailor,
            no_archive=args.no_archive,
            output_root=args.output_root,
            also_update_base=args.also_update_base,
            cover_letter=args.cover_letter,
            cover_letter_template=args.cover_letter_template,
            no_cover_letter=args.no_cover_letter,
            cover_letter_validation=args.cover_letter_validation,
            resume_format=args.resume_format,
            headless=args.headless,
            dry_run=args.dry_run,
            worker_id=worker_id,
            ignore_sponsorship=args.ignore_sponsorship,
            review=args.review,
        )
        result = pipeline.run()
        return url, result, None
    except SystemExit as e:
        return url, None, str(e)
    except Exception as e:
        return url, None, f"{type(e).__name__}: {e}"


def _run_with_leased_worker(url: str, pool: "queue.Queue[int]", args) -> tuple[str, PipelineResult | None, str | None]:
    """Run one job on a worker id leased from the pool.

    Worker ids must be unique among *concurrently running* jobs -- each one
    owns a CDP port and a Chrome profile directory, so two live jobs sharing
    an id kill each other's browser (TargetClosedError). Assigning ids
    statically by list index breaks as soon as job durations differ: a job
    that finishes early frees its executor slot, letting the next job start
    while an earlier job with the same `index % workers` is still running.
    Leasing from a pool sized to the worker count makes collisions
    impossible regardless of how long any individual job takes.
    """
    worker_id = pool.get()
    try:
        return _run_one(url, worker_id, args)
    finally:
        pool.put(worker_id)


def _print_summary(results: list[tuple[str, PipelineResult | None, str | None]], elapsed: float) -> None:
    print()
    print("=" * 70)
    print(f"BATCH SUMMARY -- {len(results)} job(s), {elapsed:.1f}s total")
    print("=" * 70)
    ok, failed, skipped = 0, 0, 0
    for url, result, error in results:
        if result and result.status.startswith("skipped_"):
            skipped += 1
            print(f"  [SKIP]   {result.status:<20} {url}")
        elif result and result.status == "failed":
            # The pipeline ran to completion but the agent could not apply --
            # that is a failure, not a success, and must not be counted as one.
            failed += 1
            print(f"  [FAILED] {result.status:<20} {url}")
        elif result:
            ok += 1
            print(f"  [OK]     {result.status:<20} {url}")
        else:
            failed += 1
            print(f"  [FAILED] {error[:50]:<20} {url}")
    summary = f"\n{ok} succeeded, {failed} failed"
    if skipped:
        summary += f", {skipped} skipped (not applicable)"
    print(summary + ".")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urls", nargs="*", help="Job posting URLs to process (alternative or addition to --urls-file).")
    ap.add_argument("--urls-file", default=None, help="Text file with one job URL per line (# comments and blank lines ignored).")
    ap.add_argument("--workers", type=int, default=1, help=f"How many jobs to run concurrently (default: 1, sequential). Capped at {MAX_SANE_WORKERS} -- see module docstring for why higher isn't offered.")
    ap.add_argument("--delay", type=float, default=0.0, help="Seconds to wait between jobs in sequential mode (--workers 1) -- e.g. to space out LLM calls. Ignored when --workers > 1.")

    # Pass-through options, matching tailor_and_apply.py's own flags
    ap.add_argument("--max-bullets", type=int, default=5)
    ap.add_argument("--show-browser", action="store_true")
    ap.add_argument("--skip-tailor", action="store_true")
    ap.add_argument("--ignore-sponsorship", action="store_true", help="Apply even to postings that state visa sponsorship is unavailable.")
    ap.add_argument("--no-archive", action="store_true")
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--also-update-base", action="store_true")
    ap.add_argument("--cover-letter", default=None)
    ap.add_argument("--cover-letter-template", default=None)
    ap.add_argument("--no-cover-letter", action="store_true")
    ap.add_argument("--cover-letter-validation", choices=["strict", "normal", "lenient"], default="normal")
    ap.add_argument("--resume-format", choices=["pdf", "docx"], default=None)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--review", action="store_true", help="Pause after tailoring each job so you can edit its resume and cover letter before it is submitted. Edits are re-rendered into the uploaded files. Forces sequential execution (one prompt at a time) and requires an interactive terminal.")

    args = ap.parse_args()

    urls = _load_urls(args)
    if not urls:
        sys.exit("No job URLs given. Pass them directly or use --urls-file.")

    workers = max(1, min(args.workers, MAX_SANE_WORKERS))
    if args.workers > MAX_SANE_WORKERS:
        print(f"--workers {args.workers} capped to {MAX_SANE_WORKERS} (rate limits + attention-splitting -- see module docstring).")

    if args.review:
        # Reviewing is inherently serial: there is one keyboard and one
        # stdin. Running it alongside parallel workers means several jobs
        # print a prompt into the same scrolling log and then compete for
        # the same keystroke -- whoever loses that race reads EOF and the
        # job gets skipped without the user ever seeing its prompt. Rather
        # than paper over that with a lock (which still interleaves the
        # prompt with other workers' output), review runs sequentially.
        if workers > 1:
            print(f"--review forces sequential execution (ignoring --workers {workers}): "
                  f"the prompts share one stdin, so parallel jobs would race for your keystrokes.")
            workers = 1
        if not sys.stdin.isatty():
            sys.exit(
                "--review needs an interactive terminal, but stdin is not a TTY "
                "(piped input, redirected output, or a non-interactive runner).\n"
                "Run it directly in a terminal, or drop --review."
            )

    print(f"Batch: {len(urls)} job(s), workers={workers}, dry_run={args.dry_run}")
    if args.review:
        print("Review mode: each job pauses for your edits before it applies.")
    if not args.dry_run:
        print("WARNING: --dry-run is NOT set -- this batch will actually submit applications.")

    t0 = time.time()
    results: list[tuple[str, PipelineResult | None, str | None]] = []

    if workers == 1:
        for i, url in enumerate(urls):
            print(f"\n{'#' * 70}\n# JOB {i + 1}/{len(urls)}: {url}\n{'#' * 70}")
            results.append(_run_one(url, worker_id=0, args=args))
            if args.delay > 0 and i < len(urls) - 1:
                time.sleep(args.delay)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            pool: queue.Queue[int] = queue.Queue()
            for worker_id in range(workers):
                pool.put(worker_id)
            futures = {
                executor.submit(_run_with_leased_worker, url, pool, args): url
                for url in urls
            }
            for future in as_completed(futures):
                results.append(future.result())

    elapsed = time.time() - t0
    _print_summary(results, elapsed)


if __name__ == "__main__":
    main()
