#!/usr/bin/env python3
"""
dedupe_resume.py -- one-time cleanup for a resume.txt that has accumulated
duplicate/near-duplicate bullets from repeated --in-place runs.

Removes exact and near-duplicate bullet lines (case/whitespace-insensitive,
fuzzy match) within each entry, keeping the first occurrence. Leaves
everything else (headers, non-bullet lines) untouched.

Usage:
    python dedupe_resume.py resume.txt
    python dedupe_resume.py resume.txt --out resume_clean.txt
    python dedupe_resume.py resume.txt --threshold 0.85
"""
import argparse
import difflib
from pathlib import Path


def dedupe(text: str, threshold: float = 0.9) -> tuple[str, int]:
    lines = text.split("\n")
    out_lines = []
    seen_bullets: list[str] = []  # normalized bullets seen since last non-bullet line
    removed = 0

    for line in lines:
        stripped = line.strip()
        is_bullet = stripped.startswith("- ") or stripped.startswith("\u2022 ")

        if not is_bullet:
            # New section/entry -- reset the dedup window so bullets under
            # a different job/project aren't compared against each other.
            if stripped == "" or (stripped == stripped.upper() and len(stripped) > 3):
                seen_bullets = []
            out_lines.append(line)
            continue

        normalized = " ".join(stripped[2:].lower().split())
        is_dup = any(
            difflib.SequenceMatcher(None, normalized, prev).ratio() >= threshold
            for prev in seen_bullets
        )
        if is_dup:
            removed += 1
            continue

        seen_bullets.append(normalized)
        out_lines.append(line)

    return "\n".join(out_lines), removed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("resume_txt")
    ap.add_argument("--out", default=None, help="Defaults to overwriting the input file.")
    ap.add_argument("--threshold", type=float, default=0.9,
                     help="Similarity threshold 0-1 for near-duplicate detection (default 0.9).")
    args = ap.parse_args()

    path = Path(args.resume_txt)
    text = path.read_text(encoding="utf-8")
    cleaned, removed = dedupe(text, threshold=args.threshold)

    out_path = Path(args.out) if args.out else path
    out_path.write_text(cleaned, encoding="utf-8")
    print(f"Removed {removed} duplicate/near-duplicate bullet(s). Written to: {out_path}")


if __name__ == "__main__":
    main()
