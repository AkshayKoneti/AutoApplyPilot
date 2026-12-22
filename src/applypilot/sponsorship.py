"""Pre-apply screening for postings that rule out visa sponsorship.

A candidate who needs sponsorship cannot be hired into a role whose posting
explicitly says sponsorship is unavailable (or that requires citizenship /
a clearance). Running the full pipeline on those jobs burns an LLM tailoring
call, a PDF render and a multi-minute browser session, only for the agent to
correctly stop at the work-authorization question.

This module detects that case from the job description so the pipeline can
skip the posting up front.

Detection is deliberately conservative: a false positive silently drops a job
the candidate could have applied to, which is worse than a false negative
(which merely costs one wasted run). Every pattern therefore requires an
explicit negation tied to sponsorship -- "we are happy to sponsor" and
"sponsorship is available" must never match.
"""

from __future__ import annotations

import re

__all__ = [
    "SponsorshipMismatchError",
    "detect_no_sponsorship",
    "profile_requires_sponsorship",
    "screen",
]


class SponsorshipMismatchError(RuntimeError):
    """Raised when a posting rules out sponsorship the candidate requires.

    Carries the matched phrase so callers can show the user exactly which
    sentence triggered the skip -- important because the check is heuristic
    and the user may want to override it with --ignore-sponsorship.
    """

    def __init__(self, phrase: str, reason: str = "no_sponsorship"):
        self.phrase = phrase
        self.reason = reason
        super().__init__(
            f"Posting states sponsorship is unavailable: \"{phrase}\""
        )


# Words a posting uses for the thing being refused.
_SPONSOR = r"(?:visa\s+)?sponsor(?:ship|ing)?"

# Each pattern must bind a negation to sponsorship in the SAME clause.
# `[^.;\n]{0,80}` keeps a match inside one sentence so a negation in one
# sentence can't bind to the word "sponsorship" in the next one.
_NO_SPONSORSHIP_PATTERNS: list[tuple[str, str]] = [
    # "we do not provide sponsorship", "cannot offer visa sponsorship",
    # "is not able to sponsor", "will not be able to sponsor"
    (
        r"\b(?:do(?:es)?\s+not|will\s+not|won'?t|can\s?not|can'?t|is\s+not|are\s+not|"
        r"unable\s+to|not\s+able\s+to|not\s+in\s+a\s+position\s+to)\b"
        r"[^.;\n]{0,80}?\b(?:provide|offer|support|sponsor)\b[^.;\n]{0,40}?" + _SPONSOR,
        "no_sponsorship",
    ),
    # "...unable to sponsor", "will not sponsor", "will not be able to sponsor"
    (
        r"\b(?:do(?:es)?\s+not|will\s+not|won'?t|can\s?not|can'?t|unable\s+to|"
        r"not\s+able\s+to)\s+"
        r"(?:be\s+(?:able|willing|prepared|in\s+a\s+position)\s+to\s+)?"
        r"(?:currently\s+|now\s+|at\s+this\s+time\s+)?sponsor\b",
        "no_sponsorship",
    ),
    # "no visa sponsorship", "no sponsorship is available"
    (r"\bno\s+" + _SPONSOR + r"\b", "no_sponsorship"),
    # "sponsorship is not available/offered/provided/possible"
    (
        _SPONSOR + r"\s+(?:is|are|will\s+be)\s+not\s+"
        r"(?:available|offered|provided|possible|supported)",
        "no_sponsorship",
    ),
    # "this role is not eligible for sponsorship"
    (r"not\s+eligible\s+for\s+" + _SPONSOR, "no_sponsorship"),
    # "without the need for current or future sponsorship",
    # "must not require sponsorship", "who do not require sponsorship"
    (
        r"(?:without\s+(?:the\s+)?need\s+(?:for|of)|"
        r"(?:must|do)\s+not\s+(?:currently\s+)?require|"
        r"not\s+requiring)\s+"
        r"(?:current\s+or\s+future\s+|future\s+|any\s+)?" + _SPONSOR,
        "no_sponsorship",
    ),
    # "are not sponsoring at this time"
    (r"\b(?:are|is)\s+not\s+(?:currently\s+)?sponsoring\b", "no_sponsorship"),
    # Citizenship / clearance requirements also hard-block an H-1B candidate.
    (
        r"must\s+be\s+(?:a\s+|an\s+)?(?:u\.?\s?s\.?|united\s+states)\s+citizen",
        "citizenship_required",
    ),
    (
        r"(?:u\.?\s?s\.?|united\s+states)\s+citizenship\s+(?:is\s+)?"
        r"(?:is\s+)?(?:required|mandatory)",
        "citizenship_required",
    ),
    (
        r"must\s+be\s+able\s+to\s+obtain[^.;\n]{0,40}security\s+clearance",
        "clearance_required",
    ),
    (r"active\s+(?:ts/sci|top\s+secret|secret)\s+clearance", "clearance_required"),
]

_COMPILED = [(re.compile(p, re.IGNORECASE), reason) for p, reason in _NO_SPONSORSHIP_PATTERNS]

# Phrases that mean sponsorship IS on offer. If one of these appears the
# posting is ambiguous (large postings sometimes carry boilerplate for
# several roles), and we prefer to attempt the application.
_POSITIVE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(?:will|do|does|can|are\s+able\s+to|happy\s+to|willing\s+to)\s+"
        r"(?:provide|offer|consider)?\s*" + _SPONSOR,
        r"\bwe\s+(?:do\s+)?sponsor\b",
        _SPONSOR + r"\s+(?:is|are)\s+(?:available|offered|provided)",
        r"\b(?:offer|provide)s?\s+" + _SPONSOR,
        r"\bsponsorship\s+available\b",
        r"\bh-?1b\s+transfer(?:s)?\s+welcome\b",
        r"\bwill\s+sponsor\b",
    )
]


def _normalize(text: str) -> str:
    """Collapse whitespace so patterns aren't defeated by line wrapping.

    Job boards frequently hard-wrap or bullet-split a sentence like
    "we are unable to\nprovide visa sponsorship", which would otherwise
    escape a single-line regex.
    """
    return re.sub(r"\s+", " ", _protect_abbreviations(text or ""))


def _protect_abbreviations(text: str) -> str:
    """Fold "U.S." to "US" so the clause splitter doesn't break on its dots.

    Without this, "must be a U.S. citizen" is split into the fragments
    "must be a U", "S" and " citizen ...", and no pattern can match.
    """
    return re.sub(r"\bU\.\s?S\.?(\s?A\.)?", "US", text, flags=re.IGNORECASE)


def _clauses(text: str) -> list[str]:
    """Split into sentence-ish clauses.

    Positive and negative wording must be judged per clause: the phrase
    "provide visa sponsorship" appears inside "we are unable to provide visa
    sponsorship", so an offer detected anywhere in the whole document would
    otherwise cancel out the very refusal it is part of.
    """
    return [c for c in re.split(r"[.;!?\u2022]+", text) if c.strip()]


def detect_no_sponsorship(jd_text: str) -> tuple[str, str] | None:
    """Return (matched_phrase, reason) if the posting rules out sponsorship.

    Returns None when sponsorship is offered, not mentioned, or the text is
    ambiguous. `jd_text` should be the FULL posting -- sponsorship clauses
    usually sit near the bottom, below where the JD gets truncated for the
    tailoring prompt.
    """
    text = _normalize(jd_text)
    if not text:
        return None

    negative: tuple[str, str] | None = None
    has_clean_offer = False

    for clause in _clauses(text):
        matched_reason = None
        matched_span = None
        for pattern, reason in _COMPILED:
            found = pattern.search(clause)
            if found:
                matched_reason = reason
                matched_span = found.span()
                break
        if matched_reason:
            if negative is None:
                # Quote the text around the match, not the whole clause --
                # postings often prepend a long run of unrelated words.
                start = max(0, matched_span[0] - 40)
                end = min(len(clause), matched_span[1] + 40)
                snippet = clause[start:end].strip()
                if start > 0:
                    snippet = "..." + snippet
                negative = (snippet, matched_reason)
            continue
        # Only a clause with no refusal in it counts as a genuine offer.
        if any(p.search(clause) for p in _POSITIVE_PATTERNS):
            has_clean_offer = True

    if negative is None:
        return None
    # An unambiguous offer elsewhere outweighs sponsorship wording, but never
    # a hard citizenship or clearance requirement.
    if negative[1] == "no_sponsorship" and has_clean_offer:
        return None
    return negative


def profile_requires_sponsorship(profile: dict) -> bool:
    """True when the candidate needs employer visa sponsorship."""
    value = (profile or {}).get("work_authorization", {}).get("require_sponsorship")
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"yes", "true", "1"}


def screen(jd_text: str, profile: dict) -> None:
    """Raise SponsorshipMismatchError if this posting can't work out.

    No-op when the candidate doesn't need sponsorship, so candidates who are
    already authorized never lose jobs to this filter.
    """
    if not profile_requires_sponsorship(profile):
        return
    found = detect_no_sponsorship(jd_text)
    if found:
        phrase, reason = found
        raise SponsorshipMismatchError(phrase, reason)
