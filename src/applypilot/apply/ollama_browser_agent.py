"""
Compatibility shim for applypilot.ollama_browser_agent.

This module used to hold a near-complete copy of the browser agent. The copy
drifted badly out of sync with the canonical implementation (it was missing the
finish-completeness gate, stable data-ap-ref element refs, typed-text clearing
for react-select dropdowns, combobox routing for fill(), and the pre-submit
block), which meant any caller reaching the agent through this path silently got
the old, broken behaviour.

There is now exactly one implementation:
    applypilot/ollama_browser_agent.py

Everything is re-exported from there so existing imports keep working.
"""

from typing import Any

from applypilot.ollama_browser_agent import *  # noqa: F401,F403
from applypilot.ollama_browser_agent import (  # noqa: F401
    BrowserSession,
    run_job as _run_job,
)

__all__ = ["BrowserSession", "run_job"]


def run_job(
    job: dict[str, Any],
    *,
    port: int,
    worker_id: int = 0,
    model: str | None = None,
    dry_run: bool = False,
) -> tuple[str, int]:
    """
    Backwards-compatible wrapper around applypilot.ollama_browser_agent.run_job.

    The ``model`` argument is accepted for compatibility with older callers but
    ignored: model selection now goes through applypilot.llm.get_client(), which
    handles multi-provider failover and is configured via LLM_MODEL in the
    environment rather than per-call.
    """
    return _run_job(job, port=port, worker_id=worker_id, dry_run=dry_run)
