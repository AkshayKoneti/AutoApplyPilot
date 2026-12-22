"""
Ollama browser-agent launcher.

Use this instead of applypilot.apply.launcher when you want the browser
application stage to be controlled by a local Ollama model.
"""

import os

from applypilot.apply.ollama_browser_agent import run_job

# Keep the same caller pattern used by tailor_and_apply.py.
# Override with APPLYPILOT_CDP_BASE_PORT if your existing project uses another base port.
BASE_CDP_PORT = int(os.getenv("APPLYPILOT_CDP_BASE_PORT", "9222"))

__all__ = ["run_job", "BASE_CDP_PORT"]
