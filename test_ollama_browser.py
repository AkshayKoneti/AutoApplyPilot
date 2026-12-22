import os
import subprocess
import time

from applypilot.apply import chrome
from applypilot.apply.launcher_ollama import run_job, BASE_CDP_PORT


def main():
    # Use a harmless local/public form-like page for connection testing.
    # Replace URL with a real job URL only after this connectivity test succeeds.
    job = {
        "url": "https://example.com/",
        "application_url": "https://example.com/",
        "title": "Connectivity Test",
        "site": "Example",
        "location": "",
        "full_description": "This is only a browser-agent connectivity test.",
        "tailored_resume_path": "",
        "cover_letter_path": None,
    }

    worker_id = 0
    port = BASE_CDP_PORT + worker_id
    proc = chrome.launch_chrome(worker_id, port=port, headless=False)

    try:
        status, duration_ms = run_job(
            job,
            port=port,
            worker_id=worker_id,
            model=os.getenv("OLLAMA_BROWSER_MODEL", "qwen2.5:7b"),
            dry_run=True,
        )
        print("Status:", status)
        print("Duration ms:", duration_ms)
    finally:
        chrome.cleanup_worker(worker_id, proc)


if __name__ == "__main__":
    main()
