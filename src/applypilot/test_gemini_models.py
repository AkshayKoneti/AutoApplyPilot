import httpx
import sys

api_key = sys.argv[1] if len(sys.argv) > 1 else "YOUR_NEW_KEY"

candidates = [
    "gemini-2.0-flash",          # ApplyPilot's built-in default (known to work, just rate-limited)
    "gemini-flash-latest",       # Google's floating alias -- usually stays valid across version churn
    "gemini-flash-lite-latest",  # floating alias, lite tier
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite",
]

url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

for model in candidates:
    try:
        r = httpx.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5},
            timeout=15,
        )
        status = r.status_code
        note = "OK" if status == 200 else r.text[:120].replace("\n", " ")
    except Exception as e:
        status = "ERR"
        note = str(e)[:120]
    print(f"{model:30s} -> {status}  {note}")
