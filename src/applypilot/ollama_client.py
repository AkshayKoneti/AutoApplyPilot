import os
from typing import Any

import requests


class OllamaClient:
    """
    Minimal Ollama chat client compatible with ApplyPilot-style:
        client.chat(messages, max_tokens=..., temperature=...)
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout: int = 300,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        self.base_url = (base_url or os.getenv(
            "OLLAMA_URL", "http://localhost:11434"
        )).rstrip("/")
        self.timeout = timeout

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1500,
        temperature: float = 0.4,
        **_: Any,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        response = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()

        data = response.json()
        try:
            return data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(
                f"Unexpected Ollama response: {data}"
            ) from exc


def get_ollama_client(
    model: str | None = None,
    base_url: str | None = None,
) -> OllamaClient:
    return OllamaClient(model=model, base_url=base_url)
