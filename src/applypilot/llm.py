"""
Multi-provider LLM adapter for ApplyPilot, with automatic failover.

Tries providers in order (default: nova -> gemini -> openai -> perplexity ->
ollama). Cloud providers are tried first since they're consistently fast;
ollama (slow on typical local hardware, per earlier testing in this
pipeline) is the last resort so you're not waiting on it before every
call -- but it still runs for free with no API key when the cloud
providers aren't configured or all fail. If a provider times out or
errors, this automatically falls through to the next configured provider
instead of failing the whole run -- so a slow/stuck local Ollama instance
no longer blocks tailoring or applying; it just costs one timeout's worth
of wait before a cloud provider picks up the same call.

Configure via environment variables (.env):

    LLM_PROVIDER_ORDER=nova,gemini,openai,perplexity,ollama   # optional -- this is the default (no Claude by default)

    NOVA_API_KEY=...             # Amazon Bedrock API key (bearer token)
    NOVA_MODEL=amazon.nova-micro-v1:0
    NOVA_REGION=us-east-1

    AZURE_API_KEY=...
    AZURE_ENDPOINT=https://<resource>.services.ai.azure.com/openai/v1
    AZURE_MODEL=gpt-6-luna       # the deployment name

    OLLAMA_MODEL=qwen2.5:7b
    OLLAMA_URL=http://localhost:11434
    OLLAMA_TIMEOUT_S=45          # give local inference this long before failing over (per call)

    ANTHROPIC_API_KEY=...
    ANTHROPIC_MODEL=claude-sonnet-4-5-20250929   # verify/update to whatever's current for your account

    GEMINI_API_KEY=...
    GEMINI_MODEL=gemini-2.0-flash

    OPENAI_API_KEY=...
    OPENAI_MODEL=gpt-4o-mini

    PERPLEXITY_API_KEY=...
    PERPLEXITY_MODEL=sonar

A provider only enters the failover chain if its required env var(s) are
actually set -- e.g. if you never set ANTHROPIC_API_KEY, Claude is simply
skipped, not attempted and failed. This means get_client() works exactly
as before if you only ever configure one provider; failover only kicks in
once you've configured more than one.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import requests

log = logging.getLogger(__name__)


def _raise_with_body(response: requests.Response) -> None:
    """Like response.raise_for_status(), but includes the response body in
    the raised error. raise_for_status() alone only reports the HTTP status
    code (e.g. "400 Bad Request") and discards the body, which is exactly
    where an API explains *what* about the request was invalid -- without
    it, diagnosing a 400 means guessing blind."""
    if response.status_code >= 400:
        body = response.text[:2000]
        raise requests.exceptions.HTTPError(
            f"{response.status_code} {response.reason} for url {response.url}\nResponse body: {body}",
            response=response,
        )


# ---------------------------------------------------------------------------
# Normalized internal tool-calling format, used by callers (e.g. the browser
# agent) regardless of which provider actually handles the call:
#
#   {"role": "system", "content": "..."}
#   {"role": "user", "content": "..."}
#   {"role": "assistant", "content": "...", "tool_calls": [
#       {"id": "call_1", "name": "browser_click", "arguments": {...}}
#   ]}
#   {"role": "tool", "tool_call_id": "call_1", "name": "browser_click", "content": "..."}
#
# Each provider's chat_with_tools() translates this internal format to and
# from its own wire format. Tools are always passed in OpenAI's schema:
#   {"type": "function", "function": {"name", "description", "parameters"}}
# -- Ollama and OpenAI/Perplexity accept this natively; Claude and Gemini
# get it converted to their own tool-schema shape internally.
# ---------------------------------------------------------------------------

def _to_ollama_message(m: dict[str, Any]) -> dict[str, Any]:
    role = m["role"]
    if role == "assistant" and m.get("tool_calls"):
        return {
            "role": "assistant",
            "content": m.get("content", ""),
            "tool_calls": [
                {"function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in m["tool_calls"]
            ],
        }
    if role == "tool":
        return {"role": "tool", "tool_name": m.get("name", ""), "content": m.get("content", "")}
    return {"role": role, "content": m.get("content", "")}


def _to_openai_message(m: dict[str, Any]) -> dict[str, Any]:
    role = m["role"]
    if role == "assistant" and m.get("tool_calls"):
        return {
            "role": "assistant",
            "content": m.get("content") or None,
            "tool_calls": [
                {
                    "id": c["id"], "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
                }
                for c in m["tool_calls"]
            ],
        }
    if role == "tool":
        return {"role": "tool", "tool_call_id": m.get("tool_call_id", ""), "content": m.get("content", "")}
    return {"role": role, "content": m.get("content", "")}


def _to_claude_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Claude's tool schema is flat (name/description/input_schema), not
    nested under "function" like OpenAI's."""
    out = []
    for t in tools:
        fn = t.get("function", t)  # tolerate either shape being passed in
        out.append({
            "name": fn["name"],
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
        })
    return out


def _to_claude_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Returns (system_text, claude_messages). Claude requires strict
    user/assistant alternation, so consecutive internal "tool" messages
    (multiple results from one multi-call assistant turn) must be merged
    into a single user turn with multiple tool_result blocks -- sending
    them as separate consecutive user turns would violate Claude's API."""
    system_parts = []
    out: list[dict[str, Any]] = []
    pending_tool_results: list[dict[str, Any]] = []

    def flush_tool_results():
        if pending_tool_results:
            out.append({"role": "user", "content": list(pending_tool_results)})
            pending_tool_results.clear()

    for m in messages:
        role = m["role"]
        if role == "system":
            system_parts.append(m["content"])
        elif role == "tool":
            pending_tool_results.append({
                "type": "tool_result",
                "tool_use_id": m.get("tool_call_id", ""),
                "content": str(m.get("content", "")),
            })
        elif role == "assistant" and m.get("tool_calls"):
            flush_tool_results()
            blocks = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for c in m["tool_calls"]:
                blocks.append({"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]})
            out.append({"role": "assistant", "content": blocks})
        else:
            flush_tool_results()
            out.append({"role": role, "content": m.get("content", "")})

    flush_tool_results()
    return "\n\n".join(system_parts).strip(), out


def _to_gemini_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    declarations = []
    for t in tools:
        fn = t.get("function", t)
        declarations.append({
            "name": fn["name"],
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
        })
    return [{"functionDeclarations": declarations}]


def _to_gemini_contents(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Returns (system_text, gemini_contents). Same merging requirement as
    Claude: multiple tool results from one turn become multiple
    functionResponse parts within a single "user" content entry."""
    system_parts = []
    out: list[dict[str, Any]] = []
    pending_responses: list[dict[str, Any]] = []

    def flush_responses():
        if pending_responses:
            out.append({"role": "user", "parts": list(pending_responses)})
            pending_responses.clear()

    for m in messages:
        role = m["role"]
        if role == "system":
            system_parts.append(m["content"])
        elif role == "tool":
            pending_responses.append({
                "functionResponse": {
                    "name": m.get("name", ""),
                    "response": {"result": str(m.get("content", ""))},
                }
            })
        elif role == "assistant" and m.get("tool_calls"):
            flush_responses()
            parts = []
            if m.get("content"):
                parts.append({"text": m["content"]})
            for c in m["tool_calls"]:
                part = {"functionCall": {"name": c["name"], "args": c["arguments"]}}
                if c.get("_gemini_thought_signature"):
                    part["thoughtSignature"] = c["_gemini_thought_signature"]
                parts.append(part)
            out.append({"role": "model", "parts": parts})
        else:
            flush_responses()
            out.append({"role": "model" if role == "assistant" else "user", "parts": [{"text": m.get("content", "")}]})

    flush_responses()
    return "\n\n".join(system_parts).strip(), out


# ---------------------------------------------------------------------------
# Per-provider clients -- each implements .chat(messages, max_tokens, temperature) -> str
# ---------------------------------------------------------------------------

class OllamaClient:
    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: int | None = None):
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        self.base_url = (base_url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout or int(os.getenv("OLLAMA_TIMEOUT_S", "45"))

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 1500, temperature: float = 0.4, **_: Any) -> str:
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            },
            timeout=self.timeout,
        )
        _raise_with_body(response)
        data = response.json()
        try:
            return data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(f"Unexpected Ollama response: {data}") from exc

    def chat_with_tools(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                         max_tokens: int = 1500, temperature: float = 0.1, num_ctx: int = 32768,
                         **_: Any) -> dict[str, Any]:
        wire_messages = [_to_ollama_message(m) for m in messages]
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": wire_messages,
                "tools": tools,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": num_ctx},
            },
            timeout=self.timeout,
        )
        _raise_with_body(response)
        data = response.json()
        if "message" not in data:
            raise RuntimeError(f"Unexpected Ollama response: {data}")
        msg = data["message"]
        calls = []
        for i, call in enumerate(msg.get("tool_calls") or []):
            fn = call.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            calls.append({"id": call.get("id") or f"call_{i}", "name": fn.get("name", ""), "arguments": args})
        return {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls}


class ClaudeCLIClient:
    """Uses the already-installed, already-logged-in `claude` CLI binary
    (Claude Code) in one-shot print mode, instead of the Anthropic REST
    API. This uses your Claude subscription (Pro/Max/Team/Enterprise) --
    not a separate pay-per-token API key.

    Only implements .chat() (single-shot text generation), not
    .chat_with_tools(). Claude Code CLI's -p mode is an autonomous agent
    that runs its own internal tool loop to completion and returns a
    final result -- it can't be used as a "decide just the next tool
    call" backend the way the browser-automation agent needs. For
    subscription-based browser automation, use the original Claude-Code-
    CLI-native applypilot.apply.launcher.run_job() + prompt.py pipeline
    instead (which already works this way), not this client.
    """

    def __init__(self, timeout: int = 120):
        import shutil
        # Resolve via shutil.which() rather than the bare string "claude" --
        # on Windows this is a claude.cmd wrapper script, and subprocess
        # without shell=True won't search PATHEXT to find it (same issue
        # fixed earlier in launcher.py's Claude Code subprocess call).
        self.claude_exe = shutil.which("claude") or "claude"
        self.timeout = timeout

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 1500, temperature: float = 0.4, **_: Any) -> str:
        import subprocess

        # Claude Code's -p mode takes one prompt string, not a multi-turn
        # messages array or separate system/user split -- concatenate.
        parts = []
        for m in messages:
            role = m["role"]
            if role == "system":
                parts.append(m["content"])
            else:
                parts.append(m["content"])
        full_prompt = "\n\n".join(parts)

        try:
            # Pipe the prompt via stdin (input=) rather than passing it as
            # a CLI argument. On Windows, `claude` resolves to a .cmd
            # wrapper script, and cmd.exe-invoked batch scripts hit a much
            # lower effective command-line length limit (~8191 chars) than
            # you'd expect -- any reasonably-sized prompt (e.g. a full
            # resume + job description) blows past that and fails with
            # "The command line is too long." stdin has no such limit.
            result = subprocess.run(
                [self.claude_exe, "-p"],
                input=full_prompt,
                capture_output=True, text=True, timeout=self.timeout,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "claude CLI not found on PATH. Install/authenticate Claude Code "
                "(`claude /login`) or remove 'claude_cli' from LLM_PROVIDER_ORDER."
            ) from exc

        if result.returncode != 0:
            raise RuntimeError(f"claude CLI exited {result.returncode}: {result.stderr.strip()[:500]}")

        output = result.stdout.strip()
        if not output:
            raise RuntimeError(f"claude CLI returned no output. stderr: {result.stderr.strip()[:500]}")

        # Claude Code sometimes prints its own status banners (session/rate
        # limit, login expired, etc.) to stdout with returncode 0 -- these
        # look like a "successful" response but aren't actual LLM output.
        # Detect them so FallbackClient correctly treats this as a failure
        # and moves to the next provider, instead of returning banner text
        # as if it were a real (and inevitably unparseable) response.
        limit_markers = (
            "session limit", "rate limit", "usage limit", "login expired",
            "please run /login", "resets at", "quota exceeded",
        )
        if any(marker in output.lower() for marker in limit_markers):
            raise RuntimeError(f"claude CLI hit a subscription/session limit: {output[:200]}")

        return output


class ClaudeClient:
    def __init__(self, api_key: str, model: str | None = None, timeout: int = 60):
        self.api_key = api_key
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")
        self.timeout = timeout

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 1500, temperature: float = 0.4, **_: Any) -> str:
        # Anthropic's API takes "system" as a top-level field, not a message
        # with role="system" -- split it out.
        system = ""
        turns = []
        for m in messages:
            if m["role"] == "system":
                system = (system + "\n\n" + m["content"]).strip()
            else:
                turns.append({"role": m["role"], "content": m["content"]})

        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system,
                "messages": turns,
            },
            timeout=self.timeout,
        )
        _raise_with_body(response)
        data = response.json()
        try:
            return "".join(block.get("text", "") for block in data["content"] if block.get("type") == "text")
        except (KeyError, TypeError) as exc:
            raise RuntimeError(f"Unexpected Claude response: {data}") from exc

    def chat_with_tools(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                         max_tokens: int = 1500, temperature: float = 0.1, **_: Any) -> dict[str, Any]:
        system, claude_messages = _to_claude_messages(messages)
        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system,
                "messages": claude_messages,
                "tools": _to_claude_tools(tools),
            },
            timeout=self.timeout,
        )
        _raise_with_body(response)
        data = response.json()
        if "content" not in data:
            raise RuntimeError(f"Unexpected Claude response: {data}")

        text_parts = []
        calls = []
        for block in data["content"]:
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                calls.append({"id": block.get("id", ""), "name": block.get("name", ""), "arguments": block.get("input") or {}})

        return {"role": "assistant", "content": "".join(text_parts), "tool_calls": calls}


class GeminiClient:
    def __init__(self, api_key: str, model: str | None = None, timeout: int = 60):
        self.api_key = api_key
        # GEMINI_MODEL is the primary name; LLM_MODEL is checked as a
        # fallback since it may already be set (and validated as working)
        # from before this multi-provider setup existed.
        self.model = model or os.getenv("GEMINI_MODEL") or os.getenv("LLM_MODEL", "gemini-2.0-flash")
        self.timeout = timeout

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 1500, temperature: float = 0.4, **_: Any) -> str:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages if m["role"] != "system"
        ]

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            params={"key": self.api_key},
            json=payload,
            timeout=self.timeout,
        )
        _raise_with_body(response)
        data = response.json()
        try:
            return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected Gemini response: {data}") from exc

    def chat_with_tools(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                         max_tokens: int = 1500, temperature: float = 0.1, **_: Any) -> dict[str, Any]:
        system, contents = _to_gemini_contents(messages)
        payload: dict[str, Any] = {
            "contents": contents,
            "tools": _to_gemini_tools(tools),
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            params={"key": self.api_key},
            json=payload,
            timeout=self.timeout,
        )
        _raise_with_body(response)
        data = response.json()
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected Gemini response: {data}") from exc

        text_parts = []
        calls = []
        for i, part in enumerate(parts):
            if "text" in part:
                text_parts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                call = {"id": f"call_{i}", "name": fc.get("name", ""), "arguments": fc.get("args") or {}}
                # Gemini's newer "thinking" models attach a thoughtSignature to
                # each function call and require it echoed back verbatim on
                # the next turn to maintain reasoning continuity -- omitting
                # it causes a 400 INVALID_ARGUMENT on the very next request.
                # See https://ai.google.dev/gemini-api/docs/thought-signatures
                if part.get("thoughtSignature"):
                    call["_gemini_thought_signature"] = part["thoughtSignature"]
                calls.append(call)

        return {"role": "assistant", "content": "".join(text_parts), "tool_calls": calls}


def _to_nova_tools(tools: list[dict[str, Any]]) -> dict[str, Any]:
    """Bedrock Converse wraps each tool in a toolSpec, and the JSON schema
    goes under inputSchema.json (not inline like OpenAI/Claude)."""
    specs = []
    for t in tools:
        fn = t.get("function", t)
        specs.append({
            "toolSpec": {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "inputSchema": {"json": fn.get("parameters", {"type": "object", "properties": {}})},
            }
        })
    return {"tools": specs}


def _to_nova_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Returns (system_text, converse_messages). Converse uses the same
    strict user/assistant alternation as Claude, so consecutive tool
    results are merged into one user turn."""
    system_parts = []
    out: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []

    def flush():
        if pending:
            out.append({"role": "user", "content": list(pending)})
            pending.clear()

    for m in messages:
        role = m["role"]
        if role == "system":
            system_parts.append(m["content"])
        elif role == "tool":
            pending.append({
                "toolResult": {
                    "toolUseId": m.get("tool_call_id", ""),
                    "content": [{"text": str(m.get("content", ""))}],
                }
            })
        elif role == "assistant" and m.get("tool_calls"):
            flush()
            blocks: list[dict[str, Any]] = []
            if m.get("content"):
                blocks.append({"text": m["content"]})
            for c in m["tool_calls"]:
                blocks.append({
                    "toolUse": {
                        "toolUseId": c["id"],
                        "name": c["name"],
                        "input": c["arguments"] or {},
                    }
                })
            out.append({"role": "assistant", "content": blocks})
        else:
            flush()
            # Converse rejects empty content blocks outright.
            out.append({"role": role, "content": [{"text": m.get("content") or " "}]})

    flush()
    return "\n\n".join(system_parts).strip(), out


class NovaClient:
    """Amazon Nova via Bedrock's native Converse API, authenticated with a
    Bedrock API key (bearer token) instead of SigV4 signing.

    Bedrock also exposes an OpenAI-compatible /openai/v1 endpoint, but it
    does not serve the Nova model family -- it answers every Nova model ID
    with 404 model_not_found even when the model is ACTIVE/ON_DEMAND for
    the account. Converse is the API that actually works for Nova, so this
    client talks Converse directly rather than reusing OpenAIClient."""

    def __init__(self, api_key: str, model: str | None = None, region: str | None = None, timeout: int = 60):
        self.api_key = api_key
        self.model = model or os.getenv("NOVA_MODEL") or "amazon.nova-micro-v1:0"
        self.region = region or os.getenv("NOVA_REGION", "us-east-1")
        self.timeout = timeout

    @property
    def _url(self) -> str:
        return f"https://bedrock-runtime.{self.region}.amazonaws.com/model/{self.model}/converse"

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
        }
        response = requests.post(
            self._url,
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        _raise_with_body(response)
        return response.json()

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 1500, temperature: float = 0.4, **_: Any) -> str:
        system, converse_messages = _to_nova_messages(messages)
        payload: dict[str, Any] = {
            "messages": converse_messages,
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
        }
        if system:
            payload["system"] = [{"text": system}]

        data = self._post(payload)
        try:
            blocks = data["output"]["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(f"Unexpected Nova response: {data}") from exc
        return "".join(b.get("text", "") for b in blocks)

    def chat_with_tools(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                         max_tokens: int = 1500, temperature: float = 0.1, **_: Any) -> dict[str, Any]:
        system, converse_messages = _to_nova_messages(messages)
        payload: dict[str, Any] = {
            "messages": converse_messages,
            "toolConfig": _to_nova_tools(tools),
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
        }
        if system:
            payload["system"] = [{"text": system}]

        data = self._post(payload)
        try:
            blocks = data["output"]["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(f"Unexpected Nova response: {data}") from exc

        text_parts = []
        calls = []
        for block in blocks:
            if "text" in block:
                text_parts.append(block["text"])
            elif "toolUse" in block:
                tu = block["toolUse"]
                calls.append({
                    "id": tu.get("toolUseId", ""),
                    "name": tu.get("name", ""),
                    "arguments": tu.get("input") or {},
                })

        return {"role": "assistant", "content": "".join(text_parts), "tool_calls": calls}


def _to_azure_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The Responses API flattens tools: name/description/parameters sit at
    the top level rather than nested under "function"."""
    out = []
    for t in tools:
        fn = t.get("function", t)
        out.append({
            "type": "function",
            "name": fn["name"],
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
        })
    return out


def _to_azure_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert internal messages to Responses API input items.

    Assistant turns produced by this client carry their raw output items
    under _azure_items and are replayed verbatim. That matters for
    reasoning models: the reasoning items must be echoed back alongside
    their function_call to preserve the chain of thought across turns,
    exactly like the thoughtSignature handling on the Gemini path.
    Assistant turns from another provider (after a failover) have no such
    items, so they are reconstructed instead."""
    items: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": m.get("tool_call_id", ""),
                "output": str(m.get("content", "")),
            })
        elif role == "assistant" and m.get("_azure_items"):
            items.extend(m["_azure_items"])
        elif role == "assistant" and m.get("tool_calls"):
            if m.get("content"):
                items.append({"role": "assistant", "content": m["content"]})
            for c in m["tool_calls"]:
                items.append({
                    "type": "function_call",
                    "call_id": c["id"],
                    "name": c["name"],
                    "arguments": json.dumps(c["arguments"]),
                })
        else:
            items.append({"role": role, "content": m.get("content") or " "})
    return items


class AzureClient:
    """Azure AI Foundry's OpenAI-compatible v1 endpoint.

    gpt-6-luna is a reasoning model, which rules out the plain
    OpenAIClient on /chat/completions:

      * max_tokens is rejected in favour of max_completion_tokens, and
        temperature only accepts its default (1).
      * function tools are refused outright unless reasoning_effort is
        "none" -- the API's own error says to use /v1/responses instead.

    Running the browser agent with reasoning disabled made the model
    misread its own progress (it filled nine fields, re-read the page,
    declared them empty, and gave up with needs_review). So this client
    talks to /responses, where tools and reasoning work together.

    AZURE_MODEL is the *deployment* name, not the base model name."""

    def __init__(self, api_key: str, endpoint: str, model: str | None = None, timeout: int = 180):
        self.api_key = api_key
        self.base_url = endpoint.rstrip("/")
        self.model = model or os.getenv("AZURE_MODEL") or "gpt-6-luna"
        self.effort = os.getenv("AZURE_REASONING_EFFORT", "medium").strip().lower()
        self.timeout = timeout

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
        }
        response = requests.post(
            f"{self.base_url}/responses",
            headers=headers,
            json=body,
            timeout=self.timeout,
        )
        _raise_with_body(response)
        return response.json()

    def _build(self, messages: list[dict[str, Any]], max_tokens: int) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "input": _to_azure_input(messages),
            # Reasoning tokens are drawn from this same budget before any
            # visible output, so a budget sized for a non-reasoning model
            # yields an empty response.
            "max_output_tokens": max_tokens if self.effort == "none" else max(max_tokens, 4000),
        }
        if self.effort and self.effort != "none":
            body["reasoning"] = {"effort": self.effort}
        return body

    def _output(self, data: dict[str, Any]) -> list[dict[str, Any]]:
        output = data.get("output")
        if output is None:
            raise RuntimeError(f"Unexpected Azure response: {data}")
        if data.get("status") == "incomplete" and not any(
            o.get("type") == "function_call" for o in output
        ):
            reason = (data.get("incomplete_details") or {}).get("reason", "unknown")
            raise RuntimeError(
                f"Azure returned no usable output (incomplete: {reason}). Raise max_output_tokens "
                "or lower AZURE_REASONING_EFFORT."
            )
        return output

    @staticmethod
    def _text(output: list[dict[str, Any]]) -> str:
        parts = []
        for item in output:
            if item.get("type") == "message":
                for block in item.get("content") or []:
                    if block.get("type") == "output_text":
                        parts.append(block.get("text", ""))
        return "".join(parts)

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 1500, temperature: float = 0.4, **_: Any) -> str:
        return self._text(self._output(self._post(self._build(messages, max_tokens))))

    def chat_with_tools(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                         max_tokens: int = 1500, temperature: float = 0.1, **_: Any) -> dict[str, Any]:
        body = self._build(messages, max_tokens)
        body["tools"] = _to_azure_tools(tools)
        output = self._output(self._post(body))

        calls = []
        for item in output:
            if item.get("type") != "function_call":
                continue
            args = item.get("arguments") or "{}"
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            calls.append({"id": item.get("call_id", ""), "name": item.get("name", ""), "arguments": args})

        return {
            "role": "assistant",
            "content": self._text(output),
            "tool_calls": calls,
            "_azure_items": output,
        }


class OpenAIClient:
    """Also used for Perplexity, which is OpenAI-compatible -- just a
    different base_url and model set."""

    def __init__(self, api_key: str, model: str | None = None, base_url: str = "https://api.openai.com/v1",
                 default_model: str = "gpt-4o-mini", timeout: int = 60):
        self.api_key = api_key
        self.model = model or default_model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 1500, temperature: float = 0.4, **_: Any) -> str:
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            timeout=self.timeout,
        )
        _raise_with_body(response)
        data = response.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected response from {self.base_url}: {data}") from exc

    def chat_with_tools(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                         max_tokens: int = 1500, temperature: float = 0.1, **_: Any) -> dict[str, Any]:
        wire_messages = [_to_openai_message(m) for m in messages]
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model,
                "messages": wire_messages,
                "tools": tools,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            timeout=self.timeout,
        )
        _raise_with_body(response)
        data = response.json()
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected response from {self.base_url}: {data}") from exc

        calls = []
        for call in msg.get("tool_calls") or []:
            fn = call.get("function", {})
            args = fn.get("arguments") or "{}"
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            calls.append({"id": call.get("id", ""), "name": fn.get("name", ""), "arguments": args})

        return {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls}


# ---------------------------------------------------------------------------
# Failover wrapper
# ---------------------------------------------------------------------------

class FallbackClient:
    """Tries each (name, client) pair in order. On timeout or any exception
    from one provider, logs a warning and tries the next. Raises only if
    every configured provider fails."""

    def __init__(self, providers: list[tuple[str, Any]]):
        if not providers:
            raise RuntimeError(
                "No LLM provider configured. Set OLLAMA_URL, or one of "
                "NOVA_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY / "
                "OPENAI_API_KEY / PERPLEXITY_API_KEY, in your environment or "
                ".env file."
            )
        self.providers = providers

    @staticmethod
    def _label(name: str, client: Any) -> str:
        model = getattr(client, "model", None)
        return f"{name} ({model})" if model else name

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 1500, temperature: float = 0.4, **kwargs: Any) -> str:
        last_error: Exception | None = None
        for name, client in self.providers:
            try:
                result = client.chat(messages, max_tokens=max_tokens, temperature=temperature, **kwargs)
                print(f"  [LLM] {self._label(name, client)}")
                if last_error is not None:
                    log.info("LLM failover: %s succeeded after an earlier provider failed.", name)
                return result
            except requests.exceptions.Timeout as exc:
                log.warning("LLM provider '%s' timed out -- falling over to the next configured provider.", name)
                last_error = exc
            except Exception as exc:
                log.warning("LLM provider '%s' failed (%s) -- falling over to the next configured provider.", name, exc)
                last_error = exc
        raise RuntimeError(f"All configured LLM providers failed. Last error: {last_error}") from last_error

    def chat_with_tools(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                         max_tokens: int = 1500, temperature: float = 0.1, **kwargs: Any) -> dict[str, Any]:
        """Same failover behavior as .chat(), for tool-calling agents (e.g.
        the browser automation agent). Not every provider client
        implements chat_with_tools() (it's optional) -- one that doesn't
        is simply skipped, same as one that errors."""
        last_error: Exception | None = None
        for name, client in self.providers:
            method = getattr(client, "chat_with_tools", None)
            if method is None:
                continue
            try:
                result = method(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, **kwargs)
                print(f"  [LLM] {self._label(name, client)}")
                if last_error is not None:
                    log.info("LLM failover (tools): %s succeeded after an earlier provider failed.", name)
                return result
            except requests.exceptions.Timeout as exc:
                log.warning("LLM provider '%s' (tools) timed out -- falling over.", name)
                last_error = exc
            except Exception as exc:
                log.warning("LLM provider '%s' (tools) failed (%s) -- falling over.", name, exc)
                last_error = exc
        raise RuntimeError(f"All configured LLM providers failed for tool-calling. Last error: {last_error}") from last_error


# ---------------------------------------------------------------------------
# Provider registry / get_client()
# ---------------------------------------------------------------------------

def _build_provider(name: str) -> tuple[str, Any] | None:
    """Return (name, client) if this provider has credentials configured,
    else None so it's simply skipped in the failover chain."""
    name = name.strip().lower()

    if name == "ollama":
        # Ollama has no API key -- treat it as "configured" unless the user
        # explicitly opts out by setting OLLAMA_DISABLED=1.
        if os.getenv("OLLAMA_DISABLED", "").strip() == "1":
            return None
        return ("ollama", OllamaClient())

    if name == "claude":
        key = os.getenv("ANTHROPIC_API_KEY", "")
        return ("claude", ClaudeClient(key)) if key else None

    if name == "claude_cli":
        # Uses your Claude subscription via the already-authenticated
        # `claude` CLI, instead of a paid API key. No env var needed --
        # "configured" just means the binary is actually findable.
        import shutil
        if os.getenv("CLAUDE_CLI_DISABLED", "").strip() == "1":
            return None
        if shutil.which("claude"):
            return ("claude_cli", ClaudeCLIClient())
        return None

    if name == "nova":
        # Amazon Nova via Bedrock's native Converse API, authenticated with
        # a Bedrock API key (bearer token) rather than SigV4 signing.
        key = os.getenv("NOVA_API_KEY") or os.getenv("AWS_BEARER_TOKEN_BEDROCK", "")
        if not key:
            return None
        return ("nova", NovaClient(key))

    if name == "azure":
        # Azure AI Foundry's OpenAI-compatible v1 endpoint. AZURE_MODEL is
        # the *deployment* name, not the base model name. Authenticates
        # with a plain API key via bearer auth; the Entra ID token-provider
        # flow from the Azure SDK is not needed here.
        key = os.getenv("AZURE_API_KEY", "")
        endpoint = os.getenv("AZURE_ENDPOINT", "").rstrip("/")
        if not (key and endpoint):
            return None
        return (
            "azure",
            AzureClient(key, endpoint, model=os.getenv("AZURE_MODEL")),
        )

    if name == "gemini":
        key = os.getenv("GEMINI_API_KEY", "")
        return ("gemini", GeminiClient(key)) if key else None

    if name == "openai":
        key = os.getenv("OPENAI_API_KEY", "")
        return ("openai", OpenAIClient(key, model=os.getenv("OPENAI_MODEL"), default_model="gpt-4o-mini")) if key else None

    if name == "perplexity":
        key = os.getenv("PERPLEXITY_API_KEY", "")
        return (
            "perplexity",
            OpenAIClient(key, model=os.getenv("PERPLEXITY_MODEL"), base_url="https://api.perplexity.ai",
                         default_model="sonar"),
        ) if key else None

    log.warning("Unknown LLM provider '%s' in LLM_PROVIDER_ORDER -- ignoring.", name)
    return None


def get_client() -> FallbackClient:
    order = os.getenv("LLM_PROVIDER_ORDER", "azure,nova,gemini,openai,perplexity,ollama")
    names = [n for n in (p.strip() for p in order.split(",")) if n]

    providers = []
    for name in names:
        built = _build_provider(name)
        if built:
            providers.append(built)

    if providers:
        log.info("LLM providers configured, in failover order: %s", [n for n, _ in providers])
    return FallbackClient(providers)
