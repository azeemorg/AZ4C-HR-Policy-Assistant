"""Calls a chat model through OpenAI-compatible endpoints.

Uses the standard library for generic endpoints and the official
Groq SDK for Groq endpoints.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    """POST the chat and return the reply. Newer models (e.g. GPT-5-class on Azure) refuse `temperature` 0 and
    `max_tokens`: when the model says so, ask once more without them."""
    for attempt in range(2):
        req = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace") if e.code == 400 else ""
            if attempt or not any(k in detail for k in ("temperature", "max_tokens")):
                raise
            body = {k: v for k, v in body.items() if k not in ("temperature", "max_tokens")}
    raise AssertionError("unreachable")



def chat(messages: list[dict], temperature: float = 0.0, max_tokens: int = 400, timeout: float = 120) -> str:
    """Send chat messages, return the model's reply text. Raises RuntimeError when the call fails."""
    base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "llama3.2")

    # Use the official SDK for Groq because urllib requests are being blocked.
    if "api.groq.com" in base:
        try:
            from groq import Groq

            client = Groq(
                api_key=key,
                base_url="https://api.groq.com",
                timeout=timeout
            )

            kwargs = {
                "model": model,
                "messages": messages,
                "max_completion_tokens": max_tokens
            }

            if temperature != 0.0:
                kwargs["temperature"] = temperature

            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message.content or ""

        except Exception as e:
            raise RuntimeError(f"Groq LLM call failed: {e}") from e

    # Keep the original OpenAI-compatible implementation for other providers.
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
        if "azure.com" in base:
            headers["api-key"] = key

    try:
        return _post(
            f"{base}/chat/completions",
            body,
            headers,
            timeout
        )["choices"][0]["message"]["content"] or ""

    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as e:
        raise RuntimeError(f"LLM call to {base} failed: {e}") from e
