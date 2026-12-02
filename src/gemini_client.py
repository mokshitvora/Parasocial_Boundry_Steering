"""
src/gemini_client.py
====================
Thin wrapper around Google Gemini REST API.
Provides an OpenAI-like interface so the rest of the codebase stays clean.

Working models (confirmed):
  - gemini-flash-lite-latest   (fast, free tier)
  - gemini-3.1-flash-lite      (fast, free tier)
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-flash-lite-latest"
JUDGE_MODEL   = "gemini-flash-lite-latest"   # same model is fine for judge


class GeminiClient:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL):
        self.api_key = api_key
        self.model = model

    def generate(
        self,
        system: str,
        user: str,
        temperature: float = 0.9,
        max_tokens: int = 4000,
        json_mode: bool = True,
        retries: int = 5,
    ) -> str:
        """
        Call the Gemini generateContent endpoint.
        Returns the raw text string from the first candidate.
        Automatically retries on 503 (high demand) with exponential backoff.
        """
        url = f"{GEMINI_BASE}/{self.model}:generateContent?key={self.api_key}"

        # Gemini uses system_instruction separately
        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        data = json.dumps(payload).encode()

        for attempt in range(retries):
            req = urllib.request.Request(
                url, data=data,
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    body = json.loads(r.read())
                    return body["candidates"][0]["content"]["parts"][0]["text"]
            except urllib.error.HTTPError as e:
                err_body = json.loads(e.read())
                code = e.code
                msg = err_body.get("error", {}).get("message", "")
                if code == 503:
                    wait = 2 ** attempt + 1
                    print(f"[gemini] 503 high demand, retrying in {wait}s... ({attempt+1}/{retries})")
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"Gemini API error {code}: {msg}") from e

        raise RuntimeError(f"Gemini API: all {retries} retries exhausted (503 high demand)")

