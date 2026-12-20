"""Minimal ILaaS client compatible with OpenAI-style chat completions."""
from __future__ import annotations

import json
import time
from typing import Any

import requests


def clean_json_text(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[len("```json"):]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


class IlaasClient:
    def __init__(self, api_key: str, base_url: str = "https://llm.ilaas.fr/v1", timeout: int = 300) -> None:
        if not api_key:
            raise RuntimeError("Clé ILaaS absente. Définir ILAAS_API_KEY dans .env.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @property
    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def chat(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 800,
        temperature: float = 0.0,
        retries: int = 2,
    ) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            start = time.perf_counter()
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=self.headers,
                    json=payload,
                    timeout=self.timeout,
                )
                elapsed = time.perf_counter() - start
                response.raise_for_status()
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                return {
                    "content": content,
                    "elapsed_seconds": elapsed,
                    "usage": result.get("usage", {}),
                    "raw": result,
                    "attempt": attempt + 1,
                }
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Erreur ILaaS après plusieurs essais : {last_error}")

    def chat_json(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 800,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        result = self.chat(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        raw_content = result["content"]
        cleaned = clean_json_text(raw_content)
        try:
            parsed = json.loads(cleaned)
            if not isinstance(parsed, dict):
                parsed = {}
                json_valid = False
            else:
                json_valid = True
        except json.JSONDecodeError as exc:
            parsed = {}
            json_valid = False
            result["parse_error"] = str(exc)
        result["parsed"] = parsed
        result["json_valid"] = json_valid
        return result
