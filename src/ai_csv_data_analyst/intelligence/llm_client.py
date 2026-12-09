"""
Provider-Independent Local LLM Client.

Supports Ollama and any OpenAI-compatible local inference server using only
Python standard library (`urllib.request`, `json`, `time`).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from ai_csv_data_analyst.core.config import LLMRuntimeConfig
from ai_csv_data_analyst.core.exceptions import LLMError


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    raw_payload: dict[str, Any] = field(default_factory=dict)


class LLMClient:
    """Client for local OpenAI-compatible / Ollama inference endpoints."""

    def __init__(self, config: LLMRuntimeConfig | None = None) -> None:
        self.config = config or LLMRuntimeConfig.from_env()

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "AI-CSV-Data-Analyst/0.2",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def check_health(self, timeout: float = 3.0) -> bool:
        """Check whether the configured local inference endpoint is reachable."""
        url = f"{self.config.base_url.rstrip('/')}/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False

    def discover_models(self, timeout: float = 5.0) -> list[str]:
        """Discover available local models from `/v1/models`."""
        url = f"{self.config.base_url.rstrip('/')}/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = data.get("data", [])
                return [str(m.get("id")) for m in models if m.get("id")]
        except Exception:
            return []

    def is_model_available(self, model_name: str | None = None) -> bool:
        target = model_name or self.config.model_name
        available = self.discover_models()
        return any(m == target or m.startswith(f"{target}:") for m in available)

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = True,
    ) -> LLMResponse:
        """Send a compact chat completion request with retries and timeout handling."""
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort

        body = json.dumps(payload).encode("utf-8")
        last_err: Exception | None = None

        for attempt in range(max(1, self.config.request_retries + 1)):
            t0 = time.perf_counter()
            req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                latency_ms = (time.perf_counter() - t0) * 1000.0
                choices = raw.get("choices", [])
                if not choices:
                    raise LLMError("LLM returned empty choices.", {"raw": raw})
                content = choices[0].get("message", {}).get("content", "")
                usage = raw.get("usage", {})
                return LLMResponse(
                    content=content,
                    model=str(raw.get("model", self.config.model_name)),
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    latency_ms=latency_ms,
                    raw_payload=raw,
                )
            except urllib.error.URLError as e:
                last_err = e
            except TimeoutError as e:
                last_err = e
            except LLMError:
                raise
            except Exception as e:
                last_err = e

            if attempt < self.config.request_retries:
                time.sleep(0.2 * (attempt + 1))

        raise LLMError(
            f"Local LLM request failed after retries ({self.config.base_url}, model={self.config.model_name}): {last_err}"
        )
