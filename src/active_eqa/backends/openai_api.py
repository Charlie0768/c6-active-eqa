"""OpenAI-compatible multimodal API backend (supports local vLLM, DashScope, ModelScope, OpenAI)."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from active_eqa.backends.base import VLMBackend
from active_eqa.schemas import VLMResponse


def _encode_image_data_url(path: str | Path) -> str:
    p = Path(path)
    mime, _ = mimetypes.guess_type(p.name)
    if not mime:
        mime = "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class OpenAICompatibleVLMBackend(VLMBackend):
    """Zero-dependency HTTP client for vLLM / DashScope / OpenAI chat completions."""

    def __init__(
        self,
        model_id: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        http_retries: int = 2,
        max_retries: int = 1,
    ) -> None:
        super().__init__(model_id=model_id, max_retries=max_retries)
        raw_url = base_url or os.environ.get("ACTIVE_EQA_API_BASE") or "http://127.0.0.1:8000/v1"
        self.base_url = raw_url.rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("ACTIVE_EQA_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("DASHSCOPE_API_KEY")
            or "EMPTY"
        )
        self.timeout_s = timeout_s
        self.http_retries = http_retries

    def generate(
        self,
        prompt: str,
        image_paths: list[str | Path] | None = None,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        tag: str = "",
    ) -> VLMResponse:
        if image_paths:
            content: Any = [
                {"type": "image_url", "image_url": {"url": _encode_image_data_url(p)}}
                for p in image_paths
            ]
            content.append({"type": "text", "text": prompt})
        else:
            content = prompt

        payload = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        endpoint = f"{self.base_url}/chat/completions"

        last_err: Exception | None = None
        for attempt in range(self.http_retries + 1):
            started = time.perf_counter()
            req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw_body = resp.read().decode("utf-8")
                elapsed = round(time.perf_counter() - started, 4)
                data = json.loads(raw_body)
                text = data["choices"][0]["message"]["content"]
                if isinstance(text, list):
                    text = "".join(
                        part.get("text", "") for part in text if isinstance(part, dict)
                    )
                usage = data.get("usage") or {}
                return VLMResponse(
                    text=str(text).strip(),
                    latency_s=elapsed,
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    peak_vram_gib=0.0,
                    model_id=self.model_id,
                    retries=attempt,
                    tag=tag,
                )
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt < self.http_retries:
                    time.sleep(min(2.0 * (attempt + 1), 6.0))
        raise RuntimeError(f"OpenAI-compatible VLM request failed ({endpoint}): {last_err}") from last_err
