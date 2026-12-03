"""Abstract multimodal backend interface with built-in telemetry and JSON retry."""
from __future__ import annotations

import abc
from pathlib import Path
from typing import Any

from active_eqa.parsing import extract_json_object
from active_eqa.schemas import TelemetryStats, VLMResponse


class VLMBackend(abc.ABC):
    """Unified interface across local CUDA/HF, vLLM/OpenAI-compatible API, MLX, and Mock."""

    def __init__(self, model_id: str, *, max_retries: int = 1) -> None:
        self.model_id = model_id
        self.max_retries = max_retries

    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        image_paths: list[str | Path] | None = None,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        tag: str = "",
    ) -> VLMResponse:
        """Run one text or vision-language generation call."""

    def generate_json(
        self,
        prompt: str,
        image_paths: list[str | Path] | None = None,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        tag: str = "",
        telemetry: TelemetryStats | None = None,
    ) -> tuple[dict[str, Any] | None, VLMResponse]:
        """Call the VLM and retry once with an explicit JSON repair instruction if parsing fails."""
        resp = self.generate(
            prompt,
            image_paths,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            tag=tag,
        )
        parsed = extract_json_object(resp.text)
        retries = 0
        while parsed is None and retries < self.max_retries:
            retries += 1
            repair_prompt = (
                f"{prompt}\n\n"
                "IMPORTANT: Your previous response was not valid JSON. "
                "Output ONLY a single valid JSON object with no markdown or extra commentary."
            )
            resp = self.generate(
                repair_prompt,
                image_paths,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                tag=f"{tag}_retry",
            )
            resp.retries = retries
            parsed = extract_json_object(resp.text)

        if telemetry is not None:
            telemetry.record(resp, parse_ok=parsed is not None)
        return parsed, resp

    def close(self) -> None:
        """Release GPU/network resources if held."""
