"""Backend factory for pluggable local CUDA, vLLM/OpenAI API, and Mock VLM engines."""
from __future__ import annotations

from typing import Any

from active_eqa.backends.base import VLMBackend
from active_eqa.backends.cuda_qwen import CudaQwenVLBackend
from active_eqa.backends.mock import MockVLMBackend
from active_eqa.backends.openai_api import OpenAICompatibleVLMBackend


def create_backend(kind: str, **kwargs: Any) -> VLMBackend:
    """Instantiate a VLM backend by kind: 'cuda', 'openai', 'vllm', or 'mock'."""
    norm = kind.strip().casefold()
    if norm == "cuda":
        return CudaQwenVLBackend(**kwargs)
    if norm in ("openai", "vllm", "api"):
        return OpenAICompatibleVLMBackend(**kwargs)
    if norm == "mock":
        return MockVLMBackend(**kwargs)
    raise ValueError(f"Unsupported backend kind: {kind!r}. Choose from cuda, openai, vllm, mock.")


__all__ = [
    "VLMBackend",
    "CudaQwenVLBackend",
    "OpenAICompatibleVLMBackend",
    "MockVLMBackend",
    "create_backend",
]
