"""Local CUDA BF16 backend for Qwen3-VL / Qwen2.5-VL on Linux GPU workstations."""
from __future__ import annotations

import time
from pathlib import Path

from active_eqa.backends.base import VLMBackend
from active_eqa.schemas import VLMResponse


class CudaQwenVLBackend(VLMBackend):
    """Direct HuggingFace Transformers CUDA BF16 backend with VRAM and token telemetry."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cuda:0",
        attn_implementation: str = "sdpa",
        max_pixels: int = 640 * 360,
        local_files_only: bool = True,
        max_retries: int = 1,
    ) -> None:
        super().__init__(model_id=str(model_dir), max_retries=max_retries)
        self.model_dir = Path(model_dir)
        self.device = device
        self.attn_implementation = attn_implementation
        self.max_pixels = max_pixels
        self.local_files_only = local_files_only
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for CudaQwenVLBackend")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        self._processor = AutoProcessor.from_pretrained(
            str(self.model_dir),
            local_files_only=self.local_files_only,
            max_pixels=self.max_pixels,
        )
        # Try Qwen3VLForConditionalGeneration first if available, else generic AutoModelForImageTextToText
        model_cls = AutoModelForImageTextToText
        try:
            from transformers import Qwen3VLForConditionalGeneration

            model_cls = Qwen3VLForConditionalGeneration
        except ImportError:
            pass

        self._model = model_cls.from_pretrained(
            str(self.model_dir),
            local_files_only=self.local_files_only,
            device_map={"": self.device},
            dtype=dtype,
            attn_implementation=self.attn_implementation,
        ).eval()

    def generate(
        self,
        prompt: str,
        image_paths: list[str | Path] | None = None,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        tag: str = "",
    ) -> VLMResponse:
        import torch

        self._ensure_loaded()
        assert self._model is not None and self._processor is not None

        content: list[dict[str, str]] = []
        for path in image_paths or []:
            content.append({"type": "image", "image": str(Path(path).resolve())})
        content.append({"type": "text", "text": prompt})

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()

        inputs = self._processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        prompt_tokens = int(inputs.input_ids.shape[1])
        gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0.0}
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with torch.inference_mode():
            output = self._model.generate(**inputs, **gen_kwargs)

        new_ids = output[:, prompt_tokens:]
        completion_tokens = int(new_ids.shape[1])
        text = self._processor.batch_decode(new_ids, skip_special_tokens=True)[0].strip()

        torch.cuda.synchronize()
        elapsed = round(time.perf_counter() - started, 4)
        peak_gib = round(torch.cuda.max_memory_reserved() / (1024**3), 3)

        return VLMResponse(
            text=text,
            latency_s=elapsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            peak_vram_gib=peak_gib,
            model_id=self.model_id,
            tag=tag,
        )

    def close(self) -> None:
        if self._model is not None:
            import torch

            self._model = None
            self._processor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
