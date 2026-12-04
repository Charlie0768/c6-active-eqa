from argparse import ArgumentParser
from copy import deepcopy
from functools import wraps
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from active_eqa.agent.policies import AgentConfig
from active_eqa.agent.stopping import StoppingConfig
from active_eqa.backends.cuda_qwen import CudaQwenVLBackend
from active_eqa.parsing import extract_json_object
from active_eqa.runner import load_hm3d_jobs, make_habitat_env_factory, run_resumable_batch
from active_eqa.schemas import ConditionName


class ProfiledBackend(CudaQwenVLBackend):
    def __init__(self, model_dir, run_dir, use_cache, patch_mode, vision_cache):
        super().__init__(model_dir)
        self.context = {}
        self.run_dir = run_dir
        self.use_cache = use_cache
        self.patch_mode = patch_mode
        self.vision_cache = vision_cache
        self.cache = {}
        self.stages = {}

    def _ensure_loaded(self):
        already_loaded = self._model is not None
        super()._ensure_loaded()
        if already_loaded:
            return
        import torch

        def timed(original, stage, gpu=False):
            @wraps(original)
            def measure(*args, **kwargs):
                if gpu:
                    torch.cuda.synchronize()
                started = perf_counter()
                output = original(*args, **kwargs)
                if gpu:
                    torch.cuda.synchronize()
                self.stages[stage] = perf_counter() - started
                return output
            return measure

        self._processor.apply_chat_template = timed(self._processor.apply_chat_template, "preprocess_s")
        self._model.generate = timed(self._model.generate, "generate_s", gpu=True)
        if self.patch_mode != "original":
            from patch_equivalence_probe import calculate

            patch = self._model.model.visual.patch_embed
            weight, bias = patch.proj.weight, patch.proj.bias
            if self.patch_mode == "linear_fp32" and torch.backends.cuda.matmul.allow_tf32:
                raise RuntimeError("FP32 linear comparison requires TF32 disabled.")

            def candidate(hidden_states):
                return calculate(self.patch_mode, hidden_states.to(dtype=weight.dtype), weight, bias)

            patch.forward = candidate
        if self.vision_cache != "none":
            from exact_vision_memo import ExactVisionMemo
            self.vision_memo = ExactVisionMemo(self._model.model, self.vision_cache, lambda: self.stages)
            self.vision_memo.install()

    def generate(self, prompt, image_paths=None, *, max_new_tokens=256, temperature=0.0, tag=""):
        started = perf_counter()
        self.stages = {}
        key = None
        if self.use_cache and temperature == 0 and tag in {"cati", "scan"}:
            hashes = []
            for name in image_paths or ():
                with Path(name).open("rb") as stream:
                    hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
            key = (prompt, tuple(hashes), max_new_tokens, temperature, tag)
        cached = self.cache.get(key) if key is not None else None
        if cached is not None:
            result = deepcopy(cached)
            result.latency_s = round(perf_counter() - started, 4)
        else:
            print(f"[VLM START] {self.context.get('condition')} {tag} {len(image_paths or ())} images", flush=True)
            result = super().generate(
                prompt, image_paths, max_new_tokens=max_new_tokens, temperature=temperature, tag=tag
            )
            if key is not None and extract_json_object(result.text) is not None:
                self.cache[key] = deepcopy(result)
        row = {
            **self.context, "tag": tag, "images": len(image_paths or ()), "cache_hit": cached is not None,
            "original_inference_s": cached.latency_s if cached is not None else None,
            "wall_s": round(perf_counter() - started, 4), "inference_s": result.latency_s,
            "output_tokens": result.completion_tokens, **self.stages,
        }
        with (self.run_dir / "calls.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[VLM DONE] {row['condition']} {tag}: {row['wall_s']:.2f}s; cached={row['cache_hit']}", flush=True)
        return result


def main():
    parser = ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, choices=(2, 3), default=3)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--recorded-case", help="Replay a previously recorded development question using all five groups.")
    parser.add_argument("--replay-question", help="Replay one development question using the three pilot conditions.")
    parser.add_argument("--vision-cache", choices=("none", "batch", "patch"), default="none")
    parser.add_argument("--patch-mode", choices=(
        "original", "linear_bf16", "linear_fp32", "conv2d", "channels_last_3d"
    ), default="original")
    args = parser.parse_args()
    if args.vision_cache != "none" and args.patch_mode != "original":
        parser.error("Vision memoization comparison must use the original patch operator.")
    if args.threads is not None:
        import torch
        torch.set_num_threads(args.threads)
    args.run.mkdir(parents=True, exist_ok=True)
    all_jobs = load_hm3d_jobs(split="development")
    rng = random.Random(20261204)
    scenes = sorted({job.scene_id for job in all_jobs})
    jobs = [rng.choice(sorted((job for job in all_jobs if job.scene_id == scene), key=lambda j: j.question_id)) for scene in scenes]
    if args.sample_size == 3:
        jobs.append(rng.choice(sorted((j for j in all_jobs if j not in jobs), key=lambda j: j.question_id)))
    sample = {
        "sampling_seed": 20261204, "method": "one random development question per scene, then one from the remaining pool",
        "size": args.sample_size, "threads": args.threads, "exact_cache": not args.no_cache,
        "questions": [{"question_id": job.question_id, "scene_id": job.scene_id, "question": job.question} for job in jobs],
    }
    if args.patch_mode != "original":
        sample["candidate_patch_mode"] = args.patch_mode
    conditions = [ConditionName.B1_RANDOM, ConditionName.B2_GUIDED, ConditionName.B3_SEMANTIC_MAP]
    if args.recorded_case:
        jobs = load_hm3d_jobs(split="development", question_ids=[args.recorded_case])
        sample.update(
            method="additional recorded development question not in the random pilot",
            size=len(jobs),
            questions=[{"question_id": job.question_id, "scene_id": job.scene_id, "question": job.question} for job in jobs],
        )
        conditions = [
            ConditionName.B0_START, ConditionName.B1_RANDOM, ConditionName.B1_FRONTIER,
            ConditionName.B2_GUIDED, ConditionName.B3_SEMANTIC_MAP,
        ]
    if args.replay_question:
        jobs = load_hm3d_jobs(split="development", question_ids=[args.replay_question])
        sample.update(
            method="paired replay of one randomly sampled development case",
            size=len(jobs),
            questions=[{"question_id": job.question_id, "scene_id": job.scene_id, "question": job.question} for job in jobs],
        )
    if args.vision_cache != "none":
        sample["candidate_vision_cache"] = args.vision_cache
    sample_path = args.run / "sample.json"
    if sample_path.exists() and json.loads(sample_path.read_text()) != sample:
        raise SystemExit("Existing pilot directory has a different protocol.")
    sample_path.write_text(json.dumps(sample, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(sample, ensure_ascii=False), flush=True)
    backend = ProfiledBackend(
        "models/workstation-qwen3-vl-8b", args.run, not args.no_cache, args.patch_mode, args.vision_cache
    )
    make_env = make_habitat_env_factory(
        habitat_python=Path("runs/habitat-env-flat/bin/python"),
        worker_script=Path("scripts/habitat_active_worker.py"),
        budget=20,
    )

    def factory(job, condition, frames_dir):
        backend.context = {"question_id": job.question_id, "condition": condition.value}
        return make_env(job, condition, frames_dir)

    try:
        run_resumable_batch(
            jobs=jobs,
            conditions=conditions,
            backend=backend, agent_config=AgentConfig(stopping=StoppingConfig(base_confidence_threshold=0.80)),
            run_dir=args.run, env_factory=factory,
        )
    finally:
        backend.close()


if __name__ == "__main__":
    main()
