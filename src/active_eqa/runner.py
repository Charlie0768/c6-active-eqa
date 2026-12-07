"""Cross-platform atomic, resumable multi-condition batch runner for HM3D & synthetic suites."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator

from active_eqa.agent.policies import ActiveEQAAgent, AgentConfig
from active_eqa.backends.base import VLMBackend
from active_eqa.env.base import EmbodiedEnv, sha256_file
from active_eqa.env.habitat import HabitatSubprocessEnv
from active_eqa.schemas import ConditionName, EpisodeResult, Pose


@dataclass
class EpisodeJob:
    question_id: str
    question: str
    scene_id: str
    start_id: str
    start_pose: Pose
    scene_glb: Path | None = None
    reference_answers: list[str] | None = None
    reference_steps: int | None = None
    evidence_rgb_sha256: str | None = None
    floorplan: dict[str, Any] | None = None


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@contextmanager
def portable_dir_lock(directory: Path) -> Iterator[None]:
    """Cross-platform exclusive lock file (works on Windows, macOS, and Linux)."""
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / ".run.lock"
    fd = None
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid={os.getpid()}\n".encode("ascii"))
        yield
    except FileExistsError as exc:
        raise RuntimeError(
            f"Run directory is locked ({lock_path}). Remove stale lock only if no other process is running."
        ) from exc
    finally:
        if fd is not None:
            os.close(fd)
            try:
                lock_path.unlink()
            except OSError:
                pass


def load_hm3d_jobs(
    *,
    split: str,
    test_manifest: Path = Path("data/hm3d_test_v1.json"),
    plan_path: Path = Path("data/hm3d_episode_plan.json"),
    references_path: Path | None = Path("data/raw/route-a/open-eqa-v0.json"),
    question_ids: list[str] | None = None,
) -> list[EpisodeJob]:
    """Load registered HM3D development (12) or frozen test (59) jobs without leaking GT to agents."""
    refs_by_qid: dict[str, list[str]] = {}
    if references_path and references_path.is_file():
        for row in json.loads(references_path.read_text(encoding="utf-8")):
            refs_by_qid[row["question_id"]] = [row["answer"], *row.get("extra_answers", [])]

    wanted = set(question_ids or [])
    jobs: list[EpisodeJob] = []

    if split == "test":
        release = json.loads(test_manifest.read_text(encoding="utf-8"))
        scenes = release["scenes"]
        starts = release["start_poses"]
        for ep in release["episodes"]:
            qid = ep["question_id"]
            if wanted and qid not in wanted:
                continue
            pose_dict = starts[ep["start_id"]]
            route = ep.get("offline_evidence_route") or {}
            ref_steps = len(route.get("actions", [])) if isinstance(route.get("actions"), list) else None
            jobs.append(
                EpisodeJob(
                    question_id=qid,
                    question=ep["question"],
                    scene_id=ep["scene_id"],
                    start_id=ep["start_id"],
                    start_pose=Pose.from_dict(pose_dict),
                    scene_glb=Path(scenes[ep["scene_id"]]["basis_glb"]),
                    reference_answers=refs_by_qid.get(qid),
                    reference_steps=ref_steps,
                    evidence_rgb_sha256=route.get("evidence_rgb_sha256"),
                )
            )
    elif split == "development":
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        scenes = {s["scene_id"]: s for s in plan["scenes"] if s["split"] == "development"}
        starts = plan["start_poses"]
        for ep in plan["questions"]:
            if ep["split"] != "development" or ep["selection"] != "primary":
                continue
            qid = ep["question_id"]
            if wanted and qid not in wanted:
                continue
            pose_dict = starts[ep["start_id"]]
            route = ep.get("offline_evidence_route") or {}
            ref_steps = len(route.get("actions", [])) if isinstance(route.get("actions"), list) else None
            jobs.append(
                EpisodeJob(
                    question_id=qid,
                    question=ep["question"],
                    scene_id=ep["scene_id"],
                    start_id=ep["start_id"],
                    start_pose=Pose.from_dict(pose_dict),
                    scene_glb=Path(scenes[ep["scene_id"]]["basis_glb"]),
                    reference_answers=refs_by_qid.get(qid),
                    reference_steps=ref_steps,
                    evidence_rgb_sha256=route.get("evidence_rgb_sha256"),
                )
            )
    else:
        raise ValueError(f"Unsupported split: {split!r}. Choose 'development' or 'test'.")

    if not jobs:
        raise ValueError("No matching HM3D episodes found.")
    return jobs


def run_resumable_batch(
    *,
    jobs: list[EpisodeJob],
    conditions: list[ConditionName],
    backend: VLMBackend,
    agent_config: AgentConfig,
    run_dir: Path,
    env_factory: Callable[[EpisodeJob, ConditionName, Path], EmbodiedEnv],
    random_seeds: list[int] | None = None,
    workers: int = 1,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Run all (job, condition) pairs with atomic per-case checkpointing, multi-seed B1, and config parity guard."""
    run_dir = run_dir.resolve()
    seeds_for_random = list(dict.fromkeys(random_seeds or [agent_config.seed]))
    multi_seed_random = len(seeds_for_random) > 1

    config_payload = {
        "schema_version": "active-eqa-v2.1",
        "model_id": backend.model_id,
        "conditions": [c.value for c in conditions],
        "budget": agent_config.budget,
        "max_answer_frames": agent_config.max_answer_frames,
        "seed": agent_config.seed,
        "random_seeds": seeds_for_random,
        "allow_early_stop": agent_config.stopping.allow_early_stop,
        "base_confidence_threshold": agent_config.stopping.base_confidence_threshold,
        "enable_micro_focus": agent_config.enable_micro_focus,
        "enable_crop_zoom": agent_config.enable_crop_zoom,
        "enable_visual_frontier": agent_config.enable_visual_frontier,
        "rerank_guided_final": agent_config.rerank_guided_final,
        "allowed_actions": list(agent_config.allowed_actions),
        "question_ids": [j.question_id for j in jobs],
    }
    config_digest = hashlib.sha256(json.dumps(config_payload, sort_keys=True).encode("utf-8")).hexdigest()
    config_payload["config_sha256"] = config_digest

    # Build execution schedule: expand B1_random across random_seeds when multiple seeds are requested
    schedule: list[tuple[EpisodeJob, ConditionName, int, str]] = []
    for job in jobs:
        for cond in conditions:
            if cond == ConditionName.B1_RANDOM and multi_seed_random:
                for s in seeds_for_random:
                    schedule.append((job, cond, s, f"{cond.value}__seed{s}"))
            else:
                schedule.append((job, cond, agent_config.seed, cond.value))

    all_results: list[dict[str, Any]] = []
    with portable_dir_lock(run_dir):
        cfg_file = run_dir / "run_config.json"
        if cfg_file.exists():
            saved = json.loads(cfg_file.read_text(encoding="utf-8"))
            if saved.get("config_sha256") != config_digest:
                raise ValueError(
                    f"Existing run directory {run_dir} has a different configuration. "
                    "Use a new --run directory when changing model, conditions, or thresholds."
                )
        else:
            atomic_write_json(cfg_file, config_payload)

        total = len(schedule)
        results_by_idx: dict[int, dict[str, Any]] = {}
        print_lock = threading.Lock()
        max_workers = max(1, int(workers))

        def _run_one(done_idx: int, job: EpisodeJob, cond: ConditionName, case_seed: int, case_slug: str) -> tuple[int, dict[str, Any]]:
            case_dir = run_dir / job.question_id / case_slug
            result_file = case_dir / "result.json"
            if result_file.is_file():
                ep_dict = json.loads(result_file.read_text(encoding="utf-8"))
                if verbose:
                    with print_lock:
                        print(f"[SKIP {done_idx}/{total}] {job.question_id} | {case_slug}", flush=True)
                return done_idx, ep_dict

            if verbose:
                with print_lock:
                    print(f"[RUN  {done_idx}/{total}] {job.question_id} | {case_slug}", flush=True)
            case_cfg = agent_config if case_seed == agent_config.seed else replace(agent_config, seed=case_seed)
            agent = ActiveEQAAgent(backend, case_cfg)
            with env_factory(job, cond, case_dir / "frames") as env:
                result: EpisodeResult = agent.run_episode(
                    env=env,
                    question_id=job.question_id,
                    question=job.question,
                    scene_id=job.scene_id,
                    start_id=job.start_id,
                    condition=cond,
                )
            ep_dict = result.to_dict()
            atomic_write_json(result_file, ep_dict)
            if verbose:
                with print_lock:
                    print(
                        f"[DONE {done_idx}/{total}] {job.question_id} | {case_slug} | "
                        f"acts={result.actions_used}/{result.budget} | ans={result.answer!r} | "
                        f"conf={result.confidence:.2f} | zoom={result.used_crop_zoom} | {result.stop_reason}",
                        flush=True,
                    )
            return done_idx, ep_dict

        if max_workers == 1:
            for done_idx, (job, cond, case_seed, case_slug) in enumerate(schedule, 1):
                idx_out, ep_dict = _run_one(done_idx, job, cond, case_seed, case_slug)
                results_by_idx[idx_out] = ep_dict
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [
                    pool.submit(_run_one, done_idx, job, cond, case_seed, case_slug)
                    for done_idx, (job, cond, case_seed, case_slug) in enumerate(schedule, 1)
                ]
                for fut in as_completed(futures):
                    idx_out, ep_dict = fut.result()
                    results_by_idx[idx_out] = ep_dict

        all_results = [results_by_idx[i] for i in range(1, total + 1)]

        atomic_write_json(
            run_dir / "batch_results.json",
            {"configuration": config_payload, "episodes": all_results},
        )
    return all_results


def make_habitat_env_factory(
    *,
    habitat_python: Path,
    worker_script: Path,
    budget: int,
    allow_pitch: bool = False,
) -> Callable[[EpisodeJob, ConditionName, Path], EmbodiedEnv]:
    def factory(job: EpisodeJob, _cond: ConditionName, frames_dir: Path) -> EmbodiedEnv:
        if job.scene_glb is None:
            raise ValueError(f"EpisodeJob {job.question_id} has no scene_glb path")
        return HabitatSubprocessEnv(
            scene_glb=job.scene_glb,
            run_dir=frames_dir,
            start_pose=job.start_pose,
            habitat_python=habitat_python,
            worker_script=worker_script,
            budget=budget,
            allow_pitch=allow_pitch,
        )

    return factory
