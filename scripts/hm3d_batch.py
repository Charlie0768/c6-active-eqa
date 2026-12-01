"""Run a resumable B0/B1/B2 comparison with optional B3 on development starts."""
import argparse
import fcntl
import json
import math
import random
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

from habitat_paired_pilot import BUDGET, RECOVERY_CONTROLS, normalize_batch_prediction
from hm3d_memory import PROTOCOL, ObservationMemory
from hm3d_reader_probe import make_batch_answer_prompt
from hm3d_trajectory_pilot import START_KEYS, load_trace
from run_b0 import sha256_file
from run_b1_random import select_frame_steps
from run_b2_habitat import explore, habitat_worker, infer, read_step, send_action

CONDITIONS = ("B0", "B1", "B2")
POSE_KEYS = ("position_xyz", "rotation_wxyz")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_jobs(plan_file, requested):
    plan = json.loads(plan_file.read_text())
    dev = [row for row in plan["questions"] if (row["split"], row["selection"]) == ("development", "primary")]
    if missing := set(requested).difference(row["question_id"] for row in dev):
        raise ValueError(f"Expected registered development question IDs: {', '.join(sorted(missing))}")
    scenes = {row["scene_id"]: row for row in plan["scenes"] if row["split"] == "development"}
    verified = {}
    jobs = []
    for row in dev:
        if requested and row["question_id"] not in requested:
            continue
        scene_id = row["scene_id"]
        if scene_id not in verified:
            scene = scenes[scene_id]
            asset = Path(scene["basis_glb"]).resolve(strict=True)
            mesh = Path(scene["navmesh"]).resolve(strict=True)
            if mesh != asset.with_suffix(".navmesh"):
                raise ValueError(f"Unexpected navigation mesh location for {scene_id}")
            for path, key in ((asset, "basis_glb_sha256"), (mesh, "navmesh_sha256")):
                if sha256_file(path) != scene[key]:
                    raise ValueError(f"Asset hash mismatch: {path}")
            verified[scene_id] = asset
        pose = plan["start_poses"][row["start_id"]]
        if pose["scene_id"] != scene_id:
            raise ValueError(f"Pose belongs to a different scene: {row['question_id']}")
        jobs.append((row, verified[scene_id], {key: pose[key] for key in POSE_KEYS}))
    if not jobs:
        raise ValueError("Expected at least one development question")
    return jobs


def matched_traces(attempt, pose, conditions):
    traces = {group: load_trace(attempt / group.lower()) for group in conditions[1:]}
    first = traces["B1"][0]["frames"][0]
    for group in conditions[2:]:
        if any(first[key] != traces[group][0]["frames"][0][key] for key in START_KEYS):
            raise ValueError(f"B1 and {group} differ in initial pose or RGB")
    if math.dist(first["position"], pose["position_xyz"]) > 1e-5:
        raise ValueError("Rendered position differs from the registered start")
    rotation = first["rotation_wxyz"]
    expected = pose["rotation_wxyz"]
    if min(math.dist(rotation, expected), math.dist(rotation, [-v for v in expected])) > 1e-5:
        raise ValueError("Rendered rotation differs from the registered start")
    return traces


def run_case(case_dir, row, scene, pose, predict, seed, conditions, *, initial_rgb=None):
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=case_dir))
    pose_path = attempt / "start-pose.json"
    write_json(pose_path, pose)

    started = time.perf_counter()
    sequence = random.Random(seed).choices(tuple(RECOVERY_CONTROLS), k=BUDGET)
    with habitat_worker(scene, attempt / "b1", start_pose=pose_path, initial_rgb=initial_rgb) as worker:
        first = read_step(worker)
        if first["step"] != 0 or sha256_file(Path(first["image"])) != first["sha256"]:
            raise ValueError("Invalid B1 start frame")
        for step, action in enumerate(sequence, 1):
            send_action(worker, action, step)
    navigation_s = {"B0": 0, "B1": time.perf_counter() - started}

    memory = ObservationMemory() if "B3" in conditions else None
    for group in conditions[2:]:
        started = time.perf_counter()
        trajectory = attempt / group.lower()
        with habitat_worker(scene, trajectory, start_pose=pose_path, initial_rgb=first["image"]) as worker:
            explore(worker, trajectory, row["question"], predict, memory=memory if group == "B3" else None)
        navigation_s[group] = time.perf_counter() - started

    traces = matched_traces(attempt, pose, conditions)
    predictions = []
    for condition in conditions:
        group = "B1" if condition == "B0" else condition
        source = group.lower()
        trace, digest = traces[group]
        used = 0 if condition == "B0" else BUDGET
        steps = select_frame_steps(used)
        frames = [trace["frames"][step] for step in steps]
        images = [attempt / source / frame["image"] for frame in frames]
        prompt = make_batch_answer_prompt(row["question"], len(images))
        memory_fields = {}
        if condition == "B3":
            notes = memory.for_answer(frames)
            memory_fields["answer_memory"] = notes
            memory_fields["decisions_sha256"] = sha256_file(attempt / source / "decisions.json")
            if notes:
                numbered = [{"frame": note["frame"], "observation": note["note"]} for note in notes]
                prompt += (" Earlier visual notes for the supplied photos. Verify them in the photos: "
                           + json.dumps(numbered, ensure_ascii=False))
        started = time.perf_counter()
        raw, peak = predict(prompt, images)
        answer_s = time.perf_counter() - started
        answer, index, valid, normalization = normalize_batch_prediction(raw, len(images))
        predictions.append(dict(
            condition=condition, question_id=row["question_id"], question=row["question"],
            trace_dir=str(Path(attempt.name) / source), trace_sha256=digest, actions_used=used,
            selected_steps=steps, selected_images=[path.name for path in images],
            selected_hashes=[frame["sha256"] for frame in frames], prompt=prompt,
            raw=raw, answer=answer, answer_frame=index, valid_answer_json=valid,
            raw_valid_answer_json=valid and normalization is None, normalization=normalization,
            cited_step=steps[index - 1] if valid and index else None,
            answer_s=round(answer_s, 3), navigation_s=round(navigation_s[condition], 3), answer_peak_gb=peak,
            collisions=sum(frame["collided"] is True for frame in trace["frames"][:used + 1]),
            **memory_fields,
        ))

    pending = attempt / "completed.json"
    write_json(pending, dict(question_id=row["question_id"], start_id=row["start_id"],
                             attempt=attempt.name, initial_rgb_sha256=first["sha256"], rows=predictions))
    pending.replace(case_dir / "result.json")


def read_completed(case_dir, row, pose, conditions):
    report = json.loads((case_dir / "result.json").read_text())
    if (report["question_id"], report["start_id"]) != (row["question_id"], row["start_id"]):
        raise ValueError(f"Saved result belongs to a different episode: {case_dir.name}")
    attempt = case_dir / report["attempt"]
    traces = matched_traces(attempt, pose, conditions)
    if traces["B1"][0]["frames"][0]["sha256"] != report["initial_rgb_sha256"]:
        raise ValueError(f"Saved result refers to a different initial frame: {case_dir.name}")
    if [prediction["condition"] for prediction in report["rows"]] != list(conditions):
        raise ValueError(f"Saved result does not contain the configured groups: {case_dir.name}")
    for condition, prediction in zip(conditions, report["rows"]):
        _, digest = traces["B1" if condition == "B0" else condition]
        if prediction["question_id"] != row["question_id"] or prediction["trace_sha256"] != digest:
            raise ValueError(f"Saved answer refers to a different trace: {case_dir.name}")
        if condition == "B3" and prediction["decisions_sha256"] != sha256_file(attempt / "b3" / "decisions.json"):
            raise ValueError(f"Saved B3 memory decisions differ: {case_dir.name}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("data/hm3d_episode_plan.json"))
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-2b-instruct-4bit"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--question-id", action="append", default=[])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--include-b3", action="store_true", help="Include the visual memory condition")
    args = parser.parse_args()

    conditions = (*CONDITIONS, "B3") if args.include_b3 else CONDITIONS
    jobs = load_jobs(args.plan, args.question_id)
    model_path = args.model.resolve(strict=True)
    code = Path(__file__).parent
    config = dict(manifest_sha256=sha256_file(args.plan), seed=args.seed, answer_protocol="hm3d-answer-v2",
                  conditions=list(conditions), memory_protocol=PROTOCOL if args.include_b3 else None,
                  question_ids=[row["question_id"] for row, _, _ in jobs],
                  budget=BUDGET, controls={key: list(value) for key, value in RECOVERY_CONTROLS.items()},
                  mlx_vlm_version=version("mlx-vlm"),
                  model_hashes={name: sha256_file(model_path / name)
                                for name in ("model.safetensors", "config.json", "tokenizer.json")},
                  code_hashes={name: sha256_file(code / name) for name in (
                      "hm3d_batch.py", "habitat_step_worker.py", "habitat_smoke.py", "habitat_paired_pilot.py",
                      "hm3d_memory.py", "hm3d_reader_probe.py", "hm3d_trajectory_pilot.py", "run_b1_random.py",
                      "run_b2_habitat.py")})
    args.run.mkdir(parents=True, exist_ok=True)
    run = args.run.resolve()
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = run / "batch-config.json"
        if settings.exists():
            if json.loads(settings.read_text()) != config:
                raise ValueError("Batch inputs differ from the saved run configuration")
        else:
            pending = run / ".batch-config.tmp"
            write_json(pending, config)
            pending.replace(settings)

        model = None
        reports = []
        for row, scene, pose in jobs:
            qid = row["question_id"]
            case = run / qid
            case.mkdir(exist_ok=True)
            if (case / "result.json").exists():
                print(f"Skipping completed {qid}", flush=True)
            else:
                if model is None:
                    from mlx_vlm import load
                    from mlx_vlm.utils import load_config

                    model, processor = load(str(model_path))
                    model_config = load_config(str(model_path))
                print(f"Running {qid}", flush=True)

                def predict(prompt, images):
                    return infer(model, processor, model_config, prompt, images)

                run_case(case, row, scene, pose, predict, args.seed, conditions)
            reports.append(read_completed(case, row, pose, conditions))
        pending = run / ".batch-results.tmp"
        write_json(pending, {"configuration": config, "episodes": reports})
        pending.replace(run / "batch-results.json")
        print(f"Completed {len(reports)} paired development episodes", flush=True)


if __name__ == "__main__":
    main()
