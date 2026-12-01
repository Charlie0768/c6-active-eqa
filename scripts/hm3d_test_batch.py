"""Preflight or run the frozen 59-question HM3D test release with B0 through B3."""
import argparse
import fcntl
import json
import math
import subprocess
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from habitat_paired_pilot import BUDGET, RECOVERY_CONTROLS
from hm3d_batch import POSE_KEYS, read_completed, run_case, write_json
from hm3d_memory import PROTOCOL
from hm3d_score import unique_index
from run_b0 import sha256_file
from run_b2_habitat import infer

RELEASE_HASH = "41ad6b6a0c487251dcf3f313271c3fd379af42bcfbe0c42e2010ab99389f2555"
CONDITIONS = ("B0", "B1", "B2", "B3")
SEED = 17


def load_frozen(manifest, plan_path):
    if sha256_file(manifest) != RELEASE_HASH:
        raise ValueError("Manifest does not match the frozen hm3d-test-v1 SHA-256")
    release = json.loads(manifest.read_text())
    if sha256_file(plan_path) != release["episode_plan_sha256"]:
        raise ValueError("Episode plan does not match the frozen source hash")
    plan = json.loads(plan_path.read_text())
    if (release["questions_sha256"] != plan["sources"]["questions_sha256"]
            or release["active_action_budget"] != BUDGET
            or release["move_ahead_m"] != RECOVERY_CONTROLS["MoveAhead"][1]
            or release["turn_degrees"] != RECOVERY_CONTROLS["RotateLeft"][1]
            or release["turn_degrees"] != RECOVERY_CONTROLS["RotateRight"][1]):
        raise ValueError("Frozen questionnaire or action protocol differs from the batch")

    planned_scenes = unique_index(plan["scenes"], ("scene_id",))
    assets = {}
    for scene_id, frozen in release["scenes"].items():
        planned = planned_scenes[(scene_id,)]
        if planned["split"] != "test" or any(planned[key] != value for key, value in frozen.items()):
            raise ValueError(f"Scene differs from the test split or plan: {scene_id}")
        glb, mesh = (Path(frozen[key]).resolve(strict=True) for key in ("basis_glb", "navmesh"))
        if (mesh != glb.with_suffix(".navmesh") or sha256_file(glb) != frozen["basis_glb_sha256"]
                or sha256_file(mesh) != frozen["navmesh_sha256"]):
            raise ValueError(f"Scene or navigation mesh hash mismatch: {scene_id}")
        assets[scene_id] = glb

    planned_questions = unique_index(plan["questions"], ("question_id",))
    frozen_episodes = unique_index(release["episodes"], ("question_id",))
    replaced = release["primary_to_reserve"]
    omitted = set(release["omitted_without_replacement"])
    primaries = {qid for (qid,), row in planned_questions.items()
                 if (row["split"], row["selection"]) == ("test", "primary")}
    expected = (primaries - (set(replaced) | omitted)) | set(replaced.values())
    if (not (set(replaced) | omitted) <= primaries or set(replaced) & omitted
            or set(frozen_episodes) != {(qid,) for qid in expected}
            or len(frozen_episodes) != release["question_count"]):
        raise ValueError("Unexpected test membership or replacement mapping")
    for primary_id, reserve_id in replaced.items():
        primary = planned_questions[(primary_id,)]
        reserve = planned_questions[(reserve_id,)]
        if (reserve["split"], reserve["selection"], reserve["scene_id"]) != ("test", "reserve", primary["scene_id"]):
            raise ValueError(f"Replacement belongs to a different scene or split: {reserve_id}")

    starts = release["start_poses"]
    if ({row["start_id"] for row in frozen_episodes.values()} != set(starts)
            or {pose["scene_id"] for pose in starts.values()} != set(assets)):
        raise ValueError("Frozen starts or scenes do not match the episode roster")
    for start_id, frozen in starts.items():
        planned = plan["start_poses"][start_id]
        if any(planned[key] != value for key, value in frozen.items()):
            raise ValueError(f"Pose differs from the frozen episode plan: {start_id}")
        position, rotation = (frozen[key] for key in POSE_KEYS)
        if (len(position) != 3 or len(rotation) != 4 or not all(map(math.isfinite, position + rotation))
                or abs(math.hypot(*rotation) - 1) > 1e-5):
            raise ValueError(f"Invalid frozen position or rotation: {start_id}")

    jobs = []
    for (qid,), frozen in frozen_episodes.items():
        planned = planned_questions[(qid,)]
        row = {key: frozen[key] for key in ("question_id", "question", "scene_id", "start_id")}
        pose = starts[row["start_id"]]
        if (planned["split"] != "test" or any(planned[key] != value for key, value in row.items())
                or pose["scene_id"] != row["scene_id"]):
            raise ValueError(f"Episode, question or start differs from the test plan: {qid}")
        jobs.append((row, assets[row["scene_id"]], pose))
    return release, jobs


def make_config(release, jobs, model_path, habitat_python):
    code = Path(__file__).resolve().parent
    installed = subprocess.check_output([str(habitat_python), "-c", "from importlib.metadata import version; "
                                         "print(version('habitat-sim'))"], text=True).strip()
    if installed != release["habitat_sim_version"]:
        raise ValueError(f"Frozen release requires Habitat-Sim {release['habitat_sim_version']}, found {installed}")
    return dict(
        release=release["release"], split=release["split"], manifest_sha256=RELEASE_HASH,
        episode_plan_sha256=release["episode_plan_sha256"], questions_sha256=release["questions_sha256"],
        question_ids=[row["question_id"] for row, _, _ in jobs],
        conditions=list(CONDITIONS), seed=SEED, budget=BUDGET,
        controls={key: list(value) for key, value in RECOVERY_CONTROLS.items()},
        answer_protocol="hm3d-answer-v2", memory_protocol=PROTOCOL, frame_selection="uniform",
        habitat_sim_version=installed, camera_size_wh=release["camera_size_wh"],
        camera_height_m=release["camera_height_m"], mlx_vlm_version=version("mlx-vlm"),
        model_hashes={name: sha256_file(model_path / name)
                      for name in ("model.safetensors", "config.json", "tokenizer.json")},
        code_hashes={name: sha256_file(code / name) for name in (
            "hm3d_test_batch.py", "hm3d_batch.py", "habitat_step_worker.py", "habitat_smoke.py",
            "habitat_paired_pilot.py", "hm3d_memory.py", "hm3d_reader_probe.py", "hm3d_trajectory_pilot.py",
            "run_b0.py", "run_b1_random.py", "run_b2_habitat.py")},
    )


def load_frozen_frames(directory, starts):
    frames = {}
    for start_id, pose in starts.items():
        path = (directory / f"{start_id}.png").resolve(strict=True)
        if sha256_file(path) != pose["initial_rgb_sha256"]:
            raise ValueError(f"Archived RGB does not match the frozen hash: {start_id}")
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (960, 540):
                raise ValueError(f"Invalid archived RGB dimensions or mode: {start_id}")
        frames[start_id] = path
    return frames


def execute(run, config, jobs, model_path, *, frozen_frames=None):
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = run / "batch-config.json"
        if settings.exists():
            if json.loads(settings.read_text()) != config:
                raise ValueError("Saved formal run uses different inputs or code")
        else:
            pending = run / ".batch-config.tmp"
            write_json(pending, config)
            pending.replace(settings)
        model = processor = model_config = None
        results = []
        for row, scene, frozen in jobs:
            qid = row["question_id"]
            case = run / qid
            case.mkdir(exist_ok=True)
            pose = {key: frozen[key] for key in POSE_KEYS}
            start_checked = False

            def predict(prompt, images):
                nonlocal model, processor, model_config, start_checked
                if not start_checked:
                    # B2's first call uses the common step-zero image rendered in B1.
                    if (len(images) != 1 or images[0].name != "step-00.png"
                            or sha256_file(images[0]) != frozen["initial_rgb_sha256"]):
                        raise ValueError(f"First model input differs from the frozen RGB: {qid}")
                    start_checked = True
                if model is None:
                    from mlx_vlm import load
                    from mlx_vlm.utils import load_config

                    model, processor = load(str(model_path))
                    model_config = load_config(str(model_path))
                return infer(model, processor, model_config, prompt, images)

            if (case / "result.json").exists():
                print(f"Skipping completed {qid}", flush=True)
            else:
                print(f"Running {qid}", flush=True)
                if frozen_frames is None:
                    run_case(case, row, scene, pose, predict, SEED, CONDITIONS)
                else:
                    run_case(case, row, scene, pose, predict, SEED, CONDITIONS,
                             initial_rgb=frozen_frames[row["start_id"]])
            report = read_completed(case, row, pose, CONDITIONS)
            if report["initial_rgb_sha256"] != frozen["initial_rgb_sha256"]:
                raise ValueError(f"Saved start does not match the frozen RGB: {qid}")
            results.append(report)
        pending = run / ".batch-results.tmp"
        write_json(pending, {"configuration": config, "episodes": results})
        pending.replace(run / "batch-results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "run"))
    parser.add_argument("--manifest", type=Path, default=Path("data/hm3d_test_v1.json"))
    parser.add_argument("--plan", type=Path, default=Path("data/hm3d_episode_plan.json"))
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-2b-instruct-4bit"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-start", help="Render the selected frozen start twice during preflight")
    parser.add_argument("--frozen-rgb-dir", type=Path, help="Use archived start_id.png files matching the frozen hashes")
    args = parser.parse_args()
    if args.mode == "run" and args.verify_start:
        parser.error("--verify-start is for preflight")

    release, jobs = load_frozen(args.manifest, args.plan)
    model_path = args.model.resolve(strict=True)
    habitat_python = Path("runs/habitat-env/bin/python").resolve(strict=True)
    config = make_config(release, jobs, model_path, habitat_python)
    first_frames = None
    if args.frozen_rgb_dir is not None:
        first_frames = load_frozen_frames(args.frozen_rgb_dir, release["start_poses"])
        config["initial_rgb_policy"] = "archived_frozen_png"
    if args.mode == "run":
        execute(args.output.resolve(), config, jobs, model_path, frozen_frames=first_frames)
        return
    if args.verify_start and args.verify_start not in release["start_poses"]:
        parser.error("Unknown frozen start ID")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"configuration": config, "questions": len(jobs), "scenes": len(release["scenes"]),
              "starts": len(release["start_poses"]), "verified_start": None}
    if args.verify_start:
        pose = release["start_poses"][args.verify_start]
        scene = next(scene for row, scene, _ in jobs if row["start_id"] == args.verify_start)
        path = args.output / "verified-start-pose.json"
        write_json(path, pose)
        rendered = args.output / "verified-start"
        subprocess.run([str(habitat_python), str(Path(__file__).with_name("hm3d_test_start.py")),
                        "--scene", str(scene), "--pose", str(path), "--output", str(rendered)], check=True)
        report["verified_start"] = {"start_id": args.verify_start, "scene_id": pose["scene_id"],
                                    "initial_rgb_sha256": pose["initial_rgb_sha256"], "renders": 2}
    write_json(args.output / "preflight.json", report)
    print(f"Preflight verified {report['questions']} questions, {report['scenes']} scenes, {report['starts']} starts")


if __name__ == "__main__":
    main()
