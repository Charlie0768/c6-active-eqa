"""Replay matched Habitat trajectories with one reader and score separately annotated evidence."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

from habitat_paired_pilot import BUDGET, normalize_prediction
from hm3d_reader_probe import make_variable_count_answer_prompt
from run_b0 import sha256_file
from run_b1_random import select_frame_steps
from run_b2_habitat import infer

START_KEYS = ("position", "rotation_wxyz", "sha256")


def load_trace(run):
    path = run / "trace.json"
    trace = json.loads(path.read_text())
    frames = trace["frames"]
    if (trace["budget"] != BUDGET or trace["actions_used"] != BUDGET
            or [frame["step"] for frame in frames] != list(range(BUDGET + 1))):
        raise ValueError(f"Expected a complete {BUDGET}-action trajectory in {run}")
    for frame in frames:
        if sha256_file(run / frame["image"]) != frame["sha256"]:
            raise ValueError(f"Frame hash mismatch in {run} at step {frame['step']}")
    return trace, sha256_file(path)


def prepare_jobs(args, weights_hash, mlx_version):
    random, random_digest = load_trace(args.b1)
    if random.get("policy") != "matched_uniform":
        raise ValueError("B1 must use the matched uniform random policy")
    scene_id = random["scene"].removesuffix(".basis.glb")
    bank = {row["question_id"]: row["question"] for row in json.loads(args.questions.read_text())["questions"]
            if row["episode_history"].rsplit("-", 1)[-1] == scene_id}
    jobs = []
    seen = set()
    for run in args.b2:
        guided, guided_digest = load_trace(run)
        result = json.loads((run / "result.json").read_text())
        qid = result["question_id"]
        if qid in seen or qid not in bank or result["question"] != bank[qid]:
            raise ValueError(f"Unexpected or duplicate OpenEQA question in {run}")
        if any(guided[key] != random[key] for key in ("scene", "start_seed", "controls", "budget")):
            raise ValueError(f"Scene, start seed, controls or budget differs in {run}")
        if any(guided["frames"][0][key] != random["frames"][0][key] for key in START_KEYS):
            raise ValueError(f"Initial pose or RGB differs in {run}")
        if (result["trace_sha256"] != guided_digest or result["mlx_vlm_version"] != mlx_version
                or result["model_weights_sha256"] != weights_hash or result["navigation_policy"] != "v2"
                or result["actions_used"] != BUDGET or result["scene"] != random["scene"]):
            raise ValueError(f"Unexpected B2 trajectory, model or policy in {run}")
        seen.add(qid)
        for condition, source, digest, trace, used in (
            ("B0", args.b1, random_digest, random, 0),
            ("B1", args.b1, random_digest, random, BUDGET),
            ("B2", run, guided_digest, guided, BUDGET),
        ):
            steps = select_frame_steps(used)
            images = [trace["frames"][step] for step in steps]
            jobs.append({
                "question_id": qid, "question": bank[qid], "condition": condition, "actions_used": used,
                "trace_dir": str(source), "trace_sha256": digest, "selected_steps": steps,
                "selected_images": [image["image"] for image in images],
                "selected_hashes": [image["sha256"] for image in images],
            })
    return random, jobs


def answer(args):
    mlx_version = version("mlx-vlm")
    weights_hash = sha256_file(args.model / "model.safetensors")
    random, jobs = prepare_jobs(args, weights_hash, mlx_version)

    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    model_path = str(args.model.resolve())
    model, processor = load(model_path)
    config = load_config(model_path)
    rows = []
    for job in jobs:
        paths = [Path(job["trace_dir"]) / name for name in job["selected_images"]]
        prompt = make_variable_count_answer_prompt(job["question"])
        raw, _ = infer(model, processor, config, prompt, paths)
        prediction, frame, valid = normalize_prediction(raw, len(paths))
        rows.append({**job, "prompt": prompt, "raw": raw, "answer": prediction,
                     "valid_answer_json": valid, "cited_step": job["selected_steps"][frame - 1] if valid and frame else None})
    write_report(args.output, {
        "scene": random["scene"], "controls": random["controls"], "start_seed": random["start_seed"],
        "action_seed": random["action_seed"], "model_weights_sha256": weights_hash,
        "mlx_vlm_version": mlx_version, "rows": rows,
    })


def score_row(prediction, annotation):
    if prediction["trace_sha256"] != annotation["trace_sha256"] or prediction["raw"] != annotation["raw"]:
        raise ValueError("The annotation is for a different trace or answer")
    groups = annotation["sufficient_frame_groups"]
    if (any(not group or any(type(step) is not int or not 0 <= step <= prediction["actions_used"] for step in group)
            for group in groups) or type(annotation["answer_correct"]) is not bool):
        raise ValueError("Invalid evidence steps or answer correctness annotation")
    selected = set(prediction["selected_steps"])
    supported = prediction["valid_answer_json"] and [prediction["cited_step"]] in groups
    return {**prediction, "sufficient_frame_groups": groups, "answer_correct": annotation["answer_correct"],
            "note": annotation["note"],
            "trajectory_has_evidence": bool(groups),
            "selected_frames_have_evidence": any(set(group) <= selected for group in groups),
            "citation_has_evidence": supported,
            "answer_correct_and_grounded": annotation["answer_correct"] and supported}


def score(args):
    report = json.loads(args.predictions.read_text())
    annotations = json.loads(args.annotations.read_text())
    key = lambda row: (row["question_id"], row["condition"])
    by_key = {key(row): row for row in annotations}
    if len(by_key) != len(annotations) or set(by_key) != {key(row) for row in report["rows"]}:
        raise ValueError("Require exactly one annotation for every question and condition")
    write_report(args.output, {**report, "rows": [score_row(row, by_key[key(row)]) for row in report["rows"]]})


def write_report(path, report):
    with path.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    replay = modes.add_parser("answer")
    replay.add_argument("--b1", required=True, type=Path)
    replay.add_argument("--b2", required=True, nargs="+", type=Path)
    replay.add_argument("--model", type=Path, default=Path("models/qwen3-vl-2b-instruct-4bit"))
    replay.add_argument("--questions", type=Path, default=Path("data/local_hm3d_dev_inventory.json"))
    replay.set_defaults(run=answer)
    grading = modes.add_parser("score")
    grading.add_argument("--predictions", required=True, type=Path)
    grading.add_argument("--annotations", required=True, type=Path)
    grading.set_defaults(run=score)
    for mode in (replay, grading):
        mode.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    args.run(args)


if __name__ == "__main__":
    main()
