"""Resumable Linux/CUDA development experiments for the C6 workstation."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import random
import tempfile
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import median

from habitat_paired_pilot import BUDGET, RECOVERY_CONTROLS, decode_prediction, normalize_batch_prediction
from hm3d_batch import load_jobs, write_json
from hm3d_reader_probe import make_batch_answer_prompt
from hm3d_score import judge_answer
from hm3d_trajectory_pilot import load_trace
from run_b0 import sha256_file
from run_b1_random import select_frame_steps
from run_b2_habitat import habitat_worker, read_step, send_action

READER = Path("runs/2026-11-29-hm3d-reader")
REACHABILITY = Path("runs/2026-11-30-hm3d-dev-reachability/replay")
REPLAY = Path("runs/hm3d-b3-final-20261130")
PLAN = Path("data/hm3d_episode_plan.json")


def read_json(path):
    return json.loads(path.read_text())


def reader_jobs(plan):
    jobs = {}
    for row in read_json(READER / "results.json")["rows"]:
        if row["prompt_variant"] != "numbered" or row["condition"] != "with_evidence":
            continue
        slot = row["expected_frame"] - 1
        jobs[row["question_id"]] = (row["question"], {
            "evidence": (READER / "views" / row["image_names"][slot], row["image_hashes"][slot]),
            "no_evidence": (READER / "views" / row["image_names"][(slot + 1) % 4],
                            row["image_hashes"][(slot + 1) % 4]),
        })
    for row in read_json(plan)["questions"]:
        route = row.get("offline_evidence_route")
        if row["split"] != "development" or not route or "evidence_rgb_sha256" not in route:
            continue
        root = REACHABILITY / row["question_id"]
        first = read_json(root / "trace.json")[0]
        jobs[row["question_id"]] = (row["question"], {
            "evidence": (root / f"step-{route['evidence_step']:02d}.png", route["evidence_rgb_sha256"]),
            "start_control": (root / first["image"], first["sha256"]),
        })
    for _, inputs in jobs.values():
        for image, digest in inputs.values():
            if sha256_file(image) != digest:
                raise ValueError(f"Reader image hash mismatch: {image}")
    return jobs


def replay_jobs():
    audits = {(row["question_id"], row["condition"]): row
              for row in read_json(Path("data/hm3d_b3_development_evidence.json"))}
    jobs = {}
    for episode in read_json(REPLAY / "batch-results.json")["episodes"]:
        qid = episode["question_id"]
        jobs[qid] = []
        for row in episode["rows"]:
            if row["condition"] == "B0":
                continue
            directory = REPLAY / qid / row["trace_dir"]
            trace, digest = load_trace(directory)
            audit = audits[qid, row["condition"]]
            if digest != row["trace_sha256"] or digest != audit["trace_sha256"]:
                raise ValueError(f"Replay does not match the reviewed trace: {directory}")
            jobs[qid].append((row, directory, trace["frames"], audit["sufficient_frame_groups"]))
    return jobs


def load_cuda(model_dir):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A visible CUDA GPU with BF16 support is required")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()

    @torch.inference_mode()
    def predict(prompt, paths):
        if not paths:
            raise ValueError("Expected at least one image")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        content = [{"type": "image", "image": str(Path(path).resolve())} for path in paths]
        content.append({"type": "text", "text": prompt})
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to("cuda:0")
        output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        raw = processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        torch.cuda.synchronize()
        return {"prompt": prompt, "raw": raw, "elapsed_s": round(time.perf_counter() - started, 3),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3)}

    return predict


def answer(predict, question, paths, steps, **extra):
    paths = [Path(path) for path in paths]
    attempt = predict(make_batch_answer_prompt(question, len(paths)), paths)
    text, number, valid, _ = normalize_batch_prediction(attempt["raw"], len(paths))
    return {**attempt, **extra, "question": question, "answer": text, "valid_answer_json": valid,
            "selected_steps": steps, "images": [os.path.relpath(path) for path in paths],
            "image_hashes": [sha256_file(path) for path in paths],
            "cited_step": steps[number - 1] if valid and number else None}


def rank_frames(predict, question, frames, paths, hints=()):
    """Score every distinct observed image in groups of four; return original step indices."""
    scores, calls = {}, []
    first_seen = {}
    for step, frame in enumerate(frames):
        first_seen.setdefault(frame["sha256"], step)
    distinct = list(first_seen.values())
    for offset in range(0, len(distinct), 4):
        batch = distinct[offset:offset + 4]
        call = predict(
            f"Question: {question}\nFor each of these {len(batch)} photos in order, rate evidence: "
            "0 unrelated, 1 useful context, 2 sufficient to answer. "
            'Return only JSON with a "scores" array of integers, e.g. {"scores":[0,2]}.',
            [paths[step] for step in batch],
        )
        parsed = decode_prediction(call["raw"])
        ratings = parsed.get("scores") if isinstance(parsed, dict) else None
        valid = (isinstance(ratings, list) and len(ratings) == len(batch)
                 and all(type(score) is int and 0 <= score <= 2 for score in ratings))
        scores.update(zip(batch, ratings if valid else [0] * len(batch)))
        calls.append({**call, "steps": batch, "valid": valid})
    hint_steps = {first_seen[frames[step]["sha256"]] for step in hints}
    anchors = set(select_frame_steps(len(frames) - 1, 8))
    ordered = sorted(distinct, key=lambda step: (-scores[step], step not in hint_steps,
                                                 step not in anchors, step))
    ordered.extend(step for step in range(len(frames)) if step not in scores)
    return ordered, calls


def run_replay(predict, job, frame_limit):
    rows = []
    for row, directory, frames, evidence in job:
        paths = [directory / frame["image"] for frame in frames]
        question = row["question"]
        ranking, calls = rank_frames(predict, question, frames, paths)
        conditions = {"fixed4": row["selected_steps"], "ranked4": sorted(ranking[:4])}
        if frame_limit >= 8:
            conditions["ranked8"] = sorted(ranking[:8])
        if frame_limit == 21:
            conditions["all21"] = list(range(len(frames)))
        for name, steps in conditions.items():
            citation = answer(predict, question, [paths[step] for step in steps], steps,
                              condition=f"{row['condition']}/{name}", ranking_calls=calls,
                              selected_support=any(set(group) <= set(steps) for group in evidence))
            citation["cited_support"] = [citation["cited_step"]] in evidence
            rows.append(citation)
    return rows


def guided_moves(worker, observations, question, predict, use_memory):
    decisions, notes = [], []
    while len(observations) <= BUDGET:
        current = observations[-1]
        images = observations if len(observations) == 4 else [current]
        context = ("Photos show start, left, back, and right in order; the current camera is the last photo. "
                   if len(images) == 4 else "The photo shows the current camera view. ")
        prompt = (
            f"Find visual evidence for: {question}\n{context}"
            f"{BUDGET - current['step']} actions left. Last action collided: {bool(current['collided'])}. "
            'Return JSON with "action" (MoveAhead, RotateLeft, or RotateRight), "count" (1 to 3), '
            '"observation" (one short visible detail in the last photo, or empty), '
            'and "relevant" (true if this detail directly relates to the question). '
            "Use turns to face useful directions and avoid returning to the same view."
        )
        if use_memory:
            prompt += "\nEarlier observations: " + json.dumps(notes, ensure_ascii=False)
        call = predict(prompt, [image["image"] for image in images])
        parsed = decode_prediction(call["raw"])
        parsed = parsed if isinstance(parsed, dict) else {}
        action = parsed.get("action")
        count = parsed.get("count")
        if action not in tuple(RECOVERY_CONTROLS) or (current["collided"] and action == "MoveAhead"):
            action, count = "RotateRight", 1
        count = count if type(count) is int and 1 <= count <= 3 else 1
        detail = parsed.get("observation")
        if use_memory and isinstance(detail, str) and detail.strip():
            notes.append({"step": current["step"], "sha256": current["sha256"], "note": detail.strip()[:160],
                          "relevant": parsed.get("relevant") is True})
            # Keep relevant observations first, then the most recent ones.
            notes.sort(key=lambda note: (note["relevant"], note["step"]), reverse=True)
            del notes[6:]
        executed = []
        for _ in range(min(count, BUDGET - current["step"])):
            next_image = send_action(worker, action, len(observations))
            observations.append(next_image)
            executed.append(action)
            if next_image["collided"]:
                break
        decisions.append({**call, "view_steps": [img["step"] for img in images],
                          "executed": executed, "notes_after": notes.copy()})
    return decisions, [note["step"] for note in notes if note["relevant"]]


def run_navigation(predict, job, case, final_frames):
    row, scene, pose = job
    question = row["question"]
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=case))
    pose_path = attempt / "start-pose.json"
    write_json(pose_path, pose)
    initial, rows = None, []
    for group in ("B1", "scan", "B2", "B3"):
        print(f"{row['question_id']} {group}", flush=True)
        started = time.perf_counter()
        directory = attempt / group
        budget = 3 if group == "scan" else BUDGET
        with habitat_worker(scene, directory, start_pose=pose_path, initial_rgb=initial, budget=budget) as worker:
            observed = [read_step(worker)]
            if initial is None:
                initial = Path(observed[0]["image"])
            moves = (random.Random(17).choices(tuple(RECOVERY_CONTROLS), k=BUDGET)
                     if group == "B1" else ["RotateLeft"] * 3)
            for step, action in enumerate(moves, 1):
                observed.append(send_action(worker, action, step))
            decisions, hints = (guided_moves(worker, observed, question, predict, group == "B3")
                                if group in ("B2", "B3") else ([], []))
        navigation_s = round(time.perf_counter() - started, 3)
        paths = [item["image"] for item in observed]
        if len(observed) <= final_frames:
            steps, calls = list(range(len(observed))), []
        else:
            ranking, calls = rank_frames(predict, question, observed, paths, hints)
            steps = sorted(ranking[:final_frames])
        write_json(directory / "decisions.json", decisions)
        rows.append(answer(predict, question, [paths[step] for step in steps], steps, condition=group,
                           trace=os.path.relpath(directory / "trace.json"), ranking_calls=calls,
                           navigation_s=navigation_s,
                           actions=budget, collisions=sum(item["collided"] is True for item in observed),
                           navigation_calls=len(decisions)))
    return rows


def run_reader(predict, job):
    question, inputs = job
    return [answer(predict, question, [image], [0], condition=name)
            for name, (image, _) in inputs.items()]


def export_review(run, references):
    config = read_json(run / "config.json")
    source = {row["question_id"]: row for row in read_json(references)}
    rows = []
    for qid in config["question_ids"]:
        path = run / qid / "result.json"
        if not path.is_file():
            continue
        reference = source[qid]
        labels = [reference["answer"], *reference.get("extra_answers", [])]
        for row in read_json(path):
            correct, status = judge_answer(row, labels, None)
            rows.append({"question_id": qid, "condition": row["condition"], "answer": row["answer"],
                         "reference": labels, "auto_correct": correct, "answer_status": status,
                         "selected_support": row.get("selected_support"), "cited_support": row.get("cited_support"),
                         "cited_step": row["cited_step"], "selected_steps": row["selected_steps"],
                         "images": row["images"], "actions": row.get("actions"),
                         "navigation_calls": row.get("navigation_calls"),
                         "ranking_calls": len(row.get("ranking_calls", [])),
                         "navigation_s": row.get("navigation_s"), "elapsed_s": row["elapsed_s"],
                         "peak_reserved_gib": row["peak_reserved_gib"], "raw": row["raw"],
                         "question": row["question"]})
    if not rows:
        raise ValueError("No completed question found")
    digest = run / "review.csv"
    with digest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for condition in dict.fromkeys(row["condition"] for row in rows):
        group = [row for row in rows if row["condition"] == condition]
        counts = Counter(row["answer_status"] for row in group)
        print(condition, f"n={len(group)}", f"auto_correct={sum(row['auto_correct'] is True for row in group)}",
              dict(counts), f"p50_answer_s={median(row['elapsed_s'] for row in group)}",
              f"max_reserved_gib={max(row['peak_reserved_gib'] for row in group)}", flush=True)
    print(digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reader", "replay", "navigate", "review"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/workstation-qwen3-vl-8b"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--references", type=Path, default=Path("data/raw/route-a/open-eqa-v0.json"))
    parser.add_argument("--max-frames", type=int, choices=(4, 8, 21), default=8)
    parser.add_argument("--question-id", action="append", default=[])
    parser.add_argument("--check-only", action="store_true", help="Check inputs without loading CUDA or writing")
    args = parser.parse_args()
    if args.mode == "review":
        export_review(args.run, args.references)
        return
    if args.mode == "navigate" and args.max_frames == 21:
        parser.error("Use --max-frames 21 only for offline replay")
    if args.mode == "reader":
        jobs = reader_jobs(args.plan)
    elif args.mode == "replay":
        jobs = replay_jobs()
    else:
        jobs = {job[0]["question_id"]: job for job in load_jobs(args.plan, args.question_id)}
    if args.question_id:
        jobs = {key: jobs[key] for key in dict.fromkeys(args.question_id)}
    if not jobs:
        parser.error("No matching questions")
    print(f"{args.mode}: {len(jobs)} questions: {', '.join(jobs)}", flush=True)
    if args.check_only:
        return

    weights = sorted(args.model.glob("*.safetensors"))
    if not weights:
        parser.error(f"No model weights at {args.model}")
    files = sorted(args.model.glob("*.json")) + weights
    code = Path(__file__).parent
    config = {"mode": args.mode, "question_ids": list(jobs), "max_frames": args.max_frames,
              "plan_sha256": sha256_file(args.plan),
              "jobs_sha256": hashlib.sha256(json.dumps(jobs, default=str).encode()).hexdigest(),
              "model": str(args.model), "model_files": {path.name: sha256_file(path) for path in files},
              "torch": version("torch"), "transformers": version("transformers"),
              "code": {path.name: sha256_file(path) for path in sorted(code.glob("*.py"))}}
    args.run.mkdir(exist_ok=True, parents=True)
    with (args.run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = args.run / "config.json"
        if config_path.exists():
            if read_json(config_path) != config:
                raise ValueError("This output directory belongs to a different configuration")
        else:
            write_json(args.run / ".config.tmp", config)
            (args.run / ".config.tmp").replace(config_path)
        predict = None
        for number, (qid, job) in enumerate(jobs.items(), 1):
            case = args.run / qid
            case.mkdir(exist_ok=True)
            target = case / "result.json"
            if target.exists():
                read_json(target)
                print(f"SKIP {number}/{len(jobs)} {qid}", flush=True)
                continue
            print(f"RUN {number}/{len(jobs)} {qid}", flush=True)
            if predict is None:
                predict = load_cuda(args.model)
            if args.mode == "reader":
                rows = run_reader(predict, job)
            elif args.mode == "replay":
                rows = run_replay(predict, job, args.max_frames)
            else:
                rows = run_navigation(predict, job, case, args.max_frames)
            pending = target.with_suffix(".tmp")
            write_json(pending, rows)
            pending.replace(target)
            print(f"DONE {number}/{len(jobs)} {qid}", flush=True)


if __name__ == "__main__":
    main()
