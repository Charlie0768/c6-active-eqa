"""Replay a saved HM3D batch with four frames selected by visual diversity."""
import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from habitat_paired_pilot import normalize_batch_prediction
from hm3d_score import validate_prediction
from hm3d_trajectory_pilot import load_trace
from run_b1_random import select_frame_steps
from run_b2_habitat import infer
from score_answers import file_sha256

SELECTOR = "rgb-thumbnail-maximin-v1"


def select_diverse_steps(images, limit=4):
    """Keep the first frame, then maximize minimum RGB difference to the selected set."""
    if not images or type(limit) is not int or limit < 1:
        raise ValueError("Expected images and a positive frame limit")
    if len(images) <= limit:
        return list(range(len(images)))
    thumbnails = []
    for path in images:
        with Image.open(path) as image:
            thumbnail = image.convert("RGB").resize((16, 16), Image.Resampling.BOX)
            thumbnails.append(thumbnail.tobytes())

    steps = [0]
    remaining = dict.fromkeys(range(1, len(thumbnails)), float("inf"))
    while len(steps) < limit:
        last = thumbnails[steps[-1]]
        for step, nearest in remaining.items():
            difference = sum(abs(old - new) for old, new in zip(last, thumbnails[step]))
            remaining[step] = min(nearest, difference)
        # Steps were inserted in chronological order, so max keeps the earlier tie.
        chosen = max(remaining, key=remaining.__getitem__)
        steps.append(chosen)
        del remaining[chosen]
    return sorted(steps)


def verify_memory_slots(prediction, frames):
    for note in prediction.get("answer_memory", []):
        index = note["frame"]
        if type(index) is not int or not 1 <= index <= len(frames):
            raise ValueError("Saved B3 note has an invalid image number")
        frame = frames[index - 1]
        if (note["step"], note["sha256"]) != (frame["step"], frame["sha256"]):
            raise ValueError("Reselection would move a B3 note's photo. A fixed prompt requires the same note slots.")


def prepare_replay(root, batch):
    jobs = []
    for episode in batch["episodes"]:
        traces = {}
        for prediction in episode["rows"]:
            trajectory = root / episode["question_id"] / prediction["trace_dir"]
            if trajectory not in traces:
                traces[trajectory] = load_trace(trajectory)
            trace, digest = traces[trajectory]
            validate_prediction(prediction, trace, digest, prediction["condition"], episode["initial_rgb_sha256"])
            used = prediction["actions_used"]
            if prediction["selected_steps"] != select_frame_steps(used):
                raise ValueError("Expected the original evenly spaced baseline")
            observed = trace["frames"][:used + 1]
            steps = select_diverse_steps([trajectory / frame["image"] for frame in observed])
            selected = [observed[step] for step in steps]
            verify_memory_slots(prediction, selected)
            jobs.append((prediction, selected, [trajectory / frame["image"] for frame in selected]))
    return jobs


def replay_prediction(prediction, frames, images, predict):
    steps = [frame["step"] for frame in frames]
    if steps == prediction["selected_steps"]:
        return {**prediction, "replayed": False}
    started = time.perf_counter()
    raw, peak = predict(prediction["prompt"], images)
    elapsed = time.perf_counter() - started
    answer, index, valid, normalization = normalize_batch_prediction(raw, len(images))
    return {
        **prediction, "selected_steps": steps, "selected_images": [path.name for path in images],
        "selected_hashes": [frame["sha256"] for frame in frames], "raw": raw,
        "answer": answer, "answer_frame": index, "valid_answer_json": valid,
        "raw_valid_answer_json": valid and normalization is None, "normalization": normalization,
        "cited_step": steps[index - 1] if valid and index else None,
        "answer_s": round(elapsed, 3), "answer_peak_gb": peak, "replayed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-2b-instruct-4bit"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.batch.parent.resolve() != args.output.parent.resolve():
        parser.error("Choose a new report file alongside the original batch")
    batch = json.loads(args.batch.read_text(encoding="utf-8"))
    config = batch["configuration"]
    if (config.get("answer_protocol") != "hm3d-answer-v2"
            or config.get("frame_selection") not in (None, "uniform")):
        parser.error("Expected an original hm3d-answer-v2 batch")
    jobs = prepare_replay(args.batch.parent, batch)
    model_path = args.model.resolve(strict=True)
    hashes = {name: file_sha256(model_path / name)
              for name in ("model.safetensors", "config.json", "tokenizer.json")}
    if (hashes != config["model_hashes"] or version("mlx-vlm") != config["mlx_vlm_version"]
            or file_sha256(Path(__file__).with_name("run_b2_habitat.py"))
            != config["code_hashes"]["run_b2_habitat.py"]):
        parser.error("The model or inference code differs from the original batch")

    model = processor = model_config = None

    def predict(prompt, images):
        nonlocal model, processor, model_config
        if model is None:
            from mlx_vlm import load
            from mlx_vlm.utils import load_config

            model, processor = load(str(model_path))
            model_config = load_config(str(model_path))
        return infer(model, processor, model_config, prompt, images)

    replayed = {}
    for prediction, frames, images in jobs:
        key = prediction["question_id"], prediction["condition"]
        candidate = replay_prediction(prediction, frames, images, predict)
        replayed[key] = candidate
        print(*key, prediction["selected_steps"], "->", candidate["selected_steps"], flush=True)
    report = {
        "configuration": {**config, "frame_selection": SELECTOR,
                          "source_batch_sha256": file_sha256(args.batch)},
        "episodes": [{**episode, "rows": [replayed[(episode["question_id"], row["condition"])]
                                          for row in episode["rows"]]} for episode in batch["episodes"]],
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
        output.write("\n")


if __name__ == "__main__":
    main()
