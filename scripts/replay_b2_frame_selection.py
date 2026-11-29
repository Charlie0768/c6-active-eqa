"""Compare two four-frame selectors on saved B2 RGB without rerunning navigation."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from habitat_paired_pilot import BUDGET, normalize_prediction
from run_b0 import sha256_file
from run_b1_random import MAX_MODEL_IMAGES, select_frame_steps
from run_b2_habitat import infer, make_answer_prompt


def diverse_steps(paths):
    """Keep the start, then add views farthest from their nearest selected thumbnail."""
    thumbnails = []
    for path in paths:
        with Image.open(path) as image:
            thumbnail = image.convert("RGB").resize((64, 36), Image.Resampling.BILINEAR)
            thumbnails.append(np.asarray(thumbnail, dtype=np.float32).reshape(-1))
    vectors = np.stack(thumbnails)
    selected = [0]
    while len(selected) < MAX_MODEL_IMAGES:
        distances = np.abs(vectors[:, None] - vectors[selected]).mean(axis=2).min(axis=1)
        distances[selected] = -1
        selected.append(int(distances.argmax()))
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-2b-instruct-4bit"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")

    weights_hash = sha256_file(args.model / "model.safetensors")
    mlx_version = version("mlx-vlm")
    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    model, processor = load(str(args.model.resolve()))
    config = load_config(str(args.model.resolve()))
    replays = []
    for run in args.runs:
        original = json.loads((run / "result.json").read_text())
        trace_path = run / "trace.json"
        if (sha256_file(trace_path) != original["trace_sha256"]
                or weights_hash != original["model_weights_sha256"]
                or mlx_version != original["mlx_vlm_version"]):
            raise ValueError(f"Trace, weights or MLX version differs from recorded settings in {run}")
        frames = json.loads(trace_path.read_text())["frames"]
        if [frame["step"] for frame in frames] != list(range(BUDGET + 1)):
            raise ValueError(f"Incomplete B2 trace in {run}")
        paths = [run / frame["image"] for frame in frames]
        if any(sha256_file(path) != frame["sha256"] for path, frame in zip(paths, frames)):
            raise ValueError(f"RGB file differs from recorded hash in {run}")
        prompt = make_answer_prompt(original["question"])
        for selector, steps in (("uniform", select_frame_steps(BUDGET)), ("rgb_diversity", diverse_steps(paths))):
            raw, _ = infer(model, processor, config, prompt, [paths[step] for step in steps])
            answer, frame, valid = normalize_prediction(raw, len(steps))
            replays.append({
                "run": str(run), "question_id": original["question_id"], "selector": selector,
                "steps": steps, "raw": raw, "answer": answer, "valid_json": valid,
                "cited_step": steps[frame - 1] if valid and frame else None,
            })
    report = {"model_weights_sha256": weights_hash, "mlx_vlm_version": mlx_version, "replays": replays}
    with args.output.open("x") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
