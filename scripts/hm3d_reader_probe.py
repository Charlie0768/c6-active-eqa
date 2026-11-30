"""Compare B2 answer prompts while adding one reviewed evidence image per OpenEQA question."""
import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from habitat_paired_pilot import normalize_prediction
from run_b0 import sha256_file
from run_b2_habitat import infer, make_answer_prompt, make_numbered_answer_prompt


def make_variable_count_answer_prompt(question):
    return (
        "Use only the provided photographs. Count them in input order, starting from 1. "
        "Answer briefly in English. For a supported answer, give the number of the photograph "
        "that shows the evidence. "
        'If evidence is insufficient, answer "unknown" and use frame 0. '
        'Return JSON with the keys "answer" (string) and "frame" (integer). Question: ' + question
    )


def make_batch_answer_prompt(question, image_count):
    frames = "The only photo is frame 1." if image_count == 1 else f"The photos are frames 1 through {image_count} in order."
    return (
        f"{frames} Use only these photos. Answer briefly in English. "
        'Return exactly one JSON object with "answer" and "frame". '
        'The frame value is a single integer, never a list. '
        f'If a photo supports your answer, give that photo’s frame number from 1 to {image_count}. '
        'If no photo supports an answer, return exactly {"answer":"unknown","frame":0}. '
        "Use frame 0 only with unknown. Do not guess. Question: " + question
    )


def compare_evidence_inputs(inputs):
    """Keep the evidence pixels and prompt fixed while removing the other images."""
    comparisons = []
    for candidate in inputs:
        if candidate["condition"] != "with_evidence" or candidate["prompt_variant"] != "numbered":
            continue
        prompt = make_variable_count_answer_prompt(candidate["question"])
        evidence_index = candidate["expected_frame"] - 1
        mixed = {**candidate, "condition": "mixed_four", "prompt_variant": "numbered_variable_count", "prompt": prompt}
        alone = {**mixed, "condition": "evidence_only", "expected_frame": 1,
                 "image_names": [candidate["image_names"][evidence_index]],
                 "image_hashes": [candidate["image_hashes"][evidence_index]]}
        comparisons.extend((mixed, alone))
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/hm3d_reader_dev.json"))
    parser.add_argument("--questions", type=Path, default=Path("data/local_hm3d_dev_inventory.json"))
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-2b-instruct-4bit"))
    parser.add_argument("--match-inputs", type=Path, help="Require exact input parity with a previous report")
    parser.add_argument("--compare-evidence-only", action="store_true",
                        help="Compare the evidence image alone and among three distractors with one shared prompt")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")

    manifest = json.loads(args.manifest.read_text())
    scene = manifest["scene_id"]
    views = json.loads((args.views / "views.json").read_text())
    if views["scene"] != f"{scene}.basis.glb":
        parser.error("The rendered views must come from the registered scene")
    bank = {row["question_id"]: row["question"] for row in json.loads(args.questions.read_text())["questions"]
            if row["episode_history"].rsplit("-", 1)[-1] == scene}
    negatives = manifest["without_evidence"]
    if len(negatives) != 4 or len(set(negatives)) != 4:
        parser.error("Each control must use four distinct images")
    cases = manifest["cases"]
    ids = [row["question_id"] for row in cases]
    if not ids or len(ids) != len(set(ids)) or any(qid not in bank for qid in ids):
        parser.error("Cases must be distinct OpenEQA questions registered for this residence")

    hashes = {}
    for name in set(negatives) | {case["evidence_image"] for case in cases}:
        if Path(name).name != name:
            parser.error("Use image filenames inside the views directory")
        path = args.views / name
        with Image.open(path) as image:
            if image.size != (960, 540) or image.mode != "RGB":
                parser.error(f"Expected a 960x540 RGB image at {path}")
        hashes[name] = sha256_file(path)
    for case in cases:
        slot = case["evidence_slot"]
        if type(slot) is not int or not 1 <= slot <= 4 or case["evidence_image"] in negatives:
            parser.error("Each case must replace one control image with a distinct evidence image")

    inputs = []
    for case in cases:
        qid, slot = case["question_id"], case["evidence_slot"]
        question = bank[qid]
        positives = negatives.copy()
        positives[slot - 1] = case["evidence_image"]
        for variant, prompt in (("original", make_answer_prompt(question)),
                                ("numbered", make_numbered_answer_prompt(question))):
            for condition, names, expected_frame in (
                ("with_evidence", positives, slot), ("without_evidence", negatives, 0),
            ):
                inputs.append({
                    "question_id": qid, "question": question, "condition": condition, "prompt_variant": variant,
                    "prompt": prompt, "image_names": names, "image_hashes": [hashes[name] for name in names],
                    "expected_frame": expected_frame,
                })

    manifest_hash = sha256_file(args.manifest)
    mlx_version = version("mlx-vlm")
    if args.match_inputs:
        baseline = json.loads(args.match_inputs.read_text())
        if (baseline["scene_id"] != scene or baseline["manifest_sha256"] != manifest_hash
                or baseline["mlx_vlm_version"] != mlx_version or len(baseline["rows"]) != len(inputs)):
            parser.error("Baseline scene, manifest, MLX version or row count differs")
        if any(record[key] != value
               for record, candidate in zip(baseline["rows"], inputs) for key, value in candidate.items()):
            parser.error("Question, prompt, RGB hash, order or evidence annotation differs from the baseline")
    if args.compare_evidence_only:
        inputs = compare_evidence_inputs(inputs)

    model_path = args.model.resolve()
    index = model_path / "model.safetensors.index.json"
    weight_paths = []
    if index.is_file():
        weight_names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        weight_paths = [model_path / name for name in weight_names if (model_path / name).is_file()]
    if not weight_paths:
        # Repacked MLX checkpoints can retain an index referring to the original shards.
        weight_paths = sorted(path for path in model_path.glob("*.safetensors")
                              if not path.name.endswith("consolidated.safetensors"))
    if not weight_paths:
        parser.error("The model directory has no safetensors weights")
    weights_hashes = {path.name: sha256_file(path) for path in weight_paths}

    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    model, processor = load(str(model_path))
    config = load_config(str(model_path))
    rows = []
    for candidate in inputs:
        paths = [args.views / name for name in candidate["image_names"]]
        start = time.perf_counter()
        raw, peak = infer(model, processor, config, candidate["prompt"], paths)
        elapsed = round(time.perf_counter() - start, 3)
        answer, frame, valid = normalize_prediction(raw, len(paths))
        rows.append({**candidate, "raw": raw, "answer": answer, "valid_json": valid, "cited_frame": frame,
                     "elapsed_s": elapsed, "peak_gb": peak})
    report = {"scene_id": scene, "manifest_sha256": manifest_hash, "mlx_vlm_version": mlx_version,
              "model_weight_files_sha256": weights_hashes, "rows": rows}
    if len(weights_hashes) == 1:
        report["model_weights_sha256"] = next(iter(weights_hashes.values()))
    with args.output.open("x") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {len(rows)} results to {args.output}")


if __name__ == "__main__":
    main()
