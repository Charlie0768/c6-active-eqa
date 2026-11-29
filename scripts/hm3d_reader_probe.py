"""Compare B2 answer prompts while adding one reviewed evidence image per OpenEQA question."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from habitat_paired_pilot import normalize_prediction
from run_b0 import sha256_file
from run_b2_habitat import infer, make_answer_prompt, make_numbered_answer_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/hm3d_reader_dev.json"))
    parser.add_argument("--questions", type=Path, default=Path("data/local_hm3d_dev_inventory.json"))
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-2b-instruct-4bit"))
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

    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    model_path = args.model.resolve()
    weights_hash = sha256_file(model_path / "model.safetensors")
    model, processor = load(str(model_path))
    config = load_config(str(model_path))
    rows = []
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
                raw, _ = infer(model, processor, config, prompt, [args.views / name for name in names])
                answer, frame, valid = normalize_prediction(raw, len(names))
                rows.append({
                    "question_id": qid, "question": question, "condition": condition, "prompt_variant": variant,
                    "prompt": prompt, "image_names": names, "image_hashes": [hashes[name] for name in names],
                    "expected_frame": expected_frame, "raw": raw, "answer": answer, "valid_json": valid,
                    "cited_frame": frame,
                })
    report = {"scene_id": scene, "manifest_sha256": sha256_file(args.manifest),
              "model_weights_sha256": weights_hash, "mlx_vlm_version": version("mlx-vlm"), "rows": rows}
    with args.output.open("x") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {len(rows)} results to {args.output}")


if __name__ == "__main__":
    main()
