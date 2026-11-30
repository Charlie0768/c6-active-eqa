"""Score saved HM3D batches against local OpenEQA references and visual reviews."""
import argparse
import json
from collections import Counter
from pathlib import Path

from habitat_paired_pilot import BUDGET, normalize_batch_prediction
from hm3d_trajectory_pilot import load_trace
from score_answers import evidence_metrics, file_sha256, normalize_answer

PROTOCOL = "hm3d-offline-score-v1"
METRICS = ("answer_correct", "trajectory_has_evidence", "selected_frames_have_evidence",
           "citation_has_evidence", "answer_correct_and_grounded")


def unique_index(rows, keys):
    index = {}
    for row in rows:
        key = tuple(row[field] for field in keys)
        if key in index:
            raise ValueError(f"Duplicate row for {key}")
        index[key] = row
    return index


def literal(value):
    return " ".join(value.casefold().split()).rstrip(".!?").rstrip()


def judge_answer(prediction, references, review):
    if not prediction["valid_answer_json"]:
        return False, "invalid_output"
    answer = literal(prediction["answer"])
    typed = normalize_answer(answer)
    if typed == "不确定":
        return False, "abstained"
    candidates = {literal(value) for value in references}
    if answer in candidates:
        return True, "reference_match"
    yes_no = {"是", "否"}
    typed_references = {normalize_answer(value) for value in candidates}
    if typed_references and typed_references <= yes_no:
        return typed in typed_references, "yes_no_alias"
    if review is not None:
        if (prediction["raw"] != review["raw"] or type(review["correct"]) is not bool
                or not review["note"].strip()):
            raise ValueError("Answer review must match the raw output and include a judgment and note")
        return review["correct"], "manual_answer_review"
    return None, "answer_review_pending"


def validate_prediction(prediction, trace, digest, condition, first_hash):
    frames = trace["frames"]
    if prediction["trace_sha256"] != digest or frames[0]["sha256"] != first_hash:
        raise ValueError("Prediction, trace or common start hash mismatch")
    used = prediction["actions_used"]
    expected = 0 if condition == "B0" else BUDGET
    steps = prediction["selected_steps"]
    if (type(used) is not int or used != expected or not steps or len(steps) > 4
            or any(type(step) is not int or not 0 <= step <= used for step in steps)
            or steps != sorted(set(steps))):
        raise ValueError("Invalid action or selected frame counts")
    selected = [frames[step] for step in steps]
    if (prediction["selected_images"] != [Path(frame["image"]).name for frame in selected]
            or prediction["selected_hashes"] != [frame["sha256"] for frame in selected]):
        raise ValueError("Selected frame manifest does not match the saved trace")
    answer, number, valid, _ = normalize_batch_prediction(prediction["raw"], len(steps))
    cited = steps[number - 1] if valid and number else None
    if (prediction["answer"] != answer or type(prediction["answer_frame"]) is not type(number)
            or prediction["answer_frame"] != number or prediction["valid_answer_json"] is not valid
            or type(prediction["cited_step"]) is not type(cited) or prediction["cited_step"] != cited):
        raise ValueError("Saved answer or citation does not match the raw model output")


def score_prediction(prediction, reference, review):
    if prediction["trace_sha256"] != review["trace_sha256"]:
        raise ValueError("Visual review belongs to another trace")
    groups = review["sufficient_frame_groups"]
    evidence = evidence_metrics(groups, prediction["actions_used"],
                                prediction["selected_steps"], prediction["cited_step"])
    references = [reference["answer"], *reference.get("extra_answers", [])]
    correct, answer_status = judge_answer(prediction, references, review.get("answer_review"))
    cited = evidence["citation_has_evidence"]
    grounded = False if correct is False or cited is False else cited if correct is True else None

    diagnostic = next((label for applies, label in (
        (answer_status == "invalid_output", "invalid_output"),
        (groups is None, "evidence_review_pending"),
        (groups == [], "no_trajectory_evidence"),
        (evidence["selected_frames_have_evidence"] is False, "evidence_dropped_by_selection"),
        (correct is False, "answer_incorrect_with_evidence"),
        (correct is None, "answer_review_pending"),
        (cited is False, "citation_unsupported"),
    ) if applies), "grounded_correct")
    return {**prediction, "category": reference["category"], "reference_answers": references,
            "answer_correct": correct, "answer_status": answer_status, **evidence,
            "answer_correct_and_grounded": grounded, "diagnostic": diagnostic,
            "sufficient_frame_groups": groups, "evidence_note": review["note"]}


def score_batch(root, batch, references, reviews):
    config = batch["configuration"]
    conditions = config.get("conditions", ["B0", "B1", "B2"])
    episodes = unique_index(batch["episodes"], ("question_id",))
    if (conditions not in (["B0", "B1", "B2"], ["B0", "B1", "B2", "B3"])
            or config.get("answer_protocol") != "hm3d-answer-v2" or config["budget"] != BUDGET or not episodes
            or config["question_ids"] != [qid for (qid,) in episodes]):
        raise ValueError("Invalid batch configuration or incomplete episode list")
    gold = unique_index(references, ("question_id",))
    evidence = unique_index(reviews, ("question_id", "condition"))
    if set(evidence) != {(qid, condition) for (qid,) in episodes for condition in conditions}:
        raise ValueError("Require one visual review row per question and condition; use null for pending review")
    rows = []
    for (qid,), episode in episodes.items():
        if [row["condition"] for row in episode["rows"]] != conditions:
            raise ValueError(f"Incomplete or repeated conditions for {qid}")
        if (qid,) not in gold:
            raise ValueError(f"Missing OpenEQA reference for {qid}")
        reference = gold[(qid,)]
        attempt = episode["attempt"]
        if Path(qid).name != qid or Path(attempt).name != attempt or not attempt.startswith("attempt-"):
            raise ValueError("Invalid episode directory")
        traces = {}
        for row in episode["rows"]:
            condition = row["condition"]
            source = "b1" if condition == "B0" else condition.lower()
            relative = Path(attempt) / source
            if (row["question_id"] != qid or row["question"] != reference["question"]
                    or row["trace_dir"] != str(relative)):
                raise ValueError(f"Question or trajectory directory mismatch for {qid} {condition}")
            if source not in traces:
                traces[source] = load_trace(root / qid / relative)
            trace, digest = traces[source]
            validate_prediction(row, trace, digest, condition, episode["initial_rgb_sha256"])
            rows.append(score_prediction(row, reference, evidence[(qid, condition)]))
    summary = {}
    for condition in conditions:
        group = [row for row in rows if row["condition"] == condition]
        summary[condition] = {
            "episodes": len(group),
            "mean_actions": sum(row["actions_used"] for row in group) / len(group),
            "metrics": {metric: {"yes": sum(row[metric] is True for row in group),
                                 "no": sum(row[metric] is False for row in group),
                                 "pending": sum(row[metric] is None for row in group)} for metric in METRICS},
            "diagnostics": dict(Counter(row["diagnostic"] for row in group)),
        }
    return {"summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--references", type=Path, default=Path("data/raw/route-a/open-eqa-v0.json"))
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    inputs = {"batch": args.batch, "references": args.references, "evidence": args.evidence}
    contents = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in inputs.items()}
    result = score_batch(args.batch.parent, contents["batch"], contents["references"], contents["evidence"])
    report = {"protocol": PROTOCOL, "input_hashes": {name: file_sha256(path) for name, path in inputs.items()},
              **result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
        output.write("\n")
    print(f"Scored {len(result['rows'])} rows: {args.output.resolve()}")


if __name__ == "__main__":
    main()
