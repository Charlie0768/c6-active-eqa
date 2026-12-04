import json
from pathlib import Path
import sys

base = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/v2-pilot-rank-20261204")
candidate = Path(sys.argv[2] if len(sys.argv) > 2 else "runs/v2-pilot-fast-patch-20261204")
replayed = json.loads((candidate / "batch_results.json").read_text())
base_batch = base / "batch_results.json"
if base_batch.is_file():
    original = json.loads(base_batch.read_text())
else:
    original = {"episodes": [json.loads(
        (base / row["question_id"] / row["condition"] / "result.json").read_text()
    ) for row in replayed["episodes"]]}
key = lambda row: (row["question_id"], row["condition"])
original_by_key = {key(row): row for row in original["episodes"]}
comparisons = []
for b in replayed["episodes"]:
    a = original_by_key[key(b)]
    route = lambda row: [(v["action"], v["step"], v["position"], v["rotation_wxyz"], v["collided"]) for v in row["trace"]]
    same = {name: a[name] == b[name] for name in (
        "answer", "valid_answer_json", "selected_steps", "selected_hashes", "cited_step",
        "actions_used", "stopped_early", "stop_reason", "raw_answer", "confidence",
    )}
    same["trajectory"] = route(a) == route(b)
    trace_content = lambda row: [{k: v for k, v in view.items() if k != "image"} for view in row["trace"]]
    same["trace_content"] = trace_content(a) == trace_content(b)
    same["decision_text"] = [x["raw_response"] for x in a["decisions"]] == [x["raw_response"] for x in b["decisions"]]
    comparisons.append({
        "question_id": a["question_id"], "condition": a["condition"], "same": same,
        "original_answer": a["answer"], "candidate_answer": b["answer"],
        "original_cited_step": a["cited_step"], "candidate_cited_step": b["cited_step"],
        "original_s": a["total_s"], "candidate_s": b["total_s"],
    })
counts = {name: sum(row["same"][name] for row in comparisons) for name in comparisons[0]["same"]}
before = sum(row["original_s"] for row in comparisons)
after = sum(row["candidate_s"] for row in comparisons)
protocol = json.loads((candidate / "sample.json").read_text())
output = {
    "candidate_patch_mode": protocol.get("candidate_patch_mode", "original"),
    "candidate_vision_cache": protocol.get("candidate_vision_cache", "none"),
    "n": len(comparisons), "exact_matches": counts, "original_s": before, "candidate_s": after,
    "speedup": before / after, "cases": comparisons,
}
(candidate / "parity.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(output, ensure_ascii=False, indent=2))
