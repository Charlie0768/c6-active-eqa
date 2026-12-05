"""Evaluation metrics, efficiency-weighted scores, 3-way failure taxonomy, and report tables."""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from active_eqa.evaluation.llm_match import OpenEQAJudge, is_abstention
from active_eqa.schemas import DEFAULT_BUDGET

FAILURE_TAXONOMY = (
    "never_saw_evidence",
    "evidence_dropped_by_selection",
    "saw_but_misread",
    "stopped_too_early",
    "invalid_output",
)


def classify_failure(
    *,
    correct: bool,
    valid_json: bool,
    stopped_early: bool,
    trajectory_has_evidence: bool | None,
    selected_has_evidence: bool | None,
    citation_has_evidence: bool | None,
) -> str:
    """Assign each episode to a mutually exclusive outcome / C6 3-way failure bucket."""
    if not valid_json:
        return "invalid_output"
    if correct:
        if citation_has_evidence is False:
            return "correct_ungrounded_citation"
        return "success"
    # Incorrect / abstained episode -> C6 failure taxonomy:
    if stopped_early and (trajectory_has_evidence is False or selected_has_evidence is False):
        return "stopped_too_early"
    if trajectory_has_evidence is False:
        return "never_saw_evidence"
    if selected_has_evidence is False:
        return "evidence_dropped_by_selection"
    if stopped_early:
        return "stopped_too_early"
    return "saw_but_misread"


def infer_evidence_flags(
    episode: dict[str, Any],
    evidence_annotation: dict[str, Any] | None = None,
) -> tuple[bool | None, bool | None, bool | None]:
    """Determine (trajectory_has_evidence, selected_has_evidence, citation_has_evidence).

    Uses explicit human/frozen evidence annotations when provided; otherwise inspects
    environment-recorded visibility flags (for SyntheticRoomEnv or annotated traces).
    """
    selected_steps = set(episode.get("selected_steps") or [])
    cited_step = episode.get("cited_step")

    if evidence_annotation is not None:
        groups = evidence_annotation.get("sufficient_frame_groups")
        if groups is not None:
            traj_has = bool(groups)
            sel_has = any(set(g) <= selected_steps for g in groups)
            cit_has = cited_step in selected_steps and [cited_step] in groups
            return traj_has, sel_has, cit_has

    # Check frozen evidence RGB hash if provided
    ev_hash = (evidence_annotation or {}).get("evidence_rgb_sha256")
    trace = episode.get("trace") or []
    if ev_hash:
        hit_steps = {f["step"] for f in trace if f.get("sha256") == ev_hash}
        if hit_steps:
            return True, bool(hit_steps & selected_steps), cited_step in hit_steps

    # Check synthetic visibility ground truth recorded in trace metadata
    vis_steps = {
        f["step"]
        for f in trace
        if isinstance(f.get("metadata"), dict) and f["metadata"].get("target_in_view") is True
    }
    has_meta = any(isinstance(f.get("metadata"), dict) and "target_in_view" in f["metadata"] for f in trace)
    if has_meta:
        traj_has = bool(vis_steps)
        sel_has = bool(vis_steps & selected_steps)
        cit_has = cited_step in vis_steps if cited_step is not None else False
        return traj_has, sel_has, cit_has

    # Fallback heuristic from high-relevance scored frames when no offline annotation is attached yet
    ev_summary = episode.get("evidence_summary") or []
    high_rel = {f["step"] for f in ev_summary if float(f.get("relevance_score", 0.0)) >= 0.70}
    if ev_summary:
        return bool(high_rel), bool(high_rel & selected_steps), (cited_step in high_rel if cited_step is not None else False)
    return None, None, None


def evaluate_episodes(
    episodes: list[dict[str, Any]],
    references_by_qid: dict[str, list[str]],
    *,
    judge: OpenEQAJudge | None = None,
    evidence_by_key: dict[tuple[str, str], dict[str, Any]] | None = None,
    reference_steps_by_qid: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate a multi-condition batch and compute C6 tables, efficiency metrics, and failure splits."""
    scorer = judge or OpenEQAJudge(None)
    ev_map = evidence_by_key or {}
    ref_steps = reference_steps_by_qid or {}

    scored_rows: list[dict[str, Any]] = []
    for ep in episodes:
        qid = ep["question_id"]
        cond = ep["condition"]
        refs = references_by_qid.get(qid, [])
        match = scorer.score(
            question=ep["question"],
            references=refs,
            predicted=ep["answer"],
            valid_json=bool(ep.get("valid_answer_json", True)),
        )
        budget = int(ep.get("budget", DEFAULT_BUDGET))
        actions = int(ep.get("actions_used", 0))
        eff_binary = (1.0 - actions / (2.0 * budget)) if match.binary_correct else 0.0
        eff_llm = match.llm_match * (1.0 - actions / (2.0 * budget))

        l_star = ref_steps.get(qid)
        if l_star is not None:
            spl = match.llm_match * (max(1, l_star) / max(max(1, l_star), max(1, actions)))
        else:
            spl = eff_llm

        traj_ev, sel_ev, cit_ev = infer_evidence_flags(
            ep, ev_map.get((qid, cond)) or ev_map.get((qid, "*"))
        )
        grounded_correct = bool(match.binary_correct and (cit_ev is not False))
        outcome = classify_failure(
            correct=match.binary_correct,
            valid_json=bool(ep.get("valid_answer_json", True)),
            stopped_early=bool(ep.get("stopped_early", False)),
            trajectory_has_evidence=traj_ev,
            selected_has_evidence=sel_ev,
            citation_has_evidence=cit_ev,
        )

        tel = ep.get("telemetry") or {}
        scored_rows.append(
            {
                "question_id": qid,
                "scene_id": ep.get("scene_id", ""),
                "condition": cond,
                "seed": ep.get("seed"),
                "used_crop_zoom": bool(ep.get("used_crop_zoom", False)),
                "question": ep["question"],
                "reference_answers": refs,
                "answer": ep["answer"],
                "confidence": ep.get("confidence", 0.0),
                "sigma": match.sigma,
                "llm_match": round(match.llm_match, 4),
                "binary_correct": match.binary_correct,
                "grounded_correct": grounded_correct,
                "abstained": is_abstention(ep["answer"]),
                "actions_used": actions,
                "budget": budget,
                "stopped_early": bool(ep.get("stopped_early", False)),
                "stop_reason": ep.get("stop_reason", ""),
                "collisions": int(ep.get("collisions", 0)),
                "efficiency_binary": round(eff_binary, 4),
                "efficiency_llm_match": round(eff_llm, 4),
                "spl_llm_match": round(spl, 4),
                "trajectory_has_evidence": traj_ev,
                "selected_has_evidence": sel_ev,
                "citation_has_evidence": cit_ev,
                "cited_step": ep.get("cited_step"),
                "selected_steps": ep.get("selected_steps", []),
                "outcome": outcome,
                "judge_source": match.source,
                "judge_reason": match.reason,
                "vlm_calls": int(tel.get("total_calls", 0)),
                "total_s": float(ep.get("total_s", 0.0)),
                "peak_vram_gib": float(tel.get("peak_vram_gib", 0.0)),
            }
        )

    # Aggregate per condition (with multi-seed mean +/- std when multiple seeds exist)
    conditions = list(dict.fromkeys(r["condition"] for r in scored_rows))
    summary: dict[str, dict[str, Any]] = {}
    for cond in conditions:
        grp = [r for r in scored_rows if r["condition"] == cond]
        n = len(grp)
        correct_grp = [r for r in grp if r["binary_correct"]]
        outcomes = Counter(r["outcome"] for r in grp)

        by_seed: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for r in grp:
            by_seed[r.get("seed")].append(r)
        distinct_seeds = [s for s in by_seed if s is not None]
        seed_stats: dict[str, Any] = {}
        if len(distinct_seeds) > 1:
            per_seed_acc = [
                100.0 * sum(x["binary_correct"] for x in by_seed[s]) / len(by_seed[s])
                for s in distinct_seeds
            ]
            per_seed_llm = [
                100.0 * sum(x["llm_match"] for x in by_seed[s]) / len(by_seed[s])
                for s in distinct_seeds
            ]
            per_seed_eff = [
                100.0 * sum(x["efficiency_llm_match"] for x in by_seed[s]) / len(by_seed[s])
                for s in distinct_seeds
            ]
            seed_stats = {
                "seed_count": len(distinct_seeds),
                "seeds": sorted(distinct_seeds),
                "accuracy_std_pct": round(statistics.stdev(per_seed_acc), 2),
                "llm_match_std_pct": round(statistics.stdev(per_seed_llm), 2),
                "efficiency_llm_std_pct": round(statistics.stdev(per_seed_eff), 2),
            }

        summary[cond] = {
            "n": n,
            "accuracy_pct": round(100.0 * len(correct_grp) / n, 2),
            "grounded_accuracy_pct": round(100.0 * sum(r["grounded_correct"] for r in grp) / n, 2),
            "llm_match_pct": round(100.0 * sum(r["llm_match"] for r in grp) / n, 2),
            "mean_actions": round(sum(r["actions_used"] for r in grp) / n, 2),
            "mean_actions_correct": (
                round(sum(r["actions_used"] for r in correct_grp) / len(correct_grp), 2)
                if correct_grp
                else None
            ),
            "early_stop_rate_pct": round(100.0 * sum(r["stopped_early"] for r in grp) / n, 2),
            "crop_zoom_rate_pct": round(100.0 * sum(r["used_crop_zoom"] for r in grp) / n, 2),
            "efficiency_binary_pct": round(100.0 * sum(r["efficiency_binary"] for r in grp) / n, 2),
            "efficiency_llm_pct": round(100.0 * sum(r["efficiency_llm_match"] for r in grp) / n, 2),
            "spl_llm_pct": round(100.0 * sum(r["spl_llm_match"] for r in grp) / n, 2),
            "abstain_rate_pct": round(100.0 * sum(r["abstained"] for r in grp) / n, 2),
            "mean_collisions": round(sum(r["collisions"] for r in grp) / n, 2),
            "mean_vlm_calls": round(sum(r["vlm_calls"] for r in grp) / n, 2),
            "mean_latency_s": round(sum(r["total_s"] for r in grp) / n, 2),
            "max_vram_gib": round(max((r["peak_vram_gib"] for r in grp), default=0.0), 3),
            "failure_counts": {k: outcomes.get(k, 0) for k in FAILURE_TAXONOMY},
            "success_count": outcomes.get("success", 0),
            "correct_ungrounded_count": outcomes.get("correct_ungrounded_citation", 0),
            **seed_stats,
        }

    # Paired win/loss/tie matrix vs baseline conditions (averaging across seeds per question when multi-seed)
    paired: dict[str, dict[str, int]] = {}
    by_qid_cond_list: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in scored_rows:
        by_qid_cond_list[(r["question_id"], r["condition"])].append(r)
    qids = sorted({r["question_id"] for r in scored_rows})
    for i, c1 in enumerate(conditions):
        for c2 in conditions[i + 1 :]:
            wins = losses = ties_both_ok = ties_both_bad = 0
            for qid in qids:
                g1 = by_qid_cond_list.get((qid, c1))
                g2 = by_qid_cond_list.get((qid, c2))
                if not g1 or not g2:
                    continue
                m1 = sum(x["llm_match"] for x in g1) / len(g1)
                m2 = sum(x["llm_match"] for x in g2) / len(g2)
                ok2 = (sum(x["binary_correct"] for x in g2) / len(g2)) >= 0.5
                if m2 > m1 + 1e-6:
                    wins += 1
                elif m1 > m2 + 1e-6:
                    losses += 1
                elif ok2:
                    ties_both_ok += 1
                else:
                    ties_both_bad += 1
            paired[f"{c2}_vs_{c1}"] = {
                "wins": wins,
                "losses": losses,
                "ties_both_correct": ties_both_ok,
                "ties_both_wrong": ties_both_bad,
            }

    return {"summary": summary, "paired_comparisons": paired, "rows": scored_rows}


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format main metrics table and C6 3-way failure taxonomy table in GitHub-flavored Markdown."""
    summary = report["summary"]
    lines = [
        "# Active EQA Evaluation Report",
        "",
        "## 1. Main Comparison Table (Matched 20-Action Budget)",
        "",
        "| Condition | N | Accuracy (%) | Grounded Acc (%) | OpenEQA LLM-Match (%) | Mean Actions | Early-Stop (%) | Efficiency S (%) | Mean Calls | Mean Collisions |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond, s in summary.items():
        acc_str = (
            f"{s['accuracy_pct']:.1f} ± {s['accuracy_std_pct']:.1f}"
            if "accuracy_std_pct" in s
            else f"{s['accuracy_pct']:.1f}"
        )
        llm_str = (
            f"{s['llm_match_pct']:.1f} ± {s['llm_match_std_pct']:.1f}"
            if "llm_match_std_pct" in s
            else f"{s['llm_match_pct']:.1f}"
        )
        eff_str = (
            f"{s['efficiency_llm_pct']:.1f} ± {s['efficiency_llm_std_pct']:.1f}"
            if "efficiency_llm_std_pct" in s
            else f"{s['efficiency_llm_pct']:.1f}"
        )
        lines.append(
            f"| `{cond}` | {s['n']} | {acc_str} | {s['grounded_accuracy_pct']:.1f} | "
            f"{llm_str} | {s['mean_actions']:.2f} | {s['early_stop_rate_pct']:.1f} | "
            f"{eff_str} | {s['mean_vlm_calls']:.1f} | {s['mean_collisions']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Failure Taxonomy Breakdown (C6 Required Split)",
            "",
            "| Condition | Success | Never Saw Evidence | Dropped by Selection | Saw but Misread | Stopped Too Early | Invalid JSON |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cond, s in summary.items():
        fc = s["failure_counts"]
        lines.append(
            f"| `{cond}` | {s['success_count']} | {fc['never_saw_evidence']} | "
            f"{fc['evidence_dropped_by_selection']} | {fc['saw_but_misread']} | "
            f"{fc['stopped_too_early']} | {fc['invalid_output']} |"
        )

    if report.get("paired_comparisons"):
        lines.extend(
            [
                "",
                "## 3. Paired Question-Level Comparisons (LLM-Match)",
                "",
                "| Comparison | Wins | Losses | Both Correct | Both Wrong |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for pair, counts in report["paired_comparisons"].items():
            lines.append(
                f"| `{pair}` | {counts['wins']} | {counts['losses']} | "
                f"{counts['ties_both_correct']} | {counts['ties_both_wrong']} |"
            )
    return "\n".join(lines) + "\n"


def save_evaluation_artifacts(report: dict[str, Any], out_dir: str | Path) -> dict[str, Path]:
    """Write evaluation.json, evaluation_rows.csv, and evaluation_report.md."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / "evaluation.json"
    md_path = root / "evaluation_report.md"
    csv_path = root / "evaluation_rows.csv"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    rows = report.get("rows", [])
    if rows:
        flat_keys = [k for k in rows[0].keys() if k not in ("reference_answers", "selected_steps")]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=flat_keys + ["reference_answers", "selected_steps"])
            writer.writeheader()
            for r in rows:
                item = {k: r[k] for k in flat_keys}
                item["reference_answers"] = " | ".join(r.get("reference_answers", []))
                item["selected_steps"] = json.dumps(r.get("selected_steps", []))
                writer.writerow(item)

    return {"json": json_path, "markdown": md_path, "csv": csv_path}
