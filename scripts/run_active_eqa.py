"""Unified CLI for C6 Active EQA v2: run, calibrate, evaluate, replay, and self-contained demo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from active_eqa.agent.policies import AgentConfig
from active_eqa.agent.stopping import StoppingConfig, calibrate_stopping_threshold
from active_eqa.backends import create_backend
from active_eqa.env.synthetic import SyntheticRoomEnv, build_demo_episodes
from active_eqa.evaluation import (
    OpenEQAJudge,
    evaluate_episodes,
    export_human_audit_sample,
    render_markdown_report,
    save_evaluation_artifacts,
)
from active_eqa.runner import (
    EpisodeJob,
    load_hm3d_jobs,
    make_habitat_env_factory,
    run_resumable_batch,
)
from active_eqa.schemas import ALLOWED_ACTIONS, CORE_ACTIONS, ConditionName, Pose
from active_eqa.viz import (
    generate_html_replay_dashboard,
    render_condition_comparison_png,
    render_episode_replay_png,
)

ALL_CONDITIONS = [
    ConditionName.B0_START,
    ConditionName.B1_RANDOM,
    ConditionName.B1_FRONTIER,
    ConditionName.B2_GUIDED,
    ConditionName.B3_SEMANTIC_MAP,
]


def _parse_conditions(names: list[str] | None) -> list[ConditionName]:
    if not names:
        return list(ALL_CONDITIONS)
    return [ConditionName(n) for n in names]


def _make_backend_from_args(args: argparse.Namespace, *, prefix: str = ""):
    kind = getattr(args, f"{prefix}backend")
    if kind == "none":
        return None
    if kind == "mock":
        return create_backend("mock", model_id=getattr(args, f"{prefix}model") or "mock-qwen3-vl-8b")
    if kind == "cuda":
        return create_backend(
            "cuda",
            model_dir=getattr(args, f"{prefix}model"),
            max_pixels=getattr(args, "max_pixels", 960 * 540),
        )
    return create_backend(
        kind,
        model_id=getattr(args, f"{prefix}model"),
        base_url=getattr(args, f"{prefix}api_base", None),
        api_key=getattr(args, f"{prefix}api_key", None),
    )


def cmd_demo(args: argparse.Namespace) -> None:
    """Run a complete 6-question x 5-condition synthetic home benchmark + eval + PNG & HTML replays."""
    out_dir = Path(args.output).resolve()
    specs = build_demo_episodes()
    spec_by_qid = {s.question_id: s for s in specs}

    jobs = [
        EpisodeJob(
            question_id=s.question_id,
            question=s.question,
            scene_id=s.scene_id,
            start_id=s.start_id,
            start_pose=Pose(position_xyz=(s.start_xz[0], 0.05, s.start_xz[1]), rotation_wxyz=(1.0, 0.0, 0.0, 0.0)),
            reference_answers=s.reference_answers,
            floorplan={
                "room_bounds": list(s.room_bounds),
                "walls": [list(w) for w in s.walls],
                "objects": [
                    {"name": o.name, "x": o.x, "z": o.z, "room": o.room, "is_target": o.is_target}
                    for o in s.objects
                ],
            },
        )
        for s in specs
    ]

    def env_factory(job: EpisodeJob, _cond: ConditionName, frames_dir: Path):
        return SyntheticRoomEnv(spec_by_qid[job.question_id], frames_dir, budget=args.budget)

    backend = create_backend("mock", model_id="mock-qwen3-vl-8b")
    conditions = _parse_conditions(args.conditions)
    agent_cfg = AgentConfig(
        budget=args.budget,
        max_answer_frames=args.max_frames,
        stopping=StoppingConfig(
            base_confidence_threshold=args.confidence_threshold,
            allow_early_stop=not args.no_early_stop,
        ),
        enable_micro_focus=not args.no_micro_focus,
    )

    episodes = run_resumable_batch(
        jobs=jobs,
        conditions=conditions,
        backend=backend,
        agent_config=agent_cfg,
        run_dir=out_dir,
        env_factory=env_factory,
    )

    refs = {s.question_id: s.reference_answers for s in specs}
    report = evaluate_episodes(episodes, refs, judge=OpenEQAJudge(backend))
    artifacts = save_evaluation_artifacts(report, out_dir / "eval")
    audit_csv = export_human_audit_sample(report["rows"], out_dir / "eval" / "human_audit_sample.csv", sample_size=15)

    # Render PNG replays and offline interactive HTML dashboard
    replays_dir = out_dir / "replays"
    replay_pngs: dict[tuple[str, str], str] = {}
    comp_pngs: dict[str, str] = {}
    score_by_key = {(r["question_id"], r["condition"]): r for r in report["rows"]}

    for job in jobs:
        q_eps = [ep for ep in episodes if ep["question_id"] == job.question_id]
        comp_path = render_condition_comparison_png(
            q_eps,
            replays_dir / f"{job.question_id}_comparison.png",
            reference_answers=job.reference_answers,
            floorplan=job.floorplan,
        )
        comp_pngs[job.question_id] = str(comp_path)
        for ep in q_eps:
            png_path = render_episode_replay_png(
                ep,
                replays_dir / f"{job.question_id}_{ep['condition']}.png",
                reference_answers=job.reference_answers,
                floorplan=job.floorplan,
                score_row=score_by_key.get((job.question_id, ep["condition"])),
            )
            replay_pngs[(job.question_id, ep["condition"])] = str(png_path)

    html_path = generate_html_replay_dashboard(
        episodes,
        report,
        out_dir / "replay_dashboard.html",
        replay_pngs=replay_pngs,
        comparison_pngs=comp_pngs,
    )
    print("\n" + render_markdown_report(report))
    print(f"Evaluation artifacts: {artifacts['markdown']}")
    print(f"Human audit CSV:      {audit_csv}")
    print(f"HTML Replay Viewer:   {html_path}")


def cmd_run(args: argparse.Namespace) -> None:
    """Run multi-condition HM3D evaluation (development or frozen 59-question test split)."""
    jobs = load_hm3d_jobs(
        split=args.split,
        test_manifest=Path(args.test_manifest),
        plan_path=Path(args.plan),
        references_path=Path(args.references),
        question_ids=args.question_id,
    )
    conditions = _parse_conditions(args.conditions)
    backend = _make_backend_from_args(args)
    agent_cfg = AgentConfig(
        budget=args.budget,
        max_answer_frames=args.max_frames,
        seed=args.seed,
        allowed_actions=ALLOWED_ACTIONS if args.allow_pitch else CORE_ACTIONS,
        stopping=StoppingConfig(
            base_confidence_threshold=args.confidence_threshold,
            allow_early_stop=not args.no_early_stop,
        ),
        enable_micro_focus=not args.no_micro_focus,
        enable_crop_zoom=not args.no_crop_zoom,
        enable_visual_frontier=not args.no_visual_frontier,
        rerank_guided_final=not args.no_final_rerank,
        rank_b1_frames=not args.uniform_b1,
    )
    env_factory = make_habitat_env_factory(
        habitat_python=Path(args.habitat_python),
        worker_script=ROOT / "scripts" / "habitat_active_worker.py",
        budget=args.budget,
        allow_pitch=args.allow_pitch,
    )
    try:
        run_resumable_batch(
            jobs=jobs,
            conditions=conditions,
            backend=backend,
            agent_config=agent_cfg,
            run_dir=Path(args.run),
            env_factory=env_factory,
            random_seeds=args.random_seeds or [args.seed],
            workers=args.workers,
        )
    finally:
        backend.close()


def cmd_calibrate(args: argparse.Namespace) -> None:
    """Calibrate stopping confidence threshold tau* on completed development split results."""
    eval_data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    rows = [
        {
            "confidence": float(r["confidence"]),
            "correct": bool(r["binary_correct"]),
            "actions_used": int(r["actions_used"]),
            "conditions_verified": True,
        }
        for r in eval_data["rows"]
        if not args.condition or r["condition"] == args.condition
    ]
    result = calibrate_stopping_threshold(rows, max_false_stop_rate=args.alpha, budget=args.budget)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["selected_operating_point"], indent=2))
    print(f"Calibrated tau* = {result['calibrated_threshold']} -> saved to {out}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Evaluate a saved batch_results.json using OpenEQA LLM-Match + failure taxonomy."""
    batch = json.loads((Path(args.run) / "batch_results.json").read_text(encoding="utf-8"))
    episodes = batch["episodes"]
    refs: dict[str, list[str]] = {}
    ref_path = Path(args.references)
    if ref_path.is_file():
        for row in json.loads(ref_path.read_text(encoding="utf-8")):
            refs[row["question_id"]] = [row["answer"], *row.get("extra_answers", [])]

    ev_by_key: dict[tuple[str, str], dict] = {}
    ref_steps: dict[str, int] = {}
    if args.test_manifest and Path(args.test_manifest).is_file():
        manifest = json.loads(Path(args.test_manifest).read_text(encoding="utf-8"))
        for ep in manifest.get("episodes", []):
            route = ep.get("offline_evidence_route") or {}
            if "evidence_rgb_sha256" in route:
                ev_by_key[(ep["question_id"], "*")] = {"evidence_rgb_sha256": route["evidence_rgb_sha256"]}
            if isinstance(route.get("actions"), list):
                ref_steps[ep["question_id"]] = len(route["actions"])

    judge_backend = _make_backend_from_args(args, prefix="judge_")
    try:
        report = evaluate_episodes(
            episodes,
            refs,
            judge=OpenEQAJudge(judge_backend),
            evidence_by_key=ev_by_key,
            reference_steps_by_qid=ref_steps,
        )
    finally:
        if judge_backend is not None:
            judge_backend.close()

    out_dir = Path(args.output) if args.output else Path(args.run) / "eval"
    artifacts = save_evaluation_artifacts(report, out_dir)
    audit = export_human_audit_sample(report["rows"], out_dir / "human_audit_sample.csv", sample_size=args.audit_sample)
    print(render_markdown_report(report))
    print(f"Saved report: {artifacts['markdown']} | Human audit CSV: {audit}")


def cmd_replay(args: argparse.Namespace) -> None:
    """Generate top-down + first-person PNG replays and interactive HTML dashboard from a run."""
    run_dir = Path(args.run)
    batch = json.loads((run_dir / "batch_results.json").read_text(encoding="utf-8"))
    episodes = batch["episodes"]
    eval_path = Path(args.eval_json) if args.eval_json else run_dir / "eval" / "evaluation.json"
    eval_report = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.is_file() else {"summary": {}, "rows": []}
    score_by_key = {(r["question_id"], r["condition"]): r for r in eval_report.get("rows", [])}

    qids = list(dict.fromkeys(ep["question_id"] for ep in episodes))[: args.max_questions]
    replays_dir = Path(args.output) if args.output else run_dir / "replays"
    replay_pngs: dict[tuple[str, str], str] = {}
    comp_pngs: dict[str, str] = {}

    for qid in qids:
        q_eps = [ep for ep in episodes if ep["question_id"] == qid]
        refs = score_by_key.get((qid, q_eps[0]["condition"]), {}).get("reference_answers", [])
        comp = render_condition_comparison_png(
            q_eps, replays_dir / f"{qid}_comparison.png", reference_answers=refs
        )
        comp_pngs[qid] = str(comp)
        for ep in q_eps:
            png = render_episode_replay_png(
                ep,
                replays_dir / f"{qid}_{ep['condition']}.png",
                reference_answers=refs,
                score_row=score_by_key.get((qid, ep["condition"])),
            )
            replay_pngs[(qid, ep["condition"])] = str(png)

    dashboard = generate_html_replay_dashboard(
        episodes,
        eval_report,
        replays_dir / "replay_dashboard.html",
        replay_pngs=replay_pngs,
        comparison_pngs=comp_pngs,
        max_questions=args.max_questions,
    )
    print(f"Generated {len(replay_pngs)} PNG replays and HTML dashboard: {dashboard}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    # demo
    p_demo = sub.add_parser("demo", help="Run full self-contained synthetic 5-condition benchmark + replays")
    p_demo.add_argument("--output", default="runs/demo-v2")
    p_demo.add_argument("--budget", type=int, default=20)
    p_demo.add_argument("--max-frames", type=int, default=4)
    p_demo.add_argument("--confidence-threshold", type=float, default=0.80)
    p_demo.add_argument("--no-early-stop", action="store_true")
    p_demo.add_argument("--no-micro-focus", action="store_true")
    p_demo.add_argument("--conditions", nargs="*", choices=[c.value for c in ALL_CONDITIONS])
    p_demo.set_defaults(func=cmd_demo)

    # run
    p_run = sub.add_parser("run", help="Run HM3D multi-condition evaluation with Habitat-Sim")
    p_run.add_argument("--split", choices=("development", "test"), default="development")
    p_run.add_argument("--run", required=True)
    p_run.add_argument("--backend", choices=("cuda", "vllm", "openai", "mock"), default="vllm")
    p_run.add_argument("--model", default="models/workstation-qwen3-vl-8b")
    p_run.add_argument("--api-base", default=None)
    p_run.add_argument("--api-key", default=None)
    p_run.add_argument("--max-pixels", type=int, default=960 * 540)
    p_run.add_argument("--habitat-python", default="runs/habitat-env/bin/python")
    p_run.add_argument("--test-manifest", default="data/hm3d_test_v1.json")
    p_run.add_argument("--plan", default="data/hm3d_episode_plan.json")
    p_run.add_argument("--references", default="data/raw/route-a/open-eqa-v0.json")
    p_run.add_argument("--question-id", action="append", default=[])
    p_run.add_argument("--conditions", nargs="*", choices=[c.value for c in ALL_CONDITIONS])
    p_run.add_argument("--budget", type=int, default=20)
    p_run.add_argument("--max-frames", type=int, default=6)
    p_run.add_argument("--seed", type=int, default=17)
    p_run.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent episode workers for vLLM continuous batching (e.g. --workers 3)",
    )
    p_run.add_argument(
        "--random-seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional list of seeds for B1_random variance reporting (e.g. --random-seeds 17 42 99)",
    )
    p_run.add_argument("--confidence-threshold", type=float, default=0.80)
    p_run.add_argument("--no-early-stop", action="store_true", help="Ablation: force full 20-action budget")
    p_run.add_argument("--no-micro-focus", action="store_true", help="Ablation: disable 1-2 step micro-focus")
    p_run.add_argument("--no-crop-zoom", action="store_true", help="Ablation: disable BBox Crop & Zoom verification")
    p_run.add_argument("--no-visual-frontier", action="store_true", help="Ablation: disable B3 visual frontier chooser")
    p_run.add_argument("--no-final-rerank", action="store_true", help="Ablation: skip dedicated final batch rerank on B2/B3")
    p_run.add_argument("--uniform-b1", action="store_true", help="Use v1 uniform 4-frame sampling on B1")
    p_run.add_argument("--allow-pitch", action="store_true", help="Enable LookUp/LookDown in Habitat")
    p_run.set_defaults(func=cmd_run)

    # calibrate
    p_cal = sub.add_parser("calibrate", help="Calibrate early-stopping confidence threshold on dev split")
    p_cal.add_argument("--eval-json", required=True)
    p_cal.add_argument("--condition", default="B3_semantic_map")
    p_cal.add_argument("--alpha", type=float, default=0.15, help="Max conformal false-early-stop rate")
    p_cal.add_argument("--budget", type=int, default=20)
    p_cal.add_argument("--output", required=True)
    p_cal.set_defaults(func=cmd_calibrate)

    # evaluate
    p_ev = sub.add_parser("evaluate", help="Score a saved run with OpenEQA LLM-Match and failure taxonomy")
    p_ev.add_argument("--run", required=True)
    p_ev.add_argument("--references", default="data/raw/route-a/open-eqa-v0.json")
    p_ev.add_argument("--test-manifest", default="data/hm3d_test_v1.json")
    p_ev.add_argument("--judge-backend", choices=("none", "openai", "vllm", "mock"), default="none")
    p_ev.add_argument("--judge-model", default="gpt-4o-mini")
    p_ev.add_argument("--judge-api-base", default=None)
    p_ev.add_argument("--judge-api-key", default=None)
    p_ev.add_argument("--audit-sample", type=int, default=30)
    p_ev.add_argument("--output", default=None)
    p_ev.set_defaults(func=cmd_evaluate)

    # replay
    p_rep = sub.add_parser("replay", help="Generate PNG replays and interactive HTML dashboard")
    p_rep.add_argument("--run", required=True)
    p_rep.add_argument("--eval-json", default=None)
    p_rep.add_argument("--max-questions", type=int, default=12)
    p_rep.add_argument("--output", default=None)
    p_rep.set_defaults(func=cmd_replay)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
