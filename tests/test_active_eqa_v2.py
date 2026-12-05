"""Comprehensive unit & end-to-end tests for Active EQA v2 architecture."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from active_eqa.agent.cati import extract_target_spec
from active_eqa.agent.evidence import EvidenceBuffer, crop_target_region
from active_eqa.agent.policies import ActiveEQAAgent, AgentConfig, _run_ctv_verification
from active_eqa.agent.stopping import CalibratedStopper, StoppingConfig, calibrate_stopping_threshold
from active_eqa.backends import MockVLMBackend, create_backend
from active_eqa.env.synthetic import SyntheticRoomEnv, build_demo_episodes
from active_eqa.evaluation import (
    OpenEQAJudge,
    classify_failure,
    evaluate_episodes,
    export_human_audit_sample,
    render_markdown_report,
    rule_match_score,
    save_evaluation_artifacts,
)
from active_eqa.mapping.semantic_map import (
    OBSTACLE,
    VISITED,
    SpatialSemanticMap,
    turn_actions_between,
    yaw_deg_to_cardinal,
)
from active_eqa.parsing import (
    canonicalize_action,
    extract_json_object,
    parse_grounded_answer,
    parse_normalized_bbox,
)
from active_eqa.runner import EpisodeJob, load_hm3d_jobs, run_resumable_batch
from active_eqa.schemas import (
    ConditionName,
    EvidenceFrame,
    Pose,
    StepObservation,
    TargetSpec,
    TelemetryStats,
    VerificationResult,
)
from active_eqa.viz import (
    generate_html_replay_dashboard,
    render_condition_comparison_png,
    render_episode_replay_png,
)


class ParsingAndBackendTest(unittest.TestCase):
    def test_extract_json_handles_fences_prose_and_trailing_comma(self):
        raw = 'Thinking: looks blue.\n```json\n{"answer": "blue", "frame": 2,}\n```'
        obj = extract_json_object(raw)
        self.assertEqual(obj, {"answer": "blue", "frame": 2})

        ans, frame, conf, _, valid = parse_grounded_answer(
            '{"answer":"dark blue","frame":3,"confidence":88,"reasoning":"clear view"}', 4
        )
        self.assertTrue(valid)
        self.assertEqual(ans, "dark blue")
        self.assertEqual(frame, 3)
        self.assertAlmostEqual(conf, 0.88, places=2)

    def test_json_retry_telemetry(self):
        backend = MockVLMBackend(scripted=["not json at all", '{"ok": true}'])
        tel = TelemetryStats()
        parsed, resp = backend.generate_json("Return JSON", telemetry=tel, tag="unit")
        self.assertEqual(parsed, {"ok": True})
        self.assertEqual(resp.retries, 1)
        self.assertEqual(tel.total_calls, 1)
        self.assertEqual(tel.retries, 1)
        self.assertEqual(tel.json_parse_failures, 0)

    def test_action_canonicalization(self):
        allowed = ("MoveAhead", "RotateLeft", "RotateRight")
        self.assertEqual(canonicalize_action("move_forward", allowed), "MoveAhead")
        self.assertEqual(canonicalize_action("turn left", allowed), "RotateLeft")
        self.assertIsNone(canonicalize_action("JumpUp", allowed))


class SemanticMapAndPlannerTest(unittest.TestCase):
    def test_occupancy_obstacle_frontier_and_astar_detour(self):
        smap = SpatialSemanticMap(origin_xz=(0.0, 0.0), resolution_m=0.25)
        pose_north = Pose((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))  # yaw=0 -> North (0, -1)
        smap.update_from_step(pose_north, action=None, collided=False)
        # Collide going North -> marks (0, -1) as obstacle
        smap.update_from_step(pose_north, action="MoveAhead", collided=True)
        self.assertEqual(smap.grid[(0, -1)], OBSTACLE)
        self.assertEqual(smap.grid[(0, 0)], VISITED)

        # Add high-relevance observation facing East (90 deg)
        pose_east = Pose((0.0, 0.0, 0.0), (0.7071068, 0.0, -0.7071068, 0.0))
        self.assertEqual(yaw_deg_to_cardinal(pose_east.yaw_deg), 1)
        smap.add_semantic_observation(
            step=1,
            pose=pose_east,
            room="kitchen",
            objects=["microwave", "oven"],
            note="Microwave visible down east corridor",
            relevance=0.85,
            condition_match=0.85,
            image_path="step-01.png",
            sha256="abc",
        )
        frontiers = smap.extract_frontiers(pose_north, expected_rooms=["kitchen"], max_candidates=4)
        self.assertTrue(frontiers)
        # Blocked cell (0, -1) must NOT be proposed as a frontier
        self.assertNotIn((0, -1), [f.cell for f in frontiers])
        # East frontier (1, 0) should rank highest due to semantic propagation
        self.assertEqual(frontiers[0].cell, (1, 0))
        self.assertEqual(frontiers[0].planned_actions, ["RotateRight", "MoveAhead"])
        self.assertEqual(turn_actions_between(0, 3), ["RotateLeft"])


class EvidenceBufferAndStoppingTest(unittest.TestCase):
    def test_mmr_deduplicates_and_keeps_top_evidence_plus_diverse_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            colors = [(20, 20, 20), (20, 20, 20), (220, 40, 40), (40, 210, 40), (40, 60, 220)]
            relevances = [0.10, 0.15, 0.95, 0.50, 0.48]
            buf = EvidenceBuffer(dedup_threshold=0.03)
            for step, (rgb, rel) in enumerate(zip(colors, relevances)):
                p = root / f"s{step}.png"
                Image.new("RGB", (64, 64), rgb).save(p)
                obs = StepObservation(
                    step=step,
                    image_path=str(p),
                    sha256=f"h{step}",
                    pose=Pose((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
                )
                buf.add(obs, relevance_score=rel, condition_match=rel)

            distinct = buf.distinct_frames()
            # Steps 0 and 1 are identical pixels -> deduplicated keeping higher-relevance step 1
            self.assertEqual(len(distinct), 4)
            self.assertIn(1, [f.step for f in distinct])
            self.assertNotIn(0, [f.step for f in distinct])

            top3 = buf.select_top_k(k=3)
            self.assertIn(2, [f.step for f in top3])  # Best evidence frame MUST be preserved

    def test_conformal_calibration_and_budget_aware_stopping(self):
        dev_records = [
            {"confidence": 0.95, "correct": True, "actions_used": 3},
            {"confidence": 0.92, "correct": True, "actions_used": 4},
            {"confidence": 0.88, "correct": True, "actions_used": 5},
            {"confidence": 0.86, "correct": True, "actions_used": 6},
            {"confidence": 0.84, "correct": True, "actions_used": 4},
            {"confidence": 0.82, "correct": True, "actions_used": 5},
            {"confidence": 0.81, "correct": True, "actions_used": 6},
            {"confidence": 0.70, "correct": False, "actions_used": 2},
            {"confidence": 0.65, "correct": False, "actions_used": 2},
            {"confidence": 0.60, "correct": False, "actions_used": 3},
        ]
        cal = calibrate_stopping_threshold(dev_records, max_false_stop_rate=0.20, budget=20)
        self.assertGreaterEqual(cal["calibrated_threshold"], 0.72)
        self.assertLessEqual(cal["calibrated_threshold"], 0.86)

        cfg = StoppingConfig(base_confidence_threshold=0.82, late_budget_relaxation=0.12)
        self.assertAlmostEqual(cfg.effective_threshold(5, 20), 0.82)
        self.assertLess(cfg.effective_threshold(19, 20), 0.82)

        stopper = CalibratedStopper(cfg)
        ver = VerificationResult(
            sufficient=True,
            confidence=0.88,
            answer="blue",
            cited_frame_index=1,
            cited_step=3,
            conditions_verified=True,
        )
        ok, _ = stopper.should_stop(ver, actions_used=3, budget=20)
        self.assertTrue(ok)


class EndToEndPipelineTest(unittest.TestCase):
    def test_full_five_conditions_eval_failure_taxonomy_and_replays(self):
        specs = build_demo_episodes()[:3]
        spec_map = {s.question_id: s for s in specs}
        jobs = [
            EpisodeJob(
                question_id=s.question_id,
                question=s.question,
                scene_id=s.scene_id,
                start_id=s.start_id,
                start_pose=Pose((s.start_xz[0], 0.05, s.start_xz[1]), (1.0, 0.0, 0.0, 0.0)),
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

        backend = create_backend("mock")
        conditions = [
            ConditionName.B0_START,
            ConditionName.B1_RANDOM,
            ConditionName.B1_FRONTIER,
            ConditionName.B2_GUIDED,
            ConditionName.B3_SEMANTIC_MAP,
        ]
        cfg = AgentConfig(budget=20, max_answer_frames=4, stopping=StoppingConfig(base_confidence_threshold=0.80))

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"

            def env_factory(job: EpisodeJob, _cond: ConditionName, frames_dir: Path):
                return SyntheticRoomEnv(spec_map[job.question_id], frames_dir, budget=20)

            episodes = run_resumable_batch(
                jobs=jobs,
                conditions=conditions,
                backend=backend,
                agent_config=cfg,
                run_dir=run_dir,
                env_factory=env_factory,
                verbose=False,
            )
            self.assertEqual(len(episodes), len(jobs) * len(conditions))

            # Resuming the exact same run must skip all episodes cleanly
            resumed = run_resumable_batch(
                jobs=jobs,
                conditions=conditions,
                backend=backend,
                agent_config=cfg,
                run_dir=run_dir,
                env_factory=env_factory,
                verbose=False,
            )
            self.assertEqual(len(resumed), len(episodes))

            refs = {s.question_id: s.reference_answers for s in specs}
            report = evaluate_episodes(episodes, refs, judge=OpenEQAJudge(backend))
            self.assertEqual(set(report["summary"]), {c.value for c in conditions})
            # Guided/SemanticMap should beat Start-only and save actions via early stopping
            b0 = report["summary"]["B0_start"]
            b3 = report["summary"]["B3_semantic_map"]
            self.assertGreaterEqual(b3["llm_match_pct"], b0["llm_match_pct"])
            self.assertLess(b3["mean_actions"], 20.0)

            artifacts = save_evaluation_artifacts(report, run_dir / "eval")
            self.assertTrue(artifacts["markdown"].is_file())
            self.assertTrue(artifacts["csv"].is_file())
            audit_csv = export_human_audit_sample(report["rows"], run_dir / "eval" / "audit.csv", sample_size=6)
            self.assertTrue(audit_csv.is_file())

            # Test PNG and interactive HTML replay rendering
            q0_eps = [ep for ep in episodes if ep["question_id"] == jobs[0].question_id]
            comp_png = render_condition_comparison_png(
                q0_eps, run_dir / "replays" / "comp.png", reference_answers=jobs[0].reference_answers, floorplan=jobs[0].floorplan
            )
            ep_png = render_episode_replay_png(
                q0_eps[-1], run_dir / "replays" / "b3.png", reference_answers=jobs[0].reference_answers, floorplan=jobs[0].floorplan
            )
            html_dash = generate_html_replay_dashboard(
                episodes,
                report,
                run_dir / "replays" / "dashboard.html",
                replay_pngs={(jobs[0].question_id, q0_eps[-1]["condition"]): str(ep_png)},
                comparison_pngs={jobs[0].question_id: str(comp_png)},
            )
            self.assertTrue(comp_png.is_file() and comp_png.stat().st_size > 1000)
            self.assertTrue(ep_png.is_file() and ep_png.stat().st_size > 1000)
            self.assertTrue(html_dash.is_file() and "Active Embodied QA" in html_dash.read_text(encoding="utf-8"))

    def test_hm3d_manifest_loading_preserves_frozen_59_and_12_dev(self):
        test_jobs = load_hm3d_jobs(
            split="test",
            test_manifest=ROOT / "data" / "hm3d_test_v1.json",
            plan_path=ROOT / "data" / "hm3d_episode_plan.json",
            references_path=None,
        )
        dev_jobs = load_hm3d_jobs(
            split="development",
            test_manifest=ROOT / "data" / "hm3d_test_v1.json",
            plan_path=ROOT / "data" / "hm3d_episode_plan.json",
            references_path=None,
        )
        self.assertEqual(len(test_jobs), 59)
        self.assertEqual(len(dev_jobs), 12)

    def test_failure_taxonomy_and_rule_match(self):
        self.assertEqual(
            classify_failure(
                correct=False,
                valid_json=True,
                stopped_early=True,
                trajectory_has_evidence=False,
                selected_has_evidence=False,
                citation_has_evidence=False,
            ),
            "stopped_too_early",
        )
        self.assertEqual(
            classify_failure(
                correct=False,
                valid_json=True,
                stopped_early=False,
                trajectory_has_evidence=True,
                selected_has_evidence=False,
                citation_has_evidence=False,
            ),
            "evidence_dropped_by_selection",
        )
        self.assertEqual(
            classify_failure(
                correct=False,
                valid_json=True,
                stopped_early=False,
                trajectory_has_evidence=True,
                selected_has_evidence=True,
                citation_has_evidence=True,
            ),
            "saw_but_misread",
        )
        sigma, _ = rule_match_score("two", ["2"])
        self.assertEqual(sigma, 5)
        sigma_abs, _ = rule_match_score("unknown", ["blue"])
        self.assertEqual(sigma_abs, 1)


class V21AccuracyUpgradesTest(unittest.TestCase):
    def test_bbox_parsing_and_highres_crop_zoom(self):
        self.assertEqual(parse_normalized_bbox([200, 300, 600, 750]), (0.2, 0.3, 0.6, 0.75))
        self.assertEqual(parse_normalized_bbox([0.1, 0.2, 0.5, 0.6]), (0.1, 0.2, 0.5, 0.6))
        self.assertIsNone(parse_normalized_bbox([500, 500, 505, 505]))  # too small
        self.assertIsNone(parse_normalized_bbox(None))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "step-01.png"
            Image.new("RGB", (960, 540), (40, 80, 140)).save(img_path)

            # Sub-frame box should produce a high-res crop
            crop = crop_target_region(img_path, (0.25, 0.25, 0.55, 0.65), root / "crops" / "c1.png")
            self.assertIsNotNone(crop)
            assert crop is not None
            self.assertTrue(crop.is_file())
            with Image.open(crop) as cropped_img:
                self.assertGreaterEqual(cropped_img.width, 128)
                self.assertLess(cropped_img.width, 960)

            # Nearly full-frame box should skip unnecessary cropping
            skipped = crop_target_region(img_path, (0.0, 0.0, 0.95, 0.95), root / "crops" / "c2.png")
            self.assertIsNone(skipped)

    def test_target_presence_gate_and_crop_zoom_rejection(self):
        stopper = CalibratedStopper(StoppingConfig(base_confidence_threshold=0.80, require_target_present=True))
        hallucinated = VerificationResult(
            sufficient=True,
            confidence=0.95,
            answer="A circular window",
            cited_frame_index=1,
            cited_step=2,
            conditions_verified=True,
            target_present=False,
        )
        ok, reason = stopper.should_stop(hallucinated, actions_used=3, budget=20)
        self.assertFalse(ok)
        self.assertEqual(reason, "target_not_grounded")

        # Crop & Zoom rejecting a false positive prevents hallucinated early stop
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "step-02.png"
            Image.new("RGB", (960, 540), (100, 100, 100)).save(img_path)
            frame = EvidenceFrame(
                step=2,
                image_path=str(img_path),
                sha256="abc",
                pose=Pose((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
                relevance_score=0.85,
            )
            spec = TargetSpec(
                question="What is on top of the washing machine?",
                targets=["washing machine", "dryer"],
                conditions=["on top of washing machine"],
                expected_rooms=["laundry room"],
                query_type="location",
            )
            scripted_backend = MockVLMBackend(
                scripted=[
                    json.dumps(
                        {
                            "reasoning": "Looks like a round thing",
                            "target_present": True,
                            "target_bbox": [300, 200, 600, 500],
                            "conditions_verified": True,
                            "sufficient": True,
                            "confidence": 0.95,
                            "answer": "A circular window",
                            "frame": 1,
                        }
                    ),
                    json.dumps(
                        {
                            "reasoning": "Close-up shows a living-room window, no washing machine.",
                            "target_present": False,
                            "conditions_verified": False,
                            "sufficient": False,
                            "confidence": 0.15,
                            "answer": "unknown",
                            "keep_citation": False,
                        }
                    ),
                ]
            )
            tel = TelemetryStats()
            ver = _run_ctv_verification(
                question=spec.question,
                spec=spec,
                selected_frames=[frame],
                backend=scripted_backend,
                telemetry=tel,
                is_final_answer=False,
                enable_crop_zoom=True,
            )
            self.assertTrue(ver.used_crop_zoom)
            self.assertFalse(ver.sufficient)
            self.assertFalse(ver.target_present)
            self.assertEqual(ver.answer, "unknown")
            self.assertEqual(tel.calls_by_tag.get("crop_zoom"), 1)

    def test_visual_frontier_anchor_and_multiseed_b1_variance(self):
        specs = build_demo_episodes()[:2]
        spec_map = {s.question_id: s for s in specs}
        jobs = [
            EpisodeJob(
                question_id=s.question_id,
                question=s.question,
                scene_id=s.scene_id,
                start_id=s.start_id,
                start_pose=Pose((s.start_xz[0], 0.05, s.start_xz[1]), (1.0, 0.0, 0.0, 0.0)),
                reference_answers=s.reference_answers,
            )
            for s in specs
        ]
        backend = create_backend("mock")
        cfg = AgentConfig(
            budget=20,
            max_answer_frames=6,
            enable_crop_zoom=True,
            enable_visual_frontier=True,
            rerank_guided_final=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "multiseed"

            def env_factory(job: EpisodeJob, _cond: ConditionName, frames_dir: Path):
                return SyntheticRoomEnv(spec_map[job.question_id], frames_dir, budget=20)

            episodes = run_resumable_batch(
                jobs=jobs,
                conditions=[ConditionName.B1_RANDOM, ConditionName.B3_SEMANTIC_MAP],
                backend=backend,
                agent_config=cfg,
                run_dir=run_dir,
                env_factory=env_factory,
                random_seeds=[17, 42, 99],
                verbose=False,
            )
            # 2 questions * (3 seeds for B1_random + 1 for B3_semantic_map) = 8 episodes
            self.assertEqual(len(episodes), 8)
            refs = {s.question_id: s.reference_answers for s in specs}
            report = evaluate_episodes(episodes, refs, judge=OpenEQAJudge(backend))
            b1_summary = report["summary"]["B1_random"]
            self.assertEqual(b1_summary["seed_count"], 3)
            self.assertIn("llm_match_std_pct", b1_summary)
            md = render_markdown_report(report)
            self.assertIn("±", md)

        # Verify SpatialSemanticMap attaches directional RGB anchor views to frontiers
        smap = SpatialSemanticMap(origin_xz=(0.0, 0.0), resolution_m=0.25)
        pose_north = Pose((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
        smap.update_from_step(pose_north, action=None, collided=False)
        smap.add_semantic_observation(
            step=0,
            pose=pose_north,
            room="hallway",
            objects=["doorway"],
            note="Corridor north",
            relevance=0.6,
            condition_match=0.5,
            image_path="step-00.png",
            sha256="h0",
        )
        frontiers = smap.extract_frontiers(pose_north, max_candidates=4)
        north_f = next((f for f in frontiers if f.cell == (0, -1)), None)
        self.assertIsNotNone(north_f)
        assert north_f is not None
        self.assertEqual(north_f.anchor_step, 0)
        self.assertEqual(north_f.anchor_image_path, "step-00.png")


if __name__ == "__main__":
    unittest.main()
