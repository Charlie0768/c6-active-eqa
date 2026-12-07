"""Unified 5-condition Active EQA agent orchestrator (B0, B1_random, B1_frontier, B2_guided, B3_semantic_map)."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any

from pathlib import Path

from active_eqa.agent.cati import extract_target_spec
from active_eqa.agent.evidence import EvidenceBuffer, crop_target_region
from active_eqa.agent.stopping import CalibratedStopper, StoppingConfig, answers_agree
from active_eqa.backends.base import VLMBackend
from active_eqa.env.base import EmbodiedEnv
from active_eqa.mapping.semantic_map import (
    SpatialSemanticMap,
    turn_actions_between,
    yaw_deg_to_cardinal,
)
from active_eqa.parsing import (
    canonicalize_action,
    clamp_float,
    coerce_bool,
    coerce_str_list,
    parse_grounded_answer,
    parse_normalized_bbox,
)
from active_eqa.prompts import (
    build_crop_zoom_prompt,
    build_navigation_prompt,
    build_panoramic_scan_prompt,
    build_verification_prompt,
    build_visual_frontier_prompt,
)
from active_eqa.schemas import (
    CORE_ACTIONS,
    DEFAULT_BUDGET,
    ActionDecision,
    ConditionName,
    EpisodeResult,
    StepObservation,
    TargetSpec,
    TelemetryStats,
    VerificationResult,
)


@dataclass
class AgentConfig:
    """Shared fair-comparison configuration fixed across all conditions."""

    budget: int = DEFAULT_BUDGET
    max_answer_frames: int = 4
    seed: int = 17
    allowed_actions: tuple[str, ...] = CORE_ACTIONS
    stopping: StoppingConfig = None  # type: ignore[assignment]
    semantic_frontier_weight: float = 0.50
    enable_micro_focus: bool = True
    enable_crop_zoom: bool = True
    enable_visual_frontier: bool = True
    rerank_guided_final: bool = True
    rank_b1_frames: bool = True  # Fair evidence retrieval for B1/Frontier (set False to replicate v1 uniform)

    def __post_init__(self) -> None:
        if self.stopping is None:
            self.stopping = StoppingConfig()


def _run_ctv_verification(
    *,
    question: str,
    spec: TargetSpec,
    selected_frames: list[Any],
    backend: VLMBackend,
    telemetry: TelemetryStats,
    memory_notes: list[dict[str, Any]] | None = None,
    allow_micro_focus: bool = False,
    is_final_answer: bool = False,
    enable_crop_zoom: bool = True,
    allowed_actions: tuple[str, ...] = CORE_ACTIONS,
    tag: str = "verify",
) -> VerificationResult:
    """Condition-Guided Target Verification (CTV) + 2D BBox Grounding + Optional Crop & Zoom."""
    allow_pitch = any(a in allowed_actions for a in ("LookUp", "LookDown"))
    prompt = build_verification_prompt(
        question,
        spec,
        len(selected_frames),
        memory_notes=memory_notes,
        allow_micro_focus=allow_micro_focus,
        is_final_answer=is_final_answer,
        allow_pitch=allow_pitch,
    )
    parsed, resp = backend.generate_json(
        prompt,
        [f.image_path for f in selected_frames],
        max_new_tokens=260,
        temperature=0.0,
        tag=tag,
        telemetry=telemetry,
    )
    answer, frame_idx, confidence, reasoning, valid = parse_grounded_answer(resp.text, len(selected_frames))
    steps = [f.step for f in selected_frames]
    cited_step = steps[frame_idx - 1] if valid and 1 <= frame_idx <= len(steps) else None

    if isinstance(parsed, dict):
        sufficient = coerce_bool(parsed.get("sufficient"), default=(answer.casefold() != "unknown" and valid))
        cond_ok = coerce_bool(parsed.get("conditions_verified"), default=sufficient)
        target_present = coerce_bool(
            parsed.get("target_present"),
            default=(answer.casefold() != "unknown" and valid),
        )
        target_bbox = parse_normalized_bbox(parsed.get("target_bbox"))
        needs_focus = coerce_bool(parsed.get("needs_micro_focus"), default=False)
        focus_dir = canonicalize_action(parsed.get("focus_direction"), allowed_actions)
    else:
        sufficient = valid and answer.casefold() != "unknown"
        cond_ok = sufficient
        target_present = sufficient
        target_bbox = None
        needs_focus = False
        focus_dir = None

    used_crop = False
    crop_path_str: str | None = None

    # Stage 2: High-resolution Crop & Zoom verification when a sub-frame target_bbox is grounded
    if (
        enable_crop_zoom
        and valid
        and cited_step is not None
        and target_bbox is not None
        and answer.casefold() not in ("unknown", "unsure", "")
        and 1 <= frame_idx <= len(selected_frames)
    ):
        cited_frame = selected_frames[frame_idx - 1]
        src_img = Path(cited_frame.image_path)
        crop_out = src_img.parent / "crops" / f"crop_{tag}_step{cited_frame.step:02d}.png"
        saved_crop = crop_target_region(src_img, target_bbox, crop_out)
        if saved_crop is not None:
            zoom_prompt = build_crop_zoom_prompt(
                question,
                spec,
                initial_answer=answer,
                initial_reasoning=reasoning,
                is_final_answer=is_final_answer,
            )
            z_parsed, z_resp = backend.generate_json(
                zoom_prompt,
                [str(src_img), str(saved_crop)],
                max_new_tokens=220,
                temperature=0.0,
                tag="crop_zoom",
                telemetry=telemetry,
            )
            if isinstance(z_parsed, dict):
                used_crop = True
                crop_path_str = str(saved_crop)
                z_ans_raw = z_parsed.get("answer")
                z_ans = " ".join(str(z_ans_raw).strip().split()) if isinstance(z_ans_raw, str) and z_ans_raw.strip() else answer
                z_target_present = coerce_bool(z_parsed.get("target_present"), default=target_present)
                z_cond_ok = coerce_bool(z_parsed.get("conditions_verified"), default=cond_ok)
                z_suff = coerce_bool(z_parsed.get("sufficient"), default=sufficient)
                z_keep = coerce_bool(z_parsed.get("keep_citation"), default=True)
                z_conf = clamp_float(z_parsed.get("confidence", confidence), 0.0, 1.0, default=confidence)
                z_reason = str(z_parsed.get("reasoning", "")).strip()[:400]

                if z_ans.casefold() in ("unknown", "unsure", "cannot determine", "not visible") or (
                    not is_final_answer and not z_target_present
                ):
                    answer = "unknown"
                    frame_idx = 0
                    cited_step = None
                    sufficient = False
                    target_present = z_target_present
                    cond_ok = z_cond_ok
                    confidence = min(z_conf, 0.35)
                else:
                    answer = z_ans
                    target_present = z_target_present
                    cond_ok = z_cond_ok
                    sufficient = z_suff and z_keep
                    confidence = z_conf
                    if not z_keep:
                        frame_idx = 0
                        cited_step = None
                if z_reason:
                    reasoning = f"[Zoom] {z_reason}"[:400]
                resp_text = f"{resp.text}\n[CROP_ZOOM]\n{z_resp.text}"
            else:
                resp_text = resp.text
        else:
            resp_text = resp.text
    else:
        resp_text = resp.text

    return VerificationResult(
        sufficient=sufficient and answer.casefold() != "unknown" and cited_step is not None,
        confidence=confidence,
        answer=answer,
        cited_frame_index=frame_idx,
        cited_step=cited_step,
        conditions_verified=cond_ok,
        reasoning=reasoning,
        needs_micro_focus=needs_focus,
        focus_direction=focus_dir,
        valid_json=valid,
        raw_response=resp_text,
        target_present=target_present,
        target_bbox=target_bbox,
        used_crop_zoom=used_crop,
        crop_image_path=crop_path_str,
    )


class ActiveEQAAgent:
    """Runs any of the 5 experimental conditions under identical budget, model, and logging contracts."""

    def __init__(self, backend: VLMBackend, config: AgentConfig | None = None) -> None:
        self.backend = backend
        self.config = config or AgentConfig()
        self.stopper = CalibratedStopper(self.config.stopping)

    def run_episode(
        self,
        *,
        env: EmbodiedEnv,
        question_id: str,
        question: str,
        scene_id: str,
        start_id: str,
        condition: ConditionName | str,
    ) -> EpisodeResult:
        cond = ConditionName(condition) if not isinstance(condition, ConditionName) else condition
        t_start = time.perf_counter()
        telemetry = TelemetryStats()
        decisions: list[ActionDecision] = []
        evidence = EvidenceBuffer()
        observations: list[StepObservation] = []

        obs0 = env.reset()
        observations.append(obs0)
        evidence.add(obs0)

        smap: SpatialSemanticMap | None = None
        if cond in (ConditionName.B1_FRONTIER, ConditionName.B3_SEMANTIC_MAP):
            smap = SpatialSemanticMap(origin_xz=(obs0.pose.x, obs0.pose.z))
            smap.update_from_step(obs0.pose, action=None, collided=False)

        # CATI structured target-condition extraction for guided conditions (and B1/Frontier ranking)
        spec: TargetSpec
        if cond in (ConditionName.B2_GUIDED, ConditionName.B3_SEMANTIC_MAP):
            spec = extract_target_spec(question, self.backend, telemetry=telemetry)
            decisions.append(
                ActionDecision(
                    step=0,
                    phase="cati",
                    proposed_action=None,
                    executed_actions=[],
                    reason=spec.summary_prompt(),
                    raw_response=spec.raw_response,
                )
            )
        else:
            # Lightweight non-VLM spec so B0 / B1_random / B1_frontier stay strictly question-agnostic in nav
            from active_eqa.agent.cati import fallback_target_spec

            spec = fallback_target_spec(question)

        nav_start = time.perf_counter()
        stopped_early = False
        stop_reason = "budget_exhausted"
        early_verification: VerificationResult | None = None

        if cond == ConditionName.B0_START:
            stop_reason = "start_view_only"
        elif cond == ConditionName.B1_RANDOM:
            self._explore_random(env, observations, evidence, decisions)
        elif cond == ConditionName.B1_FRONTIER:
            assert smap is not None
            self._explore_geometric_frontier(env, smap, observations, evidence, decisions)
        elif cond in (ConditionName.B2_GUIDED, ConditionName.B3_SEMANTIC_MAP):
            stopped_early, stop_reason, early_verification = self._explore_guided(
                env=env,
                question=question,
                spec=spec,
                smap=smap,
                observations=observations,
                evidence=evidence,
                decisions=decisions,
                telemetry=telemetry,
                use_semantic_map=(cond == ConditionName.B3_SEMANTIC_MAP),
            )

        env.stop()
        nav_s = round(time.perf_counter() - nav_start, 4)

        # Final evidence selection & grounded answering
        if early_verification is not None and stopped_early:
            selected = evidence.select_top_k(self.config.max_answer_frames)
            # Ensure the cited step from early verification is in selected_steps
            if early_verification.cited_step is not None and all(
                f.step != early_verification.cited_step for f in selected
            ):
                cited_frame = next(
                    (f for f in evidence.all_frames() if f.step == early_verification.cited_step), None
                )
                if cited_frame is not None:
                    selected = sorted((selected[: self.config.max_answer_frames - 1] + [cited_frame]), key=lambda f: f.step)
            final_ver = early_verification
        else:
            if cond in (ConditionName.B1_RANDOM, ConditionName.B1_FRONTIER) and self.config.rank_b1_frames:
                evidence.rescore_unscored_frames(
                    question, spec, self.backend, telemetry=telemetry, only_unscored=True
                )
            elif (
                cond in (ConditionName.B2_GUIDED, ConditionName.B3_SEMANTIC_MAP)
                and self.config.rerank_guided_final
                and len(evidence.distinct_frames()) > self.config.max_answer_frames
            ):
                # Fairly rerank all distinct frames with the dedicated comparative batch ranker
                evidence.rescore_unscored_frames(
                    question, spec, self.backend, telemetry=telemetry, only_unscored=False
                )

            if cond == ConditionName.B0_START:
                selected = evidence.all_frames()[:1]
            elif cond in (ConditionName.B1_RANDOM, ConditionName.B1_FRONTIER) and not self.config.rank_b1_frames:
                # Replicate v1 uniform spacing if explicitly requested for ablation
                used = len(observations) - 1
                idxs = sorted({round(i * used / 3) for i in range(4)}) if used >= 3 else list(range(used + 1))
                by_step = {f.step: f for f in evidence.all_frames()}
                selected = [by_step[i] for i in idxs if i in by_step]
            else:
                selected = evidence.select_top_k(self.config.max_answer_frames)

            memory_notes = (
                smap.notes_for_steps([f.step for f in selected])
                if (smap is not None and cond == ConditionName.B3_SEMANTIC_MAP)
                else None
            )
            final_ver = _run_ctv_verification(
                question=question,
                spec=spec,
                selected_frames=selected,
                backend=self.backend,
                telemetry=telemetry,
                memory_notes=memory_notes,
                allow_micro_focus=False,
                is_final_answer=True,
                enable_crop_zoom=self.config.enable_crop_zoom,
                allowed_actions=self.config.allowed_actions,
                tag="b0_answer" if cond == ConditionName.B0_START else "answer",
            )
            decisions.append(
                ActionDecision(
                    step=observations[-1].step,
                    phase="answer",
                    proposed_action=None,
                    executed_actions=[],
                    reason=(
                        f"Final grounded answer (conf={final_ver.confidence:.2f}, "
                        f"cited={final_ver.cited_step}, zoom={final_ver.used_crop_zoom})"
                    ),
                    confidence=final_ver.confidence,
                    raw_response=final_ver.raw_response,
                )
            )

        actions_used = len(observations) - 1
        collisions = sum(1 for o in observations[1:] if o.collided)
        total_s = round(time.perf_counter() - t_start, 4)

        return EpisodeResult(
            question_id=question_id,
            question=question,
            scene_id=scene_id,
            start_id=start_id,
            condition=cond.value,
            budget=self.config.budget,
            actions_used=actions_used,
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            collisions=collisions,
            answer=final_ver.answer,
            confidence=round(final_ver.confidence, 4),
            valid_answer_json=final_ver.valid_json,
            cited_step=final_ver.cited_step,
            selected_steps=[f.step for f in selected],
            selected_images=[f.image_path for f in selected],
            selected_hashes=[f.sha256 for f in selected],
            answer_reasoning=final_ver.reasoning,
            raw_answer=final_ver.raw_response,
            target_spec=spec.to_dict() if cond in (ConditionName.B2_GUIDED, ConditionName.B3_SEMANTIC_MAP) else None,
            trace=[o.to_dict() for o in observations],
            decisions=[d.to_dict() for d in decisions],
            evidence_summary=[f.to_public_dict() for f in evidence.all_frames()],
            semantic_map_snapshot=smap.to_snapshot() if smap is not None else None,
            telemetry=telemetry.to_dict(),
            navigation_s=nav_s,
            total_s=total_s,
            model_id=self.backend.model_id,
            allow_early_stop=self.config.stopping.allow_early_stop,
            used_crop_zoom=final_ver.used_crop_zoom,
            target_bbox=list(final_ver.target_bbox) if final_ver.target_bbox else None,
            seed=self.config.seed,
        )

    def _execute_action(
        self,
        env: EmbodiedEnv,
        action: str,
        observations: list[StepObservation],
        evidence: EvidenceBuffer,
        smap: SpatialSemanticMap | None,
    ) -> StepObservation:
        obs = env.step(action)
        observations.append(obs)
        evidence.add(obs)
        if smap is not None:
            smap.update_from_step(obs.pose, action=action, collided=obs.collided)
        return obs

    def _explore_random(
        self,
        env: EmbodiedEnv,
        observations: list[StepObservation],
        evidence: EvidenceBuffer,
        decisions: list[ActionDecision],
    ) -> None:
        rng = random.Random(self.config.seed)
        seq = rng.choices(CORE_ACTIONS, k=self.config.budget)
        for act in seq:
            obs = self._execute_action(env, act, observations, evidence, None)
            decisions.append(
                ActionDecision(
                    step=obs.step,
                    phase="explore",
                    proposed_action=act,
                    executed_actions=[act],
                    reason=f"seeded_random(seed={self.config.seed})",
                )
            )

    def _explore_geometric_frontier(
        self,
        env: EmbodiedEnv,
        smap: SpatialSemanticMap,
        observations: list[StepObservation],
        evidence: EvidenceBuffer,
        decisions: list[ActionDecision],
    ) -> None:
        """True question-agnostic Geometric Frontier-Based Exploration (FBE) over 2D occupancy grid."""
        # Initial 3-turn 360-degree scan at start so local views are covered cleanly
        for _ in range(min(3, self.config.budget)):
            obs = self._execute_action(env, "RotateLeft", observations, evidence, smap)
            decisions.append(
                ActionDecision(
                    step=obs.step,
                    phase="scan",
                    proposed_action="RotateLeft",
                    executed_actions=["RotateLeft"],
                    reason="initial_360_geometric_scan",
                )
            )

        while len(observations) - 1 < self.config.budget:
            cur = observations[-1]
            # Nearest geometric frontier (semantic_weight=0.0 -> purely distance-driven)
            frontiers = smap.extract_frontiers(cur.pose, max_candidates=4, semantic_weight=0.0)
            if frontiers and frontiers[0].planned_actions:
                target = frontiers[0]
                executed: list[str] = []
                for act in target.planned_actions:
                    if len(observations) - 1 >= self.config.budget:
                        break
                    nxt = self._execute_action(env, act, observations, evidence, smap)
                    executed.append(act)
                    if nxt.collided:
                        break
                decisions.append(
                    ActionDecision(
                        step=observations[-1].step,
                        phase="frontier",
                        proposed_action=target.planned_actions[0],
                        executed_actions=executed,
                        reason=f"nearest_geometric_frontier(dist={target.distance_steps})",
                        target_frontier_xz=target.world_xz,
                    )
                )
            else:
                # Explore unseen headings at current cell or step forward
                unseen = smap.unseen_headings_at(cur.pose)
                act = "RotateRight"
                if unseen:
                    turns = turn_actions_between(yaw_deg_to_cardinal(cur.pose.yaw_deg), unseen[0])
                    act = turns[0] if turns else "MoveAhead"
                nxt = self._execute_action(env, act, observations, evidence, smap)
                decisions.append(
                    ActionDecision(
                        step=nxt.step,
                        phase="frontier",
                        proposed_action=act,
                        executed_actions=[act],
                        reason="frontier_fallback_unseen_heading",
                    )
                )

    def _explore_guided(
        self,
        *,
        env: EmbodiedEnv,
        question: str,
        spec: TargetSpec,
        smap: SpatialSemanticMap | None,
        observations: list[StepObservation],
        evidence: EvidenceBuffer,
        decisions: list[ActionDecision],
        telemetry: TelemetryStats,
        use_semantic_map: bool,
    ) -> tuple[bool, str, VerificationResult | None]:
        """Multi-phase active search: 360° Scan -> Guided/Frontier Nav -> Micro-Focus -> CTV Early Stop."""
        budget = self.config.budget

        # Phase 1: 3-turn 360-degree panoramic scan (costs 3 actions; covers all 4 cardinal views!)
        scan_obs = [observations[0]]
        for _ in range(min(3, budget)):
            scan_obs.append(self._execute_action(env, "RotateLeft", observations, evidence, smap))

        scan_prompt = build_panoramic_scan_prompt(question, spec, len(scan_obs))
        parsed_scan, scan_resp = self.backend.generate_json(
            scan_prompt,
            [o.image_path for o in scan_obs],
            max_new_tokens=320,
            temperature=0.0,
            tag="scan",
            telemetry=telemetry,
        )

        best_view_idx = 1
        max_scan_rel = 0.0
        views_data = parsed_scan.get("views") if isinstance(parsed_scan, dict) else None
        if isinstance(views_data, list) and len(views_data) == len(scan_obs):
            for idx, (o, vinfo) in enumerate(zip(scan_obs, views_data), 1):
                if not isinstance(vinfo, dict):
                    continue
                rel = clamp_float(vinfo.get("relevance"), 0.0, 1.0, default=0.1)
                objs = coerce_str_list(vinfo.get("objects"), max_items=4)
                room = str(vinfo.get("room", "unknown")).strip() or "unknown"
                note = str(vinfo.get("note", "")).strip()[:160]
                evidence.update_score(
                    o.step,
                    relevance_score=rel,
                    condition_match=rel,
                    observation_note=note,
                    detected_objects=objs,
                    room_guess=room,
                )
                if smap is not None:
                    smap.add_semantic_observation(
                        step=o.step,
                        pose=o.pose,
                        room=room,
                        objects=objs,
                        note=note,
                        relevance=rel,
                        condition_match=rel,
                        image_path=o.image_path,
                        sha256=o.sha256,
                    )
                if rel > max_scan_rel:
                    max_scan_rel = rel
                    best_view_idx = idx
            if isinstance(parsed_scan, dict) and type(parsed_scan.get("best_view")) is int:
                bv = parsed_scan["best_view"]
                if 1 <= bv <= len(scan_obs):
                    best_view_idx = bv

        decisions.append(
            ActionDecision(
                step=observations[-1].step,
                phase="scan",
                proposed_action=None,
                executed_actions=["RotateLeft"] * (len(scan_obs) - 1),
                reason=f"panoramic_scan(best_view={best_view_idx}, max_rel={max_scan_rel:.2f})",
                relevance_score=max_scan_rel,
                raw_response=scan_resp.text,
            )
        )

        # Early CTV verification immediately after 360 scan if strong evidence is already visible!
        micro_focus_used = 0
        post_scan_focus_act: str | None = None
        post_scan_ver: VerificationResult | None = None
        if self.stopper.should_trigger_verification(max_scan_rel, len(observations) - 1):
            selected = evidence.select_top_k(self.config.max_answer_frames)
            mem_notes = smap.notes_for_steps([f.step for f in selected]) if (smap and use_semantic_map) else None
            ver = _run_ctv_verification(
                question=question,
                spec=spec,
                selected_frames=selected,
                backend=self.backend,
                telemetry=telemetry,
                memory_notes=mem_notes,
                allow_micro_focus=self.config.enable_micro_focus,
                is_final_answer=False,
                enable_crop_zoom=self.config.enable_crop_zoom,
                allowed_actions=self.config.allowed_actions,
                tag="verify",
            )
            post_scan_ver = ver
            should_stop, stop_reason = self.stopper.should_stop(ver, actions_used=len(observations) - 1, budget=budget)
            decisions.append(
                ActionDecision(
                    step=observations[-1].step,
                    phase="verify",
                    proposed_action=None,
                    executed_actions=[],
                    reason=f"post_scan_verify: {stop_reason} (zoom={ver.used_crop_zoom})",
                    confidence=ver.confidence,
                    raw_response=ver.raw_response,
                )
            )
            if should_stop:
                return True, stop_reason, ver

            if self.config.enable_micro_focus:
                post_scan_focus_act = self.stopper.should_micro_focus(
                    ver,
                    actions_left=budget - (len(observations) - 1),
                    micro_focus_used=micro_focus_used,
                    allowed_actions=self.config.allowed_actions,
                )

        # Align camera toward cited frame (if micro-focusing) or best_view from the panoramic scan
        focus_target_obs = scan_obs[best_view_idx - 1]
        if post_scan_focus_act is not None and post_scan_ver is not None and post_scan_ver.cited_step is not None:
            matched_scan = next((o for o in scan_obs if o.step == post_scan_ver.cited_step), None)
            if matched_scan is not None:
                focus_target_obs = matched_scan

        cur_heading = yaw_deg_to_cardinal(observations[-1].pose.yaw_deg)
        desired_heading = yaw_deg_to_cardinal(focus_target_obs.pose.yaw_deg)
        align_turns = turn_actions_between(cur_heading, desired_heading)
        executed_align: list[str] = []
        for turn_act in align_turns:
            if len(observations) - 1 >= budget:
                break
            self._execute_action(env, turn_act, observations, evidence, smap)
            executed_align.append(turn_act)
        if executed_align:
            decisions.append(
                ActionDecision(
                    step=observations[-1].step,
                    phase="explore",
                    proposed_action=executed_align[0],
                    executed_actions=executed_align,
                    reason=f"align_to_best_scan_view({best_view_idx})",
                )
            )

        # Execute post-scan approach / Micro-Focus so promising targets spotted during 360 scan get a close-up view
        if post_scan_focus_act is not None and len(observations) - 1 < budget:
            micro_focus_used += 1
            nxt = self._execute_action(env, post_scan_focus_act, observations, evidence, smap)
            evidence.update_score(nxt.step, relevance_score=max(max_scan_rel, 0.78), condition_match=max_scan_rel)
            decisions.append(
                ActionDecision(
                    step=nxt.step,
                    phase="micro_focus",
                    proposed_action=post_scan_focus_act,
                    executed_actions=[post_scan_focus_act],
                    reason=f"post_scan_micro_focus({micro_focus_used}/{self.config.stopping.max_micro_focus_steps})",
                    relevance_score=max_scan_rel,
                    confidence=post_scan_ver.confidence if post_scan_ver else 0.0,
                )
            )
        elif max_scan_rel >= 0.65 and len(observations) - 1 < budget:
            # Move 2 steps closer toward the strongest panoramic view for multi-view confirmation before stopping
            approach_executed: list[str] = []
            for _ in range(min(2, budget - (len(observations) - 1))):
                nxt = self._execute_action(env, "MoveAhead", observations, evidence, smap)
                approach_executed.append("MoveAhead")
                evidence.update_score(nxt.step, relevance_score=max(max_scan_rel, 0.75), condition_match=max_scan_rel)
                if nxt.collided:
                    break
            if approach_executed:
                decisions.append(
                    ActionDecision(
                        step=observations[-1].step,
                        phase="micro_focus",
                        proposed_action="MoveAhead",
                        executed_actions=approach_executed,
                        reason=f"post_scan_approach_confirm(best_view={best_view_idx}, rel={max_scan_rel:.2f})",
                        relevance_score=max_scan_rel,
                    )
                )

        # Phase 2: Iterative Question-Guided / Semantic-Frontier Exploration with Calibrated Early Stop
        consecutive_turns = 0
        last_recovery_turn: str | None = None
        visual_frontier_cooldown = 0
        mid_verify_count = 0
        verify_cooldown = 0
        prior_confirmed_answer: str | None = None
        prior_confirmed_step: int = -1

        while len(observations) - 1 < budget:
            cur = observations[-1]
            actions_left = budget - (len(observations) - 1)
            if visual_frontier_cooldown > 0:
                visual_frontier_cooldown -= 1
            if verify_cooldown > 0:
                verify_cooldown -= 1

            frontiers = []
            map_ctx = None
            frontier_ctx = None
            if use_semantic_map and smap is not None:
                frontiers = smap.extract_frontiers(
                    cur.pose,
                    expected_rooms=spec.expected_rooms,
                    max_candidates=4,
                    semantic_weight=self.config.semantic_frontier_weight,
                )
                map_ctx = smap.format_prompt_context(cur.pose)
                frontier_ctx = smap.format_frontier_prompt(frontiers)

            nav_prompt = build_navigation_prompt(
                question,
                spec,
                actions_left=actions_left,
                collided=cur.collided,
                allowed_actions=self.config.allowed_actions,
                map_context=map_ctx,
                frontier_summary=frontier_ctx,
            )
            parsed, resp = self.backend.generate_json(
                nav_prompt,
                [cur.image_path],
                max_new_tokens=150,
                temperature=0.0,
                tag="navigate",
                telemetry=telemetry,
            )

            rel = 0.0
            cond_match = 0.0
            note = ""
            objs: list[str] = []
            room = "unknown"
            proposed_act: str | None = None
            repeat_steps = 1
            chosen_fid: int | None = None

            if isinstance(parsed, dict):
                rel = clamp_float(parsed.get("relevance"), 0.0, 1.0, default=0.0)
                cond_match = clamp_float(parsed.get("condition_match"), 0.0, 1.0, default=rel)
                note = str(parsed.get("observation", "")).strip()[:160]
                objs = coerce_str_list(parsed.get("objects"), max_items=4)
                room = str(parsed.get("room", "unknown")).strip() or "unknown"
                proposed_act = canonicalize_action(parsed.get("action"), self.config.allowed_actions)
                raw_steps = parsed.get("steps", 1)
                if type(raw_steps) is int and 1 <= raw_steps <= 3:
                    repeat_steps = raw_steps
                raw_fid = parsed.get("chosen_frontier_id")
                if type(raw_fid) is int:
                    chosen_fid = raw_fid
                if coerce_bool(parsed.get("target_visible"), default=False):
                    rel = max(rel, 0.72)

            evidence.update_score(
                cur.step,
                relevance_score=rel,
                condition_match=cond_match,
                observation_note=note,
                detected_objects=objs,
                room_guess=room,
            )
            if smap is not None and use_semantic_map:
                smap.add_semantic_observation(
                    step=cur.step,
                    pose=cur.pose,
                    room=room,
                    objects=objs,
                    note=note,
                    relevance=rel,
                    condition_match=cond_match,
                    image_path=cur.image_path,
                    sha256=cur.sha256,
                )

            # Selective CTV verification when current view looks promising (bounded to avoid redundant calls)
            if (
                verify_cooldown == 0
                and mid_verify_count < self.config.stopping.max_mid_verifications
                and self.stopper.should_trigger_verification(rel, len(observations) - 1)
            ):
                mid_verify_count += 1
                verify_cooldown = 2
                selected = evidence.select_top_k(self.config.max_answer_frames)
                mem_notes = smap.notes_for_steps([f.step for f in selected]) if (smap and use_semantic_map) else None
                ver = _run_ctv_verification(
                    question=question,
                    spec=spec,
                    selected_frames=selected,
                    backend=self.backend,
                    telemetry=telemetry,
                    memory_notes=mem_notes,
                    allow_micro_focus=self.config.enable_micro_focus,
                    is_final_answer=False,
                    enable_crop_zoom=self.config.enable_crop_zoom,
                    allowed_actions=self.config.allowed_actions,
                    tag="verify",
                )
                should_stop, stop_reason = self.stopper.should_stop(
                    ver, actions_used=len(observations) - 1, budget=budget
                )
                if should_stop and self.config.stopping.require_two_view_consensus:
                    if (
                        prior_confirmed_answer is not None
                        and cur.step >= prior_confirmed_step + 2
                        and answers_agree(prior_confirmed_answer, ver.answer)
                    ):
                        stop_reason = f"two_view_consensus_met({ver.confidence:.2f}, steps={prior_confirmed_step}+{cur.step})"
                    elif actions_left >= 3:
                        # First high-confidence view: keep exploring 2-3 more steps to confirm from a second viewpoint
                        prior_confirmed_answer = ver.answer
                        prior_confirmed_step = cur.step
                        should_stop = False
                        stop_reason = f"first_view_confirmed_seeking_second_view(ans={ver.answer!r})"
                decisions.append(
                    ActionDecision(
                        step=cur.step,
                        phase="verify",
                        proposed_action=None,
                        executed_actions=[],
                        reason=f"step_verify: {stop_reason} (zoom={ver.used_crop_zoom})",
                        relevance_score=rel,
                        confidence=ver.confidence,
                        raw_response=ver.raw_response,
                    )
                )
                if should_stop:
                    return True, stop_reason, ver

                # Local 1-2 step Micro-Focus if evidence is partial/ambiguous
                if self.config.enable_micro_focus:
                    focus_act = self.stopper.should_micro_focus(
                        ver,
                        actions_left=actions_left,
                        micro_focus_used=micro_focus_used,
                        allowed_actions=self.config.allowed_actions,
                    )
                    if focus_act is not None and len(observations) - 1 < budget:
                        micro_focus_used += 1
                        nxt = self._execute_action(env, focus_act, observations, evidence, smap)
                        # Inherit high relevance cue so the new close-up gets verified next
                        evidence.update_score(nxt.step, relevance_score=max(rel, 0.78), condition_match=cond_match)
                        decisions.append(
                            ActionDecision(
                                step=nxt.step,
                                phase="micro_focus",
                                proposed_action=focus_act,
                                executed_actions=[focus_act],
                                reason=f"local_micro_focus({micro_focus_used}/{self.config.stopping.max_micro_focus_steps})",
                                relevance_score=rel,
                                confidence=ver.confidence,
                            )
                        )
                        continue

            # Decide concrete action(s): Target Approach > Visual Frontier (B3) > Semantic Frontier (B3) > Direct Guided (B2)
            action_plan: list[str] = []
            target_frontier_xz: tuple[float, float] | None = None
            plan_reason = "guided_action"

            target_approaching = rel >= 0.70 and proposed_act == "MoveAhead" and not cur.collided

            # B3 Visual Frontier Selection: let the VLM pick among real RGB doorway/corridor anchor photos
            if (
                use_semantic_map
                and self.config.enable_visual_frontier
                and frontiers
                and not target_approaching
                and rel < 0.65
                and actions_left >= 3
                and (cur.collided or consecutive_turns >= 2 or visual_frontier_cooldown == 0)
            ):
                visual_cands = []
                seen_imgs: set[str] = set()
                for f in frontiers:
                    if f.anchor_image_path and Path(f.anchor_image_path).is_file() and f.anchor_image_path not in seen_imgs:
                        seen_imgs.add(f.anchor_image_path)
                        visual_cands.append(f)
                if len(visual_cands) >= 2:
                    cands_info = [
                        f"  - Candidate {idx}: near {f.nearest_room}, {f.distance_steps} steps away "
                        f"(map_score={f.utility_score:.2f}"
                        + (f", cue={f.supporting_notes[0]}" if f.supporting_notes else "")
                        + ")"
                        for idx, f in enumerate(visual_cands, 1)
                    ]
                    vf_prompt = build_visual_frontier_prompt(
                        question, spec, cands_info, actions_left=actions_left
                    )
                    vf_parsed, vf_resp = self.backend.generate_json(
                        vf_prompt,
                        [f.anchor_image_path for f in visual_cands if f.anchor_image_path],
                        max_new_tokens=140,
                        temperature=0.0,
                        tag="visual_frontier",
                        telemetry=telemetry,
                    )
                    chosen_idx = vf_parsed.get("chosen_candidate") if isinstance(vf_parsed, dict) else None
                    if type(chosen_idx) is int and 1 <= chosen_idx <= len(visual_cands):
                        picked = visual_cands[chosen_idx - 1]
                        if picked.planned_actions:
                            action_plan = picked.planned_actions[: min(4, actions_left)]
                            target_frontier_xz = picked.world_xz
                            plan_reason = (
                                f"visual_frontier(cand={chosen_idx}/{len(visual_cands)}, "
                                f"ID={picked.frontier_id}, near={picked.nearest_room})"
                            )
                            visual_frontier_cooldown = 2
                            decisions.append(
                                ActionDecision(
                                    step=cur.step,
                                    phase="frontier",
                                    proposed_action=action_plan[0],
                                    executed_actions=[],
                                    reason=f"visual_frontier_choice: {plan_reason}",
                                    target_frontier_xz=target_frontier_xz,
                                    raw_response=vf_resp.text,
                                )
                            )

            if not action_plan and use_semantic_map and frontiers and not target_approaching:
                # B3 frontier-first exploration: follow VLM-selected frontier or highest-utility semantic frontier
                matched = next((f for f in frontiers if f.frontier_id == chosen_fid), None) if chosen_fid is not None else None
                picked = matched if (matched is not None and matched.planned_actions) else frontiers[0]
                if picked is not None and picked.planned_actions:
                    action_plan = picked.planned_actions[: min(4, actions_left)]
                    target_frontier_xz = picked.world_xz
                    plan_reason = f"semantic_frontier(ID={picked.frontier_id}, score={picked.utility_score:.2f})"

            if not action_plan:
                # Collision & oscillation safeguards
                if cur.collided and (proposed_act is None or proposed_act == "MoveAhead"):
                    act = "RotateLeft" if last_recovery_turn == "RotateRight" else "RotateRight"
                    last_recovery_turn = act
                    action_plan = [act]
                    plan_reason = "collision_recovery"
                elif consecutive_turns >= 2 and proposed_act in ("RotateLeft", "RotateRight"):
                    # In B3, route to best frontier instead of spinning in place
                    if use_semantic_map and frontiers and frontiers[0].planned_actions:
                        action_plan = frontiers[0].planned_actions[: min(3, actions_left)]
                        target_frontier_xz = frontiers[0].world_xz
                        plan_reason = "anti_spin_frontier_override"
                    else:
                        action_plan = ["MoveAhead"]
                        plan_reason = "anti_spin_move_ahead"
                else:
                    act = proposed_act or "MoveAhead"
                    reps = repeat_steps if act == "MoveAhead" else 1
                    action_plan = [act] * min(reps, actions_left)
                    plan_reason = "model_guided_action"

            executed: list[str] = []
            for idx_act, act in enumerate(action_plan):
                if len(observations) - 1 >= budget:
                    break
                prev_unseen = (
                    set(smap.unseen_headings_at(observations[-1].pose))
                    if (smap is not None and use_semantic_map)
                    else set()
                )
                nxt = self._execute_action(env, act, observations, evidence, smap)
                executed.append(act)
                if act in ("RotateLeft", "RotateRight"):
                    consecutive_turns += 1
                    # Unseen-heading interrupt: do not blindly U-turn past a newly exposed doorway/view.
                    next_is_turn = (
                        idx_act + 1 < len(action_plan)
                        and action_plan[idx_act + 1] in ("RotateLeft", "RotateRight")
                    )
                    if next_is_turn and yaw_deg_to_cardinal(nxt.pose.yaw_deg) in prev_unseen:
                        break
                else:
                    consecutive_turns = 0
                if nxt.collided:
                    break

            decisions.append(
                ActionDecision(
                    step=observations[-1].step,
                    phase="frontier" if target_frontier_xz else "explore",
                    proposed_action=proposed_act,
                    executed_actions=executed,
                    reason=plan_reason,
                    target_frontier_xz=target_frontier_xz,
                    observation_note=note,
                    relevance_score=rel,
                    raw_response=resp.text,
                )
            )

        return False, "budget_exhausted", None
