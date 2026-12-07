"""Dual-objective (Relevance + Visual Diversity) Keyframe Evidence Buffer.

Directly fixes the v1 uniform-sampling failure where 24/25 captured evidence frames were dropped.
Uses Maximal Marginal Relevance (MMR) over normalized 16x16 RGB thumbnails + VLM relevance/condition scores.
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image

from active_eqa.backends.base import VLMBackend
from active_eqa.parsing import clamp_float
from active_eqa.prompts import build_batch_relevance_prompt
from active_eqa.schemas import EvidenceFrame, StepObservation, TargetSpec, TelemetryStats


def compute_thumbnail_vector(image_path: str | Path, size: int = 16) -> list[float]:
    """Compute a normalized RGB thumbnail descriptor for fast perceptual deduplication."""
    p = Path(image_path)
    if not p.is_file():
        return []
    with Image.open(p) as img:
        thumb = img.convert("RGB").resize((size, size), Image.Resampling.BOX)
        raw = list(thumb.tobytes())
    return [b / 255.0 for b in raw]


def visual_distance(vec_a: list[float], vec_b: list[float]) -> float:
    """Mean absolute RGB distance in [0.0, 1.0] between two thumbnail vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 1.0
    return sum(abs(a - b) for a, b in zip(vec_a, vec_b)) / len(vec_a)


def crop_target_region(
    image_path: str | Path,
    bbox_norm: tuple[float, float, float, float],
    output_path: str | Path,
    *,
    margin: float = 0.22,
    max_area_ratio: float = 0.72,
    min_crop_px: int = 128,
) -> Path | None:
    """Crop a padded high-resolution close-up around normalized bbox (x1, y1, x2, y2).

    Returns the saved crop Path, or None if the box already covers most of the image
    (so zooming adds no value) or the source image is unavailable.
    """
    src = Path(image_path)
    if not src.is_file():
        return None
    x1, y1, x2, y2 = bbox_norm
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.02 or bh <= 0.02 or (bw * bh) >= max_area_ratio:
        return None

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        w, h = img.size
        pad_x = bw * margin
        pad_y = bh * margin
        cx1 = max(0.0, x1 - pad_x)
        cy1 = max(0.0, y1 - pad_y)
        cx2 = min(1.0, x2 + pad_x)
        cy2 = min(1.0, y2 + pad_y)

        px1 = max(0, int(round(cx1 * w)))
        py1 = max(0, int(round(cy1 * h)))
        px2 = min(w, int(round(cx2 * w)))
        py2 = min(h, int(round(cy2 * h)))

        # Enforce minimum pixel dimensions while keeping box centered
        if px2 - px1 < min_crop_px and w >= min_crop_px:
            mid = (px1 + px2) // 2
            half = min_crop_px // 2
            px1 = max(0, min(w - min_crop_px, mid - half))
            px2 = px1 + min_crop_px
        if py2 - py1 < min_crop_px and h >= min_crop_px:
            mid = (py1 + py2) // 2
            half = min_crop_px // 2
            py1 = max(0, min(h - min_crop_px, mid - half))
            py2 = py1 + min_crop_px

        if px2 <= px1 or py2 <= py1:
            return None

        cropped = img.crop((px1, py1, px2, py2))
        # Preserve optional synthetic PNG metadata if present so offline tests stay vision-aware
        pnginfo = None
        if "visible_scene_json" in img.info:
            from PIL.PngImagePlugin import PngInfo

            pnginfo = PngInfo()
            pnginfo.add_text("visible_scene_json", str(img.info["visible_scene_json"]))
        if pnginfo is not None:
            cropped.save(out, pnginfo=pnginfo)
        else:
            cropped.save(out)
    return out


class EvidenceBuffer:
    """Online keyframe store with perceptual deduplication and MMR evidence selection."""

    def __init__(self, *, dedup_threshold: float = 0.025) -> None:
        self.dedup_threshold = dedup_threshold
        self._frames: dict[int, EvidenceFrame] = {}

    def add(
        self,
        obs: StepObservation,
        *,
        relevance_score: float = 0.0,
        condition_match: float = 0.0,
        observation_note: str = "",
        detected_objects: list[str] | None = None,
        room_guess: str = "",
    ) -> EvidenceFrame:
        vec = compute_thumbnail_vector(obs.image_path)
        frame = EvidenceFrame(
            step=obs.step,
            image_path=obs.image_path,
            sha256=obs.sha256,
            pose=obs.pose,
            relevance_score=max(0.0, min(1.0, relevance_score)),
            condition_match=max(0.0, min(1.0, condition_match)),
            observation_note=observation_note,
            detected_objects=list(detected_objects or []),
            room_guess=room_guess,
            thumbnail_vec=vec,
        )
        self._frames[obs.step] = frame
        return frame

    def update_score(
        self,
        step: int,
        *,
        relevance_score: float,
        condition_match: float | None = None,
        observation_note: str | None = None,
        detected_objects: list[str] | None = None,
        room_guess: str | None = None,
    ) -> None:
        frame = self._frames.get(step)
        if frame is None:
            return
        frame.relevance_score = max(frame.relevance_score, max(0.0, min(1.0, relevance_score)))
        if condition_match is not None:
            frame.condition_match = max(frame.condition_match, max(0.0, min(1.0, condition_match)))
        if observation_note:
            frame.observation_note = observation_note
        if detected_objects:
            frame.detected_objects = detected_objects
        if room_guess:
            frame.room_guess = room_guess

    def all_frames(self) -> list[EvidenceFrame]:
        return [self._frames[s] for s in sorted(self._frames)]

    def distinct_frames(self) -> list[EvidenceFrame]:
        """Deduplicate exact hash duplicates and same-pose/heading near-identical views, keeping highest scored."""
        ordered = self.all_frames()
        kept: list[EvidenceFrame] = []
        for cand in ordered:
            duplicate_idx = None
            cand_key = (
                round(cand.pose.x / 0.25),
                round(cand.pose.z / 0.25),
                int(((cand.pose.yaw_deg % 360.0) + 45.0) // 90.0) % 4,
            )
            for idx, existing in enumerate(kept):
                if cand.sha256 == existing.sha256:
                    duplicate_idx = idx
                    break
                exist_key = (
                    round(existing.pose.x / 0.25),
                    round(existing.pose.z / 0.25),
                    int(((existing.pose.yaw_deg % 360.0) + 45.0) // 90.0) % 4,
                )
                if cand_key == exist_key and visual_distance(cand.thumbnail_vec, existing.thumbnail_vec) < self.dedup_threshold:
                    duplicate_idx = idx
                    break
            if duplicate_idx is None:
                kept.append(cand)
            else:
                if cand.relevance_score > kept[duplicate_idx].relevance_score:
                    kept[duplicate_idx] = cand
        return kept

    def rescore_unscored_frames(
        self,
        question: str,
        spec: TargetSpec,
        backend: VLMBackend,
        *,
        batch_size: int = 4,
        telemetry: TelemetryStats | None = None,
        only_unscored: bool = True,
    ) -> None:
        """Batch-score distinct frames with the dedicated relevance ranker (fair across B1/B2/B3)."""
        distinct = self.distinct_frames()
        if only_unscored:
            distinct = [f for f in distinct if f.relevance_score <= 0.0]
        for offset in range(0, len(distinct), batch_size):
            chunk = distinct[offset : offset + batch_size]
            prompt = build_batch_relevance_prompt(question, spec, len(chunk))
            parsed, _ = backend.generate_json(
                prompt,
                [f.image_path for f in chunk],
                max_new_tokens=96,
                temperature=0.0,
                tag="rank_frames",
                telemetry=telemetry,
            )
            scores = parsed.get("scores") if isinstance(parsed, dict) else None
            if isinstance(scores, list) and len(scores) == len(chunk):
                for frame, raw_score in zip(chunk, scores):
                    new_score = clamp_float(raw_score, 0.0, 1.0, default=0.0)
                    if only_unscored:
                        frame.relevance_score = new_score
                        frame.condition_match = new_score
                    else:
                        # Trust dedicated comparative batch ranker (0.90) so final frame selection matches B1 quality
                        frame.relevance_score = round(0.90 * new_score + 0.10 * frame.relevance_score, 4)
                        frame.condition_match = round(0.90 * new_score + 0.10 * frame.condition_match, 4)

    def select_top_k(
        self,
        k: int = 4,
        *,
        lambda_relevance: float = 0.72,
    ) -> list[EvidenceFrame]:
        """Select top-K keyframes using Maximal Marginal Relevance (relevance + visual diversity).

        Always preserves the single highest-scoring frame first, then balances high question
        relevance against complementary viewpoint diversity to avoid wasting slots on near-duplicates.
        Returns frames sorted chronologically by step index.
        """
        candidates = self.distinct_frames()
        if len(candidates) <= k:
            return sorted(candidates, key=lambda f: f.step)

        def quality(f: EvidenceFrame) -> float:
            return 0.7 * f.relevance_score + 0.3 * f.condition_match

        # Seed with the strongest evidence frame
        best_first = max(candidates, key=lambda f: (quality(f), -f.step))
        selected = [best_first]
        remaining = [f for f in candidates if f.step != best_first.step]

        while len(selected) < k and remaining:
            best_cand = None
            best_mmr = -math.inf
            for cand in remaining:
                min_dist = min(visual_distance(cand.thumbnail_vec, s.thumbnail_vec) for s in selected)
                # Normalize distance roughly into [0, 1] (typical indoor frame diff is 0.05..0.35)
                diversity = min(1.0, min_dist / 0.25)
                mmr = lambda_relevance * quality(cand) + (1.0 - lambda_relevance) * diversity
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_cand = cand
            assert best_cand is not None
            selected.append(best_cand)
            remaining = [f for f in remaining if f.step != best_cand.step]

        return sorted(selected, key=lambda f: f.step)

    def max_relevance(self) -> float:
        if not self._frames:
            return 0.0
        return max(f.relevance_score for f in self._frames.values())
