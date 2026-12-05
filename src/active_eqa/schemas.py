"""Typed data contracts shared across backends, planner, mapper, evaluator, and replay."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


DEFAULT_BUDGET = 20
DEFAULT_MOVE_M = 0.25
DEFAULT_TURN_DEG = 90.0
ALLOWED_ACTIONS = ("MoveAhead", "RotateLeft", "RotateRight", "LookUp", "LookDown")
CORE_ACTIONS = ("MoveAhead", "RotateLeft", "RotateRight")


class ConditionName(str, Enum):
    B0_START = "B0_start"
    B1_RANDOM = "B1_random"
    B1_FRONTIER = "B1_frontier"
    B2_GUIDED = "B2_guided"
    B3_SEMANTIC_MAP = "B3_semantic_map"


@dataclass(frozen=True)
class Pose:
    """Agent 3D pose in Habitat coordinates (x-right, y-up, -z-forward)."""

    position_xyz: tuple[float, float, float]
    rotation_wxyz: tuple[float, float, float, float]

    @property
    def x(self) -> float:
        return self.position_xyz[0]

    @property
    def y(self) -> float:
        return self.position_xyz[1]

    @property
    def z(self) -> float:
        return self.position_xyz[2]

    @property
    def yaw_rad(self) -> float:
        """Extract heading angle in radians around the Y-up axis (0 faces -Z)."""
        w, x, y, z = self.rotation_wxyz
        # Forward vector of Habitat agent (0, 0, -1) rotated by quaternion q = (w, x, y, z)
        fx = -2.0 * (x * z + w * y)
        fz = -(1.0 - 2.0 * (x * x + y * y))
        return math.atan2(fx, -fz)

    @property
    def yaw_deg(self) -> float:
        return math.degrees(self.yaw_rad) % 360.0

    def forward_xz(self) -> tuple[float, float]:
        """Unit forward direction vector on the horizontal XZ plane."""
        yaw = self.yaw_rad
        return (math.sin(yaw), -math.cos(yaw))

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_xyz": list(self.position_xyz),
            "rotation_wxyz": list(self.rotation_wxyz),
            "yaw_deg": round(self.yaw_deg, 2),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Pose":
        pos = data.get("position_xyz") or data.get("position")
        rot = data.get("rotation_wxyz")
        return cls(
            position_xyz=(float(pos[0]), float(pos[1]), float(pos[2])),
            rotation_wxyz=(float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])),
        )


@dataclass
class StepObservation:
    """One environment step output returned by Habitat or SyntheticEnv."""

    step: int
    image_path: str
    sha256: str
    pose: Pose
    action_taken: str | None = None
    collided: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "image": self.image_path,
            "sha256": self.sha256,
            "action": self.action_taken,
            "collided": self.collided if self.step > 0 else None,
            "position": list(self.pose.position_xyz),
            "rotation_wxyz": list(self.pose.rotation_wxyz),
            "yaw_deg": round(self.pose.yaw_deg, 2),
            "metadata": self.metadata,
        }


@dataclass
class TargetSpec:
    """Structured target-condition representation produced by CATI."""

    question: str
    targets: list[str]
    conditions: list[str]
    expected_rooms: list[str]
    query_type: str  # presence | attribute | counting | location | state | open
    reasoning: str = ""
    raw_response: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary_prompt(self) -> str:
        t_str = ", ".join(self.targets) if self.targets else "(infer from question)"
        c_str = "; ".join(self.conditions) if self.conditions else "none"
        r_str = ", ".join(self.expected_rooms) if self.expected_rooms else "any room"
        return (
            f"Targets: [{t_str}] | Semantic conditions: [{c_str}] | "
            f"Likely rooms: [{r_str}] | Query type: {self.query_type}"
        )


@dataclass
class EvidenceFrame:
    """One candidate visual observation scored for relevance and diversity."""

    step: int
    image_path: str
    sha256: str
    pose: Pose
    relevance_score: float = 0.0  # 0.0 to 1.0
    condition_match: float = 0.0  # 0.0 to 1.0
    observation_note: str = ""
    detected_objects: list[str] = field(default_factory=list)
    room_guess: str = ""
    thumbnail_vec: list[float] = field(default_factory=list)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "image": self.image_path,
            "sha256": self.sha256,
            "pose": self.pose.to_dict(),
            "relevance_score": round(self.relevance_score, 4),
            "condition_match": round(self.condition_match, 4),
            "observation_note": self.observation_note,
            "detected_objects": self.detected_objects,
            "room_guess": self.room_guess,
        }


@dataclass
class VerificationResult:
    """Reason-before-answering evidence sufficiency & answer verification."""

    sufficient: bool
    confidence: float  # calibrated or verbalized [0.0, 1.0]
    answer: str
    cited_frame_index: int  # 1-based index into supplied frames; 0 if unknown
    cited_step: int | None
    conditions_verified: bool
    reasoning: str = ""
    needs_micro_focus: bool = False
    focus_direction: str | None = None  # MoveAhead | RotateLeft | RotateRight | LookUp | LookDown | None
    valid_json: bool = True
    raw_response: str = ""
    target_present: bool = True
    target_bbox: tuple[float, float, float, float] | None = None
    used_crop_zoom: bool = False
    crop_image_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ActionDecision:
    """Logged agent decision at one planning cycle."""

    step: int
    phase: str  # cati | scan | explore | frontier | micro_focus | verify | answer
    proposed_action: str | None
    executed_actions: list[str]
    reason: str
    target_frontier_xz: tuple[float, float] | None = None
    observation_note: str = ""
    relevance_score: float = 0.0
    confidence: float = 0.0
    raw_response: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "phase": self.phase,
            "proposed_action": self.proposed_action,
            "executed_actions": self.executed_actions,
            "reason": self.reason,
            "target_frontier_xz": list(self.target_frontier_xz) if self.target_frontier_xz else None,
            "observation_note": self.observation_note,
            "relevance_score": round(self.relevance_score, 4),
            "confidence": round(self.confidence, 4),
            "raw_response": self.raw_response,
        }


@dataclass
class VLMResponse:
    """Normalized response returned by every VLMBackend."""

    text: str
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    peak_vram_gib: float = 0.0
    model_id: str = ""
    retries: int = 0
    tag: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TelemetryStats:
    """Aggregated cost & observability ledger for one episode."""

    total_calls: int = 0
    total_latency_s: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    peak_vram_gib: float = 0.0
    json_parse_failures: int = 0
    retries: int = 0
    calls_by_tag: dict[str, int] = field(default_factory=dict)

    def record(self, resp: VLMResponse, *, parse_ok: bool = True) -> None:
        self.total_calls += 1
        self.total_latency_s = round(self.total_latency_s + resp.latency_s, 4)
        self.total_prompt_tokens += resp.prompt_tokens
        self.total_completion_tokens += resp.completion_tokens
        self.peak_vram_gib = max(self.peak_vram_gib, resp.peak_vram_gib)
        self.retries += resp.retries
        if not parse_ok:
            self.json_parse_failures += 1
        tag = resp.tag or "untagged"
        self.calls_by_tag[tag] = self.calls_by_tag.get(tag, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeResult:
    """Complete self-contained artifact for one (question, condition) episode."""

    question_id: str
    question: str
    scene_id: str
    start_id: str
    condition: str
    budget: int
    actions_used: int
    stopped_early: bool
    stop_reason: str
    collisions: int
    answer: str
    confidence: float
    valid_answer_json: bool
    cited_step: int | None
    selected_steps: list[int]
    selected_images: list[str]
    selected_hashes: list[str]
    answer_reasoning: str
    raw_answer: str
    target_spec: dict[str, Any] | None
    trace: list[dict[str, Any]]
    decisions: list[dict[str, Any]]
    evidence_summary: list[dict[str, Any]]
    semantic_map_snapshot: dict[str, Any] | None
    telemetry: dict[str, Any]
    navigation_s: float
    total_s: float
    model_id: str
    allow_early_stop: bool = True
    used_crop_zoom: bool = False
    target_bbox: list[float] | None = None
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
