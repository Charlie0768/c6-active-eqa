"""Deterministic 2D-to-RGB Synthetic Home Environment for CI, algorithm verification, and offline demos.

Models a multi-room apartment with walls, doorways, obstacles, realistic first-person rendered PNGs,
collision physics, and exact Habitat-compatible (x, y, z) / quaternion poses.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, PngImagePlugin

from active_eqa.env.base import EmbodiedEnv, sha256_file
from active_eqa.schemas import DEFAULT_BUDGET, DEFAULT_MOVE_M, Pose, StepObservation


@dataclass
class SyntheticObject:
    name: str
    x: float
    z: float
    room: str
    color_rgb: tuple[int, int, int]
    visual_fact: str
    is_target: bool = False


@dataclass
class SyntheticEpisodeSpec:
    question_id: str
    question: str
    reference_answers: list[str]
    category: str
    scene_id: str
    start_id: str
    start_xz: tuple[float, float]
    start_yaw_deg: float
    room_bounds: tuple[float, float, float, float]  # xmin, xmax, zmin, zmax
    walls: list[tuple[float, float, float, float]]  # axis-aligned obstacle boxes (xmin, xmax, zmin, zmax)
    objects: list[SyntheticObject]
    room_regions: list[tuple[str, float, float, float, float]] = field(default_factory=list)
    fov_deg: float = 80.0
    max_sight_m: float = 3.2


def _yaw_deg_to_quat_wxyz(yaw_deg: float) -> tuple[float, float, float, float]:
    # Consistent with Pose.yaw_rad: forward (0, 0, -1) rotated around +Y by -yaw_rad
    half = math.radians(-yaw_deg) / 2.0
    return (math.cos(half), 0.0, math.sin(half), 0.0)


class SyntheticRoomEnv(EmbodiedEnv):
    """Physics-consistent multi-room synthetic home simulator with rendered RGB views."""

    def __init__(
        self,
        spec: SyntheticEpisodeSpec,
        run_dir: str | Path,
        *,
        budget: int = DEFAULT_BUDGET,
        move_step_m: float = DEFAULT_MOVE_M,
        turn_deg: float = 90.0,
        image_size: tuple[int, int] = (480, 270),
    ) -> None:
        self.spec = spec
        self.run_dir = Path(run_dir)
        self.budget = budget
        self.move_step_m = move_step_m
        self.turn_deg = turn_deg
        self.image_size = image_size
        self._x = spec.start_xz[0]
        self._z = spec.start_xz[1]
        self._yaw_deg = spec.start_yaw_deg % 360.0
        self._step = 0
        self._frames: list[dict[str, Any]] = []

    def reset(self) -> StepObservation:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._x, self._z = self.spec.start_xz
        self._yaw_deg = self.spec.start_yaw_deg % 360.0
        self._step = 0
        self._frames = []
        return self._render_and_record(action=None, collided=False)

    def step(self, action: str) -> StepObservation:
        if self._step >= self.budget:
            raise RuntimeError("Action budget exhausted")
        self._step += 1
        collided = False
        if action == "RotateLeft":
            self._yaw_deg = (self._yaw_deg - self.turn_deg) % 360.0
        elif action == "RotateRight":
            self._yaw_deg = (self._yaw_deg + self.turn_deg) % 360.0
        elif action == "MoveAhead":
            yaw_rad = math.radians(self._yaw_deg)
            nx = self._x + math.sin(yaw_rad) * self.move_step_m
            nz = self._z - math.cos(yaw_rad) * self.move_step_m
            if self._is_free(nx, nz):
                self._x, self._z = nx, nz
            else:
                collided = True
        elif action in ("LookUp", "LookDown"):
            pass
        else:
            raise ValueError(f"Unsupported action: {action}")
        return self._render_and_record(action=action, collided=collided)

    def stop(self) -> None:
        if self._frames:
            trace = {
                "scene": f"{self.spec.scene_id}.synthetic",
                "budget": self.budget,
                "actions_used": self._step,
                "frames": self._frames,
            }
            (self.run_dir / "trace.json").write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")

    def topdown_map_info(self) -> dict[str, Any]:
        return {
            "room_bounds": list(self.spec.room_bounds),
            "walls": [list(w) for w in self.spec.walls],
            "objects": [
                {"name": o.name, "x": o.x, "z": o.z, "room": o.room, "is_target": o.is_target}
                for o in self.spec.objects
            ],
            "room_regions": [list(r) for r in self.spec.room_regions],
        }

    def _is_free(self, x: float, z: float, margin: float = 0.14) -> bool:
        xmin, xmax, zmin, zmax = self.spec.room_bounds
        if not (xmin + margin <= x <= xmax - margin and zmin + margin <= z <= zmax - margin):
            return False
        for wx0, wx1, wz0, wz1 in self.spec.walls:
            if (wx0 - margin) <= x <= (wx1 + margin) and (wz0 - margin) <= z <= (wz1 + margin):
                return False
        return True

    def _has_line_of_sight(self, tx: float, tz: float) -> bool:
        dist = math.hypot(tx - self._x, tz - self._z)
        steps = max(4, int(dist / 0.08))
        for i in range(1, steps):
            t = i / steps
            px = self._x + (tx - self._x) * t
            pz = self._z + (tz - self._z) * t
            for wx0, wx1, wz0, wz1 in self.spec.walls:
                if wx0 <= px <= wx1 and wz0 <= pz <= wz1:
                    return False
        return True

    def _current_room(self) -> str:
        for name, x0, x1, z0, z1 in self.spec.room_regions:
            if x0 <= self._x <= x1 and z0 <= self._z <= z1:
                return name
        return "hallway"

    def _visible_objects(self) -> list[tuple[SyntheticObject, float, float]]:
        """Return (obj, distance, relative_angle_deg) for objects in camera FOV without occlusion."""
        yaw = math.radians(self._yaw_deg)
        fx, fz = math.sin(yaw), -math.cos(yaw)
        visible = []
        half_fov = self.spec.fov_deg / 2.0
        for obj in self.spec.objects:
            dx, dz = obj.x - self._x, obj.z - self._z
            dist = math.hypot(dx, dz)
            if dist > self.spec.max_sight_m or dist < 1e-4:
                continue
            dot = max(-1.0, min(1.0, (dx * fx + dz * fz) / dist))
            angle = math.degrees(math.acos(dot))
            if angle <= half_fov and self._has_line_of_sight(obj.x, obj.z):
                cross = fx * dz - fz * dx
                signed = angle if cross >= 0 else -angle
                visible.append((obj, dist, signed))
        visible.sort(key=lambda item: item[1], reverse=True)
        return visible

    def _render_and_record(self, *, action: str | None, collided: bool) -> StepObservation:
        w, h = self.image_size
        room = self._current_room()
        room_palettes = {
            "kitchen": ((236, 231, 222), (186, 174, 158)),
            "living room": ((226, 232, 238), (168, 152, 134)),
            "bedroom": ((235, 226, 234), (178, 160, 146)),
            "bathroom": ((220, 236, 238), (190, 200, 204)),
            "hallway": ((228, 224, 218), (162, 154, 142)),
        }
        wall_rgb, floor_rgb = room_palettes.get(room, ((224, 224, 224), (165, 160, 152)))

        img = Image.new("RGB", (w, h), wall_rgb)
        draw = ImageDraw.Draw(img)
        horizon = int(h * 0.56)
        draw.rectangle([0, horizon, w, h], fill=floor_rgb)
        draw.line([(0, horizon), (w, horizon)], fill=(120, 115, 110), width=2)

        # Draw perspective depth cues based on heading & wall proximity
        yaw_rad = math.radians(self._yaw_deg)
        probe_dist = 0.25
        while probe_dist < 3.0 and self._is_free(
            self._x + math.sin(yaw_rad) * probe_dist, self._z - math.cos(yaw_rad) * probe_dist, margin=0.05
        ):
            probe_dist += 0.25
        if probe_dist <= 0.6:
            # Close wall fills center
            draw.rectangle([int(w * 0.08), int(h * 0.12), int(w * 0.92), int(h * 0.88)], outline=(140, 135, 130), width=3)

        visible = self._visible_objects()
        target_in_view = False
        target_distance = 99.0
        target_fact = ""
        vis_names: list[str] = []

        for obj, dist, signed_angle in visible:
            vis_names.append(obj.name)
            cx = int(w * (0.5 + (signed_angle / self.spec.fov_deg)))
            size = int(max(18, min(115, 95 / max(0.55, dist))))
            cy = int(horizon + size * 0.15)
            x0, y0 = max(4, cx - size // 2), max(12, cy - size // 2)
            x1, y1 = min(w - 4, cx + size // 2), min(h - 12, cy + size // 2)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=obj.color_rgb, outline=(30, 30, 30), width=2)
            draw.text((x0 + 4, max(2, y0 - 14)), f"{obj.name} ({dist:.1f}m)", fill=(25, 25, 25))
            if obj.is_target:
                target_in_view = True
                if dist < target_distance:
                    target_distance = dist
                    target_fact = obj.visual_fact

        # Subtle HUD banner at top-left
        draw.rectangle([0, 0, w, 20], fill=(28, 32, 40))
        draw.text(
            (8, 4),
            f"{self.spec.scene_id} | Step {self._step:02d} | {room} | Yaw {self._yaw_deg:05.1f}deg"
            + (" | COLLISION" if collided else ""),
            fill=(235, 240, 245),
        )

        # Determine if agent currently faces an open path toward the target room (realistic visual cue)
        target_objs = [o for o in self.spec.objects if o.is_target]
        leads_to_target = False
        if target_objs and not target_in_view and probe_dist >= 0.75:
            to = target_objs[0]
            dx, dz = to.x - self._x, to.z - self._z
            norm = max(1e-6, math.hypot(dx, dz))
            fx, fz = math.sin(yaw_rad), -math.cos(yaw_rad)
            if (dx * fx + dz * fz) / norm > 0.55:
                leads_to_target = True

        # Store strictly egocentric perception metadata (only what is visible in current RGB frame)
        meta = PngImagePlugin.PngInfo()
        meta.add_text(
            "visible_scene_json",
            json.dumps(
                {
                    "room": room,
                    "visible_objects": vis_names,
                    "target_in_view": target_in_view,
                    "target_distance": round(target_distance, 3) if target_in_view else None,
                    "visible_fact": target_fact if target_in_view else None,
                    "leads_to_target_room": leads_to_target,
                    "caption": (
                        f"Sees {', '.join(vis_names)} in {room}"
                        if vis_names
                        else f"Looking across {room} ({'open path' if probe_dist > 0.75 else 'near wall'})"
                    ),
                }
            ),
        )

        img_path = self.run_dir / f"step-{self._step:02d}.png"
        img.save(img_path, pnginfo=meta)
        digest = sha256_file(img_path)
        pose = Pose(
            position_xyz=(round(self._x, 4), 0.05, round(self._z, 4)),
            rotation_wxyz=_yaw_deg_to_quat_wxyz(self._yaw_deg),
        )
        obs = StepObservation(
            step=self._step,
            image_path=str(img_path.resolve()),
            sha256=digest,
            pose=pose,
            action_taken=action,
            collided=collided,
            metadata={"target_in_view": target_in_view, "target_distance": target_distance if target_in_view else None},
        )
        self._frames.append(obs.to_dict())
        return obs


def build_demo_episodes() -> list[SyntheticEpisodeSpec]:
    """Six representative synthetic home episodes covering local turns, room navigation, and distractors."""
    return [
        SyntheticEpisodeSpec(
            question_id="demo-01-clock",
            question="What color is the clock above the glass door?",
            reference_answers=["blue", "blue clock"],
            category="attribute",
            scene_id="DemoHome_A",
            start_id="start_hall_01",
            start_xz=(0.0, 0.0),
            start_yaw_deg=0.0,
            room_bounds=(-2.5, 2.5, -2.5, 2.5),
            walls=[(-2.5, -1.6, -2.5, -1.6)],
            objects=[
                SyntheticObject("clock", -1.2, 0.0, "living room", (45, 95, 210), "blue", is_target=True),
                SyntheticObject("sofa", 1.3, 0.2, "living room", (170, 145, 115), "beige"),
            ],
            room_regions=[("living room", -2.5, 2.5, -2.5, 2.5)],
        ),
        SyntheticEpisodeSpec(
            question_id="demo-02-microwave",
            question="Where is the microwave in the kitchen?",
            reference_answers=["above the oven", "over the stove"],
            category="location",
            scene_id="DemoHome_B",
            start_id="start_living_02",
            start_xz=(-1.2, 1.0),
            start_yaw_deg=90.0,
            room_bounds=(-2.5, 2.5, -2.5, 2.0),
            walls=[(0.0, 0.25, -2.5, -0.35), (0.0, 0.25, 0.85, 2.0)],  # doorway at z in [-0.35, 0.85]
            objects=[
                SyntheticObject("table", -1.4, -0.8, "living room", (145, 110, 80), "wooden table"),
                SyntheticObject("microwave", 1.6, 0.2, "kitchen", (90, 96, 108), "above the oven", is_target=True),
                SyntheticObject("oven", 1.6, 0.4, "kitchen", (65, 68, 72), "stainless steel"),
            ],
            room_regions=[
                ("living room", -2.5, 0.0, -2.5, 2.0),
                ("kitchen", 0.0, 2.5, -2.5, 2.0),
            ],
        ),
        SyntheticEpisodeSpec(
            question_id="demo-03-mugs",
            question="How many mugs are in the kitchen sink?",
            reference_answers=["2", "two"],
            category="counting",
            scene_id="DemoHome_C",
            start_id="start_kitchen_03",
            start_xz=(0.0, 0.5),
            start_yaw_deg=180.0,
            room_bounds=(-2.0, 2.0, -2.0, 2.0),
            walls=[(-2.0, -0.8, -2.0, -1.2)],
            objects=[
                SyntheticObject("sink", 0.0, -1.0, "kitchen", (175, 190, 200), "2", is_target=True),
                SyntheticObject("chair", 1.2, 0.8, "dining room", (160, 120, 90), "wooden"),
            ],
            room_regions=[
                ("kitchen", -2.0, 2.0, -2.0, 0.2),
                ("dining room", -2.0, 2.0, 0.2, 2.0),
            ],
        ),
        SyntheticEpisodeSpec(
            question_id="demo-04-lamp",
            question="Is the bedside lamp in the bedroom turned on?",
            reference_answers=["yes", "it is on"],
            category="state",
            scene_id="DemoHome_D",
            start_id="start_corridor_04",
            start_xz=(0.0, 1.4),
            start_yaw_deg=0.0,
            room_bounds=(-2.0, 2.0, -2.2, 2.2),
            walls=[(-2.0, -0.55, -0.1, 0.15), (0.65, 2.0, -0.1, 0.15)],
            objects=[
                SyntheticObject("lamp", 0.1, -1.5, "bedroom", (245, 220, 90), "yes", is_target=True),
                SyntheticObject("bed", -0.6, -1.5, "bedroom", (120, 145, 185), "blue duvet"),
            ],
            room_regions=[
                ("hallway", -2.0, 2.0, 0.0, 2.2),
                ("bedroom", -2.0, 2.0, -2.2, 0.0),
            ],
        ),
        SyntheticEpisodeSpec(
            question_id="demo-05-car",
            question="What color is the car in the garage?",
            reference_answers=["dark blue", "blue"],
            category="attribute",
            scene_id="DemoHome_E",
            start_id="start_garage_05",
            start_xz=(0.0, 0.0),
            start_yaw_deg=0.0,
            room_bounds=(-2.4, 2.4, -2.4, 2.4),
            walls=[(-2.4, -1.8, 1.5, 2.4)],
            objects=[
                SyntheticObject("car", 1.35, 0.0, "garage", (28, 52, 130), "dark blue", is_target=True),
                SyntheticObject("shelf", -1.4, -0.6, "garage", (130, 130, 130), "metal shelf"),
            ],
            room_regions=[("garage", -2.4, 2.4, -2.4, 2.4)],
        ),
        SyntheticEpisodeSpec(
            question_id="demo-06-pillow",
            question="Is there a red pillow on the living room sofa?",
            reference_answers=["no"],
            category="presence",
            scene_id="DemoHome_F",
            start_id="start_entry_06",
            start_xz=(-1.0, 0.8),
            start_yaw_deg=270.0,
            room_bounds=(-2.2, 2.2, -2.2, 2.2),
            walls=[(0.2, 2.2, 0.9, 1.2)],
            objects=[
                SyntheticObject("sofa", 0.7, -0.4, "living room", (110, 145, 125), "no", is_target=True),
                SyntheticObject("plant", -1.4, -1.0, "living room", (55, 135, 65), "green plant"),
            ],
            room_regions=[("living room", -2.2, 2.2, -2.2, 2.2)],
        ),
    ]
