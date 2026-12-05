"""RGB-only 2D Occupancy Grid, Topological Frontier Extractor, and Pose-Anchored Semantic Map.

Operates strictly from egocentric RGB observations + agent odometry (x, z, yaw) + collision feedback,
requiring NO depth sensor, NO ground-truth scene mesh, and NO external 3D detector.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any

from active_eqa.schemas import DEFAULT_MOVE_M, Pose

# Discrete cell states
UNKNOWN = 0
FREE = 1
VISITED = 2
OBSTACLE = 3

# 4 cardinal directions matching Habitat's 90-degree turns (0=North/-Z, 1=East/+X, 2=South/+Z, 3=West/-X)
CARDINAL_DELTAS: dict[int, tuple[int, int]] = {
    0: (0, -1),
    1: (1, 0),
    2: (0, 1),
    3: (-1, 0),
}
CARDINAL_NAMES = {0: "North", 1: "East", 2: "South", 3: "West"}


def yaw_deg_to_cardinal(yaw_deg: float) -> int:
    """Snap continuous yaw degrees (0=-Z, 90=+X, 180=+Z, 270=-X) to nearest cardinal index 0..3."""
    return int(((yaw_deg % 360.0) + 45.0) // 90.0) % 4


def turn_actions_between(cur_dir: int, target_dir: int) -> list[str]:
    """Shortest sequence of 90-degree turns from cur_dir to target_dir."""
    diff = (target_dir - cur_dir) % 4
    if diff == 0:
        return []
    if diff == 1:
        return ["RotateRight"]
    if diff == 3:
        return ["RotateLeft"]
    return ["RotateRight", "RotateRight"]


@dataclass
class SemanticObservationNode:
    """One pose-anchored semantic memory entry recorded during exploration."""

    step: int
    cell: tuple[int, int]
    heading: int
    position_xz: tuple[float, float]
    yaw_deg: float
    room: str
    objects: list[str]
    note: str
    relevance: float
    condition_match: float
    image_path: str
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "cell": list(self.cell),
            "heading": CARDINAL_NAMES[self.heading],
            "position_xz": [round(self.position_xz[0], 3), round(self.position_xz[1], 3)],
            "yaw_deg": round(self.yaw_deg, 1),
            "room": self.room,
            "objects": self.objects,
            "note": self.note,
            "relevance": round(self.relevance, 3),
            "condition_match": round(self.condition_match, 3),
        }


@dataclass
class FrontierCandidate:
    """An unexplored navigable boundary cell scored by spatial distance and semantic prior."""

    frontier_id: int
    cell: tuple[int, int]
    world_xz: tuple[float, float]
    distance_steps: int
    semantic_score: float
    utility_score: float
    nearest_room: str
    supporting_notes: list[str] = field(default_factory=list)
    planned_actions: list[str] = field(default_factory=list)
    anchor_step: int | None = None
    anchor_image_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frontier_id": self.frontier_id,
            "cell": list(self.cell),
            "world_xz": [round(self.world_xz[0], 3), round(self.world_xz[1], 3)],
            "distance_steps": self.distance_steps,
            "semantic_score": round(self.semantic_score, 3),
            "utility_score": round(self.utility_score, 3),
            "nearest_room": self.nearest_room,
            "supporting_notes": self.supporting_notes,
            "planned_actions": self.planned_actions,
            "anchor_step": self.anchor_step,
            "anchor_image_path": self.anchor_image_path,
        }


class SpatialSemanticMap:
    """Maintains an online 2D occupancy grid, visited headings, semantic graph, and A* frontier planner."""

    def __init__(self, *, origin_xz: tuple[float, float], resolution_m: float = DEFAULT_MOVE_M) -> None:
        self.origin_x, self.origin_z = origin_xz
        self.resolution_m = resolution_m
        self.grid: dict[tuple[int, int], int] = {(0, 0): VISITED}
        self.visited_headings: set[tuple[int, int, int]] = set()
        self.nodes: list[SemanticObservationNode] = []
        self.path_cells: list[tuple[int, int]] = [(0, 0)]
        self.path_world: list[tuple[float, float]] = [origin_xz]
        self._last_pose: Pose | None = None

    def world_to_cell(self, x: float, z: float) -> tuple[int, int]:
        gx = int(round((x - self.origin_x) / self.resolution_m))
        gz = int(round((z - self.origin_z) / self.resolution_m))
        return (gx, gz)

    def cell_to_world(self, cell: tuple[int, int]) -> tuple[float, float]:
        return (
            self.origin_x + cell[0] * self.resolution_m,
            self.origin_z + cell[1] * self.resolution_m,
        )

    def update_from_step(
        self,
        pose: Pose,
        *,
        action: str | None,
        collided: bool,
    ) -> tuple[int, int]:
        """Update 2D occupancy grid from agent pose and collision signal."""
        cell = self.world_to_cell(pose.x, pose.z)
        heading = yaw_deg_to_cardinal(pose.yaw_deg)
        self.grid[cell] = VISITED
        self.visited_headings.add((cell[0], cell[1], heading))

        if collided and action == "MoveAhead":
            # Mark the blocked forward cell as an obstacle so A* routes around it.
            dx, dz = CARDINAL_DELTAS[heading]
            blocked = (cell[0] + dx, cell[1] + dz)
            if self.grid.get(blocked) != VISITED:
                self.grid[blocked] = OBSTACLE

        if not self.path_cells or self.path_cells[-1] != cell:
            self.path_cells.append(cell)
        self.path_world.append((pose.x, pose.z))
        self._last_pose = pose
        return cell

    def add_semantic_observation(
        self,
        *,
        step: int,
        pose: Pose,
        room: str,
        objects: list[str],
        note: str,
        relevance: float,
        condition_match: float,
        image_path: str,
        sha256: str,
    ) -> SemanticObservationNode:
        """Anchor a VLM semantic perception into the spatial map and mark forward visibility hint."""
        cell = self.world_to_cell(pose.x, pose.z)
        heading = yaw_deg_to_cardinal(pose.yaw_deg)
        self.visited_headings.add((cell[0], cell[1], heading))
        node = SemanticObservationNode(
            step=step,
            cell=cell,
            heading=heading,
            position_xz=(pose.x, pose.z),
            yaw_deg=pose.yaw_deg,
            room=room.strip() or "unknown",
            objects=objects,
            note=note.strip()[:160],
            relevance=max(0.0, min(1.0, relevance)),
            condition_match=max(0.0, min(1.0, condition_match)),
            image_path=image_path,
            sha256=sha256,
        )
        self.nodes.append(node)
        return node

    def unseen_headings_at(self, pose: Pose) -> list[int]:
        """Return cardinal headings not yet observed at the agent's current cell."""
        cell = self.world_to_cell(pose.x, pose.z)
        return [d for d in range(4) if (cell[0], cell[1], d) not in self.visited_headings]

    def extract_frontiers(
        self,
        current_pose: Pose,
        *,
        expected_rooms: list[str] | None = None,
        max_candidates: int = 4,
        semantic_weight: float = 0.65,
    ) -> list[FrontierCandidate]:
        """Identify unknown 4-neighbors of visited cells and score by semantic value & A* cost."""
        cur_cell = self.world_to_cell(current_pose.x, current_pose.z)
        cur_heading = yaw_deg_to_cardinal(current_pose.yaw_deg)
        expected_lower = {r.casefold() for r in (expected_rooms or []) if r}

        frontier_cells: set[tuple[int, int]] = set()
        for cell, state in self.grid.items():
            if state not in (VISITED, FREE):
                continue
            for dx, dz in CARDINAL_DELTAS.values():
                nb = (cell[0] + dx, cell[1] + dz)
                if nb not in self.grid:
                    frontier_cells.add(nb)

        scored: list[FrontierCandidate] = []
        for idx, fcell in enumerate(sorted(frontier_cells), 1):
            actions = self.plan_actions_to(cur_cell, cur_heading, fcell)
            if not actions:
                continue
            dist_steps = len(actions)
            sem_score, nearest_room, notes = self._semantic_prior_for_cell(fcell, expected_lower)
            anchor_step, anchor_img = self._best_anchor_view_for_cell(fcell)
            # Information gain: prefer outward frontiers bordering more unknown space
            unknown_nbs = sum(
                1 for dx, dz in CARDINAL_DELTAS.values()
                if (fcell[0] + dx, fcell[1] + dz) not in self.grid
            )
            info_gain = unknown_nbs / 4.0
            # Forward momentum bonus: avoid unnecessary 180-degree backtracking oscillations
            forward_bonus = 0.08 if actions[0] == "MoveAhead" else 0.0
            dist_factor = 1.0 / (1.0 + 0.18 * dist_steps)
            utility = (
                semantic_weight * sem_score
                + (1.0 - semantic_weight) * (0.65 * dist_factor + 0.35 * info_gain)
                + forward_bonus
            )
            scored.append(
                FrontierCandidate(
                    frontier_id=idx,
                    cell=fcell,
                    world_xz=self.cell_to_world(fcell),
                    distance_steps=dist_steps,
                    semantic_score=sem_score,
                    utility_score=utility,
                    nearest_room=nearest_room,
                    supporting_notes=notes[:2],
                    planned_actions=actions,
                    anchor_step=anchor_step,
                    anchor_image_path=anchor_img,
                )
            )

        scored.sort(key=lambda c: (-c.utility_score, c.distance_steps, c.cell))
        top = scored[:max_candidates]
        for new_id, cand in enumerate(top, 1):
            cand.frontier_id = new_id
        return top

    def _semantic_prior_for_cell(
        self,
        cell: tuple[int, int],
        expected_rooms: set[str],
    ) -> tuple[float, str, list[str]]:
        """Propagate directional semantic relevance from nearby observation nodes to a frontier cell."""
        if not self.nodes:
            return 0.35, "unknown", []

        best_val = 0.0
        nearest_room = "unknown"
        nearest_dist = float("inf")
        supporting: list[tuple[float, str]] = []

        for node in self.nodes:
            dx = cell[0] - node.cell[0]
            dz = cell[1] - node.cell[1]
            dist = math.hypot(dx, dz)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_room = node.room
            if dist > 6.0:
                continue
            # Check directional alignment between node's viewing heading and direction to frontier cell
            hdx, hdz = CARDINAL_DELTAS[node.heading]
            if dist > 1e-6:
                cos_align = (dx * hdx + dz * hdz) / dist
            else:
                cos_align = 1.0
            dir_weight = 1.0 if cos_align > 0.45 else (0.35 if cos_align > -0.1 else 0.10)
            # Slow decay along the viewing ray so doorways/corridors toward a distant target stay high-value
            spatial_decay = math.exp(-0.08 * dist)
            room_bonus = 0.12 if (expected_rooms and node.room.casefold() in expected_rooms) else 0.0
            contrib = max(0.0, min(1.0, (node.relevance + room_bonus) * dir_weight * spatial_decay))
            if contrib > best_val:
                best_val = contrib
            if node.note and contrib >= 0.25:
                supporting.append((contrib, f"step {node.step} ({node.room}): {node.note}"))

        supporting.sort(key=lambda pair: pair[0], reverse=True)
        return max(0.15, min(1.0, best_val)), nearest_room, [txt for _, txt in supporting[:2]]

    def _best_anchor_view_for_cell(self, cell: tuple[int, int]) -> tuple[int | None, str | None]:
        """Find the best recorded RGB observation looking toward an unexplored frontier cell."""
        best_score = -1.0
        best_node: SemanticObservationNode | None = None
        for node in self.nodes:
            if not node.image_path:
                continue
            dx = cell[0] - node.cell[0]
            dz = cell[1] - node.cell[1]
            dist = math.hypot(dx, dz)
            if dist > 6.0:
                continue
            hdx, hdz = CARDINAL_DELTAS[node.heading]
            cos_align = (dx * hdx + dz * hdz) / dist if dist > 1e-6 else 1.0
            if cos_align < 0.35:
                continue
            score = cos_align * math.exp(-0.15 * dist) + 0.1 * node.relevance
            if score > best_score:
                best_score = score
                best_node = node
        if best_node is None:
            return None, None
        return best_node.step, best_node.image_path

    def plan_actions_to(
        self,
        start_cell: tuple[int, int],
        start_heading: int,
        goal_cell: tuple[int, int],
    ) -> list[str]:
        """A* planner over (cell, heading) state space returning discrete Rotate/MoveAhead actions."""
        if start_cell == goal_cell:
            return []

        def h(c: tuple[int, int]) -> int:
            return abs(c[0] - goal_cell[0]) + abs(c[1] - goal_cell[1])

        start_state = (start_cell[0], start_cell[1], start_heading)
        open_heap: list[tuple[int, int, tuple[int, int, int]]] = [(h(start_cell), 0, start_state)]
        came_from: dict[tuple[int, int, int], tuple[tuple[int, int, int], str]] = {}
        g_score: dict[tuple[int, int, int], int] = {start_state: 0}

        expansions = 0
        while open_heap and expansions < 400:
            _, cur_g, state = heapq.heappop(open_heap)
            cx, cz, ch = state
            if (cx, cz) == goal_cell:
                actions: list[str] = []
                cur = state
                while cur in came_from:
                    prev, act = came_from[cur]
                    actions.append(act)
                    cur = prev
                actions.reverse()
                return actions
            if cur_g > g_score.get(state, 10**9):
                continue
            expansions += 1

            # 1. MoveAhead into visited/free cells OR directly into the goal frontier cell
            dx, dz = CARDINAL_DELTAS[ch]
            nx, nz = cx + dx, cz + dz
            nstate = (nx, nz, ch)
            ncell = (nx, nz)
            cell_status = self.grid.get(ncell, UNKNOWN)
            if ncell == goal_cell or cell_status in (VISITED, FREE):
                cand_g = cur_g + 1
                if cand_g < g_score.get(nstate, 10**9):
                    g_score[nstate] = cand_g
                    came_from[nstate] = (state, "MoveAhead")
                    heapq.heappush(open_heap, (cand_g + h(ncell), cand_g, nstate))

            # 2. RotateLeft / RotateRight in place
            for act, delta in (("RotateLeft", -1), ("RotateRight", 1)):
                nh = (ch + delta) % 4
                rstate = (cx, cz, nh)
                cand_g = cur_g + 1
                if cand_g < g_score.get(rstate, 10**9):
                    g_score[rstate] = cand_g
                    came_from[rstate] = (state, act)
                    heapq.heappush(open_heap, (cand_g + h((cx, cz)), cand_g, rstate))
        return []

    def format_prompt_context(self, current_pose: Pose, *, max_nodes: int = 6) -> str:
        """Compact, pose-grounded textual summary of the spatial-semantic map for VLM prompting."""
        cur_cell = self.world_to_cell(current_pose.x, current_pose.z)
        cur_head = CARDINAL_NAMES[yaw_deg_to_cardinal(current_pose.yaw_deg)]
        visited_cnt = sum(1 for v in self.grid.values() if v == VISITED)
        obstacle_cnt = sum(1 for v in self.grid.values() if v == OBSTACLE)
        lines = [
            f"Agent at grid {cur_cell} facing {cur_head}; explored {visited_cnt} cells, {obstacle_cnt} blocked cells."
        ]
        # Rank semantic notes by relevance first, then recency
        ranked = sorted(self.nodes, key=lambda n: (n.relevance, n.step), reverse=True)[:max_nodes]
        if ranked:
            lines.append("Key grounded observations:")
            for n in ranked:
                objs = ", ".join(n.objects[:3]) if n.objects else "none"
                lines.append(
                    f"  - Step {n.step} @ cell {n.cell} {CARDINAL_NAMES[n.heading]} "
                    f"[{n.room} | rel={n.relevance:.2f} | objs: {objs}]: {n.note}"
                )
        return "\n".join(lines)

    def format_frontier_prompt(self, frontiers: list[FrontierCandidate]) -> str:
        if not frontiers:
            return "(no unexplored frontiers detected nearby)"
        lines = []
        for f in frontiers:
            first_act = f.planned_actions[0] if f.planned_actions else "MoveAhead"
            hint = f" | cue: {f.supporting_notes[0]}" if f.supporting_notes else ""
            lines.append(
                f"  - ID={f.frontier_id} (score={f.utility_score:.2f}, dist={f.distance_steps} steps, "
                f"first={first_act}, near {f.nearest_room}){hint}"
            )
        return "\n".join(lines)

    def notes_for_steps(self, selected_steps: list[int]) -> list[dict[str, Any]]:
        """Return frame-numbered pose-grounded memory notes matching the final answer frames."""
        by_step = {n.step: n for n in self.nodes}
        notes = []
        for frame_num, step in enumerate(selected_steps, 1):
            node = by_step.get(step)
            if node is not None:
                notes.append(
                    {
                        "frame": frame_num,
                        "step": step,
                        "room": node.room,
                        "heading": CARDINAL_NAMES[node.heading],
                        "objects": node.objects,
                        "observation": node.note,
                    }
                )
        return notes

    def to_snapshot(self) -> dict[str, Any]:
        """Serializable 2D map snapshot for persistence and top-down replay visualization."""
        visited = [list(c) for c, st in self.grid.items() if st == VISITED]
        obstacles = [list(c) for c, st in self.grid.items() if st == OBSTACLE]
        frontiers = []
        if self._last_pose is not None:
            frontiers = [f.to_dict() for f in self.extract_frontiers(self._last_pose, max_candidates=8)]
        return {
            "origin_xz": [round(self.origin_x, 4), round(self.origin_z, 4)],
            "resolution_m": self.resolution_m,
            "visited_cells": visited,
            "obstacle_cells": obstacles,
            "path_cells": [list(c) for c in self.path_cells],
            "path_world_xz": [[round(x, 4), round(z, 4)] for x, z in self.path_world],
            "semantic_nodes": [n.to_dict() for n in self.nodes],
            "remaining_frontiers": frontiers,
        }
