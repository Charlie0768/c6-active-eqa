"""Replay offline evidence routes with the active HM3D action budget and camera."""
import argparse
import json
import math
from pathlib import Path

import habitat_sim as hs
import numpy as np
from habitat_sim.utils.common import quat_from_coeffs
from PIL import Image

from habitat_paired_pilot import BUDGET, RECOVERY_CONTROLS
from habitat_smoke import CAMERA_SHAPE, camera_config
from run_b0 import sha256_file
from sample_hm3d_start_candidates import HEADINGS, PROTOCOL


def replay(sim, pose, actions):
    agent = sim.get_agent(0)
    initial = hs.AgentState()
    initial.position = np.asarray(pose["position_xyz"], dtype=np.float32)
    w, x, y, z = pose["rotation_wxyz"]
    initial.rotation = quat_from_coeffs(np.asarray([x, y, z, w]))
    agent.set_state(initial)
    for step, action in enumerate([None, *actions]):
        obs = sim.get_sensor_observations() if step == 0 else sim.step(action)
        rgb = obs["rgb"][:, :, :3].copy()
        if rgb.shape != (*CAMERA_SHAPE, 3) or rgb.max() == rgb.min():
            raise ValueError(f"Invalid RGB at step {step}")
        state = agent.get_state()
        if (not sim.pathfinder.is_navigable(state.position)
                or sim.pathfinder.get_island(state.position) != pose["navigation_island"]):
            raise ValueError(f"Step {step} left the registered navmesh island")
        yield rgb, {
            "step": step,
            "action": action,
            "collided": bool(obs["collided"]) if step else None,
            "position_xyz": state.position.tolist(),
            "rotation_wxyz": state.rotation.components.tolist(),
        }


def resolve_candidate_routes(roster, scene, version, questions, reviews):
    if roster["protocol"] != PROTOCOL or roster["habitat_sim_version"] != version:
        raise ValueError("Candidate protocol or Habitat-Sim version does not match")
    candidate_scene = next((s for s in roster["scenes"] if s["scene_id"] == scene["scene_id"]), None)
    if candidate_scene is None or candidate_scene["navmesh_sha256"] != scene["navmesh_sha256"]:
        raise ValueError("Candidate list does not match the scene navmesh")
    islands = {entry["island"]: entry["positions_xyz"] for entry in candidate_scene["islands"]}
    known_ids = {question["question_id"] for question in questions}
    routes = {}
    for review in reviews:
        question_id = review["question_id"]
        if question_id not in known_ids or question_id in routes:
            raise ValueError(f"Unknown or repeated scene question: {question_id}")
        island, index, heading = (review[key] for key in ("island", "position_index", "heading_deg"))
        points = islands.get(island, [])
        if not 0 <= index < len(points) or heading not in HEADINGS:
            raise ValueError(f"Unknown candidate pose for {question_id}")
        half_angle = math.radians(heading) / 2
        pose = {
            "scene_id": scene["scene_id"],
            "position_xyz": points[index],
            "rotation_wxyz": [math.cos(half_angle), 0, math.sin(half_angle), 0],
            "navigation_island": island,
        }
        routes[question_id] = (pose, review["actions"])
    return routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("data/hm3d_episode_plan.json"))
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--routes", type=Path, help="JSON list of draft offline routes from candidates")
    args = parser.parse_args()
    if (args.candidates is None) != (args.routes is None):
        parser.error("--candidates and --routes must be provided together")
    plan = json.loads(args.plan.read_text())
    scene = next(s for s in plan["scenes"] if s["scene_id"] == args.scene)
    questions = [q for q in plan["questions"] if q["scene_id"] == args.scene]
    if args.candidates is None:
        routes = {q["question_id"]: (plan["start_poses"][q["start_id"]], q["offline_evidence_route"]["actions"])
                  for q in questions if q.get("offline_evidence_route")}
    else:
        version = plan["pose_registration"]["habitat_sim_version"]
        if hs.__version__ != version:
            parser.error(f"The manifest requires Habitat-Sim {version}")
        routes = resolve_candidate_routes(
            json.loads(args.candidates.read_text()), scene, version, questions, json.loads(args.routes.read_text()),
        )
    if not routes:
        parser.error("No offline routes supplied or registered for this scene")
    for question_id, (pose, actions) in routes.items():
        if pose["scene_id"] != args.scene:
            parser.error(f"Start belongs to another scene: {question_id}")
        if not 1 <= len(actions) <= BUDGET or any(action not in RECOVERY_CONTROLS for action in actions):
            parser.error(f"Invalid action or budget for {question_id}")
    glb, navmesh = (Path(scene[key]).resolve(strict=True) for key in ("basis_glb", "navmesh"))
    for key, path in (("basis_glb", glb), ("navmesh", navmesh)):
        if sha256_file(path) != scene[f"{key}_sha256"]:
            raise ValueError(f"File does not match the plan hash: {path.name}")
    space = {action: hs.agent.ActionSpec(name, hs.agent.ActuationSpec(amount))
             for action, (name, amount) in RECOVERY_CONTROLS.items()}
    with hs.Simulator(camera_config(glb, space)) as sim:
        if not sim.pathfinder.load_nav_mesh(str(navmesh)):
            raise ValueError(f"Could not load {navmesh.name}")
        args.output.mkdir(parents=True, exist_ok=False)
        for question_id, (pose, actions) in routes.items():
            output = args.output / question_id
            output.mkdir()
            first = list(replay(sim, pose, actions))
            repeat = list(replay(sim, pose, actions))
            trace = []
            for (rgb, step), (other_rgb, other_step) in zip(first, repeat):
                if step != other_step:
                    raise ValueError(f"Replay diverged for {question_id} at step {step['step']}")
                step["repeat_different_rgb_pixels"] = int(np.any(rgb != other_rgb, axis=2).sum())
                path = output / f"step-{step['step']:02d}.png"
                Image.fromarray(rgb).save(path)
                trace.append({**step, "image": path.name, "sha256": sha256_file(path)})
            (output / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
            pixel_diff = max(step["repeat_different_rgb_pixels"] for step in trace)
            print(f"{question_id}: {len(actions)} actions, "
                  f"{sum(step['collided'] is True for step in trace)} collisions, "
                  f"poses matched, up to {pixel_diff} RGB pixels differed")


if __name__ == "__main__":
    main()
