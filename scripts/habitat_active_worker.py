"""Upgraded Habitat-Sim worker for Active EQA v2.

Improvements over habitat_step_worker.py (left untouched for v1 reproducibility):
1. Streams full 3D pose (position, rotation_wxyz) on every step for online 2D semantic mapping.
2. Supports graceful early stopping via {"action": "Stop"} before budget exhaustion.
3. Optional LookUp / LookDown pitch actions (--allow-pitch).
4. Exports navmesh top-down bounds metadata when available for replay overlays.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import habitat_sim as hs
import magnum as mn
import numpy as np
from habitat_sim.utils.common import quat_from_coeffs
from PIL import Image

PREFIX = "C6_ACTIVE_STEP "
CAMERA_SHAPE = (540, 960)
CORE_CONTROLS = {
    "RotateRight": ("turn_right", 90),
    "RotateLeft": ("turn_left", 90),
    "MoveAhead": ("move_forward", 0.25),
}
PITCH_CONTROLS = {
    "LookUp": ("look_up", 15),
    "LookDown": ("look_down", 15),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sim_config(scene: Path, controls: dict):
    backend = hs.SimulatorConfiguration()
    backend.scene_id = str(scene)
    backend.enable_physics = False
    camera = hs.CameraSensorSpec()
    camera.uuid = "rgb"
    camera.sensor_type = hs.SensorType.COLOR
    camera.resolution = list(CAMERA_SHAPE)
    camera.position = mn.Vector3(0, 1.5, 0)
    agent_cfg = hs.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [camera]
    agent_cfg.action_space = {
        act: hs.agent.ActionSpec(name, hs.agent.ActuationSpec(amount))
        for act, (name, amount) in controls.items()
    }
    return hs.Configuration(backend, [agent_cfg])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--start-pose", type=Path, required=True)
    parser.add_argument("--initial-rgb", type=Path, default=None)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--allow-pitch", action="store_true")
    args = parser.parse_args()

    scene = args.scene.resolve(strict=True)
    navmesh = scene.with_suffix(".navmesh").resolve(strict=True)
    args.run.mkdir(parents=True, exist_ok=True)
    controls = {**CORE_CONTROLS, **(PITCH_CONTROLS if args.allow_pitch else {})}

    frames = []
    with hs.Simulator(build_sim_config(scene, controls)) as sim:
        if not sim.pathfinder.load_nav_mesh(str(navmesh)):
            raise RuntimeError(f"Cannot load navigation mesh: {navmesh}")
        pose = json.loads(args.start_pose.read_text(encoding="utf-8"))
        start = hs.AgentState()
        start.position = np.asarray(pose["position_xyz"], dtype=np.float32)
        if not sim.pathfinder.is_navigable(start.position):
            raise ValueError("Registered start pose is outside navigation mesh")
        w, x, y, z = pose["rotation_wxyz"]
        start.rotation = quat_from_coeffs(np.asarray([x, y, z, w]))
        sim.get_agent(0).set_state(start)

        bounds = sim.pathfinder.get_bounds()
        topdown_info = {
            "room_bounds": [float(bounds[0][0]), float(bounds[1][0]), float(bounds[0][2]), float(bounds[1][2])],
            "walls": [],
            "objects": [],
        }

        for step in range(args.budget + 1):
            if step == 0:
                action = None
                obs = sim.get_sensor_observations() if args.initial_rgb is None else None
            else:
                line = sys.stdin.readline()
                if not line:
                    break
                payload = json.loads(line)
                action = payload.get("action")
                if action == "Stop":
                    break
                if action not in controls:
                    raise ValueError(f"Invalid action: {action}")
                obs = sim.step(action)

            path = args.run / f"step-{step:02d}.png"
            if obs is None and args.initial_rgb is not None:
                shutil.copyfile(args.initial_rgb, path)
            else:
                rgb = obs["rgb"][:, :, :3]
                Image.fromarray(rgb).save(path)

            state = sim.get_agent(0).get_state()
            pos = state.position.tolist()
            rot = state.rotation.components.tolist()
            collided = None if step == 0 else bool(obs["collided"])
            digest = sha256_file(path)
            record = {
                "step": step,
                "image": path.name,
                "sha256": digest,
                "action": action,
                "collided": collided,
                "position": pos,
                "rotation_wxyz": rot,
            }
            frames.append(record)
            trace = {
                "scene": scene.name,
                "controls": controls,
                "budget": args.budget,
                "actions_used": step,
                "frames": frames,
            }
            (args.run / "trace.json").write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
            event = {
                "step": step,
                "image": str(path.resolve()),
                "sha256": digest,
                "action": action,
                "collided": collided,
                "position": pos,
                "rotation_wxyz": rot,
            }
            if step == 0:
                event["topdown_map"] = topdown_info
            print(PREFIX + json.dumps(event), flush=True)


if __name__ == "__main__":
    main()
