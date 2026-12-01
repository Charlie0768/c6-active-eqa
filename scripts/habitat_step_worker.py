"""Keep Habitat alive while a separate process sends one action at a time."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import habitat_sim as hs
import numpy as np
from habitat_sim.utils.common import quat_from_coeffs
from PIL import Image

from habitat_paired_pilot import BUDGET, RECOVERY_CONTROLS
from habitat_smoke import CAMERA_SHAPE, camera_config
from run_b0 import sha256_file

PREFIX = "C6_STEP "


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--start-pose", type=Path, help="JSON position_xyz and rotation_wxyz from the episode plan")
    parser.add_argument("--initial-rgb", type=Path, help="Reuse a frame rendered at the same registered start")
    parser.add_argument("--budget", type=int, default=BUDGET, choices=range(1, BUDGET + 1), metavar="1..20")
    args = parser.parse_args()
    if args.initial_rgb is not None and args.start_pose is None:
        parser.error("--initial-rgb requires --start-pose")
    scene = args.scene.resolve(strict=True)
    navmesh = scene.with_suffix(".navmesh").resolve(strict=True)
    args.run.mkdir(parents=True, exist_ok=False)
    space = {action: hs.agent.ActionSpec(name, hs.agent.ActuationSpec(amount))
             for action, (name, amount) in RECOVERY_CONTROLS.items()}
    frames = []
    with hs.Simulator(camera_config(scene, space)) as sim:
        if not sim.pathfinder.load_nav_mesh(str(navmesh)):
            raise RuntimeError("Cannot load navigation mesh")
        start = hs.AgentState()
        if args.start_pose is None:
            sim.pathfinder.seed(17)
            start.position = sim.pathfinder.get_random_navigable_point()
        else:
            pose = json.loads(args.start_pose.read_text())
            start.position = np.asarray(pose["position_xyz"], dtype=np.float32)
            if not sim.pathfinder.is_navigable(start.position):
                raise ValueError("The registered start is outside the navigation mesh")
            w, x, y, z = pose["rotation_wxyz"]
            start.rotation = quat_from_coeffs(np.asarray([x, y, z, w]))
        sim.get_agent(0).set_state(start)
        for step in range(args.budget + 1):
            if step:
                line = sys.stdin.readline()
                if not line:
                    raise RuntimeError(f"Controller disconnected before {args.budget} actions")
                action = json.loads(line)["action"]
                if action not in RECOVERY_CONTROLS:
                    raise ValueError(f"Invalid action: {action}")
                obs = sim.step(action)
            else:
                action = None
                obs = sim.get_sensor_observations() if args.initial_rgb is None else None
            path = args.run / f"step-{step:02d}.png"
            if obs is None:
                with Image.open(args.initial_rgb) as initial:
                    if initial.size != CAMERA_SHAPE[::-1] or initial.mode != "RGB":
                        raise ValueError("Shared frame must be a 960×540 RGB image")
                shutil.copyfile(args.initial_rgb, path)
            else:
                rgb = obs["rgb"][:, :, :3]
                if rgb.shape != (*CAMERA_SHAPE, 3):
                    raise RuntimeError(f"Invalid RGB shape at step {step}")
                Image.fromarray(rgb).save(path)
            state = sim.get_agent(0).get_state()
            frames.append(dict(step=step, image=path.name, sha256=sha256_file(path),
                               action=action, collided=None if step == 0 else bool(obs["collided"]),
                               position=state.position.tolist(), rotation_wxyz=state.rotation.components.tolist()))
            trace = dict(scene=scene.name, start_seed=17 if args.start_pose is None else None, controls=RECOVERY_CONTROLS,
                         budget=args.budget, actions_used=step, frames=frames)
            (args.run / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
            print(PREFIX + json.dumps({"step": step, "image": str(path.resolve()),
                                       "sha256": frames[-1]["sha256"],
                                       "collided": frames[-1]["collided"]}), flush=True)


if __name__ == "__main__":
    main()
