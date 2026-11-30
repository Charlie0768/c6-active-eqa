"""Render one frozen HM3D start twice, each time in a fresh Habitat simulator."""
import argparse
import json
import math
from pathlib import Path

import habitat_sim as hs
from PIL import Image

from habitat_paired_pilot import RECOVERY_CONTROLS
from habitat_smoke import camera_config
from replay_hm3d_evidence_routes import replay
from run_b0 import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pose = json.loads(args.pose.read_text())
    args.output.mkdir()
    space = {action: hs.agent.ActionSpec(name, hs.agent.ActuationSpec(amount))
             for action, (name, amount) in RECOVERY_CONTROLS.items()}
    observations = []
    for filename in ("first.png", "reset.png"):
        with hs.Simulator(camera_config(args.scene, space)) as sim:
            if not sim.pathfinder.load_nav_mesh(str(args.scene.with_suffix(".navmesh"))):
                raise ValueError("Unable to load frozen start navigation mesh")
            (rgb, state), = replay(sim, pose, [])
        rotation = state["rotation_wxyz"]
        registered = pose["rotation_wxyz"]
        if (math.dist(state["position_xyz"], pose["position_xyz"]) > 1e-5
                or min(math.dist(rotation, registered), math.dist(rotation, [-x for x in registered])) > 1e-5):
            raise ValueError("Rendered pose differs from the frozen start")
        path = args.output / filename
        Image.fromarray(rgb).save(path)
        observations.append({**state, "image": filename, "sha256": sha256_file(path)})
    (args.output / "trace.json").write_text(json.dumps(observations, indent=2) + "\n")
    if any(state["sha256"] != pose["initial_rgb_sha256"] for state in observations):
        raise ValueError("Rendered RGB hash differs from the frozen start")


if __name__ == "__main__":
    main()
