"""Generate question-blind HM3D start candidates across all navmesh islands."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import habitat_sim as hs

from run_b0 import sha256_file


PROTOCOL = "hm3d-starts-v1"
SAMPLES_PER_ISLAND = 256
HEADINGS = (0, 90, 180, 270)


def sample_island(finder, scene_id, island):
    area = finder.island_area(island)
    count = min(24, max(4, math.ceil(area / 4)))
    key = f"{PROTOCOL}:{scene_id}:{island}".encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") & 0x7fffffff
    finder.seed(seed)
    points = []
    for _ in range(SAMPLES_PER_ISLAND):
        point = tuple(finder.get_random_navigable_point(island_index=island))
        if all(map(math.isfinite, point)) and finder.is_navigable(point) and finder.get_island(point) == island:
            points.append(point)
    points = list(dict.fromkeys(points))
    if len(points) < count:
        raise ValueError(f"{scene_id} island {island}: {len(points)} valid samples, need {count}")

    chosen = [points.pop(0)]
    distances = [math.dist(chosen[0], point) for point in points]
    while len(chosen) < count:
        index = max(range(len(points)), key=distances.__getitem__)
        chosen.append(points.pop(index))
        distances.pop(index)
        distances = [min(previous, math.dist(chosen[-1], point))
                     for previous, point in zip(distances, points)]
    return {"island": island, "area_m2": area, "seed": seed, "positions_xyz": chosen}


def sample_scene(scene):
    path = Path(scene["navmesh"]).resolve(strict=True)
    if sha256_file(path) != scene["navmesh_sha256"]:
        raise ValueError(f"Navmesh does not match the registered hash: {path.name}")
    finder = hs.PathFinder()
    if not finder.load_nav_mesh(str(path)) or not finder.num_islands:
        raise ValueError(f"Cannot load navmesh: {path.name}")
    return {
        "scene_id": scene["scene_id"],
        "navmesh_sha256": scene["navmesh_sha256"],
        "islands": [sample_island(finder, scene["scene_id"], island)
                    for island in range(finder.num_islands)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("data/hm3d_episode_plan.json"))
    parser.add_argument("--scene", action="append", help="Limit to the specified minival scenes")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text())
    available = {scene["scene_id"]: scene for scene in plan["scenes"] if scene["package"] == "minival"}
    requested = list(dict.fromkeys(args.scene or available))
    if unknown := set(requested).difference(available):
        parser.error(f"Unknown minival scene(s): {', '.join(sorted(unknown))}")
    version = plan["pose_registration"]["habitat_sim_version"]
    if hs.__version__ != version:
        parser.error(f"The manifest requires Habitat-Sim {version}")
    report = {
        "protocol": PROTOCOL,
        "habitat_sim_version": version,
        "heading_degrees": HEADINGS,
        "status": "geometry_only_pending_evidence",
        "scenes": [sample_scene(available[scene_id]) for scene_id in requested],
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    positions = sum(len(island["positions_xyz"])
                    for scene in report["scenes"] for island in scene["islands"])
    print(f"{len(requested)} scenes, {positions} positions, {positions * len(HEADINGS)} poses")


if __name__ == "__main__":
    main()
