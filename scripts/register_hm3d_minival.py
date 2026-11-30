"""Install the planned HM3D minival assets and register reproducible pose candidates."""
import argparse
import json
import math
import os
import shutil
import struct
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from run_b0 import sha256_file

DESTINATION = Path("data/raw/route-a/minival")


def extract_assets(archive, wanted, staging):
    """Copy only explicitly planned regular files, without using tar member paths."""
    with tarfile.open(archive, "r:*") as bundle:
        files = {}
        for member in bundle.getmembers():
            filename = PurePosixPath(member.name).name
            if filename not in wanted:
                continue
            if not member.isfile() or filename in files:
                raise ValueError(f"Unexpected repeated or non-regular entry: {filename}")
            files[filename] = member
        if missing := wanted.keys() - files.keys():
            raise ValueError(f"Archive is missing expected files: {', '.join(sorted(missing))}")
        for filename, member in files.items():
            path = staging / wanted[filename]
            path.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(member) as source, path.open("xb") as target:
                shutil.copyfileobj(source, target)
            if path.stat().st_size != member.size:
                raise ValueError(f"Unexpected extracted size for {filename}")


def register_scene(scene, questions, poses, staging):
    import habitat_sim as hs

    glb, navmesh = [staging / Path(scene[key]).relative_to(DESTINATION) for key in ("basis_glb", "navmesh")]
    with glb.open("rb") as file:
        magic, glb_version, length = struct.unpack("<4sII", file.read(12))
    if (magic, glb_version, length) != (b"glTF", 2, glb.stat().st_size):
        raise ValueError(f"Invalid binary glTF: {glb.name}")
    finder = hs.PathFinder()
    if not finder.load_nav_mesh(str(navmesh)) or finder.num_islands == 0:
        raise ValueError(f"Invalid or empty navigation mesh: {navmesh.name}")
    island = max(range(finder.num_islands), key=finder.island_area)
    for question in questions:
        seed = question["planned_candidate_seed"]
        finder.seed(seed)
        point = finder.get_random_navigable_point(island_index=island)
        finder.seed(seed)
        repeat = finder.get_random_navigable_point(island_index=island)
        if point != repeat or not finder.is_navigable(point) or finder.get_island(point) != island:
            raise ValueError(f"Could not reproduce a navigable position for {question['question_id']}")
        heading = (seed % 4) * 90
        half_angle = math.radians(heading) / 2
        pose_id = f"navmesh_{question['question_id']}"
        status = "verified_navmesh_candidate_pending_evidence"
        poses[pose_id] = {
            "scene_id": scene["scene_id"], "status": status,
            "position_xyz": list(point), "rotation_wxyz": [math.cos(half_angle), 0, math.sin(half_angle), 0],
            "source": "Seeded sample on the largest navmesh island; evidence and initial RGB pending",
            "navigation_island": island, "seed": seed, "heading_deg": heading,
        }
        # Reimporting assets should preserve a separately reviewed development start.
        if question.get("start_id") in (None, pose_id):
            question.update(start_id=pose_id, start_status=status)
    scene.update(asset_status="local_validated_navmesh", basis_glb_sha256=sha256_file(glb),
                 navmesh_sha256=sha256_file(navmesh))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--plan", type=Path, default=Path("data/hm3d_episode_plan.json"))
    args = parser.parse_args()
    original = args.plan.read_bytes()
    plan = json.loads(original)
    scenes = [scene for scene in plan["scenes"] if scene["package"] == "minival"]
    if not scenes:
        parser.error("No minival scenes are registered")
    wanted = {}
    for scene in scenes:
        for key in ("basis_glb", "navmesh"):
            path = Path(scene[key]).relative_to(DESTINATION)
            if len(path.parts) != 2 or ".." in path.parts or path.name in wanted:
                raise ValueError(f"Invalid or repeated planned asset path: {path}")
            wanted[path.name] = path

    # Record the archive hash before extracting, and publish only verified assets.
    archive_hash = sha256_file(args.archive)
    with TemporaryDirectory(dir=DESTINATION.parent, prefix=".minival-") as temp:
        staging = Path(temp)
        extract_assets(args.archive, wanted, staging)
        for scene in scenes:
            members = [q for q in plan["questions"] if q["scene_id"] == scene["scene_id"]]
            register_scene(scene, members, plan["start_poses"], staging)
        for path in wanted.values():
            destination = DESTINATION / path
            if destination.exists() and sha256_file(destination) != sha256_file(staging / path):
                raise ValueError(f"A different local file already exists: {destination}")
        if args.plan.read_bytes() != original:
            raise ValueError("The plan changed while assets were being validated")
        for path in wanted.values():
            destination = DESTINATION / path
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.link(staging / path, destination)
        plan["status"] = "assets_validated_pending_episode_evidence_validation"
        plan["minival_archive"] = {"filename": args.archive.name, "sha256": archive_hash}
        updated = staging / "plan.json"
        updated.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
        os.replace(updated, args.plan)
    print(f"Validated {len(scenes)} minival scenes and {len(wanted)} asset files")


if __name__ == "__main__":
    main()
