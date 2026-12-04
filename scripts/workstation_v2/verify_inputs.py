"""Check workstation input files against the observed SHA-256 manifests."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "test", "both"), default="both")
    parser.add_argument("--check-model", action="store_true", help="Also hash all 17.5 GB of model weights.")
    args = parser.parse_args()
    manifests = ROOT / "data/v2_pilot_20261204"
    inputs = json.loads((manifests / "input-manifest.json").read_text())["files"]
    files = [row for row in inputs if args.split == "both" or row["split"] in ("both", args.split)]
    if args.check_model:
        files.extend(json.loads((manifests / "model-manifest.json").read_text())["files"])
    failed = []
    for entry in files:
        path = ROOT / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            failed.append(f"{entry['path']}: missing or wrong size")
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry["sha256"]:
            failed.append(f"{entry['path']}: SHA-256 mismatch")
        else:
            print(f"OK {entry['path']}", flush=True)
    if failed:
        raise SystemExit("\n".join(failed))
    print(f"Verified {len(files)} files.")


if __name__ == "__main__":
    main()
