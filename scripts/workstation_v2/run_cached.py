"""Use the v2 command line with the original CUDA operator and audited caches."""
from argparse import ArgumentParser
import importlib.util
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pilot_rank import ProfiledBackend


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_parity(path, mode):
    if not path.is_file():
        raise SystemExit(f"Paired validation is not complete: {path}")
    report = json.loads(path.read_text())
    fields = ("answer", "valid_answer_json", "selected_steps", "selected_hashes",
              "cited_step", "trajectory", "trace_content", "stop_reason", "raw_answer",
              "decision_text", "confidence")
    if report.get("candidate_patch_mode") != "original" or report.get("candidate_vision_cache") != mode:
        raise SystemExit("Paired validation used a different model operator or cache.")
    if report["n"] < 3 or any(report["exact_matches"].get(name) != report["n"] for name in fields):
        raise SystemExit("Paired validation did not preserve all recorded outputs and trajectories.")


def main():
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--vision-reuse", choices=("patch", "batch"), default="patch")
    parser.add_argument("--parity", type=Path, default=Path("data/v2_pilot_20261204/parity-exact.json"))
    options, remaining = parser.parse_known_args()
    os.chdir(ROOT)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    sys.argv = [sys.argv[0], *remaining]
    cli = load_module("active_eqa_cli", ROOT / "scripts/run_active_eqa.py")
    normal_backend = cli._make_backend_from_args
    normal_factory = cli.make_habitat_env_factory
    current = None

    def make_backend(args, *, prefix=""):
        nonlocal current
        if prefix or getattr(args, "command", None) != "run" or args.backend != "cuda":
            return normal_backend(args, prefix=prefix)
        if args.max_pixels != 640 * 360:
            raise SystemExit("Use the audited image preprocessing settings (230400 max pixels).")
        require_parity(options.parity, options.vision_reuse)
        import torch
        torch.set_num_threads(4)
        run = Path(args.run)
        run.mkdir(parents=True, exist_ok=True)
        stamp = run / "runtime-cache.json"
        profile = {"operator": "original", "vision_reuse": options.vision_reuse, "request_reuse": ["cati", "scan"]}
        if stamp.is_file():
            if json.loads(stamp.read_text()) != profile:
                raise SystemExit(f"The existing run uses a different performance profile: {run}")
        else:
            if (run / "run_config.json").exists():
                raise SystemExit(f"Choose a new run directory for the cached execution: {run}")
            stamp.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        current = ProfiledBackend(args.model, run, True, "original", options.vision_reuse)
        return current

    def env_factory(*args, **kwargs):
        make_env = normal_factory(*args, **kwargs)

        def make(job, condition, frames_dir):
            if current is not None:
                current.context = {"question_id": job.question_id, "condition": condition.value}
            return make_env(job, condition, frames_dir)

        return make

    cli._make_backend_from_args = make_backend
    cli.make_habitat_env_factory = env_factory
    cli.main()


if __name__ == "__main__":
    main()
