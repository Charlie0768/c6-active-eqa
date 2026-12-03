"""Cross-process Habitat-Sim environment adapter using scripts/habitat_active_worker.py."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from active_eqa.env.base import EmbodiedEnv
from active_eqa.schemas import DEFAULT_BUDGET, Pose, StepObservation

WORKER_PREFIX = "C6_ACTIVE_STEP "


class HabitatSubprocessEnv(EmbodiedEnv):
    """Runs Habitat-Sim in its isolated conda environment and streams poses/RGB over JSONL IPC."""

    def __init__(
        self,
        *,
        scene_glb: str | Path,
        run_dir: str | Path,
        start_pose: Pose,
        habitat_python: str | Path = Path("runs/habitat-env/bin/python"),
        worker_script: str | Path = Path("scripts/habitat_active_worker.py"),
        budget: int = DEFAULT_BUDGET,
        initial_rgb: str | Path | None = None,
        allow_pitch: bool = False,
    ) -> None:
        self.scene_glb = Path(scene_glb).resolve()
        self.run_dir = Path(run_dir).resolve()
        self.start_pose = start_pose
        self.habitat_python = Path(habitat_python).resolve()
        self.worker_script = Path(worker_script).resolve()
        self.budget = budget
        self.initial_rgb = Path(initial_rgb).resolve() if initial_rgb else None
        self.allow_pitch = allow_pitch
        self._proc: subprocess.Popen[str] | None = None
        self._log_file = None
        self._step_count = 0
        self._topdown_info: dict[str, Any] | None = None

    def _read_event(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                code = self._proc.poll()
                raise RuntimeError(f"Habitat active worker exited unexpectedly (code={code})")
            if line.startswith(WORKER_PREFIX):
                return json.loads(line[len(WORKER_PREFIX) :])

    def reset(self) -> StepObservation:
        if self._proc is not None:
            self.stop()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        pose_file = self.run_dir / "start-pose.json"
        pose_file.write_text(json.dumps(self.start_pose.to_dict(), indent=2) + "\n", encoding="utf-8")

        cmd = [
            str(self.habitat_python),
            "-u",
            str(self.worker_script),
            "--scene",
            str(self.scene_glb),
            "--run",
            str(self.run_dir),
            "--start-pose",
            str(pose_file),
            "--budget",
            str(self.budget),
        ]
        if self.initial_rgb is not None:
            cmd.extend(["--initial-rgb", str(self.initial_rgb)])
        if self.allow_pitch:
            cmd.append("--allow-pitch")

        log_path = self.run_dir / "worker.log"
        self._log_file = log_path.open("a", encoding="utf-8")
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_file,
            text=True,
            bufsize=1,
        )
        event = self._read_event()
        self._step_count = 0
        self._topdown_info = event.get("topdown_map")
        return self._to_obs(event)

    def step(self, action: str) -> StepObservation:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Environment must be reset() before step()")
        self._proc.stdin.write(json.dumps({"action": action}) + "\n")
        self._proc.stdin.flush()
        event = self._read_event()
        self._step_count = int(event["step"])
        return self._to_obs(event)

    def stop(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    try:
                        self._proc.stdin.write(json.dumps({"action": "Stop"}) + "\n")
                        self._proc.stdin.flush()
                        self._proc.stdin.close()
                    except OSError:
                        pass
                    try:
                        self._proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        self._proc.terminate()
                        self._proc.wait(timeout=5)
            finally:
                self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            finally:
                self._log_file = None

    def topdown_map_info(self) -> dict[str, Any] | None:
        return self._topdown_info

    @staticmethod
    def _to_obs(event: dict[str, Any]) -> StepObservation:
        pose = Pose(
            position_xyz=tuple(float(v) for v in event["position"]),  # type: ignore[arg-type]
            rotation_wxyz=tuple(float(v) for v in event["rotation_wxyz"]),  # type: ignore[arg-type]
        )
        return StepObservation(
            step=int(event["step"]),
            image_path=str(event["image"]),
            sha256=str(event["sha256"]),
            pose=pose,
            action_taken=event.get("action"),
            collided=bool(event.get("collided")),
        )
