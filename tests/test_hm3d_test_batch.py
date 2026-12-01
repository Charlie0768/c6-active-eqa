"""Reject changed releases and stop before model load when test RGB drifts."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hm3d_test_batch import execute, load_frozen, load_frozen_frames
from run_b0 import sha256_file


class FrozenTestBatchTest(unittest.TestCase):
    def test_archived_first_frame_must_match_frozen_hash_and_rgb_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "start.png"
            Image.new("RGB", (960, 540)).save(path)
            starts = {"start": {"initial_rgb_sha256": sha256_file(path)}}
            self.assertEqual(load_frozen_frames(root, starts), {"start": path.resolve()})
            Image.new("RGB", (960, 540), "red").save(path)
            with self.assertRaisesRegex(ValueError, "does not match the frozen hash"):
                load_frozen_frames(root, starts)
            Image.new("RGB", (20, 10)).save(path)
            starts["start"]["initial_rgb_sha256"] = sha256_file(path)
            with self.assertRaisesRegex(ValueError, "dimensions or mode"):
                load_frozen_frames(root, starts)

    def test_changed_release_is_rejected_before_asset_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text('{"release":"hm3d-test-v1","episodes":[]}')
            with self.assertRaisesRegex(ValueError, "frozen hm3d-test-v1 SHA-256"):
                load_frozen(path, path.with_name("absent-plan.json"))

    def test_first_input_hash_checked_before_model_use(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "step-00.png"
            image.write_bytes(b"different frame")

            def case(_directory, row, _scene, pose, predict, _seed, _groups):
                self.assertEqual(set(row), {"question_id", "question", "start_id", "scene_id"})
                self.assertEqual(set(pose), {"position_xyz", "rotation_wxyz"})
                predict(row["question"], [image])

            row = dict(question_id="test", question="Visible object?", start_id="start", scene_id="scene")
            frozen = dict(position_xyz=[0, 0, 0], rotation_wxyz=[1, 0, 0, 0], initial_rgb_sha256="frozen")
            with patch("hm3d_test_batch.run_case", side_effect=case), patch("hm3d_test_batch.infer") as infer:
                with self.assertRaisesRegex(ValueError, "First model input differs"):
                    execute(root / "run", {"seed": 17}, [(row, root / "scene", frozen)], root / "model")
                infer.assert_not_called()
            self.assertFalse((root / "run" / "test" / "result.json").exists())

    def test_resume_revalidates_start_and_rejects_changed_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            case = run / "test"
            case.mkdir(parents=True)
            (case / "result.json").write_text("{}")
            (run / "batch-config.json").write_text(json.dumps({"seed": 17}))
            jobs = [(dict(question_id="test"), root / "scene",
                     dict(position_xyz=[0, 0, 0], rotation_wxyz=[1, 0, 0, 0], initial_rgb_sha256="frozen"))]
            with patch("hm3d_test_batch.run_case") as start, patch("hm3d_test_batch.read_completed") as completed:
                completed.return_value = {"initial_rgb_sha256": "different"}
                with self.assertRaisesRegex(ValueError, "Saved start does not match"):
                    execute(run, {"seed": 17}, jobs, root / "model")
                completed.return_value = {"initial_rgb_sha256": "frozen"}
                execute(run, {"seed": 17}, jobs, root / "model")
                start.assert_not_called()
                with self.assertRaisesRegex(ValueError, "different inputs or code"):
                    execute(run, {"seed": 18}, jobs, root / "model")
            report = json.loads((run / "batch-results.json").read_text())
            self.assertEqual(report["episodes"], [{"initial_rgb_sha256": "frozen"}])
