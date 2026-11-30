"""Check the four-frame rule and fixed-prompt replay invariants."""
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hm3d_frame_selection import replay_prediction, select_diverse_steps, verify_memory_slots


class FrameSelectionTest(unittest.TestCase):
    def test_start_is_fixed_ties_favor_the_earliest_frame_and_output_is_sorted(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{i}.png" for i in range(6)]
            for path, gray in zip(paths, (0, 255, 255, 128, 64, 0)):
                Image.new("RGB", (32, 32), (gray, gray, gray)).save(path)
            self.assertEqual(select_diverse_steps(paths, 2), [0, 1])
            self.assertEqual(select_diverse_steps(paths), [0, 1, 3, 4])
            self.assertEqual(select_diverse_steps(paths[:1]), [0])

    def test_replay_keeps_prompt_and_maps_citation_to_new_step(self):
        prediction = {"selected_steps": [0, 7], "prompt": "exact saved prompt"}
        frames = [{"step": 0, "sha256": "start"}, {"step": 5, "sha256": "changed"}]
        images = [Path("step-00.png"), Path("step-05.png")]

        def predict(prompt, paths):
            self.assertEqual((prompt, paths), (prediction["prompt"], images))
            return '{"answer":"no","frame":2}', 1.0

        report = replay_prediction(prediction, frames, images, predict)
        self.assertTrue(report["replayed"])
        self.assertEqual(report["cited_step"], 5)
        self.assertEqual(report["selected_hashes"], ["start", "changed"])

    def test_memory_cannot_refer_to_a_replaced_or_moved_photo(self):
        frames = [{"step": 0, "sha256": "start"}, {"step": 5, "sha256": "new"}]
        verify_memory_slots({"answer_memory": [{"frame": 1, "step": 0, "sha256": "start"}]}, frames)
        with self.assertRaisesRegex(ValueError, "same note slots"):
            verify_memory_slots({"answer_memory": [{"frame": 2, "step": 7, "sha256": "prior"}]}, frames)
