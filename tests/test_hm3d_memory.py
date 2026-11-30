"""Check provenance, capacity, episode isolation, and answer-frame mapping."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hm3d_memory import MAX_CHARS, MAX_NOTES, ObservationMemory


class ObservationMemoryTest(unittest.TestCase):
    def test_note_uses_observed_step_and_hash(self):
        memory = ObservationMemory()
        entry = memory.observe(
            '```json\n{"action":"RotateLeft","observation":" Wooden  desk ","step":99,"sha256":"fake"}\n```',
            3, "actual",
        )
        self.assertEqual(entry, {"step": 3, "sha256": "actual", "note": "Wooden desk"})
        self.assertIsNone(memory.observe('{"observation":"wooden desk"}', 4, "later"))
        self.assertEqual(memory.notes, [entry])

    def test_only_bounded_text_notes_and_new_episode_starts_empty(self):
        memory = ObservationMemory()
        for raw in ("unstructured", '{"observation":[]}', '{"observation":" "}',
                    json.dumps({"observation": "x" * (MAX_CHARS + 1)})):
            self.assertIsNone(memory.observe(raw, 0, "first"))
        for step in range(MAX_NOTES + 2):
            memory.observe(json.dumps({"observation": f"Object {step}"}), step, str(step))
        self.assertEqual([note["step"] for note in memory.notes], list(range(2, MAX_NOTES + 2)))
        self.assertEqual(ObservationMemory().notes, [])

    def test_answer_requires_step_and_hash_and_uses_photo_index(self):
        memory = ObservationMemory()
        memory.observe('{"observation":"Desk"}', 1, "outside-selection")
        memory.observe('{"observation":"Window"}', 7, "matches")
        memory.observe('{"observation":"Door"}', 13, "different-hash")
        frames = [{"step": 0, "sha256": "matches"}, {"step": 7, "sha256": "matches"},
                  {"step": 13, "sha256": "other"}, {"step": 20, "sha256": "last"}]
        self.assertEqual(memory.for_answer(frames), [
            {"step": 7, "sha256": "matches", "note": "Window", "frame": 2},
        ])
