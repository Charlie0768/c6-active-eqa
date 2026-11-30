"""Bounded visual notes for one HM3D episode, with worker-assigned provenance."""
from habitat_paired_pilot import decode_prediction

PROTOCOL = "hm3d-observation-memory-v1"
MAX_NOTES = 4
MAX_CHARS = 160


class ObservationMemory:
    def __init__(self):
        self.notes = []

    def observe(self, raw, step, sha256):
        parsed = decode_prediction(raw)
        note = parsed.get("observation") if isinstance(parsed, dict) else None
        if not isinstance(note, str):
            return None
        note = " ".join(note.split())
        if not note or len(note) > MAX_CHARS:
            return None
        if any(saved["note"].casefold() == note.casefold() for saved in self.notes):
            return None
        entry = {"step": step, "sha256": sha256, "note": note}
        self.notes.append(entry)
        self.notes = self.notes[-MAX_NOTES:]
        return entry

    def for_answer(self, frames):
        numbers = {(frame["step"], frame["sha256"]): number
                   for number, frame in enumerate(frames, 1)}
        return [dict(note, frame=numbers[key]) for note in self.notes
                if (key := (note["step"], note["sha256"])) in numbers]
