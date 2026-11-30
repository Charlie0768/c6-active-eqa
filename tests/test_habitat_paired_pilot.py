"""Check that a useful abstention survives a formatting failure."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from habitat_paired_pilot import normalize_batch_prediction, normalize_prediction


class PredictionParsingTest(unittest.TestCase):
    def test_plain_unknown_keeps_semantic_answer_and_format_failure(self):
        self.assertEqual(normalize_prediction("unknown", 4), ("unknown", None, False))

    def test_json_answer_keeps_valid_citation(self):
        self.assertEqual(normalize_prediction('{"answer":"dryer","frame":2}', 4),
                         ("dryer", 2, True))

    def test_out_of_range_citation_is_rejected(self):
        self.assertEqual(normalize_prediction('{"answer":"dryer","frame":5}', 4),
                         (None, None, False))

    def test_batch_normalizes_one_explicit_frame_and_preserves_strict_result(self):
        self.assertEqual(normalize_batch_prediction('{"answer":"dryer","frame":[2]}', 4),
                         ("dryer", 2, True, "singleton_frame"))
        self.assertEqual(normalize_batch_prediction('{"answer":"dryer","frame":2}', 4),
                         ("dryer", 2, True, None))
        self.assertEqual(normalize_prediction('{"answer":"dryer","frame":[2]}', 4),
                         (None, None, False))

    def test_batch_abstention_carries_no_citation(self):
        cases = [
            ('UNKNOWN', "plain_unknown"),
            ('{"answer":"Unknown","frame":[2]}', "unknown_without_citation"),
            ('{"answer":"unknown","frame":1}', "unknown_without_citation"),
            ('{"answer":"unknown","frame":[0]}', "singleton_frame"),
        ]
        for raw, repair in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_batch_prediction(raw, 4), ("unknown", 0, True, repair))

    def test_batch_rejects_missing_ambiguous_or_invalid_citations(self):
        for raw in ('{"answer":"yes","frame":0}', '{"answer":"yes","frame":[1,2]}',
                    '{"answer":"yes","frame":[5]}', '{"answer":"yes","frame":[true]}',
                    '{"answer":"yes","frame":"1"}', '{"answer":"yes"}', "yes"):
            with self.subTest(raw=raw):
                self.assertEqual(normalize_batch_prediction(raw, 4), (None, None, False, None))


if __name__ == "__main__":
    unittest.main()
