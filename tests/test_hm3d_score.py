"""Keep insufficient, unreviewed, and semantically wrong outputs distinct."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hm3d_score import judge_answer, score_prediction, validate_prediction
from score_answers import evidence_metrics


class HM3DScoringTest(unittest.TestCase):
    def test_only_explicit_references_are_automatically_accepted(self):
        prediction = {"valid_answer_json": True, "answer": "  DOG  Crate. "}
        self.assertEqual(judge_answer(prediction, ["Under the stairs", "Dog crate"], None),
                         (True, "reference_match"))
        self.assertEqual(judge_answer(prediction, ["Under the stairs"], None),
                         (None, "answer_review_pending"))
        self.assertEqual(judge_answer(dict(prediction, answer="True"), ["No"], None),
                         (False, "yes_no_alias"))

    def test_manual_review_is_bound_to_raw_answer(self):
        prediction = {"valid_answer_json": True, "answer": "Kennel", "raw": "original-response"}
        review = {"raw": "original-response", "correct": True, "note": "Kennel matches the reference."}
        self.assertEqual(judge_answer(prediction, ["Dog crate"], review), (True, "manual_answer_review"))
        with self.assertRaisesRegex(ValueError, "raw output"):
            judge_answer(dict(prediction, raw="different-response"), ["Dog crate"], review)

    def test_multiframe_evidence_can_be_preserved_without_a_sufficient_citation(self):
        evidence = evidence_metrics([[3, 7]], 20, [0, 3, 7, 20], 3)
        self.assertEqual(evidence, {"trajectory_has_evidence": True, "selected_frames_have_evidence": True,
                                    "citation_has_evidence": False})
        with self.assertRaisesRegex(ValueError, "sufficient frame groups"):
            evidence_metrics([[1]], 0, [0], 0)

    def test_diagnostics_separate_drop_abstention_and_pending(self):
        reference = {"answer": "Dog crate", "category": "object localization"}
        prediction = {"trace_sha256": "same", "actions_used": 20, "selected_steps": [0, 7, 13, 20],
                      "cited_step": None, "answer": "unknown", "valid_answer_json": True}
        review = {"trace_sha256": "same", "sufficient_frame_groups": [[5]], "note": "Audited frames"}
        self.assertEqual(score_prediction(prediction, reference, review)["diagnostic"],
                         "evidence_dropped_by_selection")
        retained = score_prediction(prediction, reference, dict(review, sufficient_frame_groups=[[7]]))
        self.assertEqual(retained["answer_status"], "abstained")
        self.assertEqual(retained["diagnostic"], "answer_incorrect_with_evidence")
        pending = score_prediction(prediction, reference, dict(review, sufficient_frame_groups=None))
        self.assertIsNone(pending["trajectory_has_evidence"])
        self.assertEqual(pending["diagnostic"], "evidence_review_pending")

    def test_saved_citation_must_match_raw_frame_and_selected_hash(self):
        trace = {"frames": [{"image": "step-00.png", "sha256": "first"}]}
        prediction = {"trace_sha256": "trace", "actions_used": 0, "selected_steps": [0],
                      "selected_images": ["step-00.png"], "selected_hashes": ["first"], "answer": "yes",
                      "answer_frame": 1, "cited_step": 0, "valid_answer_json": True,
                      "raw": '{"answer":"yes","frame":1}'}
        validate_prediction(prediction, trace, "trace", "B0", "first")
        with self.assertRaisesRegex(ValueError, "citation"):
            validate_prediction(dict(prediction, cited_step=1), trace, "trace", "B0", "first")
        with self.assertRaisesRegex(ValueError, "manifest"):
            validate_prediction(dict(prediction, selected_hashes=["wrong"]), trace, "trace", "B0", "first")
