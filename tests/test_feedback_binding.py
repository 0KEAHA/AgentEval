"""Safety properties at the boundary between extraction and developer actions."""

import copy
import unittest

from agent_eval_lab.feedback_binding import projection, public_input, review_plan, validate_output


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.case = {
            "focus": 1,
            "targets": [
                {"id": "screen", "parent": None},
                {"id": "size", "parent": "screen"},
                {"id": "layout", "parent": "screen"},
            ],
            "messages": [
                {"role": "assistant", "text": "画面分辨率1024，布局已生成。"},
                {"role": "user", "text": "分辨率不对，布局不要动。"},
                {"role": "assistant", "text": "后来全部修好了"},
            ],
            "reference": {"secret_expected_answer": "never leak"},
        }
        self.edge = {
            "targets": ["size"],
            "resolution": "resolved",
            "aspect": "correctness",
            "signal": "correction",
            "polarity": "negative",
            "attribution": "agent",
            "evidence": {"message": 1, "quote": "分辨率不对"},
            "anchors": [{"message": 0, "quote": "分辨率1024"}],
            "reason": "Local correction",
        }

    def result(self, *edges):
        return validate_output(
            {"relations": list(edges or [self.edge]), "unresolved": []}, self.case
        )

    def test_no_parent_or_sibling_contamination(self):
        r = self.result()
        self.assertEqual(projection(r, "size", "correctness")["state"], "negative")
        for t in ["screen", "layout"]:
            self.assertEqual(projection(r, t, "correctness")["state"], "unobserved")

    def test_positive_does_not_cover_other_aspects(self):
        self.edge["polarity"] = "positive"
        self.assertEqual(projection(self.result(), "size", "completion")["state"], "unobserved")

    def test_no_future_evidence(self):
        self.edge["anchors"] = [{"message": 2, "quote": "全部修好了"}]
        self.assertEqual(len(self.result()["rejected"]), 1)

    def test_no_reference_or_future_in_prompt(self):
        payload = public_input(self.case)
        self.assertNotIn("reference", payload)
        self.assertEqual(len(payload["messages"]), 2)

    def test_fabricated_quote_rejected(self):
        self.edge["evidence"]["quote"] = "你整个画面都做坏了"
        self.assertFalse(self.result()["accepted"])

    def test_unknown_target_rejected(self):
        self.edge["targets"] = ["unseen"]
        self.assertFalse(self.result()["accepted"])

    def test_ambiguity_not_broadcast_as_faults(self):
        self.edge.update(targets=["size", "layout"], resolution="ambiguous")
        r = self.result()
        self.assertEqual(projection(r, "size", "correctness")["state"], "unresolved_reference")
        self.assertEqual(review_plan(r)[0]["action"], "resolve_reference")

    def test_multi_target_cannot_claim_resolved(self):
        self.edge["targets"] = ["size", "layout"]
        self.assertFalse(self.result()["accepted"])

    def test_request_is_not_positive_feedback(self):
        self.edge.update(signal="new_request", polarity="positive")
        self.assertFalse(self.result()["accepted"])

    def test_preservation_is_not_quality_approval(self):
        self.edge.update(
            targets=["layout"], signal="new_request", polarity="none", aspect="preference"
        )
        self.edge["evidence"]["quote"] = "布局不要动"
        r = self.result()
        self.assertEqual(
            projection(r, "layout", "preference")["state"], "mentioned_without_evaluation"
        )
        self.assertEqual(projection(r, "layout", "correctness")["state"], "unobserved")

    def test_contradiction_preserved_not_last_write_wins(self):
        positive = copy.deepcopy(self.edge)
        positive.update(polarity="positive", signal="evaluation")
        # Structural validity alone cannot detect this intentionally wrong interpretation.
        self.assertEqual(
            projection(self.result(self.edge, positive), "size", "correctness")["state"], "mixed"
        )
        self.assertFalse(self.result(positive)["semantic_verified"])

    def test_local_bad_quote_does_not_drop_valid_sibling(self):
        bad = copy.deepcopy(self.edge)
        bad["evidence"]["quote"] = "made up"
        r = self.result(self.edge, bad)
        self.assertEqual((len(r["accepted"]), len(r["rejected"])), (1, 1))

    def test_duplicate_not_counted_twice(self):
        r = self.result(self.edge, copy.deepcopy(self.edge))
        self.assertEqual(len(r["accepted"]), 1)
        self.assertIn("duplicate_relation", r["rejected"][0]["errors"])

    def test_schema_failure_not_empty_success(self):
        r = validate_output({"relations": [], "unresolved": [], "unexpected": 1}, self.case)
        self.assertEqual(r["status"], "schema_error")

    def test_cycle_rejected(self):
        self.case["targets"][0]["parent"] = "size"
        with self.assertRaises(ValueError):
            public_input(self.case)

    def test_actions_are_review_only(self):
        plan = review_plan(self.result())
        self.assertFalse(plan[0]["automatic_edit"])
        self.assertEqual(plan[0]["technical_outcome"], "not_verified")


if __name__ == "__main__":
    unittest.main()
