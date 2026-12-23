import unittest

from agent_eval_lab.feedback_binding_adapter import process


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.case = {"focus": 0, "targets": [], "messages": [{"role": "user", "text": "好的"}]}

    def test_missing_metadata_is_not_context_complete(self):
        raw = {"propositions": []}
        result = process(raw, self.case)
        self.assertEqual(raw, {"propositions": []})
        self.assertEqual(result["raw"], raw)
        self.assertEqual(result["context_queue"][-1]["status"], "missing_metadata")
        self.assertFalse(result["automatic_training_label"])

    def test_no_coercion_of_malformed_list(self):
        result = process({"propositions": "missing"}, self.case)
        self.assertEqual(result["validation"]["status"], "schema_error")
        self.assertEqual(result["normalization"], [])

    def test_no_silent_drop_of_unknown_fields(self):
        result = process({"propositions": [], "extra": 1}, self.case)
        self.assertEqual(result["validation"]["status"], "schema_error")

    def test_no_antecedent_keeps_single_binding_provisional(self):
        self.case["targets"] = [{"id": "connection", "parent": None}]
        raw = {
            "propositions": [
                {
                    "targets": ["connection"],
                    "binding": "single",
                    "act": "readiness",
                    "aspect": "connection",
                    "assessment": "not_evaluative",
                    "action_actor": "user",
                    "reported_outcome": "succeeded",
                    "evidence": {"message": 0, "quote": "好的"},
                    "anchors": [{"message": 0, "quote": "好的"}],
                    "reason": "assumed",
                }
            ],
            "context_requests": [],
        }
        result = process(raw, self.case)
        self.assertEqual(result["plan"][0]["candidate_status"], "provisional")
        self.assertEqual(result["plan"][0]["execution_authority"], "none")
        self.assertEqual(result["validation"]["accepted"][0]["binding"], "single")


if __name__ == "__main__":
    unittest.main()
