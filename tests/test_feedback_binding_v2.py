import copy
import unittest

from agent_eval_lab.feedback_binding_v2 import context_queue, observations, plan, validate


class PropositionTests(unittest.TestCase):
    def setUp(self):
        self.case = {
            "focus": 1,
            "targets": [
                {"id": "root", "parent": None},
                {"id": "a", "parent": "root"},
                {"id": "b", "parent": "root"},
            ],
            "messages": [
                {"role": "assistant", "text": "A和B已经生成。"},
                {"role": "user", "text": "A不对。A和B都不要再改。"},
            ],
        }
        self.p = dict(
            targets=["a"],
            binding="single",
            act="correction",
            aspect="内容",
            assessment="negative",
            action_actor="agent",
            reported_outcome="not_stated",
            evidence={"message": 1, "quote": "A不对"},
            anchors=[{"message": 0, "quote": "A和B"}],
            reason="A explicitly named",
        )

    def result(self, *props):
        return validate(dict(propositions=list(props or [self.p]), context_requests=[]), self.case)

    def test_joint_request_keeps_known_scope(self):
        self.p.update(
            targets=["a", "b"], binding="joint", act="request", assessment="not_evaluative"
        )
        r = self.result()
        self.assertEqual(plan(r)[0]["route"], "record_requirement")
        self.assertEqual(context_queue(r), [])
        self.assertEqual(observations(r, "a")["direct"], [])
        self.assertEqual(len(observations(r, "a")["related"]), 1)

    def test_alternatives_require_context_without_confidence(self):
        self.p.update(targets=["a", "b"], binding="alternatives")
        r = self.result()
        self.assertEqual(plan(r)[0]["route"], "resolve_reference")
        self.assertEqual(context_queue(r)[0]["status"], "pending_context")

    def test_empty_binding_is_retained_as_unresolved(self):
        self.p.update(targets=[], binding="unresolved", anchors=[])
        self.assertEqual(plan(self.result())[0]["route"], "resolve_reference")

    def test_readiness_can_report_prerequisite_success(self):
        self.p.update(
            act="readiness",
            assessment="not_evaluative",
            reported_outcome="succeeded",
            action_actor="user",
        )
        r = self.result()
        self.assertEqual(plan(r)[0]["route"], "verify_precondition")
        self.assertFalse(observations(r, "root")["direct"])

    def test_quoted_negative_not_development_fault(self):
        self.p.update(act="quotation", assessment="not_evaluative")
        self.assertEqual(plan(self.result())[0]["route"], "exclude_quoted_evaluation")

    def test_schema_error_is_local(self):
        bad = copy.deepcopy(self.p)
        bad["surprise"] = True
        r = self.result(self.p, bad)
        self.assertEqual((len(r["accepted"]), len(r["rejected"])), (1, 1))
        self.assertEqual(context_queue(r)[-1]["status"], "pending_schema_review")

    def test_schema_failure_is_not_silent_empty(self):
        r = validate({"propositions": []}, self.case)
        self.assertEqual(r["status"], "schema_error")
        self.assertTrue(context_queue(r))

    def test_no_technical_or_causal_upgrade(self):
        r = plan(self.result())[0]
        self.assertEqual(r["root_cause"], "not_established")
        self.assertEqual(r["technical_verification"], "not_performed")
        self.assertFalse(r["automatic_edit"])

    def test_exact_quote_not_semantic_certificate(self):
        self.p["targets"] = ["b"]  # Deliberate wrong semantic interpretation.
        r = self.result()
        self.assertEqual(len(r["accepted"]), 1)
        self.assertFalse(r["semantic_verified"])

    def test_no_inheritance(self):
        r = self.result()
        self.assertFalse(observations(r, "root")["direct"])
        self.assertFalse(observations(r, "b")["direct"])

    def test_request_cannot_report_completed_action(self):
        self.p.update(act="request", assessment="not_evaluative", reported_outcome="succeeded")
        self.assertFalse(self.result()["accepted"])

    def test_invalid_quote_rejected(self):
        self.p["evidence"]["quote"] = "不存在的文字"
        self.assertFalse(self.result()["accepted"])


if __name__ == "__main__":
    unittest.main()
