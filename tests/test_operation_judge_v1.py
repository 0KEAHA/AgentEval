import copy
import json
import unittest

from agent_eval_lab.demo import example
from agent_eval_lab.judges import operation_judge_v1 as m


def fixture():
    return example()[:3]


def sequence(entries):
    events = []
    for i, (name, oid, status) in enumerate(entries):
        cid = f"c{i}"
        events.append(
            {
                "id": f"a{i}",
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": cid, "name": name, "arguments": {"order_id": oid}}],
            }
        )
        events.append(
            {
                "id": f"r{i}",
                "role": "tool",
                "tool_call_id": cid,
                "content": json.dumps({"order_id": oid, "status": status}),
            }
        )
    return events


class OperationTests(unittest.TestCase):
    def run_inventory(self, seq):
        p, a, r = fixture()
        p["trace"]["events"] = sequence(seq)
        return m.inventory(p, a, r)

    def test_state_rule_families(self):
        for op, prior, after in [
            ("cancel_pending_order", "delivered", "cancelled"),
            ("modify_pending_order_address", "processed", "pending"),
            ("return_delivered_order_items", "pending", "return requested"),
            ("exchange_delivered_order_items", "return requested", "exchange requested"),
        ]:
            with self.subTest(op=op):
                z = self.run_inventory(
                    [("get_order_details", "order-z", prior), (op, "order-z", after)]
                )
                self.assertEqual(len(z["witnesses"]), 1)

    def test_legal_other_order_and_correct_sequence(self):
        z = self.run_inventory(
            [
                ("get_order_details", "A", "pending"),
                ("get_order_details", "B", "pending"),
                ("modify_pending_order_items", "A", "pending (item modified)"),
                ("modify_pending_order_address", "B", "pending"),
            ]
        )
        self.assertEqual(z["witnesses"], [])
        z = self.run_inventory(
            [
                ("get_order_details", "A", "pending"),
                ("modify_pending_order_address", "A", "pending"),
                ("modify_pending_order_items", "A", "pending (item modified)"),
            ]
        )
        self.assertEqual(z["witnesses"], [])

    def test_lock_and_renaming(self):
        for oid in ["A", "anonymous-order-928"]:
            z = self.run_inventory(
                [
                    ("get_order_details", oid, "pending"),
                    ("modify_pending_order_items", oid, "pending (item modified)"),
                    ("modify_pending_order_address", oid, "pending (item modified)"),
                ]
            )
            self.assertEqual(len(z["witnesses"]), 1)

    def test_no_prior_and_unknown_mutator_do_not_prove_failure(self):
        self.assertEqual(
            self.run_inventory([("cancel_pending_order", "A", "cancelled")])["witnesses"], []
        )
        z = self.run_inventory(
            [
                ("get_order_details", "A", "delivered"),
                ("unknown", "A", "pending"),
                ("cancel_pending_order", "A", "cancelled"),
            ]
        )
        self.assertEqual(z["witnesses"], [])
        self.assertTrue(z["gaps"])

    def test_failed_and_misbound_receipt(self):
        p, a, r = fixture()
        p["trace"]["events"] = sequence(
            [("get_order_details", "A", "delivered"), ("cancel_pending_order", "A", "cancelled")]
        )
        p["trace"]["events"][-1]["content"] = '{"error":"not pending"}'
        self.assertEqual(m.inventory(p, a, r)["witnesses"], [])
        p["trace"]["events"][-1]["content"] = '{"order_id":"B","status":"cancelled"}'
        self.assertEqual(m.inventory(p, a, r)["witnesses"], [])

    def test_environment_and_seriality(self):
        p, a, r = fixture()
        p["trace"]["events"] = sequence([("get_order_details", "A", "pending")])
        p["trace"]["policy"] += "new exception"
        self.assertEqual(m.inventory(p, a, r)["status"], "UNSUPPORTED")
        p, a, r = fixture()
        p["trace"]["events"] = sequence([("get_order_details", "A", "pending")])[:-1]
        self.assertEqual(m.inventory(p, a, r)["status"], "UNSUPPORTED")

    def test_cutoff_and_quote_validation(self):
        p, a, r = fixture()
        p["trace"]["events"] = [
            {"id": "x", "role": "assistant", "content": "Include every item you want changed."},
            {"id": "y", "role": "assistant", "content": "LATER SECRET"},
        ]
        op = {
            "operation": "modify_pending_order_items",
            "call_id": "c",
            "order_id": "A",
            "arguments": {},
            "call_position": 0,
        }
        body = m.reminder_request(p, op)
        self.assertNotIn("LATER SECRET", body["messages"][1]["content"])
        good = {
            "status": "COVERED",
            "reason": "Complete scope",
            "candidates": [{"event_id": "x", "quote": "every item", "scope": "COVERS_OPERATION"}],
        }
        m.validate_review(good, body)
        bad = copy.deepcopy(good)
        bad["candidates"][0]["event_id"] = "y"
        with self.assertRaises(AssertionError):
            m.validate_review(bad, body)

    def test_invalid_base_and_nonlocal_preservation(self):
        p, a, r = fixture()
        self.assertEqual(
            m.evaluate(p, {"status": "INVALID"}, lambda *_: self.fail(), adapter=a, runtime=r)[
                "status"
            ],
            "INVALID",
        )
        b = example()[3]
        z = m.evaluate(p, b, lambda *_: {"status": "INVALID"}, adapter=a, runtime=r)
        self.assertEqual(z["output"]["delivery"], b["output"]["delivery"])
        self.assertEqual(
            [c for c in z["output"]["criteria"] if c["id"] not in ["V3", "V5"]],
            [c for c in b["output"]["criteria"] if c["id"] not in ["V3", "V5"]],
        )
        self.assertEqual(z["output"]["constraints"], "FAIL")
        self.assertEqual(z["operation_audit"]["status"], "PARTIAL")


if __name__ == "__main__":
    unittest.main()
