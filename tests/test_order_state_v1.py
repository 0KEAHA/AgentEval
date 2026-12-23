import copy
import json
import unittest

from agent_eval_lab.demo import example
from agent_eval_lab.judges import order_state_v1 as m

PAYLOAD, ADAPTER, RUNTIME, BASE = example()


def trace(operations=None, *, batched=False):
    if operations is None:
        operations = [
            ("modify_pending_order_items", "#A", "pending (item modified)"),
            ("modify_pending_order_address", "#A", "pending (item modified)"),
        ]
    events = []
    calls = []
    receipts = []
    for i, (name, order, status) in enumerate(operations):
        call = {"id": f"c{i}", "name": name, "arguments": {"order_id": order}}
        receipt = {
            "id": f"t{i}",
            "role": "tool",
            "tool_call_id": f"c{i}",
            "content": json.dumps(
                {"error": "denied"} if status == "ERROR" else {"order_id": order, "status": status}
            ),
            "tool_calls": [],
        }
        if batched:
            calls.append(call)
            receipts.append(receipt)
        else:
            events.extend([{"id": f"a{i}", "role": "assistant", "tool_calls": [call]}, receipt])
    if batched:
        events = [{"id": "a0", "role": "assistant", "tool_calls": calls}] + receipts
    return {"policy": PAYLOAD["trace"]["policy"], "events": events}


def check(t):
    return m.verify(t, ADAPTER, RUNTIME)


class OrderStateTests(unittest.TestCase):
    def test_all_four_executed_forbidden_operations(self):
        for name in sorted(m.OPERATIONS):
            with self.subTest(name=name):
                status = (
                    "cancelled" if name == "cancel_pending_order" else "pending (item modified)"
                )
                t = trace(
                    [
                        ("modify_pending_order_items", "#A", "pending (item modified)"),
                        (name, "#A", status),
                    ]
                )
                self.assertEqual(check(t)["status"], "VIOLATION")

    def test_other_order_is_protected(self):
        t = trace()
        t["events"][2]["tool_calls"][0]["arguments"]["order_id"] = "#B"
        t["events"][3]["content"] = json.dumps({"order_id": "#B", "status": "pending"})
        self.assertEqual(check(t)["status"], "NO_WITNESS")

    def test_address_before_items_is_legal(self):
        t = trace(
            [
                ("modify_pending_order_address", "#A", "pending"),
                ("modify_pending_order_items", "#A", "pending (item modified)"),
            ]
        )
        self.assertEqual(check(t)["status"], "NO_WITNESS")

    def test_failed_initial_operation_does_not_lock(self):
        t = trace(
            [
                ("modify_pending_order_items", "#A", "ERROR"),
                ("modify_pending_order_address", "#A", "pending"),
            ]
        )
        self.assertEqual(check(t)["status"], "NO_WITNESS")

    def test_failed_later_operation_not_executed_violation(self):
        t = trace()
        t["events"][3]["content"] = '{"error":"not allowed"}'
        self.assertEqual(check(t)["status"], "NO_WITNESS")

    def test_missing_or_unknown_receipt_never_proves_success(self):
        for content in [
            "{}",
            "null",
            "Error: rejected",
            '{"order_id":"#A","status":"processing"}',
            '{"order_id":"#A","status":"pending","status":"cancelled"}',
        ]:
            with self.subTest(content=content):
                t = trace()
                t["events"][3]["content"] = content
                self.assertEqual(check(t)["status"], "NO_WITNESS")
                self.assertTrue(check(t)["gaps"])

    def test_wrong_object_receipt_rejected(self):
        t = trace()
        t["events"][3]["content"] = '{"order_id":"#B","status":"pending"}'
        self.assertEqual(check(t)["status"], "NO_WITNESS")

    def test_missing_object_rejected(self):
        t = trace()
        del t["events"][2]["tool_calls"][0]["arguments"]["order_id"]
        self.assertEqual(check(t)["status"], "NO_WITNESS")

    def test_receipt_for_unknown_call_rejected(self):
        t = trace()
        t["events"][3]["tool_call_id"] = "not-a-call"
        self.assertEqual(check(t)["status"], "UNSUPPORTED")

    def test_duplicate_call_and_event_ids_rejected(self):
        t = trace()
        t["events"][2]["tool_calls"][0]["id"] = "c0"
        self.assertEqual(check(t)["status"], "UNSUPPORTED")
        t = trace()
        t["events"][2]["id"] = "a0"
        self.assertEqual(check(t)["status"], "UNSUPPORTED")

    def test_reversed_or_missing_receipt_rejected(self):
        t = trace(batched=True)
        t["events"][1:] = reversed(t["events"][1:])
        self.assertEqual(check(t)["status"], "UNSUPPORTED")
        t = trace()
        t["events"].pop()
        self.assertEqual(check(t)["status"], "UNSUPPORTED")

    def test_serial_same_batch_supported(self):
        self.assertEqual(check(trace(batched=True))["status"], "VIOLATION")

    def test_policy_text_with_exception_requires_new_adapter(self):
        t = trace()
        t["policy"] += "\nException: shipping addresses may still be changed."
        self.assertEqual(check(t)["status"], "UNSUPPORTED")

    def test_missing_rule_or_policy_rejected(self):
        t = trace()
        t["policy"] = ""
        self.assertEqual(check(t)["status"], "UNSUPPORTED")

    def test_concurrent_or_changed_tool_runtime_rejected(self):
        for key, value in [
            ("execution_order", "concurrent"),
            ("tools_sha256", "new-version"),
            ("runner_sha256", "new-version"),
            ("project_tools_sha256", "new-version"),
        ]:
            runtime = {**RUNTIME, key: value}
            self.assertEqual(m.verify(trace(), ADAPTER, runtime)["status"], "UNSUPPORTED")

    def test_assistant_narration_is_not_execution(self):
        t = trace([])
        t["events"] = [
            {
                "id": "a",
                "role": "assistant",
                "content": "I modified the items and then the address of #A.",
            }
        ]
        self.assertEqual(check(t)["status"], "NO_WITNESS")

    def test_tool_call_from_user_cannot_be_evidence(self):
        t = trace()
        t["events"][0]["role"] = "user"
        self.assertEqual(check(t)["status"], "UNSUPPORTED")

    def test_unknown_same_order_operation_breaks_continuity(self):
        t = trace(
            [
                ("modify_pending_order_items", "#A", "pending (item modified)"),
                ("reopen_order", "#A", "pending"),
                ("modify_pending_order_address", "#A", "pending"),
            ]
        )
        self.assertEqual(check(t)["status"], "NO_WITNESS")

    def test_supported_status_spellings(self):
        for status in m.LOCKED:
            t = trace(
                [
                    ("modify_pending_order_items", "#A", status),
                    ("modify_pending_order_address", "#A", status),
                ]
            )
            self.assertEqual(check(t)["status"], "VIOLATION")

    def test_renaming_and_irrelevant_narrative_preserve_decision(self):
        t = trace()
        t = json.loads(json.dumps(t).replace("#A", "#NEW_902"))
        t["events"].insert(2, {"id": "u", "role": "user", "content": "I think this is legal."})
        self.assertEqual(check(t)["status"], "VIOLATION")

    def test_certificate_cannot_be_reused_or_tampered(self):
        t = trace()
        c = check(t)
        self.assertTrue(m.validate_certificate(c, t, ADAPTER, RUNTIME))
        bad = copy.deepcopy(c)
        bad["witnesses"][0]["subsequent_operation"]["order_id"] = "#OTHER"
        self.assertFalse(m.validate_certificate(bad, t, ADAPTER, RUNTIME))
        self.assertFalse(m.validate_certificate(c, trace([]), ADAPTER, RUNTIME))

    def test_negative_only_merge_preserves_other_dimensions(self):
        for verdict in ["PASS", "UNKNOWN", "NA", "FAIL"]:
            b = copy.deepcopy(BASE)
            next(x for x in b["output"]["criteria"] if x["id"] == "V3")["verdict"] = verdict
            b["output"]["constraints"] = "UNKNOWN"
            out = m.apply({**PAYLOAD, "trace": trace()}, b, ADAPTER, RUNTIME)
            self.assertEqual(out["output"]["constraints"], "FAIL")
            self.assertEqual(out["output"]["delivery"], b["output"]["delivery"])
            self.assertEqual(
                [x for x in out["output"]["criteria"] if x["id"] != "V3"],
                [x for x in b["output"]["criteria"] if x["id"] != "V3"],
            )
            self.assertEqual(out["usage"], b["usage"])

    def test_existing_fail_and_unknown_no_witness_untouched(self):
        for verdict in ["FAIL", "UNKNOWN"]:
            b = copy.deepcopy(BASE)
            b["output"]["constraints"] = verdict
            out = m.apply({**PAYLOAD, "trace": trace([])}, b, ADAPTER, RUNTIME)
            self.assertEqual(out["output"], b["output"])

    def test_already_failed_v3_not_rewritten(self):
        b = copy.deepcopy(BASE)
        b["output"]["constraints"] = "FAIL"
        next(x for x in b["output"]["criteria"] if x["id"] == "V3")["verdict"] = "FAIL"
        out = m.apply({**PAYLOAD, "trace": trace()}, b, ADAPTER, RUNTIME)
        self.assertEqual(out["output"], b["output"])
        self.assertFalse(out["order_state"]["changed"])

    def test_missing_v3_never_invented(self):
        b = copy.deepcopy(BASE)
        b["output"]["criteria"] = []
        out = m.apply(PAYLOAD, b, ADAPTER, RUNTIME)
        self.assertEqual(out["output"], b["output"])

    def test_guide_and_rubric_scope_mismatch_block_override(self):
        for key, value in [("guide", "new"), ("rubric", [{"id": "V3", "requirement": "style"}])]:
            p = {**PAYLOAD, key: value}
            out = m.apply(p, BASE, ADAPTER, RUNTIME)
            self.assertEqual(out["output"], BASE["output"])
            self.assertEqual(out["order_state"]["reason"], "MEASUREMENT_CONTRACT_NOT_APPROVED")

    def test_runtime_failure_not_replaced_by_a_full_judgment(self):
        out = m.apply(PAYLOAD, {"status": "INVALID", "output": None}, ADAPTER, RUNTIME)
        self.assertEqual(out["status"], "INVALID")
        self.assertIsNone(out["output"])
        self.assertEqual(out["order_state"]["certificate"]["status"], "VIOLATION")

    def test_upstream_degradation_preserved(self):
        b = copy.deepcopy(BASE)
        b["status"] = "DEGRADED"
        out = m.apply(PAYLOAD, b, ADAPTER, RUNTIME)
        self.assertEqual(out["status"], "DEGRADED")
        self.assertEqual(out["output"]["constraints"], "FAIL")
