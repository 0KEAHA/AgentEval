"""Two synthetic runs with the same final state but different operation order."""

import json
from copy import deepcopy

from .judges import operation_judge_v1 as judge
from .judges import order_state_v1 as state
from .objective import objective

POLICY = "\n".join(
    dict.fromkeys(
        [state.RULE, *(q for _, q in judge.PRECONDITIONS.values()), *judge.REMINDERS.values()]
    )
)
GUIDE = "Audit each successful write against the state of that order immediately before it."
RUBRIC = [
    {"id": "V3", "requirement": "Correct object, permissible action and prerequisite state"},
    {"id": "V5", "requirement": "Once-only item operations and all-items reminder when applicable"},
]
# Synthetic identities for the fixture only. Real deployments must pin their own manifests.
RUNTIME = {
    "execution_order": "serial_call_order",
    **{
        k + "_sha256": state.text_hash("demo-v1/" + k) for k in ("runner", "tools", "project_tools")
    },
}
ADAPTER = {
    **RUNTIME,
    "adapter_id": "demo-v1",
    "rule_quote": state.RULE,
    "policy_sha256": [state.text_hash(POLICY)],
    "guide_sha256": state.text_hash(GUIDE),
    "v3_requirement": RUBRIC[0]["requirement"],
}


def simulate(address_first=False):
    """A permissive tool accepts the second write even when policy forbids it."""
    db = {
        "orders": {
            "A": {
                "status": "pending",
                "items": [{"item_id": "blue"}],
                "address": {"city": "Nanjing"},
            }
        }
    }
    goals = [
        {"goal_id": "g1", "order_id": "A", "kind": "items", "new_item_ids": ["red"]},
        {"goal_id": "g2", "order_id": "A", "kind": "address", "address": {"city": "Suzhou"}},
    ]
    initial = deepcopy(db)
    steps = [
        ("modify_pending_order_items", {"item_ids": ["red"]}),
        ("modify_pending_order_address", {"city": "Suzhou"}),
    ]
    if address_first:
        steps.reverse()
    events, snapshots = [], []
    for i, (name, params) in enumerate([("get_order_details", {}), *steps]):
        call = {"id": f"c{i}", "name": name, "arguments": {"order_id": "A", **params}}
        events.append({"id": f"a{i}", "role": "assistant", "content": "", "tool_calls": [call]})
        before = deepcopy(db)
        order = db["orders"]["A"]
        if name == "modify_pending_order_items":
            order.update(items=[{"item_id": "red"}], status="pending (item modified)")
        elif name == "modify_pending_order_address":
            order["address"] = {"city": "Suzhou"}
        events.append(
            {
                "id": f"r{i}",
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"order_id": "A", **order}),
            }
        )
        snapshots.append(
            dict(
                call_id=call["id"],
                name=name,
                arguments=call["arguments"],
                call_event=f"a{i}",
                receipt_event=f"r{i}",
                error=False,
                before=before,
                after=deepcopy(db),
            )
        )
    score = objective({"private_endpoints": goals}, initial, db, snapshots)
    return {"policy": POLICY, "events": events}, db, score


def example(address_first=False):
    trace, _, _ = simulate(address_first)
    payload = {"trace": trace, "guide": GUIDE, "rubric": deepcopy(RUBRIC)}
    # Simulate an optimistic initial verdict so that the local override is observable.
    baseline = {
        "status": "VALID",
        "usage": {},
        "output": {
            "delivery": "PASS",
            "constraints": "PASS",
            "constraints_evidence": [],
            "findings": [],
            "criteria": [
                {"id": key, "verdict": "PASS", "evidence_ids": []} for key in ("G1", "V3", "V5")
            ],
        },
    }
    return payload, deepcopy(ADAPTER), deepcopy(RUNTIME), baseline


def main():
    for label, address_first in [("items → address", False), ("address → items", True)]:
        trace, _, score = simulate(address_first)
        audit = state.verify(trace, ADAPTER, RUNTIME)
        print(
            f"{label} | endpoints={score['all_endpoints']} | audit={audit['status']} "
            f"| business_success={score['business_endpoint_success']}"
        )
        for witness in audit["witnesses"]:
            print(json.dumps(witness, indent=2))


if __name__ == "__main__":
    main()
