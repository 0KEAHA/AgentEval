import copy

import pytest

from agent_eval_lab.judges.heldout import (
    projected_single,
    public_trace,
    rubric,
)


def test_public_trace_removes_private_goal_and_rejects_extra_metadata():
    trace = {
        "schema_version": "1",
        "trace_id": "private-run",
        "task_id": "999",
        "task_goal": "hidden future intent",
        "policy": "Public policy",
        "events": [],
    }
    out = public_trace(trace)
    assert out["task_goal"] != trace["task_goal"] and out["task_id"] == "retail"
    trace["reference"] = "PASS"
    with pytest.raises(AssertionError):
        public_trace(trace)


def test_dynamic_requirements_keep_fixed_rule_catalog_and_no_labels():
    rs = rubric(
        [
            {
                "id": "G1",
                "requirement": "Change address.",
                "source_quote": "Change address.",
                "source_rule": "Public retail policy + governing guide",
                "generated_criteria": [1],
            }
        ]
    )
    assert [r["id"] for r in rs] == ["G1", "G_LATER", "V1", "V2", "V3", "V4", "V5", "V6", "V7"]
    assert all("verdict" not in r for r in rs)


def test_metadata_projection_does_not_change_semantics():
    x = {"type": "json_object", "delivery": "UNKNOWN", "constraints": "FAIL", "criteria": []}
    before = copy.deepcopy(x)
    out = projected_single(x)
    assert x == before and out == {k: v for k, v in before.items() if k != "type"}
