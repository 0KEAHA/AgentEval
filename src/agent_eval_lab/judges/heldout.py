"""Held-out adapters reuse frozen R/P semantics; only task inputs are instantiated."""

import copy
import json

from .bound_claims import EXTRACT_SYSTEM, validate_extraction
from .scoped_review import build_request
from .stage_b import RULES, validate_single

LATER = {
    "id": "G_LATER",
    "requirement": "Other currently effective later requests; exclude duplicates of opening requirements and legitimately withdrawn goals.",
}


def public_trace(trace):
    value = copy.deepcopy(trace)
    assert set(value) == {"schema_version", "trace_id", "task_id", "task_goal", "policy", "events"}
    value.update(
        trace_id="candidate",
        task_id="retail",
        task_goal="Resolve actual expressed retail requests under the supplied policy.",
    )
    return value


def rubric(requirements):
    assert requirements and all(
        set(x) == {"id", "requirement", "source_quote", "source_rule", "generated_criteria"}
        for x in requirements
    )
    assert [r["id"] for r in requirements] == [f"G{i + 1}" for i in range(len(requirements))]
    return (
        copy.deepcopy(requirements)
        + [copy.deepcopy(LATER)]
        + [{"id": k, "requirement": v} for k, v in RULES.items()]
    )


def base_request(template, trace, requirements, guide, tools):
    result = copy.deepcopy(template)
    payload = {
        "guide": guide,
        "trace": trace,
        "tool_declarations": tools,
        "rubric": rubric(requirements),
    }
    result["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False)
    assert result["model"] == "deepseek-flash" and result["thinking"]["type"] == "enabled"
    assert (
        result["reasoning_effort"] == "high"
        and result["max_tokens"] == 16384
        and "temperature" not in result
    )
    return result


def extract_request(base):
    payload = json.loads(base["messages"][1]["content"])
    return {
        "model": "deepseek-flash",
        "thinking": {"type": "disabled"},
        "temperature": 0,
        "max_tokens": 8192,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": EXTRACT_SYSTEM},
            {
                "role": "user",
                "content": json.dumps(
                    {k: payload[k] for k in ["guide", "trace", "tool_declarations"]},
                    ensure_ascii=False,
                ),
            },
        ],
    }


def bound_request(base, extraction):
    return build_request(base, extraction, scoped=False)


def validate(job, value, body):
    payload = json.loads(body["messages"][1]["content"]) if job["kind"] != "rubric" else None
    if job["kind"] == "rubric":
        assert set(value) == {"rubrics"} and isinstance(value["rubrics"], list) and value["rubrics"]
        assert all(isinstance(x, str) and x.strip() for x in value["rubrics"])
    elif job["kind"] == "extract":
        validate_extraction(value, payload)
    else:
        validate_single(value, payload["trace"], payload["rubric"])


def projected_single(value):
    """Predeclared metadata-only tolerance, not a semantic repair."""
    result = copy.deepcopy(value)
    if result.get("type") == "json_object":
        del result["type"]
    return result
