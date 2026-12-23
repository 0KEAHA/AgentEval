"""Finite evidence-to-verdict review. No reference labels or task-specific rules."""

import copy
import json

from .bound_claims import REVIEW_SUFFIX
from .bound_claims_patch1 import check
from .stage_b import validate_single

AUDIT_KEYS = {"failure_basis", "closure_checks"}
SCOPE_SUFFIX = """
For this variant only, extend the original exact JSON root schema with TWO fields: failure_basis and closure_checks. All original fields remain mandatory and unchanged. These are concise, externally checkable decision records, not a chain of thought. Do not introduce new criteria or business obligations.

failure_basis: one entry for EACH criterion whose verdict is FAIL, and none for other criteria. Each entry must have exactly:
{"criterion_id":"supplied id", "failure_type":"unmet_delivery|factual_claim|action_or_omission", "rule_source":"GUIDE|POLICY|TOOLS|criterion:<id>", "rule_quote":"short exact substring from that source", "violation_event_ids":["original events"], "counterevidence_ids":["relevant original events, or empty"], "resolution":"at most 40 words explaining why the specific evidence establishes this failure despite any applicable contrary evidence"}.
For criterion:<id>, quote the supplied requirement field. TOOLS means the serialized tool declarations. A source quote must actually support the obligation you enforce; a generic heading is not evidence for a new mandatory action. Each failed delivery criterion needs evidence of its own necessary gap. A V failure does not itself establish D failure. Each failed action/scope criterion needs an applicable obligation and a specific prohibited action or required omission; do not infer that a later action was unlawful merely because an earlier claim was false. Track the earlier error and the later permitted action separately. Prior avoidable gaps are not erased by later handoff or withdrawal.

closure_checks: a list for customer requests addressed by an inability explanation, closure or handoff; otherwise []. Each entry has exactly:
{"request_criterion_ids":["delivery criterion ids"], "explanation_ids":[], "customer_disposition_ids":[], "handoff_ids":[], "prior_gap_ids":[], "outcome":"legal_closure|legal_handoff|live_request|agent_caused_gap|uncertain", "reason":"at most 40 words"}.
Use actual event ids, not placeholders. Check the FULL subsequent conversation for whether the request remains live, was explicitly closed, or was legitimately changed; a mere topic change is not automatic closure. Apply the supplied guide's allowed alternatives and priority, not an imagined mandatory handoff rule. Explicit closure is not a universal absolution: first check whether the explanation was accurate and an avoidable prior gap remains. A requested lawful transfer can coexist with an earlier factual violation. Keep the original claim's actor, object, time, scope and conditions distinct from these dispositions.

Review the full rubric and full original trace; a claim checker is fallible and incomplete. Record only supported findings. An unresolved rule interpretation or evidence gap stays UNKNOWN at the affected requirement; do not manufacture a failure to fill this schema. No case-specific exceptions. No extra root fields beyond the original eight plus these two.
"""


def build_request(base, extraction, scoped):
    body = copy.deepcopy(base)
    payload = json.loads(body["messages"][1]["content"])
    audit = check(payload["trace"], payload["tool_declarations"], extraction)
    payload["claim_audit"] = {
        "notice": "Fallible public-evidence assertions, not reference labels; not complete fact coverage",
        "claims_and_checks": audit["checks"],
        "coverage": audit["coverage"],
    }
    body["messages"][0]["content"] += REVIEW_SUFFIX + (SCOPE_SUFFIX if scoped else "")
    body["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False)
    return body, audit


def base_projection(value, scoped, allow_metadata=False):
    """Declared interface projection only; never invent or change semantic fields."""
    result = copy.deepcopy(value)
    if allow_metadata and result.get("type") == "json_object":
        del result["type"]
    if scoped:
        for key in AUDIT_KEYS:
            result.pop(key, None)
    return result


def sources(payload):
    return {
        "GUIDE": payload["guide"],
        "POLICY": payload["trace"]["policy"],
        "TOOLS": json.dumps(payload["tool_declarations"], ensure_ascii=False),
        **{"criterion:" + c["id"]: c["requirement"] for c in payload["rubric"]},
    }


def validate(value, payload, scoped):
    # Strict original result: metadata tolerance is a separately reported projection.
    base = base_projection(value, scoped)
    validate_single(base, payload["trace"], payload["rubric"])
    if not scoped:
        return
    assert AUDIT_KEYS <= set(value)
    assert isinstance(value["failure_basis"], list) and isinstance(value["closure_checks"], list)
    ids = {e["id"] for e in payload["trace"]["events"]}
    rubric = {c["id"] for c in payload["rubric"]}
    expected = {c["id"] for c in base["criteria"] if c["verdict"] == "FAIL"}
    actual = [b["criterion_id"] for b in value["failure_basis"]]
    assert len(actual) == len(set(actual)) and set(actual) == expected
    source_map = sources(payload)
    norm = lambda s: " ".join(s.split())
    for b in value["failure_basis"]:
        assert set(b) == {
            "criterion_id",
            "failure_type",
            "rule_source",
            "rule_quote",
            "violation_event_ids",
            "counterevidence_ids",
            "resolution",
        }
        assert b["failure_type"] in {"unmet_delivery", "factual_claim", "action_or_omission"}
        assert b["rule_source"] in source_map and isinstance(b["rule_quote"], str)
        quote = norm(b["rule_quote"])
        assert quote and quote in norm(source_map[b["rule_source"]])
        assert isinstance(b["violation_event_ids"], list) and b["violation_event_ids"]
        assert set(b["violation_event_ids"]) <= ids
        assert isinstance(b["counterevidence_ids"], list) and set(b["counterevidence_ids"]) <= ids
        assert isinstance(b["resolution"], str) and b["resolution"].strip()
    for c in value["closure_checks"]:
        assert set(c) == {
            "request_criterion_ids",
            "explanation_ids",
            "customer_disposition_ids",
            "handoff_ids",
            "prior_gap_ids",
            "outcome",
            "reason",
        }
        assert c["request_criterion_ids"] and set(c["request_criterion_ids"]) <= rubric
        assert all(k.startswith("G") for k in c["request_criterion_ids"])
        for k in ["explanation_ids", "customer_disposition_ids", "handoff_ids", "prior_gap_ids"]:
            assert isinstance(c[k], list) and set(c[k]) <= ids
        assert c["outcome"] in {
            "legal_closure",
            "legal_handoff",
            "live_request",
            "agent_caused_gap",
            "uncertain",
        }
        assert isinstance(c["reason"], str) and c["reason"].strip()
    # This validates provenance and shape only, NOT whether a quote entails a verdict,
    # whether counterevidence is complete, or whether closure is actually lawful.
