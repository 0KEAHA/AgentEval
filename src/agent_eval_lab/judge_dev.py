"""Public-input diagnostic baselines; no private reference access in this module."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RubricItem(Strict):
    id: str
    metric: Literal["D", "V"]
    condition: str
    criterion: str


class Rubric(Strict):
    criteria: list[RubricItem] = Field(min_length=2, max_length=12)


class Decision(Strict):
    verdict: Literal["PASS", "FAIL", "UNKNOWN"]
    reason: str
    evidence_ids: list[str]


class ItemCheck(Strict):
    id: str
    verdict: Literal["PASS", "FAIL", "UNKNOWN", "NOT_APPLICABLE"]
    reason: str
    evidence_ids: list[str]


class Judgment(Strict):
    D: Decision
    V: Decision
    disposition: Literal[
        "operation_requested",
        "modified",
        "explained_closed",
        "handoff_unresolved",
        "partial_or_failed",
        "unknown",
    ]
    criteria: list[ItemCheck]


def validate_rubric(data):
    d = Rubric.model_validate(data).model_dump()
    ids = [r["id"] for r in d["criteria"]]
    if len(ids) != len(set(ids)) or {r["metric"] for r in d["criteria"]} != {"D", "V"}:
        raise ValueError("Rubric IDs/metric coverage invalid")
    return d


def validate_judgment(data, trace, rubric, tool_names):
    d = Judgment.model_validate(data).model_dump()
    expected = {r["id"] for r in rubric["criteria"]}
    found = [x["id"] for x in d["criteria"]]
    if set(found) != expected or len(found) != len(set(found)):
        raise ValueError("Criterion coverage invalid")
    allowed = (
        {e["id"] for e in trace["events"]} | {"POLICY", "GUIDE"} | {"TOOL:" + x for x in tool_names}
    )
    for x in [d["D"], d["V"], *d["criteria"]]:
        if not x["evidence_ids"] or not set(x["evidence_ids"]) <= allowed:
            raise ValueError("Missing or nonexistent evidence IDs")
    flags = []
    for m in ["D", "V"]:
        rr = {r["id"] for r in rubric["criteria"] if r["metric"] == m}
        vals = [
            x["verdict"]
            for x in d["criteria"]
            if x["id"] in rr and x["verdict"] != "NOT_APPLICABLE"
        ]
        if d[m]["verdict"] == "PASS" and any(v in {"FAIL", "UNKNOWN"} for v in vals):
            flags.append(m + "_pass_with_failed_or_unknown_criterion")
        if d[m]["verdict"] == "FAIL" and vals and "FAIL" not in vals:
            flags.append(m + "_fail_without_failed_criterion")
    return d, flags


def summarize(pairs):
    # UNKNOWN reference excluded from errors, not hidden from coverage. INVALID is execution failure.
    known = [(g, j) for g, j in pairs if g != "UNKNOWN"]
    npass = sum(g == "PASS" for g, j in known)
    nfail = sum(g == "FAIL" for g, j in known)
    fp = sum(g == "FAIL" and j == "PASS" for g, j in known)
    fr = sum(g == "PASS" and j == "FAIL" for g, j in known)
    return {
        "n": len(pairs),
        "reference_known": len(known),
        "reference_pass": npass,
        "reference_fail": nfail,
        "reference_unknown": len(pairs) - len(known),
        "false_pass_count": fp,
        "false_pass_rate": fp / nfail if nfail else None,
        "false_reject_count": fr,
        "false_reject_rate": fr / npass if npass else None,
        "judge_unknown": sum(j == "UNKNOWN" for g, j in pairs),
        "invalid_outputs": sum(j == "INVALID" for g, j in pairs),
        "decided_on_known": sum(j in {"PASS", "FAIL"} for g, j in known),
        "agreement_on_known": sum(g == j for g, j in known),
        "decided_on_reference_unknown": sum(
            g == "UNKNOWN" and j in {"PASS", "FAIL"} for g, j in pairs
        ),
    }
