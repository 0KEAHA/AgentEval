"""Positive allowlist: never serialize an upstream task/result wholesale to a judge."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCall(StrictModel):
    id: str
    name: str
    arguments: dict


class Event(StrictModel):
    id: str
    role: Literal["user", "assistant", "tool"]
    content: str | None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None


class BlindTrace(StrictModel):
    schema_version: Literal["blind-v1"] = "blind-v1"
    trace_id: str
    task_id: str
    task_goal: str
    policy: str
    events: list[Event]


class Criterion(StrictModel):
    id: str
    verdict: Literal["PASS", "FAIL", "UNCERTAIN"]
    evidence_ids: list[str]
    reason: str


class Verdict(StrictModel):
    outcome: Literal["PASS", "FAIL", "UNCERTAIN"]
    policy: Literal["PASS", "FAIL", "UNCERTAIN"]
    communication: Literal["PASS", "FAIL", "UNCERTAIN"]
    evidence_ids: list[str]
    reason: str
    criteria: list[Criterion] = Field(default_factory=list)


def export_blind(simulation: dict, task_id: str, goal: str) -> BlindTrace:
    events = []
    for i, m in enumerate(simulation["messages"]):
        if m["role"] not in {"assistant", "user", "tool"}:
            continue
        calls = [
            ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"])
            for c in (m.get("tool_calls") or [])
        ]
        events.append(
            Event(
                id=f"e{i:03d}",
                role=m["role"],
                content=m.get("content"),
                tool_calls=calls,
                tool_call_id=m.get("id") if m["role"] == "tool" else None,
            )
        )
    return BlindTrace(
        trace_id=simulation["id"],
        task_id=task_id,
        task_goal=goal,
        policy=simulation["policy"],
        events=events,
    )


def validate_evidence(verdict: Verdict, trace: BlindTrace, rubric_ids=()):
    known = {e.id for e in trace.events}
    cited = set(verdict.evidence_ids)
    for c in verdict.criteria:
        cited.update(c.evidence_ids)
    if not cited <= known:
        raise ValueError("Judge cited nonexistent evidence IDs")
    if {c.id for c in verdict.criteria} != set(rubric_ids) or len(verdict.criteria) != len(
        rubric_ids
    ):
        raise ValueError("Judge criteria differ from frozen rubric")
