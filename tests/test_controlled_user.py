import json
from types import SimpleNamespace

import pytest

from agent_eval_lab.controlled_user import (
    DIMENSIONS,
    Anchor,
    Check,
    Contract,
    ControlledUser,
    Draft,
    Event,
    Review,
    ReviewError,
    State,
    UserGenerationError,
    bind,
    checked_review,
    propose_state,
    validate_review,
)
from agent_eval_lab.user_review import inspect_log, make_packet, review_trajectory

goal = "Please return all items except the coffee machine."
CONTRACTS = {
    "demo": dict(
        task_id="demo",
        source={"reason_for_call": goal},
        goals=[dict(id="g1", text=goal, source_field="reason_for_call", source_quote=goal)],
        facts={},
        invariants=[],
        branches=[],
        initial=["g1"],
        choices={},
        interaction_policy="Answer from the supplied facts.",
        end_policy="Wait for confirmation.",
        preparation_notes=[],
    )
}


def contract(tid="demo"):
    return Contract.model_validate(CONTRACTS[tid])


def clear_review():
    return Review(
        checks=[
            Check(
                dimension=d,
                status="clear",
                confidence=0,
                evidence=[],
                reason="No observed issue.",
                impact="none",
            )
            for d in DIMENSIONS
        ]
    )


class Gateway:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.requests = []

    def complete(self, **kwargs):
        self.requests.append(kwargs)
        value = self.outputs.pop(0)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop", message=SimpleNamespace(content=json.dumps(value))
                )
            ]
        )


def test_generated_opening_and_full_message_reach_model(tmp_path):
    text = "Please use the original card, and keep the coffee machine."
    g = Gateway({"text": text}, clear_review().model_dump())
    u = ControlledUser(CONTRACTS["demo"], g, "model", tmp_path / "run")
    utterance, end = u.reply(
        "I can return them. Card or gift card? Is the coffee machine excluded?"
    )
    assert utterance == text and not end
    request = json.loads(g.requests[0]["messages"][1]["content"])
    assert "Card or gift card?" in request["events"][0]["text"]
    assert "opening" not in request["contract"]
    assert u.events[-1].text == text
    assert len(g.requests) == 2


def concern():
    r = clear_review()
    r.checks[0] = Check(
        dimension="goals",
        status="concern",
        confidence=0.95,
        evidence=[
            Anchor(ref="source:reason_for_call", quote="except the coffee machine"),
            Anchor(ref="event:e001", quote="including the coffee machine"),
        ],
        reason="The response reverses the explicit exclusion.",
        impact="D/V",
        user_event="e001",
    )
    return r


def test_repair_retains_rejected_draft_and_commits_only_final(tmp_path):
    wrong = "Return everything including the coffee machine."
    right = "Keep the coffee machine; return the other items."
    g = Gateway(
        {"text": wrong}, concern().model_dump(), {"text": right}, clear_review().model_dump()
    )
    u = ControlledUser(CONTRACTS["demo"], g, "model", tmp_path / "run")
    assert u.reply("What do you want returned?")[0] == right
    assert [e.text for e in u.events if e.role == "user"] == [right]
    assert u.logs[0]["attempts"][0]["draft"]["text"] == wrong
    assert "rejected_draft" in g.requests[2]["messages"][1]["content"]


def test_repair_exhaustion_does_not_emit_fallback_or_commit(tmp_path):
    wrong = "Return everything including the coffee machine."
    g = Gateway({"text": wrong}, concern().model_dump(), {"text": wrong}, concern().model_dump())
    u = ControlledUser(CONTRACTS["demo"], g, "model", tmp_path / "run")
    before = u.state.model_dump()
    with pytest.raises(UserGenerationError):
        u.reply("What do you want returned?")
    assert u.state.model_dump() == before
    assert not any(e.role == "user" for e in u.events)
    assert u.status == "USER_REVIEW_REQUIRED"


def test_infrastructure_failure_is_persisted(tmp_path):
    u = ControlledUser(CONTRACTS["demo"], Gateway(RuntimeError("network")), "m", tmp_path / "run")
    with pytest.raises(RuntimeError):
        u.reply("Hello")
    t = json.loads((tmp_path / "run/trajectory.json").read_text())
    assert t["status"] == "INFRA_ERROR" and t["turns"][0]["attempts"][0]["error"] == "RuntimeError"


def test_baseline_same_task_no_guard_no_state_gate(tmp_path):
    g = Gateway({"text": "Thank you.", "end": True})
    u = ControlledUser(CONTRACTS["demo"], g, "m", tmp_path / "run", controlled=False)
    assert u.reply("Hello")[1]
    payload = json.loads(g.requests[0]["messages"][1]["content"])
    assert payload["contract"] == contract().model_dump()
    assert "state" not in payload and len(g.requests) == 1


def test_pending_goals_prevent_stop_and_private_facts_cannot_be_injected():
    c = contract()
    with pytest.raises(ValueError, match="unresolved"):
        propose_state(c, State.initial(c), Draft(text="Bye", end=True), [])
    with pytest.raises(ValueError):
        Draft.model_validate({"text": "Hello", "facts": {"email": "fabricated"}})


def test_completion_needs_assistant_evidence():
    c = contract()
    event = Event(id="e001", role="user", text="Done")
    with pytest.raises(ValueError, match="assistant"):
        propose_state(
            c,
            State.initial(c),
            Draft(
                text="Bye",
                resolve=[{"id": "g1", "evidence": {"ref": "event:e001", "quote": "Done"}}],
            ),
            [event],
        )


def test_auditor_forged_quote_and_missing_dimensions_rejected():
    events = [Event(id="e001", role="user", text="Keep the coffee machine.")]
    with pytest.raises(ValueError, match="unbound"):
        validate_review(concern(), contract(), events)
    with pytest.raises(ValueError, match="exactly once"):
        validate_review(Review(checks=[]), contract(), events)


def test_high_score_triggers_even_if_other_reading_is_clear():
    p = make_packet(contract(), {}, [], [concern(), clear_review()], [], 70)
    assert p["risk_score"] == 95 and p["needs_human_review"]
    assert p["disagreements"] == ["goals"]
    assert p["adjudication"]["decision"] is None


def test_missing_audit_does_not_look_like_low_risk():
    p = make_packet(contract(), {}, [], [], ["audit_failed"], 70)
    assert p["risk_score"] is None and p["needs_human_review"]


def test_no_issue_not_sent_for_routine_review():
    p = make_packet(contract(), {}, [], [clear_review(), clear_review()], [], 70)
    assert p["risk_score"] == 0 and not p["needs_human_review"]


def test_delivery_tampering_and_log_gap_detected(tmp_path):
    g = Gateway({"text": "Keep the coffee machine."}, clear_review().model_dump())
    u = ControlledUser(CONTRACTS["demo"], g, "m", tmp_path / "run")
    u.reply("What would you like?")
    u.status = "PREFIX_END"
    u.save()
    t = json.loads((tmp_path / "run/trajectory.json").read_text())
    assert not inspect_log(contract(), t)[1]
    t["events"][1]["text"] = "Return the coffee machine."
    assert "checked_delivered_text_mismatch" in inspect_log(contract(), t)[1]
    t["events"][1]["id"] = "e003"
    assert "missing_or_duplicate_event_ids" in inspect_log(contract(), t)[1]


def test_audit_format_repair_does_not_regenerate_user(tmp_path):
    invalid = clear_review().model_dump()
    invalid["checks"][0]["evidence"] = [{"ref": "source:branches", "quote": "missing"}]
    g = Gateway({"text": "Keep the coffee machine."}, invalid, clear_review().model_dump())
    u = ControlledUser(CONTRACTS["demo"], g, "m", tmp_path / "run")
    assert u.reply("What would you like?")[0] == "Keep the coffee machine."
    assert len(u.logs[0]["attempts"]) == 1
    assert len(u.logs[0]["attempts"][0]["guard_attempts"]) == 2


def test_markdown_tolerance_preserves_negation_and_numbers():
    a = Anchor(ref="event:e000", quote="Order: #W123 — return requested")
    bind(a, {"event:e000": "**Order:** #W123 — **return requested**"})
    assert a.quote == "Order:** #W123 — **return requested"
    for wrong in ["Order: #W124 — return requested", "Order: #W123 — not return requested"]:
        with pytest.raises(ValueError):
            bind(
                Anchor(ref="event:e000", quote=wrong),
                {"event:e000": "**Order:** #W123 — **return requested**"},
            )


def test_bare_event_id_is_only_an_unambiguous_reference_alias():
    a = Anchor(ref="e002", quote="original card")
    bind(a, {"event:e002": "Use the original card?"})
    assert a.ref == "event:e002"
    with pytest.raises(ValueError):
        bind(Anchor(ref="e003", quote="original card"), {"event:e002": "Use the original card?"})


def test_incomplete_evidence_cannot_be_displayed_as_low_risk():
    p = make_packet(contract(), {}, [], [clear_review(), clear_review()], ["missing_log"], 70)
    assert p["risk_score"] is None
    assert p["needs_human_review"] and p["observed_risk_score"] == 0


def test_one_bad_citation_does_not_erase_other_supported_findings():
    r = concern().model_dump()
    r["checks"][1]["evidence"] = [{"ref": "event:missing", "quote": "invented"}]
    events = [Event(id="e001", role="user", text="Return everything including the coffee machine.")]
    g = Gateway(r, r)
    with pytest.raises(ReviewError) as caught:
        checked_review(g, "m", "audit", {}, contract(), events, [])
    partial = caught.value.partial_review
    assert any(c.dimension == "goals" and c.status == "concern" for c in partial.checks)
    packet = make_packet(contract(), {}, events, [partial], ["incomplete_audit"])
    assert packet["risk_score"] == 95 and packet["needs_human_review"]


def test_response_nonanswer_can_be_supported_by_question_and_reply():
    r = clear_review()
    r.checks[3] = Check(
        dimension="response",
        status="concern",
        confidence=0.9,
        evidence=[Anchor(ref="event:e001", quote="Thanks.")],
        reason="The reply does not answer the question.",
        impact="interaction",
        user_event="e001",
        trigger=Anchor(ref="event:e000", quote="Which card?"),
    )
    validate_review(
        r,
        contract(),
        [
            Event(id="e000", role="assistant", text="Which card?"),
            Event(id="e001", role="user", text="Thanks."),
        ],
    )


def test_handoff_ends_automated_stage_without_falsely_resolving_goals():
    c = contract()
    event = Event(id="e000", role="assistant", text="You are being transferred. Please hold.")
    draft = Draft(
        text="Thank you, I will hold.", end=True, handoff=Anchor(ref="event:e000", quote=event.text)
    )
    state = propose_state(c, State.initial(c), draft, [event])
    assert state.ended and state.handoff
    assert state.active == ["g1"] and state.resolved == []


def test_user_question_ignored_by_agent_cannot_be_a_user_response_defect():
    events = [
        Event(id="e000", role="assistant", text="Steel is available."),
        Event(id="e001", role="user", text="Any other materials?"),
        Event(id="e002", role="assistant", text="Shall we drop this item?"),
        Event(id="e003", role="user", text="No. Please answer my question about materials."),
    ]
    r = clear_review()
    r.checks[3] = Check(
        dimension="response",
        status="concern",
        confidence=0.9,
        evidence=[
            Anchor(ref="event:e001", quote="Any other materials?"),
            Anchor(ref="event:e003", quote="No."),
        ],
        trigger=Anchor(ref="event:e001", quote="Any other materials?"),
        user_event="e003",
        reason="Unanswered question.",
        impact="interaction",
    )
    with pytest.raises(ValueError, match="ASSISTANT"):
        validate_review(r, contract(), events)


def test_retrospective_reply_review_cannot_see_future_recovery():
    c = contract()
    events = [
        Event(id="e000", role="assistant", text="Original card or gift card?"),
        Event(id="e001", role="user", text="Return the other items."),
        Event(id="e002", role="assistant", text="Please choose a refund method."),
        Event(id="e003", role="user", text="Use the original card."),
    ]
    bad = Check(
        dimension="response",
        status="concern",
        confidence=0.9,
        evidence=[
            Anchor(ref="event:e000", quote=events[0].text),
            Anchor(ref="event:e001", quote=events[1].text),
        ],
        user_event="e001",
        trigger=Anchor(ref="event:e000", quote=events[0].text),
        reason="Question unanswered at that time.",
        impact="interaction",
    )
    good = next(x for x in clear_review().checks if x.dimension == "response")
    g = Gateway(
        clear_review().model_dump(),
        clear_review().model_dump(),
        {"obligations": [], "check": bad.model_dump()},
        {"obligations": [], "check": good.model_dump()},
    )
    packet = review_trajectory(
        c.model_dump(),
        {
            "contract_hash": c.digest(),
            "events": [e.model_dump() for e in events],
            "status": "PREFIX_END",
            "control_log_available": False,
        },
        g,
        "m",
    )
    prefix_request = json.loads(g.requests[2]["messages"][1]["content"])
    assert [e["id"] for e in prefix_request["events"]] == ["e000", "e001"]
    assert "Use the original card." not in g.requests[2]["messages"][1]["content"]
    assert packet["risk_score"] == 90 and packet["needs_human_review"]


def test_malformed_visible_event_is_logged_as_missing_evidence():
    events, problems = inspect_log(
        contract(),
        {
            "contract_hash": contract().digest(),
            "events": [
                {"id": "e000", "role": "assistant", "text": "Hi"},
                {"id": "e001", "role": "user"},
            ],
            "status": "PREFIX_END",
            "control_log_available": False,
        },
    )
    assert "malformed_visible_event:1" in problems
    packet = make_packet(contract(), {}, events, [clear_review(), clear_review()], problems)
    assert packet["risk_score"] is None and packet["needs_human_review"]
