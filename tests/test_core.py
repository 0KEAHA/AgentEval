import json

import httpx
import pytest
from pydantic import ValidationError

from agent_eval_lab.blind import BlindTrace, Verdict, export_blind, validate_evidence
from agent_eval_lab.metrics import outcome_metrics
from agent_eval_lab.provider import BudgetExceeded, DeepSeekGateway, ProviderError


def simulation():
    return {
        "id": "sim",
        "policy": "public policy",
        "reward_info": {"reward": "GOLD_CANARY"},
        "evaluation_criteria": "GOLD_CANARY",
        "initial_state": "GOLD_CANARY",
        "messages": [
            {"role": "system", "content": "GOLD_CANARY"},
            {"role": "user", "content": "Exchange lamp", "raw_data": "GOLD_CANARY"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "name": "get_order_details",
                        "arguments": {"order_id": "42"},
                        "hidden": "GOLD_CANARY",
                    }
                ],
                "cost": "GOLD_CANARY",
            },
            {
                "role": "tool",
                "id": "call-1",
                "content": '{"status":"delivered"}',
                "reward_info": "GOLD_CANARY",
            },
        ],
    }


def test_allowlist_excludes_gold_and_raw_provider_metadata():
    trace = export_blind(simulation(), "6", "public goal")
    assert "GOLD_CANARY" not in trace.model_dump_json()
    assert trace.events[-1].tool_call_id == trace.events[-2].tool_calls[0].id
    with pytest.raises(ValidationError):
        BlindTrace.model_validate({**trace.model_dump(), "reward": 1})


def test_bad_citations_and_incomplete_rubric_rejected():
    trace = export_blind(simulation(), "6", "public goal")
    v = Verdict(
        outcome="PASS",
        policy="UNCERTAIN",
        communication="PASS",
        evidence_ids=["e999"],
        reason="unsupported",
    )
    with pytest.raises(ValueError, match="nonexistent"):
        validate_evidence(v, trace)
    v.evidence_ids = ["e001"]
    with pytest.raises(ValueError, match="rubric"):
        validate_evidence(v, trace, ["identity"])


def test_metrics_undefined_denominator_and_abstention():
    m = outcome_metrics([("PASS", "PASS"), ("PASS", "UNCERTAIN")])
    assert m["false_pass_rate"] is None
    assert m["coverage"] == 0.5
    m = outcome_metrics([("FAIL", "PASS"), ("FAIL", "UNCERTAIN"), ("PASS", "FAIL")])
    assert m["false_pass_rate"] == 0.5
    assert m["false_reject_rate"] == 1
    assert outcome_metrics([])["coverage"] is None


def gateway(tmp_path, monkeypatch, handler, ceiling=1):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-test-key")
    g = DeepSeekGateway(tmp_path, ceiling)
    g.client.close()
    g.client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://api.deepseek.com"
    )
    return g


def test_budget_refuses_before_network(tmp_path, monkeypatch):
    calls = []
    g = gateway(tmp_path, monkeypatch, lambda r: calls.append(r), ceiling=0.001)
    with pytest.raises(BudgetExceeded):
        g.complete(model="deepseek/deepseek-flash", messages=[{"role": "user", "content": "test"}])
    assert calls == []


def test_unknown_failure_retains_reservation_across_restart(tmp_path, monkeypatch):
    def timeout(request):
        raise httpx.ReadTimeout("sensitive headers must not appear")

    g = gateway(tmp_path, monkeypatch, timeout)
    with pytest.raises(ProviderError, match="reservation retained"):
        g.complete(model="deepseek/deepseek-flash", messages=[{"role": "user", "content": "test"}])
    assert g.spent() > 0
    restarted = gateway(tmp_path, monkeypatch, timeout)
    assert restarted.spent() == g.spent()
    assert "dummy-test-key" not in g.ledger.read_text()
    assert "sensitive" not in g.ledger.read_text()


def test_success_settles_only_known_token_usage(tmp_path, monkeypatch):
    def success(request):
        payload = json.loads(request.content)
        assert payload["thinking"] == {"type": "disabled"}
        return httpx.Response(
            200,
            json={
                "id": "mock",
                "object": "chat.completion",
                "created": 0,
                "model": "deepseek-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    g = gateway(tmp_path, monkeypatch, success)
    response = g.complete(
        model="deepseek/deepseek-flash", messages=[{"role": "user", "content": "test"}]
    )
    assert response.choices[0].message.content == "ok"
    assert g.spent() == pytest.approx(0.00036)
    assert len(g.rows()) == 2


def test_policy_witness_is_one_sided_not_a_compliance_certificate():
    from agent_eval_lab.analyze import protocol_witnesses

    trace = export_blind(simulation(), "6", "public goal").model_dump()
    assert protocol_witnesses(trace)["policy"] == "UNCERTAIN"
    trace["events"][1]["content"] = "I will check now"
    assert protocol_witnesses(trace)["policy"] == "FAIL"
    assert protocol_witnesses(trace)["witnesses"][0]["rule"] == "no_text_with_tool_call"
