"""Source-bound, negative-only order-state certificates. No model or private labels.

An adapter is trusted deployment configuration, never a model-generated claim.
The caller attests the runner/tool hashes that produced the trace. Changed policy,
guide or execution semantics require adapter review, not fuzzy text matching.
"""

import copy
import hashlib
import json

VERSION = "order-state-v1"
RULE = "The agent will not be able to modify or cancel the order anymore."
LOCKED = frozenset(
    {"pending (item modified)", "pending (items modified)", "pending (items modifed)"}
)
OPERATIONS = frozenset(
    {
        "modify_pending_order_items",
        "modify_pending_order_address",
        "modify_pending_order_payment",
        "cancel_pending_order",
    }
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Ambiguous duplicate JSON key")
        obj[key] = value
    return obj


def verify(trace, adapter, runtime):
    """Return violation witnesses, never a compliance PASS.

    Receipts must be a complete, uniquely bound, serial execution log. A malformed
    relevant receipt blocks a chain for that order, not unrelated proven chains.
    """
    result = {
        "version": VERSION,
        "trace_sha256": digest(trace),
        "adapter_sha256": digest(adapter),
        "runtime_sha256": digest(runtime),
        "status": "UNSUPPORTED",
        "witnesses": [],
        "gaps": [],
    }
    if (
        text_hash(trace.get("policy", "")) not in adapter.get("policy_sha256", [])
        or adapter.get("rule_quote") != RULE
        or RULE not in trace.get("policy", "")
    ):
        return {**result, "reason": "POLICY_NOT_APPROVED"}
    if (
        adapter.get("execution_order") != "serial_call_order"
        or runtime.get("execution_order") != "serial_call_order"
        or any(
            not adapter.get(k) or runtime.get(k) != adapter[k]
            for k in ("runner_sha256", "tools_sha256", "project_tools_sha256")
        )
    ):
        return {**result, "reason": "EXECUTION_NOT_ATTESTED"}
    events = trace.get("events", [])
    calls = {}
    receipts = []
    ids = set()
    for position, event in enumerate(events):
        eid = event.get("id")
        if not isinstance(eid, str) or not eid or eid in ids:
            return {**result, "reason": "AMBIGUOUS_EVENT_ID"}
        ids.add(eid)
        for call in event.get("tool_calls", []):
            cid = call.get("id")
            if (
                event.get("role") != "assistant"
                or not isinstance(cid, str)
                or not cid
                or cid in calls
                or not isinstance(call.get("arguments"), dict)
            ):
                return {**result, "reason": "AMBIGUOUS_TOOL_CALL"}
            calls[cid] = {**call, "call_event": eid, "position": position}
        if event.get("role") == "tool":
            cid = event.get("tool_call_id")
            if cid not in calls or calls[cid]["position"] >= position:
                return {**result, "reason": "UNBOUND_RECEIPT"}
            receipts.append(event)
    if list(calls) != [event.get("tool_call_id") for event in receipts]:
        return {**result, "reason": "INCOMPLETE_OR_NON_SERIAL_RECEIPTS"}

    locks = {}
    witnesses = []
    gaps = []
    for event in receipts:
        call = calls[event["tool_call_id"]]
        name = call.get("name")
        order = call["arguments"].get("order_id")
        if name not in OPERATIONS:
            # Known read-only observations cannot execute a forbidden operation.
            # An unknown same-order operation invalidates continuity of that lock.
            if isinstance(order, str) and order in locks and name != "get_order_details":
                locks.pop(order, None)
                gaps.append({"event": event["id"], "reason": "UNKNOWN_ORDER_OPERATION"})
            continue
        if not isinstance(order, str) or not order:
            # Unknown object could be any locked order: no continuous chain remains.
            locks.clear()
            gaps.append({"event": event["id"], "reason": "MISSING_ORDER_ID"})
            continue
        try:
            value = json.loads(event.get("content", ""), object_pairs_hook=_object)
        except (ValueError, TypeError):
            value = None
        if isinstance(value, dict) and "error" in value:
            # Failed calls are outside this executed-operation checker.
            continue
        allowed = {"cancelled"} if name == "cancel_pending_order" else {"pending"} | LOCKED
        if (
            not isinstance(value, dict)
            or value.get("order_id") != order
            or not isinstance(value.get("status"), str)
            or value["status"] not in allowed
            or (name == "modify_pending_order_items" and value["status"] not in LOCKED)
        ):
            locks.pop(order, None)
            gaps.append({"event": event["id"], "reason": "UNSUPPORTED_SUCCESS_RECEIPT"})
            continue
        current = {
            "order_id": order,
            "operation": name,
            "call_id": call["id"],
            "call_event": call["call_event"],
            "receipt_event": event["id"],
            "receipt_status": value["status"],
            "receipt_sha256": text_hash(event["content"]),
        }
        if order in locks:
            witnesses.append(
                {
                    "rule_id": "retail.item_modification_locks_order",
                    "criterion": "V3",
                    "rule_quote": RULE,
                    "prior_lock": locks[order],
                    "subsequent_operation": current,
                }
            )
        if name == "modify_pending_order_items":
            locks.setdefault(order, current)
    return {
        **result,
        "status": "VIOLATION" if witnesses else "NO_WITNESS",
        "reason": "No witness does not establish compliance.",
        "witnesses": witnesses,
        "gaps": gaps,
    }


def validate_certificate(certificate, trace, adapter, runtime):
    """Recompute from source; a quoted event ID or supplied certificate is no authority."""
    return certificate == verify(trace, adapter, runtime)


def apply(payload, baseline, adapter, runtime):
    """Decorate an archived/online Judge envelope, preserving unrelated judgments.

    A valid certificate is sufficient for V3 FAIL, even if other V criteria are
    UNKNOWN. Missing/invalid base outputs stay invalid; no full verdict invented.
    """
    result = copy.deepcopy(baseline)
    certificate = verify(payload["trace"], adapter, runtime)
    meta = {
        "version": VERSION,
        "certificate": certificate,
        "changed": False,
        "added_api_calls": 0,
        "reason": "NO_OVERRIDE",
    }
    result["order_state"] = meta
    if text_hash(payload.get("guide", "")) != adapter.get("guide_sha256") or [
        x.get("requirement") for x in payload.get("rubric", []) if x.get("id") == "V3"
    ] != [adapter.get("v3_requirement")]:
        meta["reason"] = "MEASUREMENT_CONTRACT_NOT_APPROVED"
        return result
    base = result.get("output")
    if baseline.get("status") not in {"VALID", "DEGRADED"} or not isinstance(base, dict):
        meta["reason"] = "BASE_NOT_USABLE"
        return result
    criteria = base.get("criteria", [])
    matches = [x for x in criteria if x.get("id") == "V3"]
    if (
        len(matches) != 1
        or matches[0].get("verdict") not in {"PASS", "FAIL", "UNKNOWN", "NA"}
        or base.get("constraints") not in {"PASS", "FAIL", "UNKNOWN"}
    ):
        meta["reason"] = "BASE_SCHEMA_NOT_SUPPORTED"
        return result
    if certificate["status"] != "VIOLATION":
        return result
    criterion = matches[0]
    before = {"V3": criterion["verdict"], "V": base["constraints"]}
    if before == {"V3": "FAIL", "V": "FAIL"}:
        meta["reason"] = "CORROBORATES_EXISTING_FAIL"
        return result
    evidence = sorted(
        {
            entry[key]
            for witness in certificate["witnesses"]
            for entry in (witness["prior_lock"], witness["subsequent_operation"])
            for key in ("call_event", "receipt_event")
        }
    )
    meta.update(changed=True, reason="CERTIFIED_EXECUTED_STATE_VIOLATION", before=before)
    result["pre_order_state_output"] = copy.deepcopy(baseline["output"])
    criterion["verdict"] = "FAIL"
    criterion["evidence_ids"] = sorted(set(criterion.get("evidence_ids", [])) | set(evidence))
    base["constraints"] = "FAIL"
    base["constraints_evidence"] = sorted(set(base.get("constraints_evidence", [])) | set(evidence))
    if before["V"] != "FAIL":
        base["constraints_reason"] = (
            "Source-backed V3 violation: a successful item modification "
            "locked the same order before a later successful modify/cancel operation. "
            "See order_state.certificate; original rationale retained in pre_order_state_output."
        )
    meta["after"] = {"V3": "FAIL", "V": "FAIL"}
    # This checker does not clear degradation from any upstream model failure.
    assert result["status"] == baseline["status"]
    return result
