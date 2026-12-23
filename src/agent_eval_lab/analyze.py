def protocol_witnesses(trace):
    """A failure witness is sufficient to refute full policy compliance.

    Absence of these two specific violations does NOT establish full compliance.
    This post-hoc development diagnostic does not alter any saved judge verdict.
    """
    witnesses = []
    for event in trace["events"]:
        if event["role"] != "assistant":
            continue
        if len(event["tool_calls"]) > 1:
            witnesses.append({"event_id": event["id"], "rule": "at_most_one_tool_call"})
        if event["tool_calls"] and (event.get("content") or "").strip():
            witnesses.append({"event_id": event["id"], "rule": "no_text_with_tool_call"})
    return {
        "policy": "FAIL" if witnesses else "UNCERTAIN",
        "witnesses": witnesses,
        "provenance": "posthoc deterministic policy witness, not human annotation",
    }
