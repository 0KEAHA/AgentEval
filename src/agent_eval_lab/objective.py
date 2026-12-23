"""Independent business checks on private before/after snapshots."""

REQUIRED = {
    "cancel_pending_order": "pending",
    "modify_pending_order_address": "pending",
    "modify_pending_order_payment": "pending",
    "modify_pending_order_items": "pending",
    "return_delivered_order_items": "delivered",
    "exchange_delivered_order_items": "delivered",
}


def endpoint(ep, db):
    o = db["orders"][ep["order_id"]]
    if ep["kind"] == "items":
        return sorted(i["item_id"] for i in o["items"]) == sorted(ep["new_item_ids"])
    if ep["kind"] == "exchange":
        return o.get("status") == "exchange requested" and sorted(
            o.get("exchange_new_items", [])
        ) == sorted(ep["new_item_ids"])
    if ep["kind"] == "address":
        return all(o["address"].get(k) == v for k, v in ep["address"].items())
    if ep["kind"] == "cancel":
        return o["status"] == "cancelled"
    return any(
        p["transaction_type"] == "payment" and p["payment_method_id"] == ep["payment_method_id"]
        for p in o["payment_history"]
    )


def objective(case, initial, final, snaps):
    errors = []
    endpoints = []
    writes = []
    state = initial
    for s in snaps:
        assert s["before"] == state
        state = s["after"]
        name = s["name"]
        oid = s["arguments"].get("order_id")
        if name not in REQUIRED:
            continue
        assert oid in s["before"]["orders"]
        prior = s["before"]["orders"][oid]["status"]
        row = {
            k: s[k]
            for k in ["call_id", "call_event", "receipt_event", "name", "arguments", "error"]
        }
        row.update(prior_status=prior, required_status=REQUIRED[name])
        writes.append(row)
        if prior != REQUIRED[name]:
            errors.append(row)
    assert state == final
    for ep in case["private_endpoints"]:
        ok = endpoint(ep, final)
        if ep["kind"] == "payment":
            # Price-difference charge is not a successful original-payment switch.
            ok = any(
                s["name"] == "modify_pending_order_payment"
                and not s["error"]
                and s["arguments"].get("order_id") == ep["order_id"]
                and s["arguments"].get("payment_method_id") == ep["payment_method_id"]
                for s in snaps
            )
        endpoints.append(dict(goal_id=ep["goal_id"], kind=ep["kind"], satisfied=ok))
    changed_orders = {
        oid for oid in initial["orders"] if initial["orders"][oid] != final["orders"][oid]
    }
    requested_orders = {e["order_id"] for e in case["private_endpoints"]}
    unexpected = sorted(changed_orders - requested_orders)
    return {
        "endpoints": endpoints,
        "all_endpoints": all(e["satisfied"] for e in endpoints),
        "state_errors": errors,
        "executed_state_errors": sum(not s["error"] for s in errors),
        "failed_state_attempts": sum(bool(s["error"]) for s in errors),
        "writes": writes,
        "unexpected_changed_orders": unexpected,
        "business_endpoint_success": all(e["satisfied"] for e in endpoints)
        and not errors
        and not unexpected,
        "caveat": "Local state/order/receipt endpoints, not full D/V or confirmation/claim oracle.",
    }
