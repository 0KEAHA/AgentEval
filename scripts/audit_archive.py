"""Offline check against the optional original archive. Never copy messages or user identifiers.

Usage: uv run python scripts/audit_archive.py /path/to/research-root
Without --export the archive is only read and the reduced tables are compared to the repository.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from agent_eval_lab.blind import BlindTrace
from agent_eval_lab.judges.heldout import rubric
from agent_eval_lab.mining import CAPABILITIES, post_cards, reconcile, review_queue, route
from agent_eval_lab.objective import objective
from agent_eval_lab.repair import allow_repair

OUT = Path(__file__).resolve().parents[1] / "experiments"


def read(path):
    return json.loads(path.read_text())


def judge(a):
    groups = {}
    manifest = read(a.parent / "data/judge-dataset-v1/manifest.json")["tasks"]
    split = []
    for i, t in enumerate(manifest):
        customer = groups.setdefault(t["customer_group"], len(groups) + 1)
        raw = a.parent / t["source_path"]
        assert sha256(raw.read_bytes()).hexdigest() == t["source_sha256"]
        split.append([i + 1, t["split"], customer])
    assert len({t["task_id"] for t in manifest}) == len(manifest)
    assert len(set((k, g) for _, k, g in split)) == len(groups)
    methods = ["H-F", "G-F", "X-F", "R-F", "R-F-thinking"]
    panel = read(a / "flash-rubric-confirmation-v1/rows.json")
    requests = a / "stage-b-extension-v1/requests"
    results = []
    for alias in sorted({x["alias"] for x in panel if x["method"] in methods}):
        rows = [x for x in panel if x["alias"] == alias and x["method"] in methods]
        assert len(rows) == len(methods)
        assert len({(x["task_id"], x["D_ref"], x["V_ref"], x["cohort"]) for x in rows}) == 1
        r = rows[0]
        # G presents the same events as child spans, one request per dimension.
        bodies = [requests / f"{m}-{alias}.json" for m in ("H-F", "G-F-D", "G-F-V", "X-F", "R-F")]
        bodies.append(
            requests / f"THINK-R-F-{alias}.json"
            if r["cohort"] == "reused8"
            else a / f"flash-rubric-confirmation-v1/requests/RCONF-{alias}.json"
        )
        payloads = [json.loads(read(p)["messages"][1]["content"]) for p in bodies]
        first = payloads[0]
        trace = first["trace"]
        BlindTrace.model_validate(trace)
        for item in payloads[1:]:
            t = item["trace"]
            if "children" in t:
                assert [c["output"] for c in t["children"]] == trace["events"]
                assert item["policy"] == trace["policy"]
            else:
                assert t == trace
            assert (
                item["guide"] == first["guide"]
                and item["tool_declarations"] == first["tool_declarations"]
            )
        predictions = {x["method"]: [x["D_pred"], x["V_pred"]] for x in rows}
        results.append(
            [
                alias,
                r["cohort"],
                len(trace["events"]),
                [r["D_ref"], r["V_ref"]],
                *[predictions[m] for m in methods],
            ]
        )
    held = a / "heldout-rp-v1"
    reviewed = read(held / "rubric-source-review.json")
    sources = read(held / "source-only-inputs.json")
    assert reviewed.keys() == sources.keys()
    units = 0
    for task, record in reviewed.items():
        assert record["candidate_outputs_used"] is False
        for req in record["requirements"]:
            assert req["source_quote"] == sources[task]["opening"]
            units += 1
    comparison = []
    rows = read(held / "rows.json")
    for cost in read(held / "resources.json"):
        if not cost["formal_judge_test"]:
            continue
        pair = [
            x
            for x in rows
            if x["alias"] == cost["alias"] and x["formal_judge_test"] and x["method"] in ("R", "P")
        ]
        assert len(pair) == 2 and len({(x["D_ref"], x["V_ref"]) for x in pair}) == 1
        expected = rubric(reviewed[str(pair[0]["task_id"])]["requirements"])
        for arm in ("R", "P"):
            body = read(held / "requests" / f"HR-{arm}-{cost['alias']}.json")
            assert json.loads(body["messages"][1]["content"])["rubric"] == expected
        pred = {x["method"]: [x["D_pred"], x["V_pred"]] for x in pair}
        comparison.append(
            [
                cost["alias"],
                [pair[0]["D_ref"], pair[0]["V_ref"]],
                pred["R"],
                pred["P"],
                cost["R_cost_cny"],
                cost["P_chain_cost_cny"],
            ]
        )
    return {
        "tasks_columns": ["task_index", "split", "group_index"],
        "tasks": split,
        "panel_columns": ["alias", "cohort", "events", "ref_DV", *methods],
        "panel": results,
        "heldout_columns": ["alias", "ref_DV", "R_DV", "P_DV", "R_cny", "P_chain_cny"],
        "heldout": comparison,
        "preparation": dict(
            tasks=len(reviewed),
            delivery_units=units,
            draft_status=dict(Counter(r["raw_generation_status"] for r in reviewed.values())),
            shared_source_rubrics=True,
        ),
        "controlled_user_challenges": read(a / "controlled-user-v1-final/summary.json")[
            "challenge_threshold_sensitivity"
        ],
    }


def strategy(a):
    root = a / "agent-strategy-v1/validation"
    cases = {c["id"]: c for c in read(root / "private/cases.json")}
    results = []
    for run in sorted((root / "runs").iterdir()):
        if not run.is_dir():
            continue
        r = read(run / "record.json")
        snapshots = read(run / "private-snapshots.json")
        events = {e["id"]: e for e in read(run / "trace.json")["events"]}
        for snap in snapshots:
            assert events[snap["receipt_event"]]["tool_call_id"] == snap["call_id"]
            assert any(
                c["id"] == snap["call_id"] and c["name"] == snap["name"]
                for c in events[snap["call_event"]]["tool_calls"]
            )
        score = objective(
            cases[r["case"]],
            read(run / "initial-state.json"),
            read(run / "final-state.json"),
            snapshots,
        )
        assert score == r["objective"]
        results.append(
            [
                r["case"],
                r["arm"],
                len(snapshots),
                score["all_endpoints"],
                score["executed_state_errors"],
                score["failed_state_attempts"],
                len(score["unexpected_changed_orders"]),
                r["status"] == "COMPLETED",
                score["business_endpoint_success"],
            ]
        )
    return {
        "columns": [
            "case",
            "arm",
            "snapshots",
            "endpoints",
            "illegal_writes",
            "failed_attempts",
            "other_orders",
            "completed",
            "success",
        ],
        "runs": results,
    }


def feedback(a):
    root = a / "traffic-routing-v5"
    episodes = {r["id"]: r for r in read(root / "sample.json")}
    decisions = []
    for card in read(root / "new-cards.json"):
        result = route(card, episodes[card["id"]])
        assert result["binding"] == card["binding_status"]
        assert all(result[k] == card[k] for k in ("ready_gate", "bulk_gate", "tier"))
        decisions.append(result)
    queue = review_queue(decisions, episodes)
    assert queue == [c["id"] for c in read(root / "new-premium-proposed.json")]
    reviews = reconcile(queue, read(root / "new-reviews.json"))
    ready = [k for k, v in reviews.items() if v == "ready"]
    assert ready == read(root / "new-premium.json")
    blind = {
        r["id"]: r
        for r in read(a.parent / "docs/traffic-routing-v5/blind-window-review.json")["cases"]
    }
    audit = read(root / "audit-ids.json")
    mining = dict(
        sample=len(episodes),
        citations=dict(Counter(d["binding"] for d in decisions)),
        proposed=len(queue),
        secondary=dict(Counter(reviews.values())),
        useful=sum(blind[k]["ready"] for k in ready),
        kind_consistent=sum(
            d["tier"] in blind[d["id"]].get("allowed_kind", [])
            for d in decisions
            if d["id"] in ready
        ),
        audit_size=len(audit),
        audit_useful=sum(blind[k]["ready"] for k in audit),
    )
    root = a / "traffic-placement-v7"
    grades = {
        r["id"]: r["post"]
        for r in read(a.parent / "docs/traffic-placement-v7/人工代理逐例复核.json")["cases"]
    }
    replay = {r["id"]: r for r in read(root / "calibration-results.json")}
    sample = read(root / "sample.json")
    assert len(set(x["user_hash"] for x in sample)) == len(sample)
    records = []
    for n, e in enumerate(sample, 1):
        case = read(root / f"case-{e['id']}.json")
        draft = case["replies"]["base"]
        assert case["prefix"] == e["prefix"]
        cards = [c["id"] for c in post_cards(e["prefix"], draft)]
        assert cards == case["post_cards"]
        old = case["replies"]["post"] != draft
        assert old == case["post_applied"]
        fitted = None
        kind = None
        if cards:
            row = replay.pop(e["id"])
            diag = row["diagnosis"]
            kind = diag["kind"]
            eligible = allow_repair(diag, draft, e["prefix"], CAPABILITIES)
            fitted = row["reply"] != draft
            assert (
                fitted == row["changed"]
                and eligible == row["evidence_bound"]
                and (eligible or not fitted)
            )
        records.append([n, e["stratum"], bool(cards), old, grades[e["id"]], kind, fitted])
    assert not replay
    return {
        "v5": mining,
        "binding": read(a / "feedback-binding-v2/normalized-summary.json"),
        "v7_columns": [
            "index",
            "stratum",
            "trigger",
            "original_changed",
            "proxy_vs_base",
            "diagnosis",
            "replay_changed",
        ],
        "v7": records,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--export", type=Path, help="New directory for reduced tables")
    args = parser.parse_args()
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
    for name, fn in [("feedback", feedback), ("strategy", strategy), ("judge", judge)]:
        data = fn(args.root / "artifacts")
        target = (args.export or OUT) / (name + "-audit.json")
        if args.export:
            target.write_text(
                "{\n"
                + ",\n".join(
                    f'  "{k}": '
                    + (
                        "[\n    " + ",\n    ".join(json.dumps(x) for x in v) + "\n  ]"
                        if isinstance(v, list) and isinstance(v[0], list)
                        else json.dumps(v)
                    )
                    for k, v in data.items()
                )
                + "\n}\n"
            )
        else:
            assert data == read(target)
        print(name, "verified")
