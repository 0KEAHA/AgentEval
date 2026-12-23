"""Recompute published counts from the reduced per-run evidence. No model calls."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments"


def load(name):
    return json.loads((ROOT / name).read_text())


def agreement(rows, ref, pred, dim):
    known = [(r[ref][dim], r[pred][dim]) for r in rows if r[ref][dim] in ("PASS", "FAIL")]
    return sum(a == b for a, b in known), len(known)


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable verification")
    data = load("judge-audit.json")
    tasks = data["tasks"]
    assert len({r[0] for r in tasks}) == len(tasks) == 60
    assert len({(s, g) for _, s, g in tasks}) == len({g for _, _, g in tasks})
    print("Customer-disjoint tasks", dict(Counter(s for _, s, _ in tasks)))
    judge = load("judge.json")
    panel = data["panel"]
    assert len({r[0] for r in panel}) == len(panel) == 43
    for i, method in enumerate(data["panel_columns"][4:], 4):
        counts = []
        for d, key in enumerate("DV"):
            score = judge["common_43"][method][key]
            k, n = agreement(panel, 3, i, d)
            assert (k, n) == (score["correct"], score["known"])
            counts.append(f"{key} {k}/{n} ({k / n:.2%})")
        print(method, *counts)
    held = data["heldout"]
    assert len({r[0] for r in held}) == len(held) == 40
    for idx, arm in [(2, "R"), (3, "P")]:
        print("Held out", arm, "D", agreement(held, 1, idx, 0), "V", agreement(held, 1, idx, 1))
    print(f"Mean cost change: {sum(x[5] for x in held) / sum(x[4] for x in held) - 1:+.1%}")
    runs = load("strategy-audit.json")["runs"]
    pairs = {row["case"]: row for row in load("strategy-pairs.json")["pairs"]}
    assert len({(r[0], r[1]) for r in runs}) == len(runs) == 3 * len(pairs)
    for case, arm, n, ends, illegal, failed, other, completed, success in runs:
        assert n > 0 and success == (ends and not (illegal or failed or other))
        assert pairs[case]["success"][arm] == (success and completed)
    for arm, summary in load("strategy-summary.json").items():
        rows = [r for r in runs if r[1] == arm]
        k = sum(r[-1] and r[-2] for r in rows)
        assert (k, len(rows)) == (summary["local_success_complete"], summary["n"])
        print(
            f"Strategy {arm}: {k}/{len(rows)}; endpoints alone {sum(r[3] for r in rows)}/{len(rows)}"
        )
    audit = load("feedback-audit.json")
    print("V5 citation checks", audit["v5"]["citations"])
    feedback = load("feedback.json")
    rows = audit["v7"]
    assert len({r[0] for r in rows}) == len(rows) == 40
    assert Counter(r[4] for r in rows) == feedback["review"]["post"]
    triggered = [r for r in rows if r[2]]
    assert all((r[6] is not None) == r[2] for r in rows)
    n = len(triggered)
    old = sum(r[3] for r in triggered)
    new = sum(r[6] for r in triggered)
    assert (new, n) == (feedback["calibration"]["changed"], feedback["calibration"]["n"])
    print(f"Seen-sample edits: {old}/{n} → {new}/{n} ({new / n:.0%})")
    print(
        "Of originally worse replies, drafts preserved:",
        sum(r[4] == "worse" and not r[6] for r in triggered),
    )


if __name__ == "__main__":
    main()
