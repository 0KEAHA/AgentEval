"""Recompute descriptive metrics from aggregate counts and paired synthetic-task outcomes."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments"


def load(name):
    return json.loads((ROOT / name).read_text())


def rate(k, n):
    return f"{k}/{n} ({k / n:.2%})"


def main():
    judge = load("judge.json")
    for name, scores in judge["common_43"].items():
        v = scores["V"]
        print(
            f"{name:14} D {rate(scores['D']['correct'], scores['D']['known'])}  "
            f"V {rate(v['correct'], v['known'])}  "
            f"false accepts {v['false_acceptances']}  false rejects {v['false_rejections']}"
        )
    paired = judge["paired_43_V"]
    assert sum(paired.values()) == judge["common_43"]["H-F"]["V"]["known"]
    print(f"Holistic → thinking rubric: +{paired['corrected']} / -{paired['regressed']}")
    cases = load("strategy-pairs.json")["pairs"]
    summary = load("strategy-summary.json")
    assert len({case["case"] for case in cases}) == len(cases)
    for arm, result in summary.items():
        assert len(cases) == result["n"]
        successes = sum(case["success"][arm] for case in cases)
        assert successes == result["local_success_complete"]
        print(f"Strategy {arm}: {rate(successes, len(cases))}   cost {result['cost_cny']:.4f} CNY")
    replay = load("feedback.json")["calibration"]
    print("Seen-sample edits:", rate(replay["changed"], replay["n"]))


if __name__ == "__main__":
    main()
