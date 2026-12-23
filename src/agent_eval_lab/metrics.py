"""Descriptive smoke-test metrics. Undefined denominators remain null."""


def outcome_metrics(pairs):
    """Pairs are (independent reference, judge), each PASS/FAIL/UNCERTAIN.

    Reference-uncertain samples are excluded from error denominators. Judge
    abstentions remain in the reference-class denominators and reduce coverage.
    """
    labels = {"PASS", "FAIL", "UNCERTAIN"}
    if any(g not in labels or j not in labels for g, j in pairs):
        raise ValueError("Unknown label")
    known = [(g, j) for g, j in pairs if g != "UNCERTAIN"]
    positives = sum(g == "PASS" for g, _ in known)
    negatives = sum(g == "FAIL" for g, _ in known)
    fp = sum(g == "FAIL" and j == "PASS" for g, j in known)
    fr = sum(g == "PASS" and j == "FAIL" for g, j in known)
    decided = sum(j != "UNCERTAIN" for _, j in pairs)
    return {
        "n": len(pairs),
        "reference_pass": positives,
        "reference_fail": negatives,
        "reference_uncertain": len(pairs) - len(known),
        "false_pass_count": fp,
        "false_reject_count": fr,
        "false_pass_rate": fp / negatives if negatives else None,
        "false_reject_rate": fr / positives if positives else None,
        "coverage": decided / len(pairs) if pairs else None,
        "abstentions": len(pairs) - decided,
    }
