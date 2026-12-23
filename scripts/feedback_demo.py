"""Synthetic examples at three different stages. No live API, no original user text."""

from agent_eval_lab.feedback_binding_v2 import plan, validate
from agent_eval_lab.mining import CAPABILITIES, post_cards, reconcile, route
from agent_eval_lab.repair import allow_repair


def main():
    episode = {
        "id": "demo",
        "messages": [
            {"role": "user", "text": "I have already reset the router."},
            {"role": "support", "text": "Please reset the router."},
            {"role": "user", "text": "I already tried that. How do I check the cable?"},
        ],
    }
    card = dict(
        kind="bad",
        reaction="correction",
        a=0,
        aq="Please reset the router.",
        u=2,
        uq="I already tried that",
        clarity=2,
        attribution=2,
        actionability=2,
    )
    row = route(card, episode)
    print("1. 先核验引文", row["binding"], row["bound"]["binding_repairs"], row["tier"])
    # A secondary reviewer can downgrade a plausible but overgeneralized candidate.
    print("   保留反例", reconcile(["demo"], [{"id": "demo", "decision": "lead"}]))

    case = {
        "targets": [{"id": "invoice"}, {"id": "report"}],
        "focus": 1,
        "messages": [
            {"role": "assistant", "text": "发票和报告已生成。"},
            {"role": "user", "text": "有一份打不开。"},
        ],
    }
    proposition = dict(
        targets=["invoice", "report"],
        binding="alternatives",
        act="outcome_report",
        aspect="文件可打开性",
        assessment="negative",
        action_actor="user",
        reported_outcome="failed",
        evidence={"message": 1, "quote": "有一份打不开"},
        anchors=[{"message": 0, "quote": "发票和报告"}],
        reason="两个候选文件中只有一个失败，缺少具体对象。",
    )
    result = validate(
        {"propositions": [proposition], "context_requests": ["哪个文件打不开？"]}, case
    )
    print("2. 指代不明", plan(result)[0]["route"], result["context_requests"])

    prefix = [{"role": "user", "content": "Can I check the delivery date?"}]
    for draft, repair in [
        ("No order ID is needed. Check the tracking page.", False),
        ("Send your order ID and I will look it up.", True),
    ]:
        diagnosis = dict(
            kind="unusable_lookup_request" if repair else "none",
            repair=repair,
            draft_quote=draft if repair else "",
            capability_key="account_lookup",
        )
        print(
            "3. 审核",
            draft,
            "触发",
            bool(post_cards(prefix, draft)),
            "允许修改",
            allow_repair(diagnosis, draft, prefix, CAPABILITIES),
        )


if __name__ == "__main__":
    main()
