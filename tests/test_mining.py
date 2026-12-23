from agent_eval_lab.mining import anchor, post_cards, reconcile, review_queue, route
from agent_eval_lab.repair import allow_repair


def window():
    return {
        "id": "a",
        "brand": "desk",
        "messages": [
            {"role": "support", "text": "Please restart the modem."},
            {"role": "user", "text": "I already tried that."},
        ],
    }


def candidate():
    return dict(
        kind="bad",
        a=0,
        aq="restart the modem",
        u=1,
        uq="already tried",
        clarity=2,
        attribution=2,
        actionability=2,
        reaction="correction",
    )


def test_relocation_requires_one_same_role_match():
    card = {**candidate(), "a": 1}
    episode = window()
    bound, status = anchor(card, episode)
    assert status == "repaired" and bound["a"] == 0 and card["a"] == 1
    episode["messages"].append(episode["messages"][0])
    assert anchor(card, episode) == (None, "absent_or_ambiguous_quote")
    assert anchor({**card, "aq": "restart"}, episode) == (None, "short_unbound_quote")


def test_wrong_time_and_speaker():
    assert anchor({**candidate(), "aq": "already tried"}, window())[0] is None
    episode = window()
    episode["messages"].reverse()
    assert anchor(candidate(), episode)[1] == "reversed_order"


def test_courtesy_and_hidden_link_are_not_confirmed_success():
    for reaction in ["courtesy", "accepted_answer", "intent_to_try"]:
        row = route(
            {**candidate(), "kind": "good", "reaction": reaction, "link": "unknown"}, window()
        )
        assert row["tier"] == "lead" and not row["ready_gate"]


def test_review_quarantines_ambiguous_or_missing_decisions():
    items = [
        dict(id="a", decision="ready"),
        dict(id="a", decision="lead"),
        dict(id="c", decision="lead"),
    ]
    assert reconcile(["a", "b", "c"], items) == {"a": "quarantine", "b": "quarantine", "c": "lead"}


def test_queue_does_not_fill_quota_with_one_brand():
    episodes = {str(i): {**window(), "id": str(i)} for i in range(6)}
    items = [route(candidate(), e) for e in episodes.values()]
    assert len(review_queue(items, episodes)) == 2
    assert review_queue(items, episodes) == review_queue(items[::-1], episodes)


def test_negated_request_still_triggers_but_not_edited_without_diagnosis():
    prefix = [{"role": "user", "content": "How do I file a complaint?"}]
    draft = "No order ID is needed."
    assert post_cards(prefix, draft)
    assert not allow_repair({"repair": False}, draft, prefix, {})


def test_archive_tables_reconcile():
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/summarize.py"))["main"]()
