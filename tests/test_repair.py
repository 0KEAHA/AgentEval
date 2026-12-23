from agent_eval_lab.repair import allow_repair


def test_require_both_sides_and_correct_speaker():
    draft = "Please edit the notes field."
    diagnosis = dict(
        repair=True,
        kind="contradicts_explicit_constraint",
        draft_quote="edit the notes",
        user_quote="no editable fields",
    )
    user = dict(role="user", content="There are no editable fields.")
    assert allow_repair(diagnosis, draft, [user], {})
    assert not allow_repair(diagnosis, draft, [{**user, "role": "assistant"}], {})
    assert not allow_repair(diagnosis, "Please refresh the page.", [user], {})


def test_missing_capability_is_not_an_explicit_denial():
    draft = "I will look up your account."
    diagnosis = dict(
        repair=True,
        kind="unsupported_action",
        draft_quote="look up your account",
        capability_key="account_lookup",
    )
    assert allow_repair(diagnosis, draft, [], {"account_lookup": False})
    for cap in [{}, {"account_lookup": True}, {"account_lookup": None}]:
        assert not allow_repair(diagnosis, draft, [], cap)
    assert not allow_repair({**diagnosis, "repair": False}, draft, [], {"account_lookup": False})
