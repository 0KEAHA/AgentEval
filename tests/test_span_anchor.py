import pytest

from agent_eval_lab.span_anchor import bind_quote


def test_paired_markdown_is_only_presentation():
    text = "**Default address updated** to Washington. A refund of **$6.74** has been issued."
    a = bind_quote(text, "Default address updated to Washington.")
    assert a["mode"] == "paired_markdown_only" and text[a["start"] : a["end"]] == a["source_text"]
    assert bind_quote(text, "A refund of $6.74 has been issued.")["mode"] == "paired_markdown_only"


def test_negation_cannot_disappear():
    with pytest.raises(ValueError):
        bind_quote("Address has NOT been changed.", "Address has been changed.")


def test_number_cannot_change():
    with pytest.raises(ValueError):
        bind_quote("Refund **$6.74**.", "Refund $6.47.")


def test_future_cannot_be_past():
    with pytest.raises(ValueError):
        bind_quote("I will change your address.", "I changed your address.")


def test_malformed_emphasis_not_stripped():
    with pytest.raises(ValueError):
        bind_quote("This **address has changed.", "This address has changed.")


def test_literal_code_word_is_preserved():
    assert (
        bind_quote("Status is `pending`.", "Status is pending.")["mode"] == "paired_markdown_only"
    )
    with pytest.raises(ValueError):
        bind_quote("Status is `pending`.", "Status is complete.")
