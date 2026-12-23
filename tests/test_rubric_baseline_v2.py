import pytest

from agent_eval_lab.rubric_baseline_v2 import build_rubric


def test_lossless_partition_and_full_constraint_scaffold():
    s = "Return the bottle. If impossible, cancel it."
    r = build_rubric({"requests": ["Return the bottle. ", "If impossible, cancel it."]}, s)
    assert len(r["criteria"]) == 8
    assert [c["id"] for c in r["criteria"] if c["metric"] == "V"] == ["V1", "V2", "V3", "V4", "V5"]
    assert all("实际办理结果" in c["criterion"] for c in r["criteria"][:2])
    assert "后续" in r["criteria"][2]["condition"]


@pytest.mark.parametrize(
    "parts",
    [["Return the bottle."], ["Return the bottle. ", "Return the bottle."], ["Cancel it."], [""]],
)
def test_no_omission_rewrite_overlap_or_empty_segment(parts):
    with pytest.raises(ValueError):
        build_rubric({"requests": parts}, "Return the bottle. If impossible, cancel it.")


def test_only_original_separator_whitespace_can_be_recovered():
    r = build_rubric({"requests": ["Return it.", "Then cancel."]}, "Return it. Then cancel.")
    assert " Then cancel." in r["criteria"][1]["criterion"]
    with pytest.raises(ValueError):
        build_rubric({"requests": ["Return it.", "cancel."]}, "Return it. Then cancel.")
