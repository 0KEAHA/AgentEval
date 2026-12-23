"""Recover an omitted gap-report field without changing semantic propositions.

The model's silence about gaps is recorded as missing metadata, never evidence
that context is complete. Raw output and strict validation stay available.
"""

import copy

from .feedback_binding_v2 import context_queue, plan, validate


def process(raw, case):
    original = copy.deepcopy(raw)
    normalized = copy.deepcopy(raw)
    repairs = []
    if (
        isinstance(normalized, dict)
        and set(normalized) == {"propositions"}
        and isinstance(normalized["propositions"], list)
    ):
        normalized["context_requests"] = []
        repairs.append("missing_context_requests_preserved_as_unknown_metadata")
    validated = validate(normalized, case)
    queue = context_queue(validated)
    if repairs:
        queue.append(
            {
                "question": "Gap report omitted; context completeness was not reported",
                "status": "missing_metadata",
            }
        )
    items = plan(validated)
    # No linguistic truth is inferred here. These checks limit the authority of
    # uncertain output; they do not rewrite the model's binding or fill facts.
    no_antecedent = case["focus"] == 0
    if no_antecedent and validated["accepted"]:
        queue.append(
            {
                "question": "No preceding context is visible; inspect referential completeness",
                "status": "prefix_boundary_review",
            }
        )
    for item in items:
        item["review_required"] = True
        item["context_report"] = "missing" if repairs else "present"
        item["case_has_context_questions"] = bool(validated["context_requests"])
        item["candidate_status"] = (
            "provisional"
            if (no_antecedent or repairs or validated["context_requests"] or validated["rejected"])
            else "ready_for_semantic_review"
        )
        item["execution_authority"] = "none"
    return {
        "raw": original,
        "normalization": repairs,
        "validation": validated,
        "plan": items,
        "context_queue": queue,
        "automatic_training_label": False,
    }
