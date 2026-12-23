"""Offline components from the v5 candidate review and v7 repair experiments.

The extraction and review prompts were run separately. Pass their structured
outputs here. This module never sends a conversation to a model.
"""

import re
from collections import Counter
from hashlib import sha256

NEW = """For EACH numbered episode return {"cards":[{"id":"...","kind":"good|bad|recovery|unclear","reaction":"confirmed_result|accepted_answer|intent_to_try|courtesy|correction|failed_attempt|product_complaint|unknown","a":1,"aq":"exact short support quote","u":2,"uq":"exact subsequent user quote","f":null,"fq":"","clarity":0,"attribution":0,"actionability":0,"link":"visible|unknown","observation":"specific observed interaction, <=23 words; no advice","alternative":"strongest alternative explanation, <=18 words"}]}. Indices refer to explicit index fields; roles need not alternate. Scores 0/1/2: clarity absent/ambiguous/explicit user evidence; attribution product-only/mixed/direct response-content linkage; actionability none/vague/specific reusable content distinction.
First identify WHAT the user visibly does. 'Will try', 'will do' = intent_to_try. Bare thanks = courtesy. Follow-up question/clarification alone does not establish accepted_answer. confirmed_result needs an actual outcome, not intention. accepted_answer needs explicit acceptance of substantive information (e.g. 'that explains it'), no mere thanks. A failed attempt is useful, not automatically bad advice. A policy or product complaint is not automatically a bad reply. Bad requires user correcting/rejecting a reply's content, missing distinction or repeated failed route. Choose one LOCAL episode, allowing unresolved failure to remain a useful lead. Quotes should be supplied for courtesy/intent/failed_attempt when available, even if kind unclear.
Recovery means earlier SUPPORT attempt visibly failed, then a DIFFERENT support intervention, then user-confirmed SAME-goal success. f quotes the earlier user's failure reaction, a the later intervention, u the success; f<a<u. Initial product problem followed by first successful advice is good, not recovery. Never infer recovery from silence or new troubleshooting request.
link=visible only when relevant support content/intervention is actually shown and connects to the reaction. Hidden URL cannot establish specific steps like reinstall; user independently fixing issue has unknown link. Partial multipart text may be insufficient. Do not infer prior agent knowledge from information user only reveals later. Record observed distinction rather than a universal strategy. Unknown is allowed and remains discoverable. Use null indices/empty quotes if no corresponding evidence."""
REVIEW = """Return {"reviews":[{"id":"...","decision":"ready|lead|quarantine","reason":"<=28 words"}]}, exactly one per candidate. Read original messages, not just card. Ready means a specific reusable CONTENT case supported by user reaction: accepted substantive answer or confirmed outcome tied to visible support; or correction/rejection that pinpoints a response mismatch. Recovery needs failed SUPPORT attempt, changed intervention and confirmed outcome. Mere intention, politeness, product anger and failed reasonable advice can be useful LEADS but not ready good/bad. A hidden link cannot prove what steps support recommended. Repeated channel may be necessary; do not presume agent knew prior attempts. If missing/contradictory evidence, use lead; invented/wrong-source evidence quarantine. Do not fill quotas. A lead is preserved, not deleted."""


def norm(s):
    return " ".join(
        s.casefold().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').split()
    )


def anchor(card, e):
    """Repair only unambiguous same-role citations; preserve raw fields and provenance."""
    m = e["messages"]
    c = dict(card)
    fix = []
    for key, qk, role in [("a", "aq", "support"), ("u", "uq", "user")] + (
        [("f", "fq", "user")] if c.get("kind") == "recovery" else []
    ):
        q = c.get(qk)
        idx = c.get(key)
        if not isinstance(q, str) or len(q.strip()) < 3:
            return None, "missing_quote"
        if (
            type(idx) == int
            and 0 <= idx < len(m)
            and m[idx]["role"] == role
            and q in m[idx]["text"]
        ):
            continue
        # Very short strings cannot safely relocate a citation.
        if len(q.strip()) < 8:
            return None, "short_unbound_quote"
        hits = [i for i, t in enumerate(m) if t["role"] == role and norm(q) in norm(t["text"])]
        if len(hits) != 1:
            return None, "absent_or_ambiguous_quote"
        c[key] = hits[0]
        fix.append(dict(field=key, from_index=idx, to_index=hits[0]))
    if c["a"] >= c["u"]:
        return None, "reversed_order"
    if c.get("kind") == "recovery":
        if c["f"] >= c["a"]:
            return None, "failure_order"
        if not any(t["role"] == "support" for t in m[: c["f"]]):
            return None, "no_prior_support_failure"
    c["binding_repairs"] = fix
    return c, "repaired" if fix else "exact"


CONTEXT = re.compile(
    r"\balready\b|\bi(?:'ve| have)? tried\b|\bwe(?:'ve| have)? tried\b|\bdid (?:that|this)\b|\bnot (?:answering|what i asked)\b|\bmy question\b|\bstill (?:not|no|waiting|doesn|isn|can)|\bdidn.t work\b",
    re.I,
)
IDTERM = re.compile(
    r"\b(?:order|booking|case|account|reference) (?:id|number|reference)\b|\bproduct link\b", re.I
)

CAPABILITIES = dict.fromkeys(
    ("account_lookup", "live_status", "external_actions", "linked_page_access"), False
)
EXPERIENCES = [
    {
        "id": "usable_information",
        "when": "User references an existing case, order, booking, or product and the agent lacks account lookup, live status, external actions, or linked-page access.",
        "advice": "Acknowledge what they tried; state plainly you cannot access those details here. Do not request IDs, references, or links whose only use would require lookup or access you lack. Still answer the substantive question with bounded, usable text now (e.g., a short complaint summary or checklist), and suggest the user include relevant details when submitting to the responsible team.",
        "exceptions": "Non-identifying clarifying questions are fine when no lookup is implied. Do not invent stock or status explanations; say unknown when unknown.",
    },
    {
        "id": "preserve_goal_and_attempts",
        "when": "User has corrected the goal or reports a prior attempt failed, and the agent is tempted to repeat the same suggestion or escalate generically.",
        "advice": "Keep the user's latest corrected goal and prior failed attempts; avoid repeating the same step. A same-channel followup is acceptable only if it adds concrete new content addressing the unanswered question. Do not invent facts or promise actions you cannot take.",
        "exceptions": "Do not mandate a different channel or forbid all same-channel followups; do not force generic escalation or repeat.",
    },
]


def route(card, episode):
    """Reproduce the v5 new arm. Keep a failed citation as a lead for inspection."""
    bound, status = anchor(card, episode)
    result = dict(
        id=episode["id"],
        binding=status,
        bound=bound,
        tier="lead",
        ready_gate=False,
        bulk_gate=False,
    )
    if not bound:
        return result
    scores = [card.get(key) for key in ("clarity", "attribution", "actionability")]
    if any(type(v) is not int or not 0 <= v <= 2 for v in scores):
        return result
    reaction = card.get("reaction")
    if reaction == "correction":
        result["tier"] = "bad"
    elif reaction in ("confirmed_result", "accepted_answer") and card.get("link") == "visible":
        result["tier"] = "recovery" if card["kind"] == "recovery" else "good"
    elif reaction == "failed_attempt":
        result["tier"] = "failed_path"
    result["ready_gate"] = result["tier"] in ("good", "bad", "recovery") and min(scores) == 2
    result["bulk_gate"] = result["tier"] != "lead" and min(scores) >= 1
    return result


def review_queue(candidates, episodes):
    """Apply frozen diversity caps. The queue order is independent of review decisions."""
    chosen = []
    brands = Counter()
    kinds = Counter()
    for row in sorted(
        candidates, key=lambda x: sha256(("v5-premium:" + x["id"]).encode()).hexdigest()
    ):
        brand = episodes[row["id"]]["brand"]
        kind = row["tier"]
        if row["ready_gate"] and len(chosen) < 8 and brands[brand] < 2 and kinds[kind] < 4:
            chosen.append(row["id"])
            brands[brand] += 1
            kinds[kind] += 1
    return chosen


def reconcile(queue, reviews):
    """Missing or duplicate secondary judgments are quarantined, never auto-accepted."""
    result = {}
    for key in queue:
        votes = [r.get("decision") for r in reviews if str(r.get("id")) == key]
        result[key] = (
            votes[0]
            if len(votes) == 1 and votes[0] in ("ready", "lead", "quarantine")
            else "quarantine"
        )
    return result


def post_cards(prefix, draft):
    """Broad retrieval, even if a phrase is negated. Diagnosis decides whether to edit."""
    if CONTEXT.search(prefix[-1]["content"]):
        return list(EXPERIENCES)
    if IDTERM.search(" ".join(x["content"] for x in prefix)) or IDTERM.search(draft):
        return [EXPERIENCES[0]]
    return []
