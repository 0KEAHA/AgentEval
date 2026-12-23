"""Anchor quoted evidence, allowing ONLY paired Markdown bold/inline-code delimiters.

Words, negation, punctuation, numbers and ordering are unchanged. Returns an
original-text span; does not validate the semantic inference drawn from it.
"""

import re


def visible_map(text):
    skip = set()
    for pattern, width in [(r"\*\*(.+?)\*\*", 2), (r"(?<!`)`([^`\n]+)`(?!`)", 1)]:
        for m in re.finditer(pattern, text, re.S):
            skip.update(range(m.start(), m.start() + width))
            skip.update(range(m.end() - width, m.end()))
    indices = [i for i in range(len(text)) if i not in skip]
    return "".join(text[i] for i in indices), indices


def bind_quote(text, quote):
    if not quote:
        raise ValueError("empty_span")
    exact = text.find(quote)
    if exact >= 0:
        return {
            "mode": "exact",
            "start": exact,
            "end": exact + len(quote),
            "source_text": text[exact : exact + len(quote)],
        }
    clean, indices = visible_map(text)
    wanted, _ = visible_map(quote)
    if not wanted:
        raise ValueError("empty_visible_span")
    start = clean.find(wanted)
    if start < 0:
        raise ValueError("ungrounded_span")
    first, last = indices[start], indices[start + len(wanted) - 1] + 1
    return {
        "mode": "paired_markdown_only",
        "start": first,
        "end": last,
        "source_text": text[first:last],
    }
