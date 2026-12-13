"""Extract unchanged source spans for a cold Hermes prompt."""

import math
import re
from collections import Counter
from dataclasses import dataclass

WORDS = re.compile(r"[A-Za-z_][A-Za-z_0-9]{1,}")
COMMON = frozenset(
    "the a an is it of to and in for on this that with be from add return keep".split()
)


@dataclass(frozen=True)
class Span:
    path: str
    first_line: int
    text: str

    def render(self):
        return f"### {self.path}:{self.first_line}\n{self.text}"


def terms(text):
    return Counter(
        word.lower() for word in WORDS.findall(text) if word.lower() not in COMMON
    )


def source_spans(files, lines=48):
    spans = []
    for path, text in sorted(files.items()):
        contents = text.splitlines()
        spans.extend(
            Span(path, i + 1, "\n".join(contents[i : i + lines]))
            for i in range(0, len(contents), lines)
        )
    return spans


def select(query, spans, max_tokens, count_tokens):
    """Fit rank-ordered exact spans under an enforced token cap."""
    query_terms = terms(query)
    documents = [terms(f"{span.path} {span.text}") for span in spans]
    frequency = Counter(
        word for document in documents for word in query_terms if word in document
    )
    relevance = [
        sum(
            (1 + math.log(len(spans) / frequency[word])) * min(hit, 3)
            for word in query_terms
            if (hit := document.get(word))
        )
        for document in documents
    ]
    selected = []
    rendered = ""
    for index in sorted(range(len(spans)), key=lambda i: (-relevance[i], i))[:64]:
        if relevance[index] == 0:
            break
        span = spans[index].render()
        candidate = "\n\n".join((*selected, span))
        if count_tokens(candidate) <= max_tokens:
            selected.append(span)
            rendered = candidate
        if len(selected) == 32:
            break
    return rendered
