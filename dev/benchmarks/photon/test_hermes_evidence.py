import unittest

from hermes_evidence import Span, select, source_spans


class EvidenceTests(unittest.TestCase):
    def test_prefers_specific_evidence_and_preserves_raw_text_and_location(self):
        spans = [
            Span("docs/readme", 1, "general request throughput"),
            Span("server/lru.py", 49, "    return self._entries.get(key)"),
        ]
        self.assertEqual(
            select("lookup _entries in lru", spans, 10, lambda s: len(s.split())),
            "### server/lru.py:49\n    return self._entries.get(key)",
        )

    def test_rejects_oversized_span_in_favor_of_fitting_evidence(self):
        spans = [Span("a.py", 1, "catalog " * 40), Span("b.py", 1, "catalog = 5")]
        self.assertEqual(
            select("catalog", spans, 6, lambda s: len(s.split())),
            "### b.py:1\ncatalog = 5",
        )

    def test_unknown_query_retains_no_unrelated_evidence(self):
        self.assertEqual(select("needle", [Span("a", 1, "unrelated")], 10, len), "")

    def test_records_source_line_numbers(self):
        self.assertEqual(
            source_spans({"a": "A\nB\nC"}, lines=2),
            [Span("a", 1, "A\nB"), Span("a", 3, "C")],
        )
