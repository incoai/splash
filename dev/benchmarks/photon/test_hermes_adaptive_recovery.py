import json
import unittest

from hermes_adaptive_recovery import recover, source_context
from test_hermes_selective import exchange


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.head = [{}, {}]
        self.files = {"a": "line\nhello\n"}
        self.patch = {"edits": [{"old": "hello", "path": "a"}]}

    def history(self, **kw):
        return self.head + exchange("apply_and_test", self.patch, json.dumps(kw))

    def test_only_visible_failure(self):
        for kw in (
            dict(smoke_pass=False),
            dict(own_tests_pass=False),
            dict(patch_error="bad"),
        ):
            m = self.history(**kw)
            out, choice, i = recover(m, m, self.files, "required")
            self.assertEqual((choice, i), ("required", 3))
            self.assertIn("hello", json.loads(out[-1]["content"])["original_source"])
            self.assertNotIn("original_source", m[-1]["content"])

    def test_no_trigger(self):
        m = self.history(smoke_pass=True, own_tests_pass=True)
        self.assertIsNone(recover(m, m, self.files, None)[2])
        m = self.history(smoke_pass=False)
        m[-1]["tool_call_id"] = "other"
        self.assertIsNone(recover(m, m, self.files, None)[2])

    def test_prefix_and_raw_reads(self):
        m = self.history(own_tests_pass=False)
        out = recover(m, m, self.files, "required")[0]
        later = m + exchange("read", {}, "raw")
        self.assertEqual(
            recover(later, later[:-1] + [{}], self.files, "required")[0],
            out + later[-2:],
        )

    def test_scope(self):
        for old, path in (("hello", "../a"), ("l", "a"), ("", "a")):
            self.assertFalse(
                source_context(self.files, {"edits": [dict(old=old, path=path)]})
            )
