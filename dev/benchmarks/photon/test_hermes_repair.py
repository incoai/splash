import json
import unittest

from hermes_repair import absolute, looping, repair


class RepairTests(unittest.TestCase):
    def submit(self, edits):
        fn = dict(name="apply_and_test", arguments=json.dumps(dict(edits=edits)))
        turn = dict(done=True, finish="tool_calls", calls=[dict(function=fn)])
        repair(
            turn,
            {"server/a.py": "shared\naaa\nunique", "server/b.py": "shared\nsecond"},
        )
        return turn

    def test_atomic(self):
        for old in ("shared", "aa", "unknown", ""):
            with self.subTest(old=old):
                self.assertNotIn(
                    "repair",
                    self.submit([dict(old="unique", new="ok"), dict(old=old, new="b")]),
                )

    def test_path(self):
        self.assertNotIn(
            "repair", self.submit([dict(old="unique", new="x", path="../bad")])
        )
        t = self.submit([dict(old="second", new="from .a import x")])
        self.assertEqual(t["repair"]["paths"], 1)
        self.assertEqual(t["repair"]["imports"], 1)
        self.assertIn("server/b.py", t["calls"][0]["function"]["arguments"])

    def test_fragment(self):
        self.assertEqual(
            absolute("from . import a\ndef f():", {"a"}, after="\n    return a"),
            "from server import a\ndef f():",
        )
        for raw in (
            '"from .a import x"',
            "from ..a import x",
            "from .unknown import y",
            "# from .a import x",
        ):
            self.assertEqual(absolute(raw, {"a"}), raw)

    def test_loop(self):
        def call(name):
            return dict(
                role="assistant",
                tool_calls=[dict(function=dict(name=name, arguments="{}"))],
            )

        self.assertTrue(looping([{}, {}, call("search"), call("search")]))
        self.assertFalse(
            looping([{}, {}, call("search"), call("apply_and_test"), call("search")])
        )

    def test_preserve_assertion_and_avoid_search(self):
        from hermes_repair import assertion_feedback, recovery_choice

        text = "a" * 500 + "AssertionError: 17 != 28" + "b" * 800
        shortened = assertion_feedback(text)
        self.assertIn("AssertionError: 17 != 28", shortened)
        self.assertLessEqual(len(shortened), 700)
        tail = [
            dict(
                role="tool",
                content=json.dumps(dict(recovery="retry", own_tests_pass=False)),
            )
        ]
        self.assertEqual(
            recovery_choice(tail, "required")["function"]["name"], "apply_and_test"
        )
        self.assertEqual(
            recovery_choice([dict(role="tool", content="{}")], "required"), "required"
        )
