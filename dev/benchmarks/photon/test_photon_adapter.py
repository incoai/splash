import copy
import json
import unittest

from photon_adapter import adapt


def pair(i, name="read_file", result=None):
    return [
        dict(
            role="assistant",
            tool_calls=[
                dict(
                    id=str(i),
                    function=dict(name=name, arguments=json.dumps(dict(path="a.py"))),
                )
            ],
        ),
        dict(
            role="tool",
            tool_call_id=str(i),
            content=json.dumps(
                result
                if result is not None
                else dict(content="1|def scheduler():\n" + "2|    pass\n" * 800)
            ),
        ),
    ]


class TestAdapter(unittest.TestCase):
    def setUp(self):
        self.user = dict(role="user", content="fix scheduler")
        self.req = dict(
            tools=[dict(function=dict(name=n)) for n in ("read_file", "patch")],
            messages=[self.user] + pair(1) + pair(2) + pair(3) + [self.user],
        )

    def test_history(self):
        original = copy.deepcopy(self.req)
        out, reason = adapt(self.req)
        self.assertEqual(reason, "selected history")
        self.assertIn("def scheduler", out["messages"][2]["content"])
        self.assertEqual(original["messages"][3:], out["messages"][3:])
        self.assertEqual(self.req, original)
        self.assertIsNone(adapt(out))

    def test_recovery(self):
        for name, data in (
            ("terminal", {"exit_code": 1}),
            ("patch", {"success": False}),
        ):
            req = dict(
                self.req,
                messages=self.req["messages"] + pair(4) + pair(5) + pair(6, name, data),
            )
            out, reason = adapt(req)
            self.assertEqual(reason, "full feedback recovery")
            self.assertEqual(out["messages"], req["messages"])

    def test_duplicate(self):
        req = dict(self.req, messages=[self.user] + pair(1) + pair(2))
        out, reason = adapt(req)
        self.assertEqual(reason, "duplicate feedback")
        self.assertEqual(out["messages"][:-1], req["messages"][:-1])
        self.assertLess(len(out["messages"][-1]["content"]), 150)

    def test_scoping(self):
        self.assertIsNone(adapt(dict(self.req, tools=[])))
        self.req["messages"][2]["tool_call_id"] = "mismatch"
        self.assertEqual(adapt(self.req)[1], "edit guidance")
