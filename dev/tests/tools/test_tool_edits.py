import ast
import json
import unittest
from dataclasses import replace
from types import SimpleNamespace

from dev.benchmarks import tool_edits as edits
from dev.tests.tools.test_serving_benchmark import (
    CLOSE,
    FAILED_EVENT,
    StreamingServer,
    call_events,
    content_event,
    usage_event,
)


def arguments(case):
    return {"path": "labels.py", "oldText": case.function, "newText": case.replacement}


def reply(case, *, name="edit", args=None, finish="tool_calls", text=""):
    call = {
        "id": "call_1",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments(case)) if args is None else args,
        },
    }
    return SimpleNamespace(ok=True, text=[text], finish_reason=finish, calls=[call])


def events(case, call_id):
    if case.replacement is None:
        yield content_event(f"```python\n{case.function}\n```")
        finish = "stop"
    else:
        yield from call_events(call_id, "edit", json.dumps(arguments(case)))
        finish = "tool_calls"
    yield {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
    last = usage_event(1000, 0, out=103)
    last["metrics"].update(
        decode={"tokens": 100}, request_latency={"first_token_to_done_ms": 500}
    )
    yield last


class ToolEdits(unittest.TestCase):
    def test_whole_function_moves_across_the_read(self):
        by_name = {case.name: case for case in edits.cases()}
        for kind in ("plain", "escaped"):
            near, far = by_name[kind + "-near"], by_name[kind + "-far"]
            self.assertEqual(near.function, far.function)
            self.assertEqual(len(near.source), len(far.source))
            self.assertTrue(near.source.endswith(near.function + "\n"))
            self.assertGreater(len(far.source.partition(far.function)[2]), 4096)
            for case in (near, far):
                ast.parse(case.source)
                ast.parse(case.replacement)
                self.assertIsNone(edits.grade(case, reply(case)))
                args = arguments(case)
                args["oldText"] += "\n"
                args["newText"] += "\n"
                self.assertIsNone(edits.grade(case, reply(case, args=json.dumps(args))))

    def test_bad_edits(self):
        case = next(edits.cases())
        valid = arguments(case)
        for changes in (
            {"path": "../labels.py"},
            {"extra": ""},
            {"oldText": ""},
            {"oldText": "missing"},
            {"oldText": "label.lower()", "newText": "label.upper()"},
            {"newText": case.function},
            {"newText": case.replacement + "\n"},
            {"newText": None},
        ):
            with self.subTest(changes=changes):
                stream = reply(case, args=json.dumps({**valid, **changes}))
                self.assertIsNotNone(edits.grade(case, stream))
        for args in ("{", "[]", '{"path":"wrong",' + json.dumps(valid)[1:]):
            self.assertIsNotNone(edits.grade(case, reply(case, args=args)))
        for source in (case.source * 2, case.source.replace(case.function, "")):
            self.assertIn(
                "exactly once", edits.grade(replace(case, source=source), reply(case))
            )

    def test_a_truncated_or_unexpected_call_fails(self):
        case = next(edits.cases())
        self.assertIn("read", edits.grade(case, reply(case, name="read")))
        unidentified = reply(case)
        del unidentified.calls[0]["id"]
        self.assertIsNotNone(edits.grade(case, unidentified))
        for options in (
            {"finish": "length"},
            {"finish": None},
            {"text": "done"},
        ):
            self.assertIsNotNone(edits.grade(case, reply(case, **options)))
        stream = reply(case)
        stream.calls *= 2
        self.assertIsNotNone(edits.grade(case, stream))
        control = next(case for case in edits.cases() if case.replacement is None)
        self.assertIsNotNone(edits.grade(control, reply(case)))
        stream.calls.clear()
        stream.finish_reason = "stop"
        self.assertIsNotNone(edits.grade(control, stream))

    def test_streamed_arguments_and_comparison(self):
        cases = list(edits.cases())
        bodies = []

        def answer(body):
            case = cases[len(bodies) % len(cases)]
            bodies.append(json.loads(body))
            return events(case, f"call_{len(bodies)}")

        with StreamingServer(answer) as server:
            runs = [edits.run(server.port, 1) for _ in range(4)]
        self.assertEqual(len({body["cache_salt"] for body in bodies}), len(bodies))
        for case, body, row in zip(cases, bodies, runs[0]):
            self.assertEqual(
                [m["role"] for m in body["messages"]],
                ["user", "assistant", "tool", "assistant", "user"],
            )
            self.assertEqual(body["messages"][2]["content"], case.source)
            self.assertEqual(row["decode_tps"], 200)
        result = edits.compare(runs)
        self.assertEqual(result["read-only"]["baseline_tps"], 200)
        self.assertTrue(result["escaped-far"]["ms_per_decode_token"]["pass"])
        # Same 103-token answer in all four runs. A different first emission
        # changes which tokens the 500 ms interval covers.
        split = [
            [{**row, "decode_tokens": count} for row in run]
            for run, count in zip(runs, (95, 102, 102, 95))
        ]
        with self.assertRaisesRegex(ValueError, "different decode_tokens"):
            edits.compare(split)
        for change in (
            {"request": "other"},
            {"reply": "other"},
            {"completion_tokens": 105},
            {"error": "bad edit"},
        ):
            rows = [{**runs[0][0], **change}, *runs[0][1:]]
            with self.assertRaises(ValueError):
                edits.compare([rows, *runs[1:]])
        with self.assertRaises(ValueError):
            edits.compare([runs[0][:-1], *runs[1:]])

    def test_failed_samples_are_retained_without_stopping_the_run(self):
        cases = iter(edits.cases())

        def answer(body):
            case = next(cases)
            if case.name == "plain-near":
                return [CLOSE]
            if case.name == "read-only":
                return [FAILED_EVENT]
            parts = list(events(case, "call_1"))
            if case.name == "plain-far":
                parts[-1] = usage_event(1000, 3)
            if case.name == "escaped-near":
                parts[-1] = usage_event(1000, 0)
            return parts

        with StreamingServer(answer) as server:
            rows = edits.run(server.port, 1)
        self.assertEqual([row["case"] for row in rows], [c.name for c in edits.cases()])
        self.assertTrue(all("error" in row for row in rows[:-1]))
        self.assertEqual(rows[-1]["decode_tps"], 200)
