import json
import unittest
from unittest.mock import Mock

from hermes_selective import Guard, compact, excerpt


def exchange(name, args, content):
    fn = {"name": name, "arguments": json.dumps(args)}
    return [
        {"role": "assistant", "tool_calls": [{"id": "x", "function": fn}]},
        {"role": "tool", "tool_call_id": "x", "content": content},
    ]


class SelectiveTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = "A" * 3400, "B" * 3000
        self.head = [
            {"role": "system"},
            {
                "role": "user",
                "content": f"## first\n{self.a}\n\n## second\n{self.b}\n\nTask: fix",
            },
        ]
        self.patch = exchange(
            "apply_and_test",
            {"tests": "x"},
            json.dumps(
                {
                    "patch_error": None,
                    "own_tests_pass": False,
                    "smoke_pass": True,
                    "own_tests_detail": "assertion " + self.a + " FAILED",
                }
            ),
        )

    def test_read_both_exact_and_unchanged_history(self):
        read = exchange(
            "read",
            {"paths": ["first", "second"]},
            f"first\n{self.a}\n\nsecond\n{self.b}",
        )
        result, saved, _ = compact(self.head + read)
        self.assertGreater(saved, 6000)
        self.assertEqual(result[:3], self.head + read[:1])
        self.assertIn(self.a, read[1]["content"])
        self.assertEqual(compact(self.head + read + self.patch)[0][:4], result)

    def test_preserve_new_source_and_mismatched_id(self):
        read = exchange("read", {"paths": ["first"]}, "first\n" + self.b)
        self.assertEqual(compact(self.head + read)[1], 0)
        read[1].update(tool_call_id="other", content="first\n" + self.a)
        self.assertEqual(compact(self.head + read)[1], 0)

    def test_feedback_is_bounded_and_preserves_failure(self):
        result, saved, n = compact(self.head + self.patch)
        self.assertEqual(n, 0)
        data = json.loads(result[-1]["content"])
        self.assertFalse(data["own_tests_pass"])
        self.assertTrue(data["smoke_pass"])
        self.assertGreater(saved, 2000)
        self.assertIn("assertion", data["own_tests_detail"])
        self.assertIn("FAILED", data["own_tests_detail"])
        self.assertIsNone(excerpt(None))

    def test_detect_nonadjacent_repetition(self):
        result, _, n = compact(
            self.head + self.patch + exchange("search", {}, "hit") + self.patch
        )
        self.assertEqual(n, 1)
        self.assertIn("recovery", json.loads(result[-1]["content"]))

    def test_no_cache_success_or_changed_test(self):
        grader = Mock()
        grader.grade.return_value = {"trusted_pass": True, "generated_tests_pass": True}
        guard = Guard(grader)
        for _ in range(2):
            guard.grade({}, "{}")
        grader.grade.return_value = {"trusted_pass": False}
        for raw in [
            '{"tests":"x","edits":[]}',
            '{"edits":[], "tests":"x"}',
            '{"tests":"y"}',
        ]:
            guard.grade({}, raw)
        self.assertEqual(guard.skips, 1)
        self.assertEqual(grader.grade.call_count, 4)
        self.assertEqual(Guard(grader).skips, 0)

    def test_focus_retains_anchor_and_does_not_invent_matches(self):
        from hermes_read_focus import focus

        text = (
            "other = 1\n" * 500
            + "def target_name():\n    return 12\n"
            + "other = 2\n" * 600
        )
        focused = focus("a", text, "fix target_name")
        self.assertLess(len(focused), 3000)
        self.assertIn("def target_name():\n    return 12", focused)
        self.assertEqual(focus("a", text, "unmatched"), "a\n" + text)

    def test_discovery_resets_after_edit(self):
        from hermes_read_focus import repeated_discovery

        search = exchange("search", {"query": "x"}, "hit")
        self.assertTrue(repeated_discovery(self.head + search * 4))
        self.assertFalse(
            repeated_discovery(self.head + search * 4 + self.patch + search)
        )

    def test_focused_retry_preserves_first_excerpt(self):
        body = "def find_anchor():\n    return 1\n" + "pass\n" * 2000
        head = [
            self.head[0],
            {
                "role": "user",
                "content": "## module\n" + body + "\n\nTask: fix find_anchor",
            },
        ]
        read = exchange("read", {"paths": ["module"]}, "module\n" + body)
        first, saved, _ = compact(head + read, focused=True)
        self.assertGreater(saved, 8000)
        self.assertIn("def find_anchor", first[-1]["content"])
        retry, _, _ = compact(head + read + read, focused=True)
        self.assertEqual(retry[:4], first)
        self.assertIn("pinned snapshot", retry[-1]["content"])


class ReplayTests(unittest.TestCase):
    def test_public_guidance_does_not_change_selection_or_early_messages(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch

        from hermes_multifile import guide
        from hermes_selective import Selective

        with TemporaryDirectory() as tmp:
            files = Path(tmp) / "archive.json"
            files.write_text('{"a": "source"}')
            thread = SimpleNamespace(turns=[])
            send = Mock(return_value={})
            replay = Selective(files, "private", "", send, True, thread, focused=True)
            replay.count = lambda s: 9000 if s.startswith("###") else 4
            prompt = guide("update modules", "assert check()")
            suffix = "\nRepository files: a, b\nAllowed edits: a, b"
            history = [
                {"role": "system"},
                {"role": "user", "content": "snapshot\n\nTask: " + prompt + suffix},
            ]
            with (
                patch(
                    "hermes_selective.cold_history", return_value={"a": "old"}
                ) as cold,
                patch("hermes_selective.select", return_value="selection") as select,
                patch("hermes_selective.scoped_tools", return_value=[]),
            ):
                for turns in (
                    history,
                    history + exchange("search", {"query": "a"}, "hit"),
                ):
                    replay.complete(
                        "private", {}, "local", turns, 1, [], False, "required"
                    )
            self.assertEqual(select.call_args.args[0], "update modules" + suffix)
            self.assertEqual(cold.call_count, 1)
            first = send.call_args_list[0].args[3]
            self.assertEqual(first, send.call_args_list[1].args[3][:2])
            self.assertIn("assert check()", first[1]["content"])
            self.assertIn("selection", first[1]["content"])

    def test_cold_control_cannot_be_mixed_with_two_candidate_types(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from multifile_report import paired

        with TemporaryDirectory() as tmp:
            for name in ("1-hermes", "2-guided", "2-focused"):
                (Path(tmp) / (name + ".json")).touch()
            with self.assertRaisesRegex(ValueError, "one candidate"):
                paired(Path(tmp))
