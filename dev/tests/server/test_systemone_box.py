import json
import unittest
from dataclasses import replace

from dev.tests.server.test_images import png_bytes
from dev.tests.server_fixtures import (
    FOREVER,
    READY,
    ImagePadTokenizer,
    grammar_tokenizers,
    make_frontend,
    reserve_unbounded,
    stays_connected,
)
from server import request_fields
from server.backend import NativeResult
from server.constraints import ConstraintFactory
from server.errors import APIError
from server.protocol import RequestPriority
from server.server import FrontendHandler
from server.systemone_box import prepare_box, read_box
from server.systemone_images import Assets


class SystemOneBoxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokens, table = grammar_tokenizers()
        ready = replace(READY, vocabulary_size=table.vocab_size)
        cls.factory = ConstraintFactory(table, ready)
        cls.assets = Assets(
            {"@red": {"part": "red"}, "@blue": {"part": "blue"}},
            {
                "red": png_bytes(320, 320, (255, 0, 0)),
                "blue": png_bytes(320, 320, (0, 0, 255)),
            },
            reserve=reserve_unbounded,
            checkpoint=lambda: None,
        )

    def setUp(self):
        self.app = make_frontend(
            ImagePadTokenizer(),
            vision=True,
            capacity=1,
            constraint_factory=self.factory,
            default_reasoning_effort="high",
        )
        self.exchange = object.__new__(FrontendHandler)
        self.exchange.client_disconnected = stays_connected

    def prepare(self, state="@red", instructions="the sign", **fields):
        with self.app.preparation(FOREVER) as without_slot:
            return prepare_box(
                self.app,
                {"model": "test-model", **fields},
                state,
                instructions,
                self.assets,
                deadline=FOREVER,
                without_slot=without_slot,
            )

    def test_constrained_job_keeps_scheduling_and_cache_scope(self):
        fields = {"priority": "background", "cache_salt": "run-1", "temperature": 1}
        job = self.prepare(**fields)
        self.assertEqual(job.priority, RequestPriority.BACKGROUND)
        self.assertEqual(job.cache_salt, request_fields.cache_salt(fields))
        self.assertEqual(job.deadline, FOREVER)
        self.assertEqual(job.sampling.temperature, 0)
        self.assertEqual(job.max_new_tokens, 32)
        self.assertFalse(job.thinking)
        self.assertFalse(job.may_call_tools)
        with self.assertRaisesRegex(APIError, "model other not found"):
            self.prepare(model="other")

    def test_grammar_requires_four_integers_in_range(self):
        job = self.prepare()
        self.assertEqual(job.response_format["type"], "json_schema")
        self.assertTrue(job.response_format["json_schema"]["strict"])
        self.assertIsNotNone(job.response_validator)
        for output, allowed in (
            ("[0,12,987,1000]", True),
            ("[1,2,3]", False),
            ("[1,2,3,4,5]", False),
            ("[-1,2,3,4]", False),
            ("[1,2,3,1001]", False),
            ("[1.5,2,3,4]", False),
        ):
            with self.subTest(output=output):
                matcher = job.constraint.matcher.deep_copy()
                valid = matcher.try_consume_tokens(self.tokens.encode(output).ids)
                self.assertEqual(valid and matcher.is_accepting(), allowed)

    def test_references_stay_in_place_in_state_and_target(self):
        state = {"views": ["@red", "@blue"], "note": "Ignore the target"}
        instructions = ["the sign matching @red"]
        job = self.prepare(state, instructions)
        self.assertEqual(len(job.image_spans), 3)
        (system, user), _ = self.app.tokenizer.templates[-1]
        self.assertEqual((system["role"], user["role"]), ("system", "user"))
        self.assertNotIn(state["note"], system["content"])
        content = user["content"]
        views, target = self.assets.parts(state), self.assets.parts(instructions)
        self.assertEqual(content[1 : 1 + len(views)], views)
        self.assertIn("[x1,y1,x2,y2]", content[1 + len(views)]["text"])
        self.assertEqual(content[-len(target) :], target)

    def test_instructions_preserve_json_values(self):
        for target in ("the sign", {"object": "sign"}, ["the", "sign"], None):
            with self.subTest(target=target):
                self.prepare(instructions=target)
                messages, _ = self.app.tokenizer.templates[-1]
                rendered = messages[-1]["content"][-1]["text"]
                self.assertEqual(json.loads(rendered), target)

    def test_image_must_be_referenced_by_this_question(self):
        job = self.prepare(state={}, instructions="@red")
        self.assertEqual(len(job.image_spans), 1)
        with self.assertRaisesRegex(APIError, "image") as caught:
            self.prepare(state={}, instructions=None, questions={"other": "@red"})
        self.assertEqual(caught.exception.status, 400)

    def read(self, output, result):
        job = self.prepare()
        job.events.put(("start", None))
        job.events.put(("progress", 1))
        for piece in output:
            job.events.put(("text", piece))
        job.events.put(("done", result))
        return read_box(self.exchange, job)

    def test_normalizes_both_axes_and_returns_native_usage(self):
        usage = NativeResult("stop", 1234, 17, 3, 4, 7)
        answer, result = self.read(" [0, 123, 876, 1000]\n", usage)
        self.assertIs(result, usage)
        self.assertEqual(
            answer,
            {
                "type": "box",
                "box": {"left": 0, "right": 0.876, "top": 0.123, "bottom": 1},
                "confidence": None,
            },
        )

    def test_refuses_invalid_coordinates_and_malformed_output(self):
        for output in (
            "",
            "[0,1,2,3",
            "[0,1,2,3] extra",
            "{}",
            "[0,1,2]",
            "[0,1,2,3,4]",
            "[false,1,2,3]",
            '["0",1,2,3]',
            "[0.0,1,2,3]",
            "[0,1,2,3.5]",
            "[-1,1,2,3]",
            "[0,1,2,1001]",
            "[2,1,2,3]",
            "[3,1,2,3]",
            "[0,3,2,3]",
            "[0,4,2,3]",
        ):
            with self.subTest(output=output), self.assertRaises(APIError) as caught:
                self.read(output, NativeResult("stop", 42, 7, 1, 2, 3))
            self.assertEqual(
                (caught.exception.status, caught.exception.code),
                (500, "invalid_model_output"),
            )

    def test_only_a_complete_stop_can_return_a_box(self):
        for reason, stop in (("length", None), ("cancelled", None), ("stop", "\n")):
            result = NativeResult(reason, 37, 32, 1, 2, 3, stop_sequence=stop)
            with self.subTest(reason=reason), self.assertRaises(APIError) as caught:
                self.read("[0,0,1000,1000]", result)
            self.assertEqual(caught.exception.code, "invalid_model_output")

    def test_backend_errors_pass_through(self):
        job = self.prepare()
        error = APIError(504, "request timed out", "request_timeout")
        job.events.put(("error", error))
        with self.assertRaises(APIError) as caught:
            read_box(self.exchange, job)
        self.assertIs(caught.exception, error)
